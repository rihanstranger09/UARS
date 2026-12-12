"""Pydantic v2 trust-boundary schemas and YAML configuration loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from multilora_sim.core.enums import PolicyType, ScenarioType
from multilora_sim.core.exceptions import ConfigurationError
from multilora_sim.core.hardware import (
    HARDWARE_PROFILES,
    MODEL_ARCHITECTURES,
    HardwareProfile,
    ProvenanceValue,
)


class SimulationConfig(BaseModel):
    """Strict input schema for one deterministic discrete-event simulation."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, strict=True)

    seed: int = Field(default=42, ge=0)
    request_count: int = Field(default=1000, ge=1)
    scenario: ScenarioType = ScenarioType.STEADY_UNIFORM
    policy: PolicyType = PolicyType.UARS
    model_id: str = "llama-3-8b"
    hardware_profile: str = "rtx4090-24gb"
    max_batch_size: int = Field(default=32, ge=1)
    max_prefill_chunk_tokens: int = Field(default=256, ge=1)
    page_size_tokens: int = Field(default=16, ge=1)
    page_size_mib: float | None = Field(default=None, gt=0.0)
    total_pages: int | None = Field(default=None, ge=1)
    adapter_pages: int | None = Field(default=None, ge=1)
    max_active_requests: int = Field(default=32, ge=1)
    slo_ttft_ms: float = Field(default=500.0, gt=0.0)
    slo_tbt_ms: float = Field(default=100.0, gt=0.0)
    drift_window_size: int = Field(default=100, ge=3)
    drift_cooldown: int = Field(default=50, ge=0)
    cold_storage_latency_ms: ProvenanceValue | None = None
    uncertainty_reservation: bool = True
    adapter_rank: int = Field(default=16, ge=1)
    base_model_revision: str = "base-v1"
    hardware_parameters: dict[str, ProvenanceValue] = Field(default_factory=dict)

    @property
    def resolved_page_size_mib(self) -> float:
        """Use an explicit override or derive KV page size from model architecture."""
        if self.page_size_mib is not None:
            return self.page_size_mib
        from multilora_sim.core.hardware import MIB_BYTES, calculate_kv_bytes_per_token

        return (
            calculate_kv_bytes_per_token(MODEL_ARCHITECTURES[self.model_id])
            * self.page_size_tokens
            / MIB_BYTES
        )

    @property
    def resolved_total_pages(self) -> int:
        """Use an explicit page count or derive it from the usable GPU pool."""
        if self.total_pages is not None:
            return self.total_pages
        return max(1, int(self.resolved_hardware.usable_pool_mib / self.resolved_page_size_mib))

    @property
    def resolved_hardware(self) -> HardwareProfile:
        """Return the named profile with provenance-tagged YAML overrides applied."""
        profile = HARDWARE_PROFILES[self.hardware_profile].model_copy(deep=True)
        allowed = set(HardwareProfile.model_fields) - {"name"}
        updates: dict[str, ProvenanceValue] = {}
        for name, value in self.hardware_parameters.items():
            if name not in allowed:
                raise ValueError(f"unknown hardware parameter {name!r}")
            updates[name] = value
        return profile.model_copy(update=updates, deep=True)

    @field_validator("scenario", mode="before")
    @classmethod
    def parse_scenario(cls, value: object) -> ScenarioType:
        return value if isinstance(value, ScenarioType) else ScenarioType(str(value))

    @field_validator("policy", mode="before")
    @classmethod
    def parse_policy(cls, value: object) -> PolicyType:
        return value if isinstance(value, PolicyType) else PolicyType(str(value))

    @field_validator("model_id")
    @classmethod
    def known_model(cls, value: str) -> str:
        if value not in MODEL_ARCHITECTURES:
            raise ValueError(f"unsupported model_id {value!r}")
        return value

    @field_validator("hardware_profile")
    @classmethod
    def known_hardware(cls, value: str) -> str:
        if value not in HARDWARE_PROFILES:
            raise ValueError(f"unsupported hardware_profile {value!r}")
        return value

    @model_validator(mode="after")
    def batch_limits_are_consistent(self) -> SimulationConfig:
        if self.max_active_requests > self.max_batch_size:
            if "max_active_requests" not in self.model_fields_set:
                object.__setattr__(self, "max_active_requests", self.max_batch_size)
            else:
                raise ValueError("max_active_requests cannot exceed max_batch_size")
        return self


class BenchmarkMatrixConfig(BaseModel):
    """Validated policy/scenario benchmark matrix, defaulting to 25,000 requests."""

    model_config = ConfigDict(extra="forbid", strict=True)

    requests_per_scenario: int = Field(default=1000, ge=1)
    seed: int = Field(default=42, ge=0)
    policies: list[PolicyType] = Field(default_factory=lambda: list(PolicyType))
    scenarios: list[ScenarioType] = Field(default_factory=lambda: list(ScenarioType))
    hardware_profile: str = "rtx4090-24gb"
    model_id: str = "llama-3-8b"
    max_batch_size: int = Field(default=32, ge=1)
    hardware_parameters: dict[str, ProvenanceValue] = Field(default_factory=dict)

    @field_validator("policies", mode="before")
    @classmethod
    def parse_policies(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        return [item if isinstance(item, PolicyType) else PolicyType(str(item)) for item in value]

    @field_validator("scenarios", mode="before")
    @classmethod
    def parse_scenarios(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        return [
            item if isinstance(item, ScenarioType) else ScenarioType(str(item)) for item in value
        ]

    @field_validator("hardware_profile")
    @classmethod
    def known_hardware(cls, value: str) -> str:
        if value not in HARDWARE_PROFILES:
            raise ValueError(f"unsupported hardware_profile {value!r}")
        return value

    @field_validator("model_id")
    @classmethod
    def known_model(cls, value: str) -> str:
        if value not in MODEL_ARCHITECTURES:
            raise ValueError(f"unsupported model_id {value!r}")
        return value

    @property
    def total_requests(self) -> int:
        return self.requests_per_scenario * len(self.policies) * len(self.scenarios)


def _read_yaml(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as stream:
            return yaml.safe_load(stream)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Could not read YAML configuration {path}: {exc}") from exc


def load_config(path: str | Path) -> SimulationConfig:
    """Parse a single simulation YAML file and wrap boundary errors consistently."""
    config_path = Path(path)
    raw = _read_yaml(config_path)
    try:
        return SimulationConfig.model_validate(raw or {})
    except Exception as exc:
        raise ConfigurationError(f"Invalid simulation config {config_path}: {exc}") from exc


def load_benchmark_config(path: str | Path) -> BenchmarkMatrixConfig:
    """Parse a benchmark matrix YAML file."""
    config_path = Path(path)
    raw = _read_yaml(config_path)
    try:
        return BenchmarkMatrixConfig.model_validate(raw or {})
    except Exception as exc:
        raise ConfigurationError(f"Invalid benchmark config {config_path}: {exc}") from exc
