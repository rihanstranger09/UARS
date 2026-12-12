"""Slotted simulation-loop state and validated outbound report DTOs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from multilora_sim.core.enums import MemoryTier, RecoveryAction, RequestStatus


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(slots=True, kw_only=True)
class BaseEntity:
    """Low-overhead lineage fields shared by hot domain entities."""

    id: UUID = field(default_factory=uuid4)
    created_at: datetime = field(default_factory=_utc_now)
    updated_at: datetime = field(default_factory=_utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class InferenceRequest(BaseEntity):
    """Mutable request state used by the event loop; deliberately not a Pydantic model."""

    adapter_id: str = "adapter-0"
    prompt_tokens: int = 32
    actual_output_tokens: int = 16
    arrival_time_ms: float = 0.0
    tenant_id: str | None = None
    base_model_revision: str = "base-v1"
    prefix_token_hash: str = ""
    predicted_output_tokens: int = 0
    uncertainty_q: float = 0.0
    slo_ttft_ms: float = 500.0
    slo_tbt_ms: float = 100.0
    generated_tokens: int = 0
    prefill_remaining_tokens: int = 0
    status: RequestStatus = RequestStatus.QUEUED
    adapter_initial_tier: str = "hbm"
    adapter_fetch_wait_ms: float = 0.0
    reserved_tokens: int = 0
    recovery_count: int = 0
    first_token_time_ms: float | None = None
    completion_time_ms: float | None = None
    last_token_time_ms: float | None = None
    ideal_service_ms: float = 1.0
    load_ready_time_ms: float = 0.0

    def copy_for_run(self) -> InferenceRequest:
        """Copy immutable workload inputs while resetting state mutated by one policy run."""
        return InferenceRequest(
            id=self.id,
            created_at=self.created_at,
            updated_at=self.updated_at,
            metadata=dict(self.metadata),
            adapter_id=self.adapter_id,
            prompt_tokens=self.prompt_tokens,
            actual_output_tokens=self.actual_output_tokens,
            arrival_time_ms=self.arrival_time_ms,
            tenant_id=self.tenant_id,
            base_model_revision=self.base_model_revision,
            prefix_token_hash=self.prefix_token_hash,
            predicted_output_tokens=self.predicted_output_tokens,
            uncertainty_q=self.uncertainty_q,
            slo_ttft_ms=self.slo_ttft_ms,
            slo_tbt_ms=self.slo_tbt_ms,
            adapter_initial_tier=self.adapter_initial_tier,
            ideal_service_ms=self.ideal_service_ms,
        )


@dataclass(slots=True)
class AdapterSpec(BaseEntity):
    adapter_id: str = "adapter-0"
    base_model_revision: str = "base-v1"
    rank: int = 16
    adapter_mib: float = 0.0
    provenance: str = "analytical"
    source: str = "LoRA parameter-count arithmetic"


@dataclass(slots=True)
class AdapterSlot(BaseEntity):
    adapter_id: str = "adapter-0"
    base_model_revision: str = "base-v1"
    pages: int = 1
    tier: MemoryTier = MemoryTier.HBM
    last_used_ms: float = 0.0
    hits: int = 0


@dataclass(slots=True)
class BatchIteration(BaseEntity):
    index: int = 0
    start_time_ms: float = 0.0
    step_time_ms: float = 0.0
    request_ids: list[str] = field(default_factory=list)
    prefill_tokens: int = 0
    decode_tokens: int = 0
    distinct_adapters: int = 0


@dataclass(slots=True)
class RecoveryRecord(BaseEntity):
    request_id: str = ""
    action: RecoveryAction = RecoveryAction.RECOMPUTE
    recompute_cost_ms: float = 0.0
    cpu_offload_cost_ms: float = 0.0
    generated_tokens_preserved: int = 0
    current_kv_bytes: int = 0


@dataclass(slots=True)
class DriftEvent(BaseEntity):
    tvd: float = 0.0
    jsd: float = 0.0
    declining_adapters: list[str] = field(default_factory=list)
    cooldown_remaining: int = 0


@dataclass(slots=True)
class SchedulerContext:
    """Normalized scheduler inputs derived from current pool and drift state."""

    resident_adapters: set[tuple[str, str]] = field(default_factory=set)
    reserved_mib_by_request: dict[str, float] = field(default_factory=dict)
    pool_mib: float = 1.0
    drift_active: bool = False
    warm_affinity: float = 0.0
    declining_adapters: set[str] = field(default_factory=set)


@dataclass(slots=True)
class RequestResult:
    request_id: str
    adapter_id: str
    arrival_time_ms: float
    first_token_time_ms: float
    completion_time_ms: float
    generated_tokens: int
    ideal_service_ms: float
    e2e_ms: float
    slo_ttft_ms: float
    slo_ttft_met: bool
    adapter_fetch_wait_ms: float = 0.0
    slo_tbt_ms: float = 100.0
    recovery_count: int = 0
    reserved_mib: float = 0.0

    @property
    def ttft_ms(self) -> float:
        return self.first_token_time_ms - self.arrival_time_ms

    @property
    def itl_ms(self) -> float:
        return (self.completion_time_ms - self.first_token_time_ms) / max(
            self.generated_tokens - 1, 1
        )

    @property
    def tbt_slo_met(self) -> bool:
        return self.itl_ms <= self.slo_tbt_ms


@dataclass(slots=True)
class SimulationRun:
    policy: str
    scenario: str
    results: list[RequestResult] = field(default_factory=list)
    metrics: dict[str, float | int] = field(default_factory=dict)
    duration_ms: float = 0.0
    prefill_chunks: int = 0
    iterations: list[BatchIteration] = field(default_factory=list)
    recovery_records: list[RecoveryRecord] = field(default_factory=list)
    drift_events: list[DriftEvent] = field(default_factory=list)
    adapter_cache_hits: int = 0
    adapter_cache_misses: int = 0
    prefix_cache_hits: int = 0
    pcie_swap_bytes: int = 0


class SimulationSummary(BaseModel):
    """Stable validated summary DTO for API and CLI reports."""

    model_config = ConfigDict(extra="forbid")

    policy: str
    scenario: str
    request_count: int = Field(ge=0)
    metrics: dict[str, float | int] = Field(default_factory=dict)
    seed: int = 0


class PolicyBenchmarkRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy: str
    scenario: str
    seed: int = 0
    request_count: int = Field(ge=0)
    metrics: dict[str, float | int] = Field(default_factory=dict)


class AblationRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variant: str
    evaluation_split: str
    seed: int
    scenario: str
    metrics: dict[str, float | int] = Field(default_factory=dict)
    weights: dict[str, float] = Field(default_factory=dict)


class QualityAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checks: dict[str, bool]
    warnings: list[str] = Field(default_factory=list)
