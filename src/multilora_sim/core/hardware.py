"""Provenance-tagged architecture arithmetic and hardware profiles.

Architecture-derived values are exact for the listed configurations. Throughput and
transfer settings are explicit analytical floors or empirical calibration points; they
are not claims of measured performance on every host.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from multilora_sim.core.enums import ParameterProvenance

MIB_BYTES = 1024**2
MIB_BYTES_PROVENANCE = ParameterProvenance.ANALYTICAL
MIB_BYTES_SOURCE = "Binary unit definition: 1 MiB = 2**20 bytes"
GIB_BYTES = 1024**3
GIB_BYTES_PROVENANCE = ParameterProvenance.ANALYTICAL
GIB_BYTES_SOURCE = "Binary unit definition: 1 GiB = 2**30 bytes"


@dataclass(frozen=True, slots=True)
class ModelArchitecture:
    """Transformer dimensions with one provenance record for all architecture fields."""

    model_id: str
    layers: int
    hidden_size: int
    kv_heads: int
    head_dim: int
    intermediate_size: int
    dtype_bytes: int = 2
    provenance: ParameterProvenance = ParameterProvenance.ANALYTICAL
    source: str = "Published model architecture configuration; FP16/BF16 element size is 2 bytes"


MODEL_ARCHITECTURES: dict[str, ModelArchitecture] = {
    "llama-2-7b": ModelArchitecture("llama-2-7b", 32, 4096, 32, 128, 11008),
    "llama-3-8b": ModelArchitecture("llama-3-8b", 32, 4096, 8, 128, 14336),
    "qwen2.5-7b": ModelArchitecture("qwen2.5-7b", 28, 3584, 4, 128, 18944),
}


class ProvenanceValue(BaseModel):
    """Numeric configuration value accompanied by provenance and a human-readable source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: float
    provenance: ParameterProvenance
    source: str = Field(min_length=1)


class HardwareProfile(BaseModel):
    """GPU and adapter-transfer calibration profile; every scalar is tagged."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    name: str
    total_vram_gib: ProvenanceValue
    gpu_memory_utilization: ProvenanceValue
    base_weights_gib: ProvenanceValue
    hbm_bandwidth_gib_s: ProvenanceValue
    pcie_bandwidth_bytes_per_ms: ProvenanceValue
    empirical_host_fetch_reference_bytes: ProvenanceValue
    empirical_host_fetch_reference_ms: ProvenanceValue
    empirical_host_fetch_min_ms: ProvenanceValue
    empirical_host_fetch_max_ms: ProvenanceValue
    cold_storage_latency_ms: ProvenanceValue
    prefill_tokens_per_second: ProvenanceValue
    decode_efficiency: ProvenanceValue
    model_weight_bytes: ProvenanceValue
    sgmv_ms_per_distinct_adapter: ProvenanceValue
    decode_tokens_overhead_ms: ProvenanceValue
    effective_pcie_bytes_per_ms: ProvenanceValue

    @property
    def usable_pool_mib(self) -> float:
        """Return analytical HBM pool available after the base model reservation."""
        return calculate_usable_pool_mib(
            self.total_vram_gib.value,
            self.gpu_memory_utilization.value,
            self.base_weights_gib.value,
        )


def _value(value: float, provenance: ParameterProvenance, source: str) -> ProvenanceValue:
    return ProvenanceValue(value=value, provenance=provenance, source=source)


_ANALYTICAL = ParameterProvenance.ANALYTICAL
_THEORETICAL = ParameterProvenance.THEORETICAL_FLOOR
_EMPIRICAL = ParameterProvenance.EMPIRICAL_RANGE


def _profile(name: str, vram: float, base: float, bandwidth: float) -> HardwareProfile:
    analytical_source = "GPU product specification and configured base-weight reservation"
    return HardwareProfile(
        name=name,
        total_vram_gib=_value(vram, _ANALYTICAL, analytical_source),
        gpu_memory_utilization=_value(0.90, _ANALYTICAL, "Configured utilization fraction"),
        base_weights_gib=_value(base, _ANALYTICAL, analytical_source),
        hbm_bandwidth_gib_s=_value(
            bandwidth,
            _THEORETICAL,
            "Vendor peak-memory-bandwidth specification; idealized upper bound",
        ),
        pcie_bandwidth_bytes_per_ms=_value(
            64_000_000.0, _THEORETICAL, "PCIe one-direction 64 GB/s bandwidth floor; decimal bytes"
        ),
        empirical_host_fetch_reference_bytes=_value(
            200_000_000.0, _EMPIRICAL, "Approximate adapter transfer reference size (decimal bytes)"
        ),
        empirical_host_fetch_reference_ms=_value(
            20.0, _EMPIRICAL, "Representative 10–40 ms end-to-end host-fetch range midpoint"
        ),
        empirical_host_fetch_min_ms=_value(
            10.0, _EMPIRICAL, "Reported end-to-end host-fetch range lower calibration point"
        ),
        empirical_host_fetch_max_ms=_value(
            40.0, _EMPIRICAL, "Reported end-to-end host-fetch range upper calibration point"
        ),
        cold_storage_latency_ms=_value(
            100.0,
            _EMPIRICAL,
            "Configurable asynchronous object-storage/disk load range: 100–500 ms",
        ),
        prefill_tokens_per_second=_value(
            30_000.0, _EMPIRICAL, "Configurable illustrative prefill throughput calibration"
        ),
        decode_efficiency=_value(
            0.65, _EMPIRICAL, "Decode typically reaches 50–80% of the theoretical bandwidth floor"
        ),
        model_weight_bytes=_value(
            15.2 * GIB_BYTES, _ANALYTICAL, "FP16/BF16 base-weight reservation from the preset"
        ),
        sgmv_ms_per_distinct_adapter=_value(
            0.06,
            _EMPIRICAL,
            "Configurable per-distinct-adapter SGMV iteration overhead calibration",
        ),
        decode_tokens_overhead_ms=_value(
            0.01, _EMPIRICAL, "Non-bandwidth decode kernel/launch latency floor"
        ),
        effective_pcie_bytes_per_ms=_value(
            48_000.0,
            _EMPIRICAL,
            "Effective bidirectional transfer rate after setup/transport overhead",
        ),
    )


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "t4-16gb": _profile("t4-16gb", 16.0, 6.0, 320.0),
    "rtx4090-24gb": _profile("rtx4090-24gb", 24.0, 15.2, 1008.0),
    "l4-24gb": _profile("l4-24gb", 24.0, 15.2, 300.0),
    "a100-40gb": _profile("a100-40gb", 40.0, 15.2, 1555.0),
}


def get_hardware_profile(name: str) -> HardwareProfile:
    """Return an independent validated hardware profile by canonical key."""
    try:
        return HARDWARE_PROFILES[name].model_copy(deep=True)
    except KeyError:
        raise KeyError(f"Unknown hardware profile: {name}") from None


def calculate_kv_bytes_per_token(model: ModelArchitecture) -> int:
    """Calculate the exact key-plus-value cache bytes for one sequence token."""
    return 2 * model.layers * model.kv_heads * model.head_dim * model.dtype_bytes


def calculate_adapter_mib(
    model: ModelArchitecture, rank: int, scope: Literal["attention", "all"] = "all"
) -> float:
    """Calculate LoRA adapter size for attention-only or all seven projections."""
    if rank <= 0:
        raise ValueError("rank must be positive")
    attention_params = 2 * (model.hidden_size + model.hidden_size) + 2 * (
        model.hidden_size + model.kv_heads * model.head_dim
    )
    mlp_params = 3 * (model.hidden_size + model.intermediate_size)
    params_per_rank_layer = attention_params + (mlp_params if scope == "all" else 0)
    return params_per_rank_layer * rank * model.layers * model.dtype_bytes / MIB_BYTES


def calculate_usable_pool_mib(
    total_vram_gib: float, gpu_memory_utilization: float, base_weights_gib: float
) -> float:
    """Calculate the analytical unified pool in binary MiB."""
    if total_vram_gib <= 0 or not 0 < gpu_memory_utilization <= 1 or base_weights_gib < 0:
        raise ValueError("invalid GPU capacity or utilization")
    available_gib = total_vram_gib * gpu_memory_utilization - base_weights_gib
    if available_gib < 0:
        raise ValueError("base weights exceed the configured usable VRAM")
    return available_gib * 1024.0
