"""Roofline latency and provenance-tagged transfer estimates."""

from __future__ import annotations

from typing import Literal

from multilora_sim.core.enums import MemoryTier, ParameterProvenance
from multilora_sim.core.hardware import GIB_BYTES, MIB_BYTES, HardwareProfile

TransferMode = Literal["empirical", "theoretical_floor"]


class LatencyModel:
    """First-principles latency estimator with configurable empirical coefficients."""

    def __init__(
        self, hardware: HardwareProfile, cold_storage_latency_ms: float | None = None
    ) -> None:
        self.hardware = hardware
        self.cold_storage_latency_ms = (
            cold_storage_latency_ms
            if cold_storage_latency_ms is not None
            else hardware.cold_storage_latency_ms.value
        )

    def prefill_time_ms(self, prefill_tokens: int) -> float:
        if prefill_tokens < 0:
            raise ValueError("prefill_tokens cannot be negative")
        return prefill_tokens / self.hardware.prefill_tokens_per_second.value * 1000.0

    def adapter_transfer_ms(
        self, adapter_mib: float, source_tier: MemoryTier, mode: TransferMode = "empirical"
    ) -> float:
        """Return HBM, host-DMA floor/empirical, or cold-store load latency in ms."""
        if adapter_mib < 0:
            raise ValueError("adapter_mib cannot be negative")
        if source_tier == MemoryTier.HBM:
            return 0.0
        if source_tier == MemoryTier.CPU:
            adapter_bytes = adapter_mib * MIB_BYTES
            if mode == "theoretical_floor":
                return adapter_bytes / self.hardware.pcie_bandwidth_bytes_per_ms.value
            reference_bytes = self.hardware.empirical_host_fetch_reference_bytes.value
            reference_ms = self.hardware.empirical_host_fetch_reference_ms.value
            scaled = adapter_bytes / reference_bytes * reference_ms
            return min(
                self.hardware.empirical_host_fetch_max_ms.value,
                max(self.hardware.empirical_host_fetch_min_ms.value, scaled),
            )
        return self.cold_storage_latency_ms

    def transfer_provenance(
        self, source_tier: MemoryTier, mode: TransferMode = "empirical"
    ) -> ParameterProvenance:
        if source_tier == MemoryTier.HBM:
            return ParameterProvenance.ANALYTICAL
        if source_tier == MemoryTier.CPU and mode == "theoretical_floor":
            return ParameterProvenance.THEORETICAL_FLOOR
        return ParameterProvenance.EMPIRICAL_RANGE

    def iteration_time_ms(
        self,
        prefill_tokens: int,
        decode_tokens: int,
        active_kv_mib: float,
        num_distinct_adapters: int,
    ) -> float:
        """Combine chunked-prefill compute, decode roofline, active KV reads, and SGMV."""
        if decode_tokens < 0 or active_kv_mib < 0 or num_distinct_adapters < 0:
            raise ValueError("iteration inputs cannot be negative")
        prefill_ms = self.prefill_time_ms(prefill_tokens)
        bandwidth_bytes_per_ms = self.hardware.hbm_bandwidth_gib_s.value * GIB_BYTES / 1000.0
        efficiency = self.hardware.decode_efficiency.value
        if not 0.5 <= efficiency <= 0.8:
            raise ValueError("decode efficiency must stay within the calibrated 0.5–0.8 range")
        base_floor_ms = self.hardware.model_weight_bytes.value / (
            bandwidth_bytes_per_ms * efficiency
        )
        decode_floor_ms = max(
            base_floor_ms,
            self.hardware.decode_tokens_overhead_ms.value * max(decode_tokens, 1),
        )
        kv_read_ms = active_kv_mib * MIB_BYTES / bandwidth_bytes_per_ms
        sgmv_ms = (
            num_distinct_adapters
            * self.hardware.sgmv_ms_per_distinct_adapter.value
            * max(decode_tokens, 1)
        )
        return prefill_ms + decode_floor_ms + kv_read_ms + sgmv_ms
