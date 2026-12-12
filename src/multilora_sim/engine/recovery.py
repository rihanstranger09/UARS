"""Calibrated M-LoRA-inspired recomputation versus CPU-KV-offload recovery."""

from __future__ import annotations

from abc import ABC, abstractmethod

from multilora_sim.core.enums import RecoveryAction, RequestStatus
from multilora_sim.core.models import InferenceRequest, RecoveryRecord
from multilora_sim.memory.unified_pool import UnifiedPagePool


class BaseRecoveryStrategy(ABC):
    """Polymorphic recovery contract for memory-pressure responses."""

    @abstractmethod
    def choose_action(
        self, prompt_tokens: int, generated_tokens: int, current_kv_bytes: int
    ) -> RecoveryAction:
        """Choose the lower-cost recovery action."""

    @abstractmethod
    def recover(
        self,
        request: InferenceRequest,
        current_kv_bytes: int,
        pool: UnifiedPagePool | None = None,
    ) -> RecoveryRecord:
        """Preserve output state and release the request's HBM allocation."""


class OnlineRecoveryEngine(BaseRecoveryStrategy):
    """Compare first-principles prefill recompute cost with round-trip PCIe KV transfer."""

    def __init__(self, prefill_tok_per_s: float, effective_pcie_bytes_per_ms: float) -> None:
        if prefill_tok_per_s <= 0 or effective_pcie_bytes_per_ms <= 0:
            raise ValueError("recovery bandwidths must be positive")
        self.prefill_tok_per_s = prefill_tok_per_s
        self.effective_pcie_bytes_per_ms = effective_pcie_bytes_per_ms
        self.records: list[RecoveryRecord] = []

    def costs_ms(
        self, prompt_tokens: int, generated_tokens: int, current_kv_bytes: int
    ) -> tuple[float, float]:
        if min(prompt_tokens, generated_tokens, current_kv_bytes) < 0:
            raise ValueError("recovery cost inputs cannot be negative")
        recompute = (prompt_tokens + generated_tokens) / self.prefill_tok_per_s * 1000.0
        offload = 2.0 * current_kv_bytes / self.effective_pcie_bytes_per_ms
        return recompute, offload

    def choose_action(
        self, prompt_tokens: int, generated_tokens: int, current_kv_bytes: int
    ) -> RecoveryAction:
        recompute, offload = self.costs_ms(prompt_tokens, generated_tokens, current_kv_bytes)
        return RecoveryAction.RECOMPUTE if recompute <= offload else RecoveryAction.CPU_OFFLOAD

    def recover(
        self,
        request: InferenceRequest,
        current_kv_bytes: int,
        pool: UnifiedPagePool | None = None,
    ) -> RecoveryRecord:
        """Record recovery, preserve generated output, and release its HBM KV reservation."""
        preserved = request.generated_tokens
        recompute, offload = self.costs_ms(
            request.prompt_tokens, request.generated_tokens, current_kv_bytes
        )
        action = RecoveryAction.RECOMPUTE if recompute <= offload else RecoveryAction.CPU_OFFLOAD
        if pool is not None:
            pool.release_kv(str(request.id))
        record = RecoveryRecord(
            request_id=str(request.id),
            action=action,
            recompute_cost_ms=recompute,
            cpu_offload_cost_ms=offload,
            generated_tokens_preserved=preserved,
            current_kv_bytes=current_kv_bytes,
        )
        request.recovery_count += 1
        request.status = RequestStatus.RECOVERING
        if action == RecoveryAction.RECOMPUTE:
            request.prompt_tokens += preserved
            request.prefill_remaining_tokens = request.prompt_tokens
        else:
            request.prefill_remaining_tokens = 0
        request.reserved_tokens = 0
        request.metadata["recovery_action"] = action.value
        self.records.append(record)
        return record
