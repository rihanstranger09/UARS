from __future__ import annotations

from multilora_sim.core.enums import RecoveryAction
from multilora_sim.core.models import InferenceRequest
from multilora_sim.engine.recovery import OnlineRecoveryEngine


def test_recovery_cost_selects_lower_cost_action_and_preserves_tokens() -> None:
    recovery = OnlineRecoveryEngine(prefill_tok_per_s=1000.0, effective_pcie_bytes_per_ms=64_000.0)
    small_kv = InferenceRequest(adapter_id="a", prompt_tokens=100, generated_tokens=10)
    action = recovery.choose_action(100, 10, current_kv_bytes=10_000_000)
    assert action == RecoveryAction.RECOMPUTE
    record = recovery.recover(small_kv, current_kv_bytes=10_000_000)
    assert record.action == RecoveryAction.RECOMPUTE
    assert small_kv.generated_tokens == 10
    assert record.generated_tokens_preserved == 10


def test_large_kv_prefers_offload() -> None:
    recovery = OnlineRecoveryEngine(prefill_tok_per_s=100.0, effective_pcie_bytes_per_ms=64_000.0)
    assert (
        recovery.choose_action(500, 100, current_kv_bytes=100_000_000) == RecoveryAction.CPU_OFFLOAD
    )


def test_recovery_validation_and_pool_release() -> None:
    import pytest

    from multilora_sim.memory.unified_pool import UnifiedPagePool

    with pytest.raises(ValueError):
        OnlineRecoveryEngine(prefill_tok_per_s=0, effective_pcie_bytes_per_ms=1)
    engine = OnlineRecoveryEngine(1000.0, 64_000.0)
    with pytest.raises(ValueError):
        engine.costs_ms(-1, 0, 0)
    pool = UnifiedPagePool(total_pages=4, page_size_tokens=1)
    request = InferenceRequest(generated_tokens=2)
    pool.allocate_kv(str(request.id), 1)
    record = engine.recover(request, current_kv_bytes=10_000_000, pool=pool)
    assert record.generated_tokens_preserved == 2
    assert pool.used_kv_pages == 0
    assert request.prompt_tokens == 34
    assert request.recovery_count == 1
