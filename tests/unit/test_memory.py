from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from multilora_sim.core.enums import MemoryTier
from multilora_sim.core.exceptions import MemoryAllocationError
from multilora_sim.memory.unified_pool import UnifiedPagePool


def test_page_conservation_and_tier_migration() -> None:
    pool = UnifiedPagePool(total_pages=8, page_size_mib=1.0, cpu_capacity_pages=8)
    pool.allocate_kv("r1", 3)
    pool.load_adapter("a", "base-1", pages=2, source_tier=MemoryTier.COLD)
    assert pool.used_kv_pages == 3 and pool.used_adapter_pages == 2
    pool.release_kv("r1")
    assert pool.invariant_holds()
    pool.load_adapter("a", "base-1", pages=2, source_tier=MemoryTier.CPU)
    assert pool.adapter_tier("a", "base-1") == MemoryTier.HBM
    pool.evict_adapter("a", "base-1")
    assert pool.adapter_tier("a", "base-1") in {MemoryTier.CPU, MemoryTier.COLD}
    assert pool.invariant_holds()


def test_prefix_cache_composite_key_prevents_tenant_or_revision_leaks() -> None:
    pool = UnifiedPagePool(total_pages=8)
    pool.cache_prefix("tenant-a", "base-1", "same-prompt", {"kv": "A"})
    assert pool.get_prefix("tenant-a", "base-1", "same-prompt") == {"kv": "A"}
    assert pool.get_prefix("tenant-b", "base-1", "same-prompt") is None
    assert pool.get_prefix("tenant-a", "base-2", "same-prompt") is None


@given(
    st.lists(
        st.tuples(st.integers(min_value=0, max_value=5), st.booleans()), min_size=1, max_size=80
    )
)
@settings(max_examples=35, deadline=None)
def test_pool_conserves_pages_under_allocation_and_release(ops: list[tuple[int, bool]]) -> None:
    pool = UnifiedPagePool(total_pages=12, page_size_mib=1.0)
    for index, (tokens, allocate) in enumerate(ops):
        request_id = f"r{index % 6}"
        if allocate:
            try:
                pool.allocate_kv(request_id, tokens)
            except MemoryAllocationError:
                continue
        else:
            pool.release_kv(request_id)
        assert pool.invariant_holds()
        assert pool.used_kv_pages + pool.used_adapter_pages + pool.free_pages == pool.total_pages


def test_pool_validation_capacity_protection_and_empty_backing_tiers() -> None:
    from multilora_sim.core.exceptions import MemoryAllocationError

    pool = UnifiedPagePool(
        total_pages=2, page_size_mib=1.0, cpu_capacity_pages=0, cold_capacity_pages=0
    )
    assert pool.page_count_for_tokens(17) == 2
    assert pool.evict_adapter("absent", "base") == 0
    with pytest.raises(ValueError):
        pool.page_count_for_tokens(-1)
    with pytest.raises(ValueError):
        pool.allocate_kv("r", -1)
    with pytest.raises(ValueError):
        pool.load_adapter("a", "base", pages=0)
    with pytest.raises(MemoryAllocationError):
        pool.load_adapter("a", "base", pages=3)
    pool.load_adapter("a", "base", pages=2, source_tier=MemoryTier.HBM)
    assert pool.load_adapter("a", "base", pages=2, source_tier=MemoryTier.HBM) is False
    with pytest.raises(MemoryAllocationError):
        pool.allocate_kv("r", 1, protected_adapter=("a", "base"))
    assert pool.evict_adapter("a", "base") == 2
    assert pool.adapter_tier("a", "base") is None
    with pytest.raises(ValueError):
        pool.cache_prefix("", "base", "hash", {})
    pool.assert_invariants()
    pool.clear()
    assert pool.peak_hbm_utilization == 0.0


def test_lfu_and_shift_aware_eviction_choose_expected_victims() -> None:
    lfu = UnifiedPagePool(total_pages=3, eviction_policy="lfu")
    lfu.load_adapter("a", "base", pages=1, source_tier=MemoryTier.HBM, now_ms=0)
    lfu.load_adapter("b", "base", pages=1, source_tier=MemoryTier.HBM, now_ms=1)
    lfu.load_adapter("a", "base", pages=1, source_tier=MemoryTier.HBM, now_ms=2)
    lfu.allocate_kv("r", 2)
    assert lfu.adapter_tier("a", "base") == MemoryTier.HBM
    assert lfu.adapter_tier("b", "base") == MemoryTier.CPU

    shift = UnifiedPagePool(total_pages=3, eviction_policy="shift_aware")
    shift.load_adapter("a", "base", pages=1, source_tier=MemoryTier.HBM, now_ms=0)
    shift.load_adapter("b", "base", pages=1, source_tier=MemoryTier.HBM, now_ms=1)
    shift.mark_declining({"a"})
    shift.allocate_kv("r", 2)
    assert (
        shift.adapter_tier("a", "base") == MemoryTier.CPU
        or shift.adapter_tier("a", "base") == MemoryTier.COLD
    )
    assert shift.adapter_tier("b", "base") == MemoryTier.HBM
