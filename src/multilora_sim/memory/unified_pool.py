"""Shared HBM page accounting, adapter cache tiers, and isolated prefix cache."""

from __future__ import annotations

import math
from typing import Any, Literal

from multilora_sim.core.enums import MemoryTier
from multilora_sim.core.exceptions import MemoryAllocationError
from multilora_sim.core.models import AdapterSlot

AdapterKey = tuple[str, str]
PrefixCacheKey = tuple[str, str, str]


class UnifiedPagePool:
    """Unified HBM allocator for request KV pages and resident adapter pages.

    CPU and cold adapter tiers are modeled as bounded backing stores. Prefix KV values
    are isolated by `(adapter_id, base_model_revision, prefix_token_hash)` rather than
    token hash alone.
    """

    def __init__(
        self,
        total_pages: int,
        page_size_mib: float = 1.0,
        page_size_tokens: int = 16,
        cpu_capacity_pages: int | None = None,
        cold_capacity_pages: int | None = None,
        eviction_policy: Literal["lru", "lfu", "shift_aware"] = "lru",
    ) -> None:
        if total_pages < 1 or page_size_mib <= 0 or page_size_tokens < 1:
            raise ValueError("pool capacity and page geometry must be positive")
        self.total_pages = total_pages
        self.page_size_mib = page_size_mib
        self.page_size_tokens = page_size_tokens
        self.cpu_capacity_pages = (
            cpu_capacity_pages if cpu_capacity_pages is not None else total_pages * 4
        )
        self.cold_capacity_pages = (
            cold_capacity_pages if cold_capacity_pages is not None else total_pages * 16
        )
        if self.cpu_capacity_pages < 0 or self.cold_capacity_pages < 0:
            raise ValueError("backing tier capacities cannot be negative")
        self.eviction_policy = eviction_policy
        self._kv_allocations: dict[str, int] = {}
        self._adapters: dict[AdapterKey, AdapterSlot] = {}
        self._cpu_adapters: dict[AdapterKey, int] = {}
        self._cold_adapters: dict[AdapterKey, int] = {}
        self._prefix_cache: dict[PrefixCacheKey, Any] = {}
        self._clock = 0
        self._peak_used_pages = 0
        self._declining_adapters: set[str] = set()

    @property
    def used_kv_pages(self) -> int:
        return sum(self._kv_allocations.values())

    @property
    def used_adapter_pages(self) -> int:
        return sum(slot.pages for slot in self._adapters.values())

    @property
    def free_pages(self) -> int:
        return self.total_pages - self.used_kv_pages - self.used_adapter_pages

    @property
    def resident_adapter_keys(self) -> set[AdapterKey]:
        return set(self._adapters)

    @property
    def hbm_utilization(self) -> float:
        return (self.total_pages - self.free_pages) / self.total_pages

    @property
    def peak_hbm_utilization(self) -> float:
        """Maximum HBM page utilization observed since construction or clear."""
        return self._peak_used_pages / self.total_pages

    def page_count_for_tokens(self, token_count: int) -> int:
        """Round a token reservation up to the pool's page size."""
        if token_count < 0:
            raise ValueError("token_count cannot be negative")
        return math.ceil(token_count / self.page_size_tokens) if token_count else 0

    def allocate_kv(
        self,
        request_id: str,
        pages: int,
        protected_adapter: AdapterKey | None = None,
        protected_adapters: set[AdapterKey] | None = None,
    ) -> None:
        """Allocate exactly `pages` KV pages, optionally protecting active adapters."""
        if pages < 0:
            raise ValueError("pages cannot be negative")
        current = self._kv_allocations.get(request_id, 0)
        delta = pages - current
        if delta > 0:
            protected = set(protected_adapters or set())
            if protected_adapter is not None:
                protected.add(protected_adapter)
            self._make_hbm_space(delta, protected=protected)
        if pages:
            self._kv_allocations[request_id] = pages
        else:
            self._kv_allocations.pop(request_id, None)
        self._assert_invariant()

    def reserve_kv_tokens(
        self,
        request_id: str,
        token_count: int,
        protected_adapter: AdapterKey | None = None,
        protected_adapters: set[AdapterKey] | None = None,
    ) -> int:
        """Reserve enough KV pages for tokens while keeping active adapters resident."""
        pages = self.page_count_for_tokens(token_count)
        self.allocate_kv(
            request_id,
            pages,
            protected_adapter=protected_adapter,
            protected_adapters=protected_adapters,
        )
        return pages

    def release_kv(self, request_id: str) -> int:
        """Release all KV pages assigned to one request and return the count."""
        released = self._kv_allocations.pop(request_id, 0)
        self._assert_invariant()
        return released

    def load_adapter(
        self,
        adapter_id: str,
        base_model_revision: str,
        pages: int,
        source_tier: MemoryTier = MemoryTier.COLD,
        now_ms: float = 0.0,
        protected_adapters: set[AdapterKey] | None = None,
    ) -> bool:
        """Promote adapter into HBM; return True on a transfer/cache miss."""
        if pages < 1:
            raise ValueError("adapter pages must be positive")
        key = (adapter_id, base_model_revision)
        self._clock += 1
        resident = self._adapters.get(key)
        if resident is not None:
            resident.hits += 1
            resident.last_used_ms = now_ms
            resident.updated_at = resident.updated_at
            return False
        previous_pages = self._cpu_adapters.get(key, self._cold_adapters.get(key, pages))
        required = max(pages, previous_pages)
        self._make_hbm_space(required, protected=protected_adapters or set())
        self._cpu_adapters.pop(key, None)
        self._cold_adapters.pop(key, None)
        self._adapters[key] = AdapterSlot(
            adapter_id=adapter_id,
            base_model_revision=base_model_revision,
            pages=required,
            tier=MemoryTier.HBM,
            last_used_ms=now_ms,
            hits=0,
            metadata={"source_tier": source_tier.value},
        )
        self._assert_invariant()
        return source_tier != MemoryTier.HBM or resident is None

    def evict_adapter(
        self,
        adapter_id: str,
        base_model_revision: str,
        target_tier: MemoryTier | None = None,
    ) -> int:
        """Move one HBM adapter to CPU/cold backing, or drop it if backing is full."""
        key = (adapter_id, base_model_revision)
        slot = self._adapters.pop(key, None)
        if slot is None:
            return 0
        tier = target_tier or self._choose_backing_tier(slot)
        if tier == MemoryTier.CPU and self._cpu_used_pages + slot.pages <= self.cpu_capacity_pages:
            self._cpu_adapters[key] = slot.pages
        elif (
            tier == MemoryTier.COLD
            and self._cold_used_pages + slot.pages <= self.cold_capacity_pages
        ):
            self._cold_adapters[key] = slot.pages
        elif self._cpu_used_pages + slot.pages <= self.cpu_capacity_pages:
            self._cpu_adapters[key] = slot.pages
        elif self._cold_used_pages + slot.pages <= self.cold_capacity_pages:
            self._cold_adapters[key] = slot.pages
        self._assert_invariant()
        return slot.pages

    def adapter_tier(self, adapter_id: str, base_model_revision: str) -> MemoryTier | None:
        """Return an adapter's current HBM/CPU/cold tier, if it is in the cache."""
        key = (adapter_id, base_model_revision)
        if key in self._adapters:
            return MemoryTier.HBM
        if key in self._cpu_adapters:
            return MemoryTier.CPU
        if key in self._cold_adapters:
            return MemoryTier.COLD
        return None

    def adapter_pages(self, adapter_id: str, base_model_revision: str) -> int:
        """Return the page size recorded for an adapter across cache tiers."""
        key = (adapter_id, base_model_revision)
        slot = self._adapters.get(key)
        if slot is not None:
            return slot.pages
        return self._cpu_adapters.get(key, self._cold_adapters.get(key, 0))

    def mark_declining(self, adapter_ids: set[str]) -> None:
        """Mark adapters whose share is declining for shift-aware eviction."""
        self._declining_adapters = set(adapter_ids)

    def cache_prefix(
        self,
        adapter_id: str,
        base_model_revision: str,
        prefix_token_hash: str,
        state: Any,
    ) -> None:
        """Store a prefix state under the tenant-, revision-, and prefix-specific key."""
        if not adapter_id or not base_model_revision or not prefix_token_hash:
            raise ValueError("adapter, base revision, and prefix hash are required")
        key: PrefixCacheKey = (adapter_id, base_model_revision, prefix_token_hash)
        self._prefix_cache[key] = state

    def get_prefix(
        self, adapter_id: str, base_model_revision: str, prefix_token_hash: str
    ) -> Any | None:
        """Fetch an isolated prefix state using the full composite cache key."""
        key: PrefixCacheKey = (adapter_id, base_model_revision, prefix_token_hash)
        return self._prefix_cache.get(key)

    def kv_pages(self, request_id: str) -> int:
        """Return the exact current KV reservation for a request."""
        return self._kv_allocations.get(request_id, 0)

    def assert_invariants(self) -> None:
        """Raise if the HBM page-conservation invariant is broken."""
        self._assert_invariant()

    def invariant_holds(self) -> bool:
        """Return whether HBM page accounting is conserved and nonnegative."""
        return (
            self.used_kv_pages >= 0
            and self.used_adapter_pages >= 0
            and self.free_pages >= 0
            and self.used_kv_pages + self.used_adapter_pages + self.free_pages == self.total_pages
        )

    def _assert_invariant(self) -> None:
        if not self.invariant_holds():
            raise MemoryAllocationError("HBM page conservation invariant violated")
        self._peak_used_pages = max(
            self._peak_used_pages, self.used_kv_pages + self.used_adapter_pages
        )

    def _make_hbm_space(
        self, required_pages: int, protected: set[AdapterKey] | None = None
    ) -> None:
        if required_pages > self.total_pages:
            raise MemoryAllocationError(
                f"request for {required_pages} pages exceeds total pool capacity {self.total_pages}"
            )
        while self.free_pages < required_pages:
            protected_keys = protected or set()
            candidates = [key for key in self._adapters if key not in protected_keys]
            if not candidates:
                raise MemoryAllocationError(
                    f"cannot allocate {required_pages} HBM pages; {self.free_pages} remain free"
                )
            victim = self._select_victim(candidates)
            self.evict_adapter(*victim)
        self._assert_invariant()

    def _select_victim(self, candidates: list[AdapterKey]) -> AdapterKey:
        if self.eviction_policy == "lfu":
            return min(
                candidates,
                key=lambda key: (self._adapters[key].hits, self._adapters[key].last_used_ms),
            )
        if self.eviction_policy == "shift_aware":
            return max(
                candidates,
                key=lambda key: (
                    key[0] in self._declining_adapters,
                    -self._adapters[key].last_used_ms,
                ),
            )
        return min(candidates, key=lambda key: (self._adapters[key].last_used_ms, key))

    def _choose_backing_tier(self, slot: AdapterSlot) -> MemoryTier:
        if slot.adapter_id in self._declining_adapters:
            return MemoryTier.COLD
        if self._cpu_used_pages + slot.pages <= self.cpu_capacity_pages:
            return MemoryTier.CPU
        return MemoryTier.COLD

    @property
    def _cpu_used_pages(self) -> int:
        return sum(self._cpu_adapters.values())

    @property
    def _cold_used_pages(self) -> int:
        return sum(self._cold_adapters.values())

    def clear(self) -> None:
        """Release all active pages and cache entries, retaining pool geometry."""
        self._kv_allocations.clear()
        self._adapters.clear()
        self._cpu_adapters.clear()
        self._cold_adapters.clear()
        self._prefix_cache.clear()
        self._declining_adapters.clear()
        self._peak_used_pages = 0
        self._assert_invariant()
