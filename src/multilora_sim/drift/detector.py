"""Rolling-window adapter-share drift detection using TVD and base-2 JSD."""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Mapping, Sequence

from multilora_sim.core.models import DriftEvent


def _normalized(values: Sequence[float]) -> list[float]:
    if any(value < 0 for value in values):
        raise ValueError("probability masses cannot be negative")
    total = sum(values)
    if not values:
        return []
    if total == 0:
        return [1.0 / len(values)] * len(values)
    return [value / total for value in values]


def total_variation_distance(p: Sequence[float], q: Sequence[float]) -> float:
    """Return TVD = one-half L1 distance after normalizing probability masses."""
    if len(p) != len(q):
        raise ValueError("distributions must have the same dimension")
    if not p:
        return 0.0
    p_norm = _normalized(p)
    q_norm = _normalized(q)
    return 0.5 * sum(abs(left - right) for left, right in zip(p_norm, q_norm, strict=True))


def jensen_shannon_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """Return symmetric Jensen-Shannon divergence using base-2 logarithms."""
    if len(p) != len(q):
        raise ValueError("distributions must have the same dimension")
    if not p:
        return 0.0
    p_norm = _normalized(p)
    q_norm = _normalized(q)
    middle = [(left + right) / 2.0 for left, right in zip(p_norm, q_norm, strict=True)]

    def kl_base2(distribution: Sequence[float]) -> float:
        return sum(
            value * math.log2(value / mix)
            for value, mix in zip(distribution, middle, strict=True)
            if value > 0.0
        )

    return min(1.0, max(0.0, 0.5 * kl_base2(p_norm) + 0.5 * kl_base2(q_norm)))


class DistributionShiftDetector:
    """Compare a reference adapter-share distribution with a bounded rolling window."""

    def __init__(
        self,
        baseline_distribution: Mapping[str, float] | Sequence[float],
        window_size: int = 100,
        cooldown_events: int = 50,
        tvd_threshold: float = 0.25,
        jsd_threshold: float = 0.10,
    ) -> None:
        if window_size < 1 or cooldown_events < 0:
            raise ValueError("window_size must be positive and cooldown_events nonnegative")
        if not 0 <= tvd_threshold <= 1 or not 0 <= jsd_threshold <= 1:
            raise ValueError("drift thresholds must lie in [0, 1]")
        if isinstance(baseline_distribution, Mapping):
            self.adapter_ids = tuple(sorted(baseline_distribution))
            baseline = [float(baseline_distribution[key]) for key in self.adapter_ids]
        else:
            self.adapter_ids = tuple(
                f"adapter-{index}" for index in range(len(baseline_distribution))
            )
            baseline = [float(value) for value in baseline_distribution]
        if not self.adapter_ids:
            raise ValueError("baseline distribution cannot be empty")
        self._baseline = dict(zip(self.adapter_ids, _normalized(baseline), strict=True))
        self.window_size = window_size
        self.cooldown_events = cooldown_events
        self.tvd_threshold = tvd_threshold
        self.jsd_threshold = jsd_threshold
        self._window: deque[str] = deque(maxlen=window_size)
        self.cooldown_remaining = 0
        self.events: list[DriftEvent] = []
        self._declining_adapters: set[str] = set()
        self.last_tvd = 0.0
        self.last_jsd = 0.0

    @property
    def in_cooldown(self) -> bool:
        return self.cooldown_remaining > 0

    @property
    def declining_adapters(self) -> set[str]:
        return set(self._declining_adapters)

    @property
    def baseline_distribution(self) -> dict[str, float]:
        return dict(self._baseline)

    @property
    def current_distribution(self) -> dict[str, float]:
        if not self._window:
            return dict(self._baseline)
        counts = Counter(self._window)
        total = len(self._window)
        adapters = set(self._baseline) | set(counts)
        return {adapter: counts.get(adapter, 0) / total for adapter in sorted(adapters)}

    def observe(self, adapter_id: str) -> DriftEvent | None:
        """Add an arrival and emit one event when a configured divergence threshold trips."""
        if not adapter_id:
            raise ValueError("adapter_id cannot be empty")
        self._window.append(adapter_id)
        current = self.current_distribution
        adapters = sorted(set(self._baseline) | set(current))
        reference = [self._baseline.get(adapter, 0.0) for adapter in adapters]
        observed = [current.get(adapter, 0.0) for adapter in adapters]
        self.last_tvd = total_variation_distance(reference, observed)
        self.last_jsd = jensen_shannon_divergence(reference, observed)
        self._declining_adapters = {
            adapter
            for adapter in adapters
            if self._baseline.get(adapter, 0.0) > current.get(adapter, 0.0)
        }
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return None
        if len(self._window) < self.window_size:
            return None
        if self.last_tvd < self.tvd_threshold and self.last_jsd < self.jsd_threshold:
            return None
        self.cooldown_remaining = self.cooldown_events
        event = DriftEvent(
            tvd=self.last_tvd,
            jsd=self.last_jsd,
            declining_adapters=sorted(self._declining_adapters),
            cooldown_remaining=self.cooldown_remaining,
        )
        self.events.append(event)
        return event

    def reset(self) -> None:
        """Clear rolling history and drift state while preserving calibration."""
        self._window.clear()
        self.cooldown_remaining = 0
        self.events.clear()
        self._declining_adapters.clear()
        self.last_tvd = 0.0
        self.last_jsd = 0.0
