"""Uncertainty-Aware Request Scheduler with aging and drift adaptation."""

from __future__ import annotations

from multilora_sim.core.enums import PolicyType
from multilora_sim.core.models import DriftEvent, InferenceRequest, SchedulerContext
from multilora_sim.schedulers.base import BaseScheduler, register_scheduler


@register_scheduler(PolicyType.UARS)
class UARSScheduler(BaseScheduler):
    """Composite SLO urgency, anti-starvation, residency, memory, and uncertainty policy."""

    policy = PolicyType.UARS

    def __init__(
        self,
        w1: float = 1.5,
        w2: float = 2.0,
        w3: float = 1.0,
        w4: float = 1.2,
        aging_alpha: float = 2.0,
        warm_affinity: float = 0.0,
        use_drift_adaptation: bool = True,
        drift_cooldown: int = 50,
    ) -> None:
        if min(w1, w2, w3, w4, aging_alpha) < 0:
            raise ValueError("UARS weights and aging coefficient cannot be negative")
        if not 0.0 <= warm_affinity <= 1.0 or drift_cooldown < 0:
            raise ValueError("warm affinity must be in [0,1] and cooldown nonnegative")
        self.base_weights = (w1, w2, w3, w4)
        self.w1, self.w2, self.w3, self.w4 = self.base_weights
        self.aging_alpha = aging_alpha
        self.warm_affinity = warm_affinity
        self.use_drift_adaptation = use_drift_adaptation
        self.default_drift_cooldown = drift_cooldown
        self.drift_cooldown_remaining = 0
        self.drift_active = False
        self.declining_adapters: set[str] = set()

    def score(
        self,
        wait_ms: float,
        resident: bool,
        reserved_mib: float,
        uncertainty: float,
        slo_ttft_ms: float,
        pool_mib: float,
        warm: bool = False,
    ) -> float:
        """Calculate the dimensionless UARS priority score from normalized terms."""
        if slo_ttft_ms <= 0 or pool_mib <= 0:
            raise ValueError("SLO and memory pool must be positive")
        if wait_ms < 0 or reserved_mib < 0:
            raise ValueError("wait and memory reservations cannot be negative")
        uncertainty_q = min(max(uncertainty, 0.0), 1.0)
        urgency = wait_ms / slo_ttft_ms
        if wait_ms > slo_ttft_ms:
            urgency += self.aging_alpha * ((wait_ms - slo_ttft_ms) / slo_ttft_ms) ** 1.5
        affinity = 1.0 if resident else (self.warm_affinity if warm else 0.0)
        memory_pressure = min(reserved_mib / pool_mib, 1.0)
        return (
            self.w1 * urgency
            + self.w2 * affinity
            - self.w3 * memory_pressure
            - self.w4 * uncertainty_q
        )

    def rank(
        self,
        requests: list[InferenceRequest],
        now_ms: float,
        context: SchedulerContext | None = None,
    ) -> list[InferenceRequest]:
        context = context or SchedulerContext()
        self._sync_drift(context)

        def priority(request: InferenceRequest) -> tuple[float, float]:
            wait_ms = max(0.0, now_ms - request.arrival_time_ms)
            resident = (
                request.adapter_id,
                request.base_model_revision,
            ) in context.resident_adapters
            reserved = context.reserved_mib_by_request.get(str(request.id), 0.0)
            return (
                -self.score(
                    wait_ms,
                    resident,
                    reserved,
                    request.uncertainty_q,
                    request.slo_ttft_ms,
                    context.pool_mib,
                    warm=request.adapter_initial_tier == "cpu",
                ),
                request.arrival_time_ms,
            )

        return sorted(requests, key=priority)

    def on_drift(self, event: DriftEvent) -> None:
        """Apply the configured adaptive response to an observed share shift."""
        self.activate_drift(
            cooldown=max(event.cooldown_remaining, self.default_drift_cooldown),
            declining_adapters=set(event.declining_adapters),
        )

    def activate_drift(
        self, cooldown: int | None = None, declining_adapters: set[str] | None = None
    ) -> None:
        """Increase urgency, halve residency lock-in, and record accelerated-eviction tenants."""
        if not self.use_drift_adaptation:
            return
        self.drift_active = True
        self.drift_cooldown_remaining = (
            self.default_drift_cooldown if cooldown is None else max(0, cooldown)
        )
        self.w1 = self.base_weights[0] * 1.3
        self.w2 = self.base_weights[1] * 0.5
        if declining_adapters is not None:
            self.declining_adapters = set(declining_adapters)

    def advance_cooldown(self) -> None:
        """Advance one request observation and restore base weights after cooldown."""
        if not self.drift_active:
            return
        if self.drift_cooldown_remaining > 0:
            self.drift_cooldown_remaining -= 1
        if self.drift_cooldown_remaining == 0:
            self.restore_weights()

    def restore_weights(self) -> None:
        """Restore configured non-drift weights."""
        self.w1, self.w2, self.w3, self.w4 = self.base_weights
        self.drift_active = False
        self.drift_cooldown_remaining = 0
        self.declining_adapters.clear()

    def _sync_drift(self, context: SchedulerContext) -> None:
        if not self.use_drift_adaptation:
            return
        if context.drift_active:
            if not self.drift_active:
                self.activate_drift(declining_adapters=context.declining_adapters)
            self.declining_adapters = set(context.declining_adapters)
        elif self.drift_active:
            self.restore_weights()

    @staticmethod
    def uncertainty_reservation_tokens(
        prompt_tokens: int, predicted_tokens: int, uncertainty_q: float, calibrated: bool = True
    ) -> int:
        """Reserve predicted KV plus a bounded uncertainty margin when enabled."""
        if min(prompt_tokens, predicted_tokens) < 0:
            raise ValueError("token counts cannot be negative")
        uncertainty = min(max(uncertainty_q, 0.0), 1.0) if calibrated else 0.0
        return prompt_tokens + predicted_tokens + int(predicted_tokens * uncertainty + 0.999999)
