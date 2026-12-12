"""HBM-residency-first S-LoRA-style baseline."""

from __future__ import annotations

from multilora_sim.core.enums import PolicyType
from multilora_sim.core.models import InferenceRequest, SchedulerContext
from multilora_sim.schedulers.base import BaseScheduler, register_scheduler


@register_scheduler(PolicyType.ADAPTER_FIRST)
class AdapterFirstScheduler(BaseScheduler):
    """Prefer a resident adapter, accepting starvation risk for cold/marginal tenants."""

    policy = PolicyType.ADAPTER_FIRST

    def rank(
        self,
        requests: list[InferenceRequest],
        now_ms: float,
        context: SchedulerContext | None = None,
    ) -> list[InferenceRequest]:
        del now_ms
        context = context or SchedulerContext()
        return sorted(
            requests,
            key=lambda request: (
                (request.adapter_id, request.base_model_revision) not in context.resident_adapters,
                request.arrival_time_ms,
            ),
        )
