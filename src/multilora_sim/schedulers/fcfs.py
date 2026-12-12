"""First-come-first-served baseline."""

from __future__ import annotations

from multilora_sim.core.enums import PolicyType
from multilora_sim.core.models import InferenceRequest, SchedulerContext
from multilora_sim.schedulers.base import BaseScheduler, register_scheduler


@register_scheduler(PolicyType.FCFS)
class FCFSScheduler(BaseScheduler):
    """Order waiting requests by arrival, retaining stable input order for ties."""

    policy = PolicyType.FCFS

    def rank(
        self,
        requests: list[InferenceRequest],
        now_ms: float,
        context: SchedulerContext | None = None,
    ) -> list[InferenceRequest]:
        del now_ms, context
        return sorted(requests, key=lambda request: request.arrival_time_ms)
