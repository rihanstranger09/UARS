"""M-LoRA-inspired greedy Unified-Paging approximation.

The publicly accessible M-LoRA excerpt does not provide the exact closed-form IP
constraints or MeSS recovery coefficients. This implementation is a transparent
first-principles greedy/knapsack approximation; it is not an exact paper reproduction.
"""

from __future__ import annotations

from multilora_sim.core.enums import PolicyType
from multilora_sim.core.models import InferenceRequest, SchedulerContext
from multilora_sim.schedulers.base import BaseScheduler, register_scheduler


@register_scheduler(PolicyType.MESS_APPROX)
class MeSSApproxScheduler(BaseScheduler):
    """Greedy resident-adapter and Unified-Paging footprint approximation."""

    policy = PolicyType.MESS_APPROX
    approximation_caveat = (
        "Greedy/knapsack Unified-Paging approximation; not an exact reproduction of "
        "unpublished closed-form MeSS integer-program equations."
    )
    quantile_buckets = ((0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 0.99), (0.99, float("inf")))

    def rank(
        self,
        requests: list[InferenceRequest],
        now_ms: float,
        context: SchedulerContext | None = None,
    ) -> list[InferenceRequest]:
        del now_ms
        context = context or SchedulerContext()

        def greedy_key(request: InferenceRequest) -> tuple[bool, float, float]:
            resident = (
                request.adapter_id,
                request.base_model_revision,
            ) in context.resident_adapters
            footprint = context.reserved_mib_by_request.get(
                str(request.id), float(request.prompt_tokens)
            )
            # A greedy knapsack-like ratio: resident reuse first, then smallest normalized pages.
            normalized = min(footprint / max(context.pool_mib, 1e-9), 1.0)
            return (not resident, normalized, request.arrival_time_ms)

        return sorted(requests, key=greedy_key)
