"""Virtual Token Counter fairness scheduler."""

from __future__ import annotations

from collections.abc import Mapping

from multilora_sim.core.enums import PolicyType
from multilora_sim.core.models import InferenceRequest, SchedulerContext
from multilora_sim.schedulers.base import BaseScheduler, register_scheduler


@register_scheduler(PolicyType.VTC)
class VTCScheduler(BaseScheduler):
    """Serve the backlogged tenant with least weighted virtual token service."""

    policy = PolicyType.VTC

    def __init__(self, tenant_weights: Mapping[str, float] | None = None) -> None:
        self.tenant_weights = dict(tenant_weights or {})
        if any(weight <= 0 for weight in self.tenant_weights.values()):
            raise ValueError("tenant weights must be positive")
        self._virtual_service: dict[str, float] = {}

    def rank(
        self,
        requests: list[InferenceRequest],
        now_ms: float,
        context: SchedulerContext | None = None,
    ) -> list[InferenceRequest]:
        del now_ms, context
        return sorted(
            requests,
            key=lambda request: (
                self._virtual_service.get(self._tenant(request), 0.0),
                request.arrival_time_ms,
            ),
        )

    def on_served(self, request: InferenceRequest, service_tokens: int) -> None:
        tenant = self._tenant(request)
        weight = self.tenant_weights.get(tenant, 1.0)
        self._virtual_service[tenant] = (
            self._virtual_service.get(tenant, 0.0) + service_tokens / weight
        )

    def virtual_service(self, tenant_id: str) -> float:
        """Expose cumulative normalized service for observability and testing."""
        return self._virtual_service.get(tenant_id, 0.0)

    @staticmethod
    def _tenant(request: InferenceRequest) -> str:
        return request.tenant_id or request.adapter_id
