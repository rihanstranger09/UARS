"""Polymorphic request scheduler interface and policy registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from multilora_sim.core.enums import PolicyType
from multilora_sim.core.exceptions import SchedulerError
from multilora_sim.core.models import DriftEvent, InferenceRequest, SchedulerContext


class BaseScheduler(ABC):
    """Pluggable deterministic ordering policy for waiting requests."""

    policy: PolicyType

    @abstractmethod
    def rank(
        self,
        requests: list[InferenceRequest],
        now_ms: float,
        context: SchedulerContext | None = None,
    ) -> list[InferenceRequest]:
        """Return a stable priority ordering without removing or mutating the input requests."""

    def on_served(self, request: InferenceRequest, service_tokens: int) -> None:
        """Update policy state after a request completes; stateless policies may do nothing."""
        del request, service_tokens

    def on_drift(self, event: DriftEvent) -> None:
        """Receive a distribution-shift event; only adaptive policies need to react."""
        del event


SCHEDULER_REGISTRY: dict[PolicyType, Callable[..., BaseScheduler]] = {}


def register_scheduler(policy: PolicyType) -> Callable[[type[BaseScheduler]], type[BaseScheduler]]:
    """Register a scheduler class for CLI/factory construction."""

    def decorator(scheduler_cls: type[BaseScheduler]) -> type[BaseScheduler]:
        SCHEDULER_REGISTRY[policy] = scheduler_cls
        return scheduler_cls

    return decorator


def create_scheduler(policy: PolicyType | str, **kwargs: Any) -> BaseScheduler:
    """Construct a registered scheduler or raise a domain-specific error."""
    try:
        resolved = policy if isinstance(policy, PolicyType) else PolicyType(policy)
        scheduler_cls = SCHEDULER_REGISTRY[resolved]
    except (ValueError, KeyError) as exc:
        raise SchedulerError(f"No scheduler registered for policy {policy!r}") from exc
    return scheduler_cls(**kwargs)
