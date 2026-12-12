"""Abstract workload source interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from multilora_sim.core.config import SimulationConfig
from multilora_sim.core.models import InferenceRequest


class BaseWorkloadSource(ABC):
    """Asynchronous workload source contract."""

    @abstractmethod
    async def load(self, config: SimulationConfig) -> list[InferenceRequest]:
        """Load a deterministic sequence of inference requests."""
