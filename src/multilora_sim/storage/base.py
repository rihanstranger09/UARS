"""Abstract report exporter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from multilora_sim.core.enums import ExportFormat
from multilora_sim.core.models import SimulationRun


class BaseExporter(ABC):
    """Write a simulation result in one requested output format."""

    @abstractmethod
    def export(self, run: SimulationRun, fmt: ExportFormat) -> Path:
        """Export one completed run and return its artifact path."""
