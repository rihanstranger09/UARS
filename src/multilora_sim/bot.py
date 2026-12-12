"""Dependency-injected orchestration facade for workload runs and reporting."""

from __future__ import annotations

from collections.abc import Callable
from types import TracebackType
from typing import Any

from multilora_sim.core.config import SimulationConfig
from multilora_sim.core.enums import ScenarioType
from multilora_sim.core.logging import LogContext, get_logger
from multilora_sim.core.models import SimulationRun, SimulationSummary
from multilora_sim.drift.detector import DistributionShiftDetector
from multilora_sim.engine.simulator import SimulationEngine
from multilora_sim.evaluation.metrics import compute_metrics
from multilora_sim.memory.unified_pool import UnifiedPagePool
from multilora_sim.predictor.base import BaseLengthPredictor
from multilora_sim.predictor.mllp import MLLPPredictor
from multilora_sim.schedulers.base import BaseScheduler, create_scheduler
from multilora_sim.sources.file_loader import UnifiedWorkloadLoader
from multilora_sim.sources.synthetic import SyntheticWorkloadSource
from multilora_sim.storage.base import BaseExporter
from multilora_sim.storage.exporter import ResultExporter

Evaluator = Callable[[SimulationRun], dict[str, float | int]]


class MultiLoRASimBot:
    """High-level facade delegating I/O, prediction, scheduling, memory, and evaluation."""

    def __init__(
        self,
        config: SimulationConfig,
        *,
        loader: UnifiedWorkloadLoader | None = None,
        predictor: BaseLengthPredictor | None = None,
        memory_manager: UnifiedPagePool | None = None,
        scheduler: BaseScheduler | None = None,
        drift_detector: DistributionShiftDetector | None = None,
        engine: SimulationEngine | None = None,
        evaluator: Evaluator | None = None,
        exporter: BaseExporter | None = None,
    ) -> None:
        self.config = config
        self.loader = loader or UnifiedWorkloadLoader([SyntheticWorkloadSource()])
        self.predictor = predictor or MLLPPredictor()
        self.scheduler = scheduler or create_scheduler(config.policy)
        self.memory_manager = memory_manager or UnifiedPagePool(
            total_pages=config.resolved_total_pages,
            page_size_mib=config.resolved_page_size_mib,
            page_size_tokens=config.page_size_tokens,
            cpu_capacity_pages=config.resolved_total_pages * 4,
            cold_capacity_pages=config.resolved_total_pages * 16,
            eviction_policy="shift_aware",
        )
        self.drift_detector = drift_detector or self._make_default_drift_detector(config)
        self.engine = engine or SimulationEngine(
            config,
            scheduler=self.scheduler,
            predictor=self.predictor,
            pool=self.memory_manager,
            drift_detector=self.drift_detector,
        )
        self.evaluator = evaluator or self._default_evaluator
        self.exporter = exporter or ResultExporter("artifacts")
        self.logger = get_logger()
        self.last_run: SimulationRun | None = None
        self._closed = False

    @property
    def closed(self) -> bool:
        """Whether deterministic cleanup has completed."""
        return self._closed

    async def __aenter__(self) -> MultiLoRASimBot:
        if self._closed:
            raise RuntimeError("bot has been closed")
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc, traceback
        self.cleanup()

    async def run(self) -> SimulationRun:
        """Load one workload, execute the discrete-event engine, and evaluate metrics."""
        if self._closed:
            raise RuntimeError("bot has been closed")
        with LogContext(
            "workload_load", seed=self.config.seed, scenario=self.config.scenario.value
        ):
            requests = await self.loader.load(self.config)
        with LogContext(
            "simulation_run", policy=self.config.policy.value, request_count=len(requests)
        ):
            run = self.engine.run(requests)
        run.policy = self.config.policy.value
        run.scenario = self.config.scenario.value
        run.metrics = self.evaluator(run)
        self.last_run = run
        self.logger.info(
            "simulation_complete",
            extra={
                "policy": run.policy,
                "scenario": run.scenario,
                "request_count": len(run.results),
            },
        )
        return run

    def get_statistics(self) -> dict[str, Any]:
        """Return a structured, JSON-friendly statistics snapshot."""
        if self.last_run is None:
            return {
                "request_count": 0,
                "policy": self.config.policy.value,
                "scenario": self.config.scenario.value,
            }
        return {
            "request_count": len(self.last_run.results),
            "policy": self.last_run.policy,
            "scenario": self.last_run.scenario,
            "duration_ms": self.last_run.duration_ms,
            "metrics": dict(self.last_run.metrics),
            **self.last_run.metrics,
        }

    def cleanup(self) -> None:
        """Release all HBM and tier-cache state and make the facade unusable."""
        if self._closed:
            return
        self.memory_manager.clear()
        self._closed = True

    @classmethod
    async def quick_run(cls, config: SimulationConfig, **dependencies: Any) -> SimulationSummary:
        """Run one workload in a managed context and return only a validated summary."""
        async with cls(config, **dependencies) as bot:
            run = await bot.run()
            return SimulationSummary(
                policy=run.policy,
                scenario=run.scenario,
                request_count=len(run.results),
                metrics=run.metrics,
                seed=config.seed,
            )

    @staticmethod
    def _default_evaluator(run: SimulationRun) -> dict[str, float | int]:
        adapter_requests = run.adapter_cache_hits + run.adapter_cache_misses
        return compute_metrics(
            run.results,
            run.duration_ms,
            hbm_hit_rate=(run.adapter_cache_hits / adapter_requests if adapter_requests else 0.0),
            pcie_swap_bytes=run.pcie_swap_bytes,
            recovery_count=len(run.recovery_records),
            recompute_recovery_count=sum(
                record.action.value == "recompute" for record in run.recovery_records
            ),
            cpu_offload_recovery_count=sum(
                record.action.value == "cpu_offload" for record in run.recovery_records
            ),
            hbm_peak_utilization=float(run.metrics.get("hbm_peak_utilization", 0.0)),
        )

    @staticmethod
    def _make_default_drift_detector(
        config: SimulationConfig,
    ) -> DistributionShiftDetector | None:
        if config.scenario != ScenarioType.ABRUPT_SHIFT:
            return None
        return DistributionShiftDetector(
            {"adapter-00": 0.60, "adapter-01": 0.25, "adapter-02": 0.15},
            window_size=config.drift_window_size,
            cooldown_events=config.drift_cooldown,
        )
