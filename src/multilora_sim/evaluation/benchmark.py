"""Reproducible policy-by-scenario benchmark orchestration and RAM profiling."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path

from multilora_sim.core.config import BenchmarkMatrixConfig, SimulationConfig
from multilora_sim.core.enums import PolicyType, ScenarioType
from multilora_sim.core.models import PolicyBenchmarkRow
from multilora_sim.drift.detector import DistributionShiftDetector
from multilora_sim.engine.simulator import SimulationEngine
from multilora_sim.predictor.mllp import MLLPPredictor
from multilora_sim.schedulers.base import create_scheduler
from multilora_sim.sources.synthetic import SyntheticWorkloadSource
from multilora_sim.storage.exporter import ResultExporter


@dataclass(slots=True)
class BenchmarkOutcome:
    """Summary of a completed policy/scenario matrix."""

    rows: list[PolicyBenchmarkRow]
    total_requests: int
    elapsed_seconds: float
    peak_memory_mib: float
    output_paths: list[Path] = field(default_factory=list)


def run_benchmark_matrix(
    matrix: BenchmarkMatrixConfig,
    requests_per_scenario: int | None = None,
    output_dir: str | Path = "artifacts/benchmark_results",
    create_charts: bool = True,
) -> BenchmarkOutcome:
    """Execute each policy against deterministic traces and profile trace plus simulation RAM."""
    count = matrix.requests_per_scenario if requests_per_scenario is None else requests_per_scenario
    if count < 1:
        raise ValueError("requests_per_scenario must be positive")
    total_requests = count * len(matrix.policies) * len(matrix.scenarios)
    workload_source = SyntheticWorkloadSource()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        started = time.perf_counter()
        workloads = {
            scenario: workload_source.generate(count, scenario, matrix.seed)
            for scenario in matrix.scenarios
        }
        rows: list[PolicyBenchmarkRow] = []
        for scenario in matrix.scenarios:
            requests = workloads[scenario]
            for policy in matrix.policies:
                config = _simulation_config(matrix, count, scenario, policy)
                scheduler = create_scheduler(policy)
                detector = (
                    _shift_detector(config) if scenario == ScenarioType.ABRUPT_SHIFT else None
                )
                engine = SimulationEngine(
                    config,
                    scheduler=scheduler,
                    predictor=MLLPPredictor(),
                    drift_detector=detector,
                )
                run = engine.run(requests)
                rows.append(
                    PolicyBenchmarkRow(
                        policy=policy.value,
                        scenario=scenario.value,
                        seed=matrix.seed,
                        request_count=len(run.results),
                        metrics=run.metrics,
                    )
                )
        elapsed = time.perf_counter() - started
        _, peak_bytes = tracemalloc.get_traced_memory()
        peak_mib = peak_bytes / (1024**2)
        exporter = ResultExporter(output_dir)
        paths = exporter.export_benchmark(
            rows, total_requests, elapsed, peak_mib, create_charts=create_charts
        )
        return BenchmarkOutcome(rows, total_requests, elapsed, peak_mib, paths)
    finally:
        if not was_tracing:
            tracemalloc.stop()


def _simulation_config(
    matrix: BenchmarkMatrixConfig,
    count: int,
    scenario: ScenarioType,
    policy: PolicyType,
) -> SimulationConfig:
    batch_size = matrix.max_batch_size
    return SimulationConfig(
        seed=matrix.seed,
        request_count=count,
        scenario=scenario,
        policy=policy,
        model_id=matrix.model_id,
        hardware_profile=matrix.hardware_profile,
        max_batch_size=batch_size,
        max_active_requests=min(batch_size, 32),
        hardware_parameters=matrix.hardware_parameters,
    )


def _shift_detector(config: SimulationConfig) -> DistributionShiftDetector:
    return DistributionShiftDetector(
        {"adapter-00": 0.60, "adapter-01": 0.25, "adapter-02": 0.15},
        window_size=config.drift_window_size,
        cooldown_events=config.drift_cooldown,
    )
