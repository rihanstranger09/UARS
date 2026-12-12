from __future__ import annotations

import tracemalloc
from pathlib import Path

from multilora_sim.core.config import BenchmarkMatrixConfig
from multilora_sim.core.enums import PolicyType, ScenarioType
from multilora_sim.evaluation.benchmark import run_benchmark_matrix
from multilora_sim.sources.synthetic import SyntheticWorkloadSource


def _small_matrix() -> BenchmarkMatrixConfig:
    return BenchmarkMatrixConfig(
        requests_per_scenario=4,
        policies=[PolicyType.FCFS],
        scenarios=[ScenarioType.STEADY_UNIFORM],
    )


def test_benchmark_profiles_trace_generation_and_stops_its_tracer(
    monkeypatch, tmp_path: Path
) -> None:
    original_generate = SyntheticWorkloadSource.generate
    observed_tracing: list[bool] = []

    def checked_generate(self, count, scenario, seed, config=None):
        observed_tracing.append(tracemalloc.is_tracing())
        return original_generate(self, count, scenario, seed, config)

    monkeypatch.setattr(SyntheticWorkloadSource, "generate", checked_generate)
    assert not tracemalloc.is_tracing()
    outcome = run_benchmark_matrix(
        _small_matrix(), output_dir=tmp_path / "results", create_charts=False
    )
    assert observed_tracing == [True]
    assert outcome.peak_memory_mib > 0.0
    assert not tracemalloc.is_tracing()


def test_benchmark_preserves_caller_owned_tracing(tmp_path: Path) -> None:
    if tracemalloc.is_tracing():
        tracemalloc.stop()
    tracemalloc.start()
    try:
        run_benchmark_matrix(_small_matrix(), output_dir=tmp_path / "results", create_charts=False)
        assert tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()
