from __future__ import annotations

import pytest

from multilora_sim.core.models import RequestResult
from multilora_sim.evaluation.metrics import compute_metrics, jains_fairness_index


def test_jain_inverse_slowdown_anchors() -> None:
    assert jains_fairness_index([1.1, 1.2, 1.0, 1.3, 12.0, 15.0]) == pytest.approx(
        0.7153, abs=0.0005
    )
    assert jains_fairness_index([1.3, 1.4, 1.2, 1.5, 1.6, 1.4]) == pytest.approx(0.9913, abs=0.0005)
    assert jains_fairness_index([]) == 1.0


def test_metrics_cover_latency_throughput_slo_and_fairness() -> None:
    results = [
        RequestResult("1", "a", 0.0, 10.0, 30.0, 3, 10.0, 15.0, 100.0, True),
        RequestResult("2", "b", 1.0, 20.0, 50.0, 2, 20.0, 24.5, 100.0, True),
    ]
    summary = compute_metrics(results, simulation_duration_ms=50.0)
    assert summary["request_count"] == 2
    assert summary["p50_ttft_ms"] > 0
    assert summary["throughput_requests_per_s"] > 0
    assert 0 < summary["jain_fairness"] <= 1
