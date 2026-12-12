"""Serving, latency, SLO, and fairness metrics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from multilora_sim.core.models import RequestResult


def jains_fairness_index(slowdowns: Sequence[float]) -> float:
    """Compute Jain's index over per-adapter inverse average slowdown."""
    if not slowdowns:
        return 1.0
    if any(value <= 0 for value in slowdowns):
        raise ValueError("slowdowns must be positive")
    inverse = np.reciprocal(np.asarray(slowdowns, dtype=float))
    denominator = len(inverse) * float(np.square(inverse).sum())
    if denominator == 0.0:
        return 1.0
    return float(np.square(inverse.sum()) / denominator)


def _percentile(values: Sequence[float], quantile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), quantile)) if values else 0.0


def compute_metrics(
    results: Sequence[RequestResult],
    simulation_duration_ms: float,
    hbm_hit_rate: float = 0.0,
    pcie_swap_bytes: int = 0,
    recovery_count: int | None = None,
    recompute_recovery_count: int = 0,
    cpu_offload_recovery_count: int = 0,
    hbm_peak_utilization: float = 0.0,
) -> dict[str, float | int]:
    """Calculate request-level latency/SLO/throughput metrics and inverse-slowdown fairness."""
    if simulation_duration_ms < 0:
        raise ValueError("simulation duration cannot be negative")
    ttft = [result.ttft_ms for result in results]
    itl = [result.itl_ms for result in results]
    e2e = [result.e2e_ms for result in results]
    total_tokens = sum(result.generated_tokens for result in results)
    duration_seconds = max(simulation_duration_ms / 1000.0, 1e-9)
    per_adapter: dict[str, list[float]] = defaultdict(list)
    for result in results:
        per_adapter[result.adapter_id].append(result.e2e_ms / max(result.ideal_service_ms, 1e-9))
    average_slowdowns = [float(np.mean(values)) for values in per_adapter.values()]
    fairness = jains_fairness_index(average_slowdowns)
    if recovery_count is None:
        recovery_count = sum(result.recovery_count for result in results)
    return {
        "request_count": len(results),
        "p50_ttft_ms": _percentile(ttft, 50),
        "p95_ttft_ms": _percentile(ttft, 95),
        "p99_ttft_ms": _percentile(ttft, 99),
        "p50_itl_ms": _percentile(itl, 50),
        "p95_itl_ms": _percentile(itl, 95),
        "p99_itl_ms": _percentile(itl, 99),
        "p50_e2e_ms": _percentile(e2e, 50),
        "p95_e2e_ms": _percentile(e2e, 95),
        "p99_e2e_ms": _percentile(e2e, 99),
        "throughput_requests_per_s": len(results) / duration_seconds,
        "throughput_tokens_per_s": total_tokens / duration_seconds,
        "ttft_slo_attainment": sum(result.slo_ttft_met for result in results)
        / max(len(results), 1),
        "tbt_slo_attainment": sum(result.tbt_slo_met for result in results) / max(len(results), 1),
        "jain_fairness": fairness,
        "hbm_hit_rate": min(max(hbm_hit_rate, 0.0), 1.0),
        "hbm_peak_utilization": min(max(hbm_peak_utilization, 0.0), 1.0),
        "pcie_swap_bytes": pcie_swap_bytes,
        "recovery_count": recovery_count,
        "recompute_recovery_count": recompute_recovery_count,
        "cpu_offload_recovery_count": cpu_offload_recovery_count,
        "preemption_count": recovery_count,
    }
