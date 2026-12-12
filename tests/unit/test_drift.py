from __future__ import annotations

import pytest

from multilora_sim.drift.detector import (
    DistributionShiftDetector,
    jensen_shannon_divergence,
    total_variation_distance,
)


def test_exact_tvd_and_base2_jsd_anchors() -> None:
    stable_p = [0.60, 0.25, 0.15] + [0.0] * 7
    stable_q = [0.58, 0.27, 0.15] + [0.0] * 7
    shifted_q = [0.10, 0.80, 0.10] + [0.0] * 7
    assert total_variation_distance(stable_p, stable_q) == pytest.approx(0.0200, abs=0.0005)
    assert jensen_shannon_divergence(stable_p, stable_q) == pytest.approx(0.0004, abs=0.0005)
    assert jensen_shannon_divergence(stable_p, stable_q) ** 0.5 == pytest.approx(0.0200, abs=0.0005)
    assert total_variation_distance(stable_p, shifted_q) == pytest.approx(0.5500, abs=0.0005)
    assert jensen_shannon_divergence(stable_p, shifted_q) == pytest.approx(0.2558, abs=0.0005)
    assert jensen_shannon_divergence(stable_p, shifted_q) ** 0.5 == pytest.approx(
        0.5058, abs=0.0005
    )


def test_detector_emits_shift_event_and_respects_cooldown() -> None:
    detector = DistributionShiftDetector(
        baseline_distribution={"a": 0.6, "b": 0.25, "c": 0.15}, window_size=10, cooldown_events=5
    )
    events = [detector.observe("b") for _ in range(10)]
    assert any(event is not None for event in events)
    assert detector.in_cooldown
    assert detector.declining_adapters


def test_drift_event_adapts_uars_and_identifies_declining_tenants() -> None:
    from multilora_sim.core.models import DriftEvent
    from multilora_sim.schedulers.uars import UARSScheduler

    scheduler = UARSScheduler()
    scheduler.on_drift(
        DriftEvent(tvd=0.55, jsd=0.25, declining_adapters=["adapter-a"], cooldown_remaining=20)
    )
    assert scheduler.drift_active
    assert scheduler.w1 == pytest.approx(1.95)
    assert scheduler.w2 == pytest.approx(1.0)
    assert scheduler.declining_adapters == {"adapter-a"}


def test_60_25_15_to_10_80_10_shift_reaches_uars_through_engine() -> None:
    from multilora_sim.core.config import SimulationConfig
    from multilora_sim.core.models import InferenceRequest
    from multilora_sim.drift.detector import DistributionShiftDetector
    from multilora_sim.engine.simulator import SimulationEngine
    from multilora_sim.schedulers.uars import UARSScheduler

    normal = ["a"] * 12 + ["b"] * 5 + ["c"] * 3
    shifted = ["a"] * 2 + ["b"] * 16 + ["c"] * 2
    requests = [
        InferenceRequest(
            adapter_id=adapter,
            arrival_time_ms=float(index),
            prompt_tokens=2,
            actual_output_tokens=1,
        )
        for index, adapter in enumerate(normal + shifted)
    ]
    detector = DistributionShiftDetector(
        {"a": 0.60, "b": 0.25, "c": 0.15}, window_size=20, cooldown_events=30
    )
    scheduler = UARSScheduler(drift_cooldown=30)
    engine = SimulationEngine(
        SimulationConfig(request_count=40), scheduler, drift_detector=detector
    )
    run = engine.run(requests)
    assert run.drift_events
    assert scheduler.w1 == pytest.approx(1.95)
    assert scheduler.w2 == pytest.approx(1.0)
    assert "a" in detector.declining_adapters


def test_divergence_helpers_cover_empty_zero_and_invalid_inputs() -> None:
    assert total_variation_distance([], []) == 0.0
    assert jensen_shannon_divergence([], []) == 0.0
    assert total_variation_distance([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert jensen_shannon_divergence([0.0, 0.0], [0.0, 0.0]) == 0.0
    with pytest.raises(ValueError):
        total_variation_distance([1.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        jensen_shannon_divergence([1.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        total_variation_distance([-0.1, 1.1], [0.5, 0.5])
    with pytest.raises(ValueError):
        DistributionShiftDetector({}, window_size=1)
    with pytest.raises(ValueError):
        DistributionShiftDetector({"a": 1.0}, window_size=0)
    stable = DistributionShiftDetector({"a": 1.0}, window_size=2, cooldown_events=0)
    assert stable.observe("a") is None
    assert stable.observe("a") is None
    stable.reset()
    assert stable.events == [] and not stable.in_cooldown
