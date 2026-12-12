"""UARS component ablation and training-seed-to-unseen-seed evaluation."""

from __future__ import annotations

from pathlib import Path

from multilora_sim.core.config import SimulationConfig
from multilora_sim.core.enums import PolicyType, ScenarioType
from multilora_sim.core.models import AblationRow
from multilora_sim.drift.detector import DistributionShiftDetector
from multilora_sim.engine.simulator import SimulationEngine
from multilora_sim.predictor.mllp import MLLPPredictor
from multilora_sim.schedulers.uars import UARSScheduler
from multilora_sim.sources.synthetic import SyntheticWorkloadSource
from multilora_sim.storage.exporter import ResultExporter

VARIANTS = (
    "full_uars",
    "no_uncertainty",
    "no_drift",
    "no_aging",
    "reservation_static",
    "reservation_calibrated",
)


def run_ablation(
    config: SimulationConfig,
    requests_per_scenario: int | None = None,
    output_dir: str | Path | None = None,
    create_charts: bool = False,
) -> list[AblationRow]:
    """Tune urgency/residency weights on one training trace and test ablations on two seeds."""
    count = config.request_count if requests_per_scenario is None else requests_per_scenario
    if count < 1:
        raise ValueError("requests_per_scenario must be positive")
    source = SyntheticWorkloadSource()
    train_seed = config.seed
    unseen_seed = config.seed + 10_007
    weights = _tune_weights(config, source, count, train_seed)
    rows: list[AblationRow] = []
    scenarios = list(ScenarioType)
    for split, seed in (("train", train_seed), ("unseen", unseen_seed)):
        for scenario in scenarios:
            requests = source.generate(count, scenario, seed, config)
            for variant in VARIANTS:
                scheduler, calibrated = _variant_scheduler(variant, weights)
                sim_config = config.model_copy(
                    update={
                        "seed": seed,
                        "request_count": count,
                        "scenario": scenario,
                        "policy": PolicyType.UARS,
                        "uncertainty_reservation": calibrated,
                    }
                )
                detector = (
                    _shift_detector(sim_config) if scenario == ScenarioType.ABRUPT_SHIFT else None
                )
                run = SimulationEngine(
                    sim_config,
                    scheduler=scheduler,
                    predictor=MLLPPredictor(),
                    drift_detector=detector,
                ).run(requests)
                rows.append(
                    AblationRow(
                        variant=variant,
                        evaluation_split=split,
                        seed=seed,
                        scenario=scenario.value,
                        metrics=run.metrics,
                        weights={
                            "w1": weights[0],
                            "w2": weights[1],
                            "w3": weights[2],
                            "w4": weights[3],
                            "aging_alpha": 2.0 if variant != "no_aging" else 0.0,
                        },
                    )
                )
    if output_dir is not None:
        ResultExporter(output_dir).export_ablation(rows, create_charts=create_charts)
    return rows


def _tune_weights(
    config: SimulationConfig,
    source: SyntheticWorkloadSource,
    count: int,
    seed: int,
) -> tuple[float, float, float, float]:
    """Select the best small, documented candidate grid on one training-only trace."""
    scenario = ScenarioType.HIGH_UNCERTAINTY_LONGTAIL
    requests = source.generate(count, scenario, seed, config)
    candidates = ((1.2, 2.0, 1.0, 1.2), (1.5, 2.0, 1.0, 1.2), (1.8, 2.0, 1.0, 1.2))
    best_weights = candidates[0]
    best_objective = float("-inf")
    for candidate in candidates:
        scheduler = UARSScheduler(
            w1=candidate[0], w2=candidate[1], w3=candidate[2], w4=candidate[3]
        )
        train_config = config.model_copy(
            update={
                "seed": seed,
                "request_count": count,
                "scenario": scenario,
                "policy": PolicyType.UARS,
                "uncertainty_reservation": True,
            }
        )
        run = SimulationEngine(train_config, scheduler=scheduler).run(requests)
        metrics = run.metrics
        slo = float(metrics.get("ttft_slo_attainment", 0.0))
        fairness = float(metrics.get("jain_fairness", 1.0))
        p95_norm = min(float(metrics.get("p95_ttft_ms", 0.0)) / config.slo_ttft_ms, 1.0)
        objective = 0.5 * slo + 0.5 * fairness - 0.1 * p95_norm
        if objective > best_objective:
            best_objective = objective
            best_weights = candidate
    return best_weights


def _variant_scheduler(
    variant: str, weights: tuple[float, float, float, float]
) -> tuple[UARSScheduler, bool]:
    w1, w2, w3, w4 = weights
    if variant == "no_uncertainty":
        w4 = 0.0
    if variant == "no_drift":
        return UARSScheduler(w1=w1, w2=w2, w3=w3, w4=w4, use_drift_adaptation=False), True
    if variant == "no_aging":
        return UARSScheduler(w1=w1, w2=w2, w3=w3, w4=w4, aging_alpha=0.0), True
    if variant == "reservation_static":
        return UARSScheduler(w1=w1, w2=w2, w3=w3, w4=w4), False
    if variant == "reservation_calibrated":
        return UARSScheduler(w1=w1, w2=w2, w3=w3, w4=w4), True
    return UARSScheduler(w1=w1, w2=w2, w3=w3, w4=w4), True


def _shift_detector(config: SimulationConfig) -> DistributionShiftDetector:
    return DistributionShiftDetector(
        {"adapter-00": 0.60, "adapter-01": 0.25, "adapter-02": 0.15},
        window_size=config.drift_window_size,
        cooldown_events=config.drift_cooldown,
    )
