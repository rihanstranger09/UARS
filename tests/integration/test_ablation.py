from __future__ import annotations

from multilora_sim.core.config import SimulationConfig
from multilora_sim.evaluation.ablation import run_ablation


def test_ablation_compares_uars_variants_and_unseen_seed() -> None:
    rows = run_ablation(SimulationConfig(request_count=8, seed=11), requests_per_scenario=8)
    labels = {row.variant for row in rows}
    assert {
        "full_uars",
        "no_uncertainty",
        "no_drift",
        "no_aging",
        "reservation_static",
        "reservation_calibrated",
    } <= labels
    assert {row.evaluation_split for row in rows} >= {"train", "unseen"}
