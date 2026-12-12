from __future__ import annotations

import json
from pathlib import Path

from multilora_sim.core.enums import ExportFormat
from multilora_sim.core.models import RequestResult, SimulationRun
from multilora_sim.storage.exporter import ResultExporter


def test_exporter_writes_csv_jsonl_json_and_markdown(tmp_path: Path) -> None:
    run = SimulationRun(
        policy="UARS",
        scenario="steady_uniform",
        results=[RequestResult("r1", "a", 0, 5, 10, 2, 5, 5, 100, True)],
        metrics={"p95_ttft_ms": 5.0},
    )
    exporter = ResultExporter(tmp_path)
    paths = [exporter.export(run, fmt) for fmt in ExportFormat]
    assert all(path.exists() for path in paths)
    json_data = json.loads(next(path for path in paths if path.suffix == ".json").read_text())
    assert json_data["policy"] == "UARS"
    assert any(path.suffix == ".csv" for path in paths)
    assert any(path.suffix == ".jsonl" for path in paths)
    assert any(path.suffix == ".md" for path in paths)


def test_exporter_writes_matrix_ablation_charts_and_wraps_io_errors(tmp_path: Path) -> None:
    import importlib.util

    import pytest

    from multilora_sim.core.exceptions import ExportError
    from multilora_sim.core.models import AblationRow, PolicyBenchmarkRow

    exporter = ResultExporter(tmp_path / "matrix")
    rows = [
        PolicyBenchmarkRow(
            policy="FCFS",
            scenario="steady_uniform",
            seed=1,
            request_count=10,
            metrics={
                "p50_ttft_ms": 12.0,
                "p95_ttft_ms": 30.0,
                "throughput_requests_per_s": 10.0,
                "hbm_peak_utilization": 0.6,
                "jain_fairness": 0.95,
                "drift_event_count": 0,
            },
        ),
        PolicyBenchmarkRow(
            policy="UARS",
            scenario="abrupt_shift",
            seed=1,
            request_count=10,
            metrics={
                "p50_ttft_ms": 10.0,
                "p95_ttft_ms": 20.0,
                "throughput_requests_per_s": 12.0,
                "hbm_peak_utilization": 0.8,
                "jain_fairness": 0.98,
                "drift_event_count": 1,
            },
        ),
    ]
    artifacts = exporter.export_benchmark(rows, 20, 0.5, 3.0, create_charts=True)
    assert all(path.exists() for path in artifacts)
    summary = json.loads((tmp_path / "matrix" / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_count"] == 2
    expected_charts = 5 if importlib.util.find_spec("matplotlib") else 0
    assert len(artifacts) == 4 + expected_charts
    ablations = [
        AblationRow(
            variant="full_uars",
            evaluation_split="train",
            seed=1,
            scenario="steady_uniform",
            metrics={"p95_ttft_ms": 20.0, "jain_fairness": 0.98, "ttft_slo_attainment": 0.9},
            weights={"w1": 1.5},
        ),
        AblationRow(
            variant="no_aging",
            evaluation_split="unseen",
            seed=2,
            scenario="abrupt_shift",
            metrics={"p95_ttft_ms": 25.0, "jain_fairness": 0.9, "ttft_slo_attainment": 0.8},
            weights={"w1": 1.5, "aging_alpha": 0.0},
        ),
    ]
    ablation_paths = exporter.export_ablation(ablations, create_charts=True)
    assert (tmp_path / "matrix" / "ablation.json").exists()
    assert len(ablation_paths) == (5 if expected_charts else 4)
    empty_exporter = ResultExporter(tmp_path / "empty")
    assert empty_exporter.create_charts([]) == []

    blocked = tmp_path / "not-a-directory"
    blocked.write_text("file", encoding="utf-8")
    with pytest.raises(ExportError):
        ResultExporter(blocked).export(
            SimulationRun(policy="UARS", scenario="steady_uniform"), ExportFormat.JSON
        )
