from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from multilora_sim.cli import app


def test_validate_config_command_reports_default_benchmark_matrix() -> None:
    result = CliRunner().invoke(app, ["validate-config", "configs/benchmark_matrix.yaml"])
    assert result.exit_code == 0
    assert "25,000" in result.stdout


def test_run_and_benchmark_commands_write_artifacts(tmp_path: Path) -> None:
    runner = CliRunner()
    config = tmp_path / "small.yaml"
    config.write_text(
        "request_count: 2\nseed: 1\nmax_batch_size: 2\nmax_active_requests: 2\n"
        "total_pages: 128\npage_size_mib: 0.0625\nadapter_pages: 8\npage_size_tokens: 4\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    result = runner.invoke(app, ["run", "--config", str(config), "--output-dir", str(run_dir)])
    assert result.exit_code == 0, result.stdout
    assert {"csv", "jsonl", "json", "md"} <= {path.suffix.lstrip(".") for path in run_dir.iterdir()}

    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(
        "requests_per_scenario: 2\nseed: 2\npolicies: [FCFS]\nscenarios: [steady_uniform]\n"
        "hardware_profile: rtx4090-24gb\nmodel_id: llama-3-8b\nmax_batch_size: 2\n",
        encoding="utf-8",
    )
    benchmark_dir = tmp_path / "benchmark"
    benchmark = runner.invoke(
        app,
        ["benchmark", "--config", str(matrix), "--output-dir", str(benchmark_dir), "--no-charts"],
    )
    assert benchmark.exit_code == 0, benchmark.stdout
    payload = json.loads((benchmark_dir / "summary.json").read_text(encoding="utf-8"))
    assert payload["total_requests"] == 2
    report = runner.invoke(app, ["report", "--input", str(benchmark_dir / "summary.json")])
    assert report.exit_code == 0
    assert "FCFS" in report.stdout


def test_ablate_command_exports_generalization_results(tmp_path: Path) -> None:
    config = tmp_path / "small.yaml"
    config.write_text(
        "request_count: 2\nseed: 3\nmax_batch_size: 2\nmax_active_requests: 2\n"
        "total_pages: 4096\npage_size_mib: 0.0625\nadapter_pages: 8\npage_size_tokens: 4\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "ablation"
    result = CliRunner().invoke(
        app,
        [
            "ablate",
            "--config",
            str(config),
            "--requests-per-scenario",
            "2",
            "--output-dir",
            str(output_dir),
            "--no-charts",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert (output_dir / "ablation.csv").exists()
    assert (output_dir / "ablation.jsonl").exists()
