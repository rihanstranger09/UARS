"""Typer command line for single runs, matrix benchmarks, ablations, and reports."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.table import Table

from multilora_sim.bot import MultiLoRASimBot
from multilora_sim.core.config import SimulationConfig, load_benchmark_config, load_config
from multilora_sim.core.enums import ExportFormat
from multilora_sim.core.exceptions import MultiLoRASimError
from multilora_sim.core.models import PolicyBenchmarkRow, SimulationRun
from multilora_sim.evaluation.ablation import run_ablation
from multilora_sim.evaluation.benchmark import run_benchmark_matrix
from multilora_sim.storage.exporter import ResultExporter

app = typer.Typer(
    name="multilora-sim",
    help="Deterministic Multi-LoRA serving and UARS scheduling simulator.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


@app.command("run")
def run_command(
    config: Path = typer.Option(Path("configs/llama3_8b_rtx4090.yaml"), "--config", "-c"),
    output_dir: Path = typer.Option(Path("artifacts/runs"), "--output-dir", "-o"),
) -> None:
    """Run one simulation and export CSV/JSONL/JSON/Markdown artifacts."""
    try:
        parsed = load_config(config)
        run = asyncio.run(_run_bot(parsed))
        exporter = ResultExporter(output_dir)
        paths = [exporter.export(run, fmt) for fmt in ExportFormat]
        _print_run(run.policy, run.scenario, len(run.results), run.metrics)
        for path in paths:
            console.print(f"Wrote [cyan]{path}[/cyan]")
    except (MultiLoRASimError, OSError, ValueError) as exc:
        console.print(f"[bold red]Run failed:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc


@app.command("benchmark")
def benchmark_command(
    config: Path = typer.Option(Path("configs/benchmark_matrix.yaml"), "--config", "-c"),
    requests_per_scenario: int | None = typer.Option(None, min=1),
    output_dir: Path = typer.Option(Path("artifacts/benchmark_results"), "--output-dir", "-o"),
    charts: bool = typer.Option(True, "--charts/--no-charts"),
) -> None:
    """Run the configured five-policy/five-scenario benchmark matrix."""
    try:
        matrix = load_benchmark_config(config)
        outcome = run_benchmark_matrix(
            matrix,
            requests_per_scenario=requests_per_scenario,
            output_dir=output_dir,
            create_charts=charts,
        )
        console.print(
            f"Completed [bold]{outcome.total_requests:,}[/bold] policy-request executions "
            f"across {len(outcome.rows)} runs in {outcome.elapsed_seconds:.2f}s; "
            f"tracemalloc peak {outcome.peak_memory_mib:.2f} MiB."
        )
        for path in outcome.output_paths:
            console.print(f"Wrote [cyan]{path}[/cyan]")
        _print_benchmark_table(outcome.rows)
    except (MultiLoRASimError, OSError, ValueError) as exc:
        console.print(f"[bold red]Benchmark failed:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc


@app.command("ablate")
def ablate_command(
    config: Path = typer.Option(Path("configs/llama3_8b_rtx4090.yaml"), "--config", "-c"),
    requests_per_scenario: int = typer.Option(200, min=1),
    output_dir: Path = typer.Option(Path("artifacts/ablation_results"), "--output-dir", "-o"),
    charts: bool = typer.Option(True, "--charts/--no-charts"),
) -> None:
    """Tune UARS weights on a training seed and compare locked ablation variants."""
    try:
        parsed = load_config(config)
        rows = run_ablation(
            parsed,
            requests_per_scenario=requests_per_scenario,
            output_dir=output_dir,
            create_charts=charts,
        )
        console.print(f"Completed {len(rows)} ablation/generalization evaluations.")
        console.print(f"Artifacts: [cyan]{output_dir}[/cyan]")
    except (MultiLoRASimError, OSError, ValueError) as exc:
        console.print(f"[bold red]Ablation failed:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc


@app.command("validate-config")
def validate_config_command(config: Path = typer.Argument(..., exists=True, readable=True)) -> None:
    """Validate a single-run YAML file or the benchmark matrix preset."""
    try:
        raw: Any = yaml.safe_load(config.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "requests_per_scenario" in raw:
            matrix = load_benchmark_config(config)
            console.print(
                f"Valid benchmark matrix: {len(matrix.policies)} policies × {len(matrix.scenarios)} scenarios × "
                f"{matrix.requests_per_scenario:,} requests = [bold]{matrix.total_requests:,}[/bold]."
            )
        else:
            parsed = load_config(config)
            console.print(
                f"Valid simulation config: model={parsed.model_id}, hardware={parsed.hardware_profile}, "
                f"scenario={parsed.scenario.value}, requests={parsed.request_count}."
            )
    except (MultiLoRASimError, OSError, ValueError, yaml.YAMLError) as exc:
        console.print(f"[bold red]Invalid config:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc


@app.command("report")
def report_command(
    input_path: Path = typer.Option(
        Path("artifacts/benchmark_results/summary.json"), "--input", "-i"
    ),
) -> None:
    """Print a compact table from an exported benchmark or ablation JSON artifact."""
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("rows", [])
        table = Table(title=f"Results · {input_path}")
        table.add_column("Policy / Variant")
        table.add_column("Scenario / Split")
        table.add_column("Requests / Seed", justify="right")
        table.add_column("P95 TTFT ms", justify="right")
        table.add_column("Jain", justify="right")
        for row in rows:
            metrics = row.get("metrics", {})
            table.add_row(
                str(row.get("policy", row.get("variant", ""))),
                str(row.get("scenario", row.get("evaluation_split", ""))),
                str(row.get("request_count", row.get("seed", ""))),
                f"{float(metrics.get('p95_ttft_ms', 0.0)):.3f}",
                f"{float(metrics.get('jain_fairness', 1.0)):.4f}",
            )
        console.print(table)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        console.print(f"[bold red]Could not read report:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc


async def _run_bot(config: SimulationConfig) -> SimulationRun:
    async with MultiLoRASimBot(config) as bot:
        return await bot.run()


def _print_run(
    policy: str, scenario: str, request_count: int, metrics: dict[str, float | int]
) -> None:
    table = Table(title=f"{policy} · {scenario}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Requests", str(request_count))
    for key in (
        "p50_ttft_ms",
        "p95_ttft_ms",
        "throughput_requests_per_s",
        "jain_fairness",
        "ttft_slo_attainment",
    ):
        table.add_row(key, f"{float(metrics.get(key, 0.0)):.4f}")
    console.print(table)


def _print_benchmark_table(rows: list[PolicyBenchmarkRow]) -> None:
    table = Table(title="Benchmark summary")
    table.add_column("Policy")
    table.add_column("Scenario")
    table.add_column("P95 TTFT ms", justify="right")
    table.add_column("Req/s", justify="right")
    table.add_column("Jain", justify="right")
    for row in rows:
        table.add_row(
            row.policy,
            row.scenario,
            f"{float(row.metrics.get('p95_ttft_ms', 0.0)):.3f}",
            f"{float(row.metrics.get('throughput_requests_per_s', 0.0)):.2f}",
            f"{float(row.metrics.get('jain_fairness', 1.0)):.4f}",
        )
    console.print(table)
