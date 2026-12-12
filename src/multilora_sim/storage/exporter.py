"""Streaming results exporters and optional publication-style comparison charts."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from multilora_sim.core.enums import ExportFormat
from multilora_sim.core.exceptions import ExportError
from multilora_sim.core.models import (
    AblationRow,
    PolicyBenchmarkRow,
    RequestResult,
    SimulationRun,
    SimulationSummary,
)
from multilora_sim.storage.base import BaseExporter


class ResultExporter(BaseExporter):
    """Write run-level and aggregate benchmark artifacts without buffering CSV/JSONL."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)

    def export(self, run: SimulationRun, fmt: ExportFormat) -> Path:
        """Export one simulation as CSV, JSONL, summary JSON, or Markdown."""
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{self._safe(run.policy)}-{self._safe(run.scenario)}"
            suffix = {
                ExportFormat.CSV: ".csv",
                ExportFormat.JSONL: ".jsonl",
                ExportFormat.JSON: ".json",
                ExportFormat.MARKDOWN: ".md",
            }[fmt]
            path = self.output_dir / f"{stem}{suffix}"
            if fmt == ExportFormat.CSV:
                self._write_csv(path, run.results)
            elif fmt == ExportFormat.JSONL:
                self._write_jsonl(path, run.results)
            elif fmt == ExportFormat.JSON:
                self._write_run_summary(path, run)
            else:
                self._write_run_markdown(path, run)
            return path
        except (OSError, TypeError, ValueError) as exc:
            raise ExportError(f"Could not export {fmt.value} result: {exc}") from exc

    def export_benchmark(
        self,
        rows: Sequence[PolicyBenchmarkRow],
        total_requests: int,
        elapsed_seconds: float,
        peak_memory_mib: float,
        create_charts: bool = True,
    ) -> list[Path]:
        """Write aggregate benchmark CSV, JSONL, JSON summary, Markdown, and five charts."""
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            paths = [
                self._write_benchmark_csv(rows),
                self._write_benchmark_jsonl(rows),
                self._write_benchmark_json(rows, total_requests, elapsed_seconds, peak_memory_mib),
                self._write_benchmark_markdown(
                    rows, total_requests, elapsed_seconds, peak_memory_mib
                ),
            ]
            if create_charts:
                paths.extend(self.create_charts(rows))
            return paths
        except (OSError, TypeError, ValueError) as exc:
            raise ExportError(f"Could not export benchmark artifacts: {exc}") from exc

    def export_ablation(
        self, rows: Sequence[AblationRow], create_charts: bool = True
    ) -> list[Path]:
        """Write ablation CSV/JSONL/JSON/Markdown reports and an optional comparison figure."""
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            paths = [
                self._write_ablation_csv(rows),
                self._write_ablation_jsonl(rows),
                self._write_ablation_json(rows),
                self._write_ablation_markdown(rows),
            ]
            if create_charts:
                paths.extend(self.create_charts([], rows))
            return paths
        except (OSError, TypeError, ValueError) as exc:
            raise ExportError(f"Could not export ablation artifacts: {exc}") from exc

    def create_charts(
        self,
        rows: Sequence[PolicyBenchmarkRow],
        ablation_rows: Sequence[AblationRow] | None = None,
    ) -> list[Path]:
        """Create five distinct static charts if the optional matplotlib extra is installed."""
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return []
        figures: list[Path] = []
        benchmark_groups = self._group_benchmark(rows)
        ablations = list(ablation_rows or [])
        if benchmark_groups:
            policies = list(benchmark_groups)
            figures.append(
                self._bar_chart(
                    plt,
                    "benchmark_latency_ttft.png",
                    policies,
                    [self._mean_metric(benchmark_groups[p], "p50_ttft_ms") for p in policies],
                    [self._mean_metric(benchmark_groups[p], "p95_ttft_ms") for p in policies],
                    "TTFT percentiles by scheduling policy",
                    "TTFT (ms)",
                    ("P50", "P95"),
                )
            )
            figures.append(
                self._single_bar_chart(
                    plt,
                    "benchmark_throughput.png",
                    policies,
                    [
                        self._mean_metric(benchmark_groups[p], "throughput_requests_per_s")
                        for p in policies
                    ],
                    "Mean request throughput by policy",
                    "Requests / second",
                )
            )
            figures.append(
                self._single_bar_chart(
                    plt,
                    "benchmark_memory_utilization.png",
                    policies,
                    [
                        self._mean_metric(benchmark_groups[p], "hbm_peak_utilization")
                        for p in policies
                    ],
                    "Peak unified HBM page utilization",
                    "Fraction of page pool",
                )
            )
            shift_rows = [row for row in rows if row.scenario == "abrupt_shift"]
            shift_policies = list(dict.fromkeys(row.policy for row in shift_rows))
            shift_values = [
                self._mean_metric(
                    [row for row in shift_rows if row.policy == policy], "drift_event_count"
                )
                for policy in shift_policies
            ]
            figures.append(
                self._single_bar_chart(
                    plt,
                    "benchmark_shift_adaptation.png",
                    shift_policies or policies,
                    shift_values
                    or [
                        self._mean_metric(benchmark_groups[p], "drift_event_count")
                        for p in policies
                    ],
                    "Drift events observed in abrupt-shift traffic",
                    "Detected events",
                )
            )
        if ablations:
            variants = list(dict.fromkeys(row.variant for row in ablations))
            values = [
                self._mean_metric(
                    [row for row in ablations if row.variant == variant], "jain_fairness"
                )
                for variant in variants
            ]
            title = "Jain fairness across UARS ablations and seeds"
        elif benchmark_groups:
            variants = list(benchmark_groups)
            values = [self._mean_metric(benchmark_groups[p], "jain_fairness") for p in variants]
            title = "Jain fairness by policy"
        else:
            variants, values, title = [], [], "Jain fairness"
        if variants:
            figures.append(
                self._single_bar_chart(
                    plt,
                    "benchmark_fairness_ablation.png",
                    variants,
                    values,
                    title,
                    "Jain index",
                    ylim=(0.0, 1.0),
                )
            )
        return figures

    def _write_csv(self, path: Path, rows: Sequence[RequestResult]) -> None:
        names = [item.name for item in fields(RequestResult)]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=names)
            writer.writeheader()
            for row in rows:
                writer.writerow(asdict(row))

    def _write_jsonl(self, path: Path, rows: Sequence[RequestResult]) -> None:
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(asdict(row), separators=(",", ":"), allow_nan=False) + "\n")

    @staticmethod
    def _write_run_summary(path: Path, run: SimulationRun) -> None:
        summary = SimulationSummary(
            policy=run.policy,
            scenario=run.scenario,
            request_count=len(run.results),
            metrics=run.metrics,
        )
        payload = {
            **summary.model_dump(mode="json"),
            "duration_ms": run.duration_ms,
            "prefill_chunks": run.prefill_chunks,
            "recovery_count": len(run.recovery_records),
            "drift_event_count": len(run.drift_events),
        }
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @staticmethod
    def _write_run_markdown(path: Path, run: SimulationRun) -> None:
        lines = [
            f"# {run.policy} · {run.scenario}",
            "",
            f"- Requests: {len(run.results)}",
            f"- Duration: {run.duration_ms:.3f} ms",
            f"- Recovery events: {len(run.recovery_records)}",
            "",
            "| Metric | Value |",
            "|:--|--:|",
        ]
        lines.extend(f"| {key} | {value} |" for key, value in sorted(run.metrics.items()))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _write_benchmark_csv(self, rows: Sequence[PolicyBenchmarkRow]) -> Path:
        path = self.output_dir / "benchmark.csv"
        base = ["policy", "scenario", "seed", "request_count"]
        metric_names = sorted({key for row in rows for key in row.metrics})
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=base + metric_names)
            writer.writeheader()
            for row in rows:
                writer.writerow({**row.model_dump(exclude={"metrics"}), **row.metrics})
        return path

    def _write_benchmark_jsonl(self, rows: Sequence[PolicyBenchmarkRow]) -> Path:
        path = self.output_dir / "benchmark.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(row.model_dump_json() + "\n")
        return path

    def _write_benchmark_json(
        self,
        rows: Sequence[PolicyBenchmarkRow],
        total_requests: int,
        elapsed_seconds: float,
        peak_memory_mib: float,
    ) -> Path:
        path = self.output_dir / "summary.json"
        payload = {
            "total_requests": total_requests,
            "run_count": len(rows),
            "elapsed_seconds": elapsed_seconds,
            "tracemalloc_peak_mib": peak_memory_mib,
            "rows": [row.model_dump(mode="json") for row in rows],
        }
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return path

    def _write_benchmark_markdown(
        self,
        rows: Sequence[PolicyBenchmarkRow],
        total_requests: int,
        elapsed_seconds: float,
        peak_memory_mib: float,
    ) -> Path:
        path = self.output_dir / "report.md"
        lines = [
            "# Multi-LoRA serving benchmark",
            "",
            f"- Simulated request-policy executions: **{total_requests:,}**",
            f"- Policy/scenario runs: **{len(rows)}**",
            f"- Wall time: **{elapsed_seconds:.2f} s**",
            f"- Python tracemalloc peak: **{peak_memory_mib:.2f} MiB**",
            "",
            "| Policy | Scenario | Requests | P50 TTFT (ms) | P95 TTFT (ms) | Req/s | Jain | HBM peak |",
            "|:--|:--|--:|--:|--:|--:|--:|--:|",
        ]
        for row in rows:
            metrics = row.metrics
            lines.append(
                "| {policy} | {scenario} | {count} | {p50:.3f} | {p95:.3f} | {throughput:.2f} | {fairness:.4f} | {hbm:.3f} |".format(
                    policy=row.policy,
                    scenario=row.scenario,
                    count=row.request_count,
                    p50=float(metrics.get("p50_ttft_ms", 0.0)),
                    p95=float(metrics.get("p95_ttft_ms", 0.0)),
                    throughput=float(metrics.get("throughput_requests_per_s", 0.0)),
                    fairness=float(metrics.get("jain_fairness", 1.0)),
                    hbm=float(metrics.get("hbm_peak_utilization", 0.0)),
                )
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def _write_ablation_csv(self, rows: Sequence[AblationRow]) -> Path:
        path = self.output_dir / "ablation.csv"
        metric_names = sorted({key for row in rows for key in row.metrics})
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["variant", "evaluation_split", "seed", "scenario", "weights"]
                + metric_names,
            )
            writer.writeheader()
            for row in rows:
                base = row.model_dump(exclude={"metrics", "weights"})
                writer.writerow(
                    {**base, "weights": json.dumps(row.weights, sort_keys=True), **row.metrics}
                )
        return path

    def _write_ablation_jsonl(self, rows: Sequence[AblationRow]) -> Path:
        path = self.output_dir / "ablation.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(row.model_dump_json() + "\n")
        return path

    def _write_ablation_json(self, rows: Sequence[AblationRow]) -> Path:
        path = self.output_dir / "ablation.json"
        path.write_text(
            json.dumps([row.model_dump(mode="json") for row in rows], indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        return path

    def _write_ablation_markdown(self, rows: Sequence[AblationRow]) -> Path:
        path = self.output_dir / "ablation.md"
        lines = [
            "# UARS ablation and generalization results",
            "",
            "| Variant | Split | Seed | Scenario | P95 TTFT (ms) | Jain | TTFT SLO |",
            "|:--|:--|--:|:--|--:|--:|--:|",
        ]
        for row in rows:
            lines.append(
                f"| {row.variant} | {row.evaluation_split} | {row.seed} | {row.scenario} | "
                f"{float(row.metrics.get('p95_ttft_ms', 0.0)):.3f} | "
                f"{float(row.metrics.get('jain_fairness', 1.0)):.4f} | "
                f"{float(row.metrics.get('ttft_slo_attainment', 0.0)):.3f} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def _bar_chart(
        self,
        plt: Any,
        filename: str,
        labels: Sequence[str],
        first: Sequence[float],
        second: Sequence[float],
        title: str,
        ylabel: str,
        legend: tuple[str, str],
    ) -> Path:
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
        positions = list(range(len(labels)))
        width = 0.38
        ax.bar(
            [value - width / 2 for value in positions],
            first,
            width,
            label=legend[0],
            color="#2864dc",
        )
        ax.bar(
            [value + width / 2 for value in positions],
            second,
            width,
            label=legend[1],
            color="#f08c36",
        )
        ax.set_xticks(positions, labels, rotation=18, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)
        return self._save_figure(fig, filename)

    def _single_bar_chart(
        self,
        plt: Any,
        filename: str,
        labels: Sequence[str],
        values: Sequence[float],
        title: str,
        ylabel: str,
        ylim: tuple[float, float] | None = None,
    ) -> Path:
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
        positions = list(range(len(labels)))
        ax.bar(positions, values, color="#2864dc")
        ax.set_xticks(positions, labels, rotation=18, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.25)
        return self._save_figure(fig, filename)

    def _save_figure(self, figure: Any, filename: str) -> Path:
        path = self.output_dir / filename
        figure.savefig(path, dpi=180, bbox_inches="tight")
        import matplotlib.pyplot as plt

        plt.close(figure)
        return path

    @staticmethod
    def _group_benchmark(rows: Sequence[PolicyBenchmarkRow]) -> dict[str, list[PolicyBenchmarkRow]]:
        groups: dict[str, list[PolicyBenchmarkRow]] = {}
        for row in rows:
            groups.setdefault(row.policy, []).append(row)
        return groups

    @staticmethod
    def _mean_metric(rows: Sequence[PolicyBenchmarkRow | AblationRow], metric: str) -> float:
        values = [float(row.metrics.get(metric, 0.0)) for row in rows]
        return sum(values) / len(values) if values else 0.0

    @staticmethod
    def _safe(value: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "run"
