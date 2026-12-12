"""Async CSV/JSONL trace ingestion with strict boundary validation and bounded concurrency."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from multilora_sim.core.config import SimulationConfig
from multilora_sim.core.exceptions import WorkloadLoadError
from multilora_sim.core.models import InferenceRequest
from multilora_sim.sources.base import BaseWorkloadSource
from multilora_sim.sources.synthetic import SyntheticWorkloadSource


class TraceRow(BaseModel):
    """Validated external trace row; conversion from CSV strings is explicit."""

    model_config = ConfigDict(extra="forbid", strict=True)

    adapter_id: str = Field(min_length=1)
    prompt_tokens: int = Field(gt=0)
    output_tokens: int = Field(gt=0)
    arrival_time_ms: float = Field(default=0.0, ge=0.0)
    tenant_id: str | None = None
    base_model_revision: str = "base-v1"
    prefix_token_hash: str = ""
    uncertainty_q: float = Field(default=0.0, ge=0.0, le=1.0)


class TraceFileSource(BaseWorkloadSource):
    """Read JSONL or CSV trace records on a worker thread."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    async def load(self, config: SimulationConfig) -> list[InferenceRequest]:
        try:
            rows = await asyncio.to_thread(self._read_rows)
        except WorkloadLoadError:
            raise
        except (OSError, UnicodeError, csv.Error, json.JSONDecodeError) as exc:
            raise WorkloadLoadError(f"Could not load trace {self.path}: {exc}") from exc
        requests: list[InferenceRequest] = []
        for index, raw in enumerate(rows):
            try:
                row = TraceRow.model_validate(self._coerce(raw))
            except (ValidationError, ValueError, TypeError) as exc:
                raise WorkloadLoadError(
                    f"Invalid trace row {index + 1} in {self.path}: {exc}"
                ) from exc
            prefix_hash = row.prefix_token_hash or f"trace-prefix-{index}"
            requests.append(
                InferenceRequest(
                    id=uuid5(NAMESPACE_URL, f"trace:{self.path.resolve()}:{index}"),
                    adapter_id=row.adapter_id,
                    tenant_id=row.tenant_id or row.adapter_id,
                    base_model_revision=row.base_model_revision,
                    prefix_token_hash=prefix_hash,
                    prompt_tokens=row.prompt_tokens,
                    actual_output_tokens=row.output_tokens,
                    arrival_time_ms=row.arrival_time_ms,
                    uncertainty_q=row.uncertainty_q,
                    slo_ttft_ms=config.slo_ttft_ms,
                    slo_tbt_ms=config.slo_tbt_ms,
                )
            )
        return requests

    def _read_rows(self) -> list[dict[str, Any]]:
        if self.path.suffix.lower() == ".csv":
            with self.path.open("r", encoding="utf-8", newline="") as stream:
                return list(csv.DictReader(stream))
        if self.path.suffix.lower() not in {".jsonl", ".ndjson"}:
            raise WorkloadLoadError(f"Unsupported trace format: {self.path.suffix}")
        with self.path.open("r", encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]

    @staticmethod
    def _coerce(raw: dict[str, Any]) -> dict[str, Any]:
        mapped = dict(raw)
        if "output_tokens" not in mapped and "actual_output_tokens" in mapped:
            mapped["output_tokens"] = mapped.pop("actual_output_tokens")
        for field in ("prompt_tokens", "output_tokens"):
            if field in mapped:
                mapped[field] = int(mapped[field])
        for field in ("arrival_time_ms", "uncertainty_q"):
            if field in mapped:
                mapped[field] = float(mapped[field])
        return mapped


class UnifiedWorkloadLoader:
    """Coordinate sources with a semaphore limiting concurrent I/O operations."""

    def __init__(
        self, sources: list[BaseWorkloadSource] | None = None, max_concurrency: int = 4
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        self.sources = sources or [SyntheticWorkloadSource()]
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def load(self, config: SimulationConfig) -> list[InferenceRequest]:
        async def guarded(source: BaseWorkloadSource) -> list[InferenceRequest]:
            async with self._semaphore:
                try:
                    return await source.load(config)
                except WorkloadLoadError:
                    raise
                except Exception as exc:
                    raise WorkloadLoadError(
                        f"Source {type(source).__name__} failed: {exc}"
                    ) from exc

        loaded = await asyncio.gather(*(guarded(source) for source in self.sources))
        return [request for part in loaded for request in part]
