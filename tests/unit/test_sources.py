from __future__ import annotations

import json
from pathlib import Path

import pytest

from multilora_sim.core.config import SimulationConfig
from multilora_sim.core.enums import ScenarioType
from multilora_sim.core.exceptions import WorkloadLoadError
from multilora_sim.sources.file_loader import TraceFileSource, UnifiedWorkloadLoader
from multilora_sim.sources.synthetic import SyntheticWorkloadSource


@pytest.mark.parametrize("scenario", list(ScenarioType))
async def test_synthetic_source_is_seed_deterministic(scenario: ScenarioType) -> None:
    config = SimulationConfig(seed=22, request_count=20, scenario=scenario)
    first = await SyntheticWorkloadSource().load(config)
    second = await SyntheticWorkloadSource().load(config)
    assert [(r.adapter_id, r.prompt_tokens, r.actual_output_tokens) for r in first] == [
        (r.adapter_id, r.prompt_tokens, r.actual_output_tokens) for r in second
    ]
    assert len(first) == 20


async def test_trace_file_loader_and_unified_loader(tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        json.dumps({"adapter_id": "tenant-x", "prompt_tokens": 10, "output_tokens": 5}) + "\n",
        encoding="utf-8",
    )
    source = TraceFileSource(trace)
    loaded = await UnifiedWorkloadLoader([source], max_concurrency=1).load(
        SimulationConfig(request_count=1)
    )
    assert loaded[0].actual_output_tokens == 5
    assert loaded[0].adapter_id == "tenant-x"


async def test_loader_wraps_io_and_schema_errors(tmp_path: Path) -> None:
    missing = TraceFileSource(tmp_path / "missing.jsonl")
    with pytest.raises(WorkloadLoadError):
        await missing.load(SimulationConfig())
    invalid = tmp_path / "bad.jsonl"
    invalid.write_text('{"prompt_tokens": -1}\n', encoding="utf-8")
    with pytest.raises(WorkloadLoadError):
        await TraceFileSource(invalid).load(SimulationConfig())


async def test_csv_loader_empty_files_and_bounded_loader_error_recovery(tmp_path: Path) -> None:
    from multilora_sim.sources.base import BaseWorkloadSource

    csv_path = tmp_path / "trace.csv"
    csv_path.write_text(
        "adapter_id,prompt_tokens,output_tokens,arrival_time_ms,uncertainty_q\n"
        "tenant-c,10,4,1.5,0.2\n",
        encoding="utf-8",
    )
    csv_requests = await TraceFileSource(csv_path).load(SimulationConfig())
    assert csv_requests[0].actual_output_tokens == 4
    assert csv_requests[0].arrival_time_ms == 1.5

    empty_path = tmp_path / "empty.jsonl"
    empty_path.write_text("\n", encoding="utf-8")
    assert await TraceFileSource(empty_path).load(SimulationConfig()) == []
    unsupported = TraceFileSource(tmp_path / "trace.txt")
    with pytest.raises(WorkloadLoadError):
        await unsupported.load(SimulationConfig())
    malformed = tmp_path / "syntax.jsonl"
    malformed.write_text("{bad json}\n", encoding="utf-8")
    with pytest.raises(WorkloadLoadError):
        await TraceFileSource(malformed).load(SimulationConfig())
    with pytest.raises(ValueError):
        UnifiedWorkloadLoader(max_concurrency=0)
    with pytest.raises(ValueError):
        SyntheticWorkloadSource().generate(0, ScenarioType.STEADY_UNIFORM, 1)

    class FailingSource(BaseWorkloadSource):
        async def load(self, config: SimulationConfig):
            del config
            raise RuntimeError("synthetic source failure")

    loader = UnifiedWorkloadLoader([FailingSource()], max_concurrency=1)
    with pytest.raises(WorkloadLoadError, match="synthetic source failure"):
        await loader.load(SimulationConfig())
