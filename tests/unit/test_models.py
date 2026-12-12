from __future__ import annotations

from multilora_sim.core.models import InferenceRequest, SimulationSummary


def test_hot_loop_request_is_slotted_and_has_lineage() -> None:
    request = InferenceRequest(adapter_id="tenant-a", prompt_tokens=12, actual_output_tokens=4)
    assert not hasattr(request, "__dict__")
    assert request.id is not None and request.created_at is not None
    assert request.metadata == {}


def test_report_dto_is_pydantic_and_json_serializable() -> None:
    summary = SimulationSummary(
        policy="UARS", scenario="steady_uniform", request_count=2, metrics={"p95_ttft_ms": 2.5}
    )
    assert summary.model_dump()["request_count"] == 2
    assert '"policy":"UARS"' in summary.model_dump_json()
