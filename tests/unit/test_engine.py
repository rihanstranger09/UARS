from __future__ import annotations

from multilora_sim.core.config import SimulationConfig
from multilora_sim.core.enums import ParameterProvenance
from multilora_sim.core.hardware import ProvenanceValue
from multilora_sim.core.models import InferenceRequest
from multilora_sim.engine.simulator import SimulationEngine


def test_engine_runs_chunked_prefill_and_releases_all_pages() -> None:
    config = SimulationConfig(
        request_count=2,
        max_batch_size=2,
        max_prefill_chunk_tokens=3,
        page_size_tokens=4,
        page_size_mib=0.0625,
        total_pages=128,
        adapter_pages=8,
    )
    requests = [
        InferenceRequest(
            adapter_id="a", arrival_time_ms=0, prompt_tokens=10, actual_output_tokens=3
        ),
        InferenceRequest(
            adapter_id="b", arrival_time_ms=0, prompt_tokens=4, actual_output_tokens=2
        ),
    ]
    engine = SimulationEngine(config)
    run = engine.run(requests)
    assert len(run.results) == 2
    assert engine.pool.invariant_holds()
    assert engine.pool.used_kv_pages == 0
    assert run.prefill_chunks >= 4
    assert run.results[0].generated_tokens == 3


def test_engine_admits_cold_load_asynchronously_while_existing_work_progresses() -> None:
    config = SimulationConfig(
        request_count=2,
        max_batch_size=2,
        max_prefill_chunk_tokens=8,
        hardware_parameters={
            "cold_storage_latency_ms": ProvenanceValue(
                value=500.0,
                provenance=ParameterProvenance.EMPIRICAL_RANGE,
                source="cold-load non-blocking test fixture",
            )
        },
        page_size_tokens=4,
        page_size_mib=0.0625,
        total_pages=512,
        adapter_pages=8,
    )
    requests = [
        InferenceRequest(
            adapter_id="resident", arrival_time_ms=0, prompt_tokens=4, actual_output_tokens=12
        ),
        InferenceRequest(
            adapter_id="cold",
            arrival_time_ms=1,
            prompt_tokens=4,
            actual_output_tokens=2,
            adapter_initial_tier="cold",
        ),
    ]
    engine = SimulationEngine(config)
    run = engine.run(requests)
    resident = next(result for result in run.results if result.adapter_id == "resident")
    cold = next(result for result in run.results if result.adapter_id == "cold")
    assert resident.completion_time_ms < cold.completion_time_ms
    assert cold.adapter_fetch_wait_ms >= 100


def test_engine_empty_queue_prefix_reuse_and_admission_fallback() -> None:
    import pytest

    from multilora_sim.core.exceptions import MemoryAllocationError

    small = SimulationConfig(
        request_count=2,
        max_batch_size=2,
        max_active_requests=2,
        max_prefill_chunk_tokens=8,
        page_size_tokens=4,
        page_size_mib=0.0625,
        total_pages=128,
        adapter_pages=8,
    )
    engine = SimulationEngine(small)
    empty = engine.run([])
    assert empty.results == [] and empty.metrics["request_count"] == 0
    requests = [
        InferenceRequest(
            adapter_id="a",
            arrival_time_ms=0,
            prompt_tokens=8,
            actual_output_tokens=1,
            prefix_token_hash="reused-prefix",
        ),
        InferenceRequest(
            adapter_id="a",
            arrival_time_ms=40,
            prompt_tokens=8,
            actual_output_tokens=1,
            prefix_token_hash="reused-prefix",
        ),
    ]
    reused = engine.run(requests)
    assert reused.prefix_cache_hits == 1
    assert reused.adapter_cache_hits >= 1

    tight = SimulationConfig(
        request_count=1,
        max_batch_size=1,
        max_active_requests=1,
        page_size_tokens=4,
        page_size_mib=0.0625,
        total_pages=32,
        adapter_pages=8,
    )
    fallback = SimulationEngine(tight).run(
        [InferenceRequest(adapter_id="x", prompt_tokens=80, actual_output_tokens=1)]
    )
    assert len(fallback.results) == 1
    impossible = SimulationConfig(
        request_count=1,
        max_batch_size=1,
        max_active_requests=1,
        total_pages=4,
        page_size_mib=0.0625,
        adapter_pages=5,
    )
    with pytest.raises(MemoryAllocationError):
        SimulationEngine(impossible).run([InferenceRequest(adapter_id="too-large")])


def test_engine_defers_batch_overflow_and_coalesces_cold_adapter_loads() -> None:
    from multilora_sim.core.enums import ParameterProvenance
    from multilora_sim.core.hardware import ProvenanceValue

    config = SimulationConfig(
        request_count=4,
        max_batch_size=1,
        max_active_requests=1,
        page_size_tokens=4,
        page_size_mib=0.0625,
        total_pages=128,
        adapter_pages=8,
        hardware_parameters={
            "cold_storage_latency_ms": ProvenanceValue(
                value=300.0,
                provenance=ParameterProvenance.EMPIRICAL_RANGE,
                source="shared load-coalescing test",
            )
        },
    )
    requests = [
        InferenceRequest(
            adapter_id="cold",
            arrival_time_ms=float(index),
            prompt_tokens=4,
            actual_output_tokens=2,
            adapter_initial_tier="cold",
        )
        for index in range(4)
    ]
    run = SimulationEngine(config).run(requests)
    assert len(run.results) == 4
    assert run.adapter_cache_misses == 1
    assert all(result.adapter_fetch_wait_ms > 0 for result in run.results)
    assert run.metrics["hbm_peak_utilization"] > 0


def test_engine_cpu_warm_adapter_counts_transfer_traffic() -> None:
    config = SimulationConfig(
        request_count=1,
        max_batch_size=1,
        max_active_requests=1,
        page_size_tokens=4,
        page_size_mib=0.0625,
        total_pages=128,
        adapter_pages=8,
    )
    request = InferenceRequest(
        adapter_id="cpu-warm", prompt_tokens=4, actual_output_tokens=1, adapter_initial_tier="cpu"
    )
    run = SimulationEngine(config).run([request])
    assert run.pcie_swap_bytes > 0
    assert run.results[0].adapter_fetch_wait_ms >= 10.0


def test_engine_recovery_preserves_generated_tokens_and_releases_pages() -> None:
    from multilora_sim.core.enums import ParameterProvenance
    from multilora_sim.core.hardware import ProvenanceValue

    hardware_parameters = {
        "prefill_tokens_per_second": ProvenanceValue(
            value=1000.0,
            provenance=ParameterProvenance.EMPIRICAL_RANGE,
            source="deterministic slow-prefill recovery test",
        ),
        "effective_pcie_bytes_per_ms": ProvenanceValue(
            value=1_000_000.0,
            provenance=ParameterProvenance.EMPIRICAL_RANGE,
            source="deterministic fast-host-link recovery test",
        ),
    }
    config = SimulationConfig(
        request_count=2,
        max_batch_size=2,
        max_active_requests=2,
        page_size_tokens=4,
        page_size_mib=1.0,
        total_pages=22,
        adapter_pages=4,
        uncertainty_reservation=False,
        hardware_parameters=hardware_parameters,
    )
    requests = [
        InferenceRequest(
            adapter_id="target",
            prompt_tokens=4,
            actual_output_tokens=50,
            predicted_output_tokens=4,
            uncertainty_q=0.0,
        ),
        InferenceRequest(
            adapter_id="blocker",
            prompt_tokens=4,
            actual_output_tokens=30,
            predicted_output_tokens=4,
            uncertainty_q=0.0,
        ),
    ]
    engine = SimulationEngine(config)
    run = engine.run(requests)
    assert len(run.recovery_records) == 2
    assert all(record.generated_tokens_preserved == 25 for record in run.recovery_records)
    assert all(record.action.value == "cpu_offload" for record in run.recovery_records)
    assert [result.generated_tokens for result in run.results] == [50, 30]
    assert run.metrics["cpu_offload_recovery_count"] == 2
    assert run.pcie_swap_bytes > 0
    assert engine.pool.used_kv_pages == 0 and engine.pool.invariant_holds()
