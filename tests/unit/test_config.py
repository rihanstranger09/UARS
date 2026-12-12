from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from multilora_sim.core.config import (
    BenchmarkMatrixConfig,
    SimulationConfig,
    load_benchmark_config,
    load_config,
)
from multilora_sim.core.exceptions import ConfigurationError


def test_config_validates_defaults_and_serializes() -> None:
    config = SimulationConfig(seed=17, request_count=12)
    assert config.seed == 17
    assert config.model_dump()["request_count"] == 12


def test_config_rejects_invalid_values_and_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        SimulationConfig(request_count=0)
    with pytest.raises(ValidationError):
        SimulationConfig(seed=-1)
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate({"bogus": True})


def test_yaml_loader_accepts_preset_and_wraps_bad_yaml(tmp_path: Path) -> None:
    config = load_config(Path("configs/llama3_8b_rtx4090.yaml"))
    assert config.model_id == "llama-3-8b"
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("request_count: nope\n", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_config(invalid)


def test_benchmark_matrix_defaults_to_25k_and_scales_to_125k() -> None:
    matrix = load_benchmark_config(Path("configs/benchmark_matrix.yaml"))
    assert matrix.total_requests == 25_000
    assert matrix.model_dump()["requests_per_scenario"] == 1000
    scaled = BenchmarkMatrixConfig(requests_per_scenario=5000)
    assert scaled.total_requests == 125_000
    assert all(value.source for value in matrix.hardware_parameters.values())


def test_config_derived_page_geometry_overrides_and_invalid_boundaries(tmp_path: Path) -> None:
    from multilora_sim.core.enums import ParameterProvenance
    from multilora_sim.core.hardware import ProvenanceValue

    derived = SimulationConfig()
    assert derived.resolved_page_size_mib == pytest.approx(2.0)
    assert derived.resolved_total_pages > 1000
    with pytest.raises(ValidationError):
        SimulationConfig(max_batch_size=2, max_active_requests=3)
    with pytest.raises(ValidationError):
        SimulationConfig(model_id="unknown")
    with pytest.raises(ValidationError):
        SimulationConfig(hardware_profile="unknown")
    override = SimulationConfig(
        hardware_parameters={
            "cold_storage_latency_ms": ProvenanceValue(
                value=250.0,
                provenance=ParameterProvenance.EMPIRICAL_RANGE,
                source="test override",
            )
        }
    )
    assert override.resolved_hardware.cold_storage_latency_ms.value == 250.0
    unknown = SimulationConfig(
        hardware_parameters={
            "not_a_parameter": ProvenanceValue(
                value=1.0, provenance=ParameterProvenance.ANALYTICAL, source="negative test"
            )
        }
    )
    with pytest.raises(ValueError):
        _ = unknown.resolved_hardware
    missing = tmp_path / "missing.yaml"
    with pytest.raises(ConfigurationError):
        load_config(missing)
    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("broken: [", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_config(malformed)


def test_invalid_benchmark_matrix_is_wrapped(tmp_path: Path) -> None:
    invalid = tmp_path / "matrix.yaml"
    invalid.write_text("requests_per_scenario: 0\n", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_benchmark_config(invalid)
