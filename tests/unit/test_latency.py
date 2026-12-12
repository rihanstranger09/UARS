from __future__ import annotations

import pytest

from multilora_sim.core.enums import MemoryTier, ParameterProvenance
from multilora_sim.core.hardware import get_hardware_profile
from multilora_sim.engine.latency import LatencyModel


def test_theoretical_pcie_floor_is_distinct_from_empirical_fetch() -> None:
    model = LatencyModel(get_hardware_profile("rtx4090-24gb"))
    theoretical = model.adapter_transfer_ms(80.7, MemoryTier.CPU, mode="theoretical_floor")
    empirical = model.adapter_transfer_ms(190.7, MemoryTier.CPU, mode="empirical")
    cold = model.adapter_transfer_ms(80.7, MemoryTier.COLD, mode="empirical")
    assert theoretical == pytest.approx(1.32, abs=0.1)
    assert 10 <= empirical <= 40
    assert cold >= 100
    assert (
        model.transfer_provenance(MemoryTier.CPU, "theoretical_floor")
        == ParameterProvenance.THEORETICAL_FLOOR
    )
    assert (
        model.transfer_provenance(MemoryTier.CPU, "empirical")
        == ParameterProvenance.EMPIRICAL_RANGE
    )


def test_sgmv_cost_scales_with_distinct_adapters_and_prefill_is_chunkable() -> None:
    model = LatencyModel(get_hardware_profile("rtx4090-24gb"))
    shared = model.iteration_time_ms(100, 8, 32.0, 2)
    diverse = model.iteration_time_ms(100, 8, 32.0, 8)
    assert diverse > shared
    assert model.prefill_time_ms(100) > model.prefill_time_ms(50)


def test_latency_validation_and_all_tiers() -> None:
    profile = get_hardware_profile("t4-16gb")
    model = LatencyModel(profile)
    assert model.adapter_transfer_ms(10, MemoryTier.HBM) == 0.0
    assert model.transfer_provenance(MemoryTier.HBM) == ParameterProvenance.ANALYTICAL
    assert model.transfer_provenance(MemoryTier.CPU) == ParameterProvenance.EMPIRICAL_RANGE
    assert model.transfer_provenance(MemoryTier.COLD) == ParameterProvenance.EMPIRICAL_RANGE
    with pytest.raises(ValueError):
        model.adapter_transfer_ms(-1, MemoryTier.CPU)
    with pytest.raises(ValueError):
        model.prefill_time_ms(-1)
    with pytest.raises(ValueError):
        model.iteration_time_ms(0, -1, 1.0, 1)
    profile.decode_efficiency = profile.decode_efficiency.model_copy(update={"value": 0.9})
    with pytest.raises(ValueError):
        LatencyModel(profile).iteration_time_ms(0, 1, 1.0, 1)
