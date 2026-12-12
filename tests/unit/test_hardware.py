from __future__ import annotations

import pytest

from multilora_sim.core.enums import ParameterProvenance
from multilora_sim.core.hardware import (
    MODEL_ARCHITECTURES,
    calculate_adapter_mib,
    calculate_kv_bytes_per_token,
    calculate_usable_pool_mib,
    get_hardware_profile,
)


@pytest.mark.parametrize(
    ("model_id", "kv_kib", "attn16", "all16", "all64"),
    [
        ("llama-2-7b", 512.0, 32.0, 76.25, 305.0),
        ("llama-3-8b", 128.0, 26.0, 80.0, 320.0),
        ("qwen2.5-7b", 56.0, 19.25, 77.0, 308.0),
    ],
)
def test_exact_architecture_memory_anchors(
    model_id: str, kv_kib: float, attn16: float, all16: float, all64: float
) -> None:
    model = MODEL_ARCHITECTURES[model_id]
    assert calculate_kv_bytes_per_token(model) / 1024 == pytest.approx(kv_kib, abs=0.01)
    assert calculate_adapter_mib(model, rank=16, scope="attention") == pytest.approx(
        attn16, abs=0.01
    )
    assert calculate_adapter_mib(model, rank=16, scope="all") == pytest.approx(all16, abs=0.01)
    assert calculate_adapter_mib(model, rank=64, scope="all") == pytest.approx(all64, abs=0.01)


def test_gpu_pool_anchors_and_provenance_are_explicit() -> None:
    assert calculate_usable_pool_mib(16, 0.9, 6.0) == pytest.approx(8601.6)
    assert calculate_usable_pool_mib(24, 0.9, 15.2) == pytest.approx(6553.6)
    assert calculate_usable_pool_mib(40, 0.9, 15.2) == pytest.approx(21299.2)
    for profile_name in ("t4-16gb", "rtx4090-24gb", "l4-24gb", "a100-40gb"):
        profile = get_hardware_profile(profile_name)
        for value in profile.model_dump().values():
            if isinstance(value, dict) and "provenance" in value:
                assert value["provenance"] in {item.value for item in ParameterProvenance}
                assert value["source"]


def test_unknown_model_and_hardware_fail_clearly() -> None:
    with pytest.raises(KeyError):
        calculate_adapter_mib(MODEL_ARCHITECTURES["missing"], 16)
    with pytest.raises(KeyError):
        get_hardware_profile("missing")


def test_hardware_calculators_reject_invalid_capacity_and_rank() -> None:
    with pytest.raises(ValueError):
        calculate_adapter_mib(MODEL_ARCHITECTURES["llama-3-8b"], rank=0)
    with pytest.raises(ValueError):
        calculate_usable_pool_mib(0, 0.9, 1)
    with pytest.raises(ValueError):
        calculate_usable_pool_mib(24, 1.1, 1)
    with pytest.raises(ValueError):
        calculate_usable_pool_mib(8, 0.9, 8)
