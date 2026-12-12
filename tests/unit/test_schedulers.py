from __future__ import annotations

import pytest

from multilora_sim.core.models import InferenceRequest
from multilora_sim.schedulers.uars import UARSScheduler
from multilora_sim.schedulers.vtc import VTCScheduler


def test_uars_exact_priority_anchors() -> None:
    scheduler = UARSScheduler()
    vectors = [
        (50, True, 50, 0.05, 2.078),
        (50, False, 200, 0.60, -0.619),
        (750, False, 200, 0.60, 2.542),
        (1250, False, 200, 0.60, 8.493),
    ]
    for wait, resident, reserved, uncertainty, expected in vectors:
        assert scheduler.score(
            wait_ms=wait,
            resident=resident,
            reserved_mib=reserved,
            uncertainty=uncertainty,
            slo_ttft_ms=500,
            pool_mib=4096,
        ) == pytest.approx(expected, abs=0.002)


def test_superlinear_aging_overtakes_fresh_resident_work() -> None:
    scheduler = UARSScheduler()
    old_cold = scheduler.score(1250, False, 200, 0.60, 500, 4096)
    fresh_resident = scheduler.score(50, True, 50, 0.05, 500, 4096)
    assert old_cold > fresh_resident


def test_drift_adaptation_modifies_weights_and_vtc_tracks_service() -> None:
    scheduler = UARSScheduler()
    old_w1, old_w2 = scheduler.w1, scheduler.w2
    scheduler.activate_drift(cooldown=5)
    assert scheduler.w1 > old_w1 and scheduler.w2 < old_w2
    vtc = VTCScheduler()
    req_a = InferenceRequest(adapter_id="a", tenant_id="a", prompt_tokens=4)
    req_b = InferenceRequest(adapter_id="b", tenant_id="b", prompt_tokens=4)
    vtc.on_served(req_a, 10)
    assert vtc.virtual_service("a") == 10
    assert vtc.rank([req_a, req_b], now_ms=0)[0] is req_b


def test_all_five_scheduler_plugins_register_and_mess_is_disclosed() -> None:
    from multilora_sim.core.enums import PolicyType
    from multilora_sim.schedulers.base import BaseScheduler, create_scheduler
    from multilora_sim.schedulers.mess_approx import MeSSApproxScheduler

    for policy in PolicyType:
        scheduler = create_scheduler(policy)
        assert isinstance(scheduler, BaseScheduler)
        assert scheduler.policy == policy
    assert "not an exact reproduction" in MeSSApproxScheduler.approximation_caveat
    assert len(MeSSApproxScheduler.quantile_buckets) == 5


def test_residency_first_preference_and_calibrated_uars_reservation() -> None:
    from multilora_sim.core.models import SchedulerContext
    from multilora_sim.schedulers.adapter_first import AdapterFirstScheduler

    cold = InferenceRequest(adapter_id="cold", arrival_time_ms=0, prompt_tokens=4)
    resident = InferenceRequest(adapter_id="resident", arrival_time_ms=1, prompt_tokens=4)
    context = SchedulerContext(resident_adapters={("resident", "base-v1")})
    ordered = AdapterFirstScheduler().rank([cold, resident], 1.0, context)
    assert ordered[0] is resident
    assert UARSScheduler.uncertainty_reservation_tokens(100, 50, 0.8) == 190
    assert UARSScheduler.uncertainty_reservation_tokens(100, 50, 0.8, calibrated=False) == 150


def test_scheduler_error_paths_and_mess_greedy_rank() -> None:
    from multilora_sim.core.enums import PolicyType
    from multilora_sim.core.exceptions import SchedulerError
    from multilora_sim.core.models import SchedulerContext
    from multilora_sim.schedulers.adapter_first import AdapterFirstScheduler
    from multilora_sim.schedulers.base import create_scheduler
    from multilora_sim.schedulers.mess_approx import MeSSApproxScheduler
    from multilora_sim.schedulers.vtc import VTCScheduler

    with pytest.raises(SchedulerError):
        create_scheduler("unknown-policy")
    with pytest.raises(ValueError):
        VTCScheduler({"tenant": 0})
    with pytest.raises(ValueError):
        UARSScheduler(w1=-1)
    with pytest.raises(ValueError):
        UARSScheduler(warm_affinity=1.1)
    scheduler = UARSScheduler(warm_affinity=0.3)
    with pytest.raises(ValueError):
        scheduler.score(0, False, 0, 0, 0, 1)
    with pytest.raises(ValueError):
        scheduler.score(0, False, 0, 0, 1, 0)
    with pytest.raises(ValueError):
        scheduler.score(-1, False, 0, 0, 1, 1)
    assert scheduler.score(10, False, 0, 0, 500, 4096, warm=True) > 0
    request_a = InferenceRequest(adapter_id="a", tenant_id="a", prompt_tokens=1)
    request_b = InferenceRequest(adapter_id="b", tenant_id="b", prompt_tokens=1)
    context = SchedulerContext(
        reserved_mib_by_request={str(request_a.id): 10, str(request_b.id): 2}, pool_mib=10
    )
    mess = MeSSApproxScheduler()
    assert mess.rank([request_a, request_b], 0, context)[0] is request_b
    assert AdapterFirstScheduler().rank([request_a, request_b], 0, context)[0] is request_a
    with pytest.raises(ValueError):
        UARSScheduler.uncertainty_reservation_tokens(-1, 1, 0.5)
    assert PolicyType.MESS_APPROX.value == "MeSSApproxScheduler"
