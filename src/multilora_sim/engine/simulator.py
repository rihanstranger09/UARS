"""Continuous-batching, chunked-prefill discrete-event simulation engine."""

from __future__ import annotations

import math
from typing import Protocol

from multilora_sim.core.config import SimulationConfig
from multilora_sim.core.enums import MemoryTier, RecoveryAction, RequestStatus
from multilora_sim.core.exceptions import MemoryAllocationError
from multilora_sim.core.hardware import MIB_BYTES, ModelArchitecture, calculate_adapter_mib
from multilora_sim.core.models import (
    BatchIteration,
    DriftEvent,
    InferenceRequest,
    RequestResult,
    SchedulerContext,
    SimulationRun,
)
from multilora_sim.engine.latency import LatencyModel
from multilora_sim.engine.recovery import OnlineRecoveryEngine
from multilora_sim.evaluation.metrics import compute_metrics
from multilora_sim.memory.unified_pool import UnifiedPagePool
from multilora_sim.predictor.base import BaseLengthPredictor
from multilora_sim.predictor.mllp import MLLPPredictor


class SchedulerProtocol(Protocol):
    """Structural scheduler API used by the event loop."""

    def rank(
        self, requests: list[InferenceRequest], now_ms: float, context: SchedulerContext
    ) -> list[InferenceRequest]: ...

    def on_served(self, request: InferenceRequest, service_tokens: int) -> None: ...

    def on_drift(self, event: DriftEvent) -> None: ...


class DriftProtocol(Protocol):
    """Structural view of the optional rolling-window drift detector."""

    @property
    def in_cooldown(self) -> bool: ...

    @property
    def declining_adapters(self) -> set[str]: ...

    @property
    def events(self) -> list[DriftEvent]: ...

    def observe(self, adapter_id: str) -> DriftEvent | None: ...

    def reset(self) -> None: ...


class SimulationEngine:
    """Run request copies through an event loop without blocking active decode on loads."""

    def __init__(
        self,
        config: SimulationConfig,
        scheduler: SchedulerProtocol | None = None,
        predictor: BaseLengthPredictor | None = None,
        pool: UnifiedPagePool | None = None,
        drift_detector: DriftProtocol | None = None,
    ) -> None:
        self.config = config
        self.scheduler = scheduler
        self.predictor = predictor or MLLPPredictor()
        hardware = config.resolved_hardware
        cold_latency = (
            config.cold_storage_latency_ms.value
            if config.cold_storage_latency_ms is not None
            else None
        )
        self.latency = LatencyModel(hardware, cold_latency)
        self.pool = pool or UnifiedPagePool(
            total_pages=config.resolved_total_pages,
            page_size_mib=config.resolved_page_size_mib,
            page_size_tokens=config.page_size_tokens,
            cpu_capacity_pages=config.resolved_total_pages * 4,
            cold_capacity_pages=config.resolved_total_pages * 16,
            eviction_policy="shift_aware",
        )
        adapter_mib = calculate_adapter_mib(
            self._model_architecture(), self.config.adapter_rank, "all"
        )
        self.adapter_page_count = config.adapter_pages or math.ceil(
            adapter_mib / self.pool.page_size_mib
        )
        self.recovery = OnlineRecoveryEngine(
            prefill_tok_per_s=hardware.prefill_tokens_per_second.value,
            effective_pcie_bytes_per_ms=hardware.effective_pcie_bytes_per_ms.value,
        )
        self.drift_detector = drift_detector
        self._pending_adapter_ready: dict[tuple[str, str], float] = {}
        self._prefix_cache_hits = 0
        self._last_run: SimulationRun | None = None

    def run(self, requests: list[InferenceRequest]) -> SimulationRun:
        """Simulate all requests and guarantee that completed requests release KV pages."""
        self.pool.clear()
        self._pending_adapter_ready.clear()
        self._prefix_cache_hits = 0
        self.recovery.records.clear()
        if self.drift_detector is not None:
            self.drift_detector.reset()
        copied = [request.copy_for_run() for request in requests]
        input_order = {str(request.id): index for index, request in enumerate(copied)}
        copied.sort(key=lambda request: (request.arrival_time_ms, input_order[str(request.id)]))
        for request in copied:
            prediction, _, predictor_uncertainty = self.predictor.predict(
                request.prompt_tokens, request.adapter_id
            )
            if request.predicted_output_tokens <= 0:
                request.predicted_output_tokens = prediction
            request.uncertainty_q = max(request.uncertainty_q, predictor_uncertainty)
            request.metadata["base_prompt_tokens"] = request.prompt_tokens
            request.metadata["ever_admitted"] = False
            if not request.prefix_token_hash:
                request.prefix_token_hash = f"prefix-{request.id}"

        scenario = (
            requests[0].metadata.get("scenario", self.config.scenario.value)
            if requests
            else self.config.scenario.value
        )
        run = SimulationRun(policy=self.config.policy.value, scenario=str(scenario))
        waiting: list[InferenceRequest] = []
        loading: list[InferenceRequest] = []
        active: dict[str, InferenceRequest] = {}
        pending_index = 0
        now_ms = 0.0
        finished = 0
        iterations = 0
        adapter_hits = 0
        adapter_misses = 0
        total_count = len(copied)

        while finished < total_count:
            ready_loading: list[InferenceRequest] = []
            remaining_loading: list[InferenceRequest] = []
            for request in loading:
                if request.load_ready_time_ms <= now_ms:
                    request.status = RequestStatus.QUEUED
                    request.metadata["adapter_loaded"] = True
                    ready_loading.append(request)
                else:
                    remaining_loading.append(request)
            loading = remaining_loading
            if ready_loading:
                ready_keys = {
                    (request.adapter_id, request.base_model_revision) for request in ready_loading
                }
                for key, ready_at in tuple(self._pending_adapter_ready.items()):
                    if ready_at <= now_ms and key in ready_keys:
                        self._pending_adapter_ready.pop(key, None)
                waiting.extend(ready_loading)

            while pending_index < total_count and copied[pending_index].arrival_time_ms <= now_ms:
                arrival = copied[pending_index]
                waiting.append(arrival)
                pending_index += 1
                if self.drift_detector is not None:
                    event = self.drift_detector.observe(arrival.adapter_id)
                    if event is not None:
                        run.drift_events.append(event)
                        self.pool.mark_declining(set(event.declining_adapters))
                        if self.scheduler is not None:
                            self.scheduler.on_drift(event)
                    elif not self.drift_detector.in_cooldown:
                        self.pool.mark_declining(set())

            candidates = self._rank(waiting, now_ms)
            waiting = []
            deferred: list[InferenceRequest] = []
            for request in candidates:
                if len(active) >= self.config.max_active_requests:
                    deferred.append(request)
                    continue
                key = (request.adapter_id, request.base_model_revision)
                if (
                    request.metadata.get("adapter_loaded", False)
                    and self.pool.adapter_tier(*key) != MemoryTier.HBM
                ):
                    request.metadata["adapter_loaded"] = False
                if not request.metadata.get("adapter_loaded", False):
                    pending_ready = self._pending_adapter_ready.get(key)
                    if pending_ready is not None:
                        request.load_ready_time_ms = pending_ready
                        request.adapter_fetch_wait_ms += max(0.0, pending_ready - now_ms)
                        request.status = RequestStatus.LOADING
                        loading.append(request)
                        continue
                    existing_tier = self.pool.adapter_tier(*key)
                    source_tier = existing_tier or self._initial_tier(request)
                    try:
                        cache_miss = self.pool.load_adapter(
                            request.adapter_id,
                            request.base_model_revision,
                            pages=self.adapter_page_count,
                            source_tier=source_tier,
                            now_ms=now_ms,
                            protected_adapters={
                                (active_request.adapter_id, active_request.base_model_revision)
                                for active_request in active.values()
                            },
                        )
                    except MemoryAllocationError:
                        deferred.append(request)
                        continue
                    if cache_miss:
                        adapter_misses += 1
                    else:
                        adapter_hits += 1
                    transfer_mib = calculate_adapter_mib(
                        self._model_architecture(), self.config.adapter_rank, "all"
                    )
                    fetch_ms = self.latency.adapter_transfer_ms(transfer_mib, source_tier)
                    if source_tier == MemoryTier.CPU:
                        run.pcie_swap_bytes += int(transfer_mib * MIB_BYTES)
                    if fetch_ms > 0:
                        request.adapter_fetch_wait_ms += fetch_ms
                        request.load_ready_time_ms = now_ms + fetch_ms
                        request.status = RequestStatus.LOADING
                        loading.append(request)
                        self._pending_adapter_ready[key] = request.load_ready_time_ms
                        continue
                    request.metadata["adapter_loaded"] = True

                request_id = str(request.id)
                base_prompt = int(request.metadata["base_prompt_tokens"])
                if not request.metadata.get("ever_admitted", False):
                    request.prefill_remaining_tokens = max(
                        0, request.prompt_tokens - self._cached_prefix_tokens(request)
                    )
                    request.metadata["ever_admitted"] = True
                predicted = max(request.predicted_output_tokens, request.generated_tokens)
                uncertainty_extra = (
                    math.ceil(request.predicted_output_tokens * request.uncertainty_q)
                    if self.config.uncertainty_reservation
                    else 0
                )
                request.reserved_tokens = max(
                    request.prompt_tokens,
                    base_prompt + predicted + uncertainty_extra,
                )
                try:
                    self.pool.reserve_kv_tokens(
                        request_id,
                        request.reserved_tokens,
                        protected_adapter=key,
                        protected_adapters={
                            (active_request.adapter_id, active_request.base_model_revision)
                            for active_request in active.values()
                        },
                    )
                except MemoryAllocationError:
                    request.reserved_tokens = max(
                        request.prompt_tokens, base_prompt + request.generated_tokens
                    )
                    try:
                        self.pool.reserve_kv_tokens(
                            request_id,
                            request.reserved_tokens,
                            protected_adapter=key,
                            protected_adapters={
                                (active_request.adapter_id, active_request.base_model_revision)
                                for active_request in active.values()
                            },
                        )
                    except MemoryAllocationError:
                        deferred.append(request)
                        continue
                request.status = (
                    RequestStatus.PREFILL
                    if request.prefill_remaining_tokens > 0
                    else RequestStatus.DECODE
                )
                active[request_id] = request
            waiting.extend(deferred)

            if not active:
                if finished >= total_count:
                    break
                next_events: list[float] = []
                if pending_index < total_count:
                    next_events.append(copied[pending_index].arrival_time_ms)
                if loading:
                    next_events.extend(request.load_ready_time_ms for request in loading)
                if next_events:
                    now_ms = max(now_ms, min(next_events))
                    continue
                if waiting:
                    raise MemoryAllocationError(
                        "waiting requests cannot be admitted even after active work drained"
                    )
                if pending_index >= total_count:
                    break
                continue

            iterations += 1
            if iterations > max(100_000, total_count * 1_000):
                raise RuntimeError("simulation exceeded the deterministic iteration safety limit")
            prefill_requests = [req for req in active.values() if req.prefill_remaining_tokens > 0]
            decode_requests = [req for req in active.values() if req.prefill_remaining_tokens <= 0]
            chunk_by_id: dict[str, int] = {}
            prefill_tokens = 0
            for request in prefill_requests:
                chunk = min(request.prefill_remaining_tokens, self.config.max_prefill_chunk_tokens)
                chunk_by_id[str(request.id)] = chunk
                prefill_tokens += chunk
            decode_tokens = len(decode_requests)
            distinct_adapters = len({request.adapter_id for request in active.values()})
            active_kv_mib = self.pool.used_kv_pages * self.pool.page_size_mib
            step_ms = self.latency.iteration_time_ms(
                prefill_tokens, decode_tokens, active_kv_mib, distinct_adapters
            )
            step_ms = max(step_ms, 0.001)
            iteration = BatchIteration(
                index=iterations - 1,
                start_time_ms=now_ms,
                step_time_ms=step_ms,
                request_ids=list(active),
                prefill_tokens=prefill_tokens,
                decode_tokens=decode_tokens,
                distinct_adapters=distinct_adapters,
            )
            run.iterations.append(iteration)
            if prefill_tokens:
                run.prefill_chunks += len(prefill_requests)

            end_ms = now_ms + step_ms
            completed_now: list[InferenceRequest] = []
            recover_now: list[InferenceRequest] = []
            for request in prefill_requests:
                request.prefill_remaining_tokens -= chunk_by_id[str(request.id)]
                if request.prefill_remaining_tokens <= 0:
                    self.pool.cache_prefix(
                        request.adapter_id,
                        request.base_model_revision,
                        request.prefix_token_hash,
                        {"token_count": request.prompt_tokens},
                    )
                    if request.generated_tokens == 0:
                        request.generated_tokens = 1
                        request.first_token_time_ms = end_ms
                        request.last_token_time_ms = end_ms
                        if self._grow_reservation_if_needed(
                            request,
                            {
                                (active_request.adapter_id, active_request.base_model_revision)
                                for active_request in active.values()
                            },
                        ):
                            recover_now.append(request)
                        elif request.generated_tokens >= request.actual_output_tokens:
                            request.completion_time_ms = end_ms
                            completed_now.append(request)
                    request.status = RequestStatus.DECODE

            for request in decode_requests:
                request.generated_tokens += 1
                request.last_token_time_ms = end_ms
                if request.first_token_time_ms is None:
                    request.first_token_time_ms = end_ms
                if self._grow_reservation_if_needed(
                    request,
                    {
                        (active_request.adapter_id, active_request.base_model_revision)
                        for active_request in active.values()
                    },
                ):
                    recover_now.append(request)
                elif request.generated_tokens >= request.actual_output_tokens:
                    request.completion_time_ms = end_ms
                    completed_now.append(request)

            now_ms = end_ms
            for request in completed_now:
                request.status = RequestStatus.COMPLETE
                request_id = str(request.id)
                reserved_mib = self.pool.kv_pages(request_id) * self.pool.page_size_mib
                self.pool.release_kv(request_id)
                active.pop(request_id, None)
                first_token = request.first_token_time_ms or now_ms
                completion = request.completion_time_ms or now_ms
                ttft = first_token - request.arrival_time_ms
                base_prompt = int(request.metadata["base_prompt_tokens"])
                run.results.append(
                    RequestResult(
                        request_id=request_id,
                        adapter_id=request.adapter_id,
                        arrival_time_ms=request.arrival_time_ms,
                        first_token_time_ms=first_token,
                        completion_time_ms=completion,
                        generated_tokens=request.generated_tokens,
                        ideal_service_ms=max(request.ideal_service_ms, 0.001),
                        e2e_ms=completion - request.arrival_time_ms,
                        slo_ttft_ms=request.slo_ttft_ms,
                        slo_ttft_met=ttft <= request.slo_ttft_ms,
                        adapter_fetch_wait_ms=request.adapter_fetch_wait_ms,
                        slo_tbt_ms=request.slo_tbt_ms,
                        recovery_count=request.recovery_count,
                        reserved_mib=reserved_mib,
                    )
                )
                if self.scheduler is not None:
                    self.scheduler.on_served(request, base_prompt + request.generated_tokens)
                finished += 1

            for request in recover_now:
                request_id = str(request.id)
                if request_id not in active:
                    continue
                current_pages = self.pool.kv_pages(request_id)
                current_kv_bytes = int(current_pages * self.pool.page_size_mib * MIB_BYTES)
                record = self.recovery.recover(request, current_kv_bytes, self.pool)
                run.recovery_records.append(record)
                if record.action == RecoveryAction.CPU_OFFLOAD:
                    run.pcie_swap_bytes += current_kv_bytes * 2
                active.pop(request_id, None)
                delay = (
                    record.recompute_cost_ms
                    if record.action.value == "recompute"
                    else record.cpu_offload_cost_ms
                )
                request.load_ready_time_ms = now_ms + delay
                request.status = RequestStatus.LOADING
                loading.append(request)

            self.pool.assert_invariants()

        run.results.sort(key=lambda result: input_order[result.request_id])
        run.duration_ms = max(
            (result.completion_time_ms for result in run.results), default=now_ms
        ) - min((request.arrival_time_ms for request in copied), default=0.0)
        run.adapter_cache_hits = adapter_hits
        run.adapter_cache_misses = adapter_misses
        run.prefix_cache_hits = self._prefix_cache_hits
        run.recovery_records = list(self.recovery.records)
        if self.drift_detector is not None:
            run.drift_events = list(self.drift_detector.events)
        adapter_requests = adapter_hits + adapter_misses
        run.metrics = compute_metrics(
            run.results,
            run.duration_ms,
            hbm_hit_rate=adapter_hits / adapter_requests if adapter_requests else 0.0,
            pcie_swap_bytes=run.pcie_swap_bytes,
            recovery_count=len(run.recovery_records),
            recompute_recovery_count=sum(
                record.action == RecoveryAction.RECOMPUTE for record in run.recovery_records
            ),
            cpu_offload_recovery_count=sum(
                record.action == RecoveryAction.CPU_OFFLOAD for record in run.recovery_records
            ),
            hbm_peak_utilization=self.pool.peak_hbm_utilization,
        )
        run.metrics["drift_event_count"] = len(run.drift_events)
        run.metrics["prefix_cache_hits"] = run.prefix_cache_hits
        self._last_run = run
        self.pool.assert_invariants()
        return run

    def _rank(self, requests: list[InferenceRequest], now_ms: float) -> list[InferenceRequest]:
        if not requests:
            return []
        if self.scheduler is None:
            return sorted(requests, key=lambda req: req.arrival_time_ms)
        reserved = {
            str(request.id): max(request.prompt_tokens, request.predicted_output_tokens)
            * self.pool.page_size_mib
            / self.pool.page_size_tokens
            for request in requests
        }
        context = SchedulerContext(
            resident_adapters=self.pool.resident_adapter_keys,
            reserved_mib_by_request=reserved,
            pool_mib=max(self.pool.total_pages * self.pool.page_size_mib, 1e-9),
            drift_active=bool(self.drift_detector and self.drift_detector.in_cooldown),
            declining_adapters=(
                set(self.drift_detector.declining_adapters) if self.drift_detector else set()
            ),
        )
        return self.scheduler.rank(requests, now_ms, context)

    def _grow_reservation_if_needed(
        self, request: InferenceRequest, protected_adapters: set[tuple[str, str]]
    ) -> bool:
        base_prompt = int(request.metadata["base_prompt_tokens"])
        needed_tokens = base_prompt + request.generated_tokens
        if needed_tokens <= request.reserved_tokens:
            return False
        try:
            self.pool.reserve_kv_tokens(
                str(request.id),
                needed_tokens,
                protected_adapter=(request.adapter_id, request.base_model_revision),
                protected_adapters=protected_adapters,
            )
        except MemoryAllocationError:
            return True
        request.reserved_tokens = needed_tokens
        return False

    def _cached_prefix_tokens(self, request: InferenceRequest) -> int:
        state = self.pool.get_prefix(
            request.adapter_id, request.base_model_revision, request.prefix_token_hash
        )
        if isinstance(state, dict):
            self._prefix_cache_hits += 1
            return min(request.prompt_tokens, int(state.get("token_count", 0)))
        return 0

    @staticmethod
    def _initial_tier(request: InferenceRequest) -> MemoryTier:
        try:
            return MemoryTier(request.adapter_initial_tier.lower())
        except ValueError:
            return MemoryTier.HBM

    def _model_architecture(self) -> ModelArchitecture:
        from multilora_sim.core.hardware import MODEL_ARCHITECTURES

        return MODEL_ARCHITECTURES[self.config.model_id]
