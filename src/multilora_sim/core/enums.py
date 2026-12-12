"""Closed vocabularies shared across the package."""

from __future__ import annotations

from enum import StrEnum


class PolicyType(StrEnum):
    FCFS = "FCFS"
    ADAPTER_FIRST = "Adapter-First"
    VTC = "VTC"
    MESS_APPROX = "MeSSApproxScheduler"
    UARS = "UARS"


class MemoryTier(StrEnum):
    HBM = "hbm"
    CPU = "cpu"
    COLD = "cold"


class RecoveryAction(StrEnum):
    RECOMPUTE = "recompute"
    CPU_OFFLOAD = "cpu_offload"


class RequestStatus(StrEnum):
    QUEUED = "queued"
    LOADING = "loading"
    PREFILL = "prefill"
    DECODE = "decode"
    RECOVERING = "recovering"
    COMPLETE = "complete"
    FAILED = "failed"


class ExportFormat(StrEnum):
    CSV = "csv"
    JSONL = "jsonl"
    JSON = "json"
    MARKDOWN = "markdown"


class ScenarioType(StrEnum):
    STEADY_UNIFORM = "steady_uniform"
    SKEWED_ZIPF = "skewed_zipf"
    ABRUPT_SHIFT = "abrupt_shift"
    HIGH_UNCERTAINTY_LONGTAIL = "high_uncertainty_longtail"
    TIGHT_VRAM_ADVERSARIAL = "tight_vram_adversarial"


class ParameterProvenance(StrEnum):
    ANALYTICAL = "analytical"
    THEORETICAL_FLOOR = "theoretical_floor"
    EMPIRICAL_RANGE = "empirical_range"
