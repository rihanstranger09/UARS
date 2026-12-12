"""Deterministic Multi-LoRA serving and UARS simulation public API."""

from multilora_sim.bot import MultiLoRASimBot
from multilora_sim.core.config import (
    BenchmarkMatrixConfig,
    SimulationConfig,
    load_benchmark_config,
    load_config,
)
from multilora_sim.core.enums import (
    ExportFormat,
    MemoryTier,
    ParameterProvenance,
    PolicyType,
    RecoveryAction,
    RequestStatus,
    ScenarioType,
)
from multilora_sim.core.exceptions import (
    ConfigurationError,
    ExportError,
    MemoryAllocationError,
    MultiLoRASimError,
    SchedulerError,
    WorkloadLoadError,
)
from multilora_sim.core.hardware import (
    HARDWARE_PROFILES,
    MODEL_ARCHITECTURES,
    HardwareProfile,
    ModelArchitecture,
    ProvenanceValue,
    calculate_adapter_mib,
    calculate_kv_bytes_per_token,
    calculate_usable_pool_mib,
    get_hardware_profile,
)
from multilora_sim.core.models import (
    AblationRow,
    AdapterSlot,
    AdapterSpec,
    BatchIteration,
    DriftEvent,
    InferenceRequest,
    PolicyBenchmarkRow,
    QualityAuditReport,
    RecoveryRecord,
    RequestResult,
    SchedulerContext,
    SimulationRun,
    SimulationSummary,
)
from multilora_sim.drift.detector import (
    DistributionShiftDetector,
    jensen_shannon_divergence,
    total_variation_distance,
)
from multilora_sim.engine.recovery import BaseRecoveryStrategy, OnlineRecoveryEngine
from multilora_sim.engine.simulator import SimulationEngine
from multilora_sim.evaluation.ablation import run_ablation
from multilora_sim.evaluation.benchmark import BenchmarkOutcome, run_benchmark_matrix
from multilora_sim.evaluation.metrics import compute_metrics, jains_fairness_index
from multilora_sim.memory.unified_pool import UnifiedPagePool
from multilora_sim.predictor.base import BaseLengthPredictor
from multilora_sim.predictor.mllp import MLLPPredictor
from multilora_sim.schedulers import (
    AdapterFirstScheduler,
    FCFSScheduler,
    MeSSApproxScheduler,
    UARSScheduler,
    VTCScheduler,
)
from multilora_sim.schedulers.base import BaseScheduler, create_scheduler
from multilora_sim.sources.base import BaseWorkloadSource
from multilora_sim.sources.file_loader import TraceFileSource, UnifiedWorkloadLoader
from multilora_sim.sources.synthetic import SyntheticWorkloadSource
from multilora_sim.storage.base import BaseExporter
from multilora_sim.storage.exporter import ResultExporter

__version__ = "0.1.0"
__author__ = "UARS contributors"
__description__ = "Multi-LoRA serving and uncertainty-aware scheduling simulator"

__all__ = [
    "AblationRow",
    "AdapterFirstScheduler",
    "AdapterSlot",
    "AdapterSpec",
    "BaseExporter",
    "BaseLengthPredictor",
    "BaseRecoveryStrategy",
    "BaseScheduler",
    "BaseWorkloadSource",
    "BatchIteration",
    "BenchmarkMatrixConfig",
    "BenchmarkOutcome",
    "ConfigurationError",
    "DistributionShiftDetector",
    "DriftEvent",
    "ExportError",
    "ExportFormat",
    "FCFSScheduler",
    "HARDWARE_PROFILES",
    "HardwareProfile",
    "InferenceRequest",
    "MODEL_ARCHITECTURES",
    "MLLPPredictor",
    "MeSSApproxScheduler",
    "MemoryAllocationError",
    "MemoryTier",
    "ModelArchitecture",
    "MultiLoRASimBot",
    "MultiLoRASimError",
    "OnlineRecoveryEngine",
    "ParameterProvenance",
    "PolicyBenchmarkRow",
    "PolicyType",
    "ProvenanceValue",
    "QualityAuditReport",
    "RecoveryAction",
    "RecoveryRecord",
    "RequestResult",
    "RequestStatus",
    "ResultExporter",
    "ScenarioType",
    "SchedulerContext",
    "SchedulerError",
    "SimulationConfig",
    "SimulationEngine",
    "SimulationRun",
    "SimulationSummary",
    "SyntheticWorkloadSource",
    "TraceFileSource",
    "UARSScheduler",
    "UnifiedPagePool",
    "UnifiedWorkloadLoader",
    "VTCScheduler",
    "WorkloadLoadError",
    "__author__",
    "__description__",
    "__version__",
    "calculate_adapter_mib",
    "calculate_kv_bytes_per_token",
    "calculate_usable_pool_mib",
    "compute_metrics",
    "create_scheduler",
    "get_hardware_profile",
    "jains_fairness_index",
    "jensen_shannon_divergence",
    "load_benchmark_config",
    "load_config",
    "run_ablation",
    "run_benchmark_matrix",
    "total_variation_distance",
]
