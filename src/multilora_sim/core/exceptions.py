"""Domain-specific exception hierarchy."""


class MultiLoRASimError(Exception):
    """Base class for expected simulator failures."""


class ConfigurationError(MultiLoRASimError):
    """Invalid or unreadable configuration."""


class WorkloadLoadError(MultiLoRASimError):
    """A workload source failed to load or validate a trace."""


class MemoryAllocationError(MultiLoRASimError):
    """HBM page allocation failed without violating pool state."""


class SchedulerError(MultiLoRASimError):
    """A scheduling policy received invalid state or failed to rank work."""


class ExportError(MultiLoRASimError):
    """A report or artifact could not be written."""
