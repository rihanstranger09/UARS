"""Small structured logging helpers without a third-party runtime dependency."""

from __future__ import annotations

import logging
import time
from types import TracebackType
from typing import Any, Literal


def get_logger(name: str = "multilora_sim") -> logging.Logger:
    """Return a package-scoped logger, leaving handler configuration to the host app."""
    return logging.getLogger(name)


class LogContext:
    """Log operation boundaries and elapsed time with stable structured fields."""

    def __init__(self, operation: str, **fields: Any) -> None:
        self.operation = operation
        self.fields = fields
        self.logger = get_logger()
        self.started_at = 0.0

    def __enter__(self) -> LogContext:
        self.started_at = time.perf_counter()
        self.logger.info("operation_started", extra={"operation": self.operation, **self.fields})
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        elapsed_ms = (time.perf_counter() - self.started_at) * 1000.0
        data = {"operation": self.operation, "elapsed_ms": elapsed_ms, **self.fields}
        if exc is None:
            self.logger.info("operation_completed", extra=data)
        else:
            self.logger.exception(
                "operation_failed",
                extra={**data, "error_type": exc_type.__name__ if exc_type else "unknown"},
            )
        return False
