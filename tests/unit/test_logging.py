from __future__ import annotations

import pytest

from multilora_sim.core.logging import LogContext, get_logger


def test_log_context_logs_success_and_propagates_errors() -> None:
    assert get_logger("multilora_sim.test").name == "multilora_sim.test"
    with LogContext("test", request_id="r1"):
        pass
    with pytest.raises(RuntimeError, match="expected"), LogContext("failure", phase="unit"):
        raise RuntimeError("expected")
