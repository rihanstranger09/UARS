from __future__ import annotations

import pytest

from multilora_sim.bot import MultiLoRASimBot
from multilora_sim.core.config import SimulationConfig


@pytest.mark.asyncio
async def test_async_bot_facade_runs_and_cleans_up() -> None:
    config = SimulationConfig(request_count=8, seed=2)
    async with MultiLoRASimBot(config) as bot:
        run = await bot.run()
        assert len(run.results) == 8
        assert bot.get_statistics()["request_count"] == 8
    assert bot.closed


@pytest.mark.asyncio
async def test_quick_run_returns_summary() -> None:
    summary = await MultiLoRASimBot.quick_run(SimulationConfig(request_count=4, seed=3))
    assert summary.request_count == 4
    assert summary.metrics


@pytest.mark.asyncio
async def test_bot_lifecycle_errors_and_injected_evaluator() -> None:
    config = SimulationConfig(request_count=2, seed=5)
    bot = MultiLoRASimBot(config, evaluator=lambda run: {"evaluated": len(run.results)})
    assert bot.get_statistics()["request_count"] == 0
    run = await bot.run()
    assert run.metrics == {"evaluated": 2}
    bot.cleanup()
    bot.cleanup()
    assert bot.closed
    with pytest.raises(RuntimeError, match="closed"):
        await bot.run()
    with pytest.raises(RuntimeError, match="closed"):
        await bot.__aenter__()


@pytest.mark.asyncio
async def test_bot_installs_shift_detector_only_for_shift_scenario() -> None:
    stable = MultiLoRASimBot(SimulationConfig(request_count=1))
    shifted = MultiLoRASimBot(SimulationConfig(request_count=1, scenario="abrupt_shift"))
    assert stable.drift_detector is None
    assert shifted.drift_detector is not None
    stable.cleanup()
    shifted.cleanup()
