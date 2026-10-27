import asyncio
import logging

import pytest

from tutor import loop_lag
from tutor.loop_lag import watch_loop_lag

THREE_TICKS_S = 0.3


class FakeClock:
    def __init__(self) -> None:
        self.ms = 0

    def __call__(self) -> float:
        return self.ms / 1000


class ScriptedSleep:
    def __init__(self, clock: FakeClock, wakes_ms: list[int]) -> None:
        self._clock = clock
        self._wakes_ms = list(wakes_ms)
        self.drained = asyncio.Event()

    async def __call__(self, seconds: float) -> None:
        if not self._wakes_ms:
            self.drained.set()
            await asyncio.Future()
        self._clock.ms += self._wakes_ms.pop(0)


@pytest.fixture(autouse=True)
def short_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loop_lag, "LAG_WINDOW_S", THREE_TICKS_S)


async def run_until_drained(wakes_ms: list[int]) -> None:
    clock = FakeClock()
    sleep = ScriptedSleep(clock, wakes_ms)
    monitor = asyncio.create_task(watch_loop_lag(sleep, clock))
    await sleep.drained.wait()
    monitor.cancel()
    with pytest.raises(asyncio.CancelledError):
        await monitor


def lag_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in caplog.messages if m.startswith("loop.lag ")]


async def test_lag_is_each_ticks_lateness(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="tutor.loop_lag"):
        await run_until_drained([100, 130, 105])

    assert lag_lines(caplog) == ["loop.lag window_s=0.3 n=3 p95_ms=30 max_ms=30"]


async def test_each_window_logs_one_line_and_starts_afresh(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="tutor.loop_lag"):
        await run_until_drained([100, 130, 105, 100, 110, 100])

    assert lag_lines(caplog) == [
        "loop.lag window_s=0.3 n=3 p95_ms=30 max_ms=30",
        "loop.lag window_s=0.3 n=3 p95_ms=10 max_ms=10",
    ]


async def test_cancel_ends_the_monitor_without_a_partial_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="tutor.loop_lag"):
        await run_until_drained([100, 130])

    assert lag_lines(caplog) == []
