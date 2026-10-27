import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)

LAG_TICK_S = 0.1
LAG_WINDOW_S = 30


async def watch_loop_lag(
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] = time.perf_counter,
) -> None:
    lags_ms: list[int] = []
    window_start = clock()
    while True:
        asked = clock()
        await sleep(LAG_TICK_S)
        woke = clock()
        lags_ms.append(max(0, round((woke - asked - LAG_TICK_S) * 1000)))
        if woke - window_start < LAG_WINDOW_S:
            continue
        ranked = sorted(lags_ms)
        logger.info(
            "loop.lag window_s=%g n=%d p95_ms=%d max_ms=%d",
            LAG_WINDOW_S,
            len(ranked),
            ranked[math.ceil(0.95 * len(ranked)) - 1],
            ranked[-1],
        )
        lags_ms = []
        window_start = woke
