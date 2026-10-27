import asyncio
import contextlib
import logging
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import NamedTuple

import numpy as np

from tutor.constants import TTS_SAMPLE_RATE
from tutor.transport import Connection
from tutor.tts import PocketSynthesizer

logger = logging.getLogger(__name__)


class Chunk(NamedTuple):
    id: int
    text: str


OnPlay = Callable[[Chunk, int], Awaitable[None]]
OnSpoken = Callable[[Chunk, int, int], Awaitable[None]]
Item = np.ndarray | Exception | None


def _ms(start: float, end: float) -> int:
    return int((end - start) * 1000)


class Speaker:
    def __init__(
        self,
        synth: PocketSynthesizer,
        transport: Connection,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._synth = synth
        self._transport = transport
        self._clock = clock
        self._utterance: asyncio.Task[None] | None = None

    def _produce(self, text: str, stop: threading.Event, post: Callable[[Item], None]) -> None:
        with contextlib.closing(self._synth.stream(text, stop)) as chunks:
            try:
                while not stop.is_set():
                    pcm = next(chunks, None)
                    post(pcm)
                    if pcm is None:
                        return
            except Exception as error:
                post(error)
                raise

    async def _clause(self, chunk: Chunk, on_play: OnPlay, on_spoken: OnSpoken) -> None:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Item] = asyncio.Queue()
        stop = threading.Event()

        def post(item: Item) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, item)

        start = self._clock()
        producer = loop.run_in_executor(self._synth.worker, self._produce, chunk.text, stop, post)
        samples = end = 0
        first_at = last_at = start
        try:
            while (pcm := await queue.get()) is not None:
                if isinstance(pcm, Exception):
                    await producer
                last_at = self._clock()
                if samples:
                    await self._transport.play(pcm)
                    end = int(self._transport.playout_backlog_s() * 1000)
                    samples += len(pcm)
                    continue
                first_at = last_at
                backlog = self._transport.playout_backlog_s()
                await self._transport.play(pcm)
                end = int(self._transport.playout_backlog_s() * 1000)
                samples += len(pcm)
                await on_play(chunk, int(backlog * 1000))
        except BaseException:
            stop.set()
            raise
        total = samples * 1000 // TTS_SAMPLE_RATE
        audio_ms = min(total, end)
        logger.info(
            "tts.synthesize words=%d audio_ms=%d first_ms=%d ms=%d late_ms=%d",
            len(chunk.text.split()),
            total,
            _ms(start, first_at),
            _ms(start, last_at),
            total - audio_ms,
        )
        await on_spoken(chunk, end - audio_ms, audio_ms)

    async def _drain(
        self, chunks: AsyncIterator[Chunk], on_play: OnPlay, on_spoken: OnSpoken
    ) -> None:
        start = self._clock()
        first = True

        async def on_first_play(chunk: Chunk, lead_ms: int) -> None:
            nonlocal first
            if first:
                first = False
                words = len(chunk.text.split())
                logger.info("tts.first_audio words=%d ms=%d", words, _ms(start, self._clock()))
            await on_play(chunk, lead_ms)

        async for chunk in chunks:
            await self._clause(chunk, on_first_play, on_spoken)

    async def speak(
        self, chunks: AsyncIterator[Chunk], on_play: OnPlay, on_spoken: OnSpoken
    ) -> None:
        if self._utterance is not None and not self._utterance.done():
            raise RuntimeError("an utterance is already in flight")
        utterance = asyncio.create_task(self._drain(chunks, on_play, on_spoken))
        self._utterance = utterance
        try:
            await utterance
        finally:
            if self._utterance is utterance:
                self._utterance = None

    async def cancel(self) -> None:
        utterance = self._utterance
        if utterance is None or utterance.done():
            return
        self._transport.flush_playout()
        utterance.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await utterance
