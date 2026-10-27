import asyncio
import logging
import time
from collections import deque
from collections.abc import AsyncIterator
from concurrent.futures import Future

import numpy as np
from pydantic import BaseModel

from tutor.constants import FRAME_MS, FRAME_SAMPLES
from tutor.endpointer import Endpointer, EndpointEvent
from tutor.stt import Recognizer, RecognizerStream
from tutor.transport import Connection
from tutor.vad import SileroVad

logger = logging.getLogger(__name__)

START_FRAMES = 3
START_THRESHOLD = 0.5
PRE_ROLL_FRAMES = 2


class SpeechStarted(BaseModel):
    pass


class PartialTranscript(BaseModel):
    text: str


class EndOfTurn(BaseModel):
    text: str


InputEvent = SpeechStarted | PartialTranscript | EndOfTurn


class InputPath:
    def __init__(self, connection: Connection, vad: SileroVad, recognizer: Recognizer) -> None:
        self._frames = connection.frames()
        self._vad = vad
        self._recognizer = recognizer
        self._endpointer = Endpointer(start_frames=START_FRAMES, start_threshold=START_THRESHOLD)
        # the confirming frames are still in the deque at SPEECH_START and eat into its room
        self._pre_roll: deque[np.ndarray] = deque(maxlen=START_FRAMES + PRE_ROLL_FRAMES)
        self._stream: RecognizerStream | None = None
        self._utterances = 0
        self._fed = 0
        self._final: Future[str] | None = None
        self._ended = (0, 0, 0.0)
        self._latest = ""
        self._partial_text = ""
        self._since_silence = 0

    def set_keyterms(self, terms: list[str]) -> None:
        self._recognizer.worker.submit(self._recognizer.set_keyterms, terms)

    def set_end_window(self, ms: int) -> None:
        self._endpointer.set_window(ms)

    @property
    def partial_transcript(self) -> str:
        return self._partial_text

    async def events(self) -> AsyncIterator[InputEvent]:
        loop = asyncio.get_running_loop()
        hop: asyncio.Future[float] | None = None
        try:
            async for frame in self._frames:
                if self._stream is not None:
                    self._feed(frame)
                else:
                    self._pre_roll.append(frame)

                hop = loop.run_in_executor(None, self._vad, frame)
                probability = await asyncio.shield(hop)

                event = self._endpointer.push(probability)
                self._since_silence += 1

                if event is EndpointEvent.SPEECH_START:
                    if self._final is not None:
                        await asyncio.shield(asyncio.wrap_future(self._final))
                        yield self._end_of_turn()
                    self._open(loop)
                    yield SpeechStarted()
                elif event is EndpointEvent.SILENCE_START:
                    self._since_silence = 1
                elif event is EndpointEvent.END_OF_TURN:
                    self._final = self._recognizer.worker.submit(self._stream.finish)
                    self._ended = (
                        self._fed * FRAME_SAMPLES,
                        self._since_silence * FRAME_MS,
                        time.perf_counter(),
                    )
                    self._stream = None
                    self._latest = ""
                    self._partial_text = ""

                if self._final is not None and self._final.done():
                    yield self._end_of_turn()
                if self._stream is not None and self._latest != self._partial_text:
                    self._partial_text = self._latest
                    yield PartialTranscript(text=self._partial_text)

            if self._final is not None:
                await asyncio.shield(asyncio.wrap_future(self._final))
                yield self._end_of_turn()
        finally:
            if self._stream is not None:
                self._recognizer.worker.submit(self._stream.close)
                self._stream = None
            # a pending finish() is left to run: it closes its own stream
            self._final = None
            self._pre_roll.clear()
            self._latest = ""
            self._partial_text = ""
            self._endpointer.reset()
            # a cancelled hop runs on, and a reset written before it finishes gets overwritten
            if hop is not None and not hop.done():
                await hop
            self._vad.reset()

    def _open(self, loop: asyncio.AbstractEventLoop) -> None:
        self._utterances += 1
        number = self._utterances

        def on_partial(text: str) -> None:
            loop.call_soon_threadsafe(self._partial_arrived, number, text)

        self._stream = self._recognizer.stream(on_partial)
        self._fed = 0
        for frame in self._pre_roll:
            self._feed(frame)
        self._pre_roll.clear()

    def _feed(self, frame: np.ndarray) -> None:
        self._recognizer.worker.submit(self._stream.feed, frame)
        self._fed += 1

    def _partial_arrived(self, number: int, text: str) -> None:
        if number == self._utterances and self._stream is not None:
            self._latest = text

    def _end_of_turn(self) -> EndOfTurn:
        final, self._final = self._final, None
        text = final.result()
        samples, silence_ms, ended_at = self._ended
        # the wait runs from finish() going to the worker to the frame its text is handed on at
        logger.info(
            "end_of_turn samples=%d silence_ms=%d final_wait_ms=%d",
            samples,
            silence_ms,
            int((time.perf_counter() - ended_at) * 1000),
        )
        return EndOfTurn(text=text)

    async def aclose(self) -> None:
        await self._frames.aclose()
