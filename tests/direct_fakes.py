import asyncio
import threading
from collections import deque
from collections.abc import AsyncIterator, Callable, Collection, Sequence

import pytest

from tests.fakes import FakeStream, FakeTransport
from tests.motion_fakes import descent_data
from tutor.cost import TurnUsage
from tutor.direct.scene import SceneFault, StageScene
from tutor.input_path import InputEvent
from tutor.motion.schema import SceneData
from tutor.reasoning import Conversation, TurnChunk
from tutor.speech import Chunk, OnPlay, OnSpoken

HANG_GUARD_S = 20.0
DELTA_CHARS = 7


class ScriptedSource:
    def __init__(self, events: Sequence[InputEvent]) -> None:
        self._events = events
        self._free = 0
        self._taken = 0
        self._changed = asyncio.Event()
        self._moved = asyncio.Event()
        self.drained = asyncio.Event()

    def release(self, count: int = 1) -> None:
        self._free += count
        self._changed.set()

    def end(self) -> None:
        self.release(len(self._events) + 1)

    async def took(self, count: int) -> None:
        async def seen() -> None:
            while self._taken < count:
                self._moved.clear()
                await self._moved.wait()

        await asyncio.wait_for(seen(), HANG_GUARD_S)

    async def events(self) -> AsyncIterator[InputEvent]:
        for at in range(len(self._events) + 1):
            self._taken = at
            self._moved.set()
            while self._free <= at:
                self._changed.clear()
                await self._changed.wait()
            if at < len(self._events):
                yield self._events[at]
        self.drained.set()


class TimedSpeaker:
    def __init__(
        self,
        timings: Sequence[tuple[int, int]] = (),
        hold_before: int | None = None,
        fail_before: int | None = None,
        log: list[object] | None = None,
    ) -> None:
        self._timings = timings
        self._hold_before = hold_before
        self._fail_before = fail_before
        self._log = [] if log is None else log
        self._gate = asyncio.Event()
        self._busy = False
        self.held = asyncio.Event()
        self.spoken: list[str] = []
        self.cancelled: list[int] = []

    def release(self) -> None:
        self._gate.set()

    async def speak(
        self, chunks: AsyncIterator[Chunk], on_play: OnPlay, on_spoken: OnSpoken
    ) -> None:
        if self._busy:
            raise RuntimeError("an utterance is already in flight")
        self._busy = True
        pulled = 0
        try:
            async for chunk in chunks:
                at = len(self.spoken)
                self.spoken.append(chunk.text)
                pulled += 1
                if at + 1 == self._hold_before:
                    self.held.set()
                    await self._gate.wait()
                if at + 1 == self._fail_before:
                    raise RuntimeError("synthesis failed")
                lead_ms, audio_ms = self._timings[at] if at < len(self._timings) else (0, 0)
                await on_play(chunk, lead_ms)
                await on_spoken(chunk, lead_ms, audio_ms)
        except asyncio.CancelledError:
            self.cancelled.append(pulled)
            self._log.append("speak cancelled")
            raise
        finally:
            self._busy = False


class Hold(asyncio.Event):
    def __init__(self) -> None:
        super().__init__()
        self.dropped = 0
        self.reached = asyncio.Event()

    async def wait(self) -> bool:
        self.reached.set()
        try:
            return await super().wait()
        except asyncio.CancelledError:
            self.dropped += 1
            raise


class Timeline:
    def __init__(self) -> None:
        self.now = 0.0
        self.woken = 0
        self.parked_at: list[float] = []
        self._changed = asyncio.Event()
        self._paces: list[tuple[float, asyncio.Future[None]]] = []

    def __call__(self) -> float:
        return self.now

    async def pace(self, wait: float) -> None:
        reached = asyncio.get_running_loop().create_future()
        reached.add_done_callback(lambda _: self._changed.set())
        self._paces.append((self.now + wait, reached))
        self.parked_at.append(self.now + wait)
        self._changed.set()
        await reached
        self.woken += 1
        self._changed.set()

    def due(self) -> list[float]:
        return sorted(due for due, reached in self._paces if not reached.done())

    async def parked(self) -> float:
        async def seen() -> float:
            while not self.due():
                self._changed.clear()
                await self._changed.wait()
            return self.due()[0]

        return await asyncio.wait_for(seen(), HANG_GUARD_S)

    async def holds(self, *dues: float) -> None:
        async def seen() -> None:
            while self.due() != pytest.approx(sorted(dues)):
                self._changed.clear()
                await self._changed.wait()

        await asyncio.wait_for(seen(), HANG_GUARD_S)

    async def woke(self, count: int) -> None:
        async def seen() -> None:
            while self.woken < count:
                self._changed.clear()
                await self._changed.wait()

        await asyncio.wait_for(seen(), HANG_GUARD_S)

    def advance(self, to: float) -> None:
        self.now = to
        for due, reached in self._paces:
            if due <= to and not reached.done():
                reached.set_result(None)


class Page(FakeTransport):
    def __init__(self, closed: bool = False, log: list[object] | None = None) -> None:
        super().__init__()
        self._log = [] if log is None else log
        self._changed = asyncio.Event()
        self._opened = asyncio.Event()
        if not closed:
            self._opened.set()

    def open(self) -> None:
        self._opened.set()

    def flush_playout(self) -> None:
        super().flush_playout()
        self._log.append("flush")

    async def send_json(self, payload: dict[str, object]) -> None:
        await self._opened.wait()
        await super().send_json(payload)
        self._log.append(payload)
        self._changed.set()

    def got(self, **fields: object) -> list[dict[str, object]]:
        return [
            payload
            for payload in self.sent
            if all(payload.get(key) == value for key, value in fields.items())
        ]

    async def saw(self, times: int = 1, **fields: object) -> None:
        async def seen() -> None:
            while len(self.got(**fields)) < times:
                self._changed.clear()
                await self._changed.wait()

        await asyncio.wait_for(seen(), HANG_GUARD_S)


Step = str | TurnChunk | asyncio.Event | BaseException


class GatedStream(FakeStream):
    def __init__(self, *steps: Step, usage: TurnUsage | None = None) -> None:
        self._steps = [
            TurnChunk(kind="spoken", text=step) if isinstance(step, str) else step for step in steps
        ]
        chunks = [step for step in self._steps if isinstance(step, TurnChunk)]
        super().__init__(chunks, finish_reason="stop", usage=usage)
        self.log: list[object] = []

    async def _drain(self) -> AsyncIterator[TurnChunk]:
        self.started.set()
        for step in self._steps:
            if isinstance(step, TurnChunk):
                yield step
            elif isinstance(step, BaseException):
                raise step
            else:
                await step.wait()

    async def cancel(self) -> None:
        await super().cancel()
        self.log.append("stream cancelled")


def reply_stream(text: str, usage: TurnUsage | None = None) -> GatedStream:
    deltas = [text[at : at + DELTA_CHARS] for at in range(0, len(text), DELTA_CHARS)]
    return GatedStream(*deltas, usage=usage)


def scripted(stream: FakeStream) -> str:
    return "".join(chunk.text for chunk in stream._chunks if chunk.kind == "spoken")


class ScriptedReasoning:
    def __init__(
        self,
        replies: Sequence[str | FakeStream],
        clock: Callable[[], float] = lambda: 0.0,
        log: list[object] | None = None,
    ) -> None:
        self._streams = deque(
            reply_stream(reply) if isinstance(reply, str) else reply for reply in replies
        )
        self._clock = clock
        self._changed = asyncio.Event()
        self.scripts = [scripted(stream) for stream in self._streams]
        self.messages: list[list[dict[str, object]]] = []
        self.calls: list[dict[str, object]] = []
        self.times: list[float] = []
        for stream in self._streams:
            if isinstance(stream, GatedStream) and log is not None:
                stream.log = log

    def start_turn(self, prompt: Conversation, **kwargs: object) -> FakeStream:
        self.messages.append([dict(message) for message in prompt.messages()])
        self.calls.append(kwargs)
        self.times.append(self._clock())
        self._changed.set()
        return self._streams.popleft()

    async def made(self, count: int) -> None:
        async def seen() -> None:
            while len(self.calls) < count:
                self._changed.clear()
                await self._changed.wait()

        await asyncio.wait_for(seen(), HANG_GUARD_S)


class SceneCompiler:
    def __init__(
        self,
        faulty: Collection[str] = (),
        gate: threading.Event | None = None,
        only: Callable[[StageScene], bool] = lambda scene: True,
    ) -> None:
        self.data = descent_data()
        self.scenes: list[StageScene] = []
        self.threads: list[int] = []
        self._faulty = faulty
        self._gate = gate
        self._only = only
        self._called = threading.Event()

    def __call__(self, scene: StageScene) -> SceneData:
        self.scenes.append(scene)
        self.threads.append(threading.get_ident())
        self._called.set()
        if not self._only(scene):
            return self.data
        if self._gate is not None:
            self._gate.wait(HANG_GUARD_S)
        if scene.scene_id in self._faulty:
            raise SceneFault("overlap")
        return self.data

    async def called(self) -> bool:
        return await asyncio.to_thread(self._called.wait, HANG_GUARD_S)
