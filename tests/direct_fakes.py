import asyncio
from collections import deque
from collections.abc import AsyncIterator, Sequence

from tests.fakes import FakeStream, FakeTransport
from tutor.cost import TurnUsage
from tutor.input_path import InputEvent
from tutor.reasoning import Conversation
from tutor.speech import Chunk, OnPlay, OnSpoken

HANG_GUARD_S = 20.0
DELTA_CHARS = 7


class ScriptedSource:
    def __init__(self, events: Sequence[InputEvent]) -> None:
        self._events = events
        self._free = 0
        self._changed = asyncio.Event()
        self.drained = asyncio.Event()

    def release(self, count: int = 1) -> None:
        self._free += count
        self._changed.set()

    def end(self) -> None:
        self.release(len(self._events) + 1)

    async def events(self) -> AsyncIterator[InputEvent]:
        for at in range(len(self._events) + 1):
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
    ) -> None:
        self._timings = timings
        self._hold_before = hold_before
        self._fail_before = fail_before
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
            raise
        finally:
            self._busy = False


class Hold(asyncio.Event):
    def __init__(self) -> None:
        super().__init__()
        self.dropped = 0

    async def wait(self) -> bool:
        try:
            return await super().wait()
        except asyncio.CancelledError:
            self.dropped += 1
            raise


class Timeline:
    def __init__(self) -> None:
        self.now = 0.0
        self._changed = asyncio.Event()
        self._paces: list[tuple[float, asyncio.Future[None]]] = []

    def __call__(self) -> float:
        return self.now

    async def pace(self, wait: float) -> None:
        reached = asyncio.get_running_loop().create_future()
        self._paces.append((self.now + wait, reached))
        self._changed.set()
        await reached

    def due(self) -> list[float]:
        return sorted(due for due, reached in self._paces if not reached.done())

    async def parked(self) -> float:
        async def seen() -> float:
            while not self.due():
                self._changed.clear()
                await self._changed.wait()
            return self.due()[0]

        return await asyncio.wait_for(seen(), HANG_GUARD_S)

    def advance(self, to: float) -> None:
        self.now = to
        for due, reached in self._paces:
            if due <= to and not reached.done():
                reached.set_result(None)


class Page(FakeTransport):
    def __init__(self, closed: bool = False) -> None:
        super().__init__()
        self._changed = asyncio.Event()
        self._opened = asyncio.Event()
        if not closed:
            self._opened.set()

    def open(self) -> None:
        self._opened.set()

    async def send_json(self, payload: dict[str, object]) -> None:
        await self._opened.wait()
        await super().send_json(payload)
        self._changed.set()

    def got(self, **fields: object) -> list[dict[str, object]]:
        return [
            payload
            for payload in self.sent
            if all(payload.get(key) == value for key, value in fields.items())
        ]

    async def saw(self, **fields: object) -> None:
        async def seen() -> None:
            while not self.got(**fields):
                self._changed.clear()
                await self._changed.wait()

        await asyncio.wait_for(seen(), HANG_GUARD_S)


def reply_stream(text: str, usage: TurnUsage | None = None) -> FakeStream:
    deltas = [text[at : at + DELTA_CHARS] for at in range(0, len(text), DELTA_CHARS)]
    return FakeStream([], finish_reason="stop", content=deltas, usage=usage)


class ScriptedReasoning:
    def __init__(self, replies: Sequence[str | FakeStream]) -> None:
        self._streams = deque(
            reply_stream(reply) if isinstance(reply, str) else reply for reply in replies
        )
        self.messages: list[list[dict[str, object]]] = []
        self.calls: list[dict[str, object]] = []

    def start_turn(self, prompt: Conversation, **kwargs: object) -> FakeStream:
        self.messages.append([dict(message) for message in prompt.messages()])
        self.calls.append(kwargs)
        return self._streams.popleft()
