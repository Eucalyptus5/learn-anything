import asyncio
import logging
import re
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
import pytest

from tutor.constants import FRAME_SAMPLES, SAMPLE_RATE
from tutor.endpointer import LONG_WINDOW_MS
from tutor.input_path import (
    PRE_ROLL_FRAMES,
    START_FRAMES,
    EndOfTurn,
    InputEvent,
    InputPath,
    PartialTranscript,
    SpeechStarted,
)

HANG_GUARD_S = 20.0
SPEECH_FRAMES = 40
SILENCE_FRAMES = 20
CANONICAL = [0.9] * SPEECH_FRAMES + [0.0] * SILENCE_FRAMES
# a 500 ms window closes on the 16th silent frame, so the turn is frames 0 to 55
END_FRAME = SPEECH_FRAMES + 15
FINAL_TEXT = "the prior is a belief"
END_SPAN = re.compile(r"^end_of_turn samples=(\d+) silence_ms=(\d+) final_wait_ms=\d+$")


class FakeConnection:
    def __init__(self, audio: list[np.ndarray]) -> None:
        self._audio = audio
        self.handed = 0
        self.closed = False

    async def frames(self) -> AsyncIterator[np.ndarray]:
        try:
            for frame in self._audio:
                self.handed += 1
                yield frame
        finally:
            self.closed = True


class FakeVad:
    def __init__(self, probabilities: list[float]) -> None:
        self._probabilities = list(probabilities)
        self.threads: list[int] = []
        self.resets = 0

    def __call__(self, frame: np.ndarray) -> float:
        self.threads.append(threading.get_ident())
        return self._probabilities.pop(0)

    def reset(self) -> None:
        self.resets += 1


class HeldVad(FakeVad):
    def __init__(
        self,
        probabilities: list[float],
        release: threading.Event,
        started: asyncio.Event,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        super().__init__(probabilities)
        self._release = release
        self._started = started
        self._loop = loop
        self.log: list[str] = []

    def __call__(self, frame: np.ndarray) -> float:
        self.log.append("call")
        self._loop.call_soon_threadsafe(self._started.set)
        self._release.wait()
        probability = super().__call__(frame)
        self.log.append("done")
        return probability

    def reset(self) -> None:
        self.log.append("reset")
        super().reset()


class FakeRecognizerStream:
    def __init__(self, owner: "FakeRecognizer", on_partial: Callable[[str], None]) -> None:
        self._owner = owner
        self.on_partial = on_partial
        self.fed: list[np.ndarray] = []
        self.finished = False
        self.closed = False

    def feed(self, frame: np.ndarray) -> None:
        self._owner.record("feed")
        self.fed.append(frame)
        self._owner.gate("feed", len(self.fed))
        for text in self._owner.partials.get(len(self.fed), []):
            self.on_partial(text)

    def finish(self) -> str:
        self._owner.record("finish")
        self._owner.gate("finish", 1)
        for text in self._owner.late_partials:
            self.on_partial(text)
        self.finished = True
        return self._owner.final()

    def close(self) -> None:
        self._owner.record("close")
        self.closed = True


class FakeRecognizer:
    def __init__(
        self,
        text: str = FINAL_TEXT,
        partials: dict[int, list[str]] | None = None,
        late_partials: list[str] | None = None,
    ) -> None:
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.text = text
        self.partials = partials or {}
        self.late_partials = late_partials or []
        self.streams: list[FakeRecognizerStream] = []
        self.calls: list[tuple[str, int]] = []
        self.keyterms: list[list[str]] = []

    def record(self, name: str) -> None:
        self.calls.append((name, threading.get_ident()))

    def gate(self, call: str, count: int) -> None:
        return None

    def final(self) -> str:
        return self.text

    def stream(self, on_partial: Callable[[str], None]) -> FakeRecognizerStream:
        self.streams.append(FakeRecognizerStream(self, on_partial))
        return self.streams[-1]

    def set_keyterms(self, terms: list[str]) -> None:
        self.record("set_keyterms")
        self.keyterms.append(terms)

    def drain(self) -> None:
        self.worker.submit(lambda: None).result()

    def worker_thread(self) -> int:
        return self.worker.submit(threading.get_ident).result()


class HeldRecognizer(FakeRecognizer):
    def __init__(
        self,
        hold: str,
        release: threading.Event,
        on_enter: Callable[[], None] = lambda: None,
        text: str = FINAL_TEXT,
    ) -> None:
        super().__init__(text)
        self._hold = hold
        self._release = release
        self._on_enter = on_enter

    def gate(self, call: str, count: int) -> None:
        if call == self._hold and count == 1:
            self._on_enter()
            self._release.wait()


class FailingRecognizer(FakeRecognizer):
    def final(self) -> str:
        raise RuntimeError("native")


class DrainingVad(FakeVad):
    def __init__(self, probabilities: list[float], recognizer: FakeRecognizer) -> None:
        super().__init__(probabilities)
        self._recognizer = recognizer

    def __call__(self, frame: np.ndarray) -> float:
        self._recognizer.drain()
        return super().__call__(frame)


class ReleasingVad(FakeVad):
    def __init__(
        self,
        probabilities: list[float],
        release: threading.Event,
        release_at: int,
        drain: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(probabilities)
        self._release = release
        self._release_at = release_at
        self._drain = drain
        self.released: list[bool] = []

    def __call__(self, frame: np.ndarray) -> float:
        self.released.append(self._release.is_set())
        if len(self.threads) == self._release_at:
            self._release.set()
            if self._drain is not None:
                self._drain()
        return super().__call__(frame)


class AwaitedFuture(Future):
    def __init__(self, on_await: Callable[[], None]) -> None:
        super().__init__()
        self._on_await = on_await

    def add_done_callback(self, fn: Callable[[Future], object]) -> None:
        self._on_await()
        super().add_done_callback(fn)


class AwaitWatchingWorker(ThreadPoolExecutor):
    # asyncio.wrap_future registers a done callback, so a callback is the loop parking on the future
    def __init__(self, on_await: Callable[[], None]) -> None:
        super().__init__(max_workers=1)
        self._on_await = on_await

    def submit(self, fn: Callable[..., object], /, *args: object) -> AwaitedFuture:
        future = AwaitedFuture(self._on_await)
        super().submit(fn, *args).add_done_callback(lambda done: future.set_result(done.result()))
        return future


@pytest.fixture
def release() -> Iterator[threading.Event]:
    event = threading.Event()
    yield event
    event.set()


def scripted_frames(count: int) -> list[np.ndarray]:
    return [np.full(FRAME_SAMPLES, i + 1, dtype=np.int16) for i in range(count)]


def build(
    probabilities: list[float], recognizer: FakeRecognizer | None = None
) -> tuple[InputPath, FakeVad, FakeRecognizer]:
    vad = FakeVad(probabilities)
    recognizer = recognizer or FakeRecognizer()
    connection = FakeConnection(scripted_frames(len(probabilities)))
    return InputPath(connection, vad, recognizer), vad, recognizer


def fed_values(stream: FakeRecognizerStream) -> list[int]:
    return [int(frame[0]) for frame in stream.fed]


async def timed_events(path: InputPath, vad: FakeVad) -> list[tuple[InputEvent, int]]:
    async def consume() -> list[tuple[InputEvent, int]]:
        return [(event, len(vad.threads)) async for event in path.events()]

    return await asyncio.wait_for(consume(), HANG_GUARD_S)


async def test_speech_started_then_end_of_turn_in_order() -> None:
    path, _, _ = build(CANONICAL)

    events = [event async for event in path.events()]

    assert events == [SpeechStarted(), EndOfTurn(text=FINAL_TEXT)]


async def test_end_of_turn_carries_the_streams_final() -> None:
    path, _, recognizer = build(CANONICAL, FakeRecognizer(text="a fixed final"))

    events = [event async for event in path.events()]

    assert events[-1] == EndOfTurn(text="a fixed final")
    (stream,) = recognizer.streams
    assert stream.finished
    assert [name for name, _ in recognizer.calls].count("finish") == 1


async def test_silent_stream_emits_nothing() -> None:
    path, _, recognizer = build([0.0] * 60)

    events = [event async for event in path.events()]

    assert events == []
    assert recognizer.streams == []


async def test_a_stream_opens_at_speech_start_with_the_pre_roll() -> None:
    lead = START_FRAMES + PRE_ROLL_FRAMES
    recognizer = FakeRecognizer()
    vad = FakeVad([0.0] * lead + CANONICAL)
    connection = FakeConnection(scripted_frames(lead + len(CANONICAL)))
    path = InputPath(connection, vad, recognizer)
    opened_at: list[int] = []

    async for event in path.events():
        if isinstance(event, SpeechStarted):
            opened_at.append(connection.handed)
            assert len(recognizer.streams) == 1

    assert opened_at == [lead + START_FRAMES]
    (stream,) = recognizer.streams
    assert fed_values(stream)[0] - 1 == lead - PRE_ROLL_FRAMES


async def test_every_utterance_frame_is_fed_including_the_silence() -> None:
    path, _, recognizer = build(CANONICAL)

    [event async for event in path.events()]

    recognizer.drain()
    (stream,) = recognizer.streams
    assert fed_values(stream) == list(range(1, END_FRAME + 2))
    assert all(frame.dtype == np.int16 and frame.shape == (FRAME_SAMPLES,) for frame in stream.fed)


async def test_resumed_speech_keeps_one_stream() -> None:
    resumed = [0.9] * SPEECH_FRAMES + [0.0] * 8 + [0.9] * SPEECH_FRAMES + [0.0] * SILENCE_FRAMES
    path, _, recognizer = build(resumed)

    events = [event async for event in path.events()]

    assert events == [SpeechStarted(), EndOfTurn(text=FINAL_TEXT)]
    (stream,) = recognizer.streams
    assert fed_values(stream)[: 2 * SPEECH_FRAMES + 8] == list(range(1, 2 * SPEECH_FRAMES + 9))


async def test_partial_transcript_is_empty_before_speech() -> None:
    path, _, _ = build(CANONICAL)
    assert path.partial_transcript == ""

    async for event in path.events():
        assert event == SpeechStarted()
        assert path.partial_transcript == ""
        break

    await path.aclose()


async def test_partial_transcript_updates_while_speaking() -> None:
    recognizer = FakeRecognizer(partials={10: ["the"], 20: ["the prior"]})
    vad = DrainingVad(CANONICAL, recognizer)
    path = InputPath(FakeConnection(scripted_frames(len(CANONICAL))), vad, recognizer)

    events = []
    async for event in path.events():
        events.append(event)
        if isinstance(event, PartialTranscript):
            assert path.partial_transcript == event.text

    assert events == [
        SpeechStarted(),
        PartialTranscript(text="the"),
        PartialTranscript(text="the prior"),
        EndOfTurn(text=FINAL_TEXT),
    ]
    assert path.partial_transcript == ""


async def test_only_the_latest_partial_is_yielded_and_never_after_its_turn() -> None:
    recognizer = FakeRecognizer(
        partials={10: ["the", "the prior"], 20: ["the prior"], 30: ["the prior is"]},
        late_partials=["the prior is a belief"],
    )
    probabilities = CANONICAL + [0.0] * 10
    vad = DrainingVad(probabilities, recognizer)
    path = InputPath(FakeConnection(scripted_frames(len(probabilities))), vad, recognizer)

    events = [event async for event in path.events()]

    assert events == [
        SpeechStarted(),
        PartialTranscript(text="the prior"),
        PartialTranscript(text="the prior is"),
        EndOfTurn(text=FINAL_TEXT),
    ]
    assert path.partial_transcript == ""


async def test_a_held_feed_never_stalls_the_frame_loop(release: threading.Event) -> None:
    recognizer = HeldRecognizer("feed", release)
    vad = ReleasingVad(CANONICAL, release, release_at=len(CANONICAL) - 1)
    path = InputPath(FakeConnection(scripted_frames(len(CANONICAL))), vad, recognizer)

    events = await timed_events(path, vad)

    assert vad.released == [False] * len(CANONICAL)
    assert [event for event, _ in events] == [SpeechStarted(), EndOfTurn(text=FINAL_TEXT)]
    assert events[0][1] == START_FRAMES
    (stream,) = recognizer.streams
    assert fed_values(stream) == list(range(1, END_FRAME + 2))


async def test_frames_keep_flowing_while_the_final_is_pending(release: threading.Event) -> None:
    after = 20
    probabilities = [0.9] * SPEECH_FRAMES + [0.0] * (16 + after + 4)
    recognizer = HeldRecognizer("finish", release)
    released_at = END_FRAME + after + 1
    vad = ReleasingVad(probabilities, release, released_at, drain=recognizer.drain)
    path = InputPath(FakeConnection(scripted_frames(len(probabilities))), vad, recognizer)

    events = await timed_events(path, vad)

    assert vad.released[END_FRAME + 1 : END_FRAME + 1 + after] == [False] * after
    assert [event for event, _ in events] == [SpeechStarted(), EndOfTurn(text=FINAL_TEXT)]
    assert events[1][1] == released_at + 1


async def test_new_speech_waits_for_the_pending_final(release: threading.Event) -> None:
    gap = 4
    probabilities = [0.9] * SPEECH_FRAMES + [0.0] * (16 + gap) + [0.9] * 10 + [0.0] * SILENCE_FRAMES
    restart = END_FRAME + gap + START_FRAMES
    loop = asyncio.get_running_loop()
    awaited = asyncio.Event()
    recognizer = HeldRecognizer("finish", release)
    recognizer.worker = AwaitWatchingWorker(lambda: loop.call_soon_threadsafe(awaited.set))
    vad = FakeVad(probabilities)
    path = InputPath(FakeConnection(scripted_frames(len(probabilities))), vad, recognizer)
    events: list[tuple[InputEvent, int]] = []

    async def consume() -> None:
        async for event in path.events():
            events.append((event, len(vad.threads)))

    consumer = asyncio.create_task(consume())
    await asyncio.wait_for(awaited.wait(), HANG_GUARD_S)

    assert events == [(SpeechStarted(), START_FRAMES)]
    assert len(vad.threads) == restart + 1
    assert len(recognizer.streams) == 1

    release.set()
    await asyncio.wait_for(consumer, HANG_GUARD_S)

    assert [event for event, _ in events] == [
        SpeechStarted(),
        EndOfTurn(text=FINAL_TEXT),
        SpeechStarted(),
        EndOfTurn(text=FINAL_TEXT),
    ]
    assert events[1][1] == events[2][1] == restart + 1
    assert len(recognizer.streams) == 2


async def test_a_failing_final_reaches_the_consumer() -> None:
    path, _, _ = build(CANONICAL, FailingRecognizer())

    events: list[InputEvent] = []
    with pytest.raises(RuntimeError):
        async for event in path.events():
            events.append(event)

    assert events == [SpeechStarted()]


async def test_vad_does_not_run_on_the_event_loop() -> None:
    loop_thread = threading.get_ident()
    path, vad, _ = build(CANONICAL)

    events = [event async for event in path.events()]

    assert len(events) == 2
    assert len(vad.threads) == len(CANONICAL)
    assert all(ident != loop_thread for ident in vad.threads)


async def test_recognizer_calls_never_run_on_the_event_loop() -> None:
    loop_thread = threading.get_ident()
    path, _, recognizer = build(CANONICAL)
    path.set_keyterms(["Bayes"])

    [event async for event in path.events()]

    worker = recognizer.worker_thread()
    assert {name for name, _ in recognizer.calls} == {"set_keyterms", "feed", "finish"}
    assert worker != loop_thread
    assert {ident for _, ident in recognizer.calls} == {worker}


async def test_key_terms_reach_the_recognizer_on_its_worker() -> None:
    path, _, recognizer = build([])

    path.set_keyterms(["Bayes", "prior"])
    path.set_keyterms([])

    worker = recognizer.worker_thread()
    assert recognizer.keyterms == [["Bayes", "prior"], []]
    assert {ident for _, ident in recognizer.calls} == {worker}


async def test_aclose_closes_the_frame_generator_after_the_consumer_stops() -> None:
    connection = FakeConnection(scripted_frames(len(CANONICAL)))
    path = InputPath(connection, FakeVad(CANONICAL), FakeRecognizer())

    async for event in path.events():
        assert event == SpeechStarted()
        break

    await path.aclose()

    assert connection.closed
    await path.aclose()


async def test_cancelling_the_consumer_reraises_cancelled_error() -> None:
    path, vad, recognizer = build([0.9] * 90)
    speaking = asyncio.Event()

    async def consume() -> list[InputEvent]:
        events = []
        async for event in path.events():
            events.append(event)
            if isinstance(event, SpeechStarted):
                speaking.set()
        return events

    consumer = asyncio.create_task(consume())
    await speaking.wait()
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    recognizer.drain()
    assert vad.resets == 1
    assert path.partial_transcript == ""
    (stream,) = recognizer.streams
    assert stream.closed and not stream.finished

    rest = [event async for event in path.events()]

    assert rest == [SpeechStarted()]


async def test_aclose_is_idempotent(release: threading.Event) -> None:
    started = asyncio.Event()
    loop = asyncio.get_running_loop()
    recognizer = HeldRecognizer("feed", release, lambda: loop.call_soon_threadsafe(started.set))
    connection = FakeConnection(scripted_frames(90))
    path = InputPath(connection, FakeVad([0.9] * 90), recognizer)

    async def consume() -> list[InputEvent]:
        return [event async for event in path.events()]

    consumer = asyncio.create_task(consume())
    await asyncio.wait_for(started.wait(), HANG_GUARD_S)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    await path.aclose()
    await path.aclose()

    assert connection.closed
    assert not release.is_set()
    (stream,) = recognizer.streams
    assert len(stream.fed) == 1


async def test_ending_mid_utterance_closes_the_stream_without_a_final() -> None:
    connection = FakeConnection(scripted_frames(SPEECH_FRAMES))
    recognizer = FakeRecognizer()
    path = InputPath(connection, FakeVad([0.9] * SPEECH_FRAMES), recognizer)

    events = [event async for event in path.events()]

    recognizer.drain()
    assert events == [SpeechStarted()]
    (stream,) = recognizer.streams
    assert stream.closed and not stream.finished
    assert len(stream.fed) == SPEECH_FRAMES
    assert connection.closed
    await path.aclose()


async def test_vad_reset_lands_after_the_in_flight_hop(release: threading.Event) -> None:
    started = asyncio.Event()
    loop = asyncio.get_running_loop()
    vad = HeldVad([0.9] * 90, release, started, loop)
    connection = FakeConnection(scripted_frames(90))
    path = InputPath(connection, vad, FakeRecognizer())

    async def consume() -> list[InputEvent]:
        return [event async for event in path.events()]

    consumer = asyncio.create_task(consume())
    await started.wait()
    consumer.cancel()
    loop.call_soon(release.set)
    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert vad.log == ["call", "done", "reset"]
    await path.aclose()


async def test_the_input_path_passes_the_window_on() -> None:
    loop_thread = threading.get_ident()
    two_seconds = 2 * SAMPLE_RATE // FRAME_SAMPLES
    long_frames = -(-(LONG_WINDOW_MS * SAMPLE_RATE // 1000) // FRAME_SAMPLES)

    short, _, _ = build([0.9] * SPEECH_FRAMES + [0.0] * two_seconds)
    short.set_end_window(LONG_WINDOW_MS)
    cut = [event async for event in short.events()]

    path, _, recognizer = build([0.9] * SPEECH_FRAMES + [0.0] * long_frames)
    path.set_end_window(LONG_WINDOW_MS)
    events = [event async for event in path.events()]

    assert cut == [SpeechStarted()]
    assert events == [SpeechStarted(), EndOfTurn(text=FINAL_TEXT)]
    (finish,) = [ident for name, ident in recognizer.calls if name == "finish"]
    assert finish != loop_thread


def end_of_turn_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in caplog.messages if m.startswith("end_of_turn ")]


async def test_end_of_turn_logs_its_silence_and_final_wait(
    caplog: pytest.LogCaptureFixture,
) -> None:
    path, _, _ = build([0.9] * SPEECH_FRAMES + [0.0] * 16)

    with caplog.at_level(logging.INFO, logger="tutor.input_path"):
        events = [event async for event in path.events()]

    (line,) = end_of_turn_lines(caplog)
    match = END_SPAN.match(line)
    assert match is not None
    assert match.group(1) == str((END_FRAME + 1) * FRAME_SAMPLES)
    assert match.group(2) == "512"
    assert events[-1].text not in line


async def test_silence_counts_from_the_last_silence_start(
    caplog: pytest.LogCaptureFixture,
) -> None:
    path, _, _ = build([0.9] * SPEECH_FRAMES + [0.0] * 8 + [0.9] * 4 + [0.0] * 16)

    with caplog.at_level(logging.INFO, logger="tutor.input_path"):
        [event async for event in path.events()]

    (line,) = end_of_turn_lines(caplog)
    match = END_SPAN.match(line)
    assert match is not None
    assert match.group(2) == "512"
