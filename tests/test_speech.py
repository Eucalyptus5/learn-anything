import asyncio
import logging
import re
import threading
from collections.abc import AsyncIterator, Iterator

import numpy as np
import pytest

from tests.fakes import (
    FAKE_CHUNK_SAMPLES,
    FAKE_GAP_SAMPLES,
    FakeSynthesizer,
    FakeTransport,
    fake_chunk_lengths,
)
from tutor.constants import TTS_SAMPLE_RATE
from tutor.speech import Chunk, Speaker

CHUNKS = ["one", "a longer clause", "two words"]
TIMING_CHUNKS = ["quorum", "the acquire path", "zebra crossing"]
SPAN_PATTERN = re.compile(
    r"^tts\.(synthesize words=\d+ audio_ms=\d+ first_ms=\d+ ms=\d+ late_ms=\d+"
    r"|first_audio words=\d+ ms=\d+)$"
)
SYNTHESIZE_TIMES = re.compile(r" first_ms=(\d+) ms=(\d+) late_ms=(\d+)$")
PLENTY = 1000


def lengths(chunks: list[str]) -> list[int]:
    return [n for text in chunks for n in fake_chunk_lengths(text)]


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class GatedSynthesizer(FakeSynthesizer):
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self._loop = loop
        self._permits = threading.Semaphore(0)
        self.asked: asyncio.Queue[int] = asyncio.Queue()
        self.closed: asyncio.Queue[str] = asyncio.Queue()
        self.log: list[tuple[str, object]] = []

    def release(self, n: int = 1) -> None:
        for _ in range(n):
            self._permits.release()

    def stream(self, text: str, stop: threading.Event) -> Iterator[np.ndarray]:
        try:
            for pcm in super().stream(text, stop):
                self._loop.call_soon_threadsafe(self.asked.put_nowait, len(pcm))
                self._permits.acquire()
                self.log.append(("produced", len(pcm)))
                yield pcm
        finally:
            self._loop.call_soon_threadsafe(self.closed.put_nowait, text)


class FailingSynthesizer(FakeSynthesizer):
    def stream(self, text: str, stop: threading.Event) -> Iterator[np.ndarray]:
        yield np.zeros(FAKE_CHUNK_SAMPLES, dtype=np.int16)
        raise RuntimeError("generation failed")


class LoggingSynthesizer(FakeSynthesizer):
    def __init__(self, log: list[tuple[str, object]]) -> None:
        super().__init__()
        self._log = log

    def stream(self, text: str, stop: threading.Event) -> Iterator[np.ndarray]:
        self._log.append(("stream", text))
        yield from super().stream(text, stop)


class LoggingTransport(FakeTransport):
    def __init__(self, log: list[tuple[str, object]]) -> None:
        super().__init__()
        self._log = log
        self.plays: asyncio.Queue[int] = asyncio.Queue()

    async def play(self, pcm: np.ndarray) -> None:
        self._log.append(("play", len(pcm)))
        await super().play(pcm)
        self.plays.put_nowait(len(pcm))


class BackloggedTransport(LoggingTransport):
    async def play(self, pcm: np.ndarray) -> None:
        await super().play(pcm)
        self.backlog_s += 0.5


class FlushLoggingTransport(FakeTransport):
    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self._log = log

    def flush_playout(self) -> None:
        self._log.append("flush")
        super().flush_playout()


class Recorder:
    def __init__(self, log: list[tuple[str, object]] | None = None) -> None:
        self.log = log if log is not None else []

    async def on_play(self, chunk: Chunk, lead_ms: int) -> None:
        self.log.append(("on_play", (chunk, lead_ms)))

    async def on_spoken(self, chunk: Chunk, lead_ms: int, audio_ms: int) -> None:
        self.log.append(("on_spoken", (chunk, lead_ms, audio_ms)))

    def calls(self, name: str) -> list[object]:
        return [args for kind, args in self.log if kind == name]


async def no_play(chunk: Chunk, lead_ms: int) -> None:
    return None


async def no_spoken(chunk: Chunk, lead_ms: int, audio_ms: int) -> None:
    return None


@pytest.fixture
async def gated() -> AsyncIterator[GatedSynthesizer]:
    synth = GatedSynthesizer(asyncio.get_running_loop())
    yield synth
    synth.release(PLENTY)


async def source(chunks: list[str]) -> AsyncIterator[Chunk]:
    for n, text in enumerate(chunks, start=1):
        yield Chunk(n, text)


async def test_each_clause_streams_its_chunks_in_source_order() -> None:
    synth = FakeSynthesizer()
    transport = FakeTransport()
    speaker = Speaker(synth, transport)

    await speaker.speak(source(CHUNKS), no_play, no_spoken)

    assert synth.calls == CHUNKS
    assert [len(pcm) for pcm in transport.played] == lengths(CHUNKS)
    assert all(pcm.dtype == np.int16 for pcm in transport.played)


async def test_chunks_reach_playout_as_they_are_generated(gated: GatedSynthesizer) -> None:
    transport = LoggingTransport(gated.log)
    speaker = Speaker(gated, transport)

    utterance = asyncio.create_task(speaker.speak(source(["one two"]), no_play, no_spoken))
    assert await gated.asked.get() == FAKE_CHUNK_SAMPLES
    gated.release()
    assert await transport.plays.get() == FAKE_CHUNK_SAMPLES
    assert await gated.asked.get() == FAKE_CHUNK_SAMPLES

    assert gated.log == [("produced", FAKE_CHUNK_SAMPLES), ("play", FAKE_CHUNK_SAMPLES)]

    gated.release(PLENTY)
    await utterance

    assert [len(pcm) for pcm in transport.played] == lengths(["one two"])


async def test_a_clause_is_generated_only_after_the_previous_one_is_enqueued() -> None:
    log: list[tuple[str, object]] = []
    speaker = Speaker(LoggingSynthesizer(log), LoggingTransport(log))

    await speaker.speak(source(CHUNKS), no_play, no_spoken)

    expected: list[tuple[str, object]] = []
    for text in CHUNKS:
        expected.append(("stream", text))
        expected.extend(("play", n) for n in fake_chunk_lengths(text))
    assert log == expected


async def test_on_play_fires_at_the_first_chunk_with_the_backlog_before_it() -> None:
    log: list[tuple[str, object]] = []
    speaker = Speaker(FakeSynthesizer(), BackloggedTransport(log))

    await speaker.speak(source(CHUNKS), Recorder(log).on_play, no_spoken)

    expected: list[tuple[str, object]] = []
    plays = 0
    for n, text in enumerate(CHUNKS, start=1):
        first, *rest = fake_chunk_lengths(text)
        expected.append(("play", first))
        expected.append(("on_play", (Chunk(n, text), plays * 500)))
        expected.extend(("play", length) for length in rest)
        plays += 1 + len(rest)
    assert log == expected


class EndGatedSynthesizer(GatedSynthesizer):
    def stream(self, text: str, stop: threading.Event) -> Iterator[np.ndarray]:
        yield from super().stream(text, stop)
        self._permits.acquire()


class SteppedTransport(LoggingTransport):
    def __init__(self, log: list[tuple[str, object]], steps: list[float]) -> None:
        super().__init__(log)
        self._steps = steps

    async def play(self, pcm: np.ndarray) -> None:
        await super().play(pcm)
        self.backlog_s = self._steps.pop(0)


@pytest.fixture
async def end_gated() -> AsyncIterator[EndGatedSynthesizer]:
    synth = EndGatedSynthesizer(asyncio.get_running_loop())
    yield synth
    synth.release(PLENTY)


@pytest.mark.parametrize(
    ("backlog_s", "spoken", "late_ms"), [(0.78, (500, 280), 0), (0.25, (0, 250), 30)]
)
async def test_on_spoken_reads_the_backlog_right_after_the_last_chunk_is_enqueued(
    backlog_s: float,
    spoken: tuple[int, int],
    late_ms: int,
    end_gated: EndGatedSynthesizer,
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    played = fake_chunk_lengths("one two three")
    transport = SteppedTransport(log, [4.0, 5.0, 6.0, backlog_s])
    recorder = Recorder(log)
    speaker = Speaker(end_gated, transport)

    with caplog.at_level(logging.INFO, logger="tutor.speech"):
        utterance = asyncio.create_task(
            speaker.speak(source(["one two three"]), recorder.on_play, recorder.on_spoken)
        )
        end_gated.release(len(played))
        for _ in played:
            await transport.plays.get()
        transport.backlog_s = 9.0
        end_gated.release()
        await utterance

    clause = Chunk(1, "one two three")
    assert log[-1] == ("on_spoken", (clause, *spoken))
    assert log[-2] == ("play", FAKE_GAP_SAMPLES)
    assert recorder.calls("on_spoken") == [(clause, *spoken)]
    (synthesize,) = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("tts.synthesize ")
    ]
    assert " audio_ms=280 " in synthesize
    assert synthesize.endswith(f" late_ms={late_ms}")


async def test_a_generation_error_reaches_the_speak_caller() -> None:
    transport = FakeTransport()
    recorder = Recorder()
    speaker = Speaker(FailingSynthesizer(), transport)

    with pytest.raises(RuntimeError, match="generation failed"):
        await speaker.speak(source(CHUNKS), recorder.on_play, recorder.on_spoken)

    assert [len(pcm) for pcm in transport.played] == [FAKE_CHUNK_SAMPLES]
    assert recorder.calls("on_spoken") == []
    assert speaker._utterance is None


async def test_cancel_mid_clause_sets_stop_and_enqueues_nothing_after(
    gated: GatedSynthesizer,
) -> None:
    transport = LoggingTransport([])
    recorder = Recorder()
    speaker = Speaker(gated, transport)

    utterance = asyncio.create_task(
        speaker.speak(source(["one two three"]), recorder.on_play, recorder.on_spoken)
    )
    await gated.asked.get()
    gated.release()
    await transport.plays.get()
    await gated.asked.get()
    utterance.cancel()

    with pytest.raises(asyncio.CancelledError):
        await utterance

    (stop,) = gated.stops
    assert stop.is_set()
    gated.release()
    assert await gated.closed.get() == "one two three"

    replacement = asyncio.create_task(
        speaker.speak(source(["after"]), recorder.on_play, recorder.on_spoken)
    )
    assert await gated.asked.get() == FAKE_CHUNK_SAMPLES
    gated.release(PLENTY)
    await replacement

    assert [len(pcm) for pcm in transport.played] == [
        FAKE_CHUNK_SAMPLES,
        *fake_chunk_lengths("after"),
    ]
    assert recorder.calls("on_play") == [(Chunk(1, "one two three"), 0), (Chunk(1, "after"), 0)]
    assert recorder.calls("on_spoken") == [(Chunk(1, "after"), 0, 0)]
    assert gated.calls == ["one two three", "after"]
    assert not gated.stops[1].is_set()


async def test_generation_never_runs_on_the_event_loop(gated: GatedSynthesizer) -> None:
    loop_thread = threading.get_ident()
    transport = FakeTransport()
    speaker = Speaker(gated, transport)

    utterance = asyncio.create_task(speaker.speak(source(CHUNKS), no_play, no_spoken))
    await gated.asked.get()
    pending = list(transport.played)
    gated.release(PLENTY)
    await utterance

    worker_thread = gated.worker.submit(threading.get_ident).result()
    assert pending == []
    assert worker_thread != loop_thread
    assert len(gated.threads) == len(lengths(CHUNKS))
    assert set(gated.threads) == {worker_thread}


async def test_each_clause_logs_first_ms_at_or_below_ms(
    gated: GatedSynthesizer, caplog: pytest.LogCaptureFixture
) -> None:
    clock = FakeClock()
    transport = LoggingTransport([])
    speaker = Speaker(gated, transport, clock)

    with caplog.at_level(logging.INFO, logger="tutor.speech"):
        utterance = asyncio.create_task(
            speaker.speak(source(["quorum", "zebra"]), no_play, no_spoken)
        )
        await gated.asked.get()
        clock.now = 0.1
        gated.release()
        await transport.plays.get()
        await gated.asked.get()
        clock.now = 0.3
        gated.release()
        await transport.plays.get()
        gated.release(PLENTY)
        await utterance

    times = [
        SYNTHESIZE_TIMES.search(r.getMessage())
        for r in caplog.records
        if r.getMessage().startswith("tts.synthesize ")
    ]
    assert [(m.group(1), m.group(2)) for m in times if m] == [("100", "300"), ("0", "0")]


async def test_the_speaker_synthesizes_the_text_and_never_renumbers_a_chunk() -> None:
    synth = FakeSynthesizer()
    recorder = Recorder()

    async def numbered() -> AsyncIterator[Chunk]:
        yield Chunk(7, "seven")
        yield Chunk(9, "nine")

    await Speaker(synth, FakeTransport()).speak(numbered(), recorder.on_play, recorder.on_spoken)

    assert synth.calls == ["seven", "nine"]
    assert [chunk.id for chunk, _ in recorder.calls("on_play")] == [7, 9]
    assert [chunk.id for chunk, _, _ in recorder.calls("on_spoken")] == [7, 9]


async def test_a_cancelled_utterance_calls_back_for_nothing_after_the_cancel(
    gated: GatedSynthesizer,
) -> None:
    speaker = Speaker(gated, FakeTransport())
    recorder = Recorder()

    utterance = asyncio.create_task(
        speaker.speak(source(CHUNKS), recorder.on_play, recorder.on_spoken)
    )
    await gated.asked.get()
    await speaker.cancel()
    gated.release(PLENTY)
    await gated.closed.get()

    with pytest.raises(asyncio.CancelledError):
        await utterance

    assert gated.calls == [CHUNKS[0]]
    assert recorder.log == []


async def test_callbacks_stop_with_the_utterance_when_the_cancel_comes_between_clauses() -> None:
    waiting = asyncio.Event()
    gate = asyncio.Event()

    async def gated_source() -> AsyncIterator[Chunk]:
        yield Chunk(1, CHUNKS[0])
        waiting.set()
        await gate.wait()
        yield Chunk(2, CHUNKS[1])

    recorder = Recorder()
    speaker = Speaker(FakeSynthesizer(), FakeTransport())
    utterance = asyncio.create_task(
        speaker.speak(gated_source(), recorder.on_play, recorder.on_spoken)
    )
    await waiting.wait()
    await speaker.cancel()

    with pytest.raises(asyncio.CancelledError):
        await utterance

    gate.set()
    clause = Chunk(1, CHUNKS[0])
    assert recorder.calls("on_play") == [(clause, 0)]
    assert recorder.calls("on_spoken") == [(clause, 0, 0)]


async def test_speak_returns_when_the_source_is_exhausted() -> None:
    transport = FakeTransport()
    speaker = Speaker(FakeSynthesizer(), transport)

    await speaker.speak(source(CHUNKS), no_play, no_spoken)

    assert len(transport.played) == len(lengths(CHUNKS))
    assert speaker._utterance is None


async def test_an_empty_source_enqueues_nothing() -> None:
    synth = FakeSynthesizer()
    transport = FakeTransport()
    speaker = Speaker(synth, transport)

    await speaker.speak(source([]), no_play, no_spoken)

    assert synth.calls == []
    assert transport.played == []
    assert speaker._utterance is None


async def test_a_second_speak_while_one_is_in_flight_is_refused(gated: GatedSynthesizer) -> None:
    transport = FakeTransport()
    speaker = Speaker(gated, transport)

    utterance = asyncio.create_task(speaker.speak(source(CHUNKS), no_play, no_spoken))
    await gated.asked.get()

    with pytest.raises(RuntimeError):
        await speaker.speak(source(["rejected"]), no_play, no_spoken)

    assert "rejected" not in gated.calls

    gated.release(PLENTY)
    await utterance

    assert gated.calls == CHUNKS
    assert [len(pcm) for pcm in transport.played] == lengths(CHUNKS)

    await speaker.speak(source(["after"]), no_play, no_spoken)

    assert gated.calls == [*CHUNKS, "after"]
    assert [len(pcm) for pcm in transport.played] == lengths([*CHUNKS, "after"])


async def test_cancel_drops_playout_once_before_speak_unwinds(gated: GatedSynthesizer) -> None:
    log: list[str] = []
    transport = FlushLoggingTransport(log)
    speaker = Speaker(gated, transport)

    async def unwinding() -> None:
        try:
            await speaker.speak(source(CHUNKS), no_play, no_spoken)
        except asyncio.CancelledError:
            log.append("unwound")
            raise

    utterance = asyncio.create_task(unwinding())
    await gated.asked.get()
    await speaker.cancel()
    gated.release(PLENTY)

    with pytest.raises(asyncio.CancelledError):
        await utterance

    assert transport.flushes == 1
    assert log == ["flush", "unwound"]


async def test_the_caller_awaiting_speak_sees_cancelled_error(gated: GatedSynthesizer) -> None:
    speaker = Speaker(gated, FakeTransport())

    utterance = asyncio.create_task(speaker.speak(source(CHUNKS), no_play, no_spoken))
    await gated.asked.get()
    await speaker.cancel()
    gated.release(PLENTY)

    with pytest.raises(asyncio.CancelledError):
        await utterance

    assert utterance.cancelled()
    assert speaker._utterance is None


async def test_cancel_while_suspended_on_the_source_stops_the_utterance() -> None:
    waiting = asyncio.Event()
    gate = asyncio.Event()

    async def gated_source() -> AsyncIterator[Chunk]:
        yield Chunk(1, CHUNKS[0])
        waiting.set()
        await gate.wait()
        yield Chunk(2, CHUNKS[1])

    synth = FakeSynthesizer()
    transport = FakeTransport()
    speaker = Speaker(synth, transport)

    utterance = asyncio.create_task(speaker.speak(gated_source(), no_play, no_spoken))
    await waiting.wait()
    await speaker.cancel()

    with pytest.raises(asyncio.CancelledError):
        await utterance

    gate.set()

    assert synth.calls == [CHUNKS[0]]
    assert [len(pcm) for pcm in transport.played] == lengths([CHUNKS[0]])
    assert transport.flushes == 1


async def test_cancel_returns_normally_to_a_task_that_was_not_cancelled(
    gated: GatedSynthesizer,
) -> None:
    speaker = Speaker(gated, FakeTransport())
    log: list[str] = []
    cancelling: list[int] = []

    async def canceller() -> None:
        await speaker.cancel()
        log.append("continued")
        cancelling.append(asyncio.current_task().cancelling())

    utterance = asyncio.create_task(speaker.speak(source(CHUNKS), no_play, no_spoken))
    await gated.asked.get()
    caller = asyncio.create_task(canceller())
    await caller
    gated.release(PLENTY)

    with pytest.raises(asyncio.CancelledError):
        await utterance

    assert not caller.cancelled()
    assert caller.result() is None
    assert log == ["continued"]
    assert cancelling == [0]


async def test_audio_already_in_the_worker_thread_is_never_enqueued(
    gated: GatedSynthesizer,
) -> None:
    transport = FakeTransport()
    speaker = Speaker(gated, transport)

    utterance = asyncio.create_task(speaker.speak(source(CHUNKS), no_play, no_spoken))
    await gated.asked.get()
    await speaker.cancel()
    gated.release(PLENTY)
    await gated.closed.get()

    with pytest.raises(asyncio.CancelledError):
        await utterance

    assert gated.calls == [CHUNKS[0]]
    assert gated.stops[0].is_set()
    assert transport.played == []


async def test_speak_accepts_a_new_utterance_after_cancel(gated: GatedSynthesizer) -> None:
    transport = FakeTransport()
    speaker = Speaker(gated, transport)

    utterance = asyncio.create_task(speaker.speak(source(CHUNKS), no_play, no_spoken))
    await gated.asked.get()
    await speaker.cancel()
    gated.release(PLENTY)
    await gated.closed.get()

    with pytest.raises(asyncio.CancelledError):
        await utterance

    await speaker.speak(source(["after"]), no_play, no_spoken)

    assert gated.calls[-1] == "after"
    assert [len(pcm) for pcm in transport.played] == lengths(["after"])
    assert speaker._utterance is None


async def test_cancel_on_an_idle_speaker_is_a_no_op() -> None:
    transport = FakeTransport()
    speaker = Speaker(FakeSynthesizer(), transport)

    await speaker.cancel()

    assert transport.flushes == 0

    await speaker.speak(source(CHUNKS), no_play, no_spoken)
    await speaker.cancel()

    assert transport.flushes == 0
    assert speaker._utterance is None


async def test_a_cut_utterance_unwinding_late_leaves_the_replacement_in_place() -> None:
    parked = asyncio.Event()
    gate = asyncio.Event()
    replacement_parked = asyncio.Event()
    replacement_gate = asyncio.Event()

    async def parking() -> AsyncIterator[Chunk]:
        yield Chunk(1, CHUNKS[0])
        parked.set()
        await gate.wait()

    async def replacement() -> AsyncIterator[Chunk]:
        yield Chunk(2, CHUNKS[1])
        replacement_parked.set()
        await replacement_gate.wait()

    speaker = Speaker(FakeSynthesizer(), FakeTransport())

    first = asyncio.create_task(speaker.speak(parking(), no_play, no_spoken))
    await parked.wait()
    first.cancel()
    second = asyncio.create_task(speaker.speak(replacement(), no_play, no_spoken))

    with pytest.raises(asyncio.CancelledError):
        await first
    await replacement_parked.wait()

    assert first.cancelled()
    assert not second.done()
    assert speaker._utterance is not None
    assert not speaker._utterance.done()

    replacement_gate.set()
    await second

    assert speaker._utterance is None


def tutor_speech_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == "tutor.speech"]


async def test_one_utterance_logs_a_first_audio_span_and_one_synthesize_span_per_clause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    speaker = Speaker(FakeSynthesizer(), FakeTransport())

    with caplog.at_level(logging.DEBUG, logger="tutor.speech"):
        await speaker.speak(source(TIMING_CHUNKS), no_play, no_spoken)

    records = tutor_speech_records(caplog)
    messages = [record.getMessage() for record in records]

    first_audio = [m for m in messages if m.startswith("tts.first_audio ")]
    synthesize = [m for m in messages if m.startswith("tts.synthesize ")]

    assert len(first_audio) == 1
    assert f"words={len(TIMING_CHUNKS[0].split())}" in first_audio[0]

    assert len(synthesize) == len(TIMING_CHUNKS)
    for message, chunk in zip(synthesize, TIMING_CHUNKS, strict=True):
        assert f"words={len(chunk.split())}" in message
        audio_ms = sum(fake_chunk_lengths(chunk)) * 1000 // TTS_SAMPLE_RATE
        assert f" audio_ms={audio_ms} " in message

    for record in records:
        assert record.levelno == logging.INFO
        assert SPAN_PATTERN.match(record.getMessage())


async def test_no_span_carries_the_spoken_text(caplog: pytest.LogCaptureFixture) -> None:
    speaker = Speaker(FakeSynthesizer(), FakeTransport())

    with caplog.at_level(logging.DEBUG, logger="tutor.speech"):
        await speaker.speak(source(TIMING_CHUNKS), no_play, no_spoken)

    messages = [record.getMessage() for record in tutor_speech_records(caplog)]

    for chunk in TIMING_CHUNKS:
        assert all(chunk not in message for message in messages)


async def test_an_empty_source_logs_no_spans(caplog: pytest.LogCaptureFixture) -> None:
    speaker = Speaker(FakeSynthesizer(), FakeTransport())

    with caplog.at_level(logging.DEBUG, logger="tutor.speech"):
        await speaker.speak(source([]), no_play, no_spoken)

    assert tutor_speech_records(caplog) == []


async def test_cancel_before_first_audio_logs_no_first_audio_span(
    gated: GatedSynthesizer, caplog: pytest.LogCaptureFixture
) -> None:
    speaker = Speaker(gated, FakeTransport())

    with caplog.at_level(logging.DEBUG, logger="tutor.speech"):
        utterance = asyncio.create_task(speaker.speak(source(CHUNKS), no_play, no_spoken))
        await gated.asked.get()
        await speaker.cancel()
        gated.release(PLENTY)

        with pytest.raises(asyncio.CancelledError):
            await utterance

    messages = [record.getMessage() for record in tutor_speech_records(caplog)]

    assert not any(m.startswith("tts.first_audio") for m in messages)
    assert not any(m.startswith("tts.synthesize") for m in messages)
