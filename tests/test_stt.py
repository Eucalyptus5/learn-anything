import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from moonshine_voice import MoonshineError, Transcript, TranscriptLine
from moonshine_voice.transcriber import Error, LineTextChanged

from tutor import stt
from tutor.constants import FRAME_SAMPLES, SAMPLE_RATE
from tutor.stt import MOONSHINE_ARCH, UPDATE_INTERVAL_S, Recognizer

MODEL_DIR = Path("models/moonshine")


def line(line_id: int, text: str) -> TranscriptLine:
    return TranscriptLine(
        text=text, start_time=0.0, duration=0.0, line_id=line_id, is_complete=False
    )


class FakeStream:
    def __init__(self, owner: "FakeTranscriber", update_interval: float) -> None:
        self._owner = owner
        self.update_interval = update_interval
        self.listeners: list[Callable[[object], None]] = []
        self.lines: dict[int, TranscriptLine] = {}
        self.audio: list[tuple[list[float], int]] = []
        self.feed_error: Exception | None = None
        self.stop_error: Exception | None = None

    def add_listener(self, listener: Callable[[object], None]) -> None:
        self._owner.record("add_listener")
        self.listeners.append(listener)

    def start(self) -> None:
        self._owner.record("start")

    def add_audio(self, audio: list[float], sample_rate: int) -> None:
        self._owner.record("add_audio")
        if self.feed_error is not None:
            raise self.feed_error
        self.audio.append((audio, sample_rate))
        for line_id, text in self._owner.on_feed.pop(0) if self._owner.on_feed else []:
            self.emit(line_id, text)

    def emit(self, line_id: int, text: str) -> None:
        self.lines[line_id] = line(line_id, text)
        for listener in list(self.listeners):
            listener(LineTextChanged(line=self.lines[line_id], stream_handle=1))

    def stop(self) -> Transcript | None:
        self._owner.record("stop")
        if self.stop_error is not None:
            for listener in list(self.listeners):
                listener(Error(error=self.stop_error, stream_handle=1))
            return None
        return Transcript(lines=list(reversed(self.lines.values())))

    def close(self) -> None:
        self._owner.record("close")
        self.listeners.clear()


class FakeTranscriber:
    made: ClassVar[list["FakeTranscriber"]] = []

    def __init__(self, model_path: str, model_arch: object, **kwargs: object) -> None:
        self.args = (model_path, model_arch)
        self.kwargs = kwargs
        self.calls: list[tuple[str, int]] = []
        self.streams: list[FakeStream] = []
        self.keyterms: list[list[str] | None] = []
        self.on_feed: list[list[tuple[int, str]]] = []
        FakeTranscriber.made.append(self)

    def record(self, name: str) -> None:
        self.calls.append((name, threading.get_ident()))

    def create_stream(self, update_interval: float) -> FakeStream:
        self.record("create_stream")
        self.streams.append(FakeStream(self, update_interval))
        return self.streams[-1]

    def set_keyterms(self, keyterms: list[str] | None) -> None:
        self.record("set_keyterms")
        self.keyterms.append(keyterms)

    def close(self) -> None:
        self.record("close_transcriber")


@pytest.fixture
def recognizer(monkeypatch: pytest.MonkeyPatch) -> Iterator[Recognizer]:
    FakeTranscriber.made.clear()
    monkeypatch.setattr(stt, "Transcriber", FakeTranscriber)
    made = Recognizer(MODEL_DIR)
    yield made
    made.worker.shutdown()


def fake() -> FakeTranscriber:
    (transcriber,) = FakeTranscriber.made
    return transcriber


def frame(value: int = 0) -> np.ndarray:
    return np.full(FRAME_SAMPLES, value, dtype=np.int16)


def names(transcriber: FakeTranscriber) -> list[str]:
    return [name for name, _ in transcriber.calls]


def test_the_recognizer_loads_the_arch_from_local_files_with_vad_off(
    recognizer: Recognizer,
) -> None:
    transcriber = fake()

    assert transcriber.args == ("models/moonshine", MOONSHINE_ARCH)
    assert transcriber.kwargs == {"update_interval": 0.5, "options": {"vad_threshold": "0"}}
    assert UPDATE_INTERVAL_S == 0.5


def test_feed_passes_float_samples_at_16_khz(recognizer: Recognizer) -> None:
    stream = recognizer.stream(lambda text: None)

    stream.feed(np.array([16384, -32768], dtype=np.int16))

    ((audio, rate),) = fake().streams[0].audio
    assert audio == [0.5, -1.0]
    assert all(type(sample) is float for sample in audio)
    assert rate == SAMPLE_RATE == 16000


def test_a_stream_makes_no_native_call_until_its_first_feed(recognizer: Recognizer) -> None:
    transcriber = fake()

    stream = recognizer.stream(lambda text: None)

    assert transcriber.calls == []
    stream.feed(frame())
    stream.feed(frame())
    assert names(transcriber) == [
        "create_stream",
        "add_listener",
        "start",
        "add_audio",
        "add_audio",
    ]
    assert transcriber.streams[0].update_interval == UPDATE_INTERVAL_S


def test_partials_join_the_lines_in_id_order(recognizer: Recognizer) -> None:
    partials: list[str] = []
    stream = recognizer.stream(partials.append)
    stream.feed(frame())
    native = fake().streams[0]

    native.emit(1, "is")
    native.emit(0, "the prior")

    assert partials == ["is", "the prior is"]


def test_finish_stops_closes_and_returns_the_joined_lines(recognizer: Recognizer) -> None:
    transcriber = fake()
    stream = recognizer.stream(lambda text: None)
    stream.feed(frame())
    transcriber.streams[0].emit(0, "the prior")
    transcriber.streams[0].emit(1, " is ")
    transcriber.streams[0].emit(2, "")

    assert stream.finish() == "the prior is"
    assert names(transcriber)[-2:] == ["stop", "close"]


def test_finish_without_a_feed_returns_empty_text(recognizer: Recognizer) -> None:
    assert recognizer.stream(lambda text: None).finish() == ""
    assert fake().calls == []


def test_a_feed_error_is_raised_by_finish(recognizer: Recognizer) -> None:
    transcriber = fake()
    stream = recognizer.stream(lambda text: None)
    stream.feed(frame())
    transcriber.streams[0].feed_error = MoonshineError("native")

    stream.feed(frame())
    stream.feed(frame())

    with pytest.raises(MoonshineError):
        stream.finish()
    assert names(transcriber)[3:] == ["add_audio", "add_audio", "close"]


def test_an_error_stop_swallows_is_raised_by_finish(recognizer: Recognizer) -> None:
    transcriber = fake()
    stream = recognizer.stream(lambda text: None)
    stream.feed(frame())
    transcriber.streams[0].stop_error = MoonshineError("native")

    with pytest.raises(MoonshineError):
        stream.finish()
    assert names(transcriber)[-2:] == ["stop", "close"]


def test_close_abandons_without_a_final(recognizer: Recognizer) -> None:
    transcriber = fake()
    partials: list[str] = []
    stream = recognizer.stream(partials.append)
    stream.feed(frame())

    stream.close()
    stream.close()

    assert names(transcriber)[-1] == "close"
    assert "stop" not in names(transcriber)
    assert names(transcriber).count("close") == 1
    assert transcriber.streams[0].listeners == []


def test_every_model_call_runs_on_the_worker(recognizer: Recognizer) -> None:
    transcriber = fake()
    transcriber.on_feed = [[(0, "the")], [(0, "the prior")]]
    partial_threads: list[int] = []
    stream = recognizer.stream(lambda text: partial_threads.append(threading.get_ident()))

    recognizer.worker.submit(recognizer.set_keyterms, ["Bayes"])
    for _ in range(3):
        recognizer.worker.submit(stream.feed, frame())
    finished = recognizer.worker.submit(stream.finish)
    assert finished.result() == "the prior"
    worker = recognizer.worker.submit(threading.get_ident).result()
    recognizer.worker.submit(recognizer.close).result()

    assert names(transcriber) == [
        "set_keyterms",
        "create_stream",
        "add_listener",
        "start",
        "add_audio",
        "add_audio",
        "add_audio",
        "stop",
        "close",
        "close_transcriber",
    ]
    assert worker != threading.get_ident()
    assert {ident for _, ident in transcriber.calls} == {worker}
    assert set(partial_threads) == {worker}


def test_terms_with_commas_are_dropped_and_empty_turns_bias_off(recognizer: Recognizer) -> None:
    transcriber = fake()

    recognizer.set_keyterms(["Bayes", "prior, posterior", "likelihood"])
    recognizer.set_keyterms([])
    recognizer.set_keyterms(["prior, posterior"])

    assert transcriber.keyterms == [["Bayes", "likelihood"], None, None]
