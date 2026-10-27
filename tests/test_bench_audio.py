import importlib.util
import json
import threading
import wave
from pathlib import Path

import numpy as np
import pytest

from tests.fakes import FakeSynthesizer, fake_chunk_lengths
from tests.test_input_path import FakeRecognizer
from tutor.constants import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE
from tutor.endpointer import SILENCE_WINDOW_MS
from tutor.speech import Chunk

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bench_audio.py"
_spec = importlib.util.spec_from_file_location("bench_audio", SCRIPT)
bench_audio = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_audio)


def test_timed_utterance_times_every_feed_and_the_finish() -> None:
    recognizer = FakeRecognizer("a final", partials={2: ["a"], 3: ["a fin"]})
    frames = [np.full(FRAME_SAMPLES, i, dtype=np.int16) for i in range(4)]

    feeds, final, text, partials = bench_audio.timed_utterance(recognizer, frames)

    (stream,) = recognizer.streams
    assert len(feeds) == len(stream.fed) == 4
    assert final >= 0.0
    assert (text, partials) == ("a final", 2)
    assert stream.finished


def test_the_timed_recognizer_records_one_span_per_final() -> None:
    timed = bench_audio.TimedRecognizer(FakeRecognizer("a final"))
    stream = timed.stream(lambda text: None)
    stream.feed(np.zeros(FRAME_SAMPLES, dtype=np.int16))

    assert stream.finish() == "a final"
    assert len(timed.spans) == 1
    started, ended = timed.spans[0]
    assert started <= ended


def test_report_us_reports_microseconds(capsys: pytest.CaptureFixture[str]) -> None:
    bench_audio.report_us("per-frame inference", [0.000123, 0.000456, 0.000789])
    out = capsys.readouterr().out

    assert "median=  456us" in out
    assert "ms" not in out


def test_ensure_fixture_returns_int16(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    samples = np.array([-32768, -1, 0, 1, 32767], dtype=np.int16)
    path = tmp_path / "utterance.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples.tobytes())
    monkeypatch.setattr(bench_audio, "FIXTURE", path)

    audio = bench_audio.ensure_fixture()

    assert audio.dtype == np.int16
    np.testing.assert_array_equal(audio, samples)


def silence_frames_to_end_of_turn() -> int:
    window = SILENCE_WINDOW_MS * SAMPLE_RATE // 1000
    return window // FRAME_SAMPLES + 1


def test_replay_times_a_turn_from_the_last_silence_start() -> None:
    tail = silence_frames_to_end_of_turn()
    probabilities = [0.9] * 3 + [0.0] * 2 + [0.9] * 3 + [0.0] * tail
    frames = [(p, float(i)) for i, p in enumerate(probabilities)]

    turns = bench_audio.replay_turns(frames, [100.0])

    assert len(turns) == 1
    assert turns[0].silence_at == 8.0
    assert turns[0].silence_starts == 2
    assert turns[0].end_at == 100.0
    assert turns[0].wait == 92.0


def test_replay_pairs_turns_with_end_stamps_in_order() -> None:
    utterance = [0.9] * 3 + [0.0] * silence_frames_to_end_of_turn()
    frames = [(p, float(i)) for i, p in enumerate(utterance * 2)]

    turns = bench_audio.replay_turns(frames, [50.0, 90.0])

    assert [t.silence_at for t in turns] == [3.0, 22.0]
    assert [t.end_at for t in turns] == [50.0, 90.0]
    assert [t.silence_starts for t in turns] == [1, 1]


def test_a_chunk_landing_inside_the_previous_playout_opens_no_gap() -> None:
    assert bench_audio.playout_gaps([0.0, 0.1, 0.2], [0.5, 0.5, 0.5]) == []


def test_a_late_chunk_opens_one_gap_and_the_next_arrival_closes_it() -> None:
    gaps = bench_audio.playout_gaps([0.0, 0.7, 0.8], [0.5, 0.5, 0.5])

    assert gaps == pytest.approx([0.2])


def test_the_first_chunk_is_never_a_gap() -> None:
    assert bench_audio.playout_gaps([5.0], [0.1]) == []
    assert bench_audio.playout_gaps([5.0, 5.05], [0.1, 0.1]) == []


def test_an_unreturned_abandoned_call_counts_as_in_flight() -> None:
    replacement = bench_audio.SynthSpan(1.0, 2.0, 4, 96000)

    assert bench_audio.in_flight_at(None, replacement)


def test_an_abandoned_call_returning_after_the_replacement_counts_as_in_flight() -> None:
    replacement = bench_audio.SynthSpan(1.0, 2.0, 4, 96000)
    abandoned = bench_audio.SynthSpan(0.0, 2.5, 27, 648000)

    assert bench_audio.in_flight_at(abandoned, replacement)


def test_an_abandoned_call_returning_first_is_not_in_flight() -> None:
    replacement = bench_audio.SynthSpan(1.0, 2.0, 4, 96000)
    abandoned = bench_audio.SynthSpan(0.0, 1.5, 27, 648000)

    assert not bench_audio.in_flight_at(abandoned, replacement)


async def test_the_word_source_yields_one_word_at_a_time() -> None:
    text = "The pool takes a semaphore"

    items = [item async for item in bench_audio.words(text)]

    assert items == ["The ", "pool ", "takes ", "a ", "semaphore "]
    assert "".join(items).strip() == text


async def test_the_whole_source_yields_the_text_once() -> None:
    text = "The pool takes a semaphore"

    items = [item async for item in bench_audio.whole(text)]

    assert items == [text]


async def test_numbered_wraps_each_text_in_a_chunk_counting_from_one() -> None:
    items = [item async for item in bench_audio.numbered(bench_audio.words("The pool takes"))]
    assert items == [Chunk(1, "The "), Chunk(2, "pool "), Chunk(3, "takes ")]


def test_a_first_end_of_turn_before_the_hold_ends_is_a_cut() -> None:
    assert bench_audio.HoldRow("clip", "bare", SILENCE_WINDOW_MS, 2200, 1800).cut
    assert not bench_audio.HoldRow("clip", "bare", SILENCE_WINDOW_MS, 2200, 2500).cut


class LoudnessVad:
    def __call__(self, frame: np.ndarray) -> float:
        if frame.shape != (FRAME_SAMPLES,):
            raise ValueError(f"expected {FRAME_SAMPLES} samples, got {frame.shape}")
        return 0.9 if np.any(frame) else 0.0

    def reset(self) -> None:
        pass


def write_clip(path: Path, hold_ms: int) -> list[int]:
    part = np.full(20 * FRAME_SAMPLES, 1000, dtype=np.int16)
    hold = np.zeros(hold_ms * SAMPLE_RATE // 1000, dtype=np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(np.concatenate([part, hold, part]).tobytes())
    start_ms = len(part) * 1000 // SAMPLE_RATE
    return [start_ms, start_ms + hold_ms]


def test_a_holds_clip_is_whole_frames_with_the_full_tail(tmp_path: Path) -> None:
    path = tmp_path / "clip.wav"
    write_clip(path, 1010)
    with wave.open(str(path)) as w:
        clip = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    tail = bench_audio.HOLDS_TAIL_MS * SAMPLE_RATE // 1000
    assert (len(clip) + tail) % FRAME_SAMPLES

    audio = bench_audio.read_clip(path)

    assert len(audio) % FRAME_SAMPLES == 0
    assert len(audio) >= len(clip) + tail
    assert np.array_equal(audio[: len(clip)], clip)
    assert not np.any(audio[len(clip) :])


async def test_the_holds_block_runs_each_clip_under_both_windows(tmp_path: Path) -> None:
    clips = [
        {
            "id": "long",
            "kind": "bare",
            "path": "long.wav",
            "holds": [write_clip(tmp_path / "long.wav", 1000)],
        },
        {
            "id": "short",
            "kind": "um",
            "path": "short.wav",
            "holds": [write_clip(tmp_path / "short.wav", 400)],
        },
        {"id": "owner", "kind": "owner", "path": "missing.wav", "holds": []},
    ]
    clips_path = tmp_path / "clips.json"
    clips_path.write_text(json.dumps(clips))

    rows = await bench_audio.run_holds(clips_path, LoudnessVad())

    assert [(row.id, row.kind, row.window_ms, row.hold_end_ms, row.cut) for row in rows] == [
        ("long", "bare", 500, 1640, True),
        ("long", "bare", 2500, 1640, False),
        ("short", "um", 500, 1040, False),
        ("short", "um", 2500, 1040, False),
    ]
    # 20 loud frames, then the 16th silent frame closes a 500 ms window: frame 36 of the clip
    assert rows[0].first_end_ms == 36 * FRAME_MS


def test_the_timed_synthesizer_records_one_span_per_clause_and_shares_the_worker() -> None:
    inner = FakeSynthesizer()
    synth = bench_audio.TimedSynthesizer(inner)

    out = list(synth.stream("one two", threading.Event()))

    assert synth.worker is inner.worker
    assert [len(pcm) for pcm in out] == fake_chunk_lengths("one two")
    (span,) = synth.spans
    assert (span.words, span.samples) == (2, sum(fake_chunk_lengths("one two")))
    assert span.started <= span.ended
    assert synth.issued == 1


def test_timed_stream_counts_the_chunks_and_samples_of_one_clause() -> None:
    first_at, elapsed, samples, chunks = bench_audio.timed_stream(FakeSynthesizer(), "one two")

    assert chunks == len(fake_chunk_lengths("one two"))
    assert samples == sum(fake_chunk_lengths("one two"))
    assert 0 <= first_at <= elapsed
