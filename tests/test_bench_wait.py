import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bench_wait.py"
_spec = importlib.util.spec_from_file_location("bench_wait", SCRIPT)
bench_wait = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_wait)
Pacer, Run, Turn = bench_wait.Pacer, bench_wait.Run, bench_wait.Turn


def clip(name: str, at: float, speech_end_ms: int) -> dict:
    return {"id": name, "t": at, "speech_end_ms": speech_end_ms}


def test_wait_runs_from_the_last_word() -> None:
    clips = [clip("answer-01", 100.0, 8000)]
    audio = [{"start": 60.0, "end": 95.0}, {"start": 110.5, "end": 130.0}]

    assert bench_wait.turns(clips, audio) == [Turn("answer-01", 2500)]


def test_tutor_audio_that_rose_before_the_last_word_is_not_the_reply() -> None:
    clips = [clip("answer-01", 100.0, 8000)]
    audio = [{"start": 107.0, "end": 107.4}, {"start": 109.0, "end": 120.0}]

    assert bench_wait.turns(clips, audio) == [Turn("answer-01", 1000)]


def test_a_turn_with_no_tutor_audio_is_reported_not_dropped() -> None:
    clips = [clip("answer-01", 100.0, 8000), clip("answer-02", 115.0, 7000)]
    audio = [{"start": 124.0, "end": 140.0}]

    run = Run("two-pointers", bench_wait.turns(clips, audio))

    assert run.turns == [Turn("answer-01", None), Turn("answer-02", 2000)]
    rows = bench_wait.table([run]).splitlines()
    assert rows[0].split() == ["two-pointers", "answer-01", "no", "reply"]
    assert rows[1].split() == ["two-pointers", "answer-02", "2000"]
    lesson, overall = bench_wait.summary([run]).splitlines()
    assert "n=1 " in lesson and "no_reply=1" in lesson
    assert "n=1 " in overall and "no_reply=1" in overall


def test_bar_line() -> None:
    at_the_bar = [1000] * 26 + [10000] + [60000] * 3
    over_it = [1000] * 26 + [10001] + [60000] * 3

    assert bench_wait.bar_line(at_the_bar, 3) == "M7 PASS"
    assert bench_wait.bar_line(over_it, 3) == "M7 MISS p90=10001"
    assert bench_wait.bar_line(at_the_bar[:29], 3) == "M7 REFUSED n=29 lessons=3"
    assert bench_wait.bar_line(at_the_bar, 2) == "M7 REFUSED n=30 lessons=2"


def test_summary_names_n_and_lessons() -> None:
    runs = [
        Run("two-pointers", [Turn("answer-01", 900), Turn("answer-02", 2100)]),
        Run("bayes", [Turn("answer-01", 1500), Turn("answer-02", None)]),
    ]

    *lessons, overall = bench_wait.summary(runs).splitlines()

    assert [line.split()[0] for line in lessons] == ["two-pointers", "bayes"]
    assert "n=2 " in lessons[0] and "no_reply=0" in lessons[0]
    for part in ("n=3 ", "lessons=2", "median=1500ms", "p90=2100ms", "max=2100ms", "no_reply=1"):
        assert part in overall


def test_a_summary_of_no_waits_still_counts_the_turns() -> None:
    lesson, overall = bench_wait.summary([Run("bayes", [Turn("answer-01", None)])]).splitlines()

    assert "n=0 " in lesson
    assert "n=0 " in overall and "lessons=1" in overall and "no_reply=1" in overall


def test_next_clip_waits_for_listening() -> None:
    pacer = Pacer()
    pacer.state("thinking", False, 10.0)

    assert pacer.ready(False, 10.0, 13.0) is False

    pacer.state("listening", False, 13.0)

    assert pacer.ready(False, 10.0, 13.9) is False
    assert pacer.ready(False, 10.0, 14.0) is True
    assert pacer.ready(True, 13.5, 14.5) is False
    assert pacer.ready(False, 13.5, 14.4) is False
    assert pacer.ready(False, 13.5, 14.5) is True


def test_a_clip_is_not_followed_until_listening_comes_again() -> None:
    pacer = Pacer()
    pacer.state("listening", False, 13.0)
    pacer.played()

    assert pacer.ready(False, 10.0, 30.0) is False

    pacer.state("listening", True, 31.0)

    assert pacer.ready(False, 10.0, 40.0) is False

    pacer.state("listening", False, 50.0)

    assert pacer.ready(False, None, 51.0) is True


def test_out_folder_is_absolute_before_chrome_sees_it(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    args = bench_wait.build_parser().parse_args(["--out", "runs/m7"])

    assert args.out == tmp_path / "runs" / "m7"


def test_ids_are_played_in_the_order_given() -> None:
    args = bench_wait.build_parser().parse_args(["--ids", "answer-02", "stt-01", "answer-01"])

    assert args.ids == ["answer-02", "stt-01", "answer-01"]
