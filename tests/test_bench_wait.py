import importlib.util
import json
import wave
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bench_wait.py"
_spec = importlib.util.spec_from_file_location("bench_wait", SCRIPT)
bench_wait = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_wait)
Pacer, Run, Turn = bench_wait.Pacer, bench_wait.Run, bench_wait.Turn


def clip(name: str, at: float, speech_end_ms: int) -> dict:
    return {"id": name, "t": at, "speech_end_ms": speech_end_ms}


def run_folder(folder: Path, waits_ms: list[int]) -> Path:
    folder.mkdir()
    clips = [clip(f"answer-{n:02d}", 100.0 * n, 1000) for n in range(len(waits_ms))]
    audio = [
        {"start": row["t"] + 1 + ms / 1000, "end": row["t"] + 50}
        for row, ms in zip(clips, waits_ms)
    ]
    (folder / "clips.jsonl").write_text("".join(json.dumps(row) + "\n" for row in clips))
    (folder / "tutor_audio.jsonl").write_text("".join(json.dumps(row) + "\n" for row in audio))
    return folder


def clips_file(folder: Path, names: list[str]) -> Path:
    for name in names:
        with wave.open(str(folder / f"{name}.wav"), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(bench_wait.CLIP_RATE)
            out.writeframes(bytes(320))
    listed = [{"id": name, "path": f"{name}.wav", "speech_end_ms": 10} for name in names]
    path = folder / "clips.json"
    path.write_text(json.dumps(listed))
    return path


def refusal(argv: list[str], monkeypatch, capsys) -> str:
    def booted(*args: object) -> None:
        raise AssertionError("the run got as far as booting")

    monkeypatch.setattr(bench_wait, "session", booted)

    assert bench_wait.main(argv) == 2
    return capsys.readouterr().err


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


def test_clips_are_chosen_in_the_order_of_ids_not_of_the_file(tmp_path: Path) -> None:
    path = clips_file(tmp_path, ["answer-01", "answer-02", "stt-01"])

    clips = bench_wait.chosen(path, ["answer-02", "stt-01", "answer-01"])

    assert [found.id for found in clips] == ["answer-02", "stt-01", "answer-01"]


def test_an_id_the_file_lacks_is_refused_before_anything_boots(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    path = clips_file(tmp_path, ["answer-01"])
    argv = ["--subject", "bayes", "--clips", str(path), "--out", str(tmp_path / "out")]

    err = refusal([*argv, "--ids", "answer-01", "nope-9"], monkeypatch, capsys)

    assert err == f"refused: {path} holds no nope-9\n"


def test_a_clips_file_that_is_not_json_is_refused(tmp_path: Path, monkeypatch, capsys) -> None:
    path = tmp_path / "clips.json"
    path.write_text("answer-01 clips/answer-01.wav")
    argv = ["--subject", "bayes", "--clips", str(path), "--out", str(tmp_path / "out")]

    err = refusal([*argv, "--ids", "answer-01"], monkeypatch, capsys)

    assert err == f"refused: {path} is not a list of clips with id, path and speech_end_ms\n"


@pytest.mark.parametrize("field", ["path", "speech_end_ms"])
def test_a_chosen_clip_lacking_a_field_is_refused(
    field: str, tmp_path: Path, monkeypatch, capsys
) -> None:
    path = clips_file(tmp_path, ["answer-01", "answer-02"])
    listed = json.loads(path.read_text())
    del listed[1][field]
    path.write_text(json.dumps(listed))
    argv = ["--subject", "bayes", "--clips", str(path), "--out", str(tmp_path / "out")]

    err = refusal([*argv, "--ids", "answer-01", "answer-02"], monkeypatch, capsys)

    assert err == f"refused: {path} is not a list of clips with id, path and speech_end_ms\n"


def test_an_out_that_names_a_file_is_refused(tmp_path: Path, monkeypatch, capsys) -> None:
    path = clips_file(tmp_path, ["answer-01"])
    out = tmp_path / "m7"
    out.write_text("")
    argv = ["--subject", "bayes", "--clips", str(path), "--out", str(out)]

    err = refusal([*argv, "--ids", "answer-01"], monkeypatch, capsys)

    assert err == f"refused: {out} is not a folder\n"


def test_measure_refuses_a_folder_lacking_a_file(tmp_path: Path, capsys) -> None:
    whole = run_folder(tmp_path / "bayes", [1000])
    partial = run_folder(tmp_path / "supply", [1000])
    (partial / "tutor_audio.jsonl").unlink()

    assert bench_wait.measure([whole, partial]) == 2
    printed = capsys.readouterr()
    assert printed.err == f"refused: {partial} holds no tutor_audio.jsonl\n"
    assert printed.out == ""


def test_measure_exits_by_its_bar_line(tmp_path: Path, capsys) -> None:
    quick = [run_folder(tmp_path / name, [1000] * 10) for name in ("pointers", "bayes", "supply")]
    slow = run_folder(tmp_path / "slow", [11000] * 10)

    assert bench_wait.measure(quick) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "M7 PASS"
    assert bench_wait.measure([*quick[:2], slow]) == 1
    assert capsys.readouterr().out.splitlines()[-1] == "M7 MISS p90=11000"
    assert bench_wait.measure(quick[:2]) == 2
    assert capsys.readouterr().out.splitlines()[-1] == "M7 REFUSED n=20 lessons=2"


PROCESSES = (
    "    1     0 /sbin/launchd\n"
    '  400     1 /bin/zsh -c pgrep -fl "Chrome (accessible)"; uv run python scripts/bench_wait.py\n'
    "  401   400 uv run python scripts/bench_wait.py --subject bayes\n"
    "  402   401 python scripts/bench_wait.py --subject bayes\n"
    "  410     1 /Applications/Google Chrome.app/Contents/MacOS/Google Chrome\n"
)


def test_a_shell_above_the_bench_that_quotes_the_app_is_not_the_app_running() -> None:
    assert bench_wait.accessible_running(PROCESSES, 402) is False


def test_the_accessible_app_is_found_by_its_own_process() -> None:
    app = "  620     1 /Users/me/Applications/Chrome (accessible).app/Contents/MacOS/applet\n"

    assert bench_wait.accessible_running(PROCESSES + app, 402) is True
