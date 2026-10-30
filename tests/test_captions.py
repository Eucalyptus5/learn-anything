import json
import logging
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from tutor.captions import CaptionLog


def readings(*values: float) -> Callable[[], float]:
    clock: Iterator[float] = iter(values)
    return lambda: next(clock)


def rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


async def test_rows_are_written_in_order_with_session_relative_times(tmp_path: Path) -> None:
    path = tmp_path / "captions" / "20261030-120000.jsonl"
    log = CaptionLog(path, clock=readings(10.0, 10.5, 11.25049, 12.0006))

    log.add("learner", "turn-1", "teach me ppo")
    log.add("tutor", "turn-1", "It lives in the reader.")
    log.add("tutor", "turn-1", "It drains the track.")
    await log.aclose()

    written = rows(path)
    assert written == [
        {"t": 0.5, "who": "learner", "turn_id": "turn-1", "text": "teach me ppo"},
        {"t": 1.25, "who": "tutor", "turn_id": "turn-1", "text": "It lives in the reader."},
        {"t": 2.001, "who": "tutor", "turn_id": "turn-1", "text": "It drains the track."},
    ]
    assert [list(row) for row in written] == [["t", "who", "turn_id", "text"]] * 3


async def test_add_leaves_every_file_call_to_the_writer_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    touched: list[tuple[str, int]] = []
    release = threading.Event()
    real_open = Path.open
    real_mkdir = Path.mkdir

    def held_open(self: Path, *args: object, **kwargs: object) -> object:
        touched.append(("open", threading.get_ident()))
        release.wait()
        return real_open(self, *args, **kwargs)

    def recorded_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        touched.append(("mkdir", threading.get_ident()))
        real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", held_open)
    monkeypatch.setattr(Path, "mkdir", recorded_mkdir)
    path = tmp_path / "captions" / "s.jsonl"
    log = CaptionLog(path, clock=readings(0.0, 1.0, 2.0))

    log.add("tutor", "turn-1", "one")
    log.add("tutor", "turn-1", "two")

    assert not path.exists()
    release.set()
    await log.aclose()
    monkeypatch.undo()

    assert [name for name, _ in touched] == ["mkdir", "open"]
    assert threading.get_ident() not in {ident for _, ident in touched}
    assert [row["text"] for row in rows(path)] == ["one", "two"]


async def test_aclose_writes_every_row_and_closes_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files: list[object] = []
    real_open = Path.open

    def recorded_open(self: Path, *args: object, **kwargs: object) -> object:
        files.append(real_open(self, *args, **kwargs))
        return files[-1]

    monkeypatch.setattr(Path, "open", recorded_open)
    path = tmp_path / "s.jsonl"
    log = CaptionLog(path, clock=readings(*range(201)))

    for n in range(200):
        log.add("tutor", f"turn-{n}", f"clause {n}")
    await log.aclose()
    monkeypatch.undo()

    (file,) = files
    assert file.closed
    assert [row["turn_id"] for row in rows(path)] == [f"turn-{n}" for n in range(200)]


async def test_an_existing_file_is_left_alone_and_the_rows_dropped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    path = tmp_path / "s.jsonl"
    path.write_text("kept\n")
    log = CaptionLog(path, clock=readings(0.0, 1.0, 2.0))

    log.add("learner", "turn-1", "teach me ppo")
    log.add("tutor", "turn-1", "It lives in the reader.")
    await log.aclose()

    assert path.read_text() == "kept\n"
    assert caplog.messages == ["captions.failed error=FileExistsError"]
    assert "teach me ppo" not in caplog.text and "s.jsonl" not in caplog.text


async def test_quotes_newlines_and_non_ascii_round_trip_in_an_ascii_file(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    text = 'the "clip" ratio\nkeeps \u03b5 near 0.2 \u2014 caf\u00e9'
    log = CaptionLog(path, clock=readings(0.0, 1.0))

    log.add("tutor", "turn-1", text)
    await log.aclose()

    raw = path.read_bytes()
    assert raw.isascii()
    assert raw.count(b"\n") == 1
    assert [row["text"] for row in rows(path)] == [text]
