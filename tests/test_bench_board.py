import importlib.util
import json
from pathlib import Path

import pytest

from tests.fakes import FakeTransport
from tutor.direct.board import Board
from tutor.direct.lesson import Draft, Lesson, Shown
from tutor.direct.reply import Speech, read_reply
from tutor.direct.scene import StageScene, compiled
from tutor.visuals import DirectScene

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bench_board.py"
_spec = importlib.util.spec_from_file_location("bench_board", SCRIPT)
bench_board = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_board)

PICTURED = ["open", "climbed", "chain", "limits-array", "limits-table", "limits-chain"]


class AnsweringPage(FakeTransport):
    def __init__(self, refused: int | None = None, silent: bool = False) -> None:
        super().__init__()
        self.refused = refused
        self.silent = silent

    async def send_json(self, payload: dict[str, object]) -> None:
        await super().send_json(payload)
        if payload["type"] not in ("direct.picture", "direct.scene") or self.silent:
            return
        pictures = [sent for sent in self.sent if sent["type"] == payload["type"]]
        answer = {
            "type": "direct.drawn",
            "seq": payload["seq"],
            "ok": len(pictures) != self.refused,
        }
        for handler in self.handlers:
            handler(answer)


def fixture_states() -> list[dict]:
    return json.loads(bench_board.STATES.read_text())


def test_p90_is_nearest_rank() -> None:
    assert bench_board.p90(list(range(1, 25))) == 22
    assert bench_board.p90(list(range(24, 0, -1))) == 22
    assert bench_board.p90([7]) == 7
    assert bench_board.p90(list(range(1, 11))) == 9


def test_summary_names_its_sample() -> None:
    first, second = bench_board.summary(list(range(1, 25))).splitlines()

    assert "n=24" in first
    assert "median=12ms" in first
    assert "p90=22ms" in first
    assert "max=24ms" in first
    assert second == "(plus 3 discarded warm-ups)"


def test_summary_prints_the_median_in_whole_milliseconds() -> None:
    times = list(range(20, 44))

    first = bench_board.summary(times).splitlines()[0]

    assert sorted(times)[11:13] == [31, 32]
    assert "median=31ms" in first
    assert "31.5" not in first
    assert "median=17ms" in bench_board.summary([5, 17, 17, 40])
    assert "median=17ms" in bench_board.summary([5, 17, 40])


def test_lines_cycle_the_states() -> None:
    states = {state["name"]: state for state in fixture_states()}

    plan = bench_board.draws(fixture_states(), 27)

    assert [draw.state for draw in plan] == [PICTURED[i % 6] for i in range(27)]
    assert plan[0].line == "ARRAY: 1, 3, 4, 6, 8, 11 | left@1, right@6"
    assert [draw.line for draw in plan[1:6]] == [
        "MARK: 2",
        "MARK: 2",
        "MARK: 9",
        "MARK: 5",
        "MARK: 4",
    ]
    for draw in plan:
        state = states[draw.state]
        assert [*draw.before, draw.line] == state["lines"]
        board = Board()
        for piece in read_reply("\n".join(state["lines"])):
            assert board.apply(piece) is None
        assert board.picture.model_dump() == state["picture"]


def test_the_timed_line_is_the_last_picture_line_not_the_last_line() -> None:
    picture = {"kind": "array", "cells": ["1", "2"], "arrows": [], "mark": 1}
    states = [
        {"name": "bare", "lines": ["OUTLINE: a; b; c", "CLEAR"], "parts": [], "picture": None},
        {
            "name": "marked",
            "lines": ["OUTLINE: a; b; c", "ARRAY: 1, 2", "MARK: 1", "HERE: 2", "PASSED: 1"],
            "parts": [],
            "picture": picture,
        },
    ]

    plan = bench_board.draws(states, 2)

    assert [(draw.state, draw.before, draw.line) for draw in plan] == [
        ("marked", ["OUTLINE: a; b; c", "ARRAY: 1, 2"], "MARK: 1")
    ] * 2


async def test_a_refused_draw_fails_the_run(tmp_path: Path, capsys) -> None:
    page = AnsweringPage(refused=2)

    code = await bench_board.run(page, bench_board.draws(fixture_states(), 27), tmp_path)

    pictures = [sent for sent in page.sent if sent["type"] == "direct.picture"]
    assert code == 1
    assert len(pictures) == 2
    assert f"seq {pictures[1]['seq']} " in capsys.readouterr().err


async def test_an_unanswered_draw_fails_the_run_at_its_bound(tmp_path: Path, capsys) -> None:
    page = AnsweringPage(silent=True)

    code = await bench_board.run(page, bench_board.draws(fixture_states(), 27), tmp_path, bound_s=0)

    pictures = [sent for sent in page.sent if sent["type"] == "direct.picture"]
    assert code == 1
    assert len(pictures) == 1
    assert f"seq {pictures[0]['seq']} " in capsys.readouterr().err


async def test_a_run_sends_each_state_s_picture_and_keeps_a_row_a_draw(
    tmp_path: Path, capsys
) -> None:
    states = {state["name"]: state for state in fixture_states()}
    page = AnsweringPage()

    code = await bench_board.run(page, bench_board.draws(fixture_states(), 9), tmp_path)

    rows = [json.loads(line) for line in (tmp_path / "draws.jsonl").read_text().splitlines()]
    pictures = [sent for sent in page.sent if sent["type"] == "direct.picture"]
    assert code == 0
    assert page.sent[0]["type"] == "direct.outline"
    assert page.sent[0]["parts"] == []
    assert [sent["picture"] for sent in pictures] == [
        states[PICTURED[i % 6]]["picture"] for i in range(9)
    ]
    assert all(sent["lead_ms"] == 0 and sent["settle"] is False for sent in pictures)
    assert [row["seq"] for row in rows] == [sent["seq"] for sent in pictures]
    assert [row["warmup"] for row in rows] == [True] * 3 + [False] * 6
    assert [row["state"] for row in rows] == [PICTURED[i % 6] for i in range(9)]
    assert all(row["ok"] is True for row in rows)
    out = capsys.readouterr().out
    assert "n=6 " in out
    assert "(plus 3 discarded warm-ups)" in out


async def test_run_reads_each_line_through_a_draft(tmp_path: Path, monkeypatch) -> None:
    lessons: list[Lesson] = []
    drafts: list[Draft] = []
    reads: list[tuple[Draft, str | None, list[Speech | Shown]]] = []
    draft, feed, close = Lesson.draft, Draft.feed, Draft.close

    def drafted(lesson: Lesson) -> Draft:
        lessons.append(lesson)
        drafts.append(draft(lesson))
        return drafts[-1]

    def fed(reader: Draft, text: str) -> list[Speech | Shown]:
        reads.append((reader, text, feed(reader, text)))
        return reads[-1][2]

    def closed(reader: Draft) -> list[Speech | Shown]:
        reads.append((reader, None, close(reader)))
        return reads[-1][2]

    monkeypatch.setattr(Lesson, "draft", drafted)
    monkeypatch.setattr(Draft, "feed", fed)
    monkeypatch.setattr(Draft, "close", closed)
    plan = bench_board.draws(fixture_states(), 7)
    page = AnsweringPage()

    code = await bench_board.run(page, plan, tmp_path)

    pictures = [sent["picture"] for sent in page.sent if sent["type"] == "direct.picture"]
    assert code == 0
    assert len(drafts) == len(plan)
    assert len({id(lesson) for lesson in lessons}) == len(plan)
    assert all(reader in drafts for reader, _, _ in reads)
    for draw, made, picture in zip(plan, drafts, pictures, strict=True):
        *earlier, timed, last = [(text, pieces) for reader, text, pieces in reads if reader is made]
        assert "".join(text for text, _ in earlier) == "".join(f"{line}\n" for line in draw.before)
        assert (timed[0], last[0]) == (draw.line, None)
        (shown,) = timed[1] + last[1]
        assert shown.data.keyword == draw.line.partition(":")[0]
        assert shown.picture.model_dump() == picture


async def test_a_message_that_is_no_drawn_answer_is_passed_over(tmp_path: Path) -> None:
    class Chatty(AnsweringPage):
        async def send_json(self, payload: dict[str, object]) -> None:
            if payload["type"] == "direct.picture":
                for handler in self.handlers:
                    handler({"type": "theme", "theme": "dark"})
                    handler({"type": "direct.drawn", "seq": "next", "ok": True})
                    handler({"type": "direct.drawn", "seq": 1, "ok": False})
            await super().send_json(payload)

    code = await bench_board.run(Chatty(), bench_board.draws(fixture_states(), 4), tmp_path)

    assert code == 0


async def test_bench_board_scene_mode(tmp_path: Path, capsys) -> None:
    parser = bench_board.build_parser()
    args = parser.parse_args(["--scene", "--samples", "4", "--out", str(tmp_path)])
    page = AnsweringPage()

    code = await bench_board.run_scenes(page, bench_board.WARMUPS + args.samples, tmp_path)

    assert args.scene is True
    assert parser.parse_args(["--out", str(tmp_path)]).scene is False
    scenes = [sent for sent in page.sent if sent["type"] == "direct.scene"]
    rows = [json.loads(line) for line in (tmp_path / "draws.jsonl").read_text().splitlines()]
    assert code == 0
    assert [sent["type"] for sent in page.sent] == ["direct.outline", *["direct.scene"] * 7]
    assert [sent["version"] for sent in scenes] == list(range(1, 8))
    assert len({sent["scene_id"] for sent in scenes}) == 7
    assert all((sent["play"], sent["lead_ms"], sent["settle"]) == (1, 0, False) for sent in scenes)
    task_1 = StageScene(
        scene_id=scenes[0]["scene_id"],
        nodes=["A", "B", "C", "D", "E"],
        links=[("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"), ("C", "E"), ("D", "E")],
        row="queue",
        drawn_row=True,
        items=["A"],
        visited=[],
        steps=[],
        folded=False,
    )
    for sent in scenes:
        pushed = DirectScene.model_validate({key: sent[key] for key in sent if key != "seq"})
        assert pushed.data == compiled(task_1)
    assert [row["seq"] for row in rows] == [sent["seq"] for sent in scenes]
    assert [row["scene_id"] for row in rows] == [sent["scene_id"] for sent in scenes]
    assert [row["warmup"] for row in rows] == [True] * 3 + [False] * 4
    assert all(row["ok"] is True and row["push_to_drawn_ms"] >= 0 for row in rows)
    first, second = capsys.readouterr().out.splitlines()
    assert first.startswith("scene push to direct.drawn  n=4 ")
    assert second == "(plus 3 discarded warm-ups)"


async def test_a_refused_or_unanswered_scene_fails_the_run(tmp_path: Path, capsys) -> None:
    refusing = AnsweringPage(refused=2)

    code = await bench_board.run_scenes(refusing, 7, tmp_path)

    scenes = [sent for sent in refusing.sent if sent["type"] == "direct.scene"]
    assert code == 1
    assert len(scenes) == 2
    assert f"seq {scenes[1]['seq']} " in capsys.readouterr().err
    silent = AnsweringPage(silent=True)

    code = await bench_board.run_scenes(silent, 7, tmp_path, bound_s=0)

    scenes = [sent for sent in silent.sent if sent["type"] == "direct.scene"]
    assert code == 1
    assert len(scenes) == 1
    assert f"seq {scenes[0]['seq']} " in capsys.readouterr().err


class ScriptedPage:
    def __init__(self, clicked: object) -> None:
        self.clicked = clicked
        self.evaluated: list[str] = []

    async def call(self, method: str, params: dict[str, object]) -> dict[str, object]:
        return {}

    async def evaluate(self, expression: str) -> object:
        self.evaluated.append(expression)
        return self.clicked if expression == bench_board.SUBMIT else True


async def test_a_composer_that_does_not_start_the_lesson_is_not_called_a_slow_load() -> None:
    page = ScriptedPage(None)

    fault = await bench_board.submit(page, "http://127.0.0.1:1/")

    assert page.evaluated[-1] == bench_board.SUBMIT
    assert fault == "the composer at http://127.0.0.1:1/ did not start the lesson"
    assert await bench_board.submit(ScriptedPage(True), "http://127.0.0.1:1/") is None


def test_the_parser_refuses_a_run_of_no_samples(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        bench_board.build_parser().parse_args(["--samples", "0", "--out", str(tmp_path)])


def test_out_folder_is_absolute_before_chrome_sees_it(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    args = bench_board.build_parser().parse_args(["--out", "runs/m6"])

    assert args.out == tmp_path / "runs" / "m6"
