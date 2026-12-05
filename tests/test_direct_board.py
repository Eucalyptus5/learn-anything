import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

import tutor.direct.board as board_module
from tutor.direct.board import (
    ArrayPicture,
    Arrow,
    Board,
    ChainPicture,
    Refusal,
    TablePicture,
)
from tutor.direct.reply import Data, read_reply
from tutor.signaling import CLIENT_ROOT

Case = tuple[tuple[str, ...], str]

STATES_PATH = Path(__file__).parent / "js" / "fixtures" / "direct_states.json"
PAGE_BOARD = CLIENT_ROOT / "motion" / "board.mjs"

SEVEN = (
    "OUTLINE: Opposite: which moves; why none missed; variants"
    " | Same: read and write; window; fast and slow | Both: the pattern"
)
NAMES = [
    "which moves",
    "why none missed",
    "variants",
    "read and write",
    "window",
    "fast and slow",
    "the pattern",
]
TEN = "OUTLINE: a; b; c; d; e; f; g; h; i; j"
SIX_CELLS = "ARRAY: 1, 3, 4, 6, 8, 11 | left@1, right@6"
FIVE_CELLS = "ARRAY: 2, 5, 5, 5, 9"
TABLE = "TABLE: step, left, right, sum"
ROW = "ROW: 1, 1, 11, 12"
THREE_ROWS = (TABLE, ROW, "ROW: 2, 1, 8, 9", "ROW: 3, 3, 8, 11")
SIX_STEPS = tuple(f"STEP: move {word}" for word in ("one", "two", "three", "four", "five", "six"))

SECOND_OUTLINES: list[Case] = [
    ((SEVEN,), SEVEN),
    ((SEVEN,), "OUTLINE: a; b"),
    ((SEVEN,), "OUTLINE: a; ; c"),
    ((SEVEN,), "OUTLINE: a; b\tc; d"),
]
OUTLINE_LIMITS: list[Case] = [
    ((), "OUTLINE: a; b"),
    ((), f"{TEN}; k"),
    ((), "OUTLINE: a: b | c: d | e: f | g: h | i: j"),
    ((), f"OUTLINE: a; b; {'x' * 49}"),
    ((), f"OUTLINE: {'g' * 33}: a; b; c"),
]
UNKNOWN_PARTS: list[Case] = [
    ((SEVEN,), "HERE: 9"),
    ((SEVEN,), "PASSED: 1 9"),
    ((SEVEN,), "HERE: 0"),
    ((SEVEN,), f"HERE: {'9' * 5000}"),
    ((), "HERE: 1"),
    ((), "PASSED: 1"),
    ((), "ADD: container with most water"),
]
THIRTEENTH: list[Case] = [
    ((TEN, "ADD: k", "ADD: l"), "ADD: m"),
    ((SEVEN,), f"ADD: {'x' * 49}"),
]
ARROWS_OFF_THE_END: list[Case] = [
    ((), "ARRAY: 1, 2 | left@3"),
    ((TABLE, ROW), "ARRAY: 1, 2 | left@3"),
    ((FIVE_CELLS,), "ARROWS: left@6"),
    ((FIVE_CELLS,), "ARROWS: left@0"),
    ((), "ARROWS: left@1"),
    ((TABLE,), "ARROWS: left@1"),
]
ARRAY_LIMITS: list[Case] = [
    ((), "ARRAY: " + ", ".join(["1"] * 17)),
    ((), "ARRAY: 1, 1234567"),
    ((), "ARRAY: 1, 2, 3, 4 | a@1, b@2, c@3, d@4"),
    ((), f"ARRAY: 1, 2 | {'x' * 11}@1"),
    ((FIVE_CELLS,), "ARROWS: a@1, b@2, c@3, d@4"),
    ((FIVE_CELLS,), f"ARROWS: {'x' * 11}@1"),
]
ROWS_WITH_NO_TABLE: list[Case] = [
    ((), ROW),
    ((FIVE_CELLS,), ROW),
    (("STEP: start at both ends",), ROW),
]
WRONG_WIDTHS: list[Case] = [
    ((TABLE,), "ROW: 1, 1, 11"),
    ((TABLE,), "ROW: 1, 1, 11, 12, 13"),
]
TABLE_LIMITS: list[Case] = [
    ((), "TABLE: step"),
    ((), "TABLE: a, b, c, d, e, f, g"),
    ((), f"TABLE: step, {'x' * 15}"),
    ((TABLE,), f"ROW: 1, 1, 11, {'x' * 29}"),
    ((TABLE, *[ROW] * 8), ROW),
]
CHAIN_LIMITS: list[Case] = [
    (SIX_STEPS, "STEP: move seven"),
    ((), f"STEP: {'x' * 91}"),
]
UNMARKABLE: list[Case] = [
    (THREE_ROWS, "MARK: 4"),
    (THREE_ROWS, "MARK: 0"),
    ((), "MARK: 1"),
    ((), "MARK: none"),
    ((TABLE,), "MARK: 1"),
    ((FIVE_CELLS,), "MARK: 6"),
    (SIX_STEPS, "MARK: 7"),
]
SOURCE_SHAPED: list[Case] = [
    (("TABLE: move, why",), "ROW: left_ptr, moves"),
    (("TABLE: move, why",), "ROW: left/right, both"),
    (("TABLE: move, why",), "ROW: tutor/session.py, here"),
    ((), "OUTLINE: a; left_ptr; c"),
    ((), "OUTLINE: two_pointers: a; b; c"),
    ((SEVEN,), "ADD: the left_ptr part"),
    ((), "ARRAY: 1, ab_cd"),
    ((), "ARRAY: 1, 2 | left_ptr@1"),
    ((FIVE_CELLS,), "ARROWS: left_ptr@1"),
    ((), "TABLE: left_ptr, why"),
    ((), "STEP: look in tutor/session.py"),
]
EMPTY_FIELDS: list[Case] = [
    ((), "ARRAY: 1, , 3"),
    ((), "HERE:"),
    ((), "OUTLINE:"),
    ((), "OUTLINE: a; b; c |"),
    ((), "OUTLINE: Same: a; b; ; c"),
    ((), "OUTLINE: Same:"),
    ((), "OUTLINE: : a; b; c"),
    ((SEVEN,), "PASSED:"),
    ((SEVEN,), "ADD:"),
    ((), "ARRAY:"),
    ((), "ARRAY: 1, 2 |"),
    ((), "ARRAY: 1, 2 | @1"),
    ((), "ARRAY: 1, 2 | left@"),
    ((FIVE_CELLS,), "ARROWS:"),
    ((), "TABLE: step, , sum"),
    ((TABLE,), "ROW: 1, 1, , 12"),
    ((), "STEP:"),
    ((FIVE_CELLS,), "MARK:"),
]
NOT_PLAIN: list[Case] = [
    ((TABLE,), "ROW: 1, caf\u00e9, 11, 12"),
    ((), "STEP: move the reader\u2019s marker"),
    ((), "OUTLINE: a; b\tc; d"),
    ((), "OUTLINE: Sam\u00e9: a; b; c"),
    ((SEVEN,), "ADD: the na\u00efve way"),
    ((), "ARRAY: 1, \u00bd"),
    ((), "ARRAY: 1, 2 | l\u00e9ft@1"),
    ((FIVE_CELLS,), "ARROWS: \u2190@1"),
    ((), "TABLE: step, r\u00e9sum\u00e9"),
    ((), f"STEP: {'x' * 91}\x7f"),
    ((TABLE, *[ROW] * 8), "ROW: 1, 1, 11, \u00bd"),
    ((TABLE,), "ROW: 1, caf\u00a0, 11, 12"),
    ((FIVE_CELLS,), "ARRAY: 2, 7\t | left@1"),
    ((), "OUTLINE: Same: a; b\u3000 | Both: c; d"),
    ((SEVEN,), "PASSED: 1\t2"),
    ((SEVEN,), "PASSED: 1\u00a02"),
    ((FIVE_CELLS,), "ARROWS: left@1\u00a0, right@2"),
    ((), "TABLE: step\u00a0, sum"),
]
NOT_PLAIN_AT_AN_END: list[tuple[tuple[str, ...], Data]] = [
    (("TABLE: a, b",), Data(keyword="ROW", body="1, caf\u00a0")),
    ((FIVE_CELLS,), Data(keyword="ARRAY", body="\t2, 7")),
    ((), Data(keyword="OUTLINE", body="a; b; c\u3000")),
    ((SEVEN,), Data(keyword="PASSED", body="1 2\t")),
]
MISREAD: list[Case] = [
    ((), "OUTLINE: a: b: c; d; e"),
    ((SEVEN,), "HERE: three"),
    ((SEVEN,), "HERE: 1 2"),
    ((SEVEN,), "HERE: -1"),
    ((SEVEN,), "PASSED: 1, 2"),
    ((), "ARRAY: 1, 2 | left@1 | right@2"),
    ((), "ARRAY: 1, 2 | left"),
    ((), "ARRAY: 1, 2 | left@1@2"),
    ((), "ARRAY: 1, 2 | left@one"),
    ((FIVE_CELLS,), "ARROWS: left 2"),
    ((FIVE_CELLS,), "MARK: two"),
    ((FIVE_CELLS,), "MARK: None"),
]
BAD_CLOSES: list[Case] = [((SEVEN,), "CLOSE: later"), ((SEVEN,), "CLOSE:")]
EARLY_ENDS: list[Case] = [((SEVEN,), "END"), ((), "END")]

REFUSED = [
    (before, line, reason)
    for reason, cases in [
        ("fixed", SECOND_OUTLINES),
        ("limit", [*OUTLINE_LIMITS, *THIRTEENTH, *ARRAY_LIMITS, *TABLE_LIMITS, *CHAIN_LIMITS]),
        (
            "no_target",
            [*UNKNOWN_PARTS, *ARROWS_OFF_THE_END, *ROWS_WITH_NO_TABLE, *UNMARKABLE, *EARLY_ENDS],
        ),
        ("shape", [*WRONG_WIDTHS, *EMPTY_FIELDS, *MISREAD, *BAD_CLOSES]),
        ("source", SOURCE_SHAPED),
    ]
    for before, line in cases
]


def board(*lines: str) -> tuple[Board, list[Refusal]]:
    made = Board()
    refusals = []
    for line in lines:
        [data] = read_reply(line)
        assert isinstance(data, Data)
        refusal = made.apply(data)
        if refusal is not None:
            refusals.append(refusal)
    return made, refusals


def reasons(refusals: list[Refusal]) -> list[str]:
    return [refusal.reason for refusal in refusals]


def states(made: Board) -> list[str]:
    return [part.state for part in made.parts]


def held(
    made: Board,
) -> tuple[str, list[dict[str, Any]], dict[str, Any] | None, str | None, bool]:
    return (
        made.text(),
        [part.model_dump() for part in made.parts],
        made.picture and made.picture.model_dump(),
        made.closing,
        made.ended,
    )


def test_a_new_board_is_empty() -> None:
    made = Board()
    assert made.parts == []
    assert made.picture is None
    assert made.closing is None
    assert made.ended is False
    assert made.open_parts() == []


def test_outline_numbers_parts_in_order() -> None:
    made, refusals = board(SEVEN)
    assert refusals == []
    assert [part.n for part in made.parts] == [1, 2, 3, 4, 5, 6, 7]
    assert [part.name for part in made.parts] == NAMES
    assert made.parts[3].group == "Same"
    assert [part.group for part in made.parts] == [*["Opposite"] * 3, *["Same"] * 3, "Both"]
    assert states(made) == ["left"] * 7


def test_outline_without_groups() -> None:
    made, refusals = board("OUTLINE: a; b; c")
    assert refusals == []
    assert [(part.n, part.name, part.group) for part in made.parts] == [
        (1, "a", None),
        (2, "b", None),
        (3, "c", None),
    ]


def test_outline_may_name_only_some_groups() -> None:
    made, refusals = board("OUTLINE: a; b | Same: c; d")
    assert refusals == []
    assert [part.group for part in made.parts] == [None, None, "Same", "Same"]


@pytest.mark.parametrize("before, line", SECOND_OUTLINES)
def test_second_outline_is_fixed(before: tuple[str, ...], line: str) -> None:
    made, refusals = board(*before, line)
    assert reasons(refusals) == ["fixed"]
    assert [part.name for part in made.parts] == NAMES


@pytest.mark.parametrize("before, line", OUTLINE_LIMITS)
def test_outline_limits(before: tuple[str, ...], line: str) -> None:
    made, refusals = board(*before, line)
    assert reasons(refusals) == ["limit"]
    assert made.parts == []


@pytest.mark.parametrize(
    "line",
    [
        TEN,
        "OUTLINE: a: b | c: d | e: f | g: h",
        f"OUTLINE: a; b; {'x' * 48}",
        f"OUTLINE: {'g' * 32}: a; b; c",
    ],
)
def test_outline_at_its_limits(line: str) -> None:
    made, refusals = board(line)
    assert refusals == []
    assert len(made.parts) >= 3


def test_a_refused_outline_leaves_room_for_the_next() -> None:
    made, refusals = board("OUTLINE: a; b", SEVEN)
    assert reasons(refusals) == ["limit"]
    assert [part.name for part in made.parts] == NAMES


def test_here_moves() -> None:
    made, refusals = board(SEVEN, "HERE: 1", "HERE: 3")
    assert refusals == []
    assert states(made) == ["left", "left", "here", "left", "left", "left", "left"]


def test_passed_sticks() -> None:
    made, refusals = board(SEVEN, "PASSED: 1 2", "HERE: 2")
    assert refusals == []
    assert states(made)[:3] == ["passed", "passed", "left"]


def test_passed_takes_the_part_the_lesson_is_on() -> None:
    made, refusals = board(SEVEN, "HERE: 1", "PASSED: 1", "PASSED: 1 3")
    assert refusals == []
    assert states(made)[:4] == ["passed", "left", "passed", "left"]


def test_here_on_a_passed_part_leaves_no_part_here() -> None:
    made, refusals = board(SEVEN, "PASSED: 1", "HERE: 2", "HERE: 1")
    assert refusals == []
    assert states(made)[:3] == ["passed", "left", "left"]


@pytest.mark.parametrize("before, line", UNKNOWN_PARTS)
def test_unknown_part_is_no_target(before: tuple[str, ...], line: str) -> None:
    made, refusals = board(*before, line)
    assert reasons(refusals) == ["no_target"]
    assert set(states(made)) <= {"left"}
    assert len(made.parts) == (7 if before else 0)


def test_add_appends() -> None:
    made, refusals = board(SEVEN, "ADD: container with most water")
    assert refusals == []
    assert made.parts[-1].model_dump() == {
        "n": 8,
        "name": "container with most water",
        "group": "Both",
        "state": "left",
    }
    assert [part.name for part in made.parts[:7]] == NAMES
    made, refusals = board(TEN, "ADD: k", "ADD: l", "ADD: m")
    assert reasons(refusals) == ["limit"]
    assert [part.n for part in made.parts] == list(range(1, 13))
    assert made.parts[-1].name == "l"
    assert made.parts[-1].group is None


def test_add_keeps_the_states() -> None:
    made, refusals = board(SEVEN, "PASSED: 1", "HERE: 2", f"ADD: {'x' * 48}")
    assert refusals == []
    assert states(made) == ["passed", "here", "left", "left", "left", "left", "left", "left"]


def test_open_parts_are_those_not_passed() -> None:
    made, _ = board(SEVEN, "PASSED: 1 2", "HERE: 3")
    assert [part.n for part in made.open_parts()] == [3, 4, 5, 6, 7]
    made, _ = board("OUTLINE: a; b; c", "PASSED: 1 2 3")
    assert made.open_parts() == []


def test_array_with_arrows() -> None:
    made, refusals = board(SIX_CELLS)
    assert refusals == []
    assert made.picture == ArrayPicture(
        kind="array",
        cells=["1", "3", "4", "6", "8", "11"],
        arrows=[Arrow(label="left", cell=1), Arrow(label="right", cell=6)],
        mark=None,
    )


def test_array_alone() -> None:
    made, refusals = board(FIVE_CELLS)
    assert refusals == []
    assert made.picture == ArrayPicture(
        kind="array", cells=["2", "5", "5", "5", "9"], arrows=[], mark=None
    )


def test_arrows_replace() -> None:
    made, refusals = board(FIVE_CELLS, "ARROWS: left@1, right@5", "MARK: 3", "ARROWS: left@2")
    assert refusals == []
    assert made.picture == ArrayPicture(
        kind="array",
        cells=["2", "5", "5", "5", "9"],
        arrows=[Arrow(label="left", cell=2)],
        mark=3,
    )


def test_two_arrows_may_share_a_cell() -> None:
    made, refusals = board("ARRAY: 4, 4 | left@1, right@1", "ARROWS: slow@2, fast@2")
    assert refusals == []
    assert made.picture.arrows == [Arrow(label="slow", cell=2), Arrow(label="fast", cell=2)]


@pytest.mark.parametrize("before, line", ARROWS_OFF_THE_END)
def test_arrow_off_the_end(before: tuple[str, ...], line: str) -> None:
    stage, _ = board(*before)
    made, refusals = board(*before, line)
    assert reasons(refusals) == ["no_target"]
    assert made.picture == stage.picture


@pytest.mark.parametrize("before, line", ARRAY_LIMITS)
def test_array_limits(before: tuple[str, ...], line: str) -> None:
    stage, _ = board(*before)
    made, refusals = board(*before, line)
    assert reasons(refusals) == ["limit"]
    assert made.picture == stage.picture


def test_array_at_its_limits() -> None:
    made, refusals = board(
        "ARRAY: " + ", ".join(["123456"] * 16) + f" | {'x' * 10}@1, b@8, c@16",
        "ARROWS: a@16",
        "ARRAY: 7",
    )
    assert refusals == []
    assert made.picture == ArrayPicture(kind="array", cells=["7"], arrows=[], mark=None)


def test_table_grows_by_rows() -> None:
    made, refusals = board(TABLE)
    assert refusals == []
    assert made.picture == TablePicture(
        kind="table", header=["step", "left", "right", "sum"], rows=[], mark=None
    )
    made, refusals = board(TABLE, ROW, "ROW: 2, 1, 8, 9")
    assert refusals == []
    assert made.picture.header == ["step", "left", "right", "sum"]
    assert made.picture.rows == [["1", "1", "11", "12"], ["2", "1", "8", "9"]]


@pytest.mark.parametrize("before, line", ROWS_WITH_NO_TABLE)
def test_row_needs_a_table(before: tuple[str, ...], line: str) -> None:
    assert reasons(board(*before, line)[1]) == ["no_target"]


@pytest.mark.parametrize("before, line", WRONG_WIDTHS)
def test_row_of_the_wrong_width(before: tuple[str, ...], line: str) -> None:
    made, refusals = board(*before, line)
    assert reasons(refusals) == ["shape"]
    assert made.picture.rows == []


@pytest.mark.parametrize("before, line", TABLE_LIMITS)
def test_table_limits(before: tuple[str, ...], line: str) -> None:
    stage, _ = board(*before)
    made, refusals = board(*before, line)
    assert reasons(refusals) == ["limit"]
    assert made.picture == stage.picture


def test_table_at_its_limits() -> None:
    wide = "TABLE: " + ", ".join(["x" * 14] * 6)
    row = "ROW: " + ", ".join(["y" * 28] * 6)
    made, refusals = board("TABLE: a, b", wide, *[row] * 8)
    assert refusals == []
    assert len(made.picture.header) == 6
    assert len(made.picture.rows) == 8


def test_steps_make_a_chain() -> None:
    made, refusals = board("STEP: start at both ends", "STEP: add the two, compare to 12")
    assert refusals == []
    assert made.picture == ChainPicture(
        kind="chain", steps=["start at both ends", "add the two, compare to 12"], mark=None
    )


def test_step_replaces_another_kind() -> None:
    made, refusals = board(SIX_CELLS, "MARK: 2", "STEP: start at both ends")
    assert refusals == []
    assert made.picture == ChainPicture(kind="chain", steps=["start at both ends"], mark=None)


@pytest.mark.parametrize("before, line", CHAIN_LIMITS)
def test_chain_limits(before: tuple[str, ...], line: str) -> None:
    stage, _ = board(*before)
    made, refusals = board(*before, line)
    assert reasons(refusals) == ["limit"]
    assert made.picture == stage.picture


def test_chain_at_its_limits() -> None:
    made, refusals = board(*SIX_STEPS[:5], f"STEP: {'x' * 90}")
    assert refusals == []
    assert len(made.picture.steps) == 6


def test_a_new_picture_replaces_the_last() -> None:
    made, refusals = board(SIX_CELLS, "MARK: 2", TABLE)
    assert refusals == []
    assert made.picture == TablePicture(
        kind="table", header=["step", "left", "right", "sum"], rows=[], mark=None
    )
    made, refusals = board(*THREE_ROWS, "MARK: 2", TABLE)
    assert refusals == []
    assert made.picture.rows == []
    assert made.picture.mark is None
    made, refusals = board(*SIX_STEPS, "MARK: 2", FIVE_CELLS, "MARK: 1", SIX_CELLS)
    assert refusals == []
    assert made.picture.kind == "array"
    assert made.picture.mark is None
    assert len(made.picture.cells) == 6


def test_mark() -> None:
    made, refusals = board(*THREE_ROWS, "MARK: 2")
    assert refusals == []
    assert made.picture.mark == 2
    made, refusals = board(*THREE_ROWS, "MARK: 2", "MARK: none")
    assert refusals == []
    assert made.picture.mark is None
    made, refusals = board(*THREE_ROWS, "MARK: 2", "MARK: 4")
    assert reasons(refusals) == ["no_target"]
    assert made.picture.mark == 2
    made, refusals = board("MARK: 1")
    assert reasons(refusals) == ["no_target"]
    assert made.picture is None


@pytest.mark.parametrize("before, line", UNMARKABLE)
def test_mark_needs_something_to_light(before: tuple[str, ...], line: str) -> None:
    assert reasons(board(*before, line)[1]) == ["no_target"]


def test_mark_lights_a_cell_and_a_step_and_stays_as_the_picture_grows() -> None:
    made, refusals = board(FIVE_CELLS, "MARK: 5", "ARROWS: left@1")
    assert refusals == []
    assert made.picture.mark == 5
    made, refusals = board(*SIX_STEPS[:2], "MARK: 2", SIX_STEPS[2])
    assert refusals == []
    assert made.picture.mark == 2
    assert len(made.picture.steps) == 3
    made, refusals = board(TABLE, ROW, "MARK: 1", ROW)
    assert refusals == []
    assert made.picture.mark == 1
    assert len(made.picture.rows) == 2


def test_clear() -> None:
    made, refusals = board(SEVEN, "HERE: 2", SIX_CELLS, "CLEAR", "CLEAR")
    assert refusals == []
    assert made.picture is None
    assert [part.name for part in made.parts] == NAMES
    assert states(made)[:3] == ["left", "here", "left"]


def test_source_shaped_text_is_refused() -> None:
    for row in ("ROW: left_ptr, moves", "ROW: left/right, both", "ROW: tutor/session.py, here"):
        made, refusals = board("TABLE: move, why", row)
        assert reasons(refusals) == ["source"]
        assert made.picture.rows == []
    made, refusals = board("TABLE: move, why", "ROW: left, too big so right moves")
    assert refusals == []
    assert made.picture.rows == [["left", "too big so right moves"]]


@pytest.mark.parametrize("before, line", SOURCE_SHAPED)
def test_every_text_field_is_scanned(before: tuple[str, ...], line: str) -> None:
    assert reasons(board(*before, line)[1]) == ["source"]


@pytest.mark.parametrize("before, line", EMPTY_FIELDS)
def test_empty_field_is_shape(before: tuple[str, ...], line: str) -> None:
    assert reasons(board(*before, line)[1]) == ["shape"]


@pytest.mark.parametrize("before, line", MISREAD)
def test_fields_that_do_not_parse_are_shape(before: tuple[str, ...], line: str) -> None:
    assert reasons(board(*before, line)[1]) == ["shape"]


@pytest.mark.parametrize(
    "before, line, reason",
    [
        ((), f"OUTLINE: a; ; {'x' * 49}", "shape"),
        ((), f"ROW: 1, {'x' * 29}", "limit"),
        ((TABLE,), f"ROW: 1, {'x' * 29}", "shape"),
        ((TABLE, *[ROW] * 8), "ROW: 1, 2", "shape"),
        ((), "ARROWS: a@1, b@2, c@3, d@4", "limit"),
        ((), f"ADD: {'x' * 49}", "limit"),
        ((), "ARRAY: 1, 2 | left_ptr@3", "no_target"),
        ((), "ARRAY: 1, 2, ab_cd, 1234567", "limit"),
        ((), "ROW: left_ptr, moves", "no_target"),
        ((), "ARROWS: left_ptr@1", "no_target"),
        ((), "ADD: the left_ptr part", "no_target"),
        (SIX_STEPS, "STEP: look in tutor/session.py", "limit"),
    ],
)
def test_the_first_reason_in_order_is_the_one_given(
    before: tuple[str, ...], line: str, reason: str
) -> None:
    assert reasons(board(*before, line)[1]) == [reason]


def test_close_and_end() -> None:
    made, refusals = board(SEVEN, "CLOSE: stopped", "END")
    assert refusals == []
    assert made.closing == "stopped"
    assert made.ended is True
    made, refusals = board(SEVEN, "END")
    assert reasons(refusals) == ["no_target"]
    assert made.ended is False
    made, refusals = board(SEVEN, "CLOSE: later")
    assert reasons(refusals) == ["shape"]
    assert made.closing is None


def test_close_done_is_not_checked_against_open_parts() -> None:
    made, refusals = board(SEVEN, "PASSED: 1", "CLOSE: done")
    assert refusals == []
    assert made.closing == "done"
    assert made.ended is False
    assert len(made.open_parts()) == 6


def test_a_refusal_names_its_line() -> None:
    _, refusals = board(SEVEN, "HERE:9", "ROW: 1,  2")
    assert refusals == [
        Refusal(keyword="HERE", body="9", reason="no_target"),
        Refusal(keyword="ROW", body="1,  2", reason="no_target"),
    ]


@pytest.mark.parametrize("before, line, reason", REFUSED)
def test_a_refusal_changes_nothing(before: tuple[str, ...], line: str, reason: str) -> None:
    made, refusals = board(*before)
    assert refusals == []
    was = held(made)
    [data] = read_reply(line)
    assert made.apply(data) == Refusal(keyword=data.keyword, body=data.body, reason=reason)
    assert held(made) == was


@pytest.mark.parametrize("stage", [(SIX_CELLS,), (TABLE, ROW), SIX_STEPS[:2]])
@pytest.mark.parametrize(
    "line",
    ["HERE: 2", "PASSED: 1", "ADD: one more", "ARROWS: left@2", ROW, SIX_STEPS[2], "MARK: 1"],
)
def test_parts_and_pictures_are_replaced_not_changed(stage: tuple[str, ...], line: str) -> None:
    made, _ = board(SEVEN, "HERE: 1", *stage)
    parts, picture = made.parts, made.picture
    was = [part.model_dump() for part in parts], picture.model_dump()
    [data] = read_reply(line)
    made.apply(data)
    assert ([part.model_dump() for part in parts], picture.model_dump()) == was


def test_text_shows_states_and_picture() -> None:
    made, _ = board(SEVEN, "PASSED: 1", "HERE: 2", SIX_CELLS)
    text = made.text()
    lines = text.splitlines()
    marks = []
    for part in made.parts:
        assert text.count(part.name) == 1
        [line] = [line for line in lines if part.name in line]
        marks.append(line.replace(part.name, "").replace(str(part.n), "").strip())
    assert len(set(marks[:3])) == 3
    assert len(set(marks[2:])) == 1
    assert "1, 3, 4, 6, 8, 11" in text
    [arrows] = [line for line in lines if "right" in line]
    assert "left" in arrows
    assert "%" not in text


def test_text_of_an_array() -> None:
    made, _ = board(SEVEN, "PASSED: 1", "HERE: 2", SIX_CELLS, "MARK: 6")
    assert made.text().splitlines() == [
        "Outline:",
        "  Opposite",
        "    1. which moves (passed)",
        "    2. why none missed (here)",
        "    3. variants",
        "  Same",
        "    4. read and write",
        "    5. window",
        "    6. fast and slow",
        "  Both",
        "    7. the pattern",
        "Array: 1, 3, 4, 6, 8, 11",
        "Arrows: left at 1, right at 6",
        "Marked: cell 6",
    ]


def test_text_of_a_table_a_chain_and_nothing() -> None:
    assert Board().text() == "Outline: none\nStage: empty"
    made, _ = board("OUTLINE: a; b; c", *THREE_ROWS, "MARK: 2")
    assert made.text().splitlines() == [
        "Outline:",
        "    1. a",
        "    2. b",
        "    3. c",
        "Table: step, left, right, sum",
        "  1. 1, 1, 11, 12",
        "  2. 2, 1, 8, 9",
        "  3. 3, 3, 8, 11",
        "Marked: row 2",
    ]
    made, _ = board("STEP: start at both ends", "STEP: add the two", FIVE_CELLS, "STEP: again")
    assert made.text() == "Outline: none\nChain:\n  1. again"
    made, _ = board("STEP: start at both ends", "STEP: add the two", "MARK: 1")
    assert made.text().splitlines() == [
        "Outline: none",
        "Chain:",
        "  1. start at both ends",
        "  2. add the two",
        "Marked: step 1",
    ]


def test_state_fixtures_are_the_boards() -> None:
    fixtures = json.loads(STATES_PATH.read_text())
    assert [state["name"] for state in fixtures] == [
        "open",
        "climbed",
        "chain",
        "closing",
        "limits-array",
        "limits-table",
        "limits-chain",
        "limits-outline",
    ]
    for state in fixtures:
        made, refusals = board(*state["lines"])
        assert refusals == [], state["name"]
        assert [part.model_dump() for part in made.parts] == state["parts"], state["name"]
        assert (made.picture and made.picture.model_dump()) == state["picture"], state["name"]


def test_a_field_outside_plain_ascii_is_refused() -> None:
    for before, line in NOT_PLAIN:
        made, refusals = board(*before)
        assert refusals == []
        was = held(made)
        [data] = read_reply(line)
        assert made.apply(data) == Refusal(keyword=data.keyword, body=data.body, reason="shape")
        assert held(made) == was
    for before, data in NOT_PLAIN_AT_AN_END:
        made, refusals = board(*before)
        assert refusals == []
        was = held(made)
        assert made.apply(data) == Refusal(keyword=data.keyword, body=data.body, reason="shape")
        assert held(made) == was
    two = ArrayPicture(
        kind="array", cells=["2", "7"], arrows=[Arrow(label="left", cell=1)], mark=None
    )
    for line in ("ARRAY: 2, 7 | left@1", "ARRAY:  2 ,  7  | left@1"):
        taken, refusals = board(line)
        assert refusals == []
        assert taken.picture == two
    spaced = Board()
    assert spaced.apply(Data(keyword="ARRAY", body="  2 ,  7  | left@1  ")) is None
    assert spaced.picture == two


def test_page_limits_equal_the_boards() -> None:
    limits = {
        name: value for name, value in vars(board_module).items() if name.endswith(("_MIN", "_MAX"))
    }
    assert len(limits) == 18
    probe = (
        f'import {{ LIMITS }} from "{PAGE_BOARD.as_uri()}"; console.log(JSON.stringify(LIMITS));'
    )
    run = subprocess.run(
        ["node", "--input-type=module", "-e", probe], capture_output=True, text=True, check=True
    )
    assert json.loads(run.stdout) == limits
