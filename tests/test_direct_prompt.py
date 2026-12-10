import re

import pytest

from tutor.direct import board as limits
from tutor.direct.board import Board
from tutor.direct.prompt import DIRECT_PROMPT, WORD_BUDGET
from tutor.direct.reply import BARE, KEYWORDS, Data, read_reply

SCENE_LINES = ("GRAPH", "QUEUE", "STACK", "VISIT", "ENQUEUE", "PUSH", "DEQUEUE", "POP")
TAUGHT = tuple(keyword for keyword in KEYWORDS + BARE if keyword not in SCENE_LINES)
SENTENCES = re.split(r"(?<=[.?!])\s+", DIRECT_PROMPT)
FLAT = " ".join(DIRECT_PROMPT.split())

LIMITS = {
    "outline": (
        limits.OUTLINE_PARTS_MIN,
        limits.OUTLINE_PARTS_FIRST_MAX,
        limits.OUTLINE_PARTS_MAX,
        limits.OUTLINE_GROUPS_MAX,
        limits.OUTLINE_PART_NAME_CHARS_MAX,
        limits.OUTLINE_GROUP_NAME_CHARS_MAX,
    ),
    "array": (
        limits.ARRAY_CELLS_MIN,
        limits.ARRAY_CELLS_MAX,
        limits.ARRAY_CELL_CHARS_MAX,
        limits.ARRAY_ARROWS_MAX,
        limits.ARRAY_ARROW_LABEL_CHARS_MAX,
    ),
    "table": (
        limits.TABLE_COLUMNS_MIN,
        limits.TABLE_COLUMNS_MAX,
        limits.TABLE_HEADER_CELL_CHARS_MAX,
        limits.TABLE_ROW_CELL_CHARS_MAX,
        limits.TABLE_ROWS_MAX,
    ),
    "chain": (limits.CHAIN_STEPS_MAX, limits.CHAIN_STEP_CHARS_MAX),
}


def test_inside_the_word_budget() -> None:
    assert WORD_BUDGET == 1200
    assert len(DIRECT_PROMPT.split()) <= WORD_BUDGET


def test_ascii() -> None:
    assert DIRECT_PROMPT.isascii()


@pytest.mark.parametrize("keyword", TAUGHT)
def test_names_every_keyword(keyword: str) -> None:
    assert re.search(rf"\b{keyword}\b", DIRECT_PROMPT)


@pytest.mark.parametrize("keyword", SCENE_LINES)
def test_names_no_line_the_page_cannot_draw(keyword: str) -> None:
    assert keyword in KEYWORDS + BARE
    assert not re.search(rf"\b{keyword}\b", DIRECT_PROMPT)


@pytest.mark.parametrize(("kind", "numbers"), LIMITS.items())
def test_names_every_limit(kind: str, numbers: tuple[int, ...]) -> None:
    assert any(
        kind in sentence.lower()
        and set(numbers) <= {int(number) for number in re.findall(r"\b\d+\b", sentence)}
        for sentence in SENTENCES
    )


@pytest.mark.parametrize(
    "phrase",
    [
        "That holds",
        "Someone says",
        "Not quite",
        "Great",
        "Good question",
        "Diagnostic",
        "as you can see",
    ],
)
def test_no_stock_phrase(phrase: str) -> None:
    assert phrase.lower() not in DIRECT_PROMPT.lower()


def test_names_the_room() -> None:
    assert "[room:" in DIRECT_PROMPT


def test_no_story_no_score() -> None:
    assert "story" in DIRECT_PROMPT
    assert "score" in DIRECT_PROMPT


def test_every_example_line_is_drawn() -> None:
    lines = [piece for piece in read_reply(DIRECT_PROMPT) if isinstance(piece, Data)]
    board = Board()
    assert [board.apply(line) for line in lines] == [None] * len(lines)
    assert sorted(line.keyword for line in lines) == sorted(TAUGHT)


def test_a_question_carries_no_answer() -> None:
    assert "asks only for what the reply has not stated" in FLAT
    assert "in its premise, its choices or the sentence before" in FLAT
    assert "never a given step's result; a picture never shows the answer" in FLAT
    assert "named by topic, not by finding" in FLAT


def test_a_miss_withholds_the_answer_and_the_fix() -> None:
    assert "On a miss, withhold the answer and the fix;" in FLAT
    assert "a narrower question that lets the learner find the contradiction" in FLAT
    assert FLAT.index("withhold the answer and the fix") < FLAT.index(
        "After two misses on one point"
    )


def test_first_reply_speaks_only_the_problem() -> None:
    assert "Your first reply speaks only the real problem with real values" in FLAT
    assert (
        "only for a request too broad for one sitting, like a whole discipline, the branch it covers"
        in FLAT
    )
    assert "Ask one question at a time, on one thing, never two joined together" in FLAT
    assert "Silently use what the request said about the learner." in FLAT
    assert "before the second reply's question, that they can ask to be told directly" in FLAT


def test_no_verdict_word_and_the_fill_in_ends_the_lesson() -> None:
    assert "a verdict or quality word with nothing specific behind it" in FLAT
    assert "fill in only what their account left out, part by part" in FLAT
    assert "With every part passed, close in three steps" in FLAT
    assert "ending that reply on a statement, then END on its own line" in FLAT


def test_the_close_case_reaches_past_any_one_answer() -> None:
    assert (
        "one fresh-case question for the lesson, drawing on the parts taught, "
        "beyond any one earlier answer" in FLAT
    )


def test_a_correct_reason_is_not_asked_again() -> None:
    assert "a correct reason, even hedged, is accepted in the learner's own words" in FLAT
    assert "never asked for again until the close" in FLAT
    assert "you mark it passed; code only records it" in FLAT


def test_examples_keep_the_numbering_the_chain_start_and_the_table_row() -> None:
    assert "numbered from 1 by code" in FLAT
    assert "Adds a table row." in FLAT
    assert "starting one if none is on stage" in FLAT
