import re

import pytest

from tutor.direct import board as limits
from tutor.direct import scene
from tutor.direct.board import PLACEHOLDERS, Board
from tutor.direct.prompt import (
    DIRECT_PROMPT,
    DIRECT_REFERENCE,
    DIRECT_RULES,
    REFERENCE_BUDGET,
    RULES_BUDGET,
)
from tutor.direct.reply import BARE, KEYWORDS, Data, read_reply, spoken

SENTENCES = re.split(r"(?<=[.?!])\s+", DIRECT_PROMPT)
FLAT = " ".join(DIRECT_PROMPT.split())
RULES = " ".join(DIRECT_RULES.split())
REFERENCE = " ".join(DIRECT_REFERENCE.split())
EXAMPLES = [piece for piece in read_reply(DIRECT_PROMPT) if isinstance(piece, Data)]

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
SCENE_LIMITS = {
    "graph": (scene.GRAPH_NODES_MAX, scene.GRAPH_LINKS_MAX),
    "stack": (scene.ROW_ITEMS_MAX, scene.STACK_BELOW_GRAPH_MAX),
    "name": (scene.NAME_CHARS_MAX,),
}


def test_the_rules_fit_their_budget() -> None:
    assert RULES_BUDGET == 1050
    assert len(DIRECT_RULES.split()) <= RULES_BUDGET


def test_the_reference_fits_its_budget() -> None:
    assert REFERENCE_BUDGET == 450
    assert len(DIRECT_REFERENCE.split()) <= REFERENCE_BUDGET


def test_the_prompt_is_rules_then_reference() -> None:
    assert DIRECT_RULES == DIRECT_RULES.strip()
    assert DIRECT_REFERENCE == DIRECT_REFERENCE.strip()
    assert DIRECT_PROMPT == f"{DIRECT_RULES}\n\n{DIRECT_REFERENCE}"


def test_ascii() -> None:
    assert DIRECT_PROMPT.isascii()


@pytest.mark.parametrize("keyword", KEYWORDS + BARE)
def test_names_every_keyword(keyword: str) -> None:
    assert re.search(rf"\b{keyword}\b", DIRECT_PROMPT)


@pytest.mark.parametrize("keyword", KEYWORDS + BARE)
def test_every_keyword_has_a_reference_line(keyword: str) -> None:
    end = "$" if keyword in BARE else ": "
    assert re.search(rf"^{keyword}{end}", DIRECT_REFERENCE, re.MULTILINE)


def test_reference_examples_hold_only_placeholders() -> None:
    fields = {field for line in EXAMPLES for field in re.findall(r"\w+", line.body)}
    words = {field for field in fields if not field.isdigit()}
    assert words
    assert words <= PLACEHOLDERS | {"empty", "none", "done", "stopped"}
    said = spoken(read_reply(DIRECT_PROMPT))
    assert [word for word in PLACEHOLDERS if word in said] == []


def test_every_example_line_is_refused_or_harmless() -> None:
    bodied = [line for line in EXAMPLES if line.body]
    assert {line.keyword for line in bodied} == set(KEYWORDS)
    for line in bodied:
        match line.keyword:
            case "HERE" | "PASSED" | "MARK":
                harmless = all(field.isdigit() for field in line.body.split())
            case "CLOSE":
                harmless = line.body in ("done", "stopped")
            case "QUEUE" | "STACK":
                harmless = line.body == "empty"
            case _:
                harmless = False
        refusal = Board().apply(line)
        assert harmless or (refusal is not None and refusal.reason == "placeholder"), line


@pytest.mark.parametrize("subject", ["loan", "interest", "repayment", "doubling", "2, 7, 11"])
def test_no_example_names_a_subject(subject: str) -> None:
    assert subject not in DIRECT_PROMPT.lower()


@pytest.mark.parametrize(("kind", "numbers"), LIMITS.items())
def test_names_every_limit(kind: str, numbers: tuple[int, ...]) -> None:
    assert any(
        kind in sentence.lower()
        and set(numbers) <= {int(number) for number in re.findall(r"\b\d+\b", sentence)}
        for sentence in SENTENCES
    )


@pytest.mark.parametrize(("kind", "numbers"), SCENE_LIMITS.items())
def test_the_reference_states_the_scene_limits(kind: str, numbers: tuple[int, ...]) -> None:
    assert any(
        kind in sentence.lower()
        and set(numbers) <= {int(number) for number in re.findall(r"\b\d+\b", sentence)}
        for sentence in re.split(r"(?<=[.?!])\s+", DIRECT_REFERENCE)
    )
    assert f"{scene.NAME_CHARS_MAX} letter" in REFERENCE


def test_the_prompt_never_writes_hint_as_a_label() -> None:
    assert "hint:" not in DIRECT_PROMPT.lower()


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


def test_a_fact_is_told_and_what_follows_is_asked() -> None:
    assert "What the learner cannot work out, tell plainly in one sentence, never ask back" in RULES
    assert "then ask what it leads to on the running problem" in RULES
    assert "What they can reason out, ask before telling, giving only the situation;" in RULES
    assert RULES.index("cannot work out, tell plainly") < RULES.index("On a miss")


def test_a_wrong_guess_is_a_miss_and_brings_no_telling() -> None:
    assert "teach a wrong guess" not in RULES
    assert "giving only the situation; a wrong guess is a miss." in RULES
    assert RULES.count("wrong guess") == 1
    assert RULES.index("a wrong guess is a miss") < RULES.index("On a miss, withhold")


def test_a_question_carries_no_answer() -> None:
    assert "Never ask what your own words in that reply answer" in RULES
    assert "in the premise, the choices or the sentence before" in RULES
    assert "by repetition or one obvious step" in RULES
    assert "named by topic, not by finding" in FLAT


def test_a_miss_withholds_the_answer_and_the_fix() -> None:
    assert "On a miss, withhold the answer and the fix;" in FLAT
    assert "a narrower question that lets the learner find the contradiction" in FLAT
    assert FLAT.index("withhold the answer and the fix") < FLAT.index(
        "After two misses on one point"
    )


def test_a_miss_names_the_fault_and_a_missing_fact_is_supplied() -> None:
    assert "name what is wrong and ask a narrower question" in RULES
    assert "the part of their answer to test" in RULES
    assert "supply a missing fact they could not work out, the question standing" in RULES


def test_lost_is_a_plain_statement_of_not_knowing() -> None:
    assert "Lost is any plain statement of not knowing" in RULES
    assert "a hedged correct answer is not, nor a request for a clearer question" in RULES
    assert "more plainly, adding no fact" in RULES
    assert "A wrong belief restated is a second miss." in RULES


def test_silence_gets_a_pointer_and_no_answer() -> None:
    assert "silence, point at where to look in the problem or picture" in RULES
    assert "no label, no answer or step of it" in RULES
    assert "in the same words" in RULES


def test_the_prompt_says_when_to_draw() -> None:
    assert "The opening draws the problem it states" in FLAT
    assert "its picture lines before its first sentence" in FLAT
    assert "walks through more than one value, position or move" in FLAT
    assert "each line just before the sentence that leans on it" in FLAT
    assert "Where no kind fits, use the nearest" in FLAT
    assert "A picture shows the state the question is about, never its answer." in FLAT


def test_a_walk_gets_a_line_for_every_step_it_speaks() -> None:
    assert (
        "walks through more than one value, position or move writes a line for every step it "
        "speaks, never the start alone, each line just before the sentence that leans on it"
        in REFERENCE
    )


def test_a_graph_walk_visits_every_node_and_shows_every_queue_or_stack_change() -> None:
    assert (
        "every node the speech visits gets its VISIT line, every queue or stack change its own."
        in REFERENCE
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
    assert "The last reply ends on a statement, then END on its own line" in FLAT


def test_a_wrong_account_is_explained_and_checked_once() -> None:
    assert "what it got wrong or called unsure is explained" in RULES
    assert "most central point checked once from a different side" in RULES
    assert RULES.index("fill in only what their account left out") < RULES.index(
        "checked once from a different side"
    )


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


def test_the_reference_says_a_graph_is_two_way_and_a_row_sits_beneath_it() -> None:
    assert "two-way" in REFERENCE
    assert "beneath the graph on stage" in REFERENCE
    assert "QUEUE: empty" in REFERENCE


def test_the_reference_says_commas_separate_the_entries_of_a_graph() -> None:
    meaning = re.search(r"^GRAPH: .*\n +(.*)$", DIRECT_REFERENCE, re.MULTILINE)
    assert meaning is not None
    assert "comma" in meaning[1]


def test_the_reference_says_a_stack_can_start_empty() -> None:
    assert "STACK: empty" in REFERENCE
