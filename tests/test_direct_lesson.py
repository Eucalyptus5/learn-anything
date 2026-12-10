import copy
from itertools import groupby, pairwise

import pytest

import tutor.direct.lesson as lesson_module
from tests.test_direct_board import ROW, SEVEN, SIX_CELLS, TABLE, WIDE_HEADER
from tutor.direct.board import Board, Refusal
from tutor.direct.lesson import (
    CHANGE_LINES,
    LONG_AT_TOKENS,
    PICTURE_LINES,
    Draft,
    Lesson,
    Shown,
    Turn,
)
from tutor.direct.prompt import DIRECT_PROMPT
from tutor.direct.reply import BARE, KEYWORDS, Data, Speech, read_reply, spoken

REQUEST = "Teach me two pointers. I know loops."
ASKED = "The row is sorted and the target is twelve. Which arrow moves when the sum is too small?"
FIRST = f"{SIX_CELLS}\n{ASKED}\n{SEVEN}"
TWO_PASSED = "PASSED: 1 2\nMARK: 2\nWhat changes when both arrows start on the left?"
SIX_PASSED = "PASSED: 1 2 3 4 5 6\nWhat do the two kinds share?"
CLOSE = "So.\nCLOSE: done\nHere is a fresh case. What moves?"
BARE_CLOSE = "CLOSE: done\nHere is a fresh case. What moves?"

NO_OUTLINE = "[room: your first reply gave no outline; give the OUTLINE line now and say nothing]"
NO_QUESTION = "[room: your reply asked nothing; ask your one question now]"
FIVE_OPEN = (
    "[room: these parts are still open: 3 variants; 4 read and write; 5 window;"
    " 6 fast and slow; 7 the pattern; go on with the lesson]"
)
LONG = "[room: this lesson is near its length limit; offer to close]"
CUT_BY_LEARNER = (
    "[room: the learner spoke before your reply finished; only the words above were heard]"
)
CUT_BY_FAULT = (
    "[room: your reply was cut off by a fault; only the words above were heard; go on from there]"
)
NO_WORDS = (
    "[room: a sound stopped your reply but no words were made out; go on from where you stopped]"
)
SILENT = (
    "[room: the learner has been silent since your question; point at where to look in the"
    " problem or the picture, state no answer and no step of it, do not ask the question again"
    " in the same words, then wait]"
)
MINUTES = "[room: about 35 minutes have passed]"
NO_PICTURE = (
    "[room: your opening drew nothing, so none of it was spoken;"
    " draw the problem before you speak of it]"
)
STALE = "[room: the stage has not changed for two replies]"

HEARD = "HERE: 2\nNow the window."
WINDOW = f"{HEARD}\n{ROW}\nWhat next?"
EARLY_CLOSE = "PASSED: 1 2\nCLOSE: done\nLast case. What is it?"
ALL_PASSED = "PASSED: 1 2 3 4 5 6 7\nWhat ties them together?"
STOPPED = "CLOSE: stopped\nYou have parts one and two.\nEND"


def user(content: str) -> dict[str, str]:
    return {"role": "user", "content": content}


def tutor(content: str) -> dict[str, str]:
    return {"role": "assistant", "content": content}


def lesson() -> Lesson:
    made = Lesson(REQUEST)
    made.take(FIRST)
    return made


def answered(reply: str) -> Lesson:
    made = lesson()
    made.hear("the left one")
    made.take(reply)
    made.hear("yes")
    return made


def states(made: Lesson) -> list[str]:
    return [part.state for part in made.board.parts]


def listened() -> Lesson:
    made = lesson()
    made.hear("the left one")
    return made


def read(draft: Draft, reply: str) -> list[Speech | Shown]:
    pieces: list[Speech | Shown] = []
    for at in range(0, len(reply), 5):
        pieces += draft.feed(reply[at : at + 5])
    pieces += draft.close()
    joined: list[Speech | Shown] = []
    for is_speech, run in groupby(pieces, lambda piece: isinstance(piece, Speech)):
        if is_speech:
            joined.append(Speech(text="".join(piece.text for piece in run)))
        else:
            joined.extend(run)
    return joined


def in_order(pieces: list[Speech | Shown]) -> list[str | Data]:
    return [piece.text if isinstance(piece, Speech) else piece.data for piece in pieces]


def test_first_request() -> None:
    assert Lesson(REQUEST).messages() == [
        {"role": "system", "content": DIRECT_PROMPT},
        user(REQUEST),
    ]


def test_turns_alternate() -> None:
    made = lesson()
    made.hear("the right one")
    assert made.messages() == [
        {"role": "system", "content": DIRECT_PROMPT},
        user(REQUEST),
        tutor(FIRST),
        user("the right one"),
    ]


def test_messages_are_new_each_call() -> None:
    made = lesson()
    sent = made.messages()
    sent[1]["content"] = "something else"
    sent.pop()
    assert made.messages() == [
        {"role": "system", "content": DIRECT_PROMPT},
        user(REQUEST),
        tutor(FIRST),
    ]


def test_take_reports_speech_only() -> None:
    turn = Lesson(REQUEST).take(FIRST)
    assert "ARRAY" not in turn.spoken
    assert "OUTLINE" not in turn.spoken
    assert turn.spoken == ASKED
    assert (turn.refusals, turn.followup, turn.over) == ([], None, False)


def test_not_drawn_note() -> None:
    made = Lesson(REQUEST)
    reply = f"ROW: 1, 2\nWhich arrow moves?\n{SEVEN}"
    turn = made.take(reply)
    assert turn.refusals == [Refusal(keyword="ROW", body="1, 2", reason="no_target")]
    assert turn.followup is None
    assert made.messages()[-2:] == [
        tutor(reply),
        user('[room: the line "ROW: 1, 2" was not drawn: no_target]'),
    ]


def test_refused_end_is_noted_as_the_bare_line() -> None:
    made = lesson()
    made.hear("the left one")
    turn = made.take("Which moves next?\nEND")
    assert turn.refusals == [Refusal(keyword="END", body="", reason="no_target")]
    assert not turn.over
    assert made.messages()[-1] == user('[room: the line "END" was not drawn: no_target]')


def test_notes_follow_the_learners_words() -> None:
    made = lesson()
    made.note("x")
    made.hear("yes")
    assert made.messages()[-1] == user("yes\n[room: x]")


def test_a_note_before_the_first_reply_joins_the_request() -> None:
    made = Lesson(REQUEST)
    made.note("x")
    assert made.messages()[1:] == [user(f"{REQUEST}\n[room: x]")]


def test_no_outline_followup() -> None:
    made = Lesson(REQUEST)
    first = "The sum is too small. Which arrow moves?"
    assert made.take(first).followup == "no_outline"
    assert made.messages()[-2:] == [tutor(first), user(NO_OUTLINE)]
    assert made.take("Which arrow moves?").followup is None
    made.hear("the left one")
    assert made.take("Why that one?").followup is None
    assert made.counts == {"no_outline": 1}


def test_no_question_followup() -> None:
    made = lesson()
    made.hear("the left one")
    assert made.take("That is the rule.").followup == "no_question"
    assert made.messages()[-2:] == [tutor("That is the rule."), user(NO_QUESTION)]


def test_a_followup_reply_gets_no_followup() -> None:
    made = lesson()
    made.hear("the left one")
    made.take("That is the rule.")
    assert made.take("It still is.").followup is None
    assert made.messages()[-3:] == [
        tutor("That is the rule."),
        user(NO_QUESTION),
        tutor("It still is."),
    ]


def test_no_question_is_asked_again_after_the_learner_answers() -> None:
    made = lesson()
    made.hear("the left one")
    made.take("That is the rule.")
    made.take("It still is.")
    made.hear("fine")
    assert made.take("And so it goes.").followup == "no_question"
    assert made.counts == {"no_question": 2}


def test_question_mark_before_trailing_data() -> None:
    made = lesson()
    made.hear("the left one")
    assert made.take("Which moves?\nHERE: 2").followup is None
    assert states(made)[:2] == ["left", "here"]


def test_empty_reply_records_no_turn() -> None:
    made = lesson()
    made.hear("yes")
    turn = made.take("")
    assert (turn.spoken, turn.followup) == ("", "no_question")
    assert made.messages()[-2:] == [tutor(FIRST), user(f"yes\n{NO_QUESTION}")]


def test_close_done_with_parts_open_is_refused() -> None:
    made = answered(TWO_PASSED)
    turn = made.take(CLOSE)
    assert turn.followup == "close_refused"
    assert made.board.closing is None
    assert turn.spoken == "So."
    assert made.messages()[-3:] == [user("yes"), tutor("So."), user(FIVE_OPEN)]
    assert made.counts == {"close_refused": 1}


def test_lines_after_a_refused_close_are_not_applied() -> None:
    made = answered(TWO_PASSED)
    turn = made.take("So.\nCLOSE: done\nPASSED: 3\nROW: 1, 2\nEND")
    assert (turn.refusals, turn.followup, turn.over) == ([], "close_refused", False)
    assert states(made)[2] == "left"


def test_data_before_a_refused_close_stays_in_the_record() -> None:
    made = answered(TWO_PASSED)
    turn = made.take("PASSED: 3\nHERE: 4\nCLOSE: done\nHere is a fresh case. What moves?")
    assert (turn.spoken, turn.followup) == ("", "close_refused")
    assert states(made)[2:4] == ["passed", "here"]
    assert made.messages()[-2:] == [
        tutor("PASSED: 3\nHERE: 4"),
        user(
            "[room: these parts are still open: 4 read and write; 5 window;"
            " 6 fast and slow; 7 the pattern; go on with the lesson]"
        ),
    ]


def test_refused_close_is_cut_at_carriage_returns() -> None:
    made = answered(TWO_PASSED)
    turn = made.take("So.\r\nCLOSE: done\r\nHere is a fresh case. What moves?")
    assert turn.followup == "close_refused"
    assert made.messages()[-2] == tutor("So.")


def test_refused_close_is_cut_at_its_own_line() -> None:
    made = answered(TWO_PASSED)
    turn = made.take("CLOSE: stopped\nYou stop here.\nCLOSE: done\nWhat moves?")
    assert (turn.spoken, turn.followup) == ("You stop here.", "close_refused")
    assert made.board.closing == "stopped"
    assert made.messages()[-2] == tutor("CLOSE: stopped\nYou stop here.")


@pytest.mark.parametrize("line", ["CLEAR ", "END "])
def test_a_spoken_line_before_a_refused_close_is_recorded_as_written(line: str) -> None:
    made = answered(TWO_PASSED)
    turn = made.take(f"Which?\r\n{line}\r\nCLOSE: done\r\n")
    assert (turn.spoken, turn.followup, turn.over) == (
        f"Which? {line.strip()}",
        "close_refused",
        False,
    )
    assert made.board.picture is not None
    assert made.messages()[-2] == tutor(f"Which?\r\n{line}")


def test_refused_close_is_cut_where_the_reader_reads_it() -> None:
    made = answered(TWO_PASSED)
    before = "So.\n CLOSE: done\nclose: done\nCLOSE : done\nNot yet CLOSE: done"
    turn = made.take(f"{before}\nCLOSE: done\nWhat moves?")
    assert turn.followup == "close_refused"
    assert turn.spoken == spoken(read_reply(before))
    assert made.messages()[-2] == tutor(before)


def test_second_close_done_is_accepted_and_counted() -> None:
    made = answered(TWO_PASSED)
    made.take(CLOSE)
    turn = made.take(CLOSE)
    assert turn.followup is None
    assert turn.spoken == "So. Here is a fresh case. What moves?"
    assert made.board.closing == "done"
    assert made.counts["close_open"] == 1
    assert made.messages()[-1] == tutor(CLOSE)


def test_a_later_close_done_is_accepted_too() -> None:
    made = answered(TWO_PASSED)
    made.take(CLOSE)
    made.take("Which variant keeps both arrows on one side?")
    made.hear("I would rather wrap up")
    assert made.take(CLOSE).followup is None
    assert made.board.closing == "done"
    assert made.counts == {"close_refused": 1, "close_open": 1}


def test_close_done_in_a_followup_reply_is_accepted_and_counted() -> None:
    made = lesson()
    made.hear("the left one")
    made.take("That is the rule.")
    assert made.take(CLOSE).followup is None
    assert made.board.closing == "done"
    assert made.counts == {"no_question": 1, "close_open": 1}
    assert made.messages()[-1] == tutor(CLOSE)


def test_close_done_with_all_passed() -> None:
    made = answered("PASSED: 1 2 3 4 5 6 7\nWhat ties them together?")
    assert made.take(BARE_CLOSE).followup is None
    assert made.board.closing == "done"
    assert made.counts == {}


def test_passed_before_close_is_accepted() -> None:
    made = answered(SIX_PASSED)
    turn = made.take(f"PASSED: 7\n{BARE_CLOSE}")
    assert turn.followup is None
    assert made.board.closing == "done"
    assert "close_open" not in made.counts


def test_refused_close_with_nothing_before_it_records_no_turn() -> None:
    made = answered(TWO_PASSED)
    turn = made.take(BARE_CLOSE)
    assert (turn.spoken, turn.followup) == ("", "close_refused")
    assert made.messages()[-2:] == [tutor(TWO_PASSED), user(f"yes\n{FIVE_OPEN}")]


def test_no_question_is_not_asked_inside_a_close() -> None:
    made = answered(SIX_PASSED)
    made.take(f"PASSED: 7\n{BARE_CLOSE}")
    made.hear("the right one")
    assert made.take("You had every part.").followup is None


def test_close_stopped_then_end() -> None:
    made = lesson()
    made.hear("I want to stop")
    turn = made.take("CLOSE: stopped\nYou have parts one and two.\nEND")
    assert (turn.spoken, turn.followup, turn.over) == ("You have parts one and two.", None, True)
    assert made.board.closing == "stopped"
    assert made.counts == {}


def test_an_ended_lesson_asks_nothing() -> None:
    made = Lesson(REQUEST)
    turn = made.take("CLOSE: stopped\nGoodbye.\nEND")
    assert (turn.followup, turn.over) == (None, True)
    assert made.messages()[-1] == tutor("CLOSE: stopped\nGoodbye.\nEND")


def test_precedence() -> None:
    made = Lesson(REQUEST)
    assert made.take("That is the rule.").followup == "no_outline"
    assert made.messages()[-1] == user(NO_OUTLINE)
    closing = answered(TWO_PASSED)
    assert closing.take("So.\nCLOSE: done\nThat is the lesson.").followup == "close_refused"
    assert closing.messages()[-1] == user(FIVE_OPEN)


def test_sized_notes_once() -> None:
    assert LONG_AT_TOKENS == 150_000
    made = lesson()
    made.sized(149_999)
    assert made.messages()[-1] == tutor(FIRST)
    made.sized(150_000)
    made.sized(150_000)
    assert made.messages()[-2:] == [tutor(FIRST), user(LONG)]


def test_counts() -> None:
    made = lesson()
    assert made.counts == {}
    made.take("ROW: 1, 2\nThat is the rule.")
    assert made.counts == {"no_target": 1, "no_question": 1}


def test_draft_yields_speech_and_lines_in_order() -> None:
    here, said, row, asked = read(listened().draft(), WINDOW)
    assert here.data == Data(keyword="HERE", body="2")
    assert [part.state for part in here.parts][:3] == ["left", "here", "left"]
    assert said == Speech(text="Now the window. ")
    assert row.data == Data(keyword="ROW", body="1, 1, 11, 12")
    assert asked == Speech(text="What next?")


def test_draft_leaves_the_lesson_alone() -> None:
    made = listened()
    board, sent = made.board.text(), made.messages()
    passed, table = read(made.draft(), f"PASSED: 1 2\n{TABLE}")
    assert [part.state for part in passed.parts][:3] == ["passed", "passed", "left"]
    assert passed.picture == made.board.picture
    assert table.picture.kind == "table"
    assert (made.board.text(), made.messages()) == (board, sent)


@pytest.mark.parametrize(
    ("held", "lines"),
    [
        (f"{SIX_CELLS}\nWhich arrow moves next?", ["ADD: the proof", "MARK: 2", "ARROWS: mid@3"]),
        (
            f"{TABLE}\n{ROW}\nWhat does the row say?",
            ["ADD: the proof", "MARK: 1", "ROW: 2, 1, 8, 9"],
        ),
        ("STEP: move one\nWhat comes after it?", ["ADD: the proof", "MARK: 1", "STEP: move two"]),
    ],
    ids=["array", "table", "chain"],
)
def test_draft_onto_a_held_picture_leaves_the_lesson_alone(held: str, lines: list[str]) -> None:
    made = listened()
    made.take(held)
    made.hear("go on")
    kept = copy.deepcopy((made.board.parts, made.board.picture))
    board, sent = made.board.text(), made.messages()
    shown = read(made.draft(), "\n".join(lines))
    assert (made.board.text(), made.messages()) == (board, sent)
    assert (made.board.parts, made.board.picture) == kept
    assert [f"{piece.data.keyword}: {piece.data.body}" for piece in shown] == lines
    seen = [kept, *((piece.parts, piece.picture) for piece in shown)]
    assert all(before != after for before, after in pairwise(seen))


def test_draft_shows_a_refused_line_unchanged() -> None:
    made = listened()
    here, row = read(made.draft(), f"HERE: 2\n{ROW}")
    assert row.data == Data(keyword="ROW", body="1, 1, 11, 12")
    assert row.picture == here.picture == made.board.picture
    assert row.picture.kind == "array"
    assert row.parts == here.parts


def test_a_shown_scene_line_carries_the_scene() -> None:
    made = listened()
    board = Board()
    board.apply(Data(keyword="GRAPH", body="A-B"))
    (graph,) = read(made.draft(), "GRAPH: A-B")
    assert graph.scene == board.scene
    assert graph.scene.scene_id == "direct-1"
    assert graph.picture is None
    assert made.board.scene is None and made.board.picture.kind == "array"


def test_a_shown_flat_line_carries_no_scene() -> None:
    made = listened()
    made.take("GRAPH: A-B\nWhich node comes first?")
    made.hear("A")
    here, visit, table = read(made.draft(), f"HERE: 2\nVISIT: A\n{TABLE}")
    assert here.scene is made.board.scene
    assert [change.item for change in visit.scene.steps] == ["A"]
    assert (table.scene, table.picture.kind) == (None, "table")


def test_a_faulted_line_drops_the_scene_and_is_noted() -> None:
    made = listened()
    reply = "GRAPH: A-B\nWhich node comes first?"
    made.take(reply)
    made.faulted(Data(keyword="GRAPH", body="A-B"), "direct-1")
    assert made.board.scene is None and made.board.picture is None
    assert made.messages()[-2:] == [
        tutor(reply),
        user('[room: the line "GRAPH: A-B" was not drawn: fault]'),
    ]
    assert made.counts == {"fault": 1}
    made.faulted(Data(keyword="POP", body=""), "direct-1")
    assert made.messages()[-1]["content"].endswith('[room: the line "POP" was not drawn: fault]')


def test_a_faulted_line_leaves_a_scene_started_after_it() -> None:
    made = listened()
    made.take("GRAPH: A-B\nVISIT: A\nGRAPH: A-C\nVISIT: A\nWhich node comes first?")
    visit = Data(keyword="VISIT", body="A")
    made.faulted(Data(keyword="GRAPH", body="A-B"), "direct-1")
    made.faulted(visit, "direct-1")
    assert made.board.scene.scene_id == "direct-2"
    assert made.counts == {"fault": 2}
    made.faulted(visit, "direct-2")
    assert made.board.scene is None


def test_faulted_drops_the_named_scene_only() -> None:
    made = listened()
    made.take("GRAPH: A-B\nSTACK: X, Y\nGRAPH: A-C\nSTACK: X, Y\nWhich item is on top?")
    stack = Data(keyword="STACK", body="X, Y")
    note = '[room: the line "STACK: X, Y" was not drawn: fault]'
    made.faulted(stack, "direct-1")
    assert made.board.scene.scene_id == "direct-2"
    assert made.messages()[-1] == user(note)
    made.faulted(stack, "direct-2")
    assert made.board.scene is None
    assert made.messages()[-1] == user(f"{note}\n{note}")
    assert made.counts == {"fault": 2}


def test_draft_stops_at_a_close_the_lesson_would_refuse() -> None:
    passed, close = Data(keyword="PASSED", body="1 2"), Data(keyword="CLOSE", body="done")
    whole = [passed, close, "Last case. What is it?"]
    made = listened()
    draft = made.draft()
    assert in_order(read(draft, EARLY_CLOSE)) == [passed]
    assert draft.refused
    assert draft.feed("\nWhich arrow moves?\n") + draft.close() == []

    done = answered(ALL_PASSED).draft()
    assert in_order(read(done, EARLY_CLOSE)) == whole
    assert not done.refused

    asked = listened()
    assert asked.take("That is the rule.").followup == "no_question"
    followup = asked.draft()
    assert in_order(read(followup, EARLY_CLOSE)) == whole
    assert not followup.refused

    assert made.take(EARLY_CLOSE).followup == "close_refused"
    made.take("Which variant keeps both arrows on one side?")
    made.hear("I would rather wrap up")
    later = made.draft()
    assert in_order(read(later, EARLY_CLOSE)) == whole
    assert not later.refused


def test_draft_agrees_with_take() -> None:
    replies = [
        FIRST,
        "Which arrow moves next?",
        f"{TABLE}\n{ROW}\nMARK: 1\nWhat does the row say?",
        "ARROWS: mid@3\nWhere would it sit?",
        EARLY_CLOSE,
        STOPPED,
    ]
    made = Lesson(REQUEST)
    turns = []
    for reply in replies:
        draft = made.draft()
        shown = [piece for piece in read(draft, reply) if isinstance(piece, Shown)]
        last = shown[-1] if shown else made.board
        turn = made.take(reply)
        assert (last.parts, last.picture) == (made.board.parts, made.board.picture)
        assert draft.refused == (turn.followup == "close_refused")
        turns.append((len(turn.refusals), turn.followup, turn.over))
        made.hear("go on")
    assert turns == [
        (0, None, False),
        (0, None, False),
        (0, None, False),
        (1, None, False),
        (0, "close_refused", False),
        (0, None, True),
    ]


def test_rows_after_a_refused_table_wait_for_the_next_reply() -> None:
    made = listened()
    made.take(f"{TABLE}\n{ROW}\nWhat does the row say?")
    made.hear("the sum")
    wide, row = read(made.draft(), f"{WIDE_HEADER}\n{ROW}")
    assert (wide.refused, row.refused) == ("limit", "no_target")
    assert row.picture == made.board.picture
    turn = made.take(f"{WIDE_HEADER}\n{ROW}\nWhat changed?")
    assert [refusal.reason for refusal in turn.refusals] == ["limit", "no_target"]
    assert made.board.picture.rows == [["1", "1", "11", "12"]]
    made.hear("nothing")
    [shown] = read(made.draft(), ROW)
    assert shown.refused is None
    assert made.take(f"{ROW}\nAnd now?").refusals == []
    assert made.board.picture.rows == [["1", "1", "11", "12"]] * 2


def test_a_cut_reply_ends_the_wait_too() -> None:
    made = listened()
    made.take(f"{TABLE}\n{ROW}\nWhat does the row say?")
    made.hear("the sum")
    made.cut(f"{WIDE_HEADER}\nSo the", "learner")
    assert made.take(f"{ROW}\nAnd now?").refusals == []


def test_cut_records_what_was_heard() -> None:
    made = listened()
    turn = made.cut(HEARD, "learner")
    assert turn == Turn(spoken="Now the window.", refusals=[], followup=None, over=False)
    assert states(made)[:3] == ["left", "here", "left"]
    assert made.messages()[-3:] == [user("the left one"), tutor(HEARD), user(CUT_BY_LEARNER)]
    assert made.counts == {"cut_learner": 1}


def test_cut_by_fault_carries_its_note() -> None:
    made = listened()
    turn = made.cut(HEARD, "fault")
    assert (turn.followup, turn.over) == (None, False)
    assert states(made)[:3] == ["left", "here", "left"]
    assert made.messages()[-3:] == [user("the left one"), tutor(HEARD), user(CUT_BY_FAULT)]
    assert made.counts == {"cut_fault": 1}


def test_cut_asks_nothing() -> None:
    made = listened()
    assert made.cut("So the left arrow moves.", "learner").followup is None
    assert made.messages()[-1] == user(CUT_BY_LEARNER)
    made.hear("and then")
    closing = "Good.\nCLOSE: done\nOne last"
    turn = made.cut(closing, "learner")
    assert (turn.followup, turn.over) == (None, False)
    assert made.board.closing == "done"
    assert made.messages()[-2:] == [tutor(closing), user(CUT_BY_LEARNER)]
    made.hear("wait")
    assert made.take(CLOSE).followup == "close_refused"
    assert made.counts == {"cut_learner": 2, "close_open": 1, "close_refused": 1}


def test_cut_with_nothing_heard_records_no_turn() -> None:
    made = listened()
    turn = made.cut("", "learner")
    assert (turn.spoken, turn.followup) == ("", None)
    assert made.messages()[-2:] == [tutor(FIRST), user(f"the left one\n{CUT_BY_LEARNER}")]
    made.hear("wait")
    assert made.messages()[-2:] == [tutor(FIRST), user(f"the left one\nwait\n{CUT_BY_LEARNER}")]


def test_a_cut_first_reply_still_owes_its_outline() -> None:
    made = Lesson(REQUEST)
    assert made.cut("Here is a sorted row.", "learner").followup is None
    made.hear("go on")
    assert made.take("Which arrow moves?").followup == "no_outline"
    landed = Lesson(REQUEST)
    landed.cut(f"{SEVEN}\nHere is a sorted row.", "learner")
    landed.hear("go on")
    assert landed.take("Which arrow moves?").followup is None


def test_a_cut_followup_leaves_the_next_reply_checked() -> None:
    made = listened()
    assert made.take("That is the rule.").followup == "no_question"
    made.cut("So the left arrow moves.", "learner")
    made.hear("the left one, yes")
    turn = made.take("Exactly.\nCLOSE: done\nEND")
    assert (turn.followup, turn.over) == ("close_refused", False)
    hinted = lesson()
    hinted.silent()
    hinted.cut("Try the smallest", "learner")
    hinted.hear("which pair?")
    assert hinted.take("The one at the two ends.").followup == "no_question"


def test_a_hint_needs_no_question() -> None:
    made = lesson()
    made.silent()
    assert made.messages()[-2:] == [tutor(FIRST), user(SILENT)]
    assert made.take("Try the smallest pair first.").followup is None
    made.hear("the left one")
    assert made.take("That is the rule.").followup == "no_question"


def test_the_silence_note_names_no_hint() -> None:
    note = lesson_module.SILENT.lower()
    assert "hint" not in note
    for part in (
        "point at where to look",
        "state no answer and no step of it",
        "do not ask the question again in the same words",
    ):
        assert part in note, part


def test_a_hint_is_counted() -> None:
    made = lesson()
    made.silent()
    assert made.counts == {"hint": 1}
    made.withdraw()
    assert made.counts == {"hint": 1}


def test_a_withdrawn_outline_followup_is_owed_again() -> None:
    made = Lesson(REQUEST)
    first = "The sum is too small. Which arrow moves?"
    assert made.take(first).followup == "no_outline"
    made.withdraw()
    made.hear("I think the two ends")
    assert made.messages()[-2:] == [tutor(first), user("I think the two ends")]
    assert made.take("Why those two?").followup == "no_outline"


def test_a_withdrawn_followup_keeps_other_notes() -> None:
    made = listened()
    assert made.take("ROW: 1, 2\nThat is the rule.").followup == "no_question"
    made.withdraw()
    not_drawn = '[room: the line "ROW: 1, 2" was not drawn: no_target]'
    assert made.messages()[-1] == user(not_drawn)
    made.hear("why?")
    assert made.messages()[-1] == user(f"why?\n{not_drawn}")
    assert made.take("And so it goes.").followup == "no_question"


def test_a_withdrawn_hint_is_not_a_hint() -> None:
    made = lesson()
    made.silent()
    made.withdraw()
    made.hear("wait")
    assert made.messages()[-2:] == [tutor(FIRST), user("wait")]
    assert made.take("That is the rule.").followup == "no_question"


def test_a_withdrawn_close_refusal_keeps_its_note() -> None:
    made = listened()
    early = "Good.\nPASSED: 1 2\nCLOSE: done\nOne last case."
    assert made.take(early).followup == "close_refused"
    made.withdraw()
    made.hear("wait, why?")
    assert made.messages()[-1] == user(f"wait, why?\n{FIVE_OPEN}")
    assert made.take("MARK: 2\nThat is the rule.").followup == "no_question"
    made.take("Which variant keeps both arrows on one side?")
    made.hear("I would rather wrap up")
    assert made.take(CLOSE).followup is None
    assert made.counts == {"close_refused": 1, "no_question": 1, "close_open": 1}


@pytest.mark.parametrize(
    ("text", "sent"),
    [
        (lesson_module.CUT_BY_LEARNER, CUT_BY_LEARNER),
        (lesson_module.CUT_BY_FAULT, CUT_BY_FAULT),
        (lesson_module.NO_WORDS, NO_WORDS),
        (lesson_module.SILENT, SILENT),
        (lesson_module.MINUTES, MINUTES),
        (lesson_module.NO_PICTURE, NO_PICTURE),
        (lesson_module.STALE, STALE),
    ],
)
def test_new_notes_are_plain(text: str, sent: str) -> None:
    assert text.isascii()
    assert text.splitlines() == [text]
    made = lesson()
    made.note(text)
    assert made.messages()[-1] == user(sent)


def test_an_opening_that_speaks_first_is_undrawn() -> None:
    draft = Lesson(REQUEST).draft()
    assert not draft.undrawn_opening
    assert draft.feed("Here is a graph.") == []
    assert draft.undrawn_opening
    assert draft.feed("\nGRAPH: A-B\nWhich node comes first?") + draft.close() == []
    assert draft.undrawn_opening


@pytest.mark.parametrize("line", ["GRAPH: A-B", "TABLE: a, b"])
def test_an_opening_that_draws_first_is_drawn(line: str) -> None:
    draft = Lesson(REQUEST).draft()
    drawn, asked = read(draft, f"{line}\nWhat do you see?")
    assert f"{drawn.data.keyword}: {drawn.data.body}" == line
    assert asked == Speech(text="What do you see?")
    assert not draft.undrawn_opening


def test_an_outline_is_not_a_picture() -> None:
    draft = Lesson(REQUEST).draft()
    (outline,) = read(draft, f"{SEVEN}\nWhich arrow moves?")
    assert outline.data.keyword == "OUTLINE" and len(outline.parts) == 7
    assert draft.undrawn_opening


def test_a_refused_picture_line_is_not_a_picture() -> None:
    draft = Lesson(REQUEST).draft()
    (graph,) = read(draft, "GRAPH: A-A\nWhich node comes first?")
    assert (graph.data.keyword, graph.scene) == ("GRAPH", None)
    assert draft.undrawn_opening


def test_only_the_first_reply_is_held_to_it() -> None:
    second = listened().draft()
    assert in_order(read(second, "Right. Why is no pair missed?")) == [
        "Right. Why is no pair missed?"
    ]
    assert not second.undrawn_opening
    cut = Lesson(REQUEST)
    cut.cut(f"{SIX_CELLS}\nThe row is sorted.", "learner")
    cut.hear("go on")
    after = cut.draft()
    read(after, "Which arrow moves?")
    assert not after.undrawn_opening


def test_unspoken_leaves_the_turn_open() -> None:
    made = Lesson(REQUEST)
    made.unspoken()
    assert made.messages() == [
        {"role": "system", "content": DIRECT_PROMPT},
        user(f"{REQUEST}\n{NO_PICTURE}"),
    ]
    assert made.counts == {"opening_recalled": 1}


def test_the_second_opening_is_spoken_as_it_is() -> None:
    spoken_first = f"{ASKED}\n{SEVEN}"
    made = Lesson(REQUEST)
    made.unspoken()
    draft = made.draft()
    assert in_order(read(draft, spoken_first))[0] == f"{ASKED} "
    assert not draft.undrawn_opening
    assert made.take(spoken_first).followup is None
    assert made.messages()[1:] == [user(f"{REQUEST}\n{NO_PICTURE}"), tutor(spoken_first)]
    assert made.counts == {"opening_recalled": 1, "opening_undrawn": 1}
    drawn = Lesson(REQUEST)
    drawn.unspoken()
    drawn.take(FIRST)
    assert drawn.counts == {"opening_recalled": 1}


def test_two_unchanged_replies_note_the_stale_stage() -> None:
    made = listened()
    made.take("Right. Why is no pair missed?")
    assert made.messages()[-1] == tutor("Right. Why is no pair missed?")
    made.hear("the row is sorted")
    made.take("Yes. What does the right arrow do?")
    assert made.messages()[-1] == user(STALE)
    assert made.counts == {"stale": 1}


@pytest.mark.parametrize("line", ["MARK: 2", "CLEAR"])
def test_a_mark_or_clear_is_a_change(line: str) -> None:
    made = listened()
    made.take("Right. Why is no pair missed?")
    made.hear("the row is sorted")
    made.take(f"{line}\nYes. What does the right arrow do?")
    made.hear("it moves left")
    made.take("When does it move?")
    assert made.messages()[-1] == tutor("When does it move?")
    assert made.counts == {}


def test_outline_lines_are_not_a_change() -> None:
    made = listened()
    made.take("HERE: 2\nRight. Why is no pair missed?")
    made.hear("the row is sorted")
    made.take("PASSED: 2\nADD: the proof\nYes. What does the right arrow do?")
    assert made.messages()[-1] == user(STALE)
    assert made.counts == {"stale": 1}


def test_a_refused_line_is_not_a_change() -> None:
    made = listened()
    made.take("Right. Why is no pair missed?")
    made.hear("the row is sorted")
    made.take(f"{ROW}\nYes. What does the right arrow do?")
    assert made.counts == {"no_target": 1, "stale": 1}


def test_silence_replies_and_followups_do_not_count() -> None:
    made = listened()
    assert made.take("That is the rule.").followup == "no_question"
    made.take("Why does it hold?")
    made.silent()
    made.take("Look at which end holds the small numbers.")
    made.hear("the left end")
    made.take("Right. Which arrow moves next?")
    assert "stale" not in made.counts
    made.silent()
    made.take("Try the smallest pair first.")
    made.hear("one and eleven")
    made.take("Yes. Is their sum too small?")
    assert made.counts == {"no_question": 1, "hint": 2}
    assert made.messages()[-1] == tutor("Yes. Is their sum too small?")
    made.hear("yes")
    made.take("So which arrow moves?")
    assert made.messages()[-1] == user(STALE)
    assert made.counts == {"no_question": 1, "hint": 2, "stale": 1}


def test_a_cut_reply_starts_the_count_again() -> None:
    made = listened()
    made.take("Right. Why is no pair missed?")
    made.hear("the row is")
    made.cut("MARK: 2\nLook at", "learner")
    made.hear("sorted")
    made.take("Yes. What does the right arrow do?")
    assert made.counts == {"cut_learner": 1}


def test_the_count_starts_again_after_the_note() -> None:
    made = listened()
    made.take("Right. Why is no pair missed?")
    made.hear("the row is sorted")
    made.take("Yes. What does the right arrow do?")
    made.hear("it moves left")
    made.take("When does it move?")
    assert made.messages()[-1] == tutor("When does it move?")
    assert made.counts == {"stale": 1}
    made.hear("when the sum is too big")
    made.take("And the left one?")
    assert made.messages()[-1] == user(STALE)
    assert made.counts == {"stale": 2}


def test_nothing_is_noted_in_the_close() -> None:
    made = answered(ALL_PASSED)
    assert made.take(BARE_CLOSE).followup is None
    made.hear("the right one")
    made.take("Not quite. Which end holds the big numbers?")
    made.hear("the right end")
    made.take("So which arrow moves?")
    assert made.messages()[-1] == tutor("So which arrow moves?")
    assert made.counts == {}


def test_every_keyword_is_a_picture_a_change_or_neither_by_name() -> None:
    pictures = {"ARRAY", "TABLE", "ROW", "STEP", "GRAPH", "QUEUE", "STACK"}
    changes = {"ARROWS", "MARK", "CLEAR", "VISIT", "ENQUEUE", "DEQUEUE", "PUSH", "POP"}
    draws_nothing = {"OUTLINE", "HERE", "PASSED", "ADD", "CLOSE", "END"}
    assert PICTURE_LINES == pictures
    assert CHANGE_LINES == pictures | changes
    assert len(KEYWORDS + BARE) == len(pictures) + len(changes) + len(draws_nothing)
    assert set(KEYWORDS + BARE) == pictures | changes | draws_nothing
