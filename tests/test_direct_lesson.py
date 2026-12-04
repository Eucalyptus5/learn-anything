import pytest

from tests.test_direct_board import SEVEN, SIX_CELLS
from tutor.direct.board import Refusal
from tutor.direct.lesson import LONG_AT_TOKENS, Lesson
from tutor.direct.prompt import DIRECT_PROMPT
from tutor.direct.reply import read_reply, spoken

REQUEST = "Teach me two pointers. I know loops."
ASKED = "The row is sorted and the target is twelve. Which arrow moves when the sum is too small?"
FIRST = f"{SIX_CELLS}\n{ASKED}\n{SEVEN}"
TWO_PASSED = "PASSED: 1 2\nWhat changes when both arrows start on the left?"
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
