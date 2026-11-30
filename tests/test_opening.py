import hashlib
import re
from typing import get_args

import pytest

from tests.fakes import small
from tutor import opening, script
from tutor.lesson import GO_ON_TEXT, GREETING_TEXT, LEADS, OPENING_TEXT, PUMP_TEXT
from tutor.opening import (
    ASK_KINDS,
    ASK_PROMPT,
    CHECK_ENDS,
    DRIFTED_ENDS,
    GREETING_PROMPT,
    HELLO_PROMPT,
    HELLO_SAID_LINE,
    HOLD_PROMPT,
    LEAD_PROMPT,
    NO_EXAMPLE_LINE,
    PICK_HEADING,
    PICK_RIGHT,
    PROBE_PROMPT,
    PUT_HEADING,
    QUIET_ENDS_LINE,
    SPENT_LINE,
    SPOKEN_HEADING,
    STORY_PROMPT,
    TOLD_LEFT_OUT,
    UNEXAMPLED,
    WAIT_LINE,
    WAIT_PROMPT,
    WHY_ASKED,
    WHY_DUE,
    AskKind,
    ask_text,
    greeting_text,
    hello_text,
    hold_text,
    lead_text,
    prediction_text,
    probe_text,
    story_text,
    wait_text,
)
from tutor.probe import LABELS, PICKED_RIGHT, RESULTS, Ask, ProbeState
from tutor.prompt import (
    DONE_HEADING,
    FACTS_LINE,
    LENGTH,
    LESSON_PROMPT,
    NUDGE_LINE,
    TAKE_UP_LINE,
    TERM_LINE,
    TONE,
    Message,
    Told,
)
from tutor.reply import LIVE_PROMPT, PREDICT_LINE, QUIET_TEXT, SURE_PENDING_LINE
from tutor.scorer import PUT_POINTS
from tutor.subject_map import MapQuestion, map_view


def test_the_opening_lines() -> None:
    removed = (
        "GREETING",
        "HOLD",
        "PROBE_BRIDGE",
        "PREDICT_LEAD",
        "WAIT_LINES",
        "FIRST_LINE",
        "ORIENT_PROMPT",
        "INTRO_PROMPT",
        "QUIET_INTRO_LINE",
        "intro_text",
    )
    assert not [name for name in removed if hasattr(opening, name)]
    assert not hasattr(opening, "background_question")
    assert LEADS == (OPENING_TEXT, GREETING_TEXT, GO_ON_TEXT, PUMP_TEXT)
    assert len(set(LEADS)) == 4 and all(text.isascii() for text in LEADS)


def test_the_lead_prompt_labels_disputes_go_on_or_other() -> None:
    labels = [line.split(":")[0] for line in LEAD_PROMPT.splitlines() if line.endswith(".")]
    assert {"disputes", "go_on", "other"} <= set(labels)
    assert "probe_over" in LEAD_PROMPT
    assert "go_on: holding is true" in LEAD_PROMPT
    assert "Never mention the screen" in " ".join(LEAD_PROMPT.split())
    holding = lead_text("PPO", True, [], "go on", told=Told(), holding=True).splitlines()
    assert holding[2] == "holding: true"
    assert LEAD_PROMPT.isascii()


def test_lead_texts_stay_out_of_the_lead_history() -> None:
    hold = "The lesson is nearly ready."
    greeted = "Hi. What brings you to PPO, and have you built anything like it?"
    history = [
        Message(role="assistant", content=hold),
        Message(role="user", content="is it going to take long"),
        Message(role="assistant", content="Not long at all."),
        Message(role="user", content=GO_ON_TEXT),
        Message(role="user", content=GREETING_TEXT),
        Message(role="assistant", content=greeted),
        Message(role="user", content=OPENING_TEXT),
    ]

    held = lead_text("PPO", False, history, "I trained a policy once", told=Told())
    over = lead_text("PPO", True, history, "I trained a policy once", told=Told())

    assert held == "\n".join(
        [
            "Subject: PPO",
            "probe_over: false",
            "holding: false",
            "Already told this lesson: nothing yet.",
            "",
            "Recent conversation, oldest first:",
            f"Tutor: {hold}",
            "Learner: is it going to take long",
            "Tutor: Not long at all.",
            f"Tutor: {greeted}",
            "",
            "The learner now says: I trained a policy once",
        ]
    )
    assert over == held.replace("probe_over: false", "probe_over: true")
    assert not any(text in held for text in LEADS)


def test_the_probe_input() -> None:
    view = map_view(small())
    state = ProbeState(view)
    ask = state.first()
    state.asked(ask, 0.0)
    question = state.question(ask)
    history = [Message(role="assistant", content=question.text)]

    nothing = dict.fromkeys(LABELS["pick"])
    text = probe_text(
        "PPO",
        view,
        ask,
        question,
        nothing,
        False,
        "",
        history,
        "it picks actions",
        told=Told(),
    )

    policy = view.idea("policy")
    assert ask == Ask("policy", "pick")
    assert question.text in text
    assert all(choice in text for choice in policy.pick.choices)
    assert all(m.belief in text for m in policy.misconceptions)
    assert all(term in text for term in view.terms)
    others = [
        q.text
        for idea in view.ideas
        for q in (idea.predict, idea.explain, idea.pick, *idea.recall)
        if q.text != question.text
    ]
    assert not [other for other in others if other in text]
    transfer = [q.text for entry in small().transfer for q in entry.questions]
    assert not [t for t in transfer if t in text]
    assert text.endswith("The learner now says: it picks actions")
    assert "follow-up" not in text

    systems = (PROBE_PROMPT, LEAD_PROMPT, STORY_PROMPT, LIVE_PROMPT, LESSON_PROMPT)
    assert not [system for system in systems if "where to start" in system]
    assert "where to start" not in text
    assert "follow-up" not in PROBE_PROMPT
    assert PROBE_PROMPT.isascii()


def test_a_partly_right_answer_is_built_on() -> None:
    flat = " ".join(PROBE_PROMPT.split())
    (built,) = [s for s in re.split(r"(?<=[.?])\s+", flat) if "which part" in s]

    assert "right" in built and "correct" in built and "never" not in built.lower()


def test_the_probe_input_lists_the_points_under_a_why_alone() -> None:
    state = ProbeState(VIEW)
    pick = state.first()
    state.asked(pick, 0.0)
    why = Ask(pick.idea, "why")
    points = VIEW.idea(pick.idea).pick.why

    for asked in (pick, why):
        question = state.question(asked)
        lines = probe_text(
            "PPO",
            VIEW,
            asked,
            question,
            dict.fromkeys(LABELS[asked.kind]),
            False,
            "a bot",
            [],
            "it acts",
            told=Told(),
        ).splitlines()
        listed = [line for line in lines if line in [f"- {point}" for point in points]]
        assert listed == ([f"- {point}" for point in points] if asked == why else [])
        assert ("What a full answer covers:" in lines) == (asked == why)
        assert (WHY_ASKED in lines) == (asked == why)


def test_a_hedged_or_asking_answer_with_every_point_is_right() -> None:
    labels = dict(line.split(": ", 1) for line in PROBE_PROMPT.splitlines() if ": " in line)
    right = labels["answered_right"]
    partly = labels["answered_partly"]

    assert "holds every point listed under what a full answer covers" in right
    assert "maybe or I think" in right and "put as a question" in right
    assert "a point listed under what a full answer covers is left out or wrong" in partly
    assert "incomplete" not in partly
    flat = " ".join(PROBE_PROMPT.split())
    assert "a number or name already told need not be said again" in flat


def test_probe_text_carries_the_voiced_put() -> None:
    state = ProbeState(VIEW)
    ask = state.first()
    state.asked(ask, 0.0)
    question = state.question(ask)
    nothing = dict.fromkeys(LABELS["pick"])
    args = ("PPO", VIEW, ask, question, nothing, False, "a bot", [], "it acts")
    puts = (
        f"Picture Rover at its very first step, before any reward has come in. {question.text}",
        f"Rover has not moved yet. {question.text}",
    )

    lines = probe_text(*args, told=Told(), put=puts).splitlines()
    plain = probe_text(*args, told=Told()).splitlines()

    at = lines.index(PUT_HEADING)
    assert lines[at - 1].startswith("The pending question is on ")
    assert lines[at - 1].endswith(question.text)
    assert lines[at + 1 : at + 3] == [f"- {put}" for put in puts]
    assert lines[:at] + lines[at + 3 :] == plain
    assert PUT_HEADING not in plain
    assert "said aloud while putting the pending question" in PUT_HEADING


def test_probe_prompt_exempts_points_said_while_putting() -> None:
    flat = " ".join(PROBE_PROMPT.split())
    line = " ".join(PUT_POINTS.split())

    assert line in flat and flat.count(line) == 1
    assert "A point the tutor said aloud while putting the pending question" in line
    assert "such as the moment the question is set at" in line
    assert "need not be in the answer" in line
    assert "The reason or result the question asks for must still come from the answer" in line
    assert "an answer that gives no listed point of its own" in line
    assert "a number or name already told need not be said again" in flat
    assert PUT_POINTS.isascii() and PROBE_PROMPT.isascii()


def test_probe_label_lines_agree_with_put_points() -> None:
    labels = dict(text.split(": ", 1) for text in PROBE_PROMPT.splitlines() if ": " in text)
    own = "once the answer gives a listed point of its own"
    said = "a point the tutor said aloud while putting the pending question"

    assert labels["answered_right"].endswith(f"; {own}, {said} is held already.")
    assert labels["answered_partly"].endswith(f"; {own}, {said} is never the one left out.")
    assert "an answer that gives no listed point of its own holds none of them" in PUT_POINTS
    assert labels["answered_wrong"] == "the answer is wrong."


def test_probe_questions_end_with_a_question_mark() -> None:
    line = "End every question you ask with a question mark."
    lines = PROBE_PROMPT.splitlines()
    assert lines.count(line) == 1 and PROBE_PROMPT.count(line) == 1
    before = lines[lines.index(line) - 1]
    assert before.startswith("Write plain spoken English in ASCII only")
    assert PROBE_PROMPT.isascii()


def test_probe_replies_may_use_sentence_punctuation() -> None:
    phrase = "no symbols beyond ordinary sentence punctuation"
    assert PROBE_PROMPT.count(phrase) == 1
    lines = PROBE_PROMPT.splitlines()
    (index,) = [i for i, line in enumerate(lines) if phrase in line]
    assert lines[index].startswith("Write plain spoken English in ASCII only")
    assert lines[index + 1] == "End every question you ask with a question mark."
    assert PROBE_PROMPT.isascii()


SPOKEN_PREDICTION = "Before we look, what do you think happens to the robot's step size?"


def test_the_prediction_input() -> None:
    question = map_view(small()).idea("clip").predict
    history = [
        Message(role="user", content=GO_ON_TEXT),
        Message(role="assistant", content=SPOKEN_PREDICTION),
    ]

    text = prediction_text("PPO", question, history, "it stops the ratio growing", told=Told())

    assert text == "\n".join(
        [
            "Subject: PPO",
            "Already told this lesson: nothing yet.",
            f"Pending question: {question.text}",
            "What a full answer covers, for judging only:",
            *(f"- {expect}" for expect in question.expects),
            PREDICT_LINE,
            "",
            "Recent conversation, oldest first:",
            f"Tutor: {SPOKEN_PREDICTION}",
            "",
            "The learner now says: it stops the ratio growing",
        ]
    )
    assert "disputes:" in LIVE_PROMPT and "answered_right:" in LIVE_PROMPT


def test_the_prediction_input_asks_sure() -> None:
    question = map_view(small()).idea("clip").predict

    asked = prediction_text("PPO", question, [], "it keeps growing", told=Told())
    sure = prediction_text("PPO", question, [], "pretty sure", sure=True, told=Told())

    assert PREDICT_LINE in asked.splitlines()
    assert SURE_PENDING_LINE in sure.splitlines()
    assert PREDICT_LINE not in sure


def test_a_sure_reply_never_puts_the_prediction_again() -> None:
    question = map_view(small()).idea("clip").predict

    sure = prediction_text(
        "PPO", question, [], "ninety percent", sure=True, told=Told()
    ).splitlines()

    assert f"Pending question: {question.text}" not in sure
    assert f"The prediction question, already answered: {question.text}" in sure
    flat = " ".join(SURE_PENDING_LINE.split())
    assert "even one that repeats or changes the prediction" in flat
    assert "never judge, correct or put the prediction question again" in flat


VIEW = map_view(small())
EXAMPLE_LINE = f"The running example: {VIEW.example}"
QUOTED = re.compile(r"[\"\u201c\u201d]")


def test_every_view_built_input_holds_the_example() -> None:
    question = VIEW.idea("policy").explain
    history = [Message(role="assistant", content=question.text)]
    kinds: tuple[AskKind, ...] = get_args(AskKind)
    nothing = dict.fromkeys(LABELS["why"])
    built = [
        wait_text("PPO", VIEW.example, history, told=Told(), waited=[]),
        wait_text("PPO", VIEW.example, [], told=Told(), waited=["The robot leans forward."]),
        story_text("PPO", VIEW.example, Told(), None, {"": [VIEW.opening.pieces[0].tells]}),
        *(
            ask_text("PPO", VIEW.example, kind, question, history, "hint", told=Told())
            for kind in kinds
            if kind not in UNEXAMPLED
        ),
        probe_text(
            "PPO",
            VIEW,
            Ask("policy", "why"),
            question,
            nothing,
            False,
            "a robot",
            history,
            "it acts",
            told=Told(),
        ),
    ]

    assert all(EXAMPLE_LINE in text.splitlines() for text in built)
    for example in (VIEW.example, ""):
        again = ask_text("PPO", example, "greeting_again", None, history, told=Told())
        assert "The running example" not in again and VIEW.example not in again
        assert "PPO" in again and all(text.isascii() for text in [*built, again])
    unmapped = ask_text("PPO", "", "background_again", None, history, told=Told())
    assert "The running example" not in unmapped
    held = hold_text("PPO", "", [], [], waited=[])
    assert "The running example" not in held and "PPO" in held
    for text in (greeting_text("PPO", ""), hello_text("PPO", "")):
        assert "The running example" not in text and "PPO" in text


def test_the_greeting_is_told_the_hello_was_said() -> None:
    flat = " ".join(GREETING_PROMPT.split())

    assert hello_text("PPO", "") == "Subject: PPO"
    assert hello_text("PPO", "I know bandits").splitlines() == [
        "Subject: PPO",
        "Starting from: I know bandits",
    ]
    assert greeting_text("PPO", "").splitlines() == ["Subject: PPO", HELLO_SAID_LINE]
    assert greeting_text("PPO", "I know bandits").splitlines() == [
        "Subject: PPO",
        "Starting from: I know bandits",
        HELLO_SAID_LINE,
    ]
    assert "one-sentence hello" in HELLO_SAID_LINE and "names the subject" in HELLO_SAID_LINE
    assert "one-sentence hello" in flat and "do not greet them again" in flat


def test_the_hold_prompt_talks_with_the_learner() -> None:
    flat = " ".join(HOLD_PROMPT.split())
    lowered = flat.lower()

    assert "about themselves and what they want from the subject" in flat
    assert "where they met it" in flat and "what they want to do with it" in flat
    assert "what they have tried" in flat
    assert "the answer to the greeting and then each later line" in flat
    assert "You may end on one question about the learner" in flat
    assert "never a question on the subject's content" in flat
    assert "never a test of what they know" in flat
    assert "Set up no situation, person or number of your own" in flat
    assert "Teach no step or mechanism of the subject" in flat
    assert "name no technical term" in flat
    assert "the input lists as already said" in flat and "open differently" in flat
    assert "put its question again" in flat
    assert "the screen, waiting or how the lesson is made" in flat
    assert "never say when anything starts or how long anything takes" in flat
    assert HOLD_PROMPT.splitlines().count(opening.QUESTION_MARK) == 1
    assert "being prepared" not in lowered
    assert not [w for w in ("shortly", "in a moment", "soon", "just a moment") if w in lowered]


def test_hold_text_lists_said_lines_and_the_answer() -> None:
    history = [
        Message(role="assistant", content="Hello, today is PPO."),
        Message(role="user", content="I train robots"),
    ]
    text = hold_text("PPO", "I know bandits", ["I train robots"], history, waited=["One.", "Two."])

    assert text.splitlines() == [
        "Subject: PPO",
        "Starting from: I know bandits",
        "Asked what brings them to PPO, the learner said: I train robots",
        "Already said in this stretch, oldest first; never say one again or make its point again:",
        "- One.",
        "- Two.",
        "",
        "Recent conversation, oldest first:",
        "Tutor: Hello, today is PPO.",
        "Learner: I train robots",
    ]
    assert hold_text("PPO", "", [], [], waited=[]).splitlines() == [
        "Subject: PPO",
        "",
        "Recent conversation, oldest first:",
    ]


@pytest.mark.parametrize("gone", ["Tell no story", "invent no person", "ask nothing"])
def test_the_hold_prompt_drops_the_old_bar(gone: str) -> None:
    assert gone not in " ".join(HOLD_PROMPT.split())


def test_hold_text_holds_the_answer_and_later_lines() -> None:
    answer = "I train robots"
    later = ["I want to use it at work.", "A tutorial, once."]

    lines = hold_text("PPO", "", [answer, *later], [], waited=[]).splitlines()

    assert f"Asked what brings them to PPO, the learner said: {answer}" in lines
    assert f"After that the learner said: {later[0]}" in lines
    assert f"After that the learner said: {later[1]}" in lines
    assert lines[1:4] == [
        f"Asked what brings them to PPO, the learner said: {answer}",
        f"After that the learner said: {later[0]}",
        f"After that the learner said: {later[1]}",
    ]


def test_the_hello_greets_and_names_the_subject_only() -> None:
    flat = " ".join(HELLO_PROMPT.split())
    lowered = flat.lower()

    assert "one short sentence" in flat and "name the subject" in flat
    assert "ask nothing" in flat and "never say when anything starts" in flat
    assert "never say what the subject is" in lowered
    assert not [w for w in ("shortly", "in a moment", "soon", "just a moment") if w in lowered]


def test_the_greeting_follow_up_says_the_greeting_never_asked() -> None:
    text = ask_text("PPO", VIEW.example, "greeting_again", None, [], told=Told())

    assert ASK_KINDS["greeting_again"] in text.splitlines()
    assert "quiet" not in text
    assert "what brings the learner to the subject" in text
    assert "Pending question" not in text


def test_the_probe_input_names_the_question_due_per_label() -> None:
    state = ProbeState(VIEW)
    state.placed = "advantage"
    state.asked(Ask("policy", "why"), 0.0)
    state.answered(0, "solid")
    ask = Ask("advantage", "pick")
    state.asked(ask, 1.0)
    question = state.question(ask)
    returns = state.question(Ask("returns", "pick"))
    due: dict[str, MapQuestion | None] = {
        PICKED_RIGHT: state.question(Ask("advantage", "why")),
        "picked_wrong": returns,
        "not_yet": returns,
        "tell_me": returns,
    }

    text = probe_text("PPO", VIEW, ask, question, due, False, "a bot", [], "it acts", told=Told())
    ended = probe_text("PPO", VIEW, ask, question, due, True, "a bot", [], "it acts", told=Told())
    why = dict.fromkeys(LABELS["why"])
    why["answered_right"] = returns
    after = probe_text(
        "PPO", VIEW, Ask("policy", "why"), question, why, False, "a bot", [], "x", told=Told()
    ).splitlines()

    lines = text.splitlines()
    assert f"- picked_right: {WHY_DUE}" in lines
    assert f"- picked_wrong: {returns.text}" in lines
    assert f"- not_yet, tell_me: {returns.text}" in lines
    assert f"- answered_right: {returns.text}" in after
    assert f"- answered_partly: {CHECK_ENDS}" in after
    assert f"- answered_wrong: {CHECK_ENDS}" in after
    assert f"- not_yet, tell_me: {CHECK_ENDS}" in after
    assert "Asked what brings them to PPO, the learner said: a bot" in lines
    lost = [line for line in ended.splitlines() if line not in lines]
    assert len(lost) == 1 and "lost" in lost[0] and "ask nothing" in lost[0]
    assert not [line for line in lines if "lost" in line]


def test_the_probe_input_says_when_the_question_is_spent() -> None:
    state = ProbeState(VIEW)
    ask = state.first()
    state.asked(ask, 0.0)
    question = state.question(ask)
    drifting: dict[str, MapQuestion | None] = dict.fromkeys(LABELS["pick"])
    args = ("PPO", VIEW, ask, question, drifting, False, "a bot", [], "it acts")

    fresh = probe_text(*args, told=Told()).splitlines()
    spent = probe_text(*args, told=Told(), spent=True).splitlines()
    drifted = probe_text(*args, told=Told(), drifted=True).splitlines()

    (line,) = [line for line in spent if line not in fresh]
    assert line == SPENT_LINE
    assert "side_question" in line and "disputes" in line and "tell_me" in line
    assert "short" in line and "not put again" in line
    assert f"- picked_right: {CHECK_ENDS}" in fresh
    assert f"- not_yet, tell_me: {CHECK_ENDS}" in fresh
    assert f"- not_yet, tell_me: {CHECK_ENDS}" in drifted
    assert f"- picked_right: {DRIFTED_ENDS}" in drifted
    assert f"- picked_wrong: {DRIFTED_ENDS}" in drifted
    assert DRIFTED_ENDS.startswith("ask nothing") and "no part of its answer" in DRIFTED_ENDS
    assert CHECK_ENDS in PROBE_PROMPT and "not put again" in PROBE_PROMPT
    assert SPENT_LINE.isascii() and PROBE_PROMPT.isascii()


def test_the_probe_prompt_has_lost_and_no_tutor_after_you() -> None:
    labels = [line.split(":")[0] for line in PROBE_PROMPT.splitlines() if ":" in line]
    assert "lost" in labels
    prompts = (
        PROBE_PROMPT,
        LEAD_PROMPT,
        GREETING_PROMPT,
        HELLO_PROMPT,
        HOLD_PROMPT,
        WAIT_PROMPT,
        STORY_PROMPT,
        ASK_PROMPT,
    )
    for prompt in prompts:
        flat = " ".join(prompt.split())
        assert "The tutor asks the next question after you" not in flat
        assert "tutor after you" not in flat
        assert "show you noticed it" not in flat
        assert prompt.isascii()
    line = "End every question you ask with a question mark."
    for prompt in (PROBE_PROMPT, GREETING_PROMPT, STORY_PROMPT, ASK_PROMPT):
        assert prompt.splitlines().count(line) == 1
    assert "build on it without saying it back" in " ".join(LEAD_PROMPT.split())


def test_the_new_prompts_supply_no_sentence() -> None:
    prompts = (GREETING_PROMPT, HELLO_PROMPT, HOLD_PROMPT, WAIT_PROMPT, STORY_PROMPT, ASK_PROMPT)
    for prompt in prompts:
        assert QUOTED.search(prompt) is None
    flat = " ".join(STORY_PROMPT.split())
    assert re.search(r"\d", flat) is None
    assert "in words of your own, never as written" in flat


def test_every_prompt_that_puts_a_question_carries_the_facts_line() -> None:
    prompts = (ASK_PROMPT, PROBE_PROMPT)

    assert [prompt.count(FACTS_LINE) for prompt in prompts] == [1, 1]
    assert FACTS_LINE not in STORY_PROMPT


def test_prompts_that_put_no_example_question_lack_the_facts_line() -> None:
    assert not [p for p in (GREETING_PROMPT, HOLD_PROMPT, WAIT_PROMPT) if FACTS_LINE in p]


def test_the_again_line_admits_only_the_facts() -> None:
    line = ASK_KINDS["again"]
    text = ask_text("PPO", VIEW.example, "again", VIEW.idea("policy").explain, [], told=Told())

    assert "with nothing before it." not in line and "running example" in line
    assert "again" not in UNEXAMPLED
    assert line in text.splitlines() and EXAMPLE_LINE in text.splitlines()


def test_the_probe_never_says_partly() -> None:
    flat = " ".join(PROBE_PROMPT.split())
    sentences = re.split(r"(?<=[.?])\s+", flat)
    verdicts = ("never", "partly", "missing", "half", "incomplete", "wrong")
    bans = [
        s.replace("partly right", "")
        for s in sentences
        if re.search(r"\bnever (say|call)\b", s, re.IGNORECASE)
    ]

    assert len([s for s in sentences if all(w in s.lower() for w in verdicts)]) == 1
    assert "Never say correct or incorrect" not in flat
    assert [s for s in bans if "incorrect" in s]
    assert [s for s in bans if re.search(r"\b(right|correct)\b", s)] == []


def told_inputs(sentences: list[str]) -> list[str]:
    told = Told(sentences=sentences)
    question = VIEW.idea("policy").explain
    history = [Message(role="assistant", content=question.text)]
    nothing = dict.fromkeys(LABELS["why"])
    ask = Ask("policy", "why")
    return [
        ask_text("PPO", VIEW.example, "hint", question, history, "hint", told=told),
        probe_text(
            "PPO",
            VIEW,
            ask,
            question,
            nothing,
            False,
            "a robot",
            history,
            "it acts",
            told=told,
        ),
        lead_text("PPO", True, history, "it acts", told=told),
        wait_text("PPO", VIEW.example, history, told=told, waited=[]),
        prediction_text("PPO", VIEW.idea("clip").predict, history, "it grows", told=told),
        story_text("PPO", VIEW.example, told, VIEW.opening.pieces[0], {"other": ["a"]}),
    ]


def test_every_history_builder_renders_the_told_list() -> None:
    for text in told_inputs(["Maya orders lunch."]):
        lines = text.splitlines()
        assert "Already told this lesson:" in lines and "- Maya orders lunch." in lines
    for text in told_inputs([]):
        assert "Already told this lesson: nothing yet." in text.splitlines()
    again = ask_text(
        "PPO", VIEW.example, "greeting_again", None, [], told=Told(sentences=["Maya orders lunch."])
    )
    assert "Already told this lesson" not in again and "Maya orders lunch." not in again


def test_the_wait_and_lead_prompts_never_retell() -> None:
    assert "keep them with the running example" not in " ".join(WAIT_PROMPT.split())
    for prompt in (WAIT_PROMPT, LEAD_PROMPT):
        assert "already told" in " ".join(prompt.split())


def test_the_greeting_says_what_and_why_first() -> None:
    flat = " ".join(GREETING_PROMPT.split())
    marks = ("what the subject is", "why it matters", "End on one question")
    places = [flat.find(mark) for mark in marks]
    sentences = re.split(r"(?<=[.?])\s+", flat)
    (never,) = [s for s in sentences if s.startswith("Never say how")]

    assert -1 not in places and places == sorted(places)
    assert all(word in never for word in ("mechanism", "step", "formula"))
    assert "Never explain the subject" not in flat
    assert "without saying it back" in flat


def test_the_greeting_promises_no_check() -> None:
    flat = " ".join(GREETING_PROMPT.split())

    assert "quick questions" not in flat
    assert "not yet" not in flat
    assert "name no technical term" in flat
    assert "what brings them to the subject" in flat
    assert "whether they have built or used anything like it" in flat


def test_the_greeting_prompt_asks_for_what_the_subject_is_before_why() -> None:
    flat = " ".join(GREETING_PROMPT.split())
    sentences = re.split(r"(?<=[.?])\s+", flat)
    (what,) = [s for s in sentences if "what the subject is" in s]
    (role,) = [s for s in sentences if "does not count" in s]
    (never,) = [s for s in sentences if s.startswith("Never say how")]
    marks = (what, role, "why it matters", never)

    assert "one plain sentence" in what and "definition a newcomer could repeat" in what
    assert "why it matters" not in what
    assert all(word in role for word in ("role", "importance"))
    assert "beyond that definition" in never
    assert [flat.find(mark) for mark in marks] == sorted(flat.find(mark) for mark in marks)


def test_the_facts_line_holds_the_term_and_premise_rules() -> None:
    term = "A term you name you explain there, or you do not name it."
    premise = (
        "A question rests on facts the example states or a line has told, and any other outcome "
        "is put inside it as a supposition, never as already so or as something someone said."
    )

    assert term in FACTS_LINE and premise in FACTS_LINE
    assert FACTS_LINE.index("as if they had") < FACTS_LINE.index(premise)
    for prompt in (PROBE_PROMPT, ASK_PROMPT, LIVE_PROMPT, script.SCRIPT_PROMPT):
        assert FACTS_LINE in prompt
    assert term in WAIT_LINE
    assert term in " ".join(WAIT_PROMPT.split()) and term in " ".join(LEAD_PROMPT.split())


def test_no_prompt_invites_a_moment() -> None:
    invites = re.compile(r"\btake\s+(?:a\s+(?:moment|second|minute)|your\s+time)\b|\bwelcome\b")
    held = (PROBE_PROMPT, ASK_PROMPT)
    voiced = (
        *held,
        STORY_PROMPT,
        LEAD_PROMPT,
        HELLO_PROMPT,
        GREETING_PROMPT,
        HOLD_PROMPT,
        WAIT_PROMPT,
    )

    for text in held:
        assert NUDGE_LINE in text
    for text in (*voiced, *ASK_KINDS.values()):
        rest = " ".join(text.split()).replace(NUDGE_LINE, "").lower()
        assert not invites.search(rest), text
    assert "the question itself is the invitation" in NUDGE_LINE


def test_the_greeting_and_probe_kind_are_unchanged() -> None:
    def digest(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    assert digest(GREETING_PROMPT) == (
        "5a43f1fca648b7b974430caf5ba803dcb46984a1057d6c235100d01e5f9c907e"
    )
    assert digest(ASK_KINDS["probe"]) == (
        "9caa9abf436155440a6df4091d2f79ffe85d9d9f766441bbfab0da4246e09964"
    )


def test_again_says_a_told_number_only_when_needed() -> None:
    told = Told(sentences=["Maya sells oat milk lattes at four dollars."])
    question = VIEW.idea("policy").explain
    text = " ".join(ask_text("PPO", VIEW.example, "again", question, [], told=told).split())

    assert "Put only the pending question" not in text
    assert "rather than as written" in ASK_KINDS["again"]
    assert "by what it is" not in text
    assert "only when the question you are putting needs it or the sentence works with it" in text
    assert "never referred to by a label or made-up name in its place" in text


def test_every_told_list_carries_the_told_number_rule() -> None:
    for text in told_inputs(["Maya orders lunch for twelve dollars."]):
        assert "never referred to by a label or made-up name in its place" in text
    for text in told_inputs([]):
        assert "never referred to by a label or made-up name in its place" not in text


def test_the_wait_input_promises_no_picture() -> None:
    history = [Message(role="assistant", content="The robot lifts one leg.")]
    text = wait_text("PPO", VIEW.example, history, told=Told(), waited=[]).lower()
    flat = " ".join(WAIT_PROMPT.split())

    assert not [
        word for word in ("awaited", "picture", "drawn", "drawing", "build") if word in text
    ]
    assert "Awaited" not in flat
    assert "what the learner is waiting for" not in flat
    assert "Carry the lesson on in words from the running example" in flat
    assert "Never mention the screen, a picture, a drawing, waiting or loading" in flat


def test_the_wait_prompt_gives_working_not_a_bare_answer() -> None:
    flat = " ".join(WAIT_PROMPT.split())
    (rule,) = [s for s in re.split(r"(?<=[.?])\s+", flat) if "working" in s]

    assert "result of the example" in rule and "bare final number" in rule
    assert "from facts already told" in rule
    assert "Never give away the answer to a question the learner has been asked" in flat
    assert WAIT_PROMPT.isascii()


def test_the_go_on_line_keeps_the_wait_lines_rules() -> None:
    for prompt in (WAIT_PROMPT, LEAD_PROMPT):
        flat = " ".join(prompt.split())
        (rule,) = [s for s in re.split(r"(?<=[.?])\s+", flat) if "working" in s]

        assert "result of the example" in rule and "bare final number" in rule
        assert "from facts already told" in rule
        assert "never ask the learner to look at or picture a chart, line or shape" in rule
        assert WAIT_LINE in prompt


def test_the_wait_input_lists_lines_already_said_in_this_wait() -> None:
    waited = ["The robot leans its weight forward.", "One foot slides on the wet floor."]
    text = wait_text("PPO", VIEW.example, [], told=Told(), waited=waited)
    lines = text.splitlines()
    head = lines.index("Already said in this stretch, oldest first; never say one again:")

    assert lines[head + 1 : head + 3] == [f"- {line}" for line in waited]
    assert "Already said in this stretch" not in wait_text(
        "PPO", VIEW.example, [], told=Told(), waited=[]
    )
    assert "in a sentence unlike any already said" in " ".join(WAIT_PROMPT.split())


def test_only_the_hold_input_bans_making_a_said_lines_point_again() -> None:
    waited = ["The robot leans its weight forward."]
    heading = "Already said in this stretch, oldest first; never say one again:"
    wait = wait_text("PPO", VIEW.example, [], told=Told(), waited=waited, points=COMING_POINTS)
    lead = lead_text(
        "PPO",
        True,
        [],
        "go on",
        told=Told(),
        holding=True,
        example=VIEW.example,
        waited=waited,
        points=COMING_POINTS,
    )
    hold = hold_text("PPO", "", [], [], waited=waited)

    for text in (wait, lead):
        assert heading in text.splitlines()
        assert "or make its point again" not in text
    assert (
        "Already said in this stretch, oldest first; never say one again or make its point again:"
        in hold.splitlines()
    )
    assert heading not in hold.splitlines()


def test_the_background_hint_never_asks_the_greeting_again() -> None:
    line = " ".join(ASK_KINDS["background_again"].split())
    unmapped = ask_text("PPO", "", "background_again", None, [], told=Told())

    assert "in other words" not in line
    assert "Never put that ask again, in any words" in line
    assert "easy way into an answer" in line and "concrete" in line
    assert "running example" not in line
    assert "background_again" in UNEXAMPLED and "greeting_again" in UNEXAMPLED
    assert "The running example" not in unmapped and "Already told" not in unmapped


def test_the_background_hint_never_gets_the_example() -> None:
    told = Told(sentences=["Maya waits."], details=["oat lattes"], protagonist="Maya")
    kinds: tuple[AskKind, ...] = ("background_again", "hint_again")
    for kind in kinds:
        text = ask_text("PPO", VIEW.example, kind, None, [], told=told)

        assert VIEW.example not in text and "The running example" not in text
        assert "Maya" not in text and "oat lattes" not in text and "Already told" not in text
        assert NO_EXAMPLE_LINE in text.splitlines()
    question = VIEW.idea("policy").explain
    kept = ask_text("PPO", VIEW.example, "hint_again", question, [], told=told).splitlines()

    assert EXAMPLE_LINE in kept and "- Maya waits." in kept and NO_EXAMPLE_LINE not in kept


def test_the_wait_input_names_the_coming_idea_and_earlier_lines() -> None:
    waited = ["The robot leans its weight forward.", "One foot slides on the wet floor."]
    later = ["Proximal policy optimization", "Staying in a trust region"]
    text = wait_text(
        "PPO",
        VIEW.example,
        [],
        told=Told(),
        waited=waited,
        coming="Clipping the ratio",
        later=later,
    )
    lines = text.splitlines()
    head = lines.index("Already said in this stretch, oldest first; never say one again:")
    after = lines.index("The lesson teaches these after it, in this order; never teach one now:")
    flat = " ".join(WAIT_PROMPT.split())

    assert "The idea the lesson comes to next: Clipping the ratio" in lines
    assert lines[after + 1 : after + 3] == [f"- {title}" for title in later]
    assert lines[head + 1 : head + 3] == [f"- {line}" for line in waited]
    assert "teach the idea the input says the lesson comes to next, live" in flat
    assert "never teach an idea the input lists as taught after it" in flat
    alone = wait_text("PPO", VIEW.example, [], told=Told(), waited=[])
    assert "comes to next" not in alone and "teaches these after it" not in alone


def test_the_lead_input_carries_the_wait_lists() -> None:
    waited = ["The robot leans its weight forward."]
    later = ("Proximal policy optimization", "Staying in a trust region")
    told = Told(sentences=["Maya orders lunch."])
    history = [Message(role="assistant", content="The robot lifts one leg.")]
    held = lead_text(
        "PPO",
        True,
        history,
        "go on",
        told=told,
        holding=True,
        example=VIEW.example,
        coming="Clipping the ratio",
        later=later,
        waited=waited,
    ).splitlines()
    wait = wait_text(
        "PPO",
        VIEW.example,
        history,
        told=told,
        waited=waited,
        coming="Clipping the ratio",
        later=later,
    ).splitlines()
    free = lead_text("PPO", True, history, "go on", told=told)

    assert held[:3] == ["Subject: PPO", "probe_over: true", "holding: true"]
    assert held[3 : held.index("")] == wait[1 : wait.index("")]
    assert "- The robot leans its weight forward." in held
    assert held[-1] == "The learner now says: go on"
    assert not [
        line
        for line in (
            "The running example",
            "comes to next",
            "teaches these after it",
            "Already said",
        )
        if line in free
    ]


def test_the_wait_prompt_teaches_the_coming_idea() -> None:
    flat = " ".join(WAIT_PROMPT.split())
    lead = " ".join(LEAD_PROMPT.split())
    rule = (
        "teach the idea the input says the lesson comes to next, live, and take the step from its "
        "teach lines and points as the input lists them"
    )

    assert rule in flat and rule in lead
    assert "never state the coming idea" not in flat
    assert "never teach an idea the input lists as taught after it" in lead
    assert "in a sentence unlike any already said" in lead
    assert "On go_on, write the label and nothing else" not in lead
    assert "Never mention the screen" in lead and "ask nothing" in lead.lower()
    assert "Never give away the answer to a question the learner has been asked" in lead
    assert LEAD_PROMPT.isascii() and WAIT_PROMPT.isascii()


COMING_STEPS = ("The ratio compares the new policy with the old.", "Clipping caps it near one.")
COMING_POINTS = ("It keeps each update small.", "It takes the smaller of the two terms.")


def test_the_wait_and_lead_inputs_list_the_coming_teach_lines_and_points() -> None:
    coming = "The idea the lesson comes to next: Clipping the ratio"
    later = ("Proximal policy optimization",)
    wait = wait_text(
        "PPO",
        VIEW.example,
        [],
        told=Told(),
        waited=[],
        coming="Clipping the ratio",
        later=later,
        steps=COMING_STEPS,
        points=COMING_POINTS,
    ).splitlines()
    lead = lead_text(
        "PPO",
        True,
        [],
        "go on",
        told=Told(),
        holding=True,
        example=VIEW.example,
        coming="Clipping the ratio",
        later=later,
        steps=COMING_STEPS,
        points=COMING_POINTS,
    ).splitlines()

    for lines in (wait, lead):
        at = lines.index(coming)
        assert lines[at + 1 : at + 8] == [
            "Its teach lines, in order:",
            *(f"- {step}" for step in COMING_STEPS),
            "Its points:",
            *(f"- {point}" for point in COMING_POINTS),
            "The lesson teaches these after it, in this order; never teach one now:",
        ]


def test_the_wait_input_lists_no_empty_heading() -> None:
    coming = "The idea the lesson comes to next: Clipping the ratio"
    bare = [
        wait_text("PPO", VIEW.example, [], told=Told(), waited=[], coming="Clipping the ratio"),
        lead_text(
            "PPO",
            True,
            [],
            "go on",
            told=Told(),
            holding=True,
            example=VIEW.example,
            coming="Clipping the ratio",
        ),
    ]
    points = wait_text(
        "PPO",
        VIEW.example,
        [],
        told=Told(),
        waited=[],
        coming="Clipping the ratio",
        points=COMING_POINTS,
    ).splitlines()

    for text in bare:
        assert coming in text.splitlines()
        assert "Its teach lines" not in text and "Its points" not in text
    assert points[points.index(coming) + 1 :] == [
        "Its points:",
        *(f"- {point}" for point in COMING_POINTS),
        "",
        "Recent conversation, oldest first:",
    ]


def test_the_wait_line_takes_its_step_from_the_teach_lines_and_points() -> None:
    flat = " ".join(WAIT_LINE.split())

    assert "take the step from its teach lines and points as the input lists them" in flat
    assert (
        "Teach the first of its teach lines that the lines the input lists as already said in "
        "this stretch have not yet covered, or, when none is listed or every one is covered, the "
        "first of its points they have not yet covered"
    ) in flat
    assert (
        "state only what that teach line or point and the facts already told hold: add no cause, "
        "result, quantity or fact of the example that they do not give"
    ) in flat
    assert (
        "When the lines already said cover every teach line and point, teach one of them again "
        "from another side of the running example, in a sentence unlike any already said"
    ) in flat
    assert "never teach an idea the input lists as taught after it" in flat
    assert "never ask the learner to look at or picture a chart, line or shape" in flat
    assert flat.endswith(TERM_LINE)
    assert "with one new step of it" not in flat
    assert "never say one again or make its point again" not in flat
    for prompt in (WAIT_PROMPT, LEAD_PROMPT):
        assert flat in " ".join(prompt.split())
    assert "?" not in WAIT_LINE and WAIT_LINE.isascii()


def test_a_hint_sees_the_questions_already_put() -> None:
    question = VIEW.idea("policy").explain
    puts = ("Why does Rover pick left?",)
    lines = ask_text("PPO", VIEW.example, "hint", question, [], told=Told(), puts=puts).splitlines()
    plain = ask_text("PPO", VIEW.example, "hint", question, [], told=Told()).splitlines()

    at = lines.index("Questions already put on this question:")
    assert lines[at + 1] == "- Why does Rover pick left?"
    assert "Questions already put on this question:" not in plain
    for kind in ("hint", "hint_again"):
        assert "already put on this question" in " ".join(ASK_KINDS[kind].split())


def test_an_ask_sees_the_questions_already_done_with_under_the_script_heading() -> None:
    question = VIEW.idea("policy").explain
    done = ["Why does Rover start low?", "Ratio: Why reuse the old samples?"]
    kinds: tuple[AskKind, ...] = ("aside", "again", "hint", "say_back")
    for kind in kinds:
        lines = ask_text("PPO", VIEW.example, kind, question, [], told=Told(), done=done)
        lines = lines.splitlines()
        at = lines.index(DONE_HEADING)
        assert lines[at + 1 : at + 3] == [f"- {text}" for text in done]
        assert at < lines.index(f"Pending question: {question.text}")
    plain = ask_text("PPO", VIEW.example, "aside", question, [], told=Told()).splitlines()

    assert DONE_HEADING not in plain
    assert script.DONE_HEADING == DONE_HEADING
    assert "Never put a question listed as already done with" in " ".join(ASK_PROMPT.split())


def test_the_question_only_follow_up_needs_no_pending_question() -> None:
    unmapped = ask_text("PPO", "", "hint_again", None, [], told=Told()).splitlines()
    line = " ".join(ASK_KINDS["hint_again"].split())

    assert "The running example" not in " ".join(unmapped)
    assert "Put one short question" in line and "with nothing before it" in line


def test_an_ask_sees_the_turns_own_line_and_puts_the_question_alone() -> None:
    question = VIEW.idea("policy").explain
    history = [
        Message(role="user", content="no idea"),
        Message(role="assistant", content="Rover waits at the junction."),
    ]
    spoken = "Mara got a positive. Her test is good."
    lines = ask_text(
        "PPO", VIEW.example, "again", question, history, told=Told(), spoken=f"{spoken}  "
    ).splitlines()
    plain = ask_text("PPO", VIEW.example, "again", question, history, told=Told()).splitlines()
    again = " ".join(ASK_KINDS["again"].split())

    assert lines[-1] == f"{SPOKEN_HEADING} {spoken}"
    assert lines[:-1] == plain
    assert plain[-1] == "Tutor: Rover waits at the junction."
    assert not [line for line in plain if line.startswith(SPOKEN_HEADING)]
    assert "this turn" in again and "put the question alone" in again


COMMUTERS = "Why would fewer than two hundred commuters a day buy at five dollars?"
TOLD_COMMUTERS = Told(
    sentences=["Maya sells to two hundred commuters a day."],
    details=["two hundred commuters a day"],
    protagonist="Maya",
)
LEFT_OUT_COMMUTERS = f"{TOLD_LEFT_OUT} two hundred commuters a day."


def test_ask_text_lists_told_terms_in_the_pending_question() -> None:
    question = MapQuestion(text=COMMUTERS, expects=["A higher price loses buyers."])

    lines = ask_text(
        "Pricing", VIEW.example, "again", question, [], told=TOLD_COMMUTERS
    ).splitlines()
    plain = ask_text("Pricing", VIEW.example, "again", question, [], told=Told()).splitlines()

    at = lines.index(f"Pending question: {COMMUTERS}")
    assert lines[at + 1] == LEFT_OUT_COMMUTERS
    assert lines[at + 2] == "What a full answer covers, to keep the same best answer:"
    assert not [line for line in plain if line.startswith(TOLD_LEFT_OUT)]
    flat = TOLD_LEFT_OUT.lower()
    assert "told already" in flat and "left out when this question is put" in flat
    assert "no label or made-up name" in flat and TOLD_LEFT_OUT.isascii()


def test_ask_text_keeps_a_told_number_the_answer_states_off_the_list() -> None:
    question = MapQuestion(
        text=COMMUTERS, expects=["Above four dollars, fewer than two hundred commuters a day buy."]
    )

    text = ask_text("Pricing", VIEW.example, "again", question, [], told=TOLD_COMMUTERS)

    assert TOLD_LEFT_OUT not in text
    assert f"Pending question: {COMMUTERS}" in text.splitlines()


def test_probe_text_lists_told_terms_beside_pending_and_due_questions() -> None:
    pending = MapQuestion(
        text=f"Maya opens her stall. {COMMUTERS}", expects=["A higher price loses buyers."]
    )
    due_question = MapQuestion(
        text="What happens to two hundred commuters a day when a rival opens?",
        expects=["Some buyers move to the rival."],
    )
    stated = MapQuestion(
        text="How many of the two hundred commuters a day buy before nine?",
        expects=["Most of the two hundred commuters a day buy before nine."],
    )
    due: dict[str, MapQuestion | None] = {
        "answered_right": due_question,
        "answered_partly": stated,
        "answered_wrong": None,
        "not_yet": None,
        "tell_me": None,
    }
    args = ("Pricing", VIEW, Ask("policy", "why"), pending, due, False, "a stall", [])

    lines = probe_text(*args, "it sells", told=TOLD_COMMUTERS).splitlines()
    plain = probe_text(*args, "it sells", told=Told()).splitlines()

    title = VIEW.idea("policy").title
    at = lines.index(f"The pending question is on {title} (policy): {pending.text}")
    assert lines[at + 1] == LEFT_OUT_COMMUTERS
    right = lines.index(f"- answered_right: {due_question.text}")
    assert lines[right + 1] == f"  {LEFT_OUT_COMMUTERS}"
    partly = lines.index(f"- answered_partly: {stated.text}")
    assert lines[partly + 1] == f"- answered_wrong: {CHECK_ENDS}"
    assert len([line for line in lines if TOLD_LEFT_OUT in line]) == 2
    assert not [line for line in plain if TOLD_LEFT_OUT in line]


def test_again_and_facts_allow_only_the_situation() -> None:
    again = " ".join(ASK_KINDS["again"].split())
    facts = " ".join(FACTS_LINE.split())

    for line in (again, facts):
        assert "only the part of" in line and "situation the question rests on" in line
        assert "facts its answer needs" not in line
    assert again.endswith(", never a point listed under what a full answer covers.")
    assert (
        "the situation the question rests on that is not on that list, never a point listed under "
        "what a full answer covers that the learner has not given, unless the input tells you to "
        "give that answer, and never refer to a fact the learner has not heard"
    ) in facts
    assert "running example" in again and again.isascii() and facts.isascii()


def test_the_probe_prompt_takes_up_the_learner_first() -> None:
    assert PROBE_PROMPT.count(TAKE_UP_LINE) == 1
    assert TAKE_UP_LINE.isascii()
    assert SPENT_LINE == (
        "The pending question has been put twice and is not put again. On side_question and "
        "disputes, answer the learner in one short sentence first. Then, on side_question, "
        "disputes, go_on and other, go on as on tell_me and end as the line for tell_me says."
    )


@pytest.mark.parametrize("kind", ["pick", "why"])
def test_probe_text_for_a_silence_ends_the_check_on_every_label(kind: str) -> None:
    state = ProbeState(VIEW)
    ask = Ask(state.chain[0], kind)
    state.asked(ask, 0.0)
    question = state.question(ask)
    nothing = dict.fromkeys(LABELS[ask.kind])
    args = ("PPO", VIEW, ask, question, nothing, True, "a bot", [], QUIET_TEXT)

    lines = probe_text(*args, told=Told(), quiet=True).splitlines()
    plain = probe_text(*args, told=Told()).splitlines()

    ends = {
        "pick": ("picked_right", "picked_wrong", "not_yet, tell_me"),
        "why": ("answered_right", "answered_partly", "answered_wrong", "not_yet, tell_me"),
    }
    at = lines.index("The question due next, by label:")
    assert lines[at + 1 : at + 1 + len(ends[kind])] == [
        f"- {labels}: {CHECK_ENDS}" for labels in ends[kind]
    ]
    assert [line for line in lines if line not in plain] == [QUIET_ENDS_LINE]
    assert "not_yet" in QUIET_ENDS_LINE and "no comment on their quiet" in QUIET_ENDS_LINE
    assert SPENT_LINE not in lines
    assert lines[-1] == f"The learner now says: {QUIET_TEXT}"


def test_story_text_lists_what_each_label_says() -> None:
    piece = VIEW.opening.pieces[0]
    first, second = piece.picks

    lines = story_text(
        "PPO", VIEW.example, Told(), piece, {"picked_one": ["a", "b"], "other": ["c"]}
    ).splitlines()
    bare = story_text("PPO", VIEW.example, Told(), None, {"": ["d"]})

    assert lines[:2] == ["Subject: PPO", EXAMPLE_LINE]
    picks = [
        next(n for n, line in enumerate(lines) if says in line)
        for says in (first.says, second.says)
    ]
    assert picks == sorted(picks) and picks[1] < lines.index("picked_one:")
    assert f"- told: {piece.tells}" in lines and f"- asked: {piece.asks}" in lines
    at = lines.index("picked_one:")
    assert lines[at : at + 5] == ["picked_one:", "- a", "- b", "other:", "- c"]
    assert first.follows not in lines and second.follows not in lines
    assert "- d" in bare.splitlines()
    assert re.search(r"\b(picked_one|picked_two|knows_it|lost|other)\b", bare) is None
    assert piece.asks not in bare and first.says not in bare


def test_story_text_marks_a_label_that_says_nothing_more() -> None:
    piece = VIEW.opening.spare[0]

    lines = story_text(
        "PPO", VIEW.example, Told(), piece, {"picked_one": ["a"], "other": []}
    ).splitlines()

    assert lines[lines.index("other:") + 1] == opening.NOTHING_MORE
    assert lines[lines.index("picked_one:") + 1] == "- a"


def test_the_story_prompt_labels_every_answer_and_gives_no_verdict() -> None:
    flat = " ".join(STORY_PROMPT.split())
    labels = [line.split(":")[0] for line in STORY_PROMPT.splitlines() if ":" in line]

    assert {"picked_one", "picked_two", "knows_it", "lost", "other"} <= set(labels)
    for text in (opening.SPOKEN, opening.QUESTION_MARK, TONE):
        assert STORY_PROMPT.count(text) == 1
    assert LENGTH not in STORY_PROMPT
    assert "give no verdict on the pick" in flat and "never say why" in flat
    assert "what the learner would do in the main character's place" in flat
    assert "add no fact, figure, name or event the lines do not hold" in flat
    assert "never thank the learner, never say their words back" in flat
    assert "never ahead of them, with its term kept exactly as written" in flat
    assert STORY_PROMPT.isascii()


def test_the_story_silence_kind_puts_the_same_question_again() -> None:
    kind = ASK_KINDS["story_again"]

    assert kind.startswith("Kind: story_again.")
    assert "put the same question again in your own words" in kind
    assert "no comment on their quiet" in kind and "no verdict on either answer" in kind
    assert "story_again" not in UNEXAMPLED


def test_the_probe_prompt_labels_a_pick() -> None:
    labels = dict(line.split(": ", 1) for line in PROBE_PROMPT.splitlines() if ": " in line)
    flat = " ".join(PROBE_PROMPT.split())
    state = ProbeState(VIEW)
    ask = state.first()
    state.asked(ask, 0.0)
    question = state.question(ask)
    pick = VIEW.idea(ask.idea).pick
    due = dict.fromkeys(LABELS["pick"])
    due[PICKED_RIGHT] = state.question(Ask(ask.idea, "why"))

    lines = probe_text(
        "PPO", VIEW, ask, question, due, False, "a bot", [], "by chance", told=Told()
    ).splitlines()

    assert "pick-one question" in labels["picked_right"]
    assert "the choice the input names as the right one" in labels["picked_right"]
    assert "pick-one question" in labels["picked_wrong"]
    assert "On picked_right, the whole reply is one short question" in flat
    assert "no verdict on the pick" in flat and "no reason for it" in flat
    at = lines.index(PICK_HEADING)
    block = lines[at : at + len(pick.choices) + 2]
    assert block[1:-1] == [f"- {choice}" for choice in pick.choices]
    assert block[-1] == f"{PICK_RIGHT} {pick.choices[pick.right]}"
    assert re.search(r"\d", " ".join(block)) is None
    assert "What a full answer covers:" not in lines
    assert not [line for line in lines for point in pick.why if point in line]
    assert f"- picked_right: {WHY_DUE}" in lines
    assert f"- picked_wrong: {CHECK_ENDS}" in lines
    assert f"- not_yet, tell_me: {CHECK_ENDS}" in lines
    assert not [line for line in lines if line.startswith("- answered_")]
    assert PROBE_PROMPT.isascii() and "\n".join(lines).isascii()


def test_probe_text_says_the_teaching_first() -> None:
    state = ProbeState(VIEW)
    ask = Ask(state.chain[0], "why")
    state.asked(ask, 0.0)
    question = state.question(ask)
    due: dict[str, MapQuestion | None] = dict.fromkeys(LABELS["why"])
    due["answered_right"] = state.question(Ask(state.chain[1], "pick"))
    args = ("PPO", VIEW, ask, question, due, False, "a bot", [], "it could go either way")

    lines = probe_text(*args, told=Told(), teach=["f", "p", "n"]).splitlines()
    plain = probe_text(*args, told=Told()).splitlines()

    said = [lines.index(f"- {line}") for line in ("f", "p", "n")]
    assert said == sorted(said) and said[2] == said[0] + 2
    heading = lines[said[0] - 1]
    asked = [label for label in RESULTS if label in LABELS["why"]]
    assert asked == [label for label in RESULTS if label != "picked_wrong"]
    for label in asked:
        (at,) = [n for n, line in enumerate(lines) if re.match(rf"- (\w+, )*{label}\b", line)]
        assert said[2] < at
        assert label in heading
    assert not [line for line in lines if line.startswith("- ") and "picked_wrong" in line]
    assert "picked_wrong" not in heading
    assert "on every other label it leaves them out" in heading
    assert "in your own words" in heading
    assert [line for line in lines if line not in plain] == [heading, "- f", "- p", "- n"]
    assert not [line for line in plain if line in ("- f", "- p", "- n")]
    assert "What a full answer covers:" in lines
    at = lines.index("What a full answer covers:")
    assert lines[at + 1 : at + 1 + len(question.expects)] == [
        f"- {point}" for point in VIEW.opening.why
    ]
    assert f"- answered_right: {VIEW.idea(state.chain[1]).pick.text}" in lines
    assert "lines the reply says first" in " ".join(PROBE_PROMPT.split())
