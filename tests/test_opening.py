import re
from typing import get_args

from tests.fakes import small
from tutor.lesson import GO_ON_TEXT, GREETING_TEXT, LEADS, OPENING_TEXT, PUMP_TEXT
from tutor.opening import (
    ASK_PROMPT,
    FIRST_LINE,
    FOLLOW_UP_LINE,
    GREETING_PROMPT,
    HOLD,
    HOLD_PROMPT,
    INTRO_PROMPT,
    LEAD_PROMPT,
    ORIENT_PROMPT,
    PREDICT_LEAD,
    PROBE_BRIDGE,
    PROBE_PROMPT,
    WAIT_LINES,
    WAIT_PROMPT,
    AskKind,
    ask_text,
    greeting,
    greeting_text,
    hold_text,
    intro_text,
    lead_text,
    orient_text,
    prediction_text,
    probe_text,
    wait_text,
)
from tutor.probe import Ask, ProbeState, Result
from tutor.prompt import LESSON_PROMPT, Message
from tutor.reply import LIVE_PROMPT, PREDICT_LINE, SURE_PENDING_LINE
from tutor.subject_map import MapQuestion, map_view


def test_the_opening_lines() -> None:
    assert greeting("PPO") == (
        "Hi! Today we're learning PPO. First, a few quick questions, so I don't spend your time "
        "on what you already know. If you haven't met something yet, just say not yet; that's a "
        "useful answer too. So, to start: what brings you to PPO, and have you built or used "
        "anything like it?"
    )
    assert HOLD == "Please hold tight while I prepare the lesson."
    assert PROBE_BRIDGE == "Let's begin with a question."
    assert PREDICT_LEAD == "Here is where we'll start. First, a prediction."
    assert WAIT_LINES == {
        "start": "I'm still working out where to start. It won't be long.",
        "picture": "I'm still preparing the first picture. It will be ready in a moment.",
    }
    assert LEADS == (OPENING_TEXT, GREETING_TEXT, GO_ON_TEXT, PUMP_TEXT)
    assert len(set(LEADS)) == 4 and all(text.isascii() for text in LEADS)


def test_the_lead_prompt_labels_disputes_or_other() -> None:
    labels = [line.split(":")[0] for line in LEAD_PROMPT.splitlines() if line.endswith(".")]
    assert "disputes" in labels and "other" in labels
    assert "probe_over" in LEAD_PROMPT
    assert LEAD_PROMPT.isascii()


def test_lead_texts_stay_out_of_the_lead_history() -> None:
    history = [
        Message(role="assistant", content=HOLD),
        Message(role="user", content="is it going to take long"),
        Message(role="assistant", content="Not long at all."),
        Message(role="user", content=GO_ON_TEXT),
        Message(role="user", content=GREETING_TEXT),
        Message(role="assistant", content=greeting("PPO")),
        Message(role="user", content=OPENING_TEXT),
    ]

    held = lead_text("PPO", False, history, "I trained a policy once")
    over = lead_text("PPO", True, history, "I trained a policy once")

    assert held == "\n".join(
        [
            "Subject: PPO",
            "probe_over: false",
            "",
            "Recent conversation, oldest first:",
            f"Tutor: {HOLD}",
            "Learner: is it going to take long",
            "Tutor: Not long at all.",
            f"Tutor: {greeting('PPO')}",
            "",
            "The learner now says: I trained a policy once",
        ]
    )
    assert over == held.replace("probe_over: false", "probe_over: true")
    assert not any(text in held for text in LEADS)


def test_the_orientation_input() -> None:
    answer = "I want to train a walking robot"
    history = [
        Message(role="user", content=GREETING_TEXT),
        Message(role="assistant", content=greeting("PPO")),
        Message(role="user", content=answer),
    ]

    text = orient_text("PPO", answer, history)

    assert "Subject: PPO" in text
    assert answer in text
    assert GREETING_TEXT not in text
    assert ORIENT_PROMPT.isascii()


def test_the_probe_input() -> None:
    view = map_view(small())
    state = ProbeState(view)
    ask = state.first(None)
    state.asked(ask, 0.0)
    question = state.question(ask)
    history = [Message(role="assistant", content=question.text)]

    nothing: dict[Result, None] = dict.fromkeys(get_args(Result))
    text = probe_text(
        "PPO", view, ask, question, nothing, False, False, "", history, "it picks actions"
    )

    policy = view.idea("policy")
    assert ask == Ask("policy", "explain")
    assert question.text in text
    assert all(expect in text for expect in question.expects)
    assert all(m.belief in text for m in policy.misconceptions)
    assert all(term in text for term in view.terms)
    others = [
        q.text
        for idea in view.ideas
        for q in (idea.predict, idea.explain, *idea.recall)
        if q.text != question.text
    ]
    assert not [other for other in others if other in text]
    transfer = [q.text for entry in small().transfer for q in entry.questions]
    assert not [t for t in transfer if t in text]
    assert text.endswith("The learner now says: it picks actions")
    assert FOLLOW_UP_LINE not in text and FIRST_LINE not in text
    assert "The pending question is a follow-up." not in text

    lines = probe_text("PPO", view, ask, question, nothing, True, False, "", [], "x").splitlines()
    assert FOLLOW_UP_LINE in lines
    assert "that tells me where to start" in FIRST_LINE

    follow_up = Ask("policy", "follow_up")
    asked = probe_text(
        "PPO", view, follow_up, question, nothing, False, False, "", [], "x"
    ).splitlines()
    assert "The pending question is a follow-up." in asked
    assert FIRST_LINE not in asked

    systems = (PROBE_PROMPT, LEAD_PROMPT, ORIENT_PROMPT, LIVE_PROMPT, LESSON_PROMPT)
    assert not [system for system in systems if "where to start" in system]
    assert PROBE_PROMPT.isascii() and FIRST_LINE.isascii() and FOLLOW_UP_LINE.isascii()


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


def test_the_prediction_input() -> None:
    question = map_view(small()).idea("clip").predict
    history = [
        Message(role="user", content=GO_ON_TEXT),
        Message(role="assistant", content=f"{PREDICT_LEAD} {question.text}"),
    ]

    text = prediction_text("PPO", question, history, "it stops the ratio growing")

    assert text == "\n".join(
        [
            "Subject: PPO",
            f"Pending question: {question.text}",
            "What a full answer covers, for judging only:",
            *(f"- {expect}" for expect in question.expects),
            PREDICT_LINE,
            "",
            "Recent conversation, oldest first:",
            f"Tutor: {PREDICT_LEAD} {question.text}",
            "",
            "The learner now says: it stops the ratio growing",
        ]
    )
    assert "disputes:" in LIVE_PROMPT and "answered_right:" in LIVE_PROMPT


def test_the_prediction_input_asks_sure() -> None:
    question = map_view(small()).idea("clip").predict

    asked = prediction_text("PPO", question, [], "it keeps growing")
    sure = prediction_text("PPO", question, [], "pretty sure", sure=True)

    assert PREDICT_LINE in asked.splitlines()
    assert SURE_PENDING_LINE in sure.splitlines()
    assert PREDICT_LINE not in sure


VIEW = map_view(small())
EXAMPLE_LINE = f"The running example: {VIEW.example}"
QUOTED = re.compile(r"[\"\u201c\u201d]")


def test_every_view_built_input_holds_the_example() -> None:
    question = VIEW.idea("policy").explain
    history = [Message(role="assistant", content=question.text)]
    kinds: tuple[AskKind, ...] = get_args(AskKind)
    nothing: dict[Result, None] = dict.fromkeys(get_args(Result))
    built = [
        greeting_text("PPO", VIEW.example),
        *(wait_text("PPO", awaited, VIEW.example, history) for awaited in ("start", "picture")),
        wait_text("PPO", "build", VIEW.example, []),
        intro_text("PPO", VIEW.example, "I want to train a robot", question),
        *(
            ask_text("PPO", VIEW.example, kind, question, history, "hint")
            for kind in kinds
            if kind != "background_again"
        ),
        probe_text(
            "PPO",
            VIEW,
            Ask("policy", "explain"),
            question,
            nothing,
            False,
            False,
            "a robot",
            history,
            "it acts",
        ),
    ]

    assert all(EXAMPLE_LINE in text.splitlines() for text in built)
    again = ask_text("PPO", VIEW.example, "background_again", None, history)
    assert "The running example" not in again and VIEW.example not in again
    assert "PPO" in again and all(text.isascii() for text in [*built, again])
    assert "The running example" not in hold_text("PPO") and "PPO" in hold_text("PPO")


def test_the_probe_input_names_the_question_due_per_result() -> None:
    state = ProbeState(VIEW)
    ask = state.first(None)
    state.asked(ask, 0.0)
    question = state.question(ask)
    returns, ratio = VIEW.idea("returns").explain, VIEW.idea("ratio").explain
    due: dict[Result, MapQuestion | None] = {
        "solid": returns,
        "partial": None,
        "wrong": ratio,
        "not_yet": None,
    }

    text = probe_text("PPO", VIEW, ask, question, due, False, False, "a bot", [], "it acts")
    ended = probe_text("PPO", VIEW, ask, question, due, False, True, "a bot", [], "it acts")

    lines = text.splitlines()
    assert f"- answered_right: {returns.text}" in lines
    assert f"- answered_wrong: {ratio.text}" in lines
    assert "- answered_partly: ask nothing" in lines
    assert "- not_yet, tell_me: ask nothing" in lines
    assert "Asked what brings them to PPO, the learner said: a bot" in lines
    lost = [line for line in ended.splitlines() if line not in lines]
    assert len(lost) == 1 and "lost" in lost[0] and "ask nothing" in lost[0]
    assert not [line for line in lines if "lost" in line]


def test_the_probe_prompt_has_lost_and_no_tutor_after_you() -> None:
    labels = [line.split(":")[0] for line in PROBE_PROMPT.splitlines() if ":" in line]
    assert "lost" in labels
    prompts = (
        PROBE_PROMPT,
        LEAD_PROMPT,
        GREETING_PROMPT,
        HOLD_PROMPT,
        WAIT_PROMPT,
        INTRO_PROMPT,
        ASK_PROMPT,
    )
    for prompt in prompts:
        flat = " ".join(prompt.split())
        assert "The tutor asks the next question after you" not in flat
        assert "tutor after you" not in flat
        assert "show you noticed it" not in flat
        assert prompt.isascii()
    line = "End every question you ask with a question mark."
    for prompt in (PROBE_PROMPT, GREETING_PROMPT, INTRO_PROMPT, ASK_PROMPT):
        assert prompt.splitlines().count(line) == 1
    assert "build on it without saying it back" in " ".join(LEAD_PROMPT.split())


def test_the_new_prompts_supply_no_sentence() -> None:
    for prompt in (GREETING_PROMPT, HOLD_PROMPT, WAIT_PROMPT, INTRO_PROMPT, ASK_PROMPT):
        assert QUOTED.search(prompt) is None
    flat = " ".join(INTRO_PROMPT.split())
    assert re.search(r"\d", flat) is None
    assert re.search(r"\bwords\b", flat.replace("own words", "")) is None
    assert "Do not end with a question" not in flat
