from tests.fakes import small
from tutor.lesson import GO_ON_TEXT, GREETING_TEXT, LEADS, OPENING_TEXT, PUMP_TEXT
from tutor.opening import (
    HOLD,
    LEAD_PROMPT,
    ORIENT_PROMPT,
    PREDICT_LEAD,
    PROBE_BRIDGE,
    PROBE_PROMPT,
    WAIT_LINES,
    greeting,
    lead_text,
    orient_text,
    prediction_text,
    probe_text,
)
from tutor.probe import Ask, ProbeState
from tutor.prompt import Message
from tutor.reply import LIVE_PROMPT, PREDICT_LINE, SURE_PENDING_LINE
from tutor.subject_map import map_view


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


def line_for(text: str, label: str) -> str:
    (line,) = [line for line in text.splitlines() if line.startswith(f"{label}:")]
    return line


def test_the_probe_reply_input() -> None:
    view = map_view(small())
    state = ProbeState(view)
    ask = state.first(None)
    index = state.asked(ask, 0.0)
    moves = state.moves(index, False, 0.0)
    shown = {
        result: None if move is None else (move, state.question(move))
        for result, move in moves.items()
    }
    question = state.question(ask)
    history = [Message(role="assistant", content=question.text)]

    text = probe_text("PPO", view, ask, question, shown, history, "subtract the two")

    advantage = view.idea("advantage")
    assert ask == Ask("advantage", "first_step")
    assert question.text in text
    assert all(expect in text for expect in question.expects)
    assert all(m.belief in text for m in advantage.misconceptions)
    assert all(term in text for term in view.terms)
    right = line_for(text, "answered_right")
    assert "clip" in right and view.idea("clip").first_step.text in right
    partly = line_for(text, "answered_partly")
    assert "follow-up" in partly and "advantage" in partly and question.text in partly
    for label in ("answered_wrong", "not_yet", "tell_me"):
        line = line_for(text, label)
        assert "returns" in line and view.idea("returns").first_step.text in line
    assert text.endswith("The learner now says: subtract the two")
    transfer = [q.text for entry in small().transfer for q in entry.questions]
    assert not [t for t in transfer if t in text]

    ended = probe_text("PPO", view, ask, question, dict.fromkeys(shown), [], "no idea")
    for label in ("answered_right", "answered_partly", "answered_wrong", "not_yet", "tell_me"):
        assert line_for(ended, label) == f"{label}: no question follows."
    assert PROBE_PROMPT.isascii() and "that tells me where to start" in PROBE_PROMPT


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
