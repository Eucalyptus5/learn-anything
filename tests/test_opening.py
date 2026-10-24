from tutor.lesson import GO_ON_TEXT, GREETING_TEXT, LEADS, OPENING_TEXT
from tutor.opening import (
    HOLD,
    LEAD_PROMPT,
    PREDICT_LEAD,
    PROBE_BRIDGE,
    WAIT_LINES,
    greeting,
    lead_text,
)
from tutor.prompt import Message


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
    assert LEADS == (OPENING_TEXT, GREETING_TEXT, GO_ON_TEXT)
    assert len(set(LEADS)) == 3 and all(text.isascii() for text in LEADS)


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
