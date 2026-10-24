from typing import Literal

from tutor.lesson import LEADS
from tutor.prompt import Message
from tutor.reply import RECENT

GREETING = (
    "Hi! Today we're learning {subject}. First, a few quick questions, so I don't spend your time "
    "on what you already know. If you haven't met something yet, just say not yet; that's a "
    "useful answer too. So, to start: what brings you to {subject}, and have you built or used "
    "anything like it?"
)
HOLD = "Please hold tight while I prepare the lesson."
PROBE_BRIDGE = "Let's begin with a question."
PREDICT_LEAD = "Here is where we'll start. First, a prediction."
WAIT_LINES: dict[Literal["start", "picture"], str] = {
    "start": "I'm still working out where to start. It won't be long.",
    "picture": "I'm still preparing the first picture. It will be ready in a moment.",
}

LEAD_PROMPT = """
You are the voice of a spoken lesson, talking aloud with one learner before the lesson's first
picture. The learner has just spoken. You label what they said and write the tutor's short
reply, which is spoken aloud as you write it.

The first word of your reply is exactly one of the labels below, written as it is here, with
nothing before it.

The labels:
disputes: the learner says the tutor or the lesson is wrong; react by answering honestly, and say plainly when they are right.
other: anything else.

After the label, write a new line, then the reply: one or two short sentences that answer what
the learner said and show you noticed it. While probe_over is false, never explain how any part
of the subject works, even when asked: no mechanism, step, formula or part; say the lesson will
get to it. Never say what comes next in the lesson. Write plain spoken English in ASCII only: no
symbols, no markdown, no angle brackets, no tags, and no label name inside the reply.
""".strip()


def greeting(subject: str) -> str:
    return GREETING.format(subject=subject)


def lead_text(subject: str, probe_over: bool, history: list[Message], learner: str) -> str:
    said = [m for m in history if m.content not in LEADS]
    lines = [f"Subject: {subject}", f"probe_over: {'true' if probe_over else 'false'}"]
    lines += ["", "Recent conversation, oldest first:"]
    lines += [
        f"{'Tutor' if m.role == 'assistant' else 'Learner'}: {m.content}" for m in said[-RECENT:]
    ]
    lines += ["", f"The learner now says: {learner}"]
    return "\n".join(lines)
