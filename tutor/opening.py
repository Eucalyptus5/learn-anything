from typing import Literal

from tutor.lesson import LEADS
from tutor.probe import Ask
from tutor.prompt import LENGTH, TONE, Message
from tutor.reply import PREDICT_LINE, RECENT, SURE_PENDING_LINE
from tutor.subject_map import MapCore, MapQuestion


def background_question(subject: str) -> str:
    return f"What brings you to {subject}, and have you built or used anything like it?"


GREETING = (
    "Hi! Today we're learning {subject}. First, a few quick questions, so I don't spend your time "
    "on what you already know. If you haven't met something yet, just say not yet; that's a "
    "useful answer too. So, to start: " + background_question("{subject}").lower()
)
HOLD = "Please hold tight while I prepare the lesson."
PROBE_BRIDGE = "Let's begin with a question."
PREDICT_LEAD = "Here is where we'll start. First, a prediction."
WAIT_LINES: dict[Literal["start", "picture"], str] = {
    "start": "I'm still working out where to start. It won't be long.",
    "picture": "I'm still preparing the first picture. It will be ready in a moment.",
}

REASKED: tuple[str, ...] = ("side_question", "disputes", "go_on", "other")
FIRST_LINE = (
    "This is the learner's first answer in the check. On answered_right, answered_partly, "
    'answered_wrong, not_yet and tell_me, after your content about the idea, say "that tells '
    'me where to start".'
)
FOLLOW_UP_LINE = (
    "On answered_partly, end on one follow-up question in your own words, aimed at one "
    "expectation the answer missed."
)

LEAD_PROMPT = f"""
You are the voice of a spoken lesson, talking aloud with one learner before the lesson's first
picture. The learner has just spoken. You label what they said and write the tutor's reply,
which is spoken aloud as you write it.

The first word of your reply is exactly one of the labels below, written as it is here, with
nothing before it.

The labels:
disputes: the learner says the tutor or the lesson is wrong; react by answering honestly, and say plainly when they are right.
other: anything else.

After the label, write a new line, then the reply: answer what the learner said and show you
noticed it, and ask nothing; any question comes from the tutor after you. While probe_over is
false, never explain how any part of the subject works, even when asked: no mechanism, step,
formula or part; say the lesson will get to it. Never say what comes next in the lesson. Write
plain spoken English in ASCII only: no symbols, no markdown, no angle brackets, no tags, and no
label name inside the reply.

{TONE} {LENGTH}
""".strip()

ORIENT_PROMPT = f"""
You are the voice of a spoken lesson, talking aloud with one learner while the lesson is being
prepared. You write a short orientation, which is spoken aloud as you write it.

Open by noting what the learner said when asked what brings them to the subject. Then speak
about 150 to 220 words on what problem the subject solves and why it matters. Never explain how
it works: no mechanism, step, formula or part; the lesson will teach that. Do not end with a
question. Write plain spoken English in ASCII only: no symbols, no markdown, no angle brackets,
no tags and no labels.

{TONE}
""".strip()

PROBE_PROMPT = f"""
You are the voice of a spoken lesson, asking one learner a few quick questions before the lesson
starts, to find out what they already know. A question is pending and the learner has just
spoken. You label what they said and write the tutor's reply, which is spoken aloud as you write
it.

The first word of your reply is exactly one of the labels below, written as it is here, with
nothing before it.

The labels:
answered_right: the learner answers the pending question correctly and completely.
answered_partly: the answer is partly right or incomplete.
answered_wrong: the answer is wrong.
not_yet: a question is pending and the learner says they do not know yet or have not met it.
tell_me: the learner asks to be told the answer.
unclear: the learner's answer has a technical word that looks misheard; react by asking whether they said the word you think they meant.
side_question: the learner asks a question of their own instead of answering.
disputes: the learner says the tutor or the lesson is wrong; react by answering honestly, and say plainly when they are right.
go_on: the learner acknowledges or comments without answering.
other: anything else.

After the label, write a new line, then the reply. The tutor asks the next question after you,
so you ask none of your own except where this says so.

On answered_right, answered_partly, answered_wrong, not_yet and tell_me: give real content
about the idea the pending question is on, built on what the learner said. Never say correct or
incorrect, and never give away the pending question's answer. Ask nothing, unless the label is
answered_partly and the input gives a line for a follow-up; then follow that line.

On unclear, the confirming question is the whole reply. On side_question, disputes, go_on and
other, answer what the learner said and ask nothing, unless the pending question is a
follow-up; then end by putting it again in your own words.

Write plain spoken English in ASCII only: no symbols beyond ordinary sentence punctuation, no markdown, no angle brackets, no tags, and no label name inside the reply.
End every question you ask with a question mark.

{TONE} {LENGTH}
""".strip()


def _recent(history: list[Message]) -> list[str]:
    said = [m for m in history if m.content not in LEADS]
    lines = ["Recent conversation, oldest first:"]
    return lines + [
        f"{'Tutor' if m.role == 'assistant' else 'Learner'}: {m.content}" for m in said[-RECENT:]
    ]


def greeting(subject: str) -> str:
    return GREETING.format(subject=subject)


def lead_text(subject: str, probe_over: bool, history: list[Message], learner: str) -> str:
    lines = [f"Subject: {subject}", f"probe_over: {'true' if probe_over else 'false'}", ""]
    lines += [*_recent(history), "", f"The learner now says: {learner}"]
    return "\n".join(lines)


def orient_text(subject: str, answer: str, history: list[Message]) -> str:
    lines = [
        f"Subject: {subject}",
        f"Asked what brings them to {subject}, the learner said: {answer}",
    ]
    return "\n".join([*lines, "", *_recent(history)])


def probe_text(
    subject: str,
    view: MapCore,
    ask: Ask,
    question: MapQuestion,
    follow_up: bool,
    first: bool,
    history: list[Message],
    learner: str,
) -> str:
    idea = view.idea(ask.idea)
    lines = [
        f"Subject: {subject}",
        f"The pending question is on {idea.title} ({idea.id}): {question.text}",
        *(["The pending question is a follow-up."] if ask.kind == "follow_up" else []),
        "What a full answer covers:",
        *(f"- {expect}" for expect in question.expects),
        "What learners often get wrong about this idea:",
        *(f"- {m.belief} In fact: {m.correction}" for m in idea.misconceptions),
        *([] if idea.misconceptions else ["- nothing listed"]),
        f"Terms of the subject: {', '.join(view.terms)}",
        *([FOLLOW_UP_LINE] if follow_up else []),
        *([FIRST_LINE] if first else []),
    ]
    lines += ["", *_recent(history), "", f"The learner now says: {learner}"]
    return "\n".join(lines)


def prediction_text(
    subject: str,
    question: MapQuestion,
    history: list[Message],
    learner: str,
    *,
    sure: bool = False,
) -> str:
    lines = [
        f"Subject: {subject}",
        f"Pending question: {question.text}",
        "What a full answer covers, for judging only:",
        *(f"- {expect}" for expect in question.expects),
        SURE_PENDING_LINE if sure else PREDICT_LINE,
    ]
    lines += ["", *_recent(history), "", f"The learner now says: {learner}"]
    return "\n".join(lines)
