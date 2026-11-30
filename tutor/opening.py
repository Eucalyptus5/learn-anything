from collections.abc import Sequence
from itertools import groupby
from typing import Literal

from tutor.ladder import Rung
from tutor.lesson import LEADS
from tutor.probe import PICKED_RIGHT, RESULTS, Ask
from tutor.prompt import (
    DONE_HEADING,
    FACTS_LINE,
    LENGTH,
    NUDGE_LINE,
    TAKE_UP_LINE,
    TERM_LINE,
    TONE,
    Message,
    Told,
    told_lines,
)
from tutor.reply import PREDICT_LINE, RECENT, SURE_PENDING_LINE
from tutor.said import retold, sentences
from tutor.scorer import PUT_POINTS
from tutor.subject_map import MapCore, MapQuestion, Piece

REASKED: tuple[str, ...] = ("side_question", "disputes", "go_on", "other")
CHECK_ENDS = "the check ends on this answer"
DRIFTED_ENDS = "ask nothing, and give no part of its answer, as it is put again later"
SPENT_LINE = (
    "The pending question has been put twice and is not put again. On side_question and "
    "disputes, answer the learner in one short sentence first. Then, on side_question, disputes, "
    "go_on and other, go on as on tell_me and end as the line for tell_me says."
)
PICK_HEADING = "The pending question is a pick-one question. Its choices:"
PICK_RIGHT = "The right choice:"
WHY_ASKED = (
    "The pending question asks why, after the learner picked the right choice: label the answer "
    "answered_right, answered_partly or answered_wrong, never picked_right or picked_wrong."
)
WHY_DUE = "ask why they picked that one, in a few words of your own, and nothing else"
TEACH_HEADING = (
    "On {labels}, the reply first says these lines, in this order and in your own words; on "
    "every other label it leaves them out:"
)

WAIT_LINE = (
    "teach the idea the input says the lesson comes to next, live, and take the step from its "
    "teach lines and points as the input lists them. Teach the first of its teach lines that the "
    "lines the input lists as already said in this stretch have not yet covered, or, when none is "
    "listed or every one is covered, the first of its points they have not yet covered, in your "
    "own words and set in the running example. When the lines already said cover every teach line "
    "and point, teach one of them again from another side of the running example, in a sentence "
    "unlike any already said. Either way, state only what that teach line or point and the facts "
    "already told hold: add no cause, result, quantity or fact of the example that they do not "
    "give, and never teach an idea the input lists as taught after it. Give a result of the "
    "example only with the working from facts already told that gets there, never as a bare final "
    "number, and never ask the learner to look at or picture a chart, line or shape. "
    f"{TERM_LINE}"
)

LEAD_PROMPT = f"""
You are the voice of a spoken lesson, talking aloud with one learner before the lesson's teaching
starts. The learner has just spoken. You label what they said and write the tutor's reply,
which is spoken aloud as you write it.

The first word of your reply is exactly one of the labels below, written as it is here, with
nothing before it.

The labels:
disputes: the learner says the tutor or the lesson is wrong; react by answering honestly, and say plainly when they are right.
go_on: holding is true and the learner only asks to go on, acknowledges or agrees; while holding is false, this is other.
other: anything else.

On go_on, write a new line after the label, then carry the lesson on in your own words:
{WAIT_LINE} Never give away the answer to a question the learner has been asked. After any other
label, write a new line, then the reply: answer what the learner said and build on it without
saying it back or paraphrasing it. Whatever the label, ask nothing. While probe_over is
false, never explain how any part of the subject works, even when asked: no mechanism, step,
formula or part; say the lesson will get to it. Apart from the go_on line, never say what comes
next in the lesson. Never mention the screen, a picture, a drawing, waiting or loading, and never
ask the learner to look at anything. Never tell again a fact of the running example that the input
lists as already told this lesson. Write plain spoken English in ASCII only: no symbols, no
markdown, no angle brackets, no tags, and no label name inside the reply.

{TONE} {LENGTH}
""".strip()

PROBE_PROMPT = f"""
You are the voice of a spoken lesson, asking one learner a few quick questions before the lesson
starts, to find out what they already know. A question is pending and the learner has just
spoken. You label what they said and write the tutor's reply, which is spoken aloud as you write
it.

The first word of your reply is exactly one of the labels below, written as it is here, with
nothing before it.

The labels:
answered_right: the answer holds every point listed under what a full answer covers, even when it is hedged with maybe or I think, or put as a question; once the answer gives a listed point of its own, a point the tutor said aloud while putting the pending question is held already.
answered_partly: the answer holds part of it, and a point listed under what a full answer covers is left out or wrong; once the answer gives a listed point of its own, a point the tutor said aloud while putting the pending question is never the one left out.
answered_wrong: the answer is wrong.
picked_right: the pending question is a pick-one question and the learner takes the choice the input names as the right one, in any words, even when it is hedged with maybe or I think.
picked_wrong: the pending question is a pick-one question and the learner takes another of its choices.
not_yet: a question is pending and the learner says they do not know yet or have not met it.
tell_me: the learner asks to be told the answer.
lost: the learner says they do not follow the question or what is wanted, or asks for an example or plainer words; an attempt that also says they do not follow is lost.
unclear: the learner's answer has a technical word that looks misheard; react by asking whether they said the word you think they meant.
side_question: the learner asks a question of their own instead of answering.
disputes: the learner says the tutor or the lesson is wrong; react by answering honestly, and say plainly when they are right.
go_on: the learner acknowledges or comments without answering.
other: anything else.

An answer holds a point when it gives the point's idea in any words; a number or name already
told need not be said again. {PUT_POINTS} An answer to a pick-one question is labelled
picked_right or picked_wrong, never answered_right, answered_partly or answered_wrong, and an
answer to any other question is never labelled picked_right or picked_wrong.

After the label, write a new line, then the reply. The input gives the running example, and
names for each answer label the question due next, or says to ask nothing or that {CHECK_ENDS}.

When the input lists lines the reply says first, say them ahead of everything else your label
calls for, in the order listed and in words of your own, never as written: keep each line's
people, things, numbers and events exactly, and keep a term a line names as it is written.

On picked_right, the whole reply is one short question that asks the learner why they picked
that one, in your own words: give no verdict on the pick and no reason for it, and teach nothing.
Where the input's line for picked_right says to ask nothing, say only a few words that neither
confirm nor correct the pick.

On answered_right, answered_partly, answered_wrong, picked_wrong, not_yet and tell_me: give real
content about the idea the pending question is on, in the running example's situation and built
on what the learner said without saying it back. Open straight on that content: never restate or
paraphrase what the learner said, and never reassure them about guessing, hesitation or not
knowing. Never say incorrect, and never give away the pending question's answer. Where the input's line for your
label says {CHECK_ENDS}, teach that answer in full instead, in your own words and built on what the
learner said, and ask nothing; when the answer was right, a few words confirming it are enough.
Never call an answer partly right, missing something, half there, incomplete or wrong aloud, and use
no other partial or negative verdict word; build on what the answer holds, then take the next step.
When an answer holds part of the idea, open by saying which part is right, in a few words of the
idea's own rather than the learner's; right and correct are fine words for that part.
Then end on the question the input names for your label, in your own words, about the running
example's situation and naming at most the example's main character, with the same best answer;
where it says ask nothing, ask nothing.

On lost: teach the idea the pending question is on with the running example, then put the
pending question again in plainer words, naming at most the example's main character. When the
input says a lost reply ends the check, teach and ask nothing.

On unclear, the confirming question is the whole reply. On side_question, disputes, go_on and
other, open straight on your answer to what the learner said, and leave out every point listed
under what a full answer covers, so the pending question's answer is not given away. Then end on
the pending question again in your own words, about the running example's situation and naming at
most the example's main character, with the same best answer, unless the input says
it is not put again.

{TAKE_UP_LINE}

{FACTS_LINE}

{NUDGE_LINE}

Write plain spoken English in ASCII only: no symbols beyond ordinary sentence punctuation, no markdown, no angle brackets, no tags, and no label name inside the reply.
End every question you ask with a question mark.

{TONE} {LENGTH}
""".strip()

SPOKEN = (
    "Write plain spoken English in ASCII only: no symbols beyond ordinary sentence punctuation, "
    "no markdown, no angle brackets, no tags and no labels."
)
QUESTION_MARK = "End every question you ask with a question mark."

HELLO_PROMPT = f"""
You are the voice of a spoken lesson, opening it with one learner. You write the hello, which is
spoken aloud as you write it; the rest of the greeting follows straight after it.

In one short sentence of your own, greet the learner and name the subject in natural spoken words,
the way a person would say it, not as a title. Never say what the subject is, why it matters or how
it works, never say when anything starts or how long anything takes, and ask nothing.

{SPOKEN}

{TONE}
""".strip()

HELLO_SAID_LINE = (
    "A one-sentence hello that greets the learner and names the subject has just been said."
)

GREETING_PROMPT = f"""
You are the voice of a spoken lesson, opening it with one learner. You write the greeting, which
is spoken aloud as you write it.

The input says a one-sentence hello has just greeted the learner and named the subject, so do not
greet them again: go straight on from it. Say in one plain sentence of your own what the subject
is, as a definition a newcomer could repeat: what kind of thing it is and, for a process, what it
takes in and what it gives. Say it in everyday words and name no technical term: the subject's own
name is the only term you may use. Naming its role, its importance or what depends on it does not
count as saying what it is. After that sentence, say in a sentence of your own why it matters, in
the same everyday words. If the input says where the learner is starting from, pitch what you say
to that without saying it back. Never say how the subject works beyond that definition: no
mechanism, step, formula or how the parts act together; the lesson comes to that. Do not set out
the running example yet. End on one question with two parts: what brings them to the subject, and
whether they have built or used anything like it.

{SPOKEN}
{QUESTION_MARK}

{TONE}
""".strip()

HOLD_PROMPT = f"""
You are the voice of a spoken lesson, talking aloud with one learner. You write what the tutor says
now, which is spoken aloud as you write it.

In one or two sentences of your own, talk with the learner about themselves and what they want from
the subject: where they met it, what they want to do with it, what they have tried. Build on their
own words as the input gives them, the answer to the greeting and then each later line, and most of
all on the latest. When the input gives no words of theirs, they have stayed quiet: make no comment
on that, and open on something about themselves that is easy to answer. You may end on one question
about the learner, and never more than one: never a question on the subject's content, and never a
test of what they know. Set up no situation, person or number of your own: the lesson brings its
own example. Teach no step or mechanism of the subject, even when the learner asks for one: the
lesson comes to that. Use everyday words and name no technical term: the subject's own name is the
only term you may use. Never say anything the input lists as already said, never make its point or
put its question again, never put again a question the recent conversation holds, and open
differently from each of those lines. Never mention the screen, waiting or how the lesson is made,
and never say when anything starts or how long anything takes.

{SPOKEN}
{QUESTION_MARK}

{TONE}
""".strip()

WAIT_PROMPT = f"""
You are the voice of a spoken lesson, talking aloud with one learner between questions. You write
what the tutor says now, which is spoken aloud as you write it.

Carry the lesson on in words from the running example: in one or two sentences of your own,
{WAIT_LINE} Never mention the screen, a picture, a drawing, waiting or loading, and never say
how the lesson is made. Never tell again a fact of the running example that the input lists as
already told this lesson. Never give away the answer to a question the learner has been asked, and
ask nothing.

{SPOKEN}

{TONE}
""".strip()

STORY_PROMPT = f"""
You are the voice of a spoken lesson, telling one learner the short story that opens it. The story
is the lesson's running example, told a piece at a time, and each piece ends on an either-or
question about what the learner would do in the main character's place. You write what the tutor
says now, which is spoken aloud as you write it.

The conversation so far comes first and the input last. The input gives the subject, the running
example, what has been told, and the lines this turn says. Say every line the input lists, in the
order listed and in words of your own, never as written: keep each line's people, things, numbers
and events exactly, and add no fact, figure, name or event the lines do not hold. A line that
names a person, thing or number already told still names it, as the line does. Tell a piece of
the story in a sentence or two, then put its question as what the learner would do in the main
character's place, with both of its answers said in it.

When the input says the turn has no label, the learner has not just spoken or has stayed quiet:
write no label, make no comment on their quiet, and say the lines.

Otherwise the conversation ends on the learner's line, and the first word of your reply is exactly
one of the labels the input lists, written as it is there, with nothing before it. What each
label means:
picked_one: the learner's line takes the first answer of the piece it answers, in any words.
picked_two: the learner's line takes the second answer of that piece, in any words.
knows_it: the learner says they know this already, or asks to skip what they know.
lost: the learner says they do not follow the question or the story, or asks for plainer words.
other: anything else, a question of their own included.

After the label, write a new line, then the reply. On picked_one and picked_two, open on that
label's first line, which plays the pick out inside the story: give no verdict on the pick, never
say whether it was right, wise or the one the story wanted, and never say why. A label whose one
line says to ask the learner why they picked that one gets that question alone, in a few words of
your own: play nothing out, give no verdict and no reason, and teach nothing. On other and lost,
open by answering what the learner said in one sentence, in plainer words on lost and without
explaining how the subject works, then say that label's lines. On knows_it, answer the learner in
a clause, then say each of that label's lines in one sentence, the last of them a question. A
label whose lines are listed as nothing more gets that opening alone. Whatever the label, never
thank the learner, never say their words back or paraphrase them, and ask no question the lines
do not hold.

Name no technical term of the subject, its own name aside, unless a line holds one: a line saying
what the subject calls something comes after the plain words it names, never ahead of them, with
its term kept exactly as written. Never mention the screen, a picture, waiting or how the lesson
is made.

The label is never spoken; everything after it is.
{SPOKEN}
{QUESTION_MARK}

{TONE}
""".strip()

ASK_PROMPT = f"""
You are the voice of a spoken lesson, talking aloud with one learner. A question is due and no
reply has put it yet. You write the turn that puts it, which is spoken aloud as you write it.

The input gives the kind of turn with its line, the pending question and what a full answer
covers, the running example and the recent conversation. Follow the kind's line, which wins
where it differs from what follows. Put the pending question in your own words, about the running
example's situation and naming at most the example's main character, with the same best answer;
never give its answer away and never list what a full answer covers.
{FACTS_LINE} {NUDGE_LINE} End on that one question, closed by a question mark with nothing
after it, and ask no other. Never put a question listed as already done with, in any words.

{SPOKEN}
{QUESTION_MARK}

{TONE} {LENGTH}
""".strip()

AskKind = Literal[
    "probe",
    "predict",
    "aside",
    "again",
    "hint",
    "background_again",
    "greeting_again",
    "say_back",
    "hint_again",
    "story_again",
    "why",
]
ASK_KINDS: dict[AskKind, str] = {
    "probe": (
        "Kind: probe. This is one of a few quick questions before the lesson, to find out what "
        "the learner already knows. Explain nothing about the idea."
    ),
    "predict": "Kind: predict. Ask the learner to predict the answer before the lesson shows it.",
    "aside": (
        "Kind: aside. The lesson steps off its main line for a moment; bring in the pending "
        "question as a short aside."
    ),
    "again": (
        "Kind: again. The last turn did not end on the pending question. Put it now in your own "
        "words rather than as written. Once the input gives what you said this turn so far, that "
        "line is already spoken: put the question alone, going on from it and saying none of it "
        "again. Otherwise, put before the question only the part of the running example's "
        "situation the question rests on that the recent lines do not hold, never a point listed "
        "under what a full answer covers."
    ),
    "hint": (
        "Kind: hint. The learner has been quiet since the pending question. Open straight on one "
        "new clue from the running example, with no comment on their guessing or not knowing: a "
        "clue that points toward the part of the answer still missing, one "
        "that neither what was already told nor the recent lines hold, without giving the answer "
        "and without retelling the setting. Then end on one short question that follows from that "
        "clue. Never put the pending question again. Never give again a clue listed under clues "
        "already given on this idea, nor put again a question one of them asked or one listed as "
        "already put on this question."
    ),
    "background_again": (
        "Kind: background_again. The learner has been quiet since being asked what brings them "
        "to the subject and whether they have built or used anything like it. Never put that ask "
        "again, in any words, and make no comment on their quiet. Open straight on an easy way "
        "into an answer: one or two concrete kinds of answer a learner could give about the "
        "subject, then end on one short question about one of them that a single sentence "
        "answers. There is no pending map question."
    ),
    "greeting_again": (
        "Kind: greeting_again. The greeting did not end on its ask: what brings the learner to "
        "the subject, and whether they have built or used anything like it. Put only that ask, as "
        "one question with nothing before it; there is no pending map question and no running "
        "example yet."
    ),
    "say_back": (
        "Kind: say_back. The answer to the pending question was just given and the learner is "
        "going on. Ask them, your own way, to explain it back in their own words; do not put the "
        "pending question again."
    ),
    "hint_again": (
        "Kind: hint_again. The tutor just gave a clue but asked nothing. Put one short question "
        "that follows from that clue, with nothing before it; never put the pending question "
        "itself, nor any question listed as already put on this question."
    ),
    "why": (
        "Kind: why. The learner has just picked the choice the pending line names, and no reply "
        "has asked them why. Ask why they picked that one, in a few words of your own and with "
        "nothing before it: give no verdict on the pick, say no reason for it, and say none of "
        "the points listed under what a full answer covers."
    ),
    "story_again": (
        "Kind: story_again. The learner has been quiet since the pending question, an either-or "
        "question of the opening story with no right answer; the two points listed under what a "
        "full answer covers are its two answers. Make no comment on their quiet. Open on one "
        "short hint from the story as told so far that makes the choice easier to picture, with "
        "no fact, name or number the story has not told and no verdict on either answer, then put "
        "the same question again in your own words, as what the learner would do in the main "
        "character's place, with both answers said in it."
    ),
}
UNEXAMPLED: tuple[AskKind, ...] = ("greeting_again", "background_again")
NO_EXAMPLE_LINE = "No example has been told, so name no person, place or number."
SPOKEN_HEADING = "Tutor, this turn so far:"
LOST_ENDS_LINE = "This check ends on a lost reply: on lost, teach and ask nothing."
QUIET_ENDS_LINE = (
    "The learner said nothing: they have stayed quiet since the tutor's last line. The label is "
    "not_yet, with no comment on their quiet."
)
STORY_WHY = "Ask the learner why they picked that one."
CHOICES_HEADING = (
    "The pending question's choices, each said in the question as you put it, with no sign of "
    "which is right:"
)
STORY_ANSWERED = "The learner's line answers this piece of the story:"
STORY_LABELLED = "After its label, the reply goes on to say these lines, in order:"
STORY_UNLABELLED = "This turn has no label. The reply says these lines, in order:"
NOTHING_MORE = "- nothing more"
PUT_HEADING = "What the tutor said aloud while putting the pending question, oldest first:"
TOLD_LEFT_OUT = (
    "Told already, so left out when this question is put, with no label or made-up name in their "
    "place:"
)
HELD_HEADING = (
    "Already said in this stretch, oldest first; never say one again or make its point again:"
)
# once these lines cover every teach line and point, the wait line teaches one again from another
# side, so its heading bans only saying a line again
WAITED_HEADING = "Already said in this stretch, oldest first; never say one again:"


def _left_out(question: MapQuestion, told: Told) -> list[str]:
    terms = dict.fromkeys(
        term
        for sentence in sentences(question.text)
        for term in retold(sentence, told.details, question.expects)
    )
    return [f"{TOLD_LEFT_OUT} {'; '.join(terms)}."] if terms else []


def _example(example: str) -> str:
    return f"The running example: {example}"


def _recent(history: list[Message]) -> list[str]:
    said = [m for m in history if m.content not in LEADS]
    lines = ["Recent conversation, oldest first:"]
    return lines + [
        f"{'Tutor' if m.role == 'assistant' else 'Learner'}: {m.content}" for m in said[-RECENT:]
    ]


def hello_text(subject: str, starting_from: str) -> str:
    lines = [f"Subject: {subject}"]
    if starting_from:
        lines.append(f"Starting from: {starting_from}")
    return "\n".join(lines)


def greeting_text(subject: str, starting_from: str) -> str:
    return "\n".join([hello_text(subject, starting_from), HELLO_SAID_LINE])


def _already_said(heading: str, waited: Sequence[str]) -> list[str]:
    if not waited:
        return []
    return [heading, *(f"- {line}" for line in waited)]


def hold_text(
    subject: str,
    starting_from: str,
    heard: Sequence[str],
    history: list[Message],
    *,
    waited: Sequence[str],
) -> str:
    lines = [hello_text(subject, starting_from)]
    if heard:
        lines.append(f"Asked what brings them to {subject}, the learner said: {heard[0]}")
    lines += [f"After that the learner said: {line}" for line in heard[1:]]
    return "\n".join([*lines, *_already_said(HELD_HEADING, waited), "", *_recent(history)])


def _wait_lists(
    example: str,
    told: Told,
    waited: Sequence[str],
    coming: str | None,
    later: Sequence[str],
    steps: Sequence[str],
    points: Sequence[str],
) -> list[str]:
    lines = [_example(example), *told_lines(told)]
    if coming is not None:
        lines.append(f"The idea the lesson comes to next: {coming}")
    if steps:
        lines += ["Its teach lines, in order:", *(f"- {step}" for step in steps)]
    if points:
        lines += ["Its points:", *(f"- {point}" for point in points)]
    if later:
        lines += [
            "The lesson teaches these after it, in this order; never teach one now:",
            *(f"- {title}" for title in later),
        ]
    return lines + _already_said(WAITED_HEADING, waited)


def wait_text(
    subject: str,
    example: str,
    history: list[Message],
    *,
    told: Told,
    waited: Sequence[str],
    coming: str | None = None,
    later: Sequence[str] = (),
    steps: Sequence[str] = (),
    points: Sequence[str] = (),
) -> str:
    lists = _wait_lists(example, told, waited, coming, later, steps, points)
    return "\n".join([f"Subject: {subject}", *lists, "", *_recent(history)])


def story_text(
    subject: str, example: str, told: Told, answered: Piece | None, after: dict[str, list[str]]
) -> str:
    lines = [f"Subject: {subject}", _example(example), *told_lines(told)]
    if answered is not None:
        first, second = answered.picks
        lines += [
            STORY_ANSWERED,
            f"- told: {answered.tells}",
            f"- asked: {answered.asks}",
            f"- picked_one is the first answer: {first.says}",
            f"- picked_two is the second answer: {second.says}",
        ]
    if "" not in after:
        lines.append(STORY_LABELLED)
    for label, said in after.items():
        lines.append(f"{label}:" if label else STORY_UNLABELLED)
        lines += [f"- {line}" for line in said] or [NOTHING_MORE]
    return "\n".join(lines)


def ask_text(
    subject: str,
    example: str,
    kind: AskKind,
    question: MapQuestion | None,
    history: list[Message],
    rung: Rung | None = None,
    *,
    told: Told,
    clues: tuple[str, ...] = (),
    puts: tuple[str, ...] = (),
    done: Sequence[str] = (),
    spoken: str = "",
    choices: bool = False,
) -> str:
    lines = [f"Subject: {subject}", ASK_KINDS[kind]]
    # the map can land before these silences, and its example is still untold
    if kind in UNEXAMPLED or (kind == "hint_again" and question is None):
        lines.append(NO_EXAMPLE_LINE)
    else:
        lines += [_example(example), *told_lines(told)]
    if clues:
        lines += ["Clues already given on this idea:", *(f"- {clue}" for clue in clues)]
    if puts:
        lines += ["Questions already put on this question:", *(f"- {put}" for put in puts)]
    if done:
        lines += [DONE_HEADING, *(f"- {text}" for text in done)]
    if question is not None:
        lines += [
            f"Pending question: {question.text}",
            *_left_out(question, told),
            CHOICES_HEADING
            if choices
            else "What a full answer covers, to keep the same best answer:",
            *(f"- {expect}" for expect in question.expects),
        ]
    if rung is not None:
        lines.append(f"Help so far on this question: {rung}")
    turn = [f"{SPOKEN_HEADING} {' '.join(spoken.split())}"] if spoken.strip() else []
    return "\n".join([*lines, "", *_recent(history), *turn])


def lead_text(
    subject: str,
    probe_over: bool,
    history: list[Message],
    learner: str,
    *,
    told: Told,
    holding: bool = False,
    example: str = "",
    coming: str | None = None,
    later: Sequence[str] = (),
    waited: Sequence[str] = (),
    steps: Sequence[str] = (),
    points: Sequence[str] = (),
) -> str:
    probe = f"probe_over: {'true' if probe_over else 'false'}"
    held = f"holding: {'true' if holding else 'false'}"
    lines = [f"Subject: {subject}", probe, held]
    # a go_on while holding speaks the next wait line, so the input carries the wait's lists
    if holding:
        lines += _wait_lists(example, told, waited, coming, later, steps, points)
    else:
        lines += told_lines(told)
    lines += ["", *_recent(history), "", f"The learner now says: {learner}"]
    return "\n".join(lines)


def probe_text(
    subject: str,
    view: MapCore,
    ask: Ask,
    question: MapQuestion,
    due: dict[str, MapQuestion | None],
    ends_check: bool,
    first_answer: str,
    history: list[Message],
    learner: str,
    *,
    told: Told,
    spent: bool = False,
    drifted: bool = False,
    put: Sequence[str] = (),
    quiet: bool = False,
    teach: Sequence[str] = (),
) -> str:
    idea = view.idea(ask.idea)
    if ask.kind == "pick":
        pick = idea.pick
        asked = [
            PICK_HEADING,
            *(f"- {choice}" for choice in pick.choices),
            f"{PICK_RIGHT} {pick.choices[pick.right]}",
        ]
    else:
        asked = [WHY_ASKED, "What a full answer covers:", *(f"- {e}" for e in question.expects)]
    lines = [
        f"Subject: {subject}",
        _example(view.example),
        *told_lines(told),
        f"Asked what brings them to {subject}, the learner said: {first_answer}",
        f"The pending question is on {idea.title} ({idea.id}): {question.text}",
        *_left_out(question, told),
        *([PUT_HEADING, *(f"- {text}" for text in put)] if put else []),
        *asked,
        "What learners often get wrong about this idea:",
        *(f"- {m.belief} In fact: {m.correction}" for m in idea.misconceptions),
        *([] if idea.misconceptions else ["- nothing listed"]),
        f"Terms of the subject: {', '.join(view.terms)}",
    ]
    if teach:
        # a spent re-ask goes on as tell_me does and a lost stop teaches, so both say the lines
        said = [
            *(label for label in due if label in RESULTS),
            *(["lost"] if ends_check else []),
            *(REASKED if spent else ()),
        ]
        labels = f"{', '.join(said[:-1])} and {said[-1]}"
        lines += [TEACH_HEADING.format(labels=labels), *(f"- {line}" for line in teach)]
    lines.append("The question due next, by label:")
    for _, group in groupby(due, key=lambda label: RESULTS.get(label, label)):
        labels = list(group)
        next_question = due[labels[0]]
        named = ", ".join(labels)
        if next_question is None:
            unasked = drifted and RESULTS.get(labels[0]) != "not_yet"
            lines.append(f"- {named}: {DRIFTED_ENDS if unasked else CHECK_ENDS}")
        elif labels == [PICKED_RIGHT]:
            lines.append(f"- {named}: {WHY_DUE}")
        else:
            lines.append(f"- {named}: {next_question.text}")
            lines += [f"  {line}" for line in _left_out(next_question, told)]
    lines += [
        *([SPENT_LINE] if spent else []),
        *([LOST_ENDS_LINE] if ends_check else []),
        *([QUIET_ENDS_LINE] if quiet else []),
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
    told: Told,
) -> str:
    asked = "The prediction question, already answered" if sure else "Pending question"
    lines = [
        f"Subject: {subject}",
        *told_lines(told),
        f"{asked}: {question.text}",
        "What a full answer covers, for judging only:",
        *(f"- {expect}" for expect in question.expects),
        SURE_PENDING_LINE if sure else PREDICT_LINE,
    ]
    lines += ["", *_recent(history), "", f"The learner now says: {learner}"]
    return "\n".join(lines)
