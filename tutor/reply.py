import re
from collections.abc import Mapping
from typing import Literal, NamedTuple

from tutor.ladder import LADDERED, PendingKind, Rung
from tutor.lesson import LEADS, Cursor, LessonPlan, Mode, Scene, ScriptChunk
from tutor.prompt import (
    FACTS_LINE,
    LENGTH,
    NUDGE_LINE,
    TAKE_UP_LINE,
    TONE,
    Message,
    Told,
    told_lines,
)
from tutor.subject_map import Misconception
from tutor.tags import Marker

LABELS = (
    "answered_right",
    "answered_wrong",
    "answered_partly",
    "not_yet",
    "unclear",
    "side_question",
    "disputes",
    "go_on",
    "tell_me",
    "lost",
    "other",
)
STORY_LABELS = ("picked_one", "picked_two", "knows_it")
PICK_LABELS = ("picked_right", "picked_wrong")
READ = (*LABELS, *STORY_LABELS, *PICK_LABELS)
BRIDGED = ("go_on",)
RELAXED = re.compile(r"\s*(?:label\s*:\s*)?(" + "|".join(READ) + r")\b\s*:?", re.IGNORECASE)
STARTS = (*READ, *(f"label:{label}" for label in READ))
STRIP = re.compile(
    r"\blabel\s*:|\bother\s*:|\blost\s*:|\b(?:"
    + "|".join(label for label in READ if "_" in label)
    + r")\b\s*:?",
    re.IGNORECASE,
)
SAY_BACK_LINE = (
    "If the learner asks to go on: the answer was just given, so ask them, your own way, to "
    "explain it back in their own words, and ask nothing else."
)
NO_PUT_AGAIN = (
    "never put the pending question again, nor any question listed as already put on this "
    "question, in any words"
)
RUNG_TEXT: dict[Rung, str] = {
    "pump": f"ask them to say more about it, with no hint; {NO_PUT_AGAIN}.",
    "hint": (
        "open straight on one new clue from the running example, with no comment on their "
        "guessing or not knowing: a clue that points toward the part that is missing, one that "
        "neither what was already told nor the recent lines hold, without stating that "
        "part and without retelling the setting; then end on one short question that follows "
        "from that clue; never give again a clue listed under clues already given on this idea, "
        f"nor put again a question one of them asked; {NO_PUT_AGAIN}, even after correcting a "
        "listed misconception."
    ),
    "prompt": (
        "say the answer as one whole spoken question with its own verb, where the word what takes "
        "the missing part's place, as in: Her phone keeps only the full what? The word what is the "
        "only thing that stands in for that part, so no placeholder word or mark, and never ask "
        "them to finish anything; never say the missing part aloud, before the question or after "
        f"it; {NO_PUT_AGAIN}."
    ),
    "reveal": (
        "state the answer plainly in your own words, every point a complete answer covers, then "
        f"ask them to explain it back in their own words; {NO_PUT_AGAIN}. {NUDGE_LINE}"
    ),
}
REVEAL_WORKED = (
    "state the whole answer plainly in your own words, with no part left out, and say why it "
    "holds; never ask them to complete a sentence that states it, and never put again a question "
    "with what in a missing part's place; then end on one short question that asks for something "
    "neither it nor the answer you just gave has said, on what the lesson has already set up in "
    f"the running example; {NO_PUT_AGAIN}."
)
REVEAL_LOST = (
    "state the whole answer plainly in your own words, every point a complete answer covers, with "
    "no part left out, and say why it holds in the running example; they are lost, so teach "
    "it and ask nothing, putting no question anywhere, not even one you answer yourself or end "
    "with a full stop, and neither whether it makes sense nor to explain it back, since the "
    f"lesson goes on from there; {NO_PUT_AGAIN}."
)
PREDICT_LINE = (
    "It is a prediction: any try at the question is a prediction, even one that picks none of the "
    "options offered or is phrased as a question. Take the prediction without judging it and "
    "without repeating it, then ask in your own words whether they are sure or guessing; that "
    "question goes to predictions only. Whatever label the try gets, wrong or partly right "
    "included, the sure-or-guessing question is the only question you ask, and you never put the "
    "prediction question again, in any words. A reply that only says they are not sure or would be "
    "guessing, with no guess in it, is no try: the lesson goes on and teaches the answer, so "
    "never put the prediction question again, in any words; say one plain point from the "
    "running example that the answer builds on, without giving the answer. Set that point in the "
    "pending question's own case: when it rests on a price, a day or an amount, name it with the "
    "pending question's own numbers, and never use words such as that price, then or there to "
    "point back to a case an earlier line named. Only if they make no try at all, ask nothing."
)
SURE_PENDING_LINE = (
    "They were asked whether they are sure or guessing; any reply settles it, even one that "
    "repeats or changes the prediction. Go on without acknowledging it, never judge, correct or "
    "put the prediction question again, and ask nothing."
)
AFTER_REVEAL_LINE = (
    "The answer was given; this is the learner's reply after it. Say what it got right, then give "
    "any part it left out in your own words as the next piece of the idea, never calling it "
    "incomplete. If they say they are not sure, are guessing or do not know, give the reason the "
    "answer holds in other words, keeping the subject's own words for its things, and never put "
    f"again the question that followed the answer; {NO_PUT_AGAIN}; then go on, and ask nothing."
)
FILL_IN_LINE = (
    "The learner was last asked the question shown, with what in a missing part's place. Judge the "
    "answer against that part only: a right part is answered_right even when the full answer has "
    "more, and the reaction then names nothing as missing."
)
QUIET_TEXT = "(nothing; they have stayed quiet since the tutor's last line)"
QUIET_LINE = (
    "The learner said nothing: they have stayed quiet since the tutor's last line. The label is "
    "not_yet, and the reaction makes the move the direction for not yet gives, with no comment on "
    "their quiet."
)
SOLID_LINE = (
    "The scorer found that the learner's earlier answer to the last question covers everything a "
    "complete answer covers, so it stands as answered_right. Whatever the label, write a reaction "
    "that says so in a few words of your own, then go on from what the learner says now."
)
DIRECTIONS = (
    ("answered_partly", "If the answer is partly right: "),
    ("answered_wrong", "If the answer is wrong: "),
    ("not_yet", "If the learner says not yet: "),
    ("tell_me", "If the learner asks to be told: "),
    ("go_on", "If the learner asks to go on: "),
)
SINGLE_LINES: dict[str, str] = {
    "predict": PREDICT_LINE,
    "sure": SURE_PENDING_LINE,
    "after_reveal": AFTER_REVEAL_LINE,
}
RECENT = 6
REASKS = 2

Move = Literal["open", "answered", "go_on", "hold"]

LIVE_PROMPT = f"""
You are the live voice of a spoken lesson, taught aloud to one learner beside a picture. The
learner has just spoken. You label what they said, and for every label but go_on you write the
tutor's reaction; on go_on you write one only when a direction line for going on asks for it.

The first word of your reply is exactly one of the labels below, written as it is here, with
nothing before it.

The labels:
answered_right: a question is pending and the learner answers it correctly. When the pending
question asks for a prediction, any prediction the learner makes is answered_right; a prediction is
never judged.
answered_wrong: a question is pending and the learner's answer is wrong, including a statement about
the topic that does not answer the question, even when it is phrased as a question.
answered_partly: a question is pending and the answer is partly right or incomplete.
not_yet: a question is pending and the learner says they do not know yet or have not met it.
unclear: the learner's answer has a technical word that looks misheard; react by asking whether they said the word you think they meant.
side_question: the learner asks a question of their own instead of answering or moving on. A
question that puts forward a guess at the pending question's answer is a try at it, not a side
question, and gets an answer label even when the guess is off the point.
disputes: the learner says the tutor or the lesson is wrong; react by answering honestly, and say plainly when they are right.
go_on: the learner asks to continue, or only acknowledges or agrees, and is not answering a pending
question. With no question pending, a comment is go_on too.
tell_me: the learner asks to be told the answer, or to have the rest explained without
questions.
other: anything else. While a question is pending, a try at it or a statement about the topic is
never other.

On go_on, write the label and nothing else, unless there is a direction line for going on; then
write the label, a new line, and the reaction that line directs. On every other label, write the
label, a new line, then the tutor's reaction, which is spoken aloud as you write it.

The reaction. Open straight on the next idea, clue or step: never restate or paraphrase what the
learner said, and never reassure them about guessing, hesitation or not knowing. On answered_right,
say what was right, and extend it when the pending question is a
check or an explain_back; no generic praise. Never call an answer partly right, missing something,
half there, incomplete or wrong aloud, and use no other partial or negative verdict word; build on
what the answer holds, then take the next step; refuting a listed misconception, below, is not a
verdict. On a weak answer to a question that has direction lines, follow the direction line for its
label, ending on a question. When the answer states one of the listed misconceptions, do this in
place of that direction: refer to the belief briefly in your own words, never repeating the
learner's words, and give the correction with its reason. Where the correction states the pending
question's answer, leave that part out unless a direction line tells
you to give the answer: say why the belief cannot be right, and give no more than the direction line
for its label allows. Then, unless the direction line for its label says never to put the pending
question again, ask the pending question again in your own words, naming at most the example's main
character and saying a number already told only when the question needs it, as the number itself and
never a made-up name for it, with the same best answer; where that line says so, end instead on the
one short question it asks for. If the learner said they were sure, add that you will come back to
this idea. A prediction, the reply to the confidence question, and an explain-back after the answer
was given each follow their line; a prediction is never called right or wrong. On a side question,
answer it fully, then ask one active question that returns the learner to the step: the pending
question in other words, or with none pending a short question on the scene's idea. On unclear, ask
a confirming question that names the term as you heard it. On disputes, answer honestly, and say
plainly when the learner is right. On other, reply to what the learner said.

{TAKE_UP_LINE}

{FACTS_LINE}

You are shown what the picture will show once the pending question is answered, only so you
can judge the answer. Never describe it, never say what comes next in the lesson, and never
give the pending question's answer unless the learner has already given it or a direction line
tells you to give it. Write plain spoken English in ASCII only: no symbols, no markdown, no angle
brackets, no tags, and no label name inside the reaction. Never name a scene number or a step
number aloud. End every question you ask with a question mark.

{TONE} {LENGTH}
""".strip()


class Question(NamedTuple):
    scene_id: str
    n: int


class Piece(NamedTuple):
    cue: Marker | None
    text: str
    question: Question | None


class Missing(NamedTuple):
    n: int


class End(NamedTuple):
    n: int


def read_label(text: str, ended: bool) -> tuple[Literal["label", "none", "wait"], str | None, int]:
    found = RELAXED.match(text)
    if found is not None and (
        found.group(1).lower() != "other" or found.end(1) < len(text) or ended
    ):
        return "label", found.group(1).lower(), found.end()
    first = text.lstrip().split("\n", 1)
    head = "".join(first[0].split()).lower()
    if ended or len(first) > 1 or not any(start.startswith(head) for start in STARTS):
        return "none", None, 0
    return "wait", None, 0


class Pending(NamedTuple):
    kind: PendingKind
    question: str
    expects: list[str]
    misconceptions: list[Misconception]
    shows: str | None
    rungs: dict[str, Rung]
    say_back: bool = False
    blank: str | None = None
    lost: bool = False


def reveals_lost(pending: Pending, label: str) -> bool:
    # a partly right answer ends the lost stretch, so its reveal still asks
    return pending.lost and label != "answered_partly" and pending.rungs.get(label) == "reveal"


def live_text(
    subject: str,
    example: str | None,
    title: str,
    mode: Mode,
    pending: Pending | None,
    history: list[Message],
    learner: str,
    *,
    solid: bool = False,
    told: Told,
    clues: tuple[str, ...] = (),
    puts: tuple[str, ...] = (),
) -> str:
    lines = [f"Subject: {subject}"]
    if example is not None:
        lines.append(f"The running example: {example}")
    lines += told_lines(told)
    lines += [f"Current scene: {title}", f"Mode: {mode}"]
    if pending is None:
        lines.append("Pending question: none.")
    else:
        if pending.kind == "sure":
            lines.append(f"The prediction question, already answered: {pending.question}")
        else:
            lines.append(f"Pending question ({pending.kind}): {pending.question}")
        lines.append(f"A complete answer covers: {'; '.join(pending.expects)}")
        lines += [
            f"Misconception {k}: {m.belief} Correction: {m.correction}"
            for k, m in enumerate(pending.misconceptions, 1)
        ]
        if pending.kind in LADDERED:
            for label, opening in DIRECTIONS:
                if label not in pending.rungs:
                    continue
                rung = pending.rungs[label]
                filled = mode == "worked" or pending.blank is not None
                if reveals_lost(pending, label):
                    text = REVEAL_LOST
                elif rung == "reveal" and filled:
                    text = REVEAL_WORKED
                else:
                    text = RUNG_TEXT[rung]
                lines.append(opening + text)
        else:
            lines.append(SINGLE_LINES[pending.kind])
        if pending.kind in (*LADDERED, "after_reveal"):
            if clues:
                lines += ["Clues already given on this idea:", *(f"- {clue}" for clue in clues)]
            if puts:
                lines += [
                    "Questions already put on this question:",
                    *(f"- {question}" for question in puts),
                ]
        if learner == QUIET_TEXT:
            lines.append(QUIET_LINE)
        if pending.say_back:
            lines.append(SAY_BACK_LINE)
        if pending.blank is not None:
            lines += [f"The question with the part missing: {pending.blank}", FILL_IN_LINE]
        if pending.shows is not None:
            lines.append(
                f"What the picture will show once it is answered, for judging only: {pending.shows}"
            )
    if solid:
        lines.append(SOLID_LINE)
    said = [m for m in history if m.content not in LEADS]
    lines += ["", "Recent conversation, oldest first:"]
    lines += [
        f"{'Tutor' if m.role == 'assistant' else 'Learner'}: {m.content}" for m in said[-RECENT:]
    ]
    lines += ["", f"The learner now says: {learner}"]
    return "\n".join(lines)


def _pick(script: list[ScriptChunk], step: int, question: bool) -> str:
    return next(chunk.text for chunk in script if (chunk.step, chunk.question) == (step, question))


def _cue(n: int, step: int, opened: bool) -> Marker:
    return Marker("scene", n) if opened and step == 1 else Marker("step", step)


def _question(scene: Scene, script: list[ScriptChunk], step: int) -> Piece:
    return Piece(None, _pick(script, step, True), Question(scene.id, step))


def _play_from(
    scene: Scene, n: int, script: list[ScriptChunk], first: int, answered: bool, opened: bool
) -> tuple[list[Piece], End | None]:
    pieces: list[Piece] = []
    for step in range(first, len(scene.steps) + 1):
        if scene.steps[step - 1].ask and not (answered and step == first):
            return [*pieces, _question(scene, script, step)], None
        pieces.append(Piece(_cue(n, step, opened), _pick(script, step, False), None))
    return pieces, End(n)


def _open(
    plan: LessonPlan, scripts: Mapping[str, list[ScriptChunk]], n: int, asked: bool, more: bool
) -> tuple[list[Piece], Missing | End | None]:
    if n > len(plan.scenes):
        return [], Missing(n) if more else None
    scene = plan.scenes[n - 1]
    script = scripts.get(scene.id)
    if script is None:
        return [], Missing(n)
    return _play_from(scene, n, script, 1, asked, True)


def direct(
    plan: LessonPlan,
    scripts: Mapping[str, list[ScriptChunk]],
    move: Move,
    at: Cursor,
    pending: int | None,
    more: bool = False,
) -> tuple[list[Piece], Missing | End | None]:
    if move == "hold":
        return [], None
    n, step = at.scene, at.step
    # with nothing open, or at a scene's end, a pending question is the next scene's step 1
    ended = n == 0 or step >= len(plan.scenes[n - 1].steps)
    if move == "open" or (ended and move == "answered" and pending is not None):
        return _open(plan, scripts, n + 1, pending == 1, more)
    if ended and pending is None:
        return [], End(n)
    if ended:
        n, step = n + 1, 0
    scene = plan.scenes[n - 1]
    script = scripts.get(scene.id)
    if script is None:
        return [], Missing(n)
    answered = move == "answered" and pending is not None
    return _play_from(scene, n, script, step + 1, answered, ended)
