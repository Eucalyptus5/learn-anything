from collections.abc import Sequence
from typing import Literal, NamedTuple

from tutor.opening import QUESTION_MARK, SPOKEN
from tutor.prompt import (
    PROTAGONIST_LINE,
    TERM_LINE,
    TONE,
    WORDS_LINE,
    Cut,
    Told,
    answers_lines,
    cut_line,
    told_lines,
)
from tutor.record import IdeaRecord, LearnerRecord
from tutor.said import closed, puts_again
from tutor.subject_map import MapQuestion, MapView

RETRIEVE_AFTER_S = 180.0
MIXED_EVERY_S = 600.0
_STATUS_RANK = {"partial": 2, "solid": 3, "unknown": 4}

ASK_NOTHING = (
    "Ask the learner nothing: put no question anywhere, not even one you answer yourself or end "
    "with a full stop."
)

TEACHING_RULES = (
    "Refer to a fact the input lists as already told this lesson briefly, never saying a told "
    "number again or a made-up name for it, never say its sentence again, and name again only the "
    "example's protagonist, never its other told details. The input lists what the learner has "
    "said, oldest first; build on those lines without saying them back, and never teach as new a "
    "point the learner has already made. Never put a placeholder in place of the example's people, "
    "things or numbers, never refer to a fact the learner has not heard as if they had, and never "
    f"describe a picture or the screen. {TERM_LINE} {WORDS_LINE} {PROTAGONIST_LINE}"
)

CATCH_UP_PROMPT = f"""
You are the voice of a spoken lesson, talking aloud with one learner who needs another go at one
idea. You write the catch-up, which is spoken aloud as you write it.

The input gives the subject, the running example and the catch-up's steps in order. Open the
catch-up in your own words as another angle on the running example, without saying the learner got
anything wrong. Then teach each step in turn in your own words, set in the running example: say what
the step says, give a reason or a result only where a step holds it, never one of your own, and
name a result by the step's own word for it, never by a new term for it. Leave out a told detail or
told number a step holds, or say the subject's own word for that same thing in its place; where the
learner has already said a step's point, build on it without saying their words back.
{TEACHING_RULES}
The catch-up may bring numbers of the example not yet told. The catch-up plays later than it was
written, so it never tells the learner they were right and never echoes their words. {ASK_NOTHING}
The lesson asks the learner next.

{SPOKEN}

{TONE}
""".strip()

STEP_PROMPT = f"""
You are the voice of a spoken lesson, talking aloud with one learner. You teach one step of the
lesson's scene, which is spoken aloud as you write it while the step is drawn beside you.

The input gives the subject, the running example, the scene's earlier teach lines, the idea's points
and the step's teach line. Teach that line in your own words, set in the running example: say the
idea, and say why it holds and what follows from it only as far as the step's teach line, the
scene's earlier teach lines and the idea's points give them; never supply a reason, cause or result
those lines and points do not hold. Keep what the line carries: a belief or claim the line
calls wrong is called wrong in the same sentence that names it, and is never said alone as if it
held; the case the line is set in stays named through the line's own numbers, its price or amounts,
and a told number the line holds is still one your sentence works with, but a told day or place is
never attached to it again. Teach only this step's idea and never get ahead of it. Explain a term as
those lines and points explain it; a term they do not explain is not named.
{TEACHING_RULES} The step may bring numbers of the example not yet told. The input may list the
lesson's figures: an amount you state is one of these, and you never state one a pending question
asks for. The step plays after the
learner's last line was answered, so it never tells the learner they were right and never echoes
their words. {ASK_NOTHING} The lesson goes on from the step.

{SPOKEN}

{TONE}
""".strip()

REWRITE_PROMPT = f"""
You are the voice of a spoken lesson, talking aloud with one learner. One sentence of the lesson's
script said again a detail the learner was already told, and you write that one sentence again; the
rest of its chunk is spoken as it stands.

The input gives the subject, the running example, what was already told, the chunk the sentence sits
in, the sentence, and the told detail it said again. Write the one sentence again in your own words
so it no longer carries that told detail, and keep its meaning and its job in the chunk, so the
sentences around it still follow: a statement stays a statement and a question stays a question.
Bring no new number. Put nothing in place of the number or the detail: no label, no made-up name and
no words that point back at it, such as the same count, that amount or that number. Say the
sentence's point so that it needs no such words. Write that one sentence and nothing else, starting
straight on its point, never on you can see or you see, and never describe a picture or the screen.
{QUESTION_MARK}

{SPOKEN}

{TONE}
""".strip()

AsideKind = Literal["recall", "pair", "return"]


class Aside(NamedTuple):
    kind: AsideKind
    idea: str
    question: MapQuestion
    pair: int | None


class Retrieval:
    def __init__(self, view: MapView, started: float) -> None:
        self._view = view
        self._mixed_at = started
        self._front: list[str] = []
        self._used: dict[str, int] = {}
        self._pairs_asked: set[int] = set()

    def front(self, idea: str) -> None:
        if idea not in self._front:
            self._front.append(idea)

    def pick(
        self, record: LearnerRecord, ended: int, now: float, done: Sequence[str] = ()
    ) -> Aside | None:
        if now - self._mixed_at >= MIXED_EVERY_S:
            for i, pair in enumerate(self._view.pairs):
                if (
                    i not in self._pairs_asked
                    and not _done_with(pair.question, done)
                    and all(
                        idea in record.ideas and record.ideas[idea].taught_scene is not None
                        for idea in pair.ideas
                    )
                ):
                    return Aside("pair", pair.ideas[0], pair.question, i)
        due = [
            (self._rank(idea.id, entry), place, idea.id)
            for place, idea in enumerate(self._view.ideas)
            if (entry := record.ideas.get(idea.id)) is not None
            and entry.taught_scene is not None
            and entry.taught_scene <= ended - 1
            and entry.last_taught is not None
            and now - entry.last_taught >= RETRIEVE_AFTER_S
            and entry.status != "secure"
            and (question := self.unused(idea.id)) is not None
            and not _done_with(question, done)
        ]
        if not due:
            return None
        idea = min(due)[2]
        return Aside("recall", idea, self._view.idea(idea).recall[self._used.get(idea, 0)], None)

    def _rank(self, idea: str, entry: IdeaRecord) -> tuple[int, int, float]:
        asked = (0, 0.0) if entry.last_asked is None else (1, entry.last_asked)
        if idea in self._front:
            return 0, self._front.index(idea), 0.0
        if entry.confident_errors > 0:
            return 1, *asked
        return _STATUS_RANK[entry.status], *asked

    def asked(self, aside: Aside, now: float) -> None:
        if aside.kind == "recall":
            self._used[aside.idea] = self._used.get(aside.idea, 0) + 1
            if aside.idea in self._front:
                self._front.remove(aside.idea)
        elif aside.kind == "pair":
            self._pairs_asked.add(aside.pair)
            self._mixed_at = now

    def unused(self, idea: str) -> MapQuestion | None:
        recall = self._view.idea(idea).recall
        used = self._used.get(idea, 0)
        return recall[used] if used < len(recall) else None

    def back(self, idea: str, done: Sequence[str], put: Sequence[str]) -> Aside | None:
        used = self._used.get(idea, 0)
        aside = return_aside(self._view, idea, done, put, used)
        recall = self._view.idea(idea).recall
        if aside is not None and aside.question in recall[used:]:
            self._used[idea] = recall.index(aside.question, used) + 1
        return aside


def _done_with(question: MapQuestion, done: Sequence[str]) -> bool:
    # a probed idea is listed as its title before its question
    return any(question.text in entry for entry in done) or puts_again(
        closed(question.text), [closed(entry) for entry in done]
    )


def return_aside(
    view: MapView, idea: str, done: Sequence[str] = (), put: Sequence[str] = (), used: int = 0
) -> Aside | None:
    # put holds what the probe said putting the explain question, which a return would put again
    for question in view.idea(idea).recall[used:] if put else []:
        if not puts_again(closed(question.text), put):
            return Aside("return", idea, question, None)
    question = view.idea(idea).explain
    return None if _done_with(question, done) else Aside("return", idea, question, None)


def catch_up_text(
    subject: str, example: str, steps: list[str], *, told: Told, answers: list[str]
) -> str:
    lines = [
        f"Subject: {subject}",
        f"The running example: {example}",
        *told_lines(told),
        *answers_lines(answers),
        "The catch-up's steps, in order:",
    ]
    lines += [f"{n}. {step}" for n, step in enumerate(steps, start=1)]
    return "\n".join(lines)


def step_text(
    subject: str,
    example: str,
    teach: str,
    *,
    told: Told,
    answers: list[str],
    earlier: Sequence[str],
    points: Sequence[str],
) -> str:
    lines = [
        f"Subject: {subject}",
        f"The running example: {example}",
        *told_lines(told),
        *answers_lines(answers),
    ]
    if earlier:
        lines += ["The scene's earlier teach lines, in order:", *(f"- {line}" for line in earlier)]
    lines += [
        "The idea's points:",
        *(f"- {point}" for point in points),
        f"The step's teach line: {teach}",
    ]
    return "\n".join(lines)


def rewrite_text(
    subject: str, example: str, chunk: str, sentence: str, cut: Cut, *, told: Told
) -> str:
    lines = [
        f"Subject: {subject}",
        f"The running example: {example}",
        *told_lines(told),
        f"The chunk it sits in: {chunk}",
        f"The sentence to write again: {sentence.strip()}",
        cut_line([cut]),
    ]
    return "\n".join(lines)
