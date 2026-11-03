from collections.abc import Sequence
from typing import Literal, NamedTuple

from tutor.opening import SPOKEN
from tutor.prompt import TONE, Told, answers_lines, told_lines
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
    "things or numbers, and never describe a picture or the screen."
)

CATCH_UP_PROMPT = f"""
You are the voice of a spoken lesson, talking aloud with one learner who needs another go at one
idea. You write the catch-up, which is spoken aloud as you write it.

The input gives the subject, the running example and the catch-up's steps in order. Open the
catch-up in your own words as another angle on the running example, without saying the learner got
anything wrong. Then teach each step in turn in your own words, set in the running example: say the
idea, why it holds and what follows from it. {TEACHING_RULES} The catch-up may bring numbers of the
example not yet told. The catch-up plays later than it was written, so it never tells the learner
they were right and never echoes their words. {ASK_NOTHING} The lesson asks the learner next.

{SPOKEN}

{TONE}
""".strip()

STEP_PROMPT = f"""
You are the voice of a spoken lesson, talking aloud with one learner. You teach one step of the
lesson's scene, which is spoken aloud as you write it while the step is drawn beside you.

The input gives the subject, the running example and the step's teach line. Teach that line in your
own words, set in the running example: say the idea, why it holds and what follows from it. Teach
only this step's idea and never get ahead of it. {TEACHING_RULES} The step may bring numbers of the
example not yet told. The step plays after the learner's last line was answered, so it never tells
the learner they were right and never echoes their words. {ASK_NOTHING} The lesson goes on from the
step.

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


def step_text(subject: str, example: str, teach: str, *, told: Told, answers: list[str]) -> str:
    lines = [
        f"Subject: {subject}",
        f"The running example: {example}",
        *told_lines(told),
        *answers_lines(answers),
        f"The step's teach line: {teach}",
    ]
    return "\n".join(lines)
