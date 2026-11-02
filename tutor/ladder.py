from dataclasses import dataclass
from typing import Literal, NamedTuple

from tutor.scorer import Scored
from tutor.subject_map import MapQuestion

Rung = Literal["pump", "hint", "prompt", "reveal"]
PendingKind = Literal[
    "predict", "sure", "check", "explain_back", "recall", "pair", "return", "after_reveal"
]
Outcome = Literal["resolve", "hold", "ask_sure", "reask", "say_back"]

RUNGS: tuple[Rung, ...] = ("pump", "hint", "prompt", "reveal")
LADDERED: tuple[PendingKind, ...] = ("check", "explain_back", "recall", "pair", "return")
WEAK = ("answered_partly", "answered_wrong", "not_yet", "tell_me")
LOST_LABELS = ("answered_wrong", "not_yet", "tell_me")
ANSWER_LABELS = ("answered_right", *WEAK)


class Ladder:
    def __init__(self, *, one_hint: bool = False) -> None:
        self.rung: Rung | None = None
        self.failed = 0
        self._one_hint = one_hint
        self._cap = 1 if one_hint else 2
        self._reveal = False
        self._hinted = False

    @property
    def hinted(self) -> bool:
        return self._hinted

    def hint_given(self) -> None:
        self._hinted = True

    def next(self, label: str, *, lost: bool = False) -> Rung:
        if lost and label in LOST_LABELS:
            return "reveal"
        rung = self._climb(label)
        return "prompt" if rung == "hint" and self._hinted else rung

    def _climb(self, label: str) -> Rung:
        if self._reveal:
            return "reveal"
        if self.rung is None:
            return "pump" if label == "answered_partly" and not self._one_hint else "hint"
        if self.failed + 1 >= self._cap:
            return "reveal"
        if label == "tell_me":
            return "hint" if self.rung == "pump" else "reveal"
        return RUNGS[RUNGS.index(self.rung) + 1]

    def take(self, label: str, *, lost: bool = False) -> Rung:
        rung = self.next(label, lost=lost)
        if self.rung is None:
            if label in ("not_yet", "tell_me"):
                self._cap = 1
        else:
            self.failed += 1
        if rung == "hint":
            self._hinted = True
        self.rung = rung
        return rung

    def reveal_next(self) -> None:
        self._reveal = True


class Turn(NamedTuple):
    outcome: Outcome
    rung: Rung | None
    kind: PendingKind | None
    scored: bool


def turn_policy(
    kind: PendingKind, label: str, ladder: Ladder, *, said_back: bool = False, lost: bool = False
) -> Turn:
    if kind == "predict":
        if label in ("answered_right", "answered_partly", "answered_wrong"):
            return Turn("ask_sure", None, "sure", False)
        if label in ("not_yet", "tell_me"):
            return Turn("resolve", None, None, True)
        if label == "go_on":
            return Turn("resolve", None, None, False)
    if kind == "sure" and label not in ("side_question", "disputes", "unclear"):
        return Turn("resolve", None, None, True)
    if kind in LADDERED:
        if label == "answered_right":
            return Turn("resolve", None, None, True)
        if label in WEAK:
            rung = ladder.take(label, lost=lost)
            if lost and label in LOST_LABELS:
                return Turn("resolve", rung, None, True)
            return Turn("hold", rung, "after_reveal" if rung == "reveal" else kind, True)
    if kind in LADDERED and label == "go_on":
        return Turn("reask", None, kind, False)
    if kind == "after_reveal" and label == "go_on":
        if said_back:
            return Turn("resolve", None, None, False)
        return Turn("say_back", None, "after_reveal", False)
    if kind == "after_reveal" and label in ANSWER_LABELS:
        return Turn("resolve", None, None, True)
    return Turn("hold", None, kind, False)


@dataclass
class AskState:
    kind: PendingKind
    ideas: list[str]
    question: MapQuestion
    ladder: Ladder
    attempts: list[str]
    held: str | None
    scores: dict[int, Scored]
    reasks: int = 0
    resolved: bool = False
    said_back: bool = False
    blank: str | None = None

    def answer_text(self) -> str:
        if len(self.attempts) == 1:
            return self.attempts[0]
        return "\n".join(f"Attempt {k}: {text}" for k, text in enumerate(self.attempts, 1))
