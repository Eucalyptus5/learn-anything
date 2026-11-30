import copy
from typing import Literal, NamedTuple

from tutor.scorer import Scored
from tutor.subject_map import MapCore, MapQuestion, branches, main_chain, prerequisites

PROBE_CAP_QUESTIONS = 5
PROBE_CAP_S = 240.0
FAST_S = 5.0
LOST_STOP = 2
PUTS = 2

Result = Literal["solid", "partial", "wrong", "not_yet"]
RESULTS: dict[str, Result] = {
    "answered_right": "solid",
    "answered_partly": "partial",
    "answered_wrong": "wrong",
    "picked_wrong": "wrong",
    "not_yet": "not_yet",
    "tell_me": "not_yet",
}
PICKED_RIGHT = "picked_right"
AskKind = Literal["pick", "why"]
LABELS: dict[AskKind, tuple[str, ...]] = {
    "pick": (PICKED_RIGHT, "picked_wrong", "not_yet", "tell_me"),
    "why": ("answered_right", "answered_partly", "answered_wrong", "not_yet", "tell_me"),
}
WEAK = {"partial", "wrong", "not_yet"}
WHY = 'Asked "{asked}", the learner picked "{choice}". Why that one?'


class Ask(NamedTuple):
    idea: str
    kind: AskKind


class ProbeResult(NamedTuple):
    idea: str
    result: Result
    confirmed: bool
    agreed: bool


class ProbeReport(NamedTuple):
    results: list[ProbeResult]
    known: list[str]
    unsettled: list[str]
    held: list[str]


class _Record(NamedTuple):
    ask: Ask
    at: float
    label: Result | None = None
    scored: Scored | None = None
    undone: bool = False
    lost: int = 0
    puts: int = 1
    right: bool = False

    @property
    def result(self) -> Result | None:
        return self.scored.status if self.scored is not None else self.label

    @property
    def settled(self) -> Result | None:
        if self.scored is not None:
            return self.scored.status
        # only a why's answer is scored, so a pick's label and a not sure stand as they are
        return self.label if self.ask.kind == "pick" or self.label == "not_yet" else None


class ProbeState:
    def __init__(self, view: MapCore) -> None:
        self.view = view
        self.chain = main_chain(view)
        self._branches = branches(view)
        self._order = [
            *self.chain,
            *(branch for branch, _ in self._branches),
            *(idea.id for idea in view.ideas),
        ]
        self._records: list[_Record] = []
        self._capped = False
        self.placed: str | None = None

    @property
    def questions(self) -> int:
        live = self._live()
        picked = {r.ask.idea for r in live if r.ask.kind == "pick"}
        return sum(r.ask.kind == "pick" or r.ask.idea not in picked for r in live)

    @property
    def answers(self) -> int:
        return sum(r.result is not None for r in self._live())

    @property
    def lost_answers(self) -> int:
        return sum(r.lost for r in self._live())

    def first(self) -> Ask:
        return Ask(self.chain[0], "pick")

    def asked(self, ask: Ask, at: float) -> int:
        self._records.append(_Record(ask, at))
        return len(self._records) - 1

    def unasked(self, index: int) -> None:
        self._records[index] = self._records[index]._replace(undone=True)

    def unheard(self, index: int) -> None:
        self._records[index] = self._records[index]._replace(undone=True, puts=0)

    def reasked(self, index: int) -> None:
        record = self._records[index]
        self._records[index] = record._replace(puts=record.puts + 1)

    def spent(self, ask: Ask) -> bool:
        return sum(r.puts for r in self._records if r.ask == ask) >= PUTS

    def picked(self, index: int) -> None:
        self._records[index] = self._records[index]._replace(right=True)

    def answered(self, index: int, result: Result) -> None:
        self._records[index] = self._records[index]._replace(label=result)

    def confirmed(self, index: int, scored: Scored) -> None:
        self._records[index] = self._records[index]._replace(scored=scored)

    def lost(self, index: int) -> int:
        record = self._records[index]
        self._records[index] = record._replace(lost=record.lost + 1)
        return self.lost_answers

    def moves(self, index: int, now: float) -> dict[str, Ask | None]:
        ask = self._records[index].ask
        moves: dict[str, Ask | None] = {}
        for label in LABELS[ask.kind]:
            if label == PICKED_RIGHT:
                moves[label] = Ask(ask.idea, "why")
                continue
            after = copy.copy(self)
            after._records = list(self._records)
            after.answered(index, RESULTS[label])
            moves[label] = after.next_ask(now)
        return moves

    def next_ask(self, now: float) -> Ask | None:
        owed = self._owed()
        if owed is not None:
            return owed
        results = self._effective()
        if self._cap(now) or self._end(results) is not None:
            return None
        h = self._highest_solid(results)
        weak = self._weak(results, h)
        if weak:
            return Ask(self.chain[weak[0] - 1], "pick")
        asked = {r.ask.idea for r in self._live()}
        # the reading lands while the first question is out, so it places the climb from the second
        if (
            asked
            and self.placed is not None
            and self.placed not in asked
            and self.chain.index(self.placed) > h
            and not WEAK & set(results.values())
        ):
            return Ask(self.placed, "pick")
        return Ask(self.chain[h + 1], "pick")

    def question(self, ask: Ask) -> MapQuestion:
        pick = self.view.idea(ask.idea).pick
        if ask.kind == "pick":
            return MapQuestion(text=pick.text, expects=pick.choices)
        asked, choice, points = pick.text, pick.choices[pick.right], pick.why
        if all(r.ask != Ask(ask.idea, "pick") for r in self._records):
            opening = self.view.opening
            last = opening.pieces[-1]
            asked, choice, points = last.asks, last.picks[opening.right].says, opening.why
        # the line is the voice's and the scorer's input, never spoken or shown as written, so it
        # may run past the length a spoken question keeps to
        return MapQuestion.model_construct(
            text=WHY.format(asked=asked, choice=choice), expects=list(points)
        )

    def label_start(self) -> str | None:
        if self._owed() is not None:
            return None
        end = self._end(self._effective())
        return None if end is None else self.chain[end]

    def bracket_settled(self) -> bool:
        return not self._scoring() and self._end(self._settled()) is not None

    def stopped(self, now: float) -> Literal["rule", "cap", "lost"] | None:
        stop = self._stop(self._cap(now))
        if stop == "cap":
            # report() has no clock, so the time cap can only reach it through stopped().
            self._capped = True
        return stop

    def start(self, now: float) -> str | None:
        return self._start(self.stopped(now))

    def report(self) -> ProbeReport:
        settled = self._settled()
        capped = self._capped or self.questions >= PROBE_CAP_QUESTIONS
        start = self._start(self._stop(capped))
        split = {
            idea
            for idea, r in self._latest().items()
            if r.scored is not None and not r.scored.agreed
        }
        # a route launched at the label bracket is written on the labels, so the branches still
        # open are read from them, and its brief set is the stop's unless a score overturns one
        effective = self._effective()
        open_branches = self._open_branches(effective, self._highest_solid(effective))
        # teaching starts at the start, so no stop leaves it to be taught brief, and a branch
        # nobody asked is taught brief whatever the stop is
        unasked = {b for b in open_branches if b not in effective}
        unsettled = (split | unasked) - {start, self.label_start()}
        held: set[str] = set()
        if start is not None:
            held = {
                idea
                for idea in prerequisites(self.view, start)
                if effective.get(idea) in WEAK or idea in split
            }
        results = [
            ProbeResult(
                r.ask.idea, r.result, r.scored is not None, r.scored is not None and r.scored.agreed
            )
            for r in self._live()
            if r.result is not None
        ]
        return ProbeReport(
            results=results,
            known=self._ordered(self._known(settled)),
            unsettled=self._ordered(unsettled),
            held=self._ordered(held),
        )

    def _stop(self, capped: bool) -> Literal["rule", "cap", "lost"] | None:
        if self.bracket_settled():
            return "rule"
        if self.lost_answers >= LOST_STOP:
            return "lost"
        # a right pick's why is asked past either cap, so the cap waits for its label
        if self._owed() is not None:
            return None
        return "cap" if capped else None

    def _live(self) -> list[_Record]:
        return [r for r in self._records if not r.undone]

    def _owed(self) -> Ask | None:
        live = self._live()
        answered = {r.ask.idea for r in live if r.ask.kind == "why" and r.result is not None}
        return next(
            (Ask(r.ask.idea, "why") for r in live if r.right and r.ask.idea not in answered), None
        )

    def _scoring(self) -> bool:
        return any(r.label is not None and r.settled is None for r in self._live())

    def _cap(self, now: float) -> bool:
        live = self._live()
        if self.questions >= PROBE_CAP_QUESTIONS:
            return True
        return bool(live) and now - min(r.at for r in live) >= PROBE_CAP_S

    def _latest(self) -> dict[str, _Record]:
        return {r.ask.idea: r for r in self._live() if r.result is not None}

    def _effective(self) -> dict[str, Result]:
        return {idea: r.result for idea, r in self._latest().items() if r.result is not None}

    def _settled(self) -> dict[str, Result]:
        return {idea: r.settled for idea, r in self._latest().items() if r.settled is not None}

    def _highest_solid(self, results: dict[str, Result]) -> int:
        solid = [i for i, idea in enumerate(self.chain) if results.get(idea) == "solid"]
        return max(solid, default=-1)

    def _weak(self, results: dict[str, Result], h: int) -> list[int]:
        return [i for i in range(h + 1, len(self.chain)) if results.get(self.chain[i]) in WEAK]

    def _end(self, results: dict[str, Result]) -> int | None:
        h = self._highest_solid(results)
        if h == len(self.chain) - 1:
            return h
        weak = self._weak(results, h)
        # a miss on the idea the reading placed, with an idea unasked below it, steps down once
        if not weak or (self.chain[weak[0]] == self.placed and weak[0] - 1 > h):
            return None
        return weak[0]

    def _known(self, results: dict[str, Result]) -> set[str]:
        solid = [idea for idea in self.chain if results.get(idea) == "solid"]
        return set().union(*(prerequisites(self.view, idea) for idea in solid))

    def _open_branches(self, results: dict[str, Result], h: int) -> list[str]:
        known = self._known(results)
        return [b for b, join in self._branches if self.chain.index(join) > h and b not in known]

    def _start(self, stop: Literal["rule", "cap", "lost"] | None) -> str | None:
        if stop is None or self._scoring():
            return None
        settled = self._settled()
        if stop == "rule":
            return self.chain[self._end(settled)]
        return self.chain[min(self._highest_solid(settled) + 1, len(self.chain) - 1)]

    def _ordered(self, ideas: set[str]) -> list[str]:
        return list(dict.fromkeys(idea for idea in self._order if idea in ideas))
