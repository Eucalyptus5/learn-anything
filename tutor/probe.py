import copy
from typing import Literal, NamedTuple, get_args

from tutor.scorer import Scored
from tutor.subject_map import (
    MapCore,
    MapQuestion,
    QuestionKind,
    branches,
    main_chain,
    prerequisites,
)

PROBE_CAP_QUESTIONS = 5
PROBE_CAP_S = 240.0
FAST_S = 5.0
LOST_STOP = 2
NOT_SURE_STOP = 2
PUTS = 2

Result = Literal["solid", "partial", "wrong", "not_yet"]
RESULTS: dict[str, Result] = {
    "answered_right": "solid",
    "answered_partly": "partial",
    "answered_wrong": "wrong",
    "not_yet": "not_yet",
    "tell_me": "not_yet",
}
WEAK = {"partial", "wrong", "not_yet"}


class Ask(NamedTuple):
    idea: str
    kind: QuestionKind | Literal["follow_up"]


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
    quiet: bool = False

    @property
    def result(self) -> Result | None:
        return self.scored.status if self.scored is not None else self.label

    @property
    def settled(self) -> Result | None:
        # a silence after a spent hint is never scored, so its not_yet stands as settled
        if self.scored is not None:
            return self.scored.status
        return self.label if self.quiet else None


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
        return len(self._live())

    @property
    def answers(self) -> int:
        return sum(r.result is not None for r in self._live())

    @property
    def lost_answers(self) -> int:
        return sum(r.lost for r in self._live())

    @property
    def not_sure(self) -> bool:
        labels = [r.label for r in self._live() if r.label is not None and not r.quiet]
        run = labels[-NOT_SURE_STOP:]
        return len(run) == NOT_SURE_STOP and all(label == "not_yet" for label in run)

    def first(self) -> Ask:
        return self._ask(self.chain[0])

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

    def spent(self, idea: str) -> bool:
        return sum(r.puts for r in self._records if r.ask.idea == idea) >= PUTS

    def answered(self, index: int, result: Result) -> None:
        self._records[index] = self._records[index]._replace(label=result)

    def passed(self, index: int) -> None:
        self._records[index] = self._records[index]._replace(label="not_yet", quiet=True)

    def confirmed(self, index: int, scored: Scored) -> None:
        self._records[index] = self._records[index]._replace(scored=scored)

    def lost(self, index: int) -> int:
        record = self._records[index]
        self._records[index] = record._replace(lost=record.lost + 1)
        return self.lost_answers

    def follow_up_allowed(self, index: int, now: float) -> bool:
        return not self._cap(now) and not self.spent(self._records[index].ask.idea)

    def moves(self, index: int, now: float) -> dict[Result, Ask | None]:
        moves: dict[Result, Ask | None] = {}
        for result in get_args(Result):
            if result == "partial" and self.follow_up_allowed(index, now):
                moves[result] = Ask(self._records[index].ask.idea, "follow_up")
                continue
            after = copy.copy(self)
            after._records = list(self._records)
            after.answered(index, result)
            moves[result] = after.next_ask(now)
        return moves

    def next_ask(self, now: float) -> Ask | None:
        if self._cap(now) or self.not_sure:
            return None
        results = self._effective()
        h = self._highest_solid(results)
        asked = {r.ask.idea for r in self._live()}
        # the reading lands while the first question is out, so it places the climb from the second
        if (
            asked
            and self.placed is not None
            and self.placed not in asked
            and self.chain.index(self.placed) > h
            and not WEAK & set(results.values())
        ):
            return self._ask(self.placed)
        if self._bracketed(results, h):
            open_branches = self._open_branches(results, h)
            return next((self._ask(b) for b in open_branches if b not in asked), None)
        above = range(h + 1, len(self.chain))
        weak = [i for i in above if results.get(self.chain[i]) in WEAK]
        if weak:
            return self._ask(self.chain[weak[0] - 1])
        return self._ask(self.chain[min(h + 1, len(self.chain) - 1)])

    def question(self, ask: Ask) -> MapQuestion:
        kind = ask.kind
        if kind == "follow_up":
            kinds = [r.ask.kind for r in self._live() if r.ask.idea == ask.idea]
            kind = [k for k in kinds if k != "follow_up"][-1]
        return getattr(self.view.idea(ask.idea), kind)

    def label_start(self) -> str | None:
        results = self._effective()
        h = self._highest_solid(results)
        if not self._bracketed(results, h):
            return None
        return self.chain[min(h + 1, len(self.chain) - 1)]

    def bracket_settled(self) -> bool:
        settled = self._settled()
        return self._bracketed(settled, self._highest_solid(settled))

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
        capped = self._capped or len(self._live()) >= PROBE_CAP_QUESTIONS
        stop = self._stop(capped)
        start = self._start(stop)
        unsettled = {
            idea
            for idea, r in self._latest().items()
            if r.scored is not None and not r.scored.agreed
        }
        if stop in ("cap", "lost"):
            if start is not None and start not in self._latest():
                unsettled.add(start)
            open_branches = self._open_branches(settled, self._highest_solid(settled))
            unsettled.update(b for b in open_branches if b not in settled)
        held: set[str] = set()
        if start is not None:
            effective = self._effective()
            held = {
                idea
                for idea in prerequisites(self.view, start)
                if effective.get(idea) in WEAK or idea in unsettled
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
        if self._rule():
            return "rule"
        if self.lost_answers >= LOST_STOP or self.not_sure:
            return "lost"
        return "cap" if capped else None

    def _live(self) -> list[_Record]:
        return [r for r in self._records if not r.undone]

    def _ask(self, idea: str) -> Ask:
        return Ask(idea, "explain")

    def _cap(self, now: float) -> bool:
        live = self._live()
        if len(live) >= PROBE_CAP_QUESTIONS:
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

    def _bracketed(self, results: dict[str, Result], h: int) -> bool:
        return h == len(self.chain) - 1 or results.get(self.chain[h + 1]) in WEAK

    def _known(self, results: dict[str, Result]) -> set[str]:
        solid = [idea for idea in self.chain if results.get(idea) == "solid"]
        return set().union(*(prerequisites(self.view, idea) for idea in solid))

    def _open_branches(self, results: dict[str, Result], h: int) -> list[str]:
        known = self._known(results)
        return [b for b, join in self._branches if self.chain.index(join) > h and b not in known]

    def _rule(self) -> bool:
        settled = self._settled()
        h = self._highest_solid(settled)
        return self.bracket_settled() and all(b in settled for b in self._open_branches(settled, h))

    def _start(self, stop: Literal["rule", "cap", "lost"] | None) -> str | None:
        if stop is None:
            return None
        if any(r.label is not None and r.settled is None for r in self._live()):
            return None
        settled = self._settled()
        return self.chain[min(self._highest_solid(settled) + 1, len(self.chain) - 1)]

    def _ordered(self, ideas: set[str]) -> list[str]:
        return list(dict.fromkeys(idea for idea in self._order if idea in ideas))
