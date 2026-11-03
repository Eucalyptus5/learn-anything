from collections.abc import Collection, Sequence
from typing import Literal, NamedTuple

from tutor.lesson import Mode, RouteEntry
from tutor.record import Answered, LearnerRecord, seen
from tutor.scorer import Scored
from tutor.subject_map import MapCore, MapView, prerequisites

DueWhy = Literal[
    "held", "misconception", "prerequisite", "threshold", "hold_back", "drop_back", "built"
]


class Due(NamedTuple):
    idea: str
    hold: bool
    why: DueWhy


def table_mode(answers: Sequence[Answered], mode: Mode) -> Mode:
    last = answers[-3:]
    if sum(a.not_yet or a.status in ("partial", "wrong") for a in last) >= 2:
        return "worked"
    if len(last) == 3 and all(a.fast and a.status == "solid" for a in last):
        return "open"
    return mode


def not_yet_streak(answers: Sequence[Answered]) -> bool:
    streak = 0
    for answer in reversed(answers):
        if not answer.not_yet:
            break
        streak += 1
    return streak > 0 and streak % 3 == 0


def drop_back(
    core: MapCore, record: LearnerRecord, route: list[RouteEntry], idea: str
) -> tuple[str, Literal["full", "catch_up"]] | None:
    for need in core.idea(idea).needs:
        entry = record.ideas.get(need)
        if entry is not None and entry.status == "secure":
            continue
        if entry is not None and entry.taught_scene is not None:
            return need, "catch_up"
        if any(e.idea == need and e.depth == "skip" for e in route):
            return need, "full"
        return None
    return None


def fired(idea: str, earlier: Scored | None, scored: Scored) -> Due | None:
    if len(scored.results) != 3 or not scored.agreed or scored.status != "wrong":
        return None
    if earlier is not None and seen(earlier, [r.misconception for r in earlier.results]):
        return Due(idea, False, "misconception")
    for hits in (
        [r.prior.idea if r.prior else None for r in scored.results],
        [r.misused_term.idea if r.misused_term else None for r in scored.results],
    ):
        prerequisite = seen(scored, hits)
        if prerequisite:
            return Due(prerequisite[0], False, "prerequisite")
    return None


def threshold_weak(last: Scored | None, revealed: bool) -> bool:
    return (
        revealed
        or last is None
        or not (last.agreed and last.status == "solid" and len(last.results) == 3)
    )


def hold_back(
    view: MapView, record: LearnerRecord, next_idea: str | None, used: Collection[str]
) -> list[Due]:
    needs = prerequisites(view, next_idea) if next_idea is not None else set()
    return [
        Due(idea.id, True, "hold_back")
        for idea in view.ideas
        if record.weak(idea.id)
        and not record.ideas[idea.id].missing
        and idea.id not in used
        and (
            idea.id in needs or (idea.threshold and record.ideas[idea.id].taught_scene is not None)
        )
    ]
