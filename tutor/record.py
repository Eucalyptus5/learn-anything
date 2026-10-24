from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from tutor.ladder import PendingKind
from tutor.scorer import Scored, Status
from tutor.subject_map import MapView

RecordStatus = Literal["unknown", "partial", "solid", "secure"]
Confidence = Literal["sure", "guess"]


class IdeaRecord(BaseModel):
    status: RecordStatus = "unknown"
    misconceptions: list[int] = Field(default_factory=list)
    last_asked: float | None = None
    confidence: Confidence | None = None
    confident_errors: int = 0
    solid_scenes: list[int] = Field(default_factory=list)
    last_taught: float | None = None
    taught_scene: int | None = None
    missing: bool = False


def seen[T](scored: Scored, values: list[T | None]) -> list[T]:
    needed = 1 if len(scored.results) == 1 and scored.agreed else 2
    given = Counter(v for v in values if v is not None)
    return [v for v, n in given.items() if n >= needed]


@dataclass
class Answered:
    ideas: list[str]
    kind: PendingKind
    not_yet: bool
    fast: bool
    status: Status | None = None


@dataclass
class LearnerRecord:
    ideas: dict[str, IdeaRecord] = field(default_factory=dict)
    answers: list[Answered] = field(default_factory=list)

    def apply(
        self, idea: str, scored: Scored, at: float, *, scene: int = 0, after_reveal: bool = False
    ) -> None:
        record = self.ideas.setdefault(idea, IdeaRecord())
        if scored.agreed and scored.status == "solid" and not after_reveal:
            earlier = any(s < scene for s in record.solid_scenes)
            record.solid_scenes.append(scene)
            record.status = "secure" if earlier else "solid"
        else:
            record.status = "partial"
        record.last_asked = at
        record.misconceptions += [
            i
            for i in seen(scored, [r.misconception for r in scored.results])
            if i not in record.misconceptions
        ]
        given = Counter(r.confidence for r in scored.results if r.confidence is not None)
        runs_needed = 1 if len(scored.results) == 1 else 2
        confidence = next((c for c, n in given.items() if n >= runs_needed), None)
        if confidence is not None:
            record.confidence = confidence
        if scored.status == "wrong" and confidence == "sure":
            record.confident_errors += 1

    def taught(self, idea: str, at: float, scene: int) -> None:
        record = self.ideas.setdefault(idea, IdeaRecord())
        record.last_taught = at
        record.taught_scene = scene

    def weak(self, idea: str) -> bool:
        record = self.ideas.get(idea)
        return record is not None and record.status == "partial"

    def text(self, view: MapView) -> str:
        lines = []
        for idea in view.ideas:
            record = self.ideas.get(idea.id)
            if record is None:
                continue
            beliefs = [idea.misconceptions[i].belief for i in record.misconceptions]
            lines.append(
                f"{idea.title} ({idea.id}): {record.status}; "
                f"misconceptions seen: {', '.join(beliefs) or 'none'}; "
                f"confident errors: {record.confident_errors}"
                + ("; missing" if record.missing else "")
            )
        entries = [
            f"{'not yet' if a.not_yet else a.status or 'pending'} {'fast' if a.fast else 'slow'}"
            for a in self.answers[-3:]
        ]
        lines.append(
            f"Last answers, oldest first: {', '.join(entries)}"
            if entries
            else "Last answers: none."
        )
        return "\n".join(lines)
