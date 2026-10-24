from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from tutor.scorer import Scored
from tutor.subject_map import MapView

RecordStatus = Literal["unknown", "partial", "solid", "secure"]


class IdeaRecord(BaseModel):
    status: RecordStatus = "unknown"
    misconceptions: list[int] = Field(default_factory=list)
    last_asked: float | None = None


@dataclass
class LearnerRecord:
    ideas: dict[str, IdeaRecord] = field(default_factory=dict)

    def apply(self, idea: str, scored: Scored, at: float) -> None:
        record = self.ideas.setdefault(idea, IdeaRecord())
        record.status = "solid" if scored.agreed and scored.status == "solid" else "partial"
        record.last_asked = at
        needed = 1 if len(scored.results) == 1 and scored.agreed else 2
        seen = Counter(r.misconception for r in scored.results if r.misconception is not None)
        record.misconceptions += [
            i for i, n in seen.items() if n >= needed and i not in record.misconceptions
        ]

    def text(self, view: MapView) -> str:
        lines = []
        for idea in view.ideas:
            record = self.ideas.get(idea.id)
            if record is None:
                continue
            beliefs = [idea.misconceptions[i].belief for i in record.misconceptions]
            lines.append(
                f"{idea.title} ({idea.id}): {record.status}; "
                f"misconceptions seen: {', '.join(beliefs) or 'none'}"
            )
        return "\n".join(lines)
