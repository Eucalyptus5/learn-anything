import asyncio
import hashlib
import json
import os
import tempfile
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from tutor.subject_map import MapVerdict, ReviewFault, SubjectMap, map_fault


class KeptVerdict(BaseModel):
    subject: str
    passed: bool
    faults: list[ReviewFault]
    checked_at: datetime


def map_key(subject: str, prompt_text: str) -> str:
    kept = []
    for char in subject.lower():
        category = unicodedata.category(char)
        if category == "Pd":
            kept.append(" ")
        elif not category.startswith("P"):
            kept.append(char)
    plain = " ".join("".join(kept).split())
    named = hashlib.sha256(plain.encode()).hexdigest()[:16]
    prompted = hashlib.sha256(prompt_text.encode()).hexdigest()[:12]
    return f"{named}-{prompted}"


def _replace(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        out.write(text)
    os.replace(out.name, path)


class MapStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _load(self, key: str) -> SubjectMap | None:
        folder = self.root / key
        try:
            verdict = KeptVerdict.model_validate_json((folder / "verdict.json").read_text())
            if not verdict.passed:
                return None
            m = SubjectMap.model_validate_json((folder / "map.json").read_text())
        except (OSError, ValueError):
            return None
        return m if map_fault(m) is None else None

    async def load(self, key: str) -> SubjectMap | None:
        return await asyncio.to_thread(self._load, key)

    def _keep(self, key: str, verdict: KeptVerdict, m: SubjectMap) -> None:
        folder = self.root / key
        folder.mkdir(parents=True, exist_ok=True)
        # A keep cut short must never pair a new map with the old passing verdict.
        (folder / "verdict.json").unlink(missing_ok=True)
        _replace(folder / "map.json", m.model_dump_json(by_alias=True))
        _replace(folder / "verdict.json", verdict.model_dump_json())

    async def keep(self, key: str, subject: str, m: SubjectMap, verdict: MapVerdict) -> None:
        kept = KeptVerdict(
            subject=subject,
            passed=verdict.passed(),
            faults=verdict.faults,
            checked_at=datetime.now(UTC),
        )
        await asyncio.to_thread(self._keep, key, kept, m)

    def _dispute(self, key: str, line: str) -> None:
        folder = self.root / key
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "disputes.jsonl").open("a") as out:
            out.write(line + "\n")

    async def dispute(self, key: str, text: str, idea: str | None, at: datetime) -> None:
        line = json.dumps({"at": at.isoformat(), "idea": idea, "text": text})
        await asyncio.to_thread(self._dispute, key, line)
