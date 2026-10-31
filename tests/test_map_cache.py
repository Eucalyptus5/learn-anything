import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.fakes import edited, small
from tutor.map_cache import MapStore, map_key
from tutor.subject_map import MapVerdict, ReviewFault, map_fault, map_prompt_text, stand_in_faults

SUBJECT = "PPO"
GIVES_AWAY = ReviewFault(
    category="gives_away",
    idea="clip",
    field="recall",
    item="Recall 1",
    what="The question names the clip range it asks for.",
)
WRONG_POINT = ReviewFault(
    category="wrong_point",
    idea="ratio",
    field="transfer",
    item="Question 1 Expects",
    what="The expected point inverts the probability ratio.",
)
passed = MapVerdict(faults=[GIVES_AWAY])
failed = MapVerdict(faults=[WRONG_POINT])
KEY = map_key(SUBJECT, "p")
OLD_BAYES_KEY = "00af80da7b3e1b30-5896b0a6dfc3"


@pytest.fixture
def store(tmp_path: Path) -> MapStore:
    return MapStore(tmp_path)


def dangling(data: dict) -> None:
    data["ideas"][0]["needs"] = ["nowhere"]


def test_the_key_trims_and_lowercases() -> None:
    assert map_key("  PPO \n", "p") == map_key("ppo", "p")
    assert map_key("ppo", "p") != map_key("ppo", "q")
    assert re.fullmatch(r"[0-9a-f]{16}-[0-9a-f]{12}", map_key("ppo", "p"))


def test_the_key_normalises_the_subject() -> None:
    same = ["Bayes Theorem", "Bayes' theorem", "  bayes   THEOREM ", "Bayes-theorem"]
    same.append("Bayes\u2013theorem")
    assert len({map_key(subject, "p") for subject in same}) == 1
    assert map_key("Bayes theorems", "p") != map_key("Bayes Theorem", "p")
    assert map_key("C++", "p") != map_key("C", "p")
    assert map_key("Bayes Theorem", "q") != map_key("Bayes Theorem", "p")


async def test_a_passed_map_loads(store: MapStore) -> None:
    await store.keep(KEY, SUBJECT, small(), passed)

    assert await store.load(KEY) == small()


async def test_a_failed_map_is_kept_but_never_loaded(store: MapStore, tmp_path: Path) -> None:
    await store.keep(KEY, SUBJECT, small(), failed)

    folder = tmp_path / KEY
    assert (folder / "map.json").is_file()
    verdict = json.loads((folder / "verdict.json").read_text())
    assert verdict["passed"] is False
    assert verdict["subject"] == SUBJECT
    assert verdict["faults"] == [WRONG_POINT.model_dump()]
    assert set(verdict["faults"][0]) == {"category", "idea", "field", "item", "what"}
    assert await store.load(KEY) is None

    await store.keep(KEY, SUBJECT, small(), passed)

    verdict = json.loads((folder / "verdict.json").read_text())
    assert verdict["passed"] is True
    assert verdict["faults"] == [GIVES_AWAY.model_dump()]


async def test_a_flagged_map_is_kept_but_never_loaded(store: MapStore, tmp_path: Path) -> None:
    register = ReviewFault(
        category="register",
        idea="policy",
        field="core",
        item="predict",
        what="The question sets the idea in a farmyard puzzle.",
    )
    await store.keep(KEY, SUBJECT, small(), MapVerdict(faults=[register]))

    verdict = json.loads((tmp_path / KEY / "verdict.json").read_text())
    assert verdict["passed"] is False
    assert verdict["faults"] == [register.model_dump()]
    assert await store.load(KEY) is None


async def test_nothing_or_broken_loads_nothing(store: MapStore, tmp_path: Path) -> None:
    assert await store.load(KEY) is None

    await store.keep(KEY, SUBJECT, small(), passed)
    (tmp_path / KEY / "map.json").write_text("{not json")
    assert await store.load(KEY) is None

    broken = edited(dangling)
    assert map_fault(broken) is not None
    await store.keep(KEY, SUBJECT, broken, passed)
    assert await store.load(KEY) is None


async def test_writes_leave_no_temporary_file(store: MapStore, tmp_path: Path) -> None:
    await store.keep(KEY, SUBJECT, small(), passed)

    assert sorted(path.name for path in (tmp_path / KEY).iterdir()) == ["map.json", "verdict.json"]


async def test_disputes_append_in_order(store: MapStore, tmp_path: Path) -> None:
    first = datetime(2026, 10, 23, 9, 30, tzinfo=UTC)
    second = datetime(2026, 10, 23, 9, 31, tzinfo=UTC)

    await store.dispute(KEY, "the clip is wrong", "clip", first)
    await store.dispute(KEY, "that whole map is off", None, second)

    lines = (tmp_path / KEY / "disputes.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [
        {"at": first.isoformat(), "idea": "clip", "text": "the clip is wrong"},
        {"at": second.isoformat(), "idea": None, "text": "that whole map is off"},
    ]


async def test_a_stand_in_in_map_text_fails_the_verdict(store: MapStore, tmp_path: Path) -> None:
    def grouped(data: dict) -> None:
        data["ideas"][1]["recall"][0]["text"] = "What do the returns of the group of cases share?"

    m = edited(grouped)
    (found,) = stand_in_faults(m)
    assert found.category == "unclear"
    assert '"the group of cases"' in found.what
    assert (found.idea, found.field, found.item) == (m.ideas[1].id, "recall", "Recall 1")

    await store.keep(KEY, SUBJECT, m, MapVerdict(faults=[GIVES_AWAY, *stand_in_faults(m)]))

    verdict = json.loads((tmp_path / KEY / "verdict.json").read_text())
    assert verdict["passed"] is False
    assert await store.load(KEY) is None


async def test_an_old_map_is_never_loaded(store: MapStore, tmp_path: Path) -> None:
    await store.keep(KEY, SUBJECT, small(), passed)
    assert await store.load(KEY) == small()

    old = json.loads(small().model_dump_json(by_alias=True))
    del old["example"]
    (tmp_path / KEY / "map.json").write_text(json.dumps(old))

    assert json.loads((tmp_path / KEY / "verdict.json").read_text())["passed"] is True
    assert await store.load(KEY) is None
    assert map_key("Bayes' theorem", map_prompt_text()) != OLD_BAYES_KEY


def test_the_answer_line_retires_the_cache() -> None:
    assert not map_key("Bayes' theorem", map_prompt_text()).endswith("-d82886f98e09")
