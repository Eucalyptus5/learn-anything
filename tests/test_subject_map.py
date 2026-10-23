import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from tests.fakes import FakeStream, FakeWriter, edited, small
from tutor.lesson import Scene
from tutor.subject_map import (
    CATCH_UP_SUFFIX,
    MAP_CHECK_FORMAT,
    MAP_CHECK_PROMPT,
    MAP_ERROR,
    CoreIdea,
    MapCore,
    MapVerdict,
    MapView,
    Misconception,
    SubjectMap,
    branches,
    catch_up_scene,
    check_map,
    hotwords,
    main_chain,
    map_fault,
    map_view,
    prerequisites,
    rest_text,
)
from tutor.visuals import SCENE_ID

DRAFT_SCHEMAS = {
    Misconception: "10e55ed586e68114cd0c8658d7dff6903f1d30bebe910a6383e404f984b0467c",
    CoreIdea: "4be1ab5b451cccd78393c2eccb0f4df874e20bb9df3011fefd5b794e5baf4e1e",
    MapCore: "0ccc95db83980c811e92a5f74927268835bd9af26f03a0df12525310ed6f4e25",
}
POSITION = "see tutor/session.py:12"
REVIEW_PROMPT_SHA = "1b7e47e7f02f36a43d7d1180dd4df683fa2121a492fa049054f29e5ec3f7558f"
REVIEW_FORMAT_SHA = "e09d68fdc886fa4122e055a976be36299556e6c05f170c7cc6b420db63867590"
SMALL_REST = Path(__file__).parent / "data" / "maps" / "small.rest.txt"
CHECK = {"model": "muse", "effort": "high", "max_tokens": 28000, "timeout_s": 300.0}

view = map_view(small())


def schema_digest(model: type[BaseModel]) -> str:
    return hashlib.sha256(
        json.dumps(model.model_json_schema(), sort_keys=True).encode()
    ).hexdigest()


def idea(data: dict, idea_id: str) -> dict:
    return next(entry for entry in data["ideas"] if entry["id"] == idea_id)


def fault(fn: Callable[[dict], None]) -> str:
    found = map_fault(edited(fn))
    assert found is not None
    assert found.startswith(MAP_ERROR)
    return found


def five_ideas(data: dict) -> None:
    del data["ideas"][5:]


def thirteen_ideas(data: dict) -> None:
    data["ideas"] += data["ideas"][:5]


def one_expectation(data: dict) -> None:
    del data["ideas"][0]["expectations"][1:]


def five_misconceptions(data: dict) -> None:
    data["ideas"][0]["misconceptions"] *= 5


def one_recall(data: dict) -> None:
    del data["ideas"][0]["recall"][1:]


def two_step_catch_up(data: dict) -> None:
    del data["ideas"][0]["catch_up"]["steps"][2:]


def no_pairs(data: dict) -> None:
    data["pairs"] = []


def four_pairs(data: dict) -> None:
    data["pairs"] = data["pairs"] * 2


def four_expects(data: dict) -> None:
    data["ideas"][0]["predict"]["expects"] = ["a", "b", "c", "d"]


def test_the_small_map_passes() -> None:
    assert map_fault(small()) is None


@pytest.mark.parametrize("model", list(DRAFT_SCHEMAS))
def test_the_map_models_are_the_drafts(model: type[BaseModel]) -> None:
    assert schema_digest(model) == DRAFT_SCHEMAS[model]


@pytest.mark.parametrize(
    "fn",
    [
        five_ideas,
        thirteen_ideas,
        one_expectation,
        five_misconceptions,
        one_recall,
        two_step_catch_up,
        no_pairs,
        four_pairs,
        four_expects,
    ],
)
def test_counts_are_refused_when_parsed(fn: Callable[[dict], None]) -> None:
    with pytest.raises(ValidationError):
        edited(fn)


def test_repeated_ids_are_named() -> None:
    def two_clips(data: dict) -> None:
        idea(data, "trust")["id"] = "clip"

    found = fault(two_clips)
    assert "clip" in found


@pytest.mark.parametrize("need", ["value", "clip"])
def test_a_need_on_a_missing_idea_or_on_itself_is_refused(need: str) -> None:
    def needs(data: dict) -> None:
        idea(data, "clip")["needs"].append(need)

    assert "clip" in fault(needs)


def test_a_cycle_is_named_in_map_order() -> None:
    def looped(data: dict) -> None:
        idea(data, "ratio")["needs"].append("trust")

    assert "ratio, trust" in fault(looped)


def test_exactly_one_top() -> None:
    def two_tops(data: dict) -> None:
        idea(data, "ppo")["needs"].remove("trust")

    assert "ppo, trust" in fault(two_tops)


def test_threshold_on_one_or_two() -> None:
    def threshold(ids: set[str]) -> Callable[[dict], None]:
        def mark(data: dict) -> None:
            for entry in data["ideas"]:
                entry["threshold"] = entry["id"] in ids

        return mark

    assert "threshold" in fault(threshold(set()))
    assert "threshold" in fault(threshold({"advantage", "clip", "ppo"}))
    assert map_fault(edited(threshold({"clip"}))) is None


@pytest.mark.parametrize(
    "fn",
    [
        lambda data: data["transfer"].pop(),
        lambda data: data["transfer"].append(data["transfer"][0]),
        lambda data: data["transfer"].append({**data["transfer"][0], "idea": "value"}),
    ],
    ids=["missing", "doubled", "unknown"],
)
def test_transfer_covers_each_idea_once(fn: Callable[[dict], None]) -> None:
    assert "transfer" in fault(fn)


@pytest.mark.parametrize("ideas", [["clip", "clip"], ["clip", "value"]])
def test_pairs_name_two_existing_ideas(ideas: list[str]) -> None:
    def paired(data: dict) -> None:
        data["pairs"][0]["ideas"] = ideas

    assert ", ".join(ideas) in fault(paired)


@pytest.mark.parametrize(
    "field, value",
    [
        ("ask", "What comes next?"),
        ("teach", ""),
        ("kind", "predict"),
        ("idea", "clip"),
        ("expects", ["e"]),
    ],
)
def test_a_catch_up_step_never_asks(field: str, value: str | list[str]) -> None:
    def changed(data: dict) -> None:
        idea(data, "clip")["catch_up"]["steps"][1][field] = value

    assert "catch-up for clip" in fault(changed)


def test_a_source_position_anywhere_is_refused() -> None:
    def in_correction(data: dict) -> None:
        idea(data, "clip")["misconceptions"][0]["correction"] += " " + POSITION

    def in_transfer(data: dict) -> None:
        data["transfer"][0]["questions"][1]["text"] += " " + POSITION

    assert "source position" in fault(in_correction)
    assert "source position" in fault(in_transfer)


@pytest.mark.parametrize("field, value", [("expects", [POSITION]), ("idea", POSITION)])
def test_a_source_position_in_a_catch_up_ask_field_is_refused_as_an_ask(
    field: str, value: str | list[str]
) -> None:
    def changed(data: dict) -> None:
        idea(data, "clip")["catch_up"]["steps"][1][field] = value

    assert "catch-up for clip asks" in fault(changed)


def test_a_catch_up_names_only_catalogue_pieces() -> None:
    def unknown(data: dict) -> None:
        idea(data, "clip")["catch_up"]["steps"][2]["show"] = "a foo_bar over the band"

    assert "foo_bar" in fault(unknown)


def test_the_view_drops_transfer() -> None:
    assert "transfer" not in MapView.model_fields
    assert not hasattr(view, "transfer")
    text = view.model_dump_json()
    for entry in small().transfer:
        for question in entry.questions:
            assert question.text not in text


def test_the_whole_map_is_not_a_view() -> None:
    whole = small()
    assert not isinstance(whole, MapView) and not isinstance(whole, MapCore)
    assert isinstance(map_view(whole), MapView) and isinstance(map_view(whole), MapCore)
    assert isinstance(whole, SubjectMap)


def test_the_view_shares_no_list_with_the_map() -> None:
    whole = small()
    copy = map_view(whole)
    copy.ideas[0].needs.append("returns")
    copy.terms.append("extra")
    assert whole.ideas[0].needs == [] and "extra" not in whole.terms


def test_an_unknown_idea_is_a_key_error() -> None:
    assert view.idea("clip").catch_up.title == "A band around one"
    with pytest.raises(KeyError):
        view.idea("value")


def test_the_main_chain() -> None:
    assert main_chain(view) == ["policy", "returns", "advantage", "clip", "ppo"]


def test_a_chain_tie_follows_the_needs_order() -> None:
    def reordered(data: dict) -> None:
        idea(data, "clip")["needs"] = ["ratio", "baseline", "advantage"]

    tied = map_view(edited(reordered))
    assert main_chain(tied) == ["policy", "returns", "baseline", "clip", "ppo"]


def test_branches_in_join_order() -> None:
    assert branches(view) == [("ratio", "clip"), ("baseline", "clip"), ("trust", "ppo")]


def test_prerequisites_are_transitive() -> None:
    assert prerequisites(view, "clip") == {"ratio", "policy", "advantage", "returns", "baseline"}


def test_the_catch_up_scene() -> None:
    scene = catch_up_scene(view, "clip")
    assert isinstance(scene, Scene)
    assert scene.id == "clip-catch-up"
    assert len(scene.steps) == 3
    assert scene.title == view.idea("clip").catch_up.title


def test_an_idea_id_leaves_room_for_the_suffix() -> None:
    def renamed(new_id: str) -> Callable[[dict], None]:
        def rename(data: dict) -> None:
            idea(data, "policy")["id"] = new_id
            for entry in data["ideas"]:
                entry["needs"] = [new_id if need == "policy" else need for need in entry["needs"]]
            for entry in data["transfer"]:
                if entry["idea"] == "policy":
                    entry["idea"] = new_id

        return rename

    longest = "p" * 23
    assert map_fault(edited(renamed(longest))) is None
    with pytest.raises(ValidationError):
        edited(renamed("p" * 24))
    assert re.match(SCENE_ID, longest + CATCH_UP_SUFFIX)


def test_hotwords_join_the_terms() -> None:
    assert hotwords(view) == ", ".join(view.terms)


def review_fault(category: str) -> dict[str, str]:
    return {
        "category": category,
        "idea": "clip",
        "field": "recall",
        "item": "Recall 1",
        "what": "The expected point is wrong.",
    }


def review(*categories: str) -> FakeStream:
    faults = [review_fault(category) for category in categories]
    return FakeStream([], finish_reason="stop", content=[json.dumps({"faults": faults})])


async def checked(stream: FakeStream) -> MapVerdict | str:
    return await check_map(FakeWriter([stream]), "PPO", small(), **CHECK)


def test_the_check_format_is_the_measured_one() -> None:
    text = json.dumps(MAP_CHECK_FORMAT, indent=1)
    assert hashlib.sha256(text.encode()).hexdigest() == REVIEW_FORMAT_SHA


def test_rest_text_renders_the_rest() -> None:
    m = small()
    text = rest_text(m)

    assert text == SMALL_REST.read_text().removesuffix("\n")
    transfer = text.split("#### Transfer\n")[1]
    for entry in m.transfer:
        for k, question in enumerate(entry.questions, start=1):
            assert f"- **Question {k}:** {question.text}" in transfer
    for k, pair in enumerate(m.pairs, start=1):
        head = f"- **Pair {k}:** {' and '.join(pair.ideas)}\n  - **Question:** "
        assert head + pair.question.text in text


async def test_check_map_sends_the_review() -> None:
    m = small()
    stream = review()
    core = MapCore(
        ideas=[
            CoreIdea.model_validate(i.model_dump(exclude={"recall", "catch_up"})) for i in m.ideas
        ],
        terms=m.terms,
    )

    verdict = await checked(stream)

    assert verdict == MapVerdict(faults=[])
    assert hashlib.sha256(MAP_CHECK_PROMPT.encode()).hexdigest() == REVIEW_PROMPT_SHA
    assert stream.prompt.system == MAP_CHECK_PROMPT
    assert stream.request["response_format"] == MAP_CHECK_FORMAT
    assert "tools" not in stream.request
    assert stream.prompt.user_text == (
        f"Subject: PPO\nCore: {core.model_dump_json(by_alias=True)}\n\n"
        f"Second part, one version:\n\n{rest_text(m)}"
    )


async def test_a_wrong_point_fails_the_verdict() -> None:
    assert (await checked(review())).passed()
    kept = await checked(review("gives_away", "repeats_core", "other"))
    assert kept.passed()
    assert [fault.category for fault in kept.faults] == ["gives_away", "repeats_core", "other"]
    assert not (await checked(review("gives_away", "wrong_point", "other"))).passed()


async def test_a_failed_check_is_a_string() -> None:
    cut = FakeStream([], finish_reason="length", content=['{"faults": ['])
    assert isinstance(await checked(cut), str)
    assert isinstance(await checked(review("spelling")), str)
