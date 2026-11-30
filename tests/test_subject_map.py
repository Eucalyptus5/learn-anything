import asyncio
import copy
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import get_args

import httpx2
import pytest
from openai import APIError
from pydantic import BaseModel, ValidationError

from tests.fakes import FakeStream, FakeWriter, core, edited, rest, small, strict
from tutor import subject_map
from tutor.lesson import Scene
from tutor.planner import PIECES
from tutor.reasoning import ToolFailure, TurnChunk
from tutor.subject_map import (
    ANSWER_LINE,
    CATCH_UP_SUFFIX,
    MAP_CHECK_FORMAT,
    MAP_CHECK_PROMPT,
    MAP_CORE_PROMPT,
    MAP_CORE_TOOL,
    MAP_CORE_TOOLS,
    MAP_ERROR,
    MAP_REST_FORMAT,
    MAP_REST_PROMPT,
    CoreIdea,
    MapCore,
    MapQuestion,
    MapRest,
    MapVerdict,
    MapView,
    Misconception,
    QuestionKind,
    RestIdea,
    ReviewFault,
    SubjectMap,
    branches,
    catch_up_scene,
    check_map,
    join_map,
    main_chain,
    map_fault,
    map_prompt_text,
    map_view,
    opening_scene,
    prerequisites,
    rest_text,
    stand_in_faults,
    write_map_core,
    write_map_rest,
)
from tutor.visuals import SCENE_ID

DRAFT_SCHEMAS = {
    Misconception: "3fa76fc9bcc74ff3237d814eb0262ea07ee50e7193af38e9b004cebd3cc3a638",
    CoreIdea: "d22eb286661f479a8d7ffaa9e7f1923c00b514d7d64368267f9e78ab70e12ce0",
    MapCore: "ff9ed020efc5cb6846ae92a4140387aca067176036ef5bbf391309e69e6ba899",
    RestIdea: "cd1aeac9168a904c7c8b75ccc9aef88cfcb50ef3c72e7d411fc6e3b3299fffb8",
    MapRest: "4c6bb14f57eba8e15bb58a331a587f700de9677e2fa653eb1ba994b3e719a085",
}
POSITION = "see tutor/session.py:12"
REVIEW_PROMPT_SHA = "daa515d3e1fdf450d649eea71a2aa4f16e8d465586ec8aa49edc9cbc64db0ff7"
REVIEW_FORMAT_SHA = "adda5f49ca9aa784208200c91b982c7ac688c5e8ffbf13a173a3d48c3f5748a5"
SMALL_REST = Path(__file__).parent / "data" / "maps" / "small.rest.txt"
CHECK = {"model": "muse", "effort": "high", "max_tokens": 28000, "timeout_s": 300.0}
CORE_PROMPT_SHA = "d53e2300e8dc5d581e2d04de4280fd4a4098f8876d08e34b36c6aab67d370dfd"
REST_PROMPT_SHA = "8566b6ffc9c62e5c57d62d5304640cd1b204d384807090247103ccbf8d9088dc"
CORE_TOOL_SHA = "a41e13fb58dcdfcc52f66e039cbd4c8e003309c0a4ab1d7efe5706dfcf70d6ab"
REST_FORMAT_SHA = "fa4b76054c448299c1ea5b9e46b85b5399c5f920860fd58654bb0d9544e56ec3"
UPSTREAM = APIError("upstream", httpx2.Request("POST", "https://reasoning.invalid"), body=None)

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
        example=m.example,
        protagonist=m.protagonist,
        details=m.details,
        figures=m.figures,
        ideas=[
            CoreIdea.model_validate(i.model_dump(exclude={"recall", "catch_up"})) for i in m.ideas
        ],
        terms=m.terms,
        opening=m.opening,
        breaks=m.breaks,
        lines=m.lines,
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
    kept = await checked(review("gives_away", "other"))
    assert kept.passed()
    assert [fault.category for fault in kept.faults] == ["gives_away", "other"]
    assert not (await checked(review("gives_away", "wrong_point", "other"))).passed()
    assert not (await checked(review("gives_away", "off_example"))).passed()


async def test_a_failed_check_is_a_string() -> None:
    cut = FakeStream([], finish_reason="length", content=['{"faults": ['])
    assert isinstance(await checked(cut), str)
    assert isinstance(await checked(review("spelling")), str)


def core_call(
    args: dict, raises: BaseException | None = None, hold: asyncio.Event | None = None
) -> FakeStream:
    text = json.dumps(args)
    call = TurnChunk(kind="tool_call", text=text, tool_call_id="c", tool_name=MAP_CORE_TOOL)
    return FakeStream([call], raises=raises, hold=hold)


def rest_reply(text: str) -> FakeStream:
    return FakeStream([], finish_reason="stop", content=[text])


def without_trust(data: dict) -> None:
    data["ideas"] = [entry for entry in data["ideas"] if entry["id"] != "trust"]


GREETING_LINE = (
    "Asked what brings them to PPO and whether they have built or used anything like it, "
    "the learner said: "
)


async def wrote_core(
    stream: FakeStream, fault: str | None = None, folder: bool = False, answer: str = ""
) -> MapCore | ToolFailure:
    return await write_map_core(FakeWriter([stream]), "PPO", folder, fault, answer=answer, **CHECK)


async def wrote_rest(
    stream: FakeStream, fault: str | None = None, folder: bool = False
) -> SubjectMap | ToolFailure:
    return await write_map_rest(FakeWriter([stream]), "PPO", folder, core(), fault, **CHECK)


def test_the_map_prompts_are_the_drafts() -> None:
    assert hashlib.sha256(MAP_CORE_PROMPT.encode()).hexdigest() == CORE_PROMPT_SHA
    assert hashlib.sha256(MAP_REST_PROMPT.encode()).hexdigest() == REST_PROMPT_SHA


def test_the_map_explain_question_rests_on_told_facts() -> None:
    flat = " ".join(MAP_CORE_PROMPT.split())
    bullet = flat[flat.index("- explain:") : flat.index("- pick:")]

    assert (
        "asks the learner why something in the running example comes out as it does. The "
        "question rests only on what the example states, and an outcome that did not happen "
        "there is never stated as so or as something someone said."
    ) in bullet


CLARITY = ("one best answer", "leaves the reasoning out")
REGISTER = ("written for an adult", "never toys, children's settings or farmyard puzzles")


def test_an_idea_holds_no_first_step() -> None:
    def with_first_step(data: dict) -> None:
        data["ideas"][0]["first_step"] = data["ideas"][0]["explain"]

    assert get_args(QuestionKind) == ("predict", "explain")
    with pytest.raises(ValidationError):
        edited(with_first_step)


def test_the_map_prompts_drop_first_step() -> None:
    assert "first_step" not in map_prompt_text()
    assert "first_step" not in MAP_CHECK_PROMPT
    for text in (MAP_CORE_PROMPT, MAP_REST_PROMPT, MAP_CHECK_PROMPT, json.dumps(MAP_CORE_TOOLS)):
        assert "three diagnostic questions" not in text
        assert "two diagnostic questions" in text


def test_both_map_prompts_hold_the_rules() -> None:
    for prompt in (MAP_CORE_PROMPT, MAP_REST_PROMPT):
        for phrase in CLARITY + REGISTER:
            assert phrase in prompt
    assert "saying plainly that it is wrong" not in MAP_CORE_PROMPT
    assert "only what is true and why" in MAP_CORE_PROMPT
    assert "only what is true and why" in Misconception.model_fields["correction"].description


def test_both_map_prompts_bound_the_question_length() -> None:
    limit = next(
        m.max_length for m in MapQuestion.model_fields["text"].metadata if hasattr(m, "max_length")
    )
    for prompt in (MAP_CORE_PROMPT, MAP_REST_PROMPT):
        bounds = re.findall(r"under (\d+) characters", prompt)
        assert len(bounds) == 1
        assert int(bounds[0]) < limit


def test_clarity_and_register_fail_the_verdict() -> None:
    def verdict(category: str) -> MapVerdict:
        return MapVerdict.model_validate({"faults": [review_fault(category)]})

    assert not verdict("unclear").passed()
    assert not verdict("register").passed()
    assert verdict("gives_away").passed()
    assert verdict("other").passed()
    assert not verdict("off_example").passed()
    assert "unclear:" in MAP_CHECK_PROMPT
    assert "register:" in MAP_CHECK_PROMPT
    found = ReviewFault(
        category="unclear", idea="clip", field="core", item="explain", what="Two answers fit."
    )
    assert found.field == "core" and found.item == "explain"


GONE = (
    "a few sentences",
    "what kind of answer it wants",
    "never states the method",
    "a case, a word, a number",
    "special case",
    "the numbers and the case",
    "a described case",
    "a parameter or a condition",
    "fresh example",
)


def test_the_map_has_one_running_example() -> None:
    data = small().model_dump(by_alias=True)
    del data["example"]
    with pytest.raises(ValidationError):
        SubjectMap.model_validate(data)
    with pytest.raises(ValidationError):
        SubjectMap.model_validate({**data, "example": "x" * 601})
    for model in (MapCore, MapView, SubjectMap):
        assert next(iter(model.model_fields)) == "example"
    parameters = MAP_CORE_TOOLS[0]["function"]["parameters"]
    assert "example" in parameters["required"]
    assert next(iter(parameters["properties"])) == "example"
    assert core().example == small().example == map_view(small()).example
    assert join_map(core(), rest()).example == small().example


async def test_a_map_placing_the_protagonist_in_a_group_is_refused() -> None:
    name = small().protagonist
    question = f"Why do ten sick adults like {name} test positive?"
    start = f"{MAP_ERROR}these place the protagonist in a group: adults like {name}."

    def explained(data: dict) -> None:
        idea(data, "clip")["explain"]["text"] = question

    def recalled(data: dict) -> None:
        idea(data, "clip")["recall"][0]["text"] = question

    def told(data: dict) -> None:
        data["example"] = f"{data['example']} Ten adults like {name} wait."

    stray = core().model_dump(by_alias=True)
    stray["ideas"][0]["expectations"][0] = question
    refused = await wrote_core(core_call(stray))
    grouped_rest = rest().model_dump(by_alias=True)
    grouped_rest["ideas"][0]["recall"][0]["text"] = question
    joined = join_map(core(), MapRest.model_validate(grouped_rest))

    assert fault(explained).startswith(start) and fault(recalled).startswith(start)
    assert fault(told).startswith(start)
    assert isinstance(refused, ToolFailure) and refused.code == "refused"
    assert refused.detail.startswith(start)
    assert isinstance(joined, str) and joined.startswith(start)
    assert map_fault(small()) is None


async def test_a_map_whose_protagonist_is_not_in_its_example_is_refused() -> None:
    found = fault(lambda data: data.update(protagonist="Sam"))
    stray = core().model_dump(by_alias=True) | {"protagonist": "Sam"}
    refused = await wrote_core(core_call(stray))

    assert found == f"{MAP_ERROR}the protagonist Sam is not in the example."
    assert refused.code == "refused" and refused.detail == found.removesuffix(".")
    assert map_fault(edited(lambda data: data.update(protagonist="rover"))) is None


async def test_a_detail_missing_from_the_example_is_refused() -> None:
    def stray(data: dict) -> None:
        data["details"] += ["the kitchen sill", "gamma 0.9"]

    found = fault(stray)
    carrying = core().model_dump(by_alias=True)
    stray(carrying)
    refused = await wrote_core(core_call(carrying))

    assert found == (
        f"{MAP_ERROR}these details are not in the example, written as there: "
        "the kitchen sill; gamma 0.9."
    )
    assert refused.code == "refused" and refused.detail == found.removesuffix(".")
    assert map_fault(edited(lambda data: data.update(details=["WAREHOUSE  robot"]))) is None


def test_the_map_prompts_drop_stand_ins_and_formats() -> None:
    for phrase in GONE:
        assert phrase not in map_prompt_text()
        assert phrase not in MAP_CHECK_PROMPT
    for prompt in (MAP_CORE_PROMPT, MAP_REST_PROMPT):
        assert "can be answered aloud" in prompt
        assert "running example" in prompt


def test_off_example_fails_and_repeats_core_is_gone() -> None:
    assert not MapVerdict.model_validate({"faults": [review_fault("off_example")]}).passed()
    assert "off_example" in get_args(ReviewFault.model_fields["category"].annotation)
    assert "repeats_core" not in json.dumps(MAP_CHECK_FORMAT)
    assert "repeats_core" not in MAP_CHECK_PROMPT
    assert "off_example:" in MAP_CHECK_PROMPT
    assert "what kind of answer it wants" not in MAP_CHECK_PROMPT
    with pytest.raises(ValidationError):
        ReviewFault.model_validate(review_fault("repeats_core"))


def test_stand_in_faults_name_where_each_hit_sits() -> None:
    def placed(data: dict) -> None:
        idea(data, "clip")["explain"]["text"] = "Say in a sentence why the first thing is clipped."
        data["transfer"][0]["questions"][1]["expects"][0] = "The second piece, in one sentence."
        data["pairs"][0]["question"]["text"] += " Answer in two words."

    assert stand_in_faults(small()) == []
    found = [(f.category, f.idea, f.field, f.item) for f in stand_in_faults(edited(placed))]
    assert found == [
        ("unclear", "clip", "core", "explain"),
        ("unclear", "clip", "core", "explain"),
        ("unclear", "advantage and returns", "pair", "Question"),
        ("unclear", "policy", "transfer", "Question 2 Expects"),
        ("unclear", "policy", "transfer", "Question 2 Expects"),
    ]
    phrases = [
        "say in a sentence",
        "the first thing",
        "answer in two",
        "the second piece",
        "in one sentence",
    ]
    for phrase, hit in zip(phrases, stand_in_faults(edited(placed)), strict=True):
        assert f'"{phrase}"' in hit.what


def figure(quantity: str, at: str, value: float, unit: str = "cups") -> dict[str, object]:
    return {"quantity": quantity, "at": at, "value": value, "unit": unit}


def with_figures(*figures: dict[str, object], **changes: object) -> dict:
    return core().model_dump(by_alias=True) | {"figures": list(figures), **changes}


FIGURES = [figure(f"amount {value}", "in the run", value) for value in (0.7, 0.3, 0.5, 0.2)]


async def test_a_quantity_with_two_figures_is_refused() -> None:
    twice = [figure("demand", "at four dollars", 45), figure("Demand", "at Four  dollars", 80)]
    wrote = await wrote_core(core_call(with_figures(*FIGURES, *twice)))

    assert wrote.code == "refused"
    assert wrote.detail.startswith(MAP_ERROR)
    assert "Demand at Four  dollars has two figures, 45 and 80" in wrote.detail


async def test_one_quantity_at_two_settings_is_allowed() -> None:
    both = [figure("demand", "at four dollars", 80), figure("demand", "at five dollars", 60)]
    wrote = await wrote_core(core_call(with_figures(*FIGURES, *both)))

    assert isinstance(wrote, MapCore)
    assert [each.value for each in wrote.figures[-2:]] == [80, 60]


async def test_a_number_in_details_needs_a_figure() -> None:
    told = core().example + " It sells eighty cups and one cup spills."
    missing = with_figures(
        *FIGURES,
        example=told,
        details=[*core().details, "eighty cups", "one cup"],
        lines=[*core().lines, "It sells eighty cups", "Then one cup spills"],
    )
    wrote = await wrote_core(core_call(missing))
    assert wrote.code == "refused"
    assert "these details hold a number no figure has: eighty cups" in wrote.detail
    assert "one cup" not in wrote.detail

    missing["figures"] = [*FIGURES, figure("sold", "in the run", 80)]
    assert isinstance(await wrote_core(core_call(missing)), MapCore)


def test_a_per_million_detail_needs_only_its_quantity_as_a_figure() -> None:
    detail = "four hundred twenty parts per million"
    data = core().model_dump(by_alias=True)
    data["example"] += f" The air holds {detail}."
    data["details"].append(detail)
    data["lines"].append(f"The air holds {detail}")
    without = MapCore.model_validate(data)
    data["figures"].append(figure("carbon dioxide", "in the air", 420, "parts per million"))

    assert subject_map._core_fault(MapCore.model_validate(data)) is None
    assert subject_map._core_fault(without) == (
        f"{MAP_ERROR}these details hold a number no figure has: {detail}."
    )


async def test_a_fresh_core_with_no_figures_is_refused_for_its_details() -> None:
    wrote = await wrote_core(core_call(with_figures()))
    assert wrote.code == "refused"
    assert "these details hold a number no figure has: 0.7; 0.3; 0.5; 0.2" in wrote.detail


def test_a_recorded_map_with_no_figures_loads() -> None:
    data = small().model_dump(by_alias=True)
    del data["figures"]
    recorded = SubjectMap.model_validate(data)
    assert recorded.figures == []
    assert map_fault(recorded) is None
    stepped = core().model_dump(by_alias=True)
    del stepped["figures"]
    assert MapCore.model_validate(stepped).figures == []


def test_the_tool_requires_figures_though_the_model_defaults_them() -> None:
    parameters = MAP_CORE_TOOLS[0]["function"]["parameters"]
    assert "figures" in parameters["required"]
    assert "figures" not in MapCore.model_json_schema()["required"]
    assert parameters["properties"]["figures"]["items"]["$ref"].endswith("/Figure")
    assert set(parameters["$defs"]["Figure"]["required"]) == {"quantity", "at", "value", "unit"}


async def test_a_figure_naming_a_source_position_is_refused() -> None:
    named = figure("calls", f"in {POSITION}", 3)
    wrote = await wrote_core(core_call(with_figures(*FIGURES, named)))
    assert wrote.code == "refused" and "source position" in wrote.detail

    def placed(data: dict) -> None:
        data["figures"].append(named)

    assert "source position" in fault(placed)


def test_a_catch_up_show_outside_the_figures_is_a_map_fault() -> None:
    def outside(data: dict) -> None:
        idea(data, "ratio")["catch_up"]["steps"][0]["show"] = "a bar at 44, on a scale 0 to 99"

    found = fault(outside)
    assert "the catch-up for ratio: a show line holds 44," in found
    assert "99" not in found.split("which is no figure")[0]

    def no_figures(data: dict) -> None:
        outside(data)
        data["figures"] = []

    assert map_fault(edited(no_figures)) is None


def test_the_join_keeps_the_figures() -> None:
    joined = join_map(core(), rest())
    assert joined.figures == core().figures != []


def test_the_core_is_parsed_without_the_rest() -> None:
    data = core().model_dump(by_alias=True)
    assert MapCore.model_validate(data) == core()
    data["ideas"][0]["recall"] = small().ideas[0].model_dump(by_alias=True)["recall"]
    with pytest.raises(ValidationError):
        MapCore.model_validate(data)


async def test_the_core_is_checked_alone() -> None:
    looped = core().model_dump(by_alias=True)
    idea(looped, "ratio")["needs"].append("trust")
    placed = core().model_dump(by_alias=True)
    idea(placed, "clip")["misconceptions"][0]["correction"] += " " + POSITION
    carrying = core().model_dump(by_alias=True)
    carrying["ideas"][0]["recall"] = []

    cycle = await wrote_core(core_call(looped))
    position = await wrote_core(core_call(placed))
    unfit = await wrote_core(core_call(carrying))

    assert cycle.code == "refused" and "ratio, trust" in cycle.detail
    assert cycle.detail.startswith(MAP_ERROR) and not cycle.detail.endswith(".")
    assert position.code == "refused" and "source position" in position.detail
    assert unfit.code == "refused"
    assert unfit.detail.startswith(f"{MAP_ERROR}the core does not fit {MAP_CORE_TOOL}: ")
    assert await wrote_core(core_call(core().model_dump(by_alias=True))) == core()


async def test_a_fault_is_fed_back() -> None:
    good = core().model_dump(by_alias=True)
    fed = core_call(good)
    plain = core_call(good)
    attached = core_call(good)

    await wrote_core(fed, fault="x")
    await wrote_core(plain)
    await wrote_core(attached, folder=True)

    assert fed.prompt.system == MAP_CORE_PROMPT
    assert fed.request["tools"] == MAP_CORE_TOOLS
    assert fed.prompt.user_text.endswith(
        "\nYour previous call was rejected: x. Call write_map_core again with the whole core."
    )
    assert plain.prompt.user_text == f"Subject: PPO\n{GREETING_LINE}nothing"
    assert attached.prompt.user_text == (
        f"Subject: PPO\n{GREETING_LINE}nothing\n"
        "A folder of source code is attached; the tutor can search it while teaching."
    )


async def test_the_core_is_given_the_greeting_answer_after_the_subject() -> None:
    good = core().model_dump(by_alias=True)
    answered = core_call(good)
    refed = core_call(good)

    await wrote_core(answered, answer="I trained a walker in gym")
    await wrote_core(refed, fault="x", folder=True, answer="I'm new to it.")

    assert answered.prompt.user_text.splitlines() == [
        "Subject: PPO",
        f"{GREETING_LINE}I trained a walker in gym",
    ]
    assert refed.prompt.user_text.splitlines() == [
        "Subject: PPO",
        f"{GREETING_LINE}I'm new to it.",
        "A folder of source code is attached; the tutor can search it while teaching.",
        "Your previous call was rejected: x. Call write_map_core again with the whole core.",
    ]


def test_the_core_serves_the_probe() -> None:
    assert main_chain(core()) == ["policy", "returns", "advantage", "clip", "ppo"]
    assert core().terms == small().terms


def test_join_needs_every_core_id() -> None:
    missing = rest().model_dump(by_alias=True)
    without_trust(missing)
    extra = rest().model_dump(by_alias=True)
    extra["ideas"].append({**extra["ideas"][0], "id": "value"})

    short = join_map(core(), MapRest.model_validate(missing))
    long = join_map(core(), MapRest.model_validate(extra))

    assert isinstance(short, str) and short.startswith(MAP_ERROR) and "trust" in short
    assert isinstance(long, str) and "value" in long
    assert join_map(core(), rest()) == small()


async def test_the_rest_is_strict_and_read_from_content() -> None:
    stream = rest_reply(strict(rest()))

    assert await wrote_rest(stream) == small()
    assert stream.prompt.system == MAP_REST_PROMPT
    assert stream.request["response_format"] == MAP_REST_FORMAT
    assert "tools" not in stream.request
    step = json.loads(strict(rest()))["ideas"][0]["catch_up"]["steps"][0]
    assert step["ask"] == "" and step["kind"] is None and step["expects"] == []


def test_the_rest_format_is_the_measured_one() -> None:
    text = json.dumps(MAP_REST_FORMAT, indent=1)
    assert hashlib.sha256(text.encode()).hexdigest() == REST_FORMAT_SHA


def test_the_core_tool_is_the_measured_one() -> None:
    (only,) = MAP_CORE_TOOLS
    assert only["function"]["name"] == MAP_CORE_TOOL == "write_map_core"
    text = json.dumps(only["function"]["parameters"], sort_keys=True)
    assert hashlib.sha256(text.encode()).hexdigest() == CORE_TOOL_SHA


async def test_the_rest_call_reads_the_core() -> None:
    read = rest_reply(strict(rest()))
    fed = rest_reply(strict(rest()))
    short = rest().model_dump(by_alias=True)
    without_trust(short)

    await wrote_rest(read)
    await wrote_rest(fed, fault="x")
    lacking = await wrote_rest(rest_reply(json.dumps(short)))
    unfit = await wrote_rest(rest_reply(json.dumps({**short, "pairs": []})))

    assert read.prompt.user_text == (
        f"Subject: PPO\nFirst part: {core().model_dump_json(by_alias=True)}"
    )
    for entry in small().transfer:
        for question in entry.questions:
            assert question.text not in read.prompt.user_text
    assert lacking.code == "refused" and "trust" in lacking.detail
    assert not lacking.detail.endswith(".")
    assert unfit.code == "refused"
    assert unfit.detail.startswith(f"{MAP_ERROR}the rest does not fit write_map_rest: ")
    assert fed.prompt.user_text == (
        f"{read.prompt.user_text}\nYour previous reply was rejected: x. Write the whole rest again."
    )


async def test_a_raise_is_not_a_refusal() -> None:
    good = core().model_dump(by_alias=True)
    raising_core = core_call(good, raises=UPSTREAM)
    held_core = core_call(good, hold=asyncio.Event())
    raising_rest = FakeStream([], finish_reason="stop", content=["{"], raises=UPSTREAM)
    held_rest = FakeStream([], finish_reason="stop", content=[strict(rest())], hold=asyncio.Event())

    assert (await wrote_core(raising_core)).code == "call"
    assert (await wrote_rest(raising_rest)).code == "call"
    held = {**CHECK, "timeout_s": 0.01}
    timed_core = await write_map_core(
        FakeWriter([held_core]), "PPO", False, None, answer="", **held
    )
    timed_rest = await write_map_rest(FakeWriter([held_rest]), "PPO", False, core(), None, **held)
    assert timed_core.code == "timeout" and timed_rest.code == "timeout"


def test_the_cache_key_text_covers_both_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    before = map_prompt_text()
    tools = copy.deepcopy(MAP_CORE_TOOLS)
    tools[0]["function"]["parameters"]["properties"]["terms"]["description"] = "Words."
    form = copy.deepcopy(MAP_REST_FORMAT)
    form["json_schema"]["schema"]["properties"]["pairs"]["description"] = "Pairs."

    for name, value in [
        ("MAP_CORE_PROMPT", MAP_CORE_PROMPT + " More."),
        ("MAP_REST_PROMPT", MAP_REST_PROMPT + " More."),
        ("MAP_CORE_TOOLS", tools),
        ("MAP_REST_FORMAT", form),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(subject_map, name, value)
            assert map_prompt_text() != before

    assert map_prompt_text() == before


def test_a_restates_fault_fails_the_verdict() -> None:
    def verdict(*categories: str) -> MapVerdict:
        return MapVerdict.model_validate({"faults": [review_fault(c) for c in categories]})

    assert not verdict("restates").passed()
    assert not verdict("gives_away", "restates", "other").passed()
    assert verdict("gives_away", "other").passed()


def test_the_check_prompt_defines_restates() -> None:
    lines = MAP_CHECK_PROMPT.splitlines()
    core = next(p for p in MAP_CHECK_PROMPT.split("\n\n") if p.startswith("Check the core too"))
    described = ReviewFault.model_fields["category"].description

    assert [line for line in lines if line.startswith("- restates:")]
    assert "restates" in core
    assert described is not None and "restates:" in described


def test_the_core_prompt_tells_a_title_to_name_the_topic() -> None:
    rule = "A title names the topic and never states the result"
    said = " ".join(MAP_CORE_PROMPT.split())
    described = CoreIdea.model_fields["title"].description

    assert rule in said
    assert described is not None and rule in described


async def test_the_review_counts_a_title_that_states_its_answer() -> None:
    gives_away = next(
        " ".join(p.split()) for p in MAP_CHECK_PROMPT.split("\n- ") if p.startswith("gives_away:")
    )
    core = next(p for p in MAP_CHECK_PROMPT.split("\n\n") if p.startswith("Check the core too"))
    described = ReviewFault.model_fields["category"].description
    fault = {
        "category": "gives_away",
        "idea": "clip",
        "field": "core",
        "item": "title",
        "what": "The title states the result its predict question asks for.",
    }
    stream = FakeStream([], finish_reason="stop", content=[json.dumps({"faults": [fault]})])

    verdict = await checked(stream)

    assert "an idea's title that states the result" in gives_away
    assert "gives_away" in core and "title" in core
    assert described is not None and "an idea's title that states the result" in described
    assert [(each.category, each.item) for each in verdict.faults] == [("gives_away", "title")]
    assert verdict.passed()


def test_both_map_prompts_carry_the_answer_line() -> None:
    assert ANSWER_LINE and ANSWER_LINE.isascii()
    assert MAP_CORE_PROMPT.count(ANSWER_LINE) == 1
    assert MAP_REST_PROMPT.count(ANSWER_LINE) == 1


def test_explain_expects_never_restate_the_question_setup() -> None:
    bullet = next(p for p in MAP_CORE_PROMPT.split("\n- ") if p.startswith("explain:"))
    said = " ".join(bullet.split("\n\n")[0].split())

    assert "expects never restate the moment, setting or setup the question itself states" in said
    assert "each one is a reason or result the answer must give" in said


ABSENT = object()
PICK = {"says": "Go left", "follows": "Rover goes left."}
PIECE = {"tells": "Rover stands at a junction.", "asks": "Left or right?", "picks": [PICK, PICK]}
SEVENTEEN = "Rover has stood at the junction seventeen times."
REGISTER_PARAGRAPH = (
    "Register. The map is written for an adult. Its examples come from the subject's real uses, "
    "or\nelse from adult everyday life; never toys, children's settings or farmyard puzzles."
)
Where = tuple[str | int, ...]


def put(data: dict, path: Where, value: object) -> None:
    *parents, last = path
    for key in parents:
        data = data[key]
    if value is ABSENT:
        del data[last]
    else:
        data[last] = value


def cored(*changes: tuple[Where, object]) -> MapCore:
    data = core().model_dump(by_alias=True)
    for path, value in changes:
        put(data, path, value)
    return MapCore.model_validate(data)


def test_a_core_with_an_opening_has_no_fault() -> None:
    written = cored()

    opening = written.opening
    assert written == core()
    assert len(opening.pieces) == len(opening.spare) == 2
    assert len(opening.picture.steps) == 3 and "number_line" in opening.picture.steps[1]
    assert opening.right == 1 and len(opening.why) == 2
    assert opening.teaching.term == written.terms[0]
    assert written.breaks.idea == main_chain(written)[1]
    assert len(written.lines) == len(written.details)
    for each in written.ideas:
        assert len(each.pick.choices) == 2
        assert not [term for term in written.terms if subject_map._appears(term, each.pick.text)]
    assert subject_map._core_fault(written) is None


@pytest.mark.parametrize(
    ("path", "value"),
    [
        pytest.param(("opening", "pieces", 0, "picks"), [PICK] * 3, id="three picks"),
        pytest.param(("opening", "pieces"), [PIECE], id="one piece"),
        pytest.param(("opening", "spare"), [PIECE] * 4, id="four spare pieces"),
        pytest.param(("opening", "picture", "steps"), ["bars: left"] * 2, id="two steps"),
        pytest.param(("opening", "picture", "steps"), ["bars: left"] * 6, id="six steps"),
        pytest.param(("lines", 0), "x" * 61, id="a line of 61"),
        pytest.param(("ideas", 0, "pick", "choices"), ["left"], id="one choice"),
        pytest.param(("ideas", 0, "pick", "choices"), ["left"] * 4, id="four choices"),
        pytest.param(("breaks", "what"), "x" * 301, id="a what of 301"),
        pytest.param(("opening", "right"), 2, id="a right of 2"),
        pytest.param(("opening", "why"), [], id="no why point"),
        pytest.param(("opening", "why"), ["a"] * 4, id="four why points"),
        pytest.param(("opening", "teaching", "plain"), "x" * 401, id="a plain of 401"),
        pytest.param(("opening", "teaching"), ABSENT, id="no teaching"),
    ],
)
def test_the_opening_bounds_hold(path: Where, value: object) -> None:
    with pytest.raises(ValidationError) as refused:
        cored((path, value))

    assert [error["loc"] for error in refused.value.errors()] == [path]


@pytest.mark.parametrize(
    ("path", "limit"),
    [
        (("opening", "pieces", 0, "tells"), 240),
        (("opening", "pieces", 0, "asks"), 200),
        (("opening", "pieces", 0, "picks", 0, "says"), 80),
        (("opening", "pieces", 0, "picks", 0, "follows"), 240),
        (("opening", "spare", 0, "tells"), 240),
        (("opening", "picture", "heading"), 80),
        (("opening", "picture", "show"), 600),
        (("opening", "picture", "steps", 0), 300),
        (("opening", "teaching", "plain"), 400),
        (("opening", "teaching", "term"), 60),
        (("opening", "teaching", "names"), 200),
        (("opening", "why", 0), 200),
        (("breaks", "what"), 300),
        (("lines", 0), 60),
        (("ideas", 0, "pick", "text"), 300),
        (("ideas", 0, "pick", "choices", 0), 60),
        (("ideas", 0, "pick", "why", 0), 200),
    ],
)
def test_an_opening_text_ends_at_its_bound(path: Where, limit: int) -> None:
    cored((path, "x" * limit))
    for unfit in ("", "x" * (limit + 1)):
        with pytest.raises(ValidationError) as refused:
            cored((path, unfit))
        assert [error["loc"] for error in refused.value.errors()] == [path]


def test_an_opening_part_takes_no_other_key() -> None:
    for path in [
        ("opening", "stray"),
        ("opening", "pieces", 0, "stray"),
        ("opening", "pieces", 0, "picks", 0, "stray"),
        ("opening", "picture", "stray"),
        ("opening", "teaching", "idea"),
        ("breaks", "stray"),
        ("ideas", 0, "pick", "stray"),
    ]:
        with pytest.raises(ValidationError):
            cored((path, "x"))


@pytest.mark.parametrize(
    ("path", "value", "part"),
    [
        pytest.param(("lines", 6), ABSENT, "lines holds 6 lines for 7 details", id="a line fewer"),
        pytest.param(
            ("lines", 2),
            "Rover waits at a crossing",
            "line 3 does not hold its detail exactly as details writes it: junction",
            id="a line without its detail",
        ),
        pytest.param(
            ("opening", "pieces", 0, "tells"),
            SEVENTEEN,
            "the tells of opening piece 1 holds 17, which no figure has",
            id="a number in a piece",
        ),
        pytest.param(
            ("opening", "spare", 1, "tells"),
            SEVENTEEN,
            "the tells of spare piece 2 holds 17, which no figure has",
            id="a number in a spare piece",
        ),
        pytest.param(
            ("opening", "picture", "steps", 1),
            "no_such_piece: the chance of going left",
            "an opening picture line names pieces the list lacks: no_such_piece",
            id="an unknown piece",
        ),
        pytest.param(
            ("opening", "picture", "steps", 2),
            "bars: left at 0.7 and right at 44, on a scale 0 to 99",
            "the opening picture: a show line holds 44,",
            id="a picture number",
        ),
        pytest.param(
            ("breaks", "idea"), "nowhere", "breaks.idea is nowhere, which", id="breaks nowhere"
        ),
        pytest.param(
            ("breaks", "idea"), "policy", "breaks.idea is policy, the first", id="breaks first"
        ),
        pytest.param(
            ("ideas", 1, "pick", "right"),
            2,
            "the pick of returns has right 2, which is no index of its 2 choices",
            id="a right past the choices",
        ),
        pytest.param(
            ("ideas", 1, "pick", "choices", 0),
            "the last reward",
            "the pick of returns does not say these choices in its text: the last reward",
            id="a choice not said",
        ),
        pytest.param(
            ("opening", "teaching", "term"),
            "momentum",
            "opening.teaching.term is momentum, which is not one of terms",
            id="a term not listed",
        ),
        pytest.param(
            ("opening", "teaching", "names"),
            "That rule is what the subject calls it.",
            "opening.teaching.names does not hold the term policy",
            id="a naming sentence without the term",
        ),
    ],
)
def test_a_core_is_refused_for_each_broken_opening_part(
    path: Where, value: object, part: str
) -> None:
    found = subject_map._core_fault(cored((path, value)))

    assert found is not None
    assert found.startswith(MAP_ERROR) and found.endswith(".")
    assert part in found


async def test_a_broken_opening_is_fed_back_as_a_refusal() -> None:
    body = cored((("breaks", "idea"), "nowhere")).model_dump(by_alias=True)

    refused = await wrote_core(core_call(body))

    assert isinstance(refused, ToolFailure) and refused.code == "refused"
    assert refused.detail.startswith(f"{MAP_ERROR}breaks.idea is nowhere")
    assert not refused.detail.endswith(".")


def test_the_first_opening_fault_wins() -> None:
    ordered = [
        (("protagonist",), "Sam", "the protagonist Sam"),
        (("ideas", 0, "explain", "text"), "Why do robots like Rover turn?", "in a group"),
        (("lines", 6), ABSENT, "lines holds 6 lines"),
        (("lines", 2), "Rover waits at a crossing", "line 3 does not hold its detail"),
        (("opening", "pieces", 1, "tells"), SEVENTEEN, "opening piece 2 holds 17"),
        (("opening", "spare", 0, "tells"), SEVENTEEN, "spare piece 1 holds 17"),
        (("opening", "picture", "steps", 0), "no_such_piece: the junction", "no_such_piece"),
        (("opening", "picture", "show"), "the junction, 44 times", "a show line holds 44,"),
        (("breaks", "idea"), "policy", "breaks.idea is policy"),
        (("ideas", 7, "pick", "right"), -1, "the pick of trust has right -1"),
        (("opening", "teaching", "term"), "momentum", "opening.teaching.term is momentum"),
    ]

    for k, (_, _, part) in enumerate(ordered):
        found = subject_map._core_fault(cored(*((path, value) for path, value, _ in ordered[k:])))
        assert found is not None and part in found


def test_a_plain_number_in_the_teaching_is_not_refused() -> None:
    figures = [each.model_dump() for each in core().figures if each.value != 2]
    plain = "Over two mornings at the junction Rover goes left on some visits and right on others."
    taught = cored((("figures",), figures), (("opening", "teaching", "plain"), plain))
    told = cored((("figures",), figures), (("opening", "pieces", 0, "tells"), plain))

    assert subject_map._core_fault(taught) is None
    assert "opening piece 1 holds 2, which no figure has" in subject_map._core_fault(told)


def test_a_guessed_number_in_a_question_is_not_refused() -> None:
    guessed = cored(
        (("opening", "pieces", 0, "asks"), "Would you guess near seventeen visits, or far fewer?"),
        (("opening", "pieces", 0, "picks", 0, "says"), "Near seventeen"),
        (("opening", "pieces", 0, "picks", 1, "follows"), "Rover makes about seventeen visits."),
    )

    assert 17 not in {figure.value for figure in guessed.figures}
    assert subject_map._core_fault(guessed) is None


def test_the_taught_term_is_matched_whatever_its_case() -> None:
    named = "That rule is what the subject calls a Policy."
    shouted = cored(
        (("opening", "teaching", "term"), "POLICY"), (("opening", "teaching", "names"), named)
    )

    assert subject_map._core_fault(shouted) is None


def test_the_map_keeps_the_opening() -> None:
    joined = join_map(core(), rest())

    assert isinstance(joined, SubjectMap)
    for held in (joined, map_view(joined)):
        assert held.opening == core().opening
        assert held.breaks == core().breaks
        assert held.lines == core().lines
        assert [each.pick for each in held.ideas] == [each.pick for each in core().ideas]


def test_an_opening_scene_is_its_picture() -> None:
    picture = core().opening.picture

    scene = opening_scene(core())

    assert isinstance(scene, Scene)
    assert scene.id == "opening"
    assert scene.title == picture.heading
    assert scene.show == picture.show
    assert [step.show for step in scene.steps] == picture.steps
    assert len(scene.steps) == 3
    assert all(step.teach == "" and step.ask == "" for step in scene.steps)


def test_a_core_idea_named_as_the_opening_picture_is_refused() -> None:
    picture = opening_scene(core()).id

    def renamed(to: str) -> MapCore:
        return cored((("ideas", 7, "id"), to), (("ideas", 5, "needs"), ["clip", to]))

    found = subject_map._core_fault(renamed(picture))

    assert core().ideas[7].id == "trust" and core().ideas[5].needs == ["clip", "trust"]
    assert subject_map._core_fault(cored()) is None
    assert subject_map._core_fault(renamed("region")) is None
    assert found is not None
    assert found.startswith(MAP_ERROR) and found.endswith(".")
    assert f"an idea has the id {picture}, which is the opening picture's" in found


def test_the_core_prompt_carries_the_rules() -> None:
    said = " ".join(MAP_CORE_PROMPT.split())

    assert f"\n\n{REGISTER_PARAGRAPH}\n\n" in MAP_CORE_PROMPT
    assert MAP_CORE_PROMPT.endswith("\n\nPieces:\n" + PIECES)
    assert "never assume who will learn it" not in said
    assert "supposition" not in said.lower()


def test_the_core_prompt_asks_for_one_pass() -> None:
    said = " ".join(MAP_CORE_PROMPT.split())
    one_pass = (
        "One pass. Think only as far as these decisions need: the ideas, the situation that "
        "carries them, and how the first idea shows in the story. Then make the call. Do not "
        "write the fields out before the call, and do not go back over them rule by rule: the "
        "call is checked when it arrives, and one that is refused comes back with the reason."
    )
    order_ends = "The call still writes example first, since every later field is set in it."

    assert said.count(one_pass) == 1
    assert f"{order_ends} {one_pass} Room for the call." in said
    assert "One pass." not in MAP_REST_PROMPT
    assert "One pass." not in MAP_CHECK_PROMPT


def test_the_core_prompt_leaves_room_for_the_call() -> None:
    said = " ".join(MAP_CORE_PROMPT.split())
    room = (
        "Room for the call. Your thinking and the call come out of one length limit, and the call "
        "is long. A reply that is still thinking when the limit is near has no room left to write "
        "the call: the call is cut off part way and lost, and the whole of it is asked for again. "
        "So begin the call while most of the limit is still unspent, and settle the wording of "
        "each field as you write it there. Do not count characters in the opening's fields or the "
        "card lines: those limits are roomy, and text written at its natural length fits them."
    )
    one_pass_ends = "one that is refused comes back with the reason."

    assert said.count(room) == 1
    assert f"{one_pass_ends} {room} Register." in said
    assert "Room for the call." not in MAP_REST_PROMPT
    assert "Room for the call." not in MAP_CHECK_PROMPT


async def test_the_check_sees_the_whole_core() -> None:
    m = small()
    stream = review()

    await checked(stream)

    sent = stream.prompt.user_text.split("\n\nSecond part, one version:")[0]
    assert m.opening.pieces[0].tells in sent
    assert m.breaks.what in sent
    assert m.lines[0] in sent
    assert m.opening.teaching.plain in sent
    assert m.opening.why[0] in sent
    assert json.loads(sent.split("\nCore: ")[1]) == core().model_dump(by_alias=True)


def test_the_new_categories_fail_the_check() -> None:
    for category, field, item in [
        ("cannot_carry", "core", "title"),
        ("term_early", "opening", "Piece 1 Asks"),
        ("untold", "opening", "Piece 1 Asks"),
        ("bad_break", "opening", "Piece 1 Asks"),
    ]:
        found = review_fault(category) | {"field": field, "item": item}
        verdict = MapVerdict.model_validate({"faults": [found]})
        assert not verdict.passed(), category
        assert f"\n- {category}:" in MAP_CHECK_PROMPT
        assert f"{category}:" in ReviewFault.model_fields["category"].description
    taught = review_fault("wrong_point") | {"field": "opening", "item": "Teaching Plain"}
    assert ReviewFault.model_validate(taught).item == "Teaching Plain"
    for item in ("Teaching Plain", "Teaching Names", "Why 1"):
        assert item in MAP_CHECK_PROMPT
        assert item in ReviewFault.model_fields["item"].description


def test_the_core_tool_requires_the_new_fields() -> None:
    parameters = MAP_CORE_TOOLS[0]["function"]["parameters"]
    defs = parameters["$defs"]

    assert {"opening", "breaks", "lines"} <= set(parameters["required"])
    assert "pick" in defs["CoreIdea"]["required"]
    assert {"teaching", "right", "why"} <= set(defs["Opening"]["required"])
    assert set(defs["Opening"]["required"]) == set(defs["Opening"]["properties"])
    assert defs["Opening"]["properties"]["right"]["enum"] == [0, 1]
