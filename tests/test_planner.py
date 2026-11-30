import hashlib
import json
import re

import httpx2
import pytest
from openai import APIError

from tests.fakes import FakeStream, FakeWriter, core, small
from tests.test_lesson import TEACH, plan
from tutor.lesson import AskKind, Depth, Figure, LessonPlan, RouteEntry, Scene, Step
from tutor.motion.catalogue import CATALOGUE
from tutor.planner import (
    NAMES_REFUSED,
    POSITION_REFUSED,
    ROUTE_PROMPT,
    ROUTE_TOOL,
    ROUTE_TOOLS,
    SCENE_PROMPT,
    SCENE_TOOL,
    SCENE_TOOLS,
    TEACH_MISSING,
    Commit,
    SceneUpdate,
    ask_fault,
    key_step,
    mode_for,
    named_paths,
    planner_pieces,
    route_fault,
    route_minutes,
    scene_fault,
    show_fault,
    unknown_names,
    write_route,
    write_scene,
)
from tutor.probe import ProbeReport, ProbeResult
from tutor.prompt import Told
from tutor.reasoning import ToolFailure, TurnChunk
from tutor.record import IdeaRecord, LearnerRecord
from tutor.scorer import Background
from tutor.script import SCRIPT_PROMPT, script_prompt
from tutor.subject_map import MapCore, MapQuestion, main_chain, map_view

PIECES_RULE = (
    "The builder draws only the pieces listed under Pieces at the end, and nothing else. A show "
    "line that adds a piece names it by its name in that list, written as listed, such as "
    "number_line or curve_descent, and gives its numbers, as in stocks_and_flows: the tank starts "
    "at 84 of 120; inflow 9, outflow 6. A show line holds no code, no place on the board and no "
    "region; the builder lays the pieces out. A pattern is several pieces that arrive and move "
    "together; name one where the scene is what its line describes. A show line names a piece the "
    "list lacks in one way only: when nothing in the list suits a step, its show line begins "
    "needs:, names the missing piece, then says the picture in plain words, as in needs: a "
    "phase-portrait block; paths spiralling in to one point."
)


def offered(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith(("block ", "pattern "))]


def test_the_route_and_scene_calls_are_shown_blocks_and_patterns_only() -> None:
    pieces = planner_pieces(CATALOGUE)
    for prompt in (ROUTE_PROMPT, SCENE_PROMPT):
        assert prompt.endswith("\n\nPieces:\n" + pieces)
    lines = pieces.split("\n")
    assert all(line.startswith(("family ", "block ", "pattern ")) for line in lines)
    assert offered(CATALOGUE.index_lines()) and set(offered(CATALOGUE.index_lines())) <= set(lines)
    names = {re.split(r"[ :]", line)[1] for line in lines}
    assert "code" not in names and "custom" not in names


def test_the_pieces_follow_the_catalogue() -> None:
    drafts = CATALOGUE.with_drafts()
    lines = drafts.index_text().split("\n")
    assert any(line.startswith("motion ") for line in lines)
    expected = "\n".join(line for line in lines if not line.startswith("motion "))
    assert planner_pieces(drafts) == expected


def test_the_rule_replaces_the_plain_pieces_line() -> None:
    for prompt in (ROUTE_PROMPT, SCENE_PROMPT):
        flat = " ".join(prompt.split())
        assert PIECES_RULE in flat
        assert "stamp" not in flat and "Draw with plain pieces first" not in flat


def test_piece_names_are_not_source_positions() -> None:
    names = [re.split(r"[ :]", line)[1] for line in offered(CATALOGUE.index_lines())]
    assert named_paths([" ".join(names)]) == 0


def stepped(show: str) -> dict[str, object]:
    body = plan()
    body["scenes"][0]["steps"][0] = {"teach": TEACH, "show": show, "ask": ""}
    return body


def test_unknown_names_are_show_line_names_before_the_mark_in_first_seen_order() -> None:
    body = stepped("Add axes and wave_tank; needs: a spring_mass block")
    body["scenes"][0]["show"] = "A wave_tank beside a number_line, then a ripple_dish"
    body["scenes"][0]["title"] = "The heat_sink"
    body["scenes"][0]["steps"][1] = {"teach": "The heat_sink warms.", "show": "Axes", "ask": ""}
    body["scenes"][1]["steps"][0] = {"teach": TEACH, "show": "Axes", "ask": "The heat_sink?"}
    shown = "block number_line (number): a line"

    assert unknown_names(LessonPlan.model_validate(body), shown) == ["wave_tank", "ripple_dish"]


VIEW = map_view(small())
EXAMPLE_LINE = f"The running example: {VIEW.example}"
ERROR = "planner: error: "


def scene(idea: str, asks: dict[int, tuple[AskKind, str]], steps: int = 4) -> Scene:
    rows = []
    for n in range(1, steps + 1):
        kind, target = asks.get(n, (None, ""))
        rows.append(
            Step(
                teach=f"The idea grows by one more notch at step {n}.",
                show=f"One more bar, {n} in all",
                ask="What happens next?" if kind else "",
                kind=kind,
                idea=target,
                expects=["it grows"] if kind else [],
            )
        )
    return Scene(id=idea, title="One idea", show="Bars growing one by one", steps=rows)


GOOD = scene("ratio", {2: ("predict", "ratio"), 4: ("explain_back", "ratio")})


def checked(
    s: Scene,
    depth: Depth = "full",
    taught: tuple[str, ...] = (),
    first: bool = False,
    unsettled: bool = False,
    predicted: bool = True,
) -> str | None:
    return scene_fault(s, VIEW, depth, taught, first, unsettled, predicted)


def figured(values: tuple[float, ...]) -> MapCore:
    figures = [
        Figure(quantity=f"amount {value}", at="in the run", value=value, unit="")
        for value in values
    ]
    return core().model_copy(update={"figures": figures})


def shown(show: str, values: tuple[float, ...]) -> str | None:
    rows = [step.model_dump() for step in GOOD.steps]
    rows[1]["show"] = show
    plan = GOOD.model_copy(update={"steps": [Step(**row) for row in rows]})
    return scene_fault(plan, figured(values), "full", (), False, False, True)


NUMBERS_OF_GOOD = (1.0, 2.0, 3.0, 4.0)


def test_a_show_number_outside_the_figures_is_refused() -> None:
    found = shown("six hours sun 10, dark closet 1", (*NUMBERS_OF_GOOD, 6.0, 0.5))
    assert found is not None and found.startswith(ERROR)
    assert "a show line holds 10, which is no figure of the map" in found
    assert "amount 0.5 in the run: 0.5" in found
    assert shown("six hours sun 10, dark closet 1", (*NUMBERS_OF_GOOD, 6.0, 0.5, 10.0)) is None


def test_a_show_span_is_a_scale() -> None:
    found = shown("gauge with needle at 9 of 0 to 10", (*NUMBERS_OF_GOOD, 6.0))
    assert found is not None
    assert "a show line holds 9, which" in found
    assert shown("gauge with needle at 6 of 0 to 10", (*NUMBERS_OF_GOOD, 6.0)) is None


def test_the_whole_show_line_of_a_scene_is_checked() -> None:
    wide = GOOD.model_copy(update={"show": "Bars for 70 and 30"})
    found = scene_fault(wide, figured(NUMBERS_OF_GOOD), "full", (), False, False, True)
    assert found is not None and "a show line holds 30, 70," in found


def test_no_figures_means_no_show_check() -> None:
    assert show_fault(["six hours sun 10, dark closet 1"], []) is None
    assert shown("six hours sun 10, dark closet 1", ()) is None


def test_a_good_full_scene_passes() -> None:
    assert checked(GOOD) is None


def test_ask_count() -> None:
    one = scene("ratio", {4: ("explain_back", "ratio")})
    four = scene(
        "ratio",
        {
            1: ("check", "ratio"),
            2: ("predict", "ratio"),
            3: ("check", "ratio"),
            4: ("explain_back", "ratio"),
        },
    )

    assert checked(one) == ERROR + "the scene asks 1 question; it must ask 2 or 3"
    assert checked(four) == ERROR + "the scene asks 4 questions; it must ask 2 or 3"


def test_one_predict_on_the_scene_idea() -> None:
    none = scene("ratio", {2: ("check", "ratio"), 4: ("explain_back", "ratio")})
    two = scene(
        "ratio", {2: ("predict", "ratio"), 3: ("predict", "ratio"), 4: ("explain_back", "ratio")}
    )
    elsewhere = scene("ratio", {2: ("predict", "clip"), 4: ("explain_back", "ratio")})

    assert checked(none) == (
        ERROR + "the scene holds 0 predict asks; it must hold exactly one, on ratio"
    )
    assert checked(two) == (
        ERROR + "the scene holds 2 predict asks; it must hold exactly one, on ratio"
    )
    assert checked(elsewhere) == (
        ERROR + "the predict at step 2 targets clip; it must target the scene's idea, ratio"
    )


def test_the_last_step_explains_back() -> None:
    silent = scene("ratio", {2: ("predict", "ratio"), 3: ("check", "ratio")})
    checking = scene("ratio", {2: ("predict", "ratio"), 4: ("check", "ratio")})
    other = scene("ratio", {2: ("predict", "ratio"), 4: ("explain_back", "clip")})

    assert checked(silent) == (
        ERROR + "the last step, 4, asks nothing; it must ask explain_back on ratio"
    )
    assert checked(checking) == (
        ERROR + "the last step, 4, asks check on ratio; it must ask explain_back on ratio"
    )
    assert checked(other) == (
        ERROR + "the last step, 4, asks explain_back on clip; it must ask explain_back on ratio"
    )


def test_kind_and_ask_go_together() -> None:
    kindless = GOOD.model_copy(deep=True)
    kindless.steps[1].kind = None
    askless = GOOD.model_copy(deep=True)
    askless.steps[3].ask = ""

    assert checked(kindless) == ERROR + "step 2 asks without a kind"
    assert checked(askless) == ERROR + "step 4 has a kind but no ask"


def test_an_ask_needs_expects() -> None:
    bare = GOOD.model_copy(deep=True)
    bare.steps[1].expects = []

    assert checked(bare) == ERROR + "step 2 asks without expects"


def test_expects_only_on_asks() -> None:
    watched = GOOD.model_copy(deep=True)
    watched.steps[0].expects = ["e"]

    assert checked(watched) == ERROR + "step 1 has expects but no ask"


def test_ask_fault_checks_one_scene() -> None:
    kindless = GOOD.model_copy(deep=True)
    kindless.steps[1].kind = None
    bare = GOOD.model_copy(deep=True)
    bare.steps[1].expects = []

    assert ask_fault(GOOD) is None
    assert ask_fault(kindless) == ERROR + "step 2 asks without a kind"
    assert ask_fault(bare) == ERROR + "step 2 asks without expects"


def test_the_longest_ask_builds_its_question() -> None:
    longest = GOOD.model_copy(deep=True)
    step = longest.steps[1]
    step.ask = "a" * 300
    step.kind = "check"
    step.expects = ["e" * 200] * 3

    assert ask_fault(Scene.model_validate(longest.model_dump())) is None
    assert MapQuestion(text=step.ask, expects=step.expects).expects == step.expects


def test_expects_are_checked_for_positions() -> None:
    placed = GOOD.model_copy(deep=True)
    placed.steps[1].expects = ["it sits in tutor/session.py:12"]

    assert checked(placed) == POSITION_REFUSED


def test_a_check_targets_what_is_taught() -> None:
    trust = scene(
        "ratio", {2: ("predict", "ratio"), 3: ("check", "trust"), 4: ("explain_back", "ratio")}
    )

    assert checked(trust) == (
        ERROR + "the check at step 3 targets trust, which is neither ratio nor an idea "
        "already taught"
    )
    assert checked(trust, taught=("clip", "trust")) is None


def test_step_counts_by_depth() -> None:
    brief = scene("ratio", {2: ("predict", "ratio"), 4: ("explain_back", "ratio")})
    short = scene("ratio", {2: ("predict", "ratio"), 3: ("explain_back", "ratio")}, steps=3)
    clip = scene("clip", {2: ("predict", "clip"), 4: ("explain_back", "clip")})
    clip5 = scene("clip", {2: ("predict", "clip"), 5: ("explain_back", "clip")}, steps=5)

    assert checked(brief, "brief") == ERROR + "a brief scene has 3 steps; this one has 4"
    assert checked(short) == ERROR + "a full scene has 4 or 5 steps; this one has 3"
    assert checked(clip) == (
        ERROR + "clip is a threshold idea, so its full scene has 5 steps; this one has 4"
    )
    assert checked(clip5) is None


def test_scene_one_predicts_on_step_one() -> None:
    first = scene("ratio", {1: ("predict", "ratio"), 4: ("explain_back", "ratio")})

    assert checked(GOOD, first=True) == (
        ERROR + "scene one asks its predict at step 2; it must ask it at step 1"
    )
    assert checked(first, first=True) is None


def test_an_unsettled_idea_gets_a_check() -> None:
    bare = scene("ratio", {1: ("predict", "ratio"), 3: ("explain_back", "ratio")}, steps=3)
    held = scene(
        "ratio",
        {1: ("predict", "ratio"), 2: ("check", "ratio"), 3: ("explain_back", "ratio")},
        steps=3,
    )

    assert checked(bare, "brief", unsettled=True) == (
        ERROR + "ratio is unsettled, so the scene must hold a check on it"
    )
    assert checked(held, "brief", unsettled=True) is None
    full = [entry.model_copy() for entry in ROUTE]
    full[1].depth = "full"
    assert route(full) == (
        ERROR + "ratio is in the brief set, so the route must teach it brief, not full"
    )


def test_todays_checks_still_run() -> None:
    untaught = GOOD.model_copy(deep=True)
    untaught.steps[0].teach = " "
    placed = GOOD.model_copy(deep=True)
    placed.steps[0].teach = "It is set in tutor/session.py:12 for now."
    named = GOOD.model_copy(deep=True)
    named.steps[2].show = "Add foo_bar beside the bars"

    assert checked(untaught) == TEACH_MISSING
    assert checked(placed) == POSITION_REFUSED
    assert checked(named) == NAMES_REFUSED + "foo_bar"


def test_key_step_and_mode() -> None:
    chain = main_chain(VIEW)

    assert key_step(GOOD) == 2
    assert mode_for(chain, "policy") == "worked"
    assert mode_for(chain, "returns") == "worked"
    assert mode_for(chain, "advantage") == "open"


ROUTE = [
    RouteEntry(idea="clip", depth="full"),
    RouteEntry(idea="ratio", depth="brief"),
    RouteEntry(idea="baseline", depth="brief"),
    RouteEntry(idea="trust", depth="brief"),
    RouteEntry(idea="ppo", depth="full"),
    RouteEntry(idea="policy", depth="skip"),
    RouteEntry(idea="returns", depth="skip"),
    RouteEntry(idea="advantage", depth="skip"),
]
UNSETTLED = frozenset({"ratio"})


def route(entries: list[RouteEntry], unsettled: frozenset[str] = UNSETTLED) -> str | None:
    return route_fault(VIEW, entries, "clip", unsettled, None, None)


def changed(idea: str, depth: Depth) -> list[RouteEntry]:
    return [
        RouteEntry(idea=entry.idea, depth=depth) if entry.idea == idea else entry for entry in ROUTE
    ]


def test_a_good_commit_route_passes() -> None:
    assert route(ROUTE) is None
    assert route_minutes(ROUTE) == 15.5


def test_route_faults() -> None:
    by_idea = {entry.idea: entry for entry in ROUTE}
    cases = [
        (ROUTE[:-1], "the route lacks advantage; it must hold every idea of the map once"),
        ([*ROUTE, ROUTE[1]], "the route holds ratio more than once"),
        (
            [*ROUTE, RouteEntry(idea="entropy", depth="skip")],
            "the route holds entropy, which the map lacks",
        ),
        (
            [ROUTE[1], ROUTE[0], *ROUTE[2:]],
            "the route opens on ratio; it must open on the start, clip",
        ),
        (
            changed("clip", "brief"),
            "the start, clip, is outside the brief set, so the route must teach it full, not brief",
        ),
        (
            [by_idea[i] for i in ("clip", "trust", "ratio", "baseline", "ppo")] + ROUTE[5:],
            "the route teaches trust before its prerequisite ratio",
        ),
        (
            changed("ratio", "skip"),
            "ratio is in the brief set, so the route must teach it brief, not skip",
        ),
    ]
    for entries, fault in cases:
        assert route(entries) == ERROR + fault


def test_a_revision_keeps_the_taught_prefix() -> None:
    def revised(entries: list[RouteEntry]) -> str | None:
        return route_fault(VIEW, entries, "clip", (), ROUTE, "baseline")

    assert revised(changed("ratio", "skip")) == (
        ERROR + "the route changes the entry for ratio; keep every entry up to and including "
        "baseline as it is"
    )
    assert revised(changed("baseline", "skip")) == (
        ERROR + "the route changes the entry for baseline; keep every entry up to and including "
        "baseline as it is"
    )
    assert revised(changed("trust", "full")) is None


def test_a_revision_may_change_what_follows_the_idea() -> None:
    entries = changed("ratio", "full")

    assert route_fault(VIEW, entries, "clip", (), ROUTE, "clip") is None


def test_a_start_in_the_brief_set_is_brief() -> None:
    unsettled = UNSETTLED | {"clip"}

    assert route(changed("clip", "brief"), unsettled) is None
    assert route(ROUTE, unsettled) == (
        ERROR + "clip is in the brief set, so the route must teach it brief, not full"
    )


CALL = {"model": "muse", "effort": "high", "max_tokens": 16000, "timeout_s": 120.0}
UPSTREAM = APIError("upstream", httpx2.Request("POST", "https://reasoning.invalid"), body=None)
ROUTE_PROMPT_SHA = "e26ecedb17f62f327ee08a0c86d22288025a92fff6859b6e8490b6293a3ee742"
SCENE_PROMPT_SHA = "c7335fbc7ee70e794ce8ec11c7920b1ce61c5d6bf385694120f85229216eee5a"
REPORT = ProbeReport(
    results=[
        ProbeResult("advantage", "solid", True, True),
        ProbeResult("clip", "wrong", False, False),
    ],
    known=["policy", "returns"],
    unsettled=["ratio", "trust"],
    held=["ratio"],
)
READING = Background(goal="I want to fine-tune a chat model with PPO", built=True)
PROFILE = "Knows the advantage; has the clipped objective backwards."
ADOPTED = changed("ratio", "skip")
SCENE_ONE = scene("clip", {1: ("predict", "clip"), 5: ("explain_back", "clip")}, steps=5)
BASELINE = scene("baseline", {1: ("predict", "baseline"), 3: ("explain_back", "baseline")}, 3)
TRUST = scene(
    "trust", {1: ("predict", "trust"), 2: ("check", "trust"), 3: ("explain_back", "trust")}, 3
)


def draft(s: Scene) -> dict[str, object]:
    return s.model_dump(by_alias=True, exclude={"id"})


def entries(route: list[RouteEntry]) -> list[dict[str, object]]:
    return [entry.model_dump() for entry in route]


def tool_call(
    name: str, args: dict[str, object], raises: BaseException | None = None
) -> FakeStream:
    chunk = TurnChunk(kind="tool_call", text=json.dumps(args), tool_call_id="c", tool_name=name)
    return FakeStream([chunk], raises=raises)


def commit_args(route: list[RouteEntry] = ROUTE, scene_one: Scene = SCENE_ONE) -> dict:
    return {"profile": PROFILE, "route": entries(route), "scene": draft(scene_one)}


async def routed(
    stream: FakeStream,
    reading: Background | None = READING,
    fault: str | None = None,
    start: str = "clip",
    folder: bool = False,
    predicted: bool = True,
    m: MapCore | None = None,
    taught: str | None = None,
) -> tuple[Commit | ToolFailure, FakeWriter]:
    writer = FakeWriter([stream])
    given = core() if m is None else m
    done = await write_route(
        writer,
        "PPO",
        folder,
        given,
        REPORT,
        reading,
        start,
        "open",
        fault,
        predicted,
        taught,
        **CALL,
    )
    return done, writer


async def scened(
    stream: FakeStream,
    idea: str = "trust",
    so_far: tuple[Scene, ...] = (SCENE_ONE, BASELINE),
    record: LearnerRecord | None = None,
    fault: str | None = None,
    shown: tuple[str, ...] = (),
) -> tuple[SceneUpdate | ToolFailure, FakeWriter]:
    writer = FakeWriter([stream])
    plan = LessonPlan(profile=PROFILE, scenes=list(so_far))
    done = await write_scene(
        writer,
        "PPO",
        False,
        VIEW,
        ADOPTED,
        "open",
        plan,
        record or LearnerRecord(),
        REPORT,
        idea,
        fault,
        shown=list(shown),
        **CALL,
    )
    return done, writer


def transferred(text: str) -> list[str]:
    asked = [question.text for entry in small().transfer for question in entry.questions]
    return [question for question in asked if question in text]


@pytest.mark.parametrize("prompt", [ROUTE_PROMPT, SCENE_PROMPT])
def test_show_lines_hold_the_title_unit_and_stacked_scale_rules(prompt: str) -> None:
    flat = " ".join(prompt.split())
    assert "A chart's title names what every part of the chart shows" in flat
    assert "The parts of one picture share one unit" in flat
    assert "A scale stacked under a chart shares the chart's scale" in flat


def test_the_route_and_scene_prompts_are_the_drafts() -> None:
    assert hashlib.sha256(ROUTE_PROMPT.encode()).hexdigest() == ROUTE_PROMPT_SHA
    assert hashlib.sha256(SCENE_PROMPT.encode()).hexdigest() == SCENE_PROMPT_SHA


def test_the_route_and_scene_tools_are_the_measured_ones() -> None:
    def sha(tools: list[dict]) -> str:
        parameters = json.dumps(tools[0]["function"]["parameters"], sort_keys=True)
        return hashlib.sha256(parameters.encode()).hexdigest()

    assert ROUTE_TOOLS[0]["function"]["name"] == ROUTE_TOOL == "write_route"
    assert SCENE_TOOLS[0]["function"]["name"] == SCENE_TOOL == "write_scene"
    assert sha(ROUTE_TOOLS) == "158bbe900decc432b3e7a502624e1326a77938677086df58cca309b05a858b34"
    assert sha(SCENE_TOOLS) == "eddff82a39da00205abea68ed0c2cc97afd696f911251e9115b6507dcd6ea305"


async def test_write_route_returns_a_commit() -> None:
    done, writer = await routed(tool_call(ROUTE_TOOL, commit_args()))

    assert done == Commit(PROFILE, ROUTE, SCENE_ONE)
    assert done.scene.id == "clip"
    (prompt,) = writer.prompts
    assert prompt.system == ROUTE_PROMPT
    assert writer.calls[0]["tools"] == ROUTE_TOOLS


async def test_the_route_is_told_what_the_story_taught() -> None:
    _, told = await routed(
        tool_call(ROUTE_TOOL, commit_args()), start="returns", predicted=False, taught="policy"
    )
    _, plain = await routed(tool_call(ROUTE_TOOL, commit_args()), start="returns", predicted=False)

    lines = told.prompts[0].user_text.splitlines()
    assert "Taught in the opening story: policy" in lines
    assert lines.index("Taught in the opening story: policy") == len(lines) - 1
    assert "Taught in the opening story" not in plain.prompts[0].user_text
    flat = " ".join(ROUTE_PROMPT.split())
    assert "the tutor has already told the running example in pieces" in flat
    assert "has taught and named that idea: mark it skip" in flat
    assert "neither tell the example over again nor teach that idea again" in flat
    assert "a later step, step 2 or after, carries the map's predict question" in flat
    untold = "when the input names no idea taught in the opening story, scene one first teaches"
    assert untold in flat
    assert "not yet asked, scene one first teaches the running example" not in flat


async def test_the_route_prompt() -> None:
    _, read = await routed(tool_call(ROUTE_TOOL, commit_args()))
    _, unread = await routed(tool_call(ROUTE_TOOL, commit_args()), reading=None, folder=True)
    _, top = await routed(tool_call(ROUTE_TOOL, commit_args()), start="ppo")

    text = read.prompts[0].user_text
    assert text.split("\n") == [
        "Subject: PPO",
        EXAMPLE_LINE,
        f"Map: {core().model_dump_json(by_alias=True)}",
        "Probe results:",
        "- advantage: solid (confirmed)",
        "- clip: wrong (label)",
        "Known from the probe: policy, returns",
        "Learner's goal: I want to fine-tune a chat model with PPO",
        "Has built or used related things: yes",
        "Start: clip",
        "Mode: open",
        "Brief ideas: trust",
        "Held ideas: ratio",
        f"Prediction already asked on clip: {VIEW.idea('clip').predict.text}",
    ]
    assert transferred(text) == []
    lines = unread.prompts[0].user_text.split("\n")
    assert lines[1] == (
        "A folder of source code is attached; the tutor can search it while teaching."
    )
    assert "Learner's goal: not read yet" in lines
    assert "Has built or used related things: not read yet" in lines
    assert "Brief ideas: trust, ppo" in top.prompts[0].user_text.split("\n")


async def test_the_route_input_is_the_map_core() -> None:
    _, cored = await routed(tool_call(ROUTE_TOOL, commit_args()))
    _, viewed = await routed(tool_call(ROUTE_TOOL, commit_args()), m=VIEW)

    for writer in (cored, viewed):
        (line,) = [s for s in writer.prompts[0].user_text.split("\n") if s.startswith("Map: ")]
        assert line == f"Map: {core().model_dump_json(by_alias=True)}"
        assert not [key for key in ('"pairs"', '"recall"', '"catch_up"') if key in line]
        assert [idea.id for idea in core().ideas] == [
            idea["id"] for idea in json.loads(line.removeprefix("Map: "))["ideas"]
        ]


async def test_the_break_reaches_its_scene() -> None:
    line = f"Where the example stops matching the subject: {VIEW.breaks.what}"
    returns = scene("returns", {1: ("predict", "returns"), 3: ("explain_back", "returns")}, 3)
    assert VIEW.breaks.idea == "returns"

    _, on_it = await scened(tool_call(SCENE_TOOL, {"scene": draft(returns)}), idea="returns")
    _, off_it = await scened(tool_call(SCENE_TOOL, {"scene": draft(TRUST)}))
    _, started = await routed(
        tool_call(ROUTE_TOOL, commit_args()), start="returns", predicted=False, taught="policy"
    )
    _, elsewhere = await routed(tool_call(ROUTE_TOOL, commit_args()))

    assert on_it.prompts[0].user_text.split("\n")[-1] == line
    assert "Where the example stops matching the subject" not in off_it.prompts[0].user_text
    assert line in started.prompts[0].user_text.split("\n")
    assert "Where the example stops matching the subject" not in elsewhere.prompts[0].user_text
    given = "When the input says where the example stops matching the subject, one teach line of"
    said = "says in plain words where the example stops matching the subject"
    assert f"{given} the scene {said}." in " ".join(SCENE_PROMPT.split())
    assert f"{given} scene one {said}." in " ".join(ROUTE_PROMPT.split())


def test_the_route_prompt_names_no_pairs() -> None:
    assert "pair" not in ROUTE_PROMPT.split("\n\nPieces:\n")[0]
    assert "pairs" not in ROUTE_PROMPT
    assert "the map's pairs" in SCENE_PROMPT


async def test_a_refused_route_is_a_refusal() -> None:
    opening = [ROUTE[1], ROUTE[0], *ROUTE[2:]]
    late = scene("clip", {2: ("predict", "clip"), 5: ("explain_back", "clip")}, steps=5)

    refused, writer = await routed(tool_call(ROUTE_TOOL, commit_args(opening)))
    unfit, _ = await routed(tool_call(ROUTE_TOOL, {**commit_args(), "mode": "open"}))
    unchecked, _ = await routed(tool_call(ROUTE_TOOL, commit_args(scene_one=late)))
    failed, failing = await routed(tool_call(ROUTE_TOOL, commit_args(), raises=UPSTREAM))

    assert isinstance(refused, ToolFailure) and refused.code == "refused"
    assert refused.detail.startswith(ERROR) and "clip" in refused.detail
    assert len(writer.prompts) == 1
    assert unfit.code == "refused"
    assert unfit.detail.startswith(f"{ERROR}the route does not fit {ROUTE_TOOL}: ")
    assert unchecked == ToolFailure(
        "refused", ERROR + "scene one asks its predict at step 2; it must ask it at step 1"
    )
    assert isinstance(failed, ToolFailure) and failed.code == "call"
    assert len(failing.prompts) == 1


async def test_the_fault_is_fed_back() -> None:
    _, route_fed = await routed(tool_call(ROUTE_TOOL, commit_args()), fault="x")
    _, route_plain = await routed(tool_call(ROUTE_TOOL, commit_args()))
    _, scene_fed = await scened(tool_call(SCENE_TOOL, {"scene": draft(TRUST)}), fault="x")
    _, scene_plain = await scened(tool_call(SCENE_TOOL, {"scene": draft(TRUST)}))

    assert route_fed.prompts[0].user_text.endswith(
        "\nYour previous call was rejected: x. Call write_route again with the whole route and "
        "scene."
    )
    assert scene_fed.prompts[0].user_text.endswith(
        "\nYour previous call was rejected: x. Call write_scene again with the whole scene."
    )
    assert "rejected" not in route_plain.prompts[0].user_text
    assert "rejected" not in scene_plain.prompts[0].user_text


async def test_write_scene_returns_an_update() -> None:
    tail = [RouteEntry(idea="ppo", depth="brief") if e.idea == "ppo" else e for e in ADOPTED]
    unchecked = scene("trust", {1: ("predict", "trust"), 3: ("explain_back", "trust")}, 3)

    done, writer = await scened(tool_call(SCENE_TOOL, {"scene": draft(TRUST)}))
    revised, _ = await scened(
        tool_call(SCENE_TOOL, {"scene": draft(TRUST), "route": entries(tail), "mode": "worked"})
    )
    unsettled, _ = await scened(tool_call(SCENE_TOOL, {"scene": draft(unchecked)}))

    assert done == SceneUpdate(TRUST, None, None)
    assert done.scene.id == "trust"
    (prompt,) = writer.prompts
    assert prompt.system == SCENE_PROMPT
    assert writer.calls[0]["tools"] == SCENE_TOOLS
    assert revised == SceneUpdate(TRUST, tail, "worked")
    assert unsettled == ToolFailure(
        "refused", ERROR + "trust is unsettled, so the scene must hold a check on it"
    )


async def test_a_scene_revision_may_not_touch_the_taught() -> None:
    async def revised(idea: str, depth: Depth) -> SceneUpdate | ToolFailure:
        route = [RouteEntry(idea=idea, depth=depth) if e.idea == idea else e for e in ADOPTED]
        done, _ = await scened(
            tool_call(SCENE_TOOL, {"scene": draft(TRUST), "route": entries(route)})
        )
        return done

    clip = await revised("clip", "brief")
    trust = await revised("trust", "full")
    baseline = await revised("baseline", "full")

    assert isinstance(clip, ToolFailure) and clip.code == "refused" and "clip" in clip.detail
    assert isinstance(trust, ToolFailure) and trust.code == "refused" and "trust" in trust.detail
    assert baseline == ToolFailure(
        "refused",
        ERROR + "the route changes the entry for baseline; keep every entry up to and including "
        "trust as it is",
    )


async def test_the_scene_prompt() -> None:
    record = LearnerRecord({"clip": IdeaRecord(status="partial", misconceptions=[0])})

    _, trust = await scened(tool_call(SCENE_TOOL, {"scene": draft(TRUST)}), record=record)
    _, baseline = await scened(
        tool_call(SCENE_TOOL, {"scene": draft(BASELINE)}), idea="baseline", so_far=(SCENE_ONE,)
    )

    text = trust.prompts[0].user_text
    so_far = (SCENE_ONE, BASELINE)
    assert text.split("\n") == [
        "Subject: PPO",
        EXAMPLE_LINE,
        f"Map: {VIEW.model_dump_json(by_alias=True)}",
        f"Route: {json.dumps(entries(ADOPTED))}",
        "Mode: open",
        f"Scenes so far: {json.dumps([s.model_dump(by_alias=True) for s in so_far])}",
        "Learner record:",
        *record.text(VIEW).split("\n"),
        "Pieces already shown this lesson: none",
        "Next idea: trust (depth brief; threshold no; unsettled yes)",
    ]
    assert transferred(text) == []
    lines = baseline.prompts[0].user_text.split("\n")
    assert "Learner record:" in lines and "Last answers: none." in lines
    assert lines[-1] == "Next idea: baseline (depth brief; threshold no; unsettled no)"


def test_no_prompt_prefers_bars() -> None:
    for prompt in (ROUTE_PROMPT, SCENE_PROMPT):
        assert "Prefer plain pieces" not in prompt
    assert "already shown" in SCENE_PROMPT


async def test_the_scene_input_lists_the_shown_pieces() -> None:
    _, seen = await scened(tool_call(SCENE_TOOL, {"scene": draft(TRUST)}), shown=("table", "bars"))
    _, fresh = await scened(tool_call(SCENE_TOOL, {"scene": draft(TRUST)}))

    assert "Pieces already shown this lesson: table, bars" in seen.prompts[0].user_text.split("\n")
    assert "Pieces already shown this lesson: none" in fresh.prompts[0].user_text.split("\n")


def test_route_and_scene_prompts_drop_cases_and_counts() -> None:
    gone = (
        "the numbers and the case",
        "say which case",
        "two-sentence",
        "so the total grows when",
        "Each scene stands alone",
    )
    for prompt in (ROUTE_PROMPT, SCENE_PROMPT):
        flat = " ".join(prompt.split())
        assert [phrase for phrase in gone if phrase in flat] == []
        assert "running example" in flat
    assert "two to four spoken sentences" not in " ".join(SCRIPT_PROMPT.split())
    plan = LessonPlan(profile=PROFILE, scenes=[SCENE_ONE])
    lines = script_prompt(
        "PPO", "", VIEW.example, plan, 1, None, told=Told(), answers=[]
    ).user_text.split("\n")
    assert EXAMPLE_LINE in lines


async def test_a_lost_stop_moves_the_prediction_off_step_one() -> None:
    late = scene("clip", {2: ("predict", "clip"), 5: ("explain_back", "clip")}, steps=5)

    assert checked(SCENE_ONE, first=True, predicted=False) == (
        ERROR + "scene one asks its predict at step 1; the prediction is not yet asked, so it "
        "must ask it at step 2 or later"
    )
    assert checked(late, first=True, predicted=False) is None
    assert checked(late, first=True) == (
        ERROR + "scene one asks its predict at step 2; it must ask it at step 1"
    )
    assert checked(SCENE_ONE, first=True) is None

    unasked, writer = await routed(
        tool_call(ROUTE_TOOL, commit_args(scene_one=late)), predicted=False
    )
    early, _ = await routed(tool_call(ROUTE_TOOL, commit_args()), predicted=False)
    _, asked = await routed(tool_call(ROUTE_TOOL, commit_args()))

    assert unasked == Commit(PROFILE, ROUTE, late)
    assert isinstance(early, ToolFailure) and "not yet asked" in early.detail
    lines = writer.prompts[0].user_text.split("\n")
    assert f"Prediction not yet asked on clip: {VIEW.idea('clip').predict.text}" in lines
    assert not any(line.startswith("Prediction already asked") for line in lines)
    assert f"Prediction already asked on clip: {VIEW.idea('clip').predict.text}" in (
        asked.prompts[0].user_text.split("\n")
    )
