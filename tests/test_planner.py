import asyncio
import json
import logging
import re

import pytest

from tests.test_lesson import TEACH, plan
from tests.test_session import FakeReasoning, visual_call
from tutor.lesson import LessonPlan
from tutor.motion.catalogue import CATALOGUE
from tutor.planner import (
    EMPTY_REPLY,
    NAMES_REFUSED,
    NO_TOOL_CALL,
    PLAN_TOOL,
    PLAN_TOOLS,
    PLANNER_PROMPT,
    POSITION_REFUSED,
    RERUN,
    TEACH_MISSING,
    named_paths,
    plan_prompt,
    planner_pieces,
    run_planner,
    unknown_names,
)
from tutor.prompt import Message
from tutor.reasoning import TurnChunk

PLAN = plan()
PLAN_ARGUMENTS = LessonPlan.model_validate(PLAN).model_dump_json(by_alias=True)
STARTING = "I know policy gradients and the advantage; I have not read the PPO paper"
TRANSCRIPT = [
    Message(role="user", content="teach me ppo"),
    Message(role="assistant", content="Where would the ratio sit after one bad step?"),
    Message(role="user", content="above one I think"),
]


def call(arguments: str, name: str = PLAN_TOOL) -> TurnChunk:
    return visual_call(name, arguments, "call-p")


def test_the_tool_schema_is_the_plan_and_nothing_else() -> None:
    (tool,) = PLAN_TOOLS
    json.dumps(PLAN_TOOLS)
    assert tool["type"] == "function"
    function = tool["function"]
    assert function["name"] == PLAN_TOOL
    parameters = function["parameters"]
    assert parameters["additionalProperties"] is False
    assert set(parameters["properties"]) == {"profile", "scenes"}
    assert parameters["required"] == ["profile", "scenes"]
    assert parameters["properties"]["scenes"]["minItems"] == 1
    assert parameters["properties"]["scenes"]["maxItems"] == 12
    scene = parameters["$defs"]["Scene"]
    assert scene["additionalProperties"] is False
    assert set(scene["properties"]) == {"id", "heading", "show", "steps"}
    assert scene["required"] == ["id", "heading", "show", "steps"]
    assert scene["properties"]["steps"]["minItems"] == 3
    assert scene["properties"]["steps"]["maxItems"] == 5
    step = parameters["$defs"]["Step"]
    assert set(step["properties"]) == {"teach", "show", "ask", "kind", "idea", "expects"}
    assert step["required"] == ["teach", "show"]
    assert "title" not in parameters and "title" not in scene and "title" not in step
    assert '"title":' not in json.dumps(PLAN_TOOLS)
    assert "scenes" in function["description"] and "steps" in function["description"]


def test_every_field_of_the_tool_schema_carries_its_description() -> None:
    (tool,) = PLAN_TOOLS
    parameters = tool["function"]["parameters"]
    for group in (parameters, parameters["$defs"]["Scene"], parameters["$defs"]["Step"]):
        for name, field in group["properties"].items():
            assert field["description"], name
    heading = parameters["$defs"]["Scene"]["properties"]["heading"]
    assert heading["description"] == "Required. The scene's title, under eight words."


def test_the_teach_line_has_its_description() -> None:
    (tool,) = PLAN_TOOLS
    teach = tool["function"]["parameters"]["$defs"]["Step"]["properties"]["teach"]
    assert teach["description"] == (
        "Required on every step. One or two sentences of what the voice teaches while this "
        "step is drawn: the idea, why it holds or what follows, said about the subject and "
        "never about the picture."
    )


def test_the_connect_prompt_carries_the_form_and_no_history() -> None:
    prompt = plan_prompt("PPO", STARTING, False, None, [], [])
    assert prompt.system == PLANNER_PROMPT
    assert prompt.history == [] and prompt.tool_context == [] and prompt.tool_exchange == []
    assert prompt.user_text == f"Subject: PPO\nStarting from: {STARTING}"
    assert prompt.system.isascii()
    assert "phase" not in prompt.system.lower().replace("needs: a phase-portrait block", "")
    assert "A label is at most five words." in prompt.system
    for word in ("profile", "three to five", "ask", "misconception", "numbers", "file path"):
        assert word in prompt.system, word
    folder = plan_prompt("a client", "", True, None, [], [])
    assert folder.user_text == (
        "Subject: a client\n"
        "A folder of source code is attached; the tutor can search it while teaching."
    )


def test_the_rerun_prompt_carries_the_transcript_the_plan_and_the_protected_ids() -> None:
    current = LessonPlan.model_validate(PLAN)
    prompt = plan_prompt("PPO", STARTING, False, current, ["scene-1"], TRANSCRIPT)
    assert prompt.system == PLANNER_PROMPT + RERUN
    assert prompt.history == TRANSCRIPT
    assert prompt.user_text == (
        f"Subject: PPO\nStarting from: {STARTING}\nProtected: scene-1\n"
        f"Current plan: {current.model_dump_json(by_alias=True)}"
    )
    assert '"heading":"Scene 1"' in prompt.user_text and '"title":' not in prompt.user_text
    none = plan_prompt("PPO", STARTING, False, current, [], TRANSCRIPT)
    assert "Protected: none\n" in none.user_text
    assert "exactly as they are" in RERUN and "never insert" in RERUN


ANSWER_RULE = (
    "A scene's title, and every step before the step that carries a question, never states, "
    "teaches or draws that question's answer."
)


def test_the_prompt_puts_explaining_in_teach() -> None:
    system = " ".join(plan_prompt("PPO", STARTING, False, None, [], []).system.split())
    assert "Explaining is the voice's job and goes in teach" in system
    assert "Explaining is the voice's job, so" not in system


def test_connect_prompt_keeps_answers_out_of_titles_and_earlier_steps() -> None:
    system = " ".join(plan_prompt("PPO", STARTING, False, None, [], []).system.split())
    assert ANSWER_RULE in system


def test_rerun_prompt_keeps_answers_out_of_titles_and_earlier_steps() -> None:
    current = LessonPlan.model_validate(PLAN)
    system = plan_prompt("PPO", STARTING, False, current, ["scene-1"], TRANSCRIPT).system
    assert ANSWER_RULE in " ".join(system.split())


def test_rerun_prompt_names_what_protects_a_scene() -> None:
    current = LessonPlan.model_validate(PLAN)
    system = plan_prompt("PPO", STARTING, False, current, ["scene-1"], TRANSCRIPT).system
    flat = " ".join(system.split())
    for cause in (
        "drawn or being drawn",
        "narration written or being written",
        "being shown to the learner",
        "come before such a scene",
    ):
        assert cause in flat, cause
    assert "voice reply" not in flat and "exposed" not in flat


PIECES_RULE = (
    "The builder draws only the pieces listed under Pieces at the end, and nothing else. A show "
    "line that adds a piece names it by its name in that list, written as listed, such as "
    "number_line or curve_descent, and gives its numbers, as in stocks_and_flows: the tank starts "
    "at 84 of 120; inflow 9, outflow 6. A show line holds no code, no place on the board and no "
    "region; the builder lays the pieces out. A pattern is several pieces that arrive and move "
    "together; name one where the scene is what its line describes. Prefer plain pieces: axes, "
    "plot, point, vector, bars, box, label and math. A show line names a piece the list lacks in "
    "one way only: when nothing in the list suits a step, its show line begins needs:, names the "
    "missing piece, then says the picture in plain words, as in needs: a phase-portrait block; "
    "paths spiralling in to one point."
)


def offered(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith(("block ", "pattern "))]


def test_the_planner_is_shown_blocks_and_patterns_only() -> None:
    pieces = planner_pieces(CATALOGUE)
    assert PLANNER_PROMPT.endswith("\n\nPieces:\n" + pieces)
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
    flat = " ".join(PLANNER_PROMPT.split())
    assert PIECES_RULE in flat
    assert "stamp" not in flat and "Draw with plain pieces first" not in flat


def test_piece_names_are_not_source_positions() -> None:
    names = [re.split(r"[ :]", line)[1] for line in offered(CATALOGUE.index_lines())]
    assert named_paths([" ".join(names)]) == 0


def stepped(show: str) -> dict[str, object]:
    body = plan()
    body["scenes"][0]["steps"][0] = {"teach": TEACH, "show": show, "ask": ""}
    return body


async def test_a_show_line_naming_an_unlisted_piece_is_refused_without_its_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    unlisted = stepped("Add spring_mass on a beam")
    listed = stepped("Add number_line from 0 to 10")
    log: list[tuple[str, object]] = []
    refusing = FakeReasoning(log, [], asyncio.Event(), plans=[[call(json.dumps(unlisted))]])
    keeping = FakeReasoning(log, [], asyncio.Event(), plans=[[call(json.dumps(listed))]])
    prompt = plan_prompt("springs", "", False, None, [], [])
    with caplog.at_level(logging.INFO, logger="tutor.planner"):
        refused = await run_planner(refusing, prompt, 8000, "high")
        kept = await run_planner(keeping, prompt, 8000, "high")

    assert refused == NAMES_REFUSED + "spring_mass"
    assert kept == LessonPlan.model_validate(listed)
    assert "planner.names count=1" in caplog.messages
    assert not any("spring" in m or "beam" in m for m in caplog.messages)


def test_unknown_names_are_show_line_names_before_the_mark_in_first_seen_order() -> None:
    body = stepped("Add axes and wave_tank; needs: a spring_mass block")
    body["scenes"][0]["show"] = "A wave_tank beside a number_line, then a ripple_dish"
    body["scenes"][0]["title"] = "The heat_sink"
    body["scenes"][0]["steps"][1] = {"teach": "The heat_sink warms.", "show": "Axes", "ask": ""}
    body["scenes"][1]["steps"][0] = {"teach": TEACH, "show": "Axes", "ask": "The heat_sink?"}
    shown = "block number_line (number): a line"

    assert unknown_names(LessonPlan.model_validate(body), shown) == ["wave_tank", "ripple_dish"]


async def test_a_needs_mark_passes_the_name_check() -> None:
    marked = stepped("needs: a spring_mass block; a mass bobbing on a spring")
    log: list[tuple[str, object]] = []
    reasoning = FakeReasoning(log, [], asyncio.Event(), plans=[[call(json.dumps(marked))]])
    prompt = plan_prompt("springs", "", False, None, [], [])

    assert await run_planner(reasoning, prompt, 8000, "high") == LessonPlan.model_validate(marked)


async def test_a_tool_call_becomes_a_plan_and_is_logged_without_its_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    reasoning = FakeReasoning(log, [], asyncio.Event(), plans=[[call(PLAN_ARGUMENTS)]])
    prompt = plan_prompt("PPO", STARTING, False, None, [], [])
    with caplog.at_level(logging.INFO, logger="tutor.planner"):
        result = await run_planner(reasoning, prompt, 8000, "high", model="plan-1")

    assert result == LessonPlan.model_validate(PLAN)
    assert reasoning.plan_tools == [PLAN_TOOLS]
    assert reasoning.plan_tool_choices == ["auto"]
    assert reasoning.plan_max_tokens == [8000]
    assert reasoning.plan_efforts == ["high"]
    assert reasoning.plan_models == ["plan-1"]
    (line,) = [m for m in caplog.messages if m.startswith("planner.call")]
    assert re.fullmatch(r"planner\.call ms=\d+ finish=\S+ scenes=2 steps=6", line)
    assert "Knows policy" not in " ".join(caplog.messages)


async def test_prose_without_a_tool_call_is_the_no_tool_string(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    reasoning = FakeReasoning(
        log, [], asyncio.Event(), plans=[[TurnChunk(kind="spoken", text="here is a plan")]]
    )
    prompt = plan_prompt("PPO", STARTING, False, None, [], [])
    with caplog.at_level(logging.INFO, logger="tutor.planner"):
        result = await run_planner(reasoning, prompt, 8000, "high")

    assert result == NO_TOOL_CALL
    assert "planner.prose chars=14" in caplog.messages


async def test_a_stream_with_neither_prose_nor_a_call_is_empty_and_one_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    reasoning = FakeReasoning(log, [], asyncio.Event(), plans=[[]], plan_finish="length")
    prompt = plan_prompt("PPO", STARTING, False, None, [], [])
    with caplog.at_level(logging.INFO, logger="tutor.planner"):
        result = await run_planner(reasoning, prompt, 8000, "high")

    assert result == EMPTY_REPLY
    assert [m for m in caplog.messages if m.startswith("planner.")] == [
        "planner.empty finish=length"
    ]


async def test_an_unexpected_tool_and_a_truncated_stream_are_error_strings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    prompt = plan_prompt("PPO", STARTING, False, None, [], [])
    other = FakeReasoning(log, [], asyncio.Event(), plans=[[call(PLAN_ARGUMENTS, "write_scene")]])
    cut = FakeReasoning(
        log, [], asyncio.Event(), plans=[[call(PLAN_ARGUMENTS[:40])]], plan_finish="length"
    )
    with caplog.at_level(logging.INFO, logger="tutor.planner"):
        unexpected = await run_planner(other, prompt, 8000, "high")
        truncated = await run_planner(cut, prompt, 8000, "high")

    assert unexpected == "planner: error: unexpected tool write_scene"
    assert truncated == "planner: error: truncated at 8000 tokens"
    assert f"planner.unexpected_tool chars={len(PLAN_ARGUMENTS)}" in caplog.messages
    assert "planner.truncated chars=40" in caplog.messages


async def test_bad_arguments_are_error_strings_that_carry_no_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    prompt = plan_prompt("PPO", STARTING, False, None, [], [])
    broken = FakeReasoning(log, [], asyncio.Event(), plans=[[call("{not json")]])
    invalid = FakeReasoning(
        log, [], asyncio.Event(), plans=[[call(json.dumps({"profile": "p", "scenes": []}))]]
    )
    with caplog.at_level(logging.INFO, logger="tutor.planner"):
        not_json = await run_planner(broken, prompt, 8000, "high")
        rejected = await run_planner(invalid, prompt, 8000, "high")

    assert not_json == "planner: error: arguments are not valid JSON"
    assert rejected.startswith("planner: error: scenes:")
    assert "planner.tool_arguments chars=9" in caplog.messages
    assert "planner.invalid errors=1" in caplog.messages
    assert "not json" not in " ".join(caplog.messages)


async def test_a_plan_that_names_a_source_path_is_refused_without_its_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    named = plan()
    named["scenes"][0]["steps"][0] = {
        "teach": TEACH,
        "show": "The second argument to acquire in src/pool.py",
        "ask": "",
    }
    numbered = plan()
    numbered["scenes"][0]["steps"][0] = {
        "teach": TEACH,
        "show": "The number line from 0 to 1",
        "ask": "",
    }
    log: list[tuple[str, object]] = []
    refusing = FakeReasoning(log, [], asyncio.Event(), plans=[[call(json.dumps(named))]])
    keeping = FakeReasoning(log, [], asyncio.Event(), plans=[[call(json.dumps(numbered))]])
    prompt = plan_prompt("a client", "", True, None, [], [])
    with caplog.at_level(logging.INFO, logger="tutor.planner"):
        refused = await run_planner(refusing, prompt, 8000, "high")
        kept = await run_planner(keeping, prompt, 8000, "high")

    assert refused == POSITION_REFUSED
    assert kept == LessonPlan.model_validate(numbered)
    assert "planner.positions count=1" in caplog.messages
    assert not any("pool" in m or "number line" in m for m in caplog.messages)


async def test_a_decimal_ratio_in_a_step_is_not_refused(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ratio = plan()
    ratio["scenes"][0]["steps"][0] = {
        "teach": TEACH,
        "show": "The ratio r = 0.6/0.4 = 1.5 on one sample",
        "ask": "",
    }
    log: list[tuple[str, object]] = []
    reasoning = FakeReasoning(log, [], asyncio.Event(), plans=[[call(json.dumps(ratio))]])
    prompt = plan_prompt("PPO", STARTING, False, None, [], [])
    with caplog.at_level(logging.INFO, logger="tutor.planner"):
        result = await run_planner(reasoning, prompt, 8000, "high")

    assert result == LessonPlan.model_validate(ratio)
    assert not any(m.startswith("planner.positions") for m in caplog.messages)


async def test_a_plan_with_a_blank_teach_line_is_refused_without_its_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    blank = plan()
    blank["scenes"][1]["steps"][0] = {"teach": "  ", "show": "The clip band alone", "ask": ""}
    log: list[tuple[str, object]] = []
    reasoning = FakeReasoning(log, [], asyncio.Event(), plans=[[call(json.dumps(blank))]])
    prompt = plan_prompt("PPO", STARTING, False, None, [], [])
    with caplog.at_level(logging.INFO, logger="tutor.planner"):
        result = await run_planner(reasoning, prompt, 8000, "high")

    assert result == TEACH_MISSING
    assert "planner.teach_missing count=1" in caplog.messages
    logged = " ".join(caplog.messages)
    for text in ("Knows policy", "clip band", "ratio axis", "how much more likely"):
        assert text not in logged, text


async def test_a_teach_line_naming_a_source_path_is_refused(
    caplog: pytest.LogCaptureFixture,
) -> None:
    named = plan()
    named["scenes"][0]["steps"][0] = {
        "teach": "It is set in src/pool.py line 12.",
        "show": "The pool size as one bar",
        "ask": "",
    }
    log: list[tuple[str, object]] = []
    reasoning = FakeReasoning(log, [], asyncio.Event(), plans=[[call(json.dumps(named))]])
    prompt = plan_prompt("a client", "", True, None, [], [])
    with caplog.at_level(logging.INFO, logger="tutor.planner"):
        result = await run_planner(reasoning, prompt, 8000, "high")

    assert result == POSITION_REFUSED
    assert not any("pool" in m for m in caplog.messages)
