import hashlib
import os
import re
import threading
from pathlib import Path

import pytest

from tests.motion_fakes import CARDS, DESCENT, canned_look, report
from tutor.lesson import Scene, Step
from tutor.motion import builder
from tutor.motion.builder import (
    BUILDER_TOOLS,
    EXAMPLES,
    GRAMMAR,
    LOOK_DIRS_MAX,
    RULES,
    DocsArgs,
    ScriptArgs,
    answer_check,
    answer_docs,
    answer_look,
    builder_prompt,
    fresh_look_dir,
    prompt_hash,
)
from tutor.motion.catalogue import CATALOGUE
from tutor.motion.check import compile_scene
from tutor.motion.expr import FUNCTIONS
from tutor.motion.language import SETTING_KEYS, LineError, parse_line, parse_script, parse_tag
from tutor.motion.look import LookConfig, LookResult, LookSamples, look_text
from tutor.motion.schema import SceneData, Script
from tutor.motion.theme import THEME

SCENE = Scene(
    id="descent",
    title="Stepping down the bowl",
    show="gradient descent on x squared from 2.6 at a rate the learner can turn",
    steps=[
        Step(show="the axes and the parabola"),
        Step(show="the start point and the update rule"),
        Step(show="the point walking down, one step per iterate"),
    ],
)


def titles(value: object) -> list[object]:
    if isinstance(value, dict):
        found = [value["title"]] if "title" in value else []
        return found + [title for item in value.values() for title in titles(item)]
    if isinstance(value, list):
        return [title for item in value for title in titles(item)]
    return []


def test_every_indented_line_of_the_grammar_summary_parses() -> None:
    lines = [line[4:] for line in GRAMMAR.splitlines() if line.startswith("    ")]

    assert len(lines) >= 10
    for line in lines:
        if line.startswith("<"):
            result = parse_tag(line[1 : line.index(">")])
        else:
            result = parse_line(line)
        assert not isinstance(result, LineError), (line, result)


def test_the_grammar_summary_names_every_key_and_statement_and_fits_a_page() -> None:
    words = set(re.findall(r"[a-z_0-9]+", GRAMMAR.lower()))
    statements = {"step", "then", "over", "clause", "keep", "previous", "use", "pattern"}

    assert SETTING_KEYS <= words
    assert statements | {"board", "live"} <= words
    assert set(FUNCTIONS) <= words
    assert len(GRAMMAR) <= 4500
    assert GRAMMAR.isascii()


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_every_example_script_passes_the_quick_check(name: str) -> None:
    script = parse_script(EXAMPLES[name])
    assert not isinstance(script, list), script

    scene, problems = compile_scene(script, CATALOGUE.with_drafts(), THEME)

    assert scene is not None
    assert [p for p in problems if p.severity == "error"] == []


def test_there_are_three_or_four_examples_and_none_is_on_a_case_subject() -> None:
    assert 3 <= len(EXAMPLES) <= 4
    assert not set(EXAMPLES) & {"descent", "bfs", "water_balance", "water-balance"}
    for text in EXAMPLES.values():
        assert not re.search("gradient descent|breadth-first|tank", text, re.IGNORECASE)


def test_the_prompt_is_the_rules_grammar_index_and_examples_then_the_planned_scene() -> None:
    prompt = builder_prompt("Gradient descent", "Knows derivatives.", SCENE, None, CARDS, THEME)

    assert prompt.system.startswith(RULES)
    assert GRAMMAR in prompt.system
    assert CARDS.index_lines()
    for line in CARDS.index_lines():
        assert line in prompt.system
    for text in EXAMPLES.values():
        assert text in prompt.system
    for part in [
        "Subject: Gradient descent",
        "Profile: Knows derivatives.",
        "Title: Stepping down the bowl",
        "1. the axes and the parabola",
        "3. the point walking down, one step per iterate",
        "exactly 3 steps and 3 say lines",
    ]:
        assert part in prompt.user_text
    assert "Previous scene" not in prompt.user_text


def test_the_previous_script_and_a_retry_error_go_in_the_user_text() -> None:
    prompt = builder_prompt(
        "Gradient descent",
        "Knows derivatives.",
        SCENE,
        DESCENT,
        CARDS,
        THEME,
        error="step 2 crowded the stage",
    )

    assert "Previous scene's script:\n" + DESCENT in prompt.user_text
    assert "The previous attempt failed: step 2 crowded the stage" in prompt.user_text


def test_the_rules_say_regions_roles_and_one_say_line_per_step() -> None:
    for phrase in [
        "regions",
        "colour roles",
        "one say line per step",
        "in math, not in labels",
        "docs",
        "check",
        "look",
        "submit",
    ]:
        assert phrase in RULES


def test_the_prompt_hash_covers_the_fixed_prompt_text_only() -> None:
    first = builder_prompt("Gradient descent", "Knows derivatives.", SCENE, None, CARDS, THEME)
    second = builder_prompt(
        "Optimisation", "New to calculus.", SCENE, DESCENT, CARDS, THEME, error="too crowded"
    )
    shipped = builder_prompt(
        "Gradient descent", "Knows derivatives.", SCENE, None, CATALOGUE, THEME
    )
    fixed = "\n\n".join(
        [RULES, GRAMMAR, *(f"Example ({name}):\n{text}" for name, text in EXAMPLES.items())]
    )

    assert first.system == second.system
    assert shipped.system != first.system
    assert prompt_hash() == hashlib.sha256(fixed.encode()).hexdigest()
    for line in CARDS.index_lines():
        assert line not in fixed


def test_the_four_tools_are_forced_schemas_without_titles() -> None:
    names = [tool["function"]["name"] for tool in BUILDER_TOOLS]
    submit = BUILDER_TOOLS[3]["function"]["parameters"]

    assert names == ["docs", "check", "look", "submit"]
    assert titles(BUILDER_TOOLS) == []
    assert submit["required"] == ["script", "say"]
    assert submit["additionalProperties"] is False
    assert submit["properties"]["say"]["minItems"] == 3
    assert submit["properties"]["say"]["maxItems"] == 5


def test_docs_answers_with_the_card() -> None:
    assert answer_docs(DocsArgs(kind="plot"), CARDS) == CARDS.docs("plot")


async def test_check_answers_clean_or_every_problem() -> None:
    clean = await answer_check(ScriptArgs(script=DESCENT), CARDS, THEME)
    misspelt = await answer_check(
        ScriptArgs(script='ax = axes x 0..1 y 0..1\n\nf = plot "x" onn ax\nstep 1: draw ax'),
        CARDS,
        THEME,
    )
    unknown = await answer_check(ScriptArgs(script=DESCENT + "\nstep 4: dance ax\n"), CARDS, THEME)

    assert clean.startswith("clean: 3 steps")
    assert clean == "clean: 3 steps, 6 objects, 16 dials"
    assert misspelt.startswith("line 3, column 14: ")
    assert "error, line 10" in unknown
    assert "dance" in unknown


async def test_check_runs_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    threads = []

    def spy(*args: object) -> object:
        threads.append(threading.current_thread())
        return compile_scene(*args)

    monkeypatch.setattr(builder, "compile_scene", spy)

    await answer_check(ScriptArgs(script=DESCENT), CARDS, THEME)

    assert len(threads) == 1
    assert threads[0] is not threading.main_thread()


def descent() -> SceneData:
    script = parse_script(DESCENT)
    assert isinstance(script, Script), script
    scene, problems = compile_scene(script, CARDS, THEME)
    assert scene is not None, problems
    return scene


def look_config(tmp_path: Path) -> LookConfig:
    return LookConfig(chrome="/nonexistent/chrome", timeout_s=30.0, out=tmp_path / "look")


def canned(scene: SceneData) -> LookResult:
    return canned_look(scene, [report(n, {}) for n in range(1, len(scene.steps) + 1)])


async def test_answer_look_returns_the_look_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = descent()
    result = canned(scene)
    calls = []

    async def fake(scene: SceneData, *, samples: LookSamples, config: LookConfig) -> LookResult:
        calls.append((scene, samples, config))
        return result

    monkeypatch.setattr(builder, "look", fake)

    reply = await answer_look(ScriptArgs(script=DESCENT), CARDS, THEME, look_config(tmp_path))

    assert reply == look_text(scene, result)
    [(seen, samples, config)] = calls
    assert seen == scene
    assert samples == LookSamples(motion=1, variants=[])
    assert config.out.parent == tmp_path / "look"
    assert config.out.name.startswith("look-")
    assert config.out.is_dir()


async def test_a_script_with_an_error_never_starts_a_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = ScriptArgs(script=DESCENT + "\nstep 4: dance ax\n")
    calls = []

    async def fake(*args: object, **kwargs: object) -> LookResult:
        calls.append(args)
        return canned(descent())

    monkeypatch.setattr(builder, "look", fake)

    reply = await answer_look(script, CARDS, THEME, look_config(tmp_path))

    assert reply == await answer_check(script, CARDS, THEME)
    assert "dance" in reply
    assert calls == []


async def test_look_text_runs_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    threads = []

    async def fake(scene: SceneData, **kwargs: object) -> LookResult:
        return canned(scene)

    def described(scene: SceneData, result: LookResult) -> str:
        threads.append(threading.current_thread())
        return "described"

    monkeypatch.setattr(builder, "look", fake)
    monkeypatch.setattr(builder, "look_text", described)

    reply = await answer_look(ScriptArgs(script=DESCENT), CARDS, THEME, look_config(tmp_path))

    assert reply == "described"
    assert len(threads) == 1
    assert threads[0] is not threading.main_thread()


def test_a_fresh_look_directory_keeps_only_the_newest(tmp_path: Path) -> None:
    root = tmp_path / "look"
    root.mkdir()
    for n in range(LOOK_DIRS_MAX):
        old = root / f"look-{n:03d}"
        old.mkdir()
        os.utime(old, (n, n))

    fresh = fresh_look_dir(root)

    left = sorted(path.name for path in root.iterdir())
    assert len(left) == LOOK_DIRS_MAX
    assert fresh.parent == root
    assert fresh.name in left
    assert "look-000" not in left
