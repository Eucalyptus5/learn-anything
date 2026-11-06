import hashlib
import logging
import os
import re
import signal
import threading
from functools import partial
from pathlib import Path

import pytest

from tests.motion_fakes import (
    CARDS,
    DESCENT,
    MODEL,
    SAY,
    SCENE,
    TINY,
    TINY3,
    FakeAdmit,
    FakeLook,
    Round,
    ScriptedReasoning,
    box,
    call,
    canned_look,
    descent_data,
    look_call,
    report,
    settings,
    submit,
    tiny,
)
from tests.test_admit import (
    AX,
    ENDS,
    LIVE,
    REFUSED,
    SEEN,
    F,
    P,
    crowded,
    dot,
    stage,
    stale_look,
    wide,
)
from tests.test_check import CUSTOM_SCENE
from tests.test_geometry import MOVED as LEFT_BEHIND
from tests.test_geometry import STALE
from tests.test_look import BLOCKED, refusing
from tests.test_reasoning import DONE, USAGE_FRAME, _delta_frame, _raw_client, _settings
from tests.test_repair import BUSY, OVER, SIDE, TANGENT
from tutor.config import Settings
from tutor.lesson import BuiltScene, Figure, Scene, Step
from tutor.motion import builder
from tutor.motion.admit import Cause, Rejection, admit, incomplete_look, look_samples
from tutor.motion.builder import (
    AUTO_SUBMITTED,
    BUILDER_TOOLS,
    CLEAN_NEXT,
    EXAMPLES,
    FIGURE_REFUSED,
    GRAMMAR,
    LOOK_DIRS_MAX,
    LOOK_PASS,
    LOOK_REFUSED,
    NO_TOOL_CALL,
    REPAIR_RULE,
    REPAIRED_HEAD,
    REPLY_MAX_CHARS,
    RULES,
    Admitted,
    LookArgs,
    ScriptArgs,
    answer_check,
    answer_look,
    build_scene,
    builder_prompt,
    builder_settings,
    fresh_look_dir,
    prompt_hash,
    run_build,
)
from tutor.motion.catalogue import CATALOGUE
from tutor.motion.check import compile_scene
from tutor.motion.expr import FUNCTIONS
from tutor.motion.figures import UNSET_FIGURE
from tutor.motion.language import (
    SETTING_KEYS,
    LineError,
    parse_line,
    parse_script,
    parse_tag,
    script_text,
)
from tutor.motion.look import LookConfig, LookResult, LookSamples, look, look_text
from tutor.motion.repair import REPAIR_LOOKS_MAX
from tutor.motion.schema import SceneData, Script
from tutor.motion.theme import THEME
from tutor.prompt import TurnPrompt
from tutor.reasoning import ReasoningClient

EXAMPLE_FAMILIES: dict[str, str] = {
    "newtons_method": "functions",
    "parking_garage": "systems",
    "topological_sort": "structures",
    "river_crossing": "attached",
    "rare_disease_test": "text",
    "closest_multiple": "spaces",
}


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


def test_the_grammar_states_both_step_caps() -> None:
    sentence = (
        "A step holds at most 4 groups joined by then, and a group at most 8 motions joined by ;."
    )

    assert sentence in GRAMMAR


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_every_example_script_passes_the_quick_check(name: str) -> None:
    script = parse_script(EXAMPLES[name])
    assert not isinstance(script, list), script

    scene, problems = compile_scene(script, CATALOGUE, THEME)

    assert scene is not None
    assert [p for p in problems if p.severity == "error"] == []


def test_there_are_three_to_six_examples_and_none_is_on_a_case_subject() -> None:
    assert 3 <= len(EXAMPLES) <= 6
    assert not set(EXAMPLES) & {"descent", "bfs", "water_balance", "water-balance", "ppo_clipping"}
    subject = r"gradient descent|breadth-first|tank|\bPPO\b|surrogate"
    source = r"\b[\w-]+\.(py|js|mjs|ts|tsx|rs|go|c|h|cpp|java|rb|toml|md|json)\b"
    for text in EXAMPLES.values():
        assert not re.search(subject, text, re.IGNORECASE)
        assert not re.search(source, text)


def test_each_example_has_its_own_primary_family() -> None:
    assert set(EXAMPLE_FAMILIES) == set(EXAMPLES)
    assert len(set(EXAMPLE_FAMILIES.values())) == len(EXAMPLE_FAMILIES)
    for name, text in EXAMPLES.items():
        script = parse_script(text)
        assert isinstance(script, Script), script
        expanded = CATALOGUE.expand(script)
        assert not isinstance(expanded, list), expanded
        cards = [CATALOGUE.block(d.kind) for d, _ in expanded.declarations]
        assert EXAMPLE_FAMILIES[name] in {c.family for c in cards if c is not None}, name


def test_the_prompt_prints_the_grouped_index() -> None:
    prompt = builder_prompt("Gradient descent", "Knows derivatives.", SCENE, None, CARDS, THEME)

    index = "Catalogue:\n" + CARDS.index_text()
    assert "\nfamily spaces: " in index
    assert index in prompt.system
    assert prompt.system.index(index) < prompt.system.index("Cards:\n" + CARDS.cards_text())


def test_the_prompt_is_the_rules_grammar_index_and_examples_then_the_planned_scene() -> None:
    prompt = builder_prompt("Gradient descent", "Knows derivatives.", SCENE, None, CARDS, THEME)

    assert prompt.system.startswith(RULES)
    assert GRAMMAR in prompt.system
    assert CARDS.index_lines()
    for line in CARDS.index_lines():
        assert line in prompt.system
    for text in EXAMPLES.values():
        assert text in prompt.system
    cards = "Cards:\n" + CARDS.cards_text()
    first_example = prompt.system.index(next(iter(EXAMPLES.values())))
    assert CARDS.cards_text()
    assert prompt.system.index(CARDS.index_lines()[-1]) < prompt.system.index(cards)
    assert prompt.system.index(cards) + len(cards) < first_example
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


SPLIT = [
    Figure(quantity="sick", at="of 200 adults", value=2, unit="adults"),
    Figure(quantity="healthy", at="of 200 adults", value=198, unit="adults"),
]
SPLIT_SCENE = Scene(
    id="split",
    title="Who is sick",
    show="the adults split by their health",
    steps=[Step(show="the split"), Step(show="the adults named"), Step(show="the name goes")],
)
INVENTED = """t = part_bar items [(s, 20), (h, 180)]
n = prose "adults"
m = prose "their health"
step 1: draw t
step 2: write n
step 3: write m
"""
TRUE_TABLE = """t = table items [("group", "count"), (sick, 2), (healthy, 198)]
n = prose "adults"
m = prose "their health"
step 1: draw t
step 2: write n
step 3: write m
"""
TABLE_SEEN = ("table", "stage", box(100, 100, 600, 300))
NOTE_SEEN = ("prose", "stage", box(100, 500, 300, 60))
MORE_SEEN = ("prose", "stage", box(100, 600, 300, 60))
TABLE_ENDS = [
    report(1, {"t": TABLE_SEEN}),
    report(2, {"t": TABLE_SEEN, "n": NOTE_SEEN}),
    report(3, {"t": TABLE_SEEN, "n": NOTE_SEEN, "m": MORE_SEEN}),
]


async def split_build(
    reasoning: ScriptedReasoning,
    tmp_path: Path,
    seen: FakeLook,
    figures: list[Figure] | None,
    check_figures: bool = True,
) -> Admitted | str:
    return await run_build(
        reasoning,
        "Bayes theorem",
        "Knows fractions.",
        SPLIT_SCENE,
        None,
        None,
        settings=settings(tmp_path),
        catalogue=CATALOGUE,
        theme=THEME,
        admit_fn=partial(admit, look_fn=seen),
        figures=figures,
        check_figures=check_figures,
    )


def test_figures_reach_the_builder_prompt() -> None:
    prompt = builder_prompt("Bayes theorem", "P", SPLIT_SCENE, None, CARDS, THEME, figures=SPLIT)
    lines = prompt.user_text.splitlines()
    assert "The lesson's figures, one per quantity:" in lines
    assert "- sick of 200 adults: 2 adults" in lines
    assert "- healthy of 200 adults: 198 adults" in lines
    assert lines.index("- healthy of 200 adults: 198 adults") < lines.index("Steps:")
    bare = builder_prompt("Bayes theorem", "P", SPLIT_SCENE, None, CARDS, THEME).user_text
    assert "figures" not in bare


async def test_a_figure_refusal_returns_to_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    looked = FakeLook(TABLE_ENDS)
    monkeypatch.setattr(builder, "look", looked)
    reasoning = ScriptedReasoning(
        [
            Round([look_call(script=INVENTED, say=SAY)]),
            Round([look_call(script=TRUE_TABLE, say=SAY)]),
        ]
    )

    result = await split_build(reasoning, tmp_path, FakeLook(TABLE_ENDS), SPLIT)

    assert isinstance(result, Admitted)
    assert (result.script, result.rounds, result.rejections) == (TRUE_TABLE, 2, 0)
    [reply] = replies(reasoning, 1)
    assert reply.startswith(LOOK_REFUSED + "\nAdmission item 1")
    assert "t shows 20, 180;" in reply
    assert "A figure never changes to fit a block" in reply
    assert len(looked.asked) == 1


async def test_a_direct_submit_with_an_unset_figure_is_rejected(tmp_path: Path) -> None:
    seen = FakeLook(TABLE_ENDS)
    reasoning = ScriptedReasoning(
        [Round([submit(script=INVENTED)]), Round([submit(script=TRUE_TABLE)])]
    )

    result = await split_build(reasoning, tmp_path, seen, SPLIT)

    assert isinstance(result, Admitted)
    assert (result.script, result.rounds, result.rejections) == (TRUE_TABLE, 2, 1)
    [reply] = replies(reasoning, 1)
    assert "t shows 20, 180;" in reply
    assert len(seen.asked) == 1


async def test_no_figures_means_no_figure_check(tmp_path: Path) -> None:
    seen = FakeLook(TABLE_ENDS)
    reasoning = ScriptedReasoning([Round([submit(script=INVENTED)])])

    result = await split_build(reasoning, tmp_path, seen, None)

    assert isinstance(result, Admitted)
    assert result.rejections == 0
    assert len(seen.asked) == 1


async def test_a_waived_build_keeps_the_list_and_drops_the_check(tmp_path: Path) -> None:
    seen = FakeLook(TABLE_ENDS)
    reasoning = ScriptedReasoning([Round([submit(script=INVENTED)])])

    result = await split_build(reasoning, tmp_path, seen, SPLIT, check_figures=False)

    assert isinstance(result, Admitted)
    assert result.rejections == 0
    lines = reasoning.prompts[0].user_text.splitlines()
    assert "The lesson's figures, one per quantity:" in lines
    assert "- sick of 200 adults: 2 adults" in lines


async def test_a_failed_build_says_it_ended_on_a_refused_figure(tmp_path: Path) -> None:
    reasoning = ScriptedReasoning(
        [Round([call("check", script=INVENTED)]), Round([], finish="stop", prose="No.")]
    )

    result = await split_build(reasoning, tmp_path, FakeLook(TABLE_ENDS), SPLIT)

    assert isinstance(result, str)
    assert result.startswith(NO_TOOL_CALL)
    assert result.endswith(f"\n{FIGURE_REFUSED}")


async def test_a_timed_out_build_keeps_the_refusal_it_never_answered(tmp_path: Path) -> None:
    reasoning = ScriptedReasoning(
        [Round([call("check", script=INVENTED)]), Round([submit()], raises=TimeoutError())]
    )

    result = await split_build(reasoning, tmp_path, FakeLook(TABLE_ENDS), SPLIT)

    assert isinstance(result, str)
    assert result.startswith("scene: error: timed out")
    assert result.endswith(f"\n{FIGURE_REFUSED}")


async def test_a_timed_out_build_past_its_figure_refusal_says_nothing_of_figures(
    tmp_path: Path,
) -> None:
    reasoning = ScriptedReasoning(
        [
            Round([call("check", script=INVENTED)]),
            Round([call("check", script=TRUE_TABLE)]),
            Round([submit()], raises=TimeoutError()),
        ]
    )

    result = await split_build(reasoning, tmp_path, FakeLook(TABLE_ENDS), SPLIT)

    assert isinstance(result, str)
    assert result.startswith("scene: error: timed out")
    assert FIGURE_REFUSED not in result


async def test_a_build_stopping_past_its_figure_refusal_says_nothing_of_figures(
    tmp_path: Path,
) -> None:
    reasoning = ScriptedReasoning(
        [
            Round([call("check", script=INVENTED)]),
            Round([call("check", script=TRUE_TABLE)]),
            Round([], finish="stop", prose="No."),
        ]
    )

    result = await split_build(reasoning, tmp_path, FakeLook(TABLE_ENDS), SPLIT)

    assert result == NO_TOOL_CALL


async def test_a_figure_refused_after_a_clean_check_tags_the_build(tmp_path: Path) -> None:
    reasoning = ScriptedReasoning(
        [
            Round([call("check", script=TRUE_TABLE)]),
            Round([call("check", script=INVENTED)]),
            Round([], finish="stop", prose="No."),
        ]
    )

    result = await split_build(reasoning, tmp_path, FakeLook(TABLE_ENDS), SPLIT)

    assert isinstance(result, str)
    assert result.endswith(f"\n{FIGURE_REFUSED}")


async def test_a_script_that_will_not_compile_after_a_refusal_clears_the_tag(
    tmp_path: Path,
) -> None:
    reasoning = ScriptedReasoning(
        [
            Round([call("check", script=INVENTED)]),
            Round([call("check", script="t = table items")]),
            Round([], finish="stop", prose="No."),
        ]
    )

    result = await split_build(reasoning, tmp_path, FakeLook(TABLE_ENDS), SPLIT)

    assert result == NO_TOOL_CALL


async def test_an_unparsed_call_after_a_refusal_keeps_the_tag(tmp_path: Path) -> None:
    reasoning = ScriptedReasoning(
        [
            Round([call("check", script=INVENTED)]),
            Round([("check", "{not json")]),
            Round([], finish="stop", prose="No."),
        ]
    )

    result = await split_build(reasoning, tmp_path, FakeLook(TABLE_ENDS), SPLIT)

    assert isinstance(result, str)
    assert result.endswith(f"\n{FIGURE_REFUSED}")


async def test_a_failed_build_with_no_figure_refused_says_nothing_of_figures(
    tmp_path: Path,
) -> None:
    reasoning = ScriptedReasoning(
        [Round([call("check", script=TRUE_TABLE)]), Round([], finish="stop", prose="No.")]
    )

    result = await split_build(reasoning, tmp_path, FakeLook(TABLE_ENDS), SPLIT)

    assert result == NO_TOOL_CALL


async def test_check_answers_a_figure_fault_with_no_clean() -> None:
    args = ScriptArgs(script=INVENTED)
    reply = await answer_check(args, CATALOGUE, THEME, amounts=frozenset({2.0, 198.0}))
    assert reply.startswith(f"{UNSET_FIGURE}: t shows 20, 180;")
    assert "clean" not in reply and CLEAN_NEXT not in reply
    assert (await answer_check(args, CATALOGUE, THEME)).startswith("clean: 3 steps")


def test_the_builder_rules_hold_the_title_and_the_stacked_scale_rules() -> None:
    flat = " ".join(RULES.split())
    assert "A title names what every part of the picture shows" in flat
    assert "the parts of one picture share one unit" in flat
    assert "A scale stacked under a chart shares the chart's scale" in flat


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


def test_the_builder_never_sees_the_teach_line() -> None:
    def taught(teach: str) -> Scene:
        steps = [{**step.model_dump(), "teach": teach} for step in SCENE.steps]
        return Scene.model_validate({**SCENE.model_dump(), "steps": steps})

    marked = builder_prompt(
        "Gradient descent", "Knows derivatives.", taught("TEACH-MARK"), None, CARDS, THEME
    )
    blank = builder_prompt("Gradient descent", "Knows derivatives.", taught(""), None, CARDS, THEME)

    assert "TEACH-MARK" not in marked.user_text
    assert marked.user_text == blank.user_text


def test_the_builder_never_sees_ask_kinds() -> None:
    def asked(**fields: object) -> Scene:
        second = Step(teach="t", show=SCENE.steps[1].show, ask="Where does it land?", **fields)
        return SCENE.model_copy(update={"steps": [SCENE.steps[0], second, SCENE.steps[2]]})

    kinded = asked(kind="predict", idea="clip", expects=["e"])
    plain = asked()
    assert kinded.steps[1].kind == "predict" and plain.steps[1].kind is None

    def prompt(scene: Scene) -> TurnPrompt:
        return builder_prompt("Gradient descent", "Knows derivatives.", scene, None, CARDS, THEME)

    assert prompt(kinded) == prompt(plain)


def test_the_rules_say_regions_roles_and_one_say_line_per_step() -> None:
    for phrase in [
        "regions",
        "colour roles",
        "one say line per step",
        "in math, not in labels",
        "card",
        "check",
        "look",
        "submit",
    ]:
        assert phrase in RULES
    assert "docs" not in RULES
    assert RULES.isascii()


def test_the_rules_end_with_the_repair_rule() -> None:
    assert RULES.endswith(REPAIR_RULE)
    assert " ".join(REPAIR_RULE.split()) == (
        "- The library repairs some refusals itself and lists each repair at the top of a reply: "
        "a second major object in a step moves to the next step, a crowded region folds a label "
        "into its owner or moves an object to another region, extra focus is dropped, a keyword "
        "or reserved name is renamed, a step over 4 groups has groups joined to play together, "
        "and axes widen to hold every value a live dial reaches. "
        "Keep a live dial's range as the brief asks; never narrow it to fit."
    )
    assert REPAIRED_HEAD == (
        "The library repaired your script; check, look and submit repeat these repairs on the "
        "same script, and an admitted scene keeps them:"
    )


def test_the_repair_rule_names_the_group_repair() -> None:
    assert " a step over 4 groups has groups joined to play together," in REPAIR_RULE
    assert (
        "a keyword or reserved name is renamed, a step over 4 groups has groups joined to play "
        "together, and axes widen"
    ) in " ".join(REPAIR_RULE.split())
    assert RULES.endswith(REPAIR_RULE)


def test_the_rules_say_a_passing_look_submits() -> None:
    flat = " ".join(RULES.split())
    loop = (
        "- Work in a loop: draft the whole script and its say lines, run check until it is clean, "
        "then run look with the script and the say lines; fix anything it says submit would "
        "refuse or any step whose description differs from its show line, unless a block refused "
        "a figure and you swapped it, and look again."
    )
    passing = (
        "- When look says submit would pass, the library submits that script with those say "
        "lines at once and the build ends; never call submit after a passing look."
    )

    assert loop in flat
    assert passing in flat
    assert "call submit at once" not in flat
    assert flat.index(loop) < flat.index(passing) < flat.index("- Every card")
    assert CLEAN_NEXT == "Next: run look with the script and its say lines."


def test_the_rules_say_to_work_a_value_out_from_its_dial() -> None:
    flat = " ".join(RULES.split())
    rule = (
        "- Work each value out from the dial that sets it: write it as a formula of that dial "
        "or, for each result of a repeated rule, as an iterate whose next reads the dial, shown "
        "by a point at xs[k] with k walked or turned. Never type in a number the scene can work "
        "out, and never scale the change by a second dial."
    )

    assert flat.count(rule) == 1
    assert flat.index(rule) < flat.index(
        "- Every card the catalogue offers is printed under Cards;"
    )
    assert RULES.isascii()
    assert RULES.endswith(REPAIR_RULE)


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
    for line in CARDS.index_lines():
        assert CARDS.docs(line.split(" ")[1].rstrip(":")) not in fixed


def test_the_three_tools_are_forced_schemas_without_titles() -> None:
    names = [tool["function"]["name"] for tool in BUILDER_TOOLS]
    submit = BUILDER_TOOLS[2]["function"]["parameters"]

    assert names == ["check", "look", "submit"]
    assert titles(BUILDER_TOOLS) == []
    assert submit["required"] == ["script", "say"]
    assert submit["additionalProperties"] is False
    assert submit["properties"]["say"]["minItems"] == 3
    assert submit["properties"]["say"]["maxItems"] == 5


def test_the_look_tool_takes_the_script_and_the_say_lines() -> None:
    check, look_tool, _ = (tool["function"] for tool in BUILDER_TOOLS)

    assert look_tool["parameters"]["required"] == ["script", "say"]
    assert look_tool["parameters"]["properties"]["say"]["minItems"] == 3
    assert look_tool["parameters"]["properties"]["say"]["maxItems"] == 5
    assert check["parameters"]["required"] == ["script"]
    assert look_tool["description"] == (
        "Lay the script out in the real runtime and return, as text, the end state of every "
        "step and any layout problem. Give the say lines too: when submit would pass "
        "admission, the library submits the scene with them and the build ends."
    )


async def test_check_answers_clean_or_every_problem() -> None:
    clean = await answer_check(ScriptArgs(script=DESCENT), CARDS, THEME)
    misspelt = await answer_check(
        ScriptArgs(script='ax = axes x 0..1 y 0..1\n\nf = plot "x" onn ax\nstep 1: draw ax'),
        CARDS,
        THEME,
    )
    unknown = await answer_check(ScriptArgs(script=DESCENT + "\nstep 4: dance ax\n"), CARDS, THEME)

    assert clean.startswith("clean: 3 steps")
    assert clean == "clean: 3 steps, 6 objects, 16 dials\n" + CLEAN_NEXT
    assert clean.endswith(CLEAN_NEXT)
    assert misspelt.startswith("line 3, column 14: ")
    assert "error, line 10" in unknown
    assert "dance" in unknown
    assert CLEAN_NEXT not in misspelt + unknown


DEFER = (
    "line 8: moved write fm from step 2 to the end of step 3, so step 2 brings in one major object"
)
RENAME = "line 6: renamed rate to rate_1, since rate is a word the grammar reads as a keyword"
GROUP = (
    "line 5: regrouped step 2 from 5 groups to 4, since a step holds at most 4 groups of at most "
    "8 motions; motions joined by ; play together"
)
WIDEN = "line 2: widened ax x from 0..2.5 to -3..2.5 to hold every value of lr"
WIDENED = "ax = axes x -3..2.5 y 0..5 in stage"
PAST = Cause(code="off_axes", step=3, axes="ax", dial="lr", value=1.0, reach={"x": (-2.0, 1.6)})


async def test_check_reports_the_repairs_it_made() -> None:
    reply = await answer_check(ScriptArgs(script=BUSY), CARDS, THEME)

    head, defer, blank, clean, *rest = reply.split("\n")
    assert (head, defer, blank) == (REPAIRED_HEAD, DEFER, "")
    assert clean.startswith("clean: 3 steps")
    assert rest == [CLEAN_NEXT]


async def test_a_keyword_draft_is_renamed_before_check() -> None:
    reply = await answer_check(ScriptArgs(script=TANGENT), CATALOGUE, THEME)

    head, rename, blank, clean, *_ = reply.split("\n")
    assert (head, rename, blank) == (REPAIRED_HEAD, RENAME, "")
    assert clean.startswith("clean: 2 steps")
    assert reply.endswith(CLEAN_NEXT)


async def test_a_draft_that_fails_after_its_rename_reports_its_own_errors() -> None:
    text = TANGENT.replace("tangent of f", "tangent off f")
    errors = parse_script(text)
    assert isinstance(errors, list)

    reply = await answer_check(ScriptArgs(script=text), CATALOGUE, THEME)

    assert reply == "\n".join(error.render() for error in errors)
    assert "rate is a word the grammar reads as a keyword" in reply


async def test_check_regroups_an_over_cap_step_and_says_so() -> None:
    reply = await answer_check(ScriptArgs(script=OVER), CATALOGUE, THEME)

    head, group, blank, clean, *_ = reply.split("\n")
    assert (head, group, blank) == (REPAIRED_HEAD, GROUP, "")
    assert clean.startswith("clean: 3 steps")
    assert reply.endswith(CLEAN_NEXT)


async def test_an_over_cap_step_beside_a_parse_error_reports_the_model_text() -> None:
    text = OVER.replace("items [A] in right", "items [A in right")
    errors = parse_script(text)
    assert isinstance(errors, list)

    reply = await answer_check(ScriptArgs(script=text), CATALOGUE, THEME)

    assert REPAIRED_HEAD not in reply
    assert reply == "\n".join(error.render() for error in errors)
    lines = reply.split("\n")
    assert lines[0].startswith("line 3, ")
    assert lines[1].startswith(
        "line 5, column 1: step 2 holds 5 groups joined by then; a step holds at most 4, so join "
        "motions that can play together with ;"
    )


async def test_check_runs_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    threads = []

    def spy(*args: object) -> object:
        threads.append(threading.current_thread())
        return compile_scene(*args)

    monkeypatch.setattr(builder, "compile_scene", spy)

    await answer_check(ScriptArgs(script=DESCENT), CARDS, THEME)

    assert len(threads) == 1
    assert threads[0] is not threading.main_thread()


def look_config(tmp_path: Path) -> LookConfig:
    return LookConfig(chrome="/nonexistent/chrome", timeout_s=30.0, out=tmp_path / "look")


ENDS3 = [*ENDS, report(3, {"ax": AX, "f": F}, positions=SEEN, hidden={"p": P})]


def canned(scene: SceneData) -> LookResult:
    return canned_look(scene, [report(n, {}) for n in range(1, len(scene.steps) + 1)])


async def test_answer_look_returns_the_look_text_and_the_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = descent_data()
    result = canned(scene)
    calls = []

    async def fake(scene: SceneData, *, samples: LookSamples, config: LookConfig) -> LookResult:
        calls.append((scene, samples, config))
        return result

    monkeypatch.setattr(builder, "look", fake)

    reply = await answer_look(
        LookArgs(script=DESCENT, say=SAY), CARDS, THEME, look_config(tmp_path)
    )

    assert reply.startswith(look_text(scene, result) + "\n\n")
    assert LOOK_REFUSED + "\nAdmission item 2" in reply
    assert "step 1 shows no visible change" in reply
    [(seen, samples, config)] = calls
    assert seen == scene
    assert samples == look_samples(scene, CARDS, THEME)
    assert config.out.parent == tmp_path / "look"
    assert config.out.name.startswith("look-")
    assert config.out.is_dir()


async def test_a_script_with_an_error_never_starts_a_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = DESCENT + "\nstep 4: dance ax\n"
    calls = []

    async def fake(*args: object, **kwargs: object) -> LookResult:
        calls.append(args)
        return canned(descent_data())

    monkeypatch.setattr(builder, "look", fake)

    reply = await answer_look(LookArgs(script=text, say=SAY), CARDS, THEME, look_config(tmp_path))

    assert reply == await answer_check(ScriptArgs(script=text), CARDS, THEME)
    assert "dance" in reply
    assert calls == []


async def test_look_text_and_the_verdict_run_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    threads = []

    async def fake(scene: SceneData, **kwargs: object) -> LookResult:
        return canned(scene)

    def described(scene: SceneData, result: LookResult) -> str:
        threads.append(threading.current_thread())
        return "described"

    def judged(*args: object) -> tuple[None, list[str]]:
        threads.append(threading.current_thread())
        return None, []

    monkeypatch.setattr(builder, "look", fake)
    monkeypatch.setattr(builder, "look_text", described)
    monkeypatch.setattr(builder, "admission_problems", judged)

    reply = await answer_look(
        LookArgs(script=DESCENT, say=SAY), CARDS, THEME, look_config(tmp_path)
    )

    assert reply == "described\n\n" + LOOK_PASS
    assert len(threads) == 2
    assert threading.main_thread() not in threads


async def test_a_long_look_text_is_cut_before_the_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake(scene: SceneData, **kwargs: object) -> LookResult:
        return canned(scene)

    monkeypatch.setattr(builder, "look", fake)
    monkeypatch.setattr(builder, "look_text", lambda *args: "x" * (REPLY_MAX_CHARS + 500))

    refused = await answer_look(
        LookArgs(script=DESCENT, say=SAY), CARDS, THEME, look_config(tmp_path)
    )

    assert len(refused) <= REPLY_MAX_CHARS
    assert refused.startswith("xxx")
    head, verdict = refused.split("\n\n", 1)
    assert head.endswith("...")
    assert verdict.startswith(LOOK_REFUSED + "\nAdmission item 2")
    assert verdict.endswith("move something or drop the step")
    monkeypatch.setattr(builder, "admission_problems", lambda *args: (None, []))

    passed = await answer_look(
        LookArgs(script=DESCENT, say=SAY), CARDS, THEME, look_config(tmp_path)
    )

    assert len(passed) == REPLY_MAX_CHARS
    assert passed.endswith("...\n\n" + LOOK_PASS)


async def test_look_reports_what_admission_would_say(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    passing = FakeLook(ENDS3)
    monkeypatch.setattr(builder, "look", passing)

    reply = await answer_look(LookArgs(script=TINY3, say=SAY), CARDS, THEME, look_config(tmp_path))

    assert reply.endswith("\n\n" + LOOK_PASS)
    crowded = report(1, {"ax": AX, "f": F}, positions=SEEN, crowding=1.4)
    refusing = FakeLook(ENDS, variant_ends={"lr high": [crowded, ENDS[1]]})
    monkeypatch.setattr(builder, "look", refusing)

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        reply = await answer_look(
            LookArgs(script=LIVE, say=SAY), CARDS, THEME, look_config(tmp_path)
        )

    assert LOOK_REFUSED + "\nAdmission item 7" in reply
    assert "lr high" in reply
    scene, _ = compile_scene(parse_script(LIVE), CARDS, THEME)
    assert scene is not None
    assert refusing.asked == [look_samples(scene, CARDS, THEME)]
    assert any(variant.name == "lr high" for variant in refusing.asked[0].variants)
    assert not [m for m in messages(caplog) if "builder.rejected" in m]


async def test_look_refuses_a_stale_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(builder, "look", stale_look())
    script = LookArgs(script=LEFT_BEHIND, say=SAY)

    reply = await answer_look(script, CATALOGUE, THEME, look_config(tmp_path))

    stale = Rejection(item=5, problems=[f"error, line 9, column 0: {STALE}"])
    assert reply.endswith(LOOK_REFUSED + "\n" + stale.render())


async def test_look_refuses_a_scene_short_of_its_brief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = tiny()
    samples = look_samples(scene, CARDS, THEME)
    result = await FakeLook(ENDS)(scene, samples=samples, config=look_config(tmp_path))
    passing = FakeLook(ENDS)
    monkeypatch.setattr(builder, "look", passing)

    reply = await answer_look(
        LookArgs(script=TINY, say=SAY), CARDS, THEME, look_config(tmp_path), steps=3
    )

    short = (
        "the brief plans 3 steps and the script has 2; "
        "write one step per planned step, then one say line per step"
    )
    assert reply.startswith(look_text(scene, result) + "\n\n")
    assert reply.endswith(LOOK_REFUSED + "\n" + Rejection(item=1, problems=[short]).render())
    assert passing.asked == [samples]


async def test_check_is_unchanged_by_the_brief() -> None:
    reply = await answer_check(ScriptArgs(script=TINY), CARDS, THEME)

    assert reply.startswith("clean: 2 steps")
    assert reply.endswith(CLEAN_NEXT)
    assert "brief" not in reply


SIDE_SHOWN = {
    "ax": ("axes", "stage", box(64, 64, 976, 772)),
    "f": ("plot", "stage", box(100, 200, 600, 500)),
}
START = stage(1.6, 2.56)
RULE = ("math", "side", box(1100, 100, 300, 60))
FM = ("math", "side", box(1100, 200, 300, 60))
SIDE_ENDS = [
    report(1, SIDE_SHOWN, board="side", positions=wide({})),
    report(
        2,
        SIDE_SHOWN | {"p": dot(START), "rule": RULE},
        board="side",
        positions=wide({"p": START}),
    ),
    report(
        3,
        SIDE_SHOWN | {"p": dot(START), "rule": RULE, "fm": FM},
        board="side",
        positions=wide({"p": START}),
    ),
]


def off() -> FakeLook:
    past = stage(-2, 4)
    high = report(
        3,
        SIDE_SHOWN | {"p": dot(past), "rule": RULE, "fm": FM},
        board="side",
        dials={"lr": 1.0},
        positions=wide({"p": past}),
    )
    return FakeLook(SIDE_ENDS, variant_ends={"lr high": [*SIDE_ENDS[:2], high]}, once=True)


def compiled(text: str) -> SceneData:
    script = parse_script(text)
    assert isinstance(script, Script), script
    scene, problems = compile_scene(script, CARDS, THEME)
    assert scene is not None, problems
    return scene


async def test_look_widens_and_looks_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    looked = off()
    monkeypatch.setattr(builder, "look", looked)

    reply = await answer_look(LookArgs(script=SIDE, say=SAY), CARDS, THEME, look_config(tmp_path))

    widened = compiled(SIDE.replace("x 0..2.5", "x -3..2.5"))
    seen = await FakeLook(SIDE_ENDS)(
        widened, samples=look_samples(widened, CARDS, THEME), config=look_config(tmp_path)
    )
    assert reply == "\n".join([REPAIRED_HEAD, WIDEN, "", look_text(widened, seen), "", LOOK_PASS])
    assert len(looked.asked) == 2
    assert looked.asked[1] == look_samples(widened, CARDS, THEME)


async def test_a_look_whose_region_stays_crowded_undoes_the_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    looked = FakeLook([crowded(end, stage=0.6, side=1.03) for end in SIDE_ENDS])
    monkeypatch.setattr(builder, "look", looked)

    reply = await answer_look(LookArgs(script=SIDE, say=SAY), CARDS, THEME, look_config(tmp_path))

    assert len(looked.asked) == 2
    assert REPAIRED_HEAD not in reply
    assert LOOK_REFUSED + "\nAdmission item 2" in reply
    assert "rule = math" not in reply


async def test_a_look_that_fails_is_refused_under_item_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(builder, "look", FakeLook([], errors=["the look check timed out"]))

    reply = await answer_look(LookArgs(script=TINY, say=SAY), CARDS, THEME, look_config(tmp_path))

    assert LOOK_REFUSED + "\nAdmission item 2" in reply
    assert "- the look check timed out" in reply
    assert "- the look check reported no end for step 1" in reply
    assert LOOK_PASS not in reply


TAYLOR = r"""board side
ax = axes x -3..3 y 0..9
f = plot "x^2" on ax
m = math "e^x = 1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \frac{x^4}{4!} + \cdots" in side
step 1: draw ax; draw f
step 2: write m"""
LOAD_REFUSED = f"the scene does not load: {REFUSED}; m (line 4) is too small to read in region side"


def refused_load() -> FakeLook:
    return FakeLook([], opening=report(0, {}).model_copy(update={"failed": REFUSED}))


async def test_a_refused_load_reaches_the_model_through_answer_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(builder, "look", refused_load())

    reply = await answer_look(LookArgs(script=TAYLOR, say=SAY), CARDS, THEME, look_config(tmp_path))

    assert LOOK_REFUSED + "\nAdmission item 2" in reply
    assert f"- error, line 4, column 1: {LOAD_REFUSED}" in reply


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


async def build(
    reasoning: ScriptedReasoning,
    tmp_path: Path,
    admit: FakeAdmit,
    previous_script: str | None = None,
    previous: SceneData | None = None,
    rounds: int = 6,
    timeout_s: float = 600,
    **options: bool,
) -> Admitted | str:
    return await run_build(
        reasoning,
        "Gradient descent",
        "Knows derivatives.",
        SCENE,
        previous_script,
        previous,
        settings=settings(tmp_path, rounds, timeout_s),
        catalogue=CARDS,
        theme=THEME,
        admit_fn=admit,
        **options,
    )


def replies(reasoning: ScriptedReasoning, n: int) -> list[str]:
    return [m.content for m in reasoning.prompts[n].tool_exchange if m.role == "tool"]


async def test_a_check_then_an_admitted_submit_is_the_build(tmp_path: Path) -> None:
    data = tiny()
    reasoning = ScriptedReasoning([Round([call("check", script=TINY)]), Round([submit()])])
    admit = FakeAdmit([data])

    result = await build(reasoning, tmp_path, admit)

    assert isinstance(result, Admitted)
    assert (result.script, result.say, result.rounds, result.rejections) == (TINY, SAY, 2, 0)
    assert result.data == data
    assert result.tools == {"check": 1, "submit": 1}
    assert result.output_tokens == 1000
    first, second = reasoning.prompts
    assert first.tool_exchange == []
    asked, *answered = second.tool_exchange
    assert (asked.role, asked.content) == ("assistant", "")
    assert [c.function.name for c in asked.tool_calls] == ["check"]
    assert [m.role for m in answered] == ["tool"]
    assert [m.tool_call_id for m in answered] == [c.id for c in asked.tool_calls]
    assert answered[0].content.startswith("clean: 2 steps")
    assert answered[0].content.endswith(CLEAN_NEXT)
    assert reasoning.settings == [(BUILDER_TOOLS, "high", "auto", MODEL)] * 2
    [(script, say, previous)] = admit.calls
    assert (script, say, previous) == (parse_script(TINY), SAY, None)
    [config] = admit.configs
    assert config.out.parent == tmp_path
    assert config.out.name.startswith("look-")


async def test_a_submit_passes_the_brief_count_to_admission(tmp_path: Path) -> None:
    reasoning = ScriptedReasoning([Round([submit()])])
    admit = FakeAdmit([tiny()])

    assert isinstance(await build(reasoning, tmp_path, admit), Admitted)
    assert len(SCENE.steps) == 3
    assert admit.steps == [3]


async def test_the_builder_offers_custom_pieces_only_when_allowed(tmp_path: Path) -> None:
    [custom_line] = [
        line for line in CARDS.with_custom().index_lines() if line.startswith("block custom ")
    ]
    card = CARDS.with_custom().docs("custom")
    asked = [call("check", script=CUSTOM_SCENE)]

    allowed = ScriptedReasoning([Round(asked), Round([submit()])])
    admit = FakeAdmit([tiny()])
    assert isinstance(await build(allowed, tmp_path, admit, allow_custom=True), Admitted)
    assert custom_line in allowed.prompts[0].system
    assert card in allowed.prompts[0].system
    [check] = replies(allowed, 1)
    assert check.startswith("clean: 1 steps")
    assert admit.allowed == [True]

    plain = ScriptedReasoning([Round(asked), Round([submit()])])
    admit = FakeAdmit([tiny()])
    assert isinstance(await build(plain, tmp_path, admit), Admitted)
    assert "block custom " not in plain.prompts[0].system
    assert card not in plain.prompts[0].system
    [check] = replies(plain, 1)
    assert "custom" in check and not check.startswith("clean")
    assert admit.allowed == [False]


async def test_the_token_cap_is_the_whole_build(tmp_path: Path) -> None:
    reasoning = ScriptedReasoning([Round([call("check", script=TINY)]), Round([submit()])])

    result = await build(reasoning, tmp_path, FakeAdmit([tiny()]))

    assert isinstance(result, Admitted)
    assert reasoning.max_tokens == [128000, 127500]


async def test_one_rejection_goes_back_and_a_second_ends_the_build(tmp_path: Path) -> None:
    first = Rejection(item=2, problems=["step 2 shows no visible change on the board"])
    second = Rejection(item=5, problems=["p sits outside the axes at step 2"])
    reasoning = ScriptedReasoning([Round([submit()]), Round([submit()])])

    result = await build(reasoning, tmp_path, FakeAdmit([first, second]))

    assert result == f"scene: error: rejected twice: {second.render()}"
    [reply] = replies(reasoning, 1)
    assert first.render() in reply
    assert "One more rejection ends the build" in reply


async def test_an_admission_after_one_rejection_counts_the_repair(tmp_path: Path) -> None:
    rejection = Rejection(item=2, problems=["step 2 shows no visible change on the board"])
    reasoning = ScriptedReasoning([Round([submit()]), Round([submit()])])

    result = await build(reasoning, tmp_path, FakeAdmit([rejection, tiny()]))

    assert isinstance(result, Admitted)
    assert result.rejections == 1


async def test_a_submit_that_does_not_parse_is_a_rejection_without_admission(
    tmp_path: Path,
) -> None:
    reasoning = ScriptedReasoning([Round([submit(script="p =")]), Round([submit()])])
    admit = FakeAdmit([tiny()])

    result = await build(reasoning, tmp_path, admit)

    assert isinstance(result, Admitted)
    assert result.rejections == 1
    assert len(admit.calls) == 1
    [reply] = replies(reasoning, 1)
    assert "line 1" in reply


async def test_a_submit_with_two_say_lines_never_reaches_admission(tmp_path: Path) -> None:
    reasoning = ScriptedReasoning([Round([submit(say=SAY[:2])]), Round([submit()])])
    admit = FakeAdmit([tiny()])

    result = await build(reasoning, tmp_path, admit)

    assert isinstance(result, Admitted)
    assert result.rejections == 0
    assert [say for _, say, _ in admit.calls] == [SAY]
    [reply] = replies(reasoning, 1)
    assert reply.startswith("say: ")


async def test_bad_arguments_and_unknown_tools_are_answered_and_the_loop_goes_on(
    tmp_path: Path,
) -> None:
    reasoning = ScriptedReasoning(
        [Round([("check", "{not json"), call("draw", what="ax")]), Round([submit()])]
    )

    result = await build(reasoning, tmp_path, FakeAdmit([tiny()]))

    assert isinstance(result, Admitted)
    bad, unknown = replies(reasoning, 1)
    assert "not valid JSON" in bad
    assert "unknown tool draw" in unknown


async def test_a_docs_call_gets_the_unknown_tool_reply(tmp_path: Path) -> None:
    reasoning = ScriptedReasoning([Round([call("docs", kind="plot")]), Round([submit()])])

    result = await build(reasoning, tmp_path, FakeAdmit([tiny()]))

    assert isinstance(result, Admitted)
    [reply] = replies(reasoning, 1)
    assert reply == "unknown tool docs; the tools are check, look and submit"


def messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records]


@pytest.mark.parametrize(
    ("rounds", "limit", "expected"),
    [
        (
            [Round([call("check", script=TINY)]), Round([call("check", script=TINY)])],
            2,
            "scene: error: no admitted submit in 2 rounds",
        ),
        (
            [Round([submit()], finish="length")],
            6,
            "scene: error: truncated at 128000 output tokens",
        ),
        ([Round([], finish="stop", prose="Here is the scene.")], 6, "scene: error: no tool call"),
        ([Round([], finish="stop")], 6, "scene: error: empty reply"),
        (
            [Round([call("check", script=TINY)], tokens=128000)],
            6,
            "scene: error: spent the 128000 output tokens",
        ),
    ],
    ids=["rounds", "truncated", "no_tool_call", "empty", "budget"],
)
async def test_each_failure_is_an_error_string_and_one_log_line(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    rounds: list[Round],
    limit: int,
    expected: str,
) -> None:
    reasoning = ScriptedReasoning(rounds)

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        result = await build(reasoning, tmp_path, FakeAdmit([]), rounds=limit)

    assert result == expected
    logged = messages(caplog)
    assert len([m for m in logged if "builder.failed reason=" in m]) == 1
    assert len([m for m in logged if m.startswith("builder.round ")]) == len(rounds)


@pytest.mark.parametrize(
    ("ending", "tail"),
    [
        (_delta_frame({}, "stop") + USAGE_FRAME, "tokens=3 finish=stop ran_out=False"),
        (_delta_frame({}, "stop"), "tokens=0 finish=stop ran_out=True"),
        (_delta_frame({}, "length") + USAGE_FRAME, "tokens=3 finish=length ran_out=True"),
    ],
    ids=["stop_with_usage", "stop_without_usage", "length_with_usage"],
)
async def test_a_round_line_ends_with_whether_it_ran_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, ending: str, tail: str
) -> None:
    client = ReasoningClient(_settings(), http_client=_raw_client(ending + DONE, []))

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        await build(client, tmp_path, FakeAdmit([]))
    await client.aclose()

    assert [m for m in messages(caplog) if m.startswith("builder.round ")] == [
        f"builder.round n=1 calls=0 {tail}"
    ]


async def test_a_build_past_its_timeout_ends_the_round_in_flight(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    reasoning = ScriptedReasoning(
        [Round([call("check", script=TINY)]), Round([submit()], hang=True)]
    )

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        result = await build(reasoning, tmp_path, FakeAdmit([]), timeout_s=0.05)

    assert result == "scene: error: timed out after 0.05s"
    logged = messages(caplog)
    assert [m for m in logged if m.startswith("builder.failed ")] == [
        "builder.failed reason=timeout"
    ]
    assert [m for m in logged if m.startswith("builder.round ")] == [
        "builder.round n=1 calls=1 tokens=500 finish=tool_calls ran_out=False"
    ]
    assert [stream.closed for stream in reasoning.streams] == [True, True]


async def test_a_timeout_during_a_look_is_the_timeout_string(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    refusing(monkeypatch, signal.SIGKILL)

    async def blocked(scene: SceneData, *, samples: LookSamples, config: LookConfig) -> LookResult:
        return await look(scene, samples=samples, config=config, command=BLOCKED)

    monkeypatch.setattr(builder, "look", blocked)
    reasoning = ScriptedReasoning([Round([look_call()])])
    configured = settings(tmp_path, timeout_s=0.5)
    configured = configured.model_copy(
        update={"look": configured.look.model_copy(update={"timeout_s": 30.0})}
    )

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        result = await run_build(
            reasoning,
            "Gradient descent",
            "Knows derivatives.",
            SCENE,
            None,
            None,
            settings=configured,
            catalogue=CARDS,
            theme=THEME,
            admit_fn=FakeAdmit([]),
        )

    assert result == "scene: error: timed out after 0.5s"
    assert [m for m in messages(caplog) if m.startswith("builder.failed ")] == [
        "builder.failed reason=timeout"
    ]


async def test_the_logs_carry_counts_and_never_script_or_say_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    reasoning = ScriptedReasoning([Round([call("check", script=TINY)]), Round([submit()])])

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        result = await build(reasoning, tmp_path, FakeAdmit([tiny()]))

    assert isinstance(result, Admitted)
    logged = messages(caplog)
    assert "builder.round n=1 calls=1 tokens=500 finish=tool_calls ran_out=False" in logged
    assert "builder.round n=2 calls=1 tokens=500 finish=tool_calls ran_out=False" in logged
    assert any(m.startswith("builder.admitted ") for m in logged)
    assert not [m for m in logged if "x^2" in m or "bowl" in m]


async def test_each_tool_call_logs_one_tool_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    reasoning = ScriptedReasoning(
        [Round([call("check", script=TINY), call("check", script=TINY)]), Round([submit()])]
    )

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        await build(reasoning, tmp_path, FakeAdmit([tiny()]))

    tools = [m for m in messages(caplog) if m.startswith("builder.tool ")]
    assert len(tools) == 3
    assert tools[0].startswith("builder.tool round=1 tool=check ms=")
    assert tools[1].startswith("builder.tool round=1 tool=check ms=")
    assert tools[2].startswith("builder.tool round=2 tool=submit ms=")
    assert not [m for m in messages(caplog) if m.startswith("builder.repaired ")]


async def test_each_repaired_call_logs_one_repaired_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    reasoning = ScriptedReasoning([Round([call("check", script=BUSY)]), Round([submit()])])

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        await build(reasoning, tmp_path, FakeAdmit([tiny()]))

    logged = [m for m in messages(caplog) if m.startswith(("builder.tool ", "builder.repaired "))]
    assert len(logged) == 3
    assert logged[0].startswith("builder.tool round=1 tool=check ms=")
    assert logged[1] == "builder.repaired round=1 tool=check kinds=defer"
    assert logged[2].startswith("builder.tool round=2 tool=submit ms=")


async def test_a_regrouped_check_logs_the_group_kind(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    reasoning = ScriptedReasoning([Round([call("check", script=OVER)]), Round([submit()])])

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        await build(reasoning, tmp_path, FakeAdmit([tiny()]))

    logged = [m for m in messages(caplog) if m.startswith("builder.repaired ")]
    assert logged == ["builder.repaired round=1 tool=check kinds=group"]


async def test_a_submit_admitted_after_repairs_keeps_the_repaired_script(tmp_path: Path) -> None:
    reasoning = ScriptedReasoning([Round([submit(script=BUSY)])])
    admit = FakeAdmit([tiny()])

    result = await build(reasoning, tmp_path, admit)

    assert isinstance(result, Admitted)
    [(script, _, _)] = admit.calls
    assert (result.repairs, result.rejections) == ([DEFER], 0)
    assert result.script == script_text(script)
    assert "step 3: pop p then write fm" in result.script.split("\n")


async def test_an_unrepaired_submit_keeps_the_model_text_verbatim(tmp_path: Path) -> None:
    text = "# the bowl and where the walk starts\n" + TINY
    reasoning = ScriptedReasoning([Round([submit(script=text)])])

    result = await build(reasoning, tmp_path, FakeAdmit([tiny()]))

    assert isinstance(result, Admitted)
    assert (result.script, result.repairs) == (text, [])


def off_axes() -> Rejection:
    problem = "lr high (lr at 1): p reaches x -2.00 past region stage at step 3"
    return Rejection(item=7, problems=[problem], causes=[PAST])


async def test_a_layout_repair_at_submit_is_not_a_rejection(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    reasoning = ScriptedReasoning([Round([submit(script=SIDE)])])
    admit = FakeAdmit([off_axes(), tiny()])

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        result = await build(reasoning, tmp_path, admit)

    assert isinstance(result, Admitted)
    assert (result.rejections, result.repairs) == (0, [WIDEN])
    first, second = [script_text(script).split("\n")[1] for script, _, _ in admit.calls]
    assert (first, second) == (SIDE.split("\n")[1], WIDENED)
    assert result.script == script_text(admit.calls[1][0])
    assert not [m for m in messages(caplog) if m.startswith("builder.rejected ")]
    assert "builder.repaired round=1 tool=submit kinds=widen" in messages(caplog)


async def test_a_submit_its_repairs_cannot_clear_counts_one_rejection(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    reasoning = ScriptedReasoning(
        [Round([submit(script=SIDE)]), Round([call("check", script=TINY)])]
    )
    admit = FakeAdmit([], always=off_axes())

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        result = await build(reasoning, tmp_path, admit, rounds=2)

    assert result == "scene: error: no admitted submit in 2 rounds"
    assert len(admit.calls) == 2
    [reply] = replies(reasoning, 1)
    assert reply.startswith(f"{REPAIRED_HEAD}\n{WIDEN}\n\n{off_axes().render()}")
    assert reply.endswith("Fix it and submit again. One more rejection ends the build.")
    rejected = [m for m in messages(caplog) if m.startswith("builder.rejected ")]
    assert rejected == ["builder.rejected item=7 count=1"]


async def test_widenings_stop_at_their_cap(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    reaches = [(-2.0, 1.6), (-4.0, 1.6), (-6.0, 1.6), (-8.0, 1.6)]
    growing = [
        off_axes().model_copy(update={"causes": [PAST.model_copy(update={"reach": {"x": reach}})]})
        for reach in reaches
    ]
    reasoning = ScriptedReasoning(
        [Round([submit(script=SIDE)]), Round([call("check", script=TINY)])]
    )
    admit = FakeAdmit(growing)

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        await build(reasoning, tmp_path, admit, rounds=2)

    assert len(admit.calls) == 1 + REPAIR_LOOKS_MAX == 3
    [reply] = replies(reasoning, 1)
    widened = "line 2: widened ax x from -3..2.5 to -5..2.5 to hold every value of lr"
    assert reply.startswith(f"{REPAIRED_HEAD}\n{WIDEN}\n{widened}\n\n{off_axes().render()}")
    rejected = [m for m in messages(caplog) if m.startswith("builder.rejected ")]
    assert rejected == ["builder.rejected item=7 count=1"]


CROWDED = Cause(code="crowded", step=1, region="side", crowding={"stage": 0.6, "side": 1.03})
MOVED = 'rule = math "x_1 = x_0 - 2 x_0" in stage'


def crowded_side(*causes: Cause) -> Rejection:
    problem = "region side is crowded to 1.03 at the end of step 1"
    return Rejection(item=2, problems=[problem], causes=list(causes))


async def test_a_move_that_leaves_its_region_crowded_is_undone(tmp_path: Path) -> None:
    reasoning = ScriptedReasoning([Round([submit(script=SIDE)])])
    admit = FakeAdmit([crowded_side(CROWDED, PAST), crowded_side(CROWDED), tiny()])

    result = await build(reasoning, tmp_path, admit)

    assert isinstance(result, Admitted)
    assert (result.repairs, result.rejections) == ([WIDEN], 0)
    sent = [script_text(script).split("\n") for script, _, _ in admit.calls]
    assert [lines[5] for lines in sent] == [SIDE.split("\n")[5], MOVED, SIDE.split("\n")[5]]
    assert [lines[1] for lines in sent] == [SIDE.split("\n")[1], SIDE.split("\n")[1], WIDENED]


async def test_an_undone_move_leaves_the_first_rejection_to_the_model(tmp_path: Path) -> None:
    reasoning = ScriptedReasoning(
        [Round([submit(script=SIDE)]), Round([call("check", script=TINY)])]
    )
    first = crowded_side(CROWDED)
    admit = FakeAdmit([first, crowded_side(CROWDED)])

    result = await build(reasoning, tmp_path, admit, rounds=2)

    assert result == "scene: error: no admitted submit in 2 rounds"
    assert len(admit.calls) == 2
    [reply] = replies(reasoning, 1)
    assert reply.startswith(first.render())
    assert REPAIRED_HEAD not in reply


async def test_a_refused_load_reaches_the_model_through_submit(tmp_path: Path) -> None:
    scene = compiled(TAYLOR)
    samples = look_samples(scene, CARDS, THEME)
    looked = await refused_load()(scene, samples=samples, config=look_config(tmp_path))
    rejection = incomplete_look(scene, looked)
    assert rejection is not None
    reasoning = ScriptedReasoning(
        [Round([submit(script=TAYLOR)]), Round([call("check", script=TINY)])]
    )
    admit = FakeAdmit([], always=rejection)

    result = await build(reasoning, tmp_path, admit, rounds=2)

    assert result == "scene: error: no admitted submit in 2 rounds"
    assert len(admit.calls) == 1
    [reply] = replies(reasoning, 1)
    assert reply.startswith(rejection.render())
    assert reply.startswith("Admission item 2 ")
    assert f"- error, line 4, column 1: {LOAD_REFUSED}" in reply


LEANING = [
    (
        'board full\nm = math "\\foo"\nb = box of [m]\nstep 1: write m; draw b',
        "line 2, column 11: \\foo is not in the math subset",
    ),
    (
        (
            'board full\nn = math "F = m a"\nm = math "\\foo" below n\nb = box of [n, m]\n'
            "step 1: write n; write m; draw b"
        ),
        "line 3, column 11: \\foo is not in the math subset",
    ),
    (
        (
            'ax = axes x 0..4 y 0..4 in nowhere\nw = vector_field "(1, 0)" on ax by 1\n'
            "step 1: draw ax; draw w"
        ),
        "line 1, column 1: there is no region nowhere on this board",
    ),
    (
        'ax = axes x 3..-3 y 0..4\nw = vector_field "(1, 0)" on ax by 1\nstep 1: draw ax; draw w',
        "line 2, column 1: w's by 1 is longer than ax's x range 3..-3, so no arrow fits",
    ),
    (
        "board full\ng = graph nodes [s, a] edges [(s, z)]\nb = box of [g]\nstep 1: draw g; draw b",
        "line 2, column 1: g's edge (s, z) names z, which is not one of its nodes",
    ),
]


@pytest.mark.parametrize(
    ("script", "error"), LEANING, ids=["box", "second", "axes", "reversed", "graph"]
)
async def test_a_script_leaning_on_a_refused_line_is_answered_not_raised(
    tmp_path: Path, script: str, error: str
) -> None:
    reasoning = ScriptedReasoning(
        [
            Round([call("check", script=script), look_call(script), submit(script)]),
            Round([call("check", script=TINY)]),
        ]
    )

    result = await run_build(
        reasoning,
        "Gradient descent",
        "Knows derivatives.",
        SCENE,
        None,
        None,
        settings=settings(tmp_path, 2),
    )

    assert result == "scene: error: no admitted submit in 2 rounds"
    checked, looked, submitted = replies(reasoning, 1)
    assert error in checked
    assert looked == checked
    assert submitted.startswith("Admission item 1 ")
    assert error in submitted


async def test_a_look_then_a_submit_of_the_same_script_repair_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    looked = off()
    monkeypatch.setattr(builder, "look", looked)
    reasoning = ScriptedReasoning([Round([look_call(script=SIDE)])])
    admit = FakeAdmit([tiny()])

    result = await build(reasoning, tmp_path, admit)

    assert isinstance(result, Admitted)
    [(script, _, _)] = admit.calls
    assert script_text(script).split("\n")[1] == WIDENED
    assert len(looked.asked) == 2
    assert (result.repairs, result.rejections, result.rounds) == ([WIDEN], 0, 1)
    assert result.script.split("\n")[1] == WIDENED


async def test_a_passing_look_is_submitted_in_its_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(builder, "look", FakeLook(ENDS3))
    reasoning = ScriptedReasoning([Round([look_call(script=TINY3, say=SAY)])])
    admit = FakeAdmit([tiny()])

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        result = await build(reasoning, tmp_path, admit)

    assert isinstance(result, Admitted)
    assert (result.script, result.say, result.rounds, result.rejections) == (TINY3, SAY, 1, 0)
    assert result.tools == {"look": 1, "submit": 1}
    assert admit.calls == [(parse_script(TINY3), SAY, None)]
    logged = messages(caplog)
    assert [m for m in logged if m.startswith("builder.auto_submit ")] == [
        "builder.auto_submit round=1"
    ]
    assert logged.index("builder.auto_submit round=1") < next(
        i for i, m in enumerate(logged) if m.startswith("builder.tool round=1 tool=look ")
    )


async def test_a_build_never_ends_on_prose_after_a_passing_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(builder, "look", FakeLook(ENDS3))
    reasoning = ScriptedReasoning([Round([look_call()]), Round([], prose="Done.")])

    result = await build(reasoning, tmp_path, FakeAdmit([tiny()]))

    assert isinstance(result, Admitted)
    assert len(reasoning.streams) == 1


async def test_a_passing_scene_with_wrong_say_lines_is_refused_and_not_submitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(builder, "look", FakeLook(ENDS3))
    four = [*SAY, "The point fades."]
    reasoning = ScriptedReasoning(
        [Round([look_call(say=four)]), Round([call("check", script=TINY3)])]
    )
    admit = FakeAdmit([tiny()])

    with caplog.at_level(logging.INFO, logger="tutor.motion.builder"):
        result = await build(reasoning, tmp_path, admit, rounds=2)

    assert result == "scene: error: no admitted submit in 2 rounds"
    [reply] = replies(reasoning, 1)
    count = "there are 4 say lines for 3 steps; write one say line per step"
    assert reply.endswith(
        "\n\n" + LOOK_REFUSED + "\n" + Rejection(item=3, problems=[count]).render()
    )
    assert reply.endswith(f"{LOOK_REFUSED}\nAdmission item 3 (say lines) failed:\n- {count}")
    assert admit.calls == []
    logged = messages(caplog)
    assert not [m for m in logged if m.startswith(("builder.rejected", "builder.auto_submit"))]


async def test_an_automatic_submit_refused_counts_one_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(builder, "look", FakeLook(ENDS3))
    first = Rejection(item=4, problems=["step 2 does not restore to its end state"])
    second = Rejection(item=4, problems=["step 3 does not restore to its end state"])
    reasoning = ScriptedReasoning([Round([look_call()]), Round([look_call()])])
    admit = FakeAdmit([first, second])

    result = await build(reasoning, tmp_path, admit)

    assert result == f"scene: error: rejected twice: {second.render()}"
    assert len(admit.calls) == 2
    [reply] = replies(reasoning, 1)
    fix = "Fix it and submit again. One more rejection ends the build."
    assert reply.endswith(f"\n\n{LOOK_PASS}\n{AUTO_SUBMITTED}\n{first.render()}\n{fix}")
    assert reply.count(LOOK_PASS) == 1
    assert AUTO_SUBMITTED == (
        "The library submitted this script with these say lines, and admission refused it:"
    )


async def test_a_long_refused_auto_submit_keeps_its_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(builder, "look", FakeLook(ENDS3))
    monkeypatch.setattr(builder, "look_text", lambda *args: "x" * (REPLY_MAX_CHARS + 500))
    rejection = Rejection(item=4, problems=["step 2 does not restore to its end state"])
    reasoning = ScriptedReasoning([Round([look_call()]), Round([call("check", script=TINY3)])])

    result = await build(reasoning, tmp_path, FakeAdmit([rejection]), rounds=2)

    assert result == "scene: error: no admitted submit in 2 rounds"
    [reply] = replies(reasoning, 1)
    fix = "Fix it and submit again. One more rejection ends the build."
    assert len(reply) <= REPLY_MAX_CHARS
    assert reply.startswith("xxx")
    assert reply.endswith(f"...\n\n{LOOK_PASS}\n{AUTO_SUBMITTED}\n{rejection.render()}\n{fix}")


async def test_a_refused_look_is_never_submitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(builder, "look", FakeLook([], errors=["the look check timed out"]))
    reasoning = ScriptedReasoning([Round([look_call()]), Round([call("check", script=TINY3)])])
    admit = FakeAdmit([tiny()])

    result = await build(reasoning, tmp_path, admit, rounds=2)

    assert result == "scene: error: no admitted submit in 2 rounds"
    assert admit.calls == []
    [reply] = replies(reasoning, 1)
    assert LOOK_REFUSED + "\nAdmission item 2" in reply
    assert AUTO_SUBMITTED not in reply


async def test_the_previous_scene_reaches_the_prompt_and_admission(tmp_path: Path) -> None:
    data = tiny()
    reasoning = ScriptedReasoning([Round([submit()])])
    admit = FakeAdmit([data])

    result = await build(reasoning, tmp_path, admit, previous_script=TINY, previous=data)

    assert isinstance(result, Admitted)
    assert "Previous scene's script:\n" + TINY in reasoning.prompts[0].user_text
    [(_, _, previous)] = admit.calls
    assert previous == data


async def test_build_scene_wraps_an_admitted_build_into_a_built_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = descent_data()
    record: list[tuple[str | None, SceneData | None, str]] = []

    async def fake_run_build(
        reasoning: object,
        subject: str,
        profile: str,
        scene: object,
        previous_script: str | None,
        previous: SceneData | None,
        error: str = "",
        **kwargs: object,
    ) -> Admitted:
        record.append((previous_script, previous, error))
        return Admitted(
            script=DESCENT,
            data=data,
            say=SAY,
            rounds=3,
            tools={"submit": 1},
            rejections=0,
            output_tokens=900,
        )

    monkeypatch.setattr(builder, "run_build", fake_run_build)
    before = BuiltScene(scene_id="axes", version=1, say=SAY, script=DESCENT, data=data)

    built = await build_scene(
        object(), "GD", "p", SCENE, before, "retry this", settings=settings(tmp_path), version=2
    )

    assert SCENE.id == "descent"
    assert built == BuiltScene(scene_id="descent", version=2, say=SAY, script=DESCENT, data=data)
    assert record == [(DESCENT, data, "retry this")]


async def test_build_scene_passes_an_error_string_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str | None, SceneData | None]] = []

    async def fake_run_build(
        reasoning: object,
        subject: str,
        profile: str,
        scene: object,
        previous_script: str | None,
        previous: SceneData | None,
        error: str = "",
        **kwargs: object,
    ) -> str:
        calls.append((previous_script, previous))
        return "scene: error: rejected twice: x"

    monkeypatch.setattr(builder, "run_build", fake_run_build)

    result = await build_scene(object(), "GD", "p", SCENE, None, settings=settings(tmp_path))

    assert result == "scene: error: rejected twice: x"
    assert calls == [(None, None)]


def env_file(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "builder.env"
    path.write_text(
        "REASONING_API_BASE=https://reasoning.invalid/v1\n"
        "REASONING_API_KEY=sk-test-not-a-real-key\n" + extra
    )
    return path


def test_builder_settings_come_from_the_configuration(tmp_path: Path) -> None:
    path = env_file(tmp_path, f"SCENE_MODEL={MODEL}\nSCENE_ROUNDS=9\nLOOK_DIR=/tmp/looks\n")

    found = builder_settings(Settings(_env_file=path))

    assert (found.model, found.rounds, found.max_tokens) == (MODEL, 9, 128000)
    assert found.look.out == Path("/tmp/looks")
    assert found.look.timeout_s == 120.0


def test_a_relative_look_dir_resolves_against_the_repo_root(tmp_path: Path) -> None:
    found = builder_settings(Settings(_env_file=env_file(tmp_path)))

    assert found.look.out == Path(builder.__file__).resolve().parents[2] / "scratch" / "look"
