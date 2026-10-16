import pytest

from tests.motion_fakes import DESCENT, TINY
from tests.test_geometry import STACKED
from tutor.motion.admit import Cause
from tutor.motion.catalogue import CATALOGUE
from tutor.motion.check import compile_draft, compile_scene
from tutor.motion.language import parse_script, script_text
from tutor.motion.repair import (
    _REPAIRERS,
    Repair,
    Repaired,
    group_stages,
    rename_keywords,
    repair_compiled,
    repair_layout,
)
from tutor.motion.schema import Script
from tutor.motion.theme import THEME

TANGENT = """board side
ax = axes x -0.5..2.5 y 0..5 in stage
f = plot "x^2" on ax
p0 = point on f at 2
t = tangent of f at p0
rate = label "learning rate 0.1" on t
step 1: draw ax; draw f; pop p0
step 2: draw t then write rate"""

TANGENT_LINES = TANGENT.split("\n")

BUSY = """board side
ax = axes x -0.5..2.5 y 0..5 in stage
f = plot "x^2" on ax
rule = math "x_1 = x_0 - 2 x_0" in side
fm = math "f'(x) = 2x" below rule
p = point on f at 1.6
step 1: draw ax; draw f
step 2: write rule; write fm
step 3: pop p"""

BUSY_LINES = BUSY.split("\n")

LABELLED = """board side
ax = axes x -3..3 y 0..9 in stage
f = plot "x^2" on ax
p1 = point on f at 1
p2 = point on f at 2
p3 = point on f at -1
t = tangent of f at p1
l1 = label "one" on p1
l2 = label "two" on p2
l3 = label "minus one" on p3
step 1: draw ax; draw f
step 2: pop p1; pop p2; pop p3"""

FREE = """board side
ax = axes x -3..3 y 0..9 in stage
f = plot "x^2" on ax
p1 = point on f at -2 label "a"
p2 = point on f at -1 label "b"
p3 = point on f at 0 label "c"
p4 = point on f at 1 label "d"
p5 = point on f at 2 label "e"
p6 = point on f at 2.5 label "g"
m = math "y = x^2" in stage
step 1: draw ax; draw f
step 2: pop p1; pop p2; pop p3; pop p4; pop p5; pop p6
step 3: write m"""


OVER = """board compare
g = graph nodes [A, B, C, D] edges [(A, B), (A, C), (B, D), (C, D)] in left
q = queue items [A] in right
step 1: draw g; draw q then visit g, A
step 2: dequeue q then enqueue q, B then enqueue q, C then visit g, B then visit g, C
step 3: dequeue q then visit g, D; enqueue q, D"""

OVER_LINES = OVER.split("\n")


def parsed(text: str) -> Script:
    script = parse_script(text)
    assert isinstance(script, Script), script
    return script


def clean(script: Script) -> bool:
    _, problems = compile_scene(script, CATALOGUE, THEME)
    return not any(problem.severity == "error" for problem in problems)


def lines_of(script: Script) -> list[str]:
    return script_text(script).split("\n")


def errors(script: Script) -> list[str]:
    _, problems = compile_draft(script, CATALOGUE, THEME)
    return [problem.render() for problem in problems if problem.severity == "error"]


def test_a_keyword_name_is_renamed_where_it_names_the_object() -> None:
    text, repairs = rename_keywords(TANGENT, CATALOGUE)
    lines = text.split("\n")
    assert lines[5] == 'rate_1 = label "learning rate 0.1" on t'
    assert lines[7] == "step 2: draw t then write rate_1"
    assert [line for n, line in enumerate(lines) if n not in (5, 7)] == [
        line for n, line in enumerate(TANGENT_LINES) if n not in (5, 7)
    ]
    assert repairs == [
        Repair(
            kind="rename",
            line=6,
            text="line 6: renamed rate to rate_1, since rate is a word the grammar reads as a "
            "keyword",
        )
    ]
    assert errors(parsed(text)) == []


def test_a_key_spelled_like_the_name_stays_a_key() -> None:
    source = """rate = dial 0.5 range 0..1
jar = containers capacity 100 level 40 in stage
fill = flow into jar rate 6
step 1: draw jar; draw fill
step 2: turn rate to 0.8"""
    text, repairs = rename_keywords(source, CATALOGUE)
    lines = text.split("\n")
    assert lines[0] == "rate_1 = dial 0.5 range 0..1"
    assert lines[2] == "fill = flow into jar rate 6"
    assert lines[4] == "step 2: turn rate_1 to 0.8"
    assert [repair.line for repair in repairs] == [1]
    parsed(text)


def test_a_renamed_dial_is_renamed_inside_expressions() -> None:
    source = "\n".join(
        [
            *TANGENT_LINES[:3],
            "rate = dial 0.1 range 0..1 live",
            'p = point on f at "2 - 4*rate" label "next"',
            "step 1: draw ax; draw f; pop p",
        ]
    )
    text, _ = rename_keywords(source, CATALOGUE)
    lines = text.split("\n")
    assert lines[3] == "rate_1 = dial 0.1 range 0..1 live"
    assert lines[4] == 'p = point on f at "2 - 4 * rate_1" label "next"'
    assert errors(parsed(text)) == []


def test_a_new_name_skips_names_in_use() -> None:
    source = "\n".join([*TANGENT_LINES[:5], 'rate_1 = label "slope 4" on p0', *TANGENT_LINES[5:]])
    text, repairs = rename_keywords(source, CATALOGUE)
    lines = text.split("\n")
    assert lines[5] == 'rate_1 = label "slope 4" on p0'
    assert lines[6] == 'rate_2 = label "learning rate 0.1" on t'
    assert lines[8] == "step 2: draw t then write rate_2"
    assert [repair.text for repair in repairs] == [
        "line 7: renamed rate to rate_2, since rate is a word the grammar reads as a keyword"
    ]


def test_a_kept_keyword_name_is_left_alone() -> None:
    source = "\n".join([TANGENT_LINES[0], "keep rate from previous", *TANGENT_LINES[1:]])
    assert rename_keywords(source, CATALOGUE) == (source, [])


def test_a_reserved_name_is_renamed_on_the_parsed_script() -> None:
    source = "\n".join(
        [
            *TANGENT_LINES[:5],
            'accent = label "slope 4" on t',
            TANGENT_LINES[6],
            "step 2: draw t then write accent",
        ]
    )
    script = parsed(source)
    before = script.model_copy(deep=True)
    assert [problem.code for problem in compile_draft(script, CATALOGUE, THEME)[1]] == [
        "reserved_name"
    ]
    repaired = repair_compiled(script, CATALOGUE, THEME)
    assert script == before
    assert repaired.script.declarations[4].name == "accent_1"
    assert repaired.script.declarations[4].line == 6
    assert [t.name for t in repaired.script.steps[1].stages[1][0].targets] == ["accent_1"]
    assert errors(repaired.script) == []
    assert compile_draft(repaired.script, CATALOGUE, THEME)[0] is not None
    assert repaired.repairs == [
        Repair(
            kind="rename",
            line=6,
            text="line 6: renamed accent to accent_1, since accent names a region, a colour "
            "role, a function or a constant",
        )
    ]
    assert script_text(repaired.script).split("\n")[5] == 'accent_1 = label "slope 4" on t'


def test_a_clean_script_is_left_alone() -> None:
    script = parsed(TINY)
    repaired = repair_compiled(script, CATALOGUE, THEME)
    assert repaired.script == script
    assert repaired.repairs == []
    assert rename_keywords(TINY, CATALOGUE) == (TINY, [])


def test_a_region_word_stays_a_region() -> None:
    source = """board side
ax = axes x -3..3 y 0..9 in stage
f = plot "x^2" on ax
side = label "the curve" on f
m = math "y = x^2" in side
step 1: draw ax; draw f; write side
step 2: write m"""
    text, _ = rename_keywords(source, CATALOGUE)
    lines = text.split("\n")
    assert lines[3] == 'side_1 = label "the curve" on f'
    assert lines[4] == 'm = math "y = x^2" in side'
    assert lines[5] == "step 1: draw ax; draw f; write side_1"
    assert errors(parsed(text)) == []


def test_an_expression_parameter_is_not_renamed() -> None:
    source = """x = dial 0.5 range 0..2 live
ax = axes x -3..3 y 0..9
f = plot "x^2 + x" on ax
p = point on f at "2*x"
step 1: draw ax; draw f; pop p"""
    text, _ = rename_keywords(source, CATALOGUE)
    assert text.split("\n")[1:4] == [
        "ax = axes x -3..3 y 0..9",
        'f = plot "x^2 + x" on ax',
        'p = point on f at "2 * x_1"',
    ]
    assert errors(parsed(text)) == []


def test_a_slot_key_stays_a_slot_key() -> None:
    source = """ax = axes x -3..3 y 0..9
f = plot "x^2" on ax
rate = dial 0.1 range 0.01..0.5 live
use pattern curve_descent as d with curve f, grad "2*x*rate", start 2.6, rate rate
step 1: draw ax; draw f"""
    text, _ = rename_keywords(source, CATALOGUE)
    assert text.split("\n")[3] == (
        'use pattern curve_descent as d with curve f, grad "2 * x * rate_1", start 2.6, rate rate_1'
    )
    parsed(text)


def test_a_role_word_stays_a_role_after_a_reserved_rename() -> None:
    source = "\n".join(
        [
            *TANGENT_LINES[:5],
            'accent = label "slope 4" on t color accent',
            TANGENT_LINES[6],
            "step 2: draw t then write accent",
        ]
    )
    repaired = repair_compiled(parsed(source), CATALOGUE, THEME)
    assert script_text(repaired.script).split("\n")[5] == (
        'accent_1 = label "slope 4" on t color accent'
    )
    assert errors(repaired.script) == []


def pops(*sizes: int) -> str:
    names = iter(range(1, sum(sizes) + 1))
    groups = ["; ".join(f"pop p{next(names)}" for _ in range(size)) for size in sizes]
    return "step 2: " + " then ".join(groups)


def test_an_over_cap_step_is_joined_to_four_groups() -> None:
    text, repairs = group_stages(OVER)
    lines = text.split("\n")
    assert lines[4] == (
        "step 2: dequeue q; enqueue q, B then enqueue q, C then visit g, B then visit g, C"
    )
    assert lines[:4] + lines[5:] == OVER_LINES[:4] + OVER_LINES[5:]
    assert repairs == [
        Repair(
            kind="group",
            line=5,
            text="line 5: regrouped step 2 from 5 groups to 4, since a step holds at most 4 "
            "groups of at most 8 motions; motions joined by ; play together",
        )
    ]
    _, problems = compile_scene(parsed(text), CATALOGUE, THEME)
    assert [problem for problem in problems if problem.severity == "error"] == []


def test_eight_one_motion_groups_join_in_pairs() -> None:
    text, repairs = group_stages(pops(1, 1, 1, 1, 1, 1, 1, 1))
    assert (
        text == "step 2: pop p1; pop p2 then pop p3; pop p4 then pop p5; pop p6 then pop p7; pop p8"
    )
    assert [repair.kind for repair in repairs] == ["group"]


def test_the_smallest_adjacent_pair_joins_first() -> None:
    text, repairs = group_stages(pops(3, 1, 2, 1, 1))
    assert text == pops(3, 1, 2, 2)
    assert repairs[0].text.startswith("line 1: regrouped step 2 from 5 groups to 4,")


def test_a_group_over_eight_motions_is_split() -> None:
    text, repairs = group_stages(pops(9))
    assert text == pops(8, 1)
    assert text.endswith("pop p8 then pop p9")
    assert repairs[0].text.startswith("line 1: regrouped step 2 from 1 groups to 2,")


def test_a_step_that_cannot_fit_is_left_as_written() -> None:
    source = pops(8, 8, 8, 8, 8)
    assert group_stages(source) == (source, [])


def test_a_step_naming_a_pattern_instance_is_left() -> None:
    source = DESCENT.replace(
        "step 3: descend d over clause",
        "step 3: write m then descend d over clause then draw ax then draw f then write m",
    )
    created = source.replace("descend d over clause", "pop d_k")
    assert source != DESCENT
    assert group_stages(source) == (source, [])
    assert group_stages(created) == (created, [])


def test_a_script_within_the_caps_is_left_alone() -> None:
    assert group_stages(TINY) == (TINY, [])


def test_an_extra_major_object_moves_to_the_next_step() -> None:
    repaired = repair_compiled(parsed(BUSY), CATALOGUE, THEME)
    assert lines_of(repaired.script)[6:] == [
        "step 1: draw ax; draw f",
        "step 2: write rule",
        "step 3: pop p then write fm",
    ]
    assert repaired.script.steps[2].stages[1][0].line == 8
    assert clean(repaired.script)
    assert repaired.repairs == [
        Repair(
            kind="defer",
            line=8,
            text="line 8: moved write fm from step 2 to the end of step 3, so step 2 brings in "
            "one major object",
        )
    ]


def test_deferred_motions_keep_their_stages_and_take_their_labels() -> None:
    source = "\n".join(
        [
            *BUSY_LINES[:3],
            'g = plot "x + 1" on ax',
            'gl = label "line" on g',
            BUSY_LINES[5],
            "step 1: draw ax; draw f; draw g then write gl",
            "step 2: pop p",
        ]
    )
    repaired = repair_compiled(parsed(source), CATALOGUE, THEME)
    assert lines_of(repaired.script)[6:] == [
        "step 1: draw ax; draw f",
        "step 2: pop p then draw g then write gl",
    ]
    assert clean(repaired.script)
    assert [repair.kind for repair in repaired.repairs] == ["defer"]


def test_an_extra_major_object_in_the_last_step_stays() -> None:
    script = parsed("\n".join(BUSY_LINES[:8]))
    repaired = repair_compiled(script, CATALOGUE, THEME)
    assert repaired.script == script
    assert repaired.repairs == []
    [error] = errors(repaired.script)
    assert "step 2 brings in rule, fm" in error


def test_a_crowded_region_folds_a_label_into_its_owner() -> None:
    source = LABELLED + "\nstep 3: draw t then write l1; write l2; write l3"
    repaired = repair_compiled(parsed(source), CATALOGUE, THEME)
    lines = lines_of(repaired.script)
    assert lines[3] == 'p1 = point on f at 1 label "one"'
    assert not any(line.startswith("l1 =") for line in lines)
    assert lines[-1] == "step 3: draw t then write l2; write l3"
    assert clean(repaired.script)
    assert repaired.repairs == [
        Repair(
            kind="fold",
            line=8,
            text="line 8: folded label l1 into p1's label, so region stage holds at most 8 objects",
        )
    ]


def test_with_no_label_to_fold_a_free_object_moves() -> None:
    repaired = repair_compiled(parsed(FREE), CATALOGUE, THEME)
    assert lines_of(repaired.script)[9] == 'm = math "y = x^2" in side'
    assert repaired.script.declarations[8].line == 10
    assert clean(repaired.script)
    assert repaired.repairs == [
        Repair(
            kind="move",
            line=10,
            text="line 10: moved m from region stage to region side, so region stage holds at "
            "most 8 objects",
        )
    ]
    full = parsed(FREE.replace("board side", "board full"))
    assert repair_compiled(full, CATALOGUE, THEME).repairs == []


def test_a_fold_never_empties_a_step() -> None:
    source = LABELLED + "\nstep 3: draw t\nstep 4: write l1\nstep 5: write l2; write l3"
    repaired = repair_compiled(parsed(source), CATALOGUE, THEME)
    lines = lines_of(repaired.script)
    assert lines[3] == "p1 = point on f at 1"
    assert lines[4] == 'p2 = point on f at 2 label "two"'
    assert lines[-2:] == ["step 4: write l1", "step 5: write l3"]
    assert clean(repaired.script)
    assert repaired.repairs == [
        Repair(
            kind="fold",
            line=9,
            text="line 9: folded label l2 into p2's label, so region stage holds at most 8 objects",
        )
    ]


def test_one_focus_stays_and_the_accent_goes_from_the_rest() -> None:
    source = "\n".join(
        [
            *TANGENT_LINES[:4],
            "t = tangent of f at p0 color accent",
            's = label "slope 4" on t color accent',
            TANGENT_LINES[6],
            "step 2: draw t then write s",
        ]
    )
    repaired = repair_compiled(parsed(source), CATALOGUE, THEME)
    lines = lines_of(repaired.script)
    assert lines[4] == "t = tangent of f at p0 color accent"
    assert lines[5] == 's = label "slope 4" on t'
    assert clean(repaired.script)
    assert repaired.repairs == [
        Repair(
            kind="unfocus",
            line=6,
            text="line 6: dropped the accent colour from s, so step 2 ends with one object in "
            "focus",
        )
    ]


def test_a_second_highlight_is_dropped() -> None:
    source = "\n".join([*TANGENT_LINES[:5], TANGENT_LINES[6], "step 2: draw t then highlight f, t"])
    repaired = repair_compiled(parsed(source), CATALOGUE, THEME)
    assert lines_of(repaired.script)[-1] == "step 2: draw t then highlight f"
    assert clean(repaired.script)
    assert repaired.repairs == [
        Repair(
            kind="unfocus",
            line=7,
            text="line 7: dropped t from highlight in step 2, so step 2 ends with one object in "
            "focus",
        )
    ]


RESERVED_BUSY = "\n".join([*BUSY_LINES[:6], 'accent = math "y = x^2" in side', *BUSY_LINES[6:]])


def test_repairs_run_in_class_order_one_a_pass() -> None:
    repaired = repair_compiled(parsed(RESERVED_BUSY), CATALOGUE, THEME)
    assert [repair.kind for repair in repaired.repairs] == ["rename", "defer"]
    assert clean(repaired.script)


def test_the_loop_stops_at_its_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tutor.motion.repair.REPAIRS_MAX", 1)
    repaired = repair_compiled(parsed(RESERVED_BUSY), CATALOGUE, THEME)
    assert [repair.kind for repair in repaired.repairs] == ["rename"]
    assert any("step 2 brings in rule, fm" in error for error in errors(repaired.script))


def test_a_region_still_over_after_a_fold_folds_again() -> None:
    source = "\n".join(
        [
            *LABELLED.split("\n")[:10],
            "p4 = point on f at 0",
            "step 1: draw ax; draw f",
            "step 2: pop p1; pop p2; pop p3; pop p4",
            "step 3: draw t then write l1; write l2; write l3",
        ]
    )
    repaired = repair_compiled(parsed(source), CATALOGUE, THEME)
    assert [repair.line for repair in repaired.repairs] == [8, 9]
    assert lines_of(repaired.script)[-1] == "step 3: draw t then write l3"
    assert clean(repaired.script)


def test_every_extra_focus_goes_in_one_pass() -> None:
    source = "\n".join(
        [*TANGENT_LINES[:5], TANGENT_LINES[6], "step 2: draw t then highlight f, t, p0"]
    )
    repaired = repair_compiled(parsed(source), CATALOGUE, THEME)
    assert lines_of(repaired.script)[-1] == "step 2: draw t then highlight f"
    assert [repair.text.split(",")[0] for repair in repaired.repairs] == [
        "line 7: dropped p0 from highlight in step 2",
        "line 7: dropped t from highlight in step 2",
    ]
    assert clean(repaired.script)


def test_a_defer_past_four_stages_is_not_made() -> None:
    source = "\n".join([*BUSY_LINES[:8], "step 3: pop p then pulse p then pulse rule then pulse p"])
    script = parsed(source)
    repaired = repair_compiled(script, CATALOGUE, THEME)
    assert repaired.script == script
    assert repaired.repairs == []
    assert any("step 2 brings in rule, fm" in error for error in errors(repaired.script))


def test_a_highlight_whose_removal_empties_a_step_stays() -> None:
    source = "\n".join(
        [
            *TANGENT_LINES[:5],
            TANGENT_LINES[6],
            "step 2: draw t then highlight f",
            "step 3: highlight t",
        ]
    )
    script = parsed(source)
    repaired = repair_compiled(script, CATALOGUE, THEME)
    assert repaired.script == script
    assert repaired.repairs == []
    assert any("step 3 ends with f, t all in focus" in error for error in errors(script))


def test_a_kept_object_keeps_its_accent() -> None:
    source = "\n".join(
        [
            TANGENT_LINES[0],
            "keep s from previous",
            *TANGENT_LINES[1:4],
            "t = tangent of f at p0 color accent",
            's = label "slope 4" on t color accent',
            TANGENT_LINES[6],
            "step 2: draw t then write s",
        ]
    )
    script = parsed(source)
    repaired = repair_compiled(script, CATALOGUE, THEME)
    assert repaired.script == script
    assert repaired.repairs == []


HELD = "\n".join(
    [
        *TANGENT_LINES[:5],
        "step 1: draw ax; draw f; pop p0 then draw t then highlight t",
        "step 2: highlight f, t",
    ]
)


def test_a_repair_that_leaves_its_target_is_undone() -> None:
    script = parsed(HELD)
    repaired = repair_compiled(script, CATALOGUE, THEME)
    assert repaired.script == script
    assert repaired.repairs == []
    [error] = errors(repaired.script)
    assert "step 2 ends with f, t all in focus" in error


def test_a_script_seen_earlier_in_the_call_stops_the_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compiled: list[Script] = []

    def recorded(script: Script, *rest: object) -> object:
        compiled.append(script.model_copy(deep=True))
        return compile_draft(script, *rest)

    monkeypatch.setattr("tutor.motion.repair.compile_draft", recorded)
    script = parsed(HELD + "\nstep 3: pulse p0")
    repaired = repair_compiled(script, CATALOGUE, THEME)
    assert repaired.script == script
    assert repaired.repairs == []
    texts = [script_text(each) for each in compiled]
    assert len(texts) == len(set(texts)) == 2


def test_composition_repairs_run_one_idea_then_crowding_then_focus() -> None:
    source = "\n".join(
        [
            *LABELLED.split("\n")[:10],
            *BUSY_LINES[3:5],
            *LABELLED.split("\n")[10:],
            "step 3: draw t then write l1; write l2; write l3",
            "step 4: write rule; write fm",
            "step 5: highlight f, t",
        ]
    )
    script = parsed(source)
    assert [problem.code for problem in compile_draft(script, CATALOGUE, THEME)[1]] == [
        "crowded_region",
        "one_idea",
        "accent_focus",
    ]
    repaired = repair_compiled(script, CATALOGUE, THEME)
    assert [repair.kind for repair in repaired.repairs] == ["defer", "fold", "unfocus"]
    assert lines_of(repaired.script)[-2:] == [
        "step 4: write rule",
        "step 5: highlight f then write fm",
    ]
    assert clean(repaired.script)


def test_a_deferred_visit_moves_whole() -> None:
    source = """board side
m = math "a = b" in side
g = graph nodes [a, b] edges [(a, b)] in stage
step 1: write m; draw g then visit g, a
step 2: visit g, b"""
    repaired = repair_compiled(parsed(source), CATALOGUE, THEME)
    assert lines_of(repaired.script)[3:] == [
        "step 1: write m",
        "step 2: visit g, b then draw g then visit g, a",
    ]
    assert clean(repaired.script)
    assert [repair.kind for repair in repaired.repairs] == ["defer"]


def test_a_fold_leaves_an_item_named_like_the_label() -> None:
    source = "\n".join(
        [
            *LABELLED.split("\n")[:10],
            "q = queue items [a] in side",
            *LABELLED.split("\n")[10:],
            "step 3: draw t then write l1; write l2; write l3",
            "step 4: draw q then enqueue q, l1",
        ]
    )
    repaired = repair_compiled(parsed(source), CATALOGUE, THEME)
    assert lines_of(repaired.script)[-2:] == [
        "step 3: draw t then write l2; write l3",
        "step 4: draw q then enqueue q, l1",
    ]
    assert clean(repaired.script)
    assert [repair.kind for repair in repaired.repairs] == ["fold"]


def test_a_composition_repair_that_breaks_the_compile_is_undone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken = parsed(BUSY.replace("step 3: pop p", "step 3: pop ghost"))
    repair = Repair(kind="defer", line=8, text="line 8: moved write fm")
    monkeypatch.setitem(_REPAIRERS, "one_idea", lambda *_: (broken, [repair]))
    script = parsed(BUSY)
    repaired = repair_compiled(script, CATALOGUE, THEME)
    assert repaired.script == script
    assert repaired.repairs == []


SIDE = """board side
ax = axes x 0..2.5 y 0..5 in stage
f = plot "x^2" on ax
lr = dial 0.1 range 0.05..1 live
p = point on f at "2 - 4*lr"
rule = math "x_1 = x_0 - 2 x_0" in side
fm = math "f'(x) = 2x" below rule
step 1: draw ax; draw f
step 2: pop p then write rule
step 3: write fm"""

SIDE_LINES = SIDE.split("\n")

OFF = Cause(code="off_axes", step=3, axes="ax", dial="lr", value=1.0, reach={"x": (-2.0, 2.0)})
CROWDED = Cause(code="crowded", step=1, region="side", crowding={"stage": 0.6, "side": 1.03})
MOVED = 'rule = math "x_1 = x_0 - 2 x_0" in stage'


def layout(text: str, causes: list[Cause], done: list[Repair] | None = None) -> Repaired | None:
    script = parsed(text)
    before = script.model_copy(deep=True)
    repaired = repair_layout(script, causes, CATALOGUE, THEME, done or [])
    assert script == before
    return repaired


def test_widening_covers_the_reach_with_a_margin() -> None:
    repaired = layout(SIDE, [OFF])
    assert repaired is not None
    assert lines_of(repaired.script) == [
        SIDE_LINES[0],
        "ax = axes x -3..2.5 y 0..5 in stage",
        *SIDE_LINES[2:],
    ]
    assert repaired.repairs == [
        Repair(
            kind="widen",
            line=2,
            text="line 2: widened ax x from 0..2.5 to -3..2.5 to hold every value of lr",
        )
    ]
    assert clean(repaired.script)


def test_widening_without_a_dial_holds_every_point() -> None:
    cause = Cause(code="off_axes", step=2, axes="ax", reach={"x": (0.5, 3.0)})
    repaired = layout(SIDE, [cause])
    assert repaired is not None
    assert lines_of(repaired.script)[1] == "ax = axes x 0..3.5 y 0..5 in stage"
    assert [repair.text for repair in repaired.repairs] == [
        "line 2: widened ax x from 0..2.5 to 0..3.5 to hold every point on it"
    ]


def test_a_third_widening_of_one_axes_is_refused() -> None:
    once = Repair(kind="widen", line=2, text="line 2: widened ax x from 0..2.5 to -3..2.5")
    assert layout(SIDE, [OFF], [once, once]) is None
    repaired = layout(SIDE, [OFF], [once])
    assert repaired is not None
    assert repaired.repairs[0] == once
    assert [repair.kind for repair in repaired.repairs] == ["widen", "widen"]


def test_both_axes_widen_in_one_repair_and_count_twice() -> None:
    cause = OFF.model_copy(update={"reach": {"x": (-2.0, 2.0), "y": (-1.0, 4.0)}})
    repaired = layout(SIDE, [cause])
    assert repaired is not None
    assert lines_of(repaired.script)[1] == "ax = axes x -3..2.5 y -2..5 in stage"
    assert [repair.text for repair in repaired.repairs] == [
        "line 2: widened ax x from 0..2.5 to -3..2.5 to hold every value of lr",
        "line 2: widened ax y from 0..5 to -2..5 to hold every value of lr",
    ]
    once = Repair(kind="widen", line=2, text="line 2: widened ax x from 0..2.5 to -3..2.5")
    assert layout(SIDE, [cause], [once]) is None


def test_a_plot_with_its_own_span_widens_in_the_same_repair() -> None:
    source = SIDE.replace('f = plot "x^2" on ax', 'f = plot "x^2" on ax x 0..2')
    repaired = layout(source, [OFF])
    assert repaired is not None
    lines = lines_of(repaired.script)
    assert lines[1] == "ax = axes x -3..2.5 y 0..5 in stage"
    assert lines[2] == 'f = plot "x^2" on ax x -2.5..2'
    assert [repair.text for repair in repaired.repairs] == [
        "line 2: widened ax x from 0..2.5 to -3..2.5 to hold every value of lr",
        "line 3: widened f x from 0..2 to -2.5..2 to hold every value of lr",
    ]
    assert lines[3] == "lr = dial 0.1 range 0.05..1 live"
    assert clean(repaired.script)


def test_a_crowded_region_moves_its_last_free_object() -> None:
    repaired = layout(SIDE, [CROWDED])
    assert repaired is not None
    lines = lines_of(repaired.script)
    assert lines == [*SIDE_LINES[:5], MOVED, *SIDE_LINES[6:]]
    assert repaired.script.declarations[4].line == 6
    assert repaired.repairs == [
        Repair(
            kind="move",
            line=6,
            text="line 6: moved rule from region side to region stage, since side was crowded to "
            "1.03 at step 1",
        )
    ]
    assert clean(repaired.script)


def test_a_restore_moves_out_of_its_crowded_region() -> None:
    cause = Cause(code="restore", step=2, region="side", crowding={"stage": 0.8, "side": 1.41})
    repaired = layout(SIDE, [cause])
    assert repaired is not None
    assert lines_of(repaired.script)[5:7] == [MOVED, SIDE_LINES[6]]
    assert repaired.repairs == [
        Repair(
            kind="move",
            line=6,
            text="line 6: moved rule from region side to region stage, since step 2 did not "
            "restore while side was crowded to 1.41",
        )
    ]


def test_a_full_board_has_nowhere_to_move() -> None:
    source = SIDE.replace("board side", "board full").replace("in side", "in stage")
    cause = CROWDED.model_copy(update={"region": "stage", "crowding": {"stage": 1.2}})
    assert layout(source, [cause]) is None


@pytest.mark.parametrize(
    "crowding", [{"stage": 0.2}, {"side": 1.03}], ids=["no_region", "no_target"]
)
def test_a_crowded_cause_without_crowding_for_its_regions_gives_none(
    crowding: dict[str, float],
) -> None:
    assert layout(SIDE, [CROWDED.model_copy(update={"crowding": crowding})]) is None


def test_a_cause_with_no_repair_gives_none() -> None:
    assert layout(SIDE, [OFF.model_copy(update={"axes": "bx"})]) is None


def test_the_first_cause_with_a_repair_is_applied() -> None:
    nothing = OFF.model_copy(update={"axes": "bx"})
    repaired = layout(SIDE, [nothing, CROWDED, OFF])
    assert repaired is not None
    assert [repair.kind for repair in repaired.repairs] == ["move"]
    assert lines_of(repaired.script)[1] == SIDE_LINES[1]


def test_a_kept_object_is_left_to_the_model() -> None:
    source = "\n".join([SIDE_LINES[0], "keep rule from previous", *SIDE_LINES[1:]])
    assert layout(source, [CROWDED]) is None


STACKED_LINES = STACKED.split("\n")
VISITED = Cause(code="label_on_block", step=5, region="right", crowding={"left": 0.2, "right": 0.2})
SKIP = VISITED.model_copy(update={"region": "left", "label": "skip"})


def test_a_label_on_a_block_folds_its_label_block() -> None:
    repaired = layout(STACKED, [SKIP])
    assert repaired is not None
    lines = lines_of(repaired.script)
    assert lines[1] == STACKED_LINES[1] + ' label "skip"'
    assert not any(line.startswith("skip =") for line in lines)
    assert lines[-1] == "step 5: visit g, A"
    assert repaired.repairs == [
        Repair(
            kind="fold",
            line=6,
            text="line 6: folded label skip into g's label, so it no longer sits on another block",
        )
    ]
    assert clean(repaired.script)


def test_a_label_on_a_block_moves_when_nothing_folds() -> None:
    repaired = layout(STACKED, [VISITED])
    assert repaired is not None
    assert lines_of(repaired.script) == [
        *STACKED_LINES[:2],
        "q = queue items [A] in left",
        *STACKED_LINES[3:],
    ]
    assert repaired.repairs == [
        Repair(
            kind="move",
            line=3,
            text="line 3: moved q from region right to region left, since a label sat on another "
            "block in right at step 5",
        )
    ]
    assert clean(repaired.script)


def test_a_label_on_a_block_on_a_full_board_is_left_to_the_model() -> None:
    source = STACKED.replace("board compare", "board full")
    source = source.replace("in left", "in stage").replace("in right", "in stage")
    cause = VISITED.model_copy(update={"region": "stage", "crowding": {"stage": 0.2}})
    assert layout(source, [cause]) is None
