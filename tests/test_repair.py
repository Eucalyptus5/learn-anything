from tests.motion_fakes import TINY
from tutor.motion.catalogue import CATALOGUE
from tutor.motion.check import compile_draft
from tutor.motion.language import parse_script, script_text
from tutor.motion.repair import Repair, rename_keywords, repair_compiled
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


def parsed(text: str) -> Script:
    script = parse_script(text)
    assert isinstance(script, Script), script
    return script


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
