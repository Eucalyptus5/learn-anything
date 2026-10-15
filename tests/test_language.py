import re
from pathlib import Path

import pytest
from lark import Tree

from tests.motion_fakes import BFS, TINY
from tests.motion_fakes import DESCENT as PATTERN_DESCENT
from tutor.motion.language import (
    DEPTH_MAX,
    ERRORS_MAX,
    GRAMMAR_WORDS,
    MESSAGES,
    NEST_MAX,
    PARSER,
    SCRIPT_MAX_CHARS,
    SCRIPT_MAX_LINES,
    SETTING_KEYS,
    TAG_MESSAGES,
    LineError,
    parse_line,
    parse_script,
    parse_tag,
    script_text,
    tree_depth,
)
from tutor.motion.schema import (
    Board,
    ClearTag,
    Declaration,
    DrawTag,
    HandTag,
    LookTag,
    Number,
    OrbitTag,
    PointTag,
    Ref,
    SceneTag,
    Script,
    Seq,
    SetTag,
    SourceRefSlot,
    Span,
    StepLine,
    StepTag,
    TakeTag,
    Text,
)
from tutor.tags import TAG_MAX_CHARS

GRAMMAR = Path(__file__).resolve().parent.parent / "tutor" / "motion" / "line.lark"
EXAMPLES = sorted((GRAMMAR.parent / "examples").glob("*.motion"))

DESCENT = r"""
board side
# gradient descent on a parabola
ax = axes x -3..3 y 0..9 in stage
f = plot "x^2" on ax color primary
lr = dial 0.3 range 0.05..0.9 live
xs = iterate from 2.6 next "x - lr * 2*x" count 8
k = dial 0 range 0..7 by 1
p = point on f at xs[k] label "x_k"
t = tangent of f at p
rule = math "x_{k+1} = x_k - \eta f'(x_k)" in side
step 1: draw ax; draw f
step 2: pop p then write rule
step 3: walk k over clause; sweep t"""


def declaration(text: str) -> Declaration:
    result = parse_line(text)
    assert isinstance(result, Declaration), result
    return result


def step(text: str) -> StepLine:
    result = parse_line(text)
    assert isinstance(result, StepLine), result
    return result


def script(text: str) -> Script:
    result = parse_script(text)
    assert isinstance(result, Script), result
    return result


def errors(text: str) -> list[LineError]:
    result = parse_script(text)
    assert isinstance(result, list), result
    return result


def settings(decl: Declaration) -> dict:
    return {setting.key: setting.value for setting in decl.settings}


def verbs(line: StepLine) -> list[list[str]]:
    return [[motion.verb for motion in stage] for stage in line.stages]


def test_a_descent_script_parses_into_its_statements() -> None:
    parsed = script(DESCENT)
    decls = {decl.name: decl for decl in parsed.declarations}

    assert parsed.board == Board(line=2, name="side")
    assert [decl.name for decl in parsed.declarations] == [
        "ax",
        "f",
        "lr",
        "xs",
        "k",
        "p",
        "t",
        "rule",
    ]
    assert decls["ax"].kind == "axes"
    assert decls["ax"].line == 4
    assert settings(decls["ax"]) == {
        "x": Span(low=-3, high=3),
        "y": Span(low=0, high=9),
        "in": Ref(name="stage"),
    }
    assert decls["f"].value == Text(text="x^2", line=5, column=10)
    assert [setting.key for setting in decls["lr"].settings] == ["range", "live"]
    assert decls["lr"].settings[1].value is None
    assert decls["p"].settings[1].value == Ref(name="xs", index="k")
    assert decls["rule"].value.text == r"x_{k+1} = x_k - \eta f'(x_k)"
    assert [line.n for line in parsed.steps] == [1, 2, 3]
    assert verbs(parsed.steps[1]) == [["pop"], ["write"]]
    walk = parsed.steps[2].stages[0][0]
    assert walk.verb == "walk"
    assert walk.targets == [Ref(name="k")]
    assert walk.clause is True


def test_the_three_line_shapes_of_the_spec_parse() -> None:
    assert declaration("p = point on L at xs[k]").kind == "point"

    line = step("step 3: sweep tan; write rule over clause")
    assert line.n == 3
    assert verbs(line) == [["sweep", "write"]]
    assert [motion.clause for motion in line.stages[0]] == [False, True]

    assert parse_tag("set lr 0.9") == SetTag(dial="lr", value=Number(value=0.9))


def test_whitespace_key_order_and_optional_quotes_vary_freely() -> None:
    first = settings(declaration("p = point on L at xs[k] label x_k"))
    second = settings(declaration('  p=point   at xs[k]   on L label "x_k"  '))

    assert first["on"] == second["on"]
    assert first["at"] == second["at"]
    assert first["label"] == Ref(name="x_k")
    assert isinstance(second["label"], Text)
    assert second["label"].text == "x_k"


def test_semicolons_join_motions_and_then_orders_the_groups() -> None:
    line = step("step 1: draw ax; draw f then fade_in p; write rule then pulse p")

    assert verbs(line) == [["draw", "draw"], ["fade_in", "write"], ["pulse"]]


def test_numbers_ranges_lists_and_tuples_lex_apart() -> None:
    found = settings(
        declaration("g = graph nodes [a, b, c] edges [(a, b), (b, c)] x -3..3 y 0..9 size 1e-3")
    )

    assert found["x"] == Span(low=-3, high=3)
    assert found["y"] == Span(low=0, high=9)
    assert found["size"] == Number(value=0.001)
    assert found["nodes"] == Seq(kind="list", items=[Ref(name="a"), Ref(name="b"), Ref(name="c")])
    assert found["edges"].items[0] == Seq(kind="tuple", items=[Ref(name="a"), Ref(name="b")])


def test_a_keyword_never_matches_the_start_of_a_longer_word() -> None:
    for text, column in (
        ('f = plot "x^2" onn ax', 16),
        ("p = point on f at 1 sized 3", 21),
        ("t = tangent of f colr primary", 18),
    ):
        result = parse_line(text)
        assert isinstance(result, LineError), text
        assert result.column == column, text


def test_an_error_renders_its_line_and_column() -> None:
    found = errors('ax = axes x -3..3 y 0..9\n\nf = plot "x^2" onn ax\nstep 1: draw f')

    assert len(found) == 1
    error = found[0]
    assert (error.line, error.column) == (3, 16)
    assert error.render() == f"line 3, column 16: {error.problem}. Example: {error.example}"


def test_a_tag_error_counts_columns_from_the_opening_bracket() -> None:
    result = parse_tag("sett lr 0.9")

    assert isinstance(result, LineError)
    assert (result.line, result.column) == (1, 2)


def test_an_error_no_message_names_still_carries_a_working_example() -> None:
    for text in ("= = =", "p = point on f at (1, 2", "step 1: draw f [", "keep , from previous"):
        result = parse_line(text)
        assert isinstance(result, LineError), text
        assert result.problem, text
        assert result.column >= 1, text
        assert not isinstance(parse_line(result.example), LineError), text


def test_every_bad_line_is_reported_at_once_up_to_the_cap() -> None:
    found = errors("p =\nstep 1 draw p\nq = point on\nstep 1: draw q")
    assert [error.line for error in found] == [1, 2, 3]

    bad = "p ="
    assert len(errors("\n".join([bad] * (ERRORS_MAX - 1)))) == ERRORS_MAX - 1
    assert len(errors("\n".join([bad] * 40))) == ERRORS_MAX


def test_blank_lines_comments_and_carriage_returns_are_skipped() -> None:
    text = "\r\n# a comment\r\n  # note\r\nax = axes x -3..3 # trailing\r\n   \t\r\nstep 1: draw ax\r\n"

    parsed = script(text)

    assert [decl.name for decl in parsed.declarations] == ["ax"]


def test_the_script_shape_is_checked_on_the_line_it_breaks() -> None:
    six = "\n".join(f"step {n}: draw a" for n in range(1, 7))
    for text, line, words in (
        ("a = dial 1\nstep 1: draw a\nstep 3: draw a", 3, "out of order"),
        ("a = dial 1\nstep 2: draw a", 2, "out of order"),
        ("step 1: draw a\nb = dial 1", 2, "before the first step"),
        ("a = dial 1\nboard side\nstep 1: draw a", 2, "board"),
        ("keep a from previous\nkeep b from previous\nstep 1: draw a", 2, "keep"),
        ("a = dial 1", 2, "at least one step"),
        (six, 6, "at most 5"),
    ):
        found = errors(text)
        assert len(found) == 1, text
        assert found[0].line == line, text
        assert words in found[0].problem, text
        assert not isinstance(parse_line(found[0].example), LineError), text


CAPPED_EXAMPLE = "step 2: pop p; write m then turn lr to 0.5"
FIVE_GROUPS = "step 2: pop p then pop q then pop r then pop s then pop u"


def groups_over(n: int, count: int) -> str:
    return (
        f"step {n} holds {count} groups joined by then; a step holds at most 4, "
        "so join motions that can play together with ;"
    )


def test_a_step_over_four_groups_names_the_cap_the_step_and_the_count() -> None:
    refused = parse_line(FIVE_GROUPS, 7)

    assert refused == LineError(line=7, column=1, problem=groups_over(2, 5), example=CAPPED_EXAMPLE)


def test_a_group_over_eight_motions_names_the_cap_the_step_the_group_and_the_count() -> None:
    nine = "; ".join(f"pop a{k}" for k in range(1, 10))
    refused = parse_line(f"step 3: pop a then {nine}")

    assert refused == LineError(
        line=1,
        column=1,
        problem="in step 3, group 2 holds 9 motions; a group holds at most 8, so split it with then",
        example=CAPPED_EXAMPLE,
    )


def test_a_step_over_both_caps_names_its_groups() -> None:
    nine = "; ".join(f"pop a{k}" for k in range(1, 10))
    refused = parse_line(f"step 2: {nine} then pop q then pop r then pop s then pop u")

    assert isinstance(refused, LineError)
    assert refused.problem == groups_over(2, 5)


def test_other_lists_over_their_cap_keep_the_general_message() -> None:
    refused = parse_line("step 1: highlight a, b, c, d, e, f, g, h, i")

    assert isinstance(refused, LineError)
    assert refused.problem == "a list, a step or a line holds too many items"


def test_a_script_with_an_over_cap_step_reports_its_line() -> None:
    lines = TINY.rstrip("\n").split("\n")
    lines[-1] = FIVE_GROUPS

    found = errors("\n".join(lines))

    assert len(found) == 1
    assert found[0].line == len(lines)
    assert found[0].problem == groups_over(2, 5)


def test_a_source_reference_is_refused_in_a_script_and_kept_in_a_draw_tag() -> None:
    refused = parse_line("p = point on f at @r1")
    assert isinstance(refused, LineError)
    assert refused.column == 19

    tag = parse_tag("draw c = code of @r1")
    assert isinstance(tag, DrawTag)
    assert tag.declaration.settings[0].value == SourceRefSlot(id="r1")


def test_every_tag_parses_into_its_model() -> None:
    assert parse_tag("step 2") == StepTag(n=2)
    assert parse_tag("scene 3") == SceneTag(n=3)
    assert parse_tag("set lr 0.9 over clause") == SetTag(
        dial="lr", value=Number(value=0.9), clause=True
    )
    assert parse_tag("set v (1, 2)") == SetTag(
        dial="v", value=Seq(kind="tuple", items=[Number(value=1), Number(value=2)])
    )
    assert parse_tag("point p") == PointTag(target="p")
    assert parse_tag("look ax") == LookTag(target="ax")
    assert parse_tag("orbit") == OrbitTag(target=None)
    assert parse_tag("hand lr") == HandTag(dial="lr")
    assert parse_tag("take lr") == TakeTag(dial="lr")
    assert parse_tag("clear q") == ClearTag(target="q")


def test_a_draw_tag_carries_a_whole_declaration() -> None:
    tag = parse_tag('draw q = point on f at 1.5 label "q"')

    assert isinstance(tag, DrawTag)
    assert tag.declaration.name == "q"
    assert tag.declaration.kind == "point"
    assert [setting.key for setting in tag.declaration.settings] == ["on", "at", "label"]


def test_a_tag_over_the_character_cap_is_refused_before_parsing() -> None:
    exact = "set lr " + "9" * (TAG_MAX_CHARS - len("set lr "))
    assert len(exact) == TAG_MAX_CHARS
    assert isinstance(parse_tag(exact), SetTag)

    assert isinstance(parse_tag(exact + "9"), LineError)
    longer = parse_tag(exact + "9" * 100)
    assert isinstance(longer, LineError)
    assert str(TAG_MAX_CHARS) in longer.problem


def test_nesting_past_the_cap_is_refused_before_the_parser_and_the_transformer() -> None:
    def nested(depth: int) -> str:
        return "v = dial " + "[" * depth + "1" + "]" * depth

    assert isinstance(parse_line(nested(NEST_MAX)), Declaration)
    for depth in (NEST_MAX + 1, 5000):
        result = parse_line(nested(depth))
        assert isinstance(result, LineError), depth
        assert "nest" in result.problem, depth

    assert isinstance(parse_tag("set v " + "(" * 200), LineError)


def test_a_nesting_error_sits_at_the_bracket_that_crosses_the_cap() -> None:
    text = "x = dial " + "[" * (NEST_MAX + 1) + "1" + "]" * (NEST_MAX + 1)

    result = parse_line(text)

    assert isinstance(result, LineError)
    assert result.column == len("x = dial ") + NEST_MAX + 1


def test_tree_depth_walks_without_recursion() -> None:
    tree = Tree("a", [])
    for _ in range(5000):
        tree = Tree("a", [tree])

    assert tree_depth(tree) == 5001
    assert DEPTH_MAX < 5001


def test_a_script_over_the_character_cap_is_one_error() -> None:
    line = "a = dial 1 range 0..9 #x"
    assert len(line) == 24

    padded = line + "x" * 176
    lines = [padded] * 100
    text = "\n".join(lines)
    assert len(text) > SCRIPT_MAX_CHARS
    assert len(lines) <= SCRIPT_MAX_LINES
    assert isinstance(parse_line(padded), Declaration)

    found = errors(text)

    assert len(found) == 1
    assert found[0].line == 0
    assert f"{SCRIPT_MAX_CHARS} characters" in found[0].problem


def test_a_script_of_exactly_the_line_cap_parses_and_one_more_line_is_one_error() -> None:
    lines = ["# note"] * (SCRIPT_MAX_LINES - 2) + ["a = dial 1", "step 1: draw a"]
    assert len(lines) == SCRIPT_MAX_LINES

    assert isinstance(parse_script("\n".join(lines)), Script)
    found = errors("\n".join(["# note", *lines]))
    assert len(found) == 1
    assert found[0].line == 0
    assert f"{SCRIPT_MAX_LINES} lines" in found[0].problem


def test_a_number_that_is_not_finite_is_refused() -> None:
    result = parse_line("d = dial 1e999")

    assert isinstance(result, LineError)
    assert "finite" in result.problem


def test_the_parser_is_one_lalr_instance_with_the_contextual_lexer() -> None:
    options = PARSER.options

    assert options.parser == "lalr"
    assert options.lexer == "contextual"
    assert {"line", "tag"} <= set(options.start)
    assert options.propagate_positions is True


def test_the_parser_offers_the_expr_start() -> None:
    assert "expr" in PARSER.options.start


def test_the_setting_keys_are_the_key_rule_of_the_grammar() -> None:
    rule = re.search(r"^!key:.*(?:\n[ \t]+.*)*", GRAMMAR.read_text(), re.MULTILINE)
    assert rule is not None

    assert set(re.findall(r'"([a-z]+)"', rule.group(0))) == SETTING_KEYS
    for key in SETTING_KEYS:
        assert isinstance(parse_line(f"a = thing {key} 1"), Declaration), key


def test_reads_and_code_are_setting_keys_the_grammar_summary_names() -> None:
    summary = GRAMMAR.with_name("grammar.md").read_text()
    line = parse_line('w = custom reads [t, a] size (4, 2) code "(d) => []"')

    assert {"reads", "code"} <= SETTING_KEYS
    assert {"reads", "code"} <= set(re.findall(r"[a-z]+", summary))
    assert isinstance(line, Declaration)
    assert [s.key for s in line.settings] == ["reads", "size", "code"]
    assert isinstance(parse_line('m = math "a" in code'), Declaration)


@pytest.mark.parametrize("label", sorted(MESSAGES))
def test_every_message_is_what_its_bad_lines_produce_and_its_example_parses(label: str) -> None:
    message = MESSAGES[label]

    assert message.bad
    for text in message.bad:
        result = parse_line(text)
        assert isinstance(result, LineError), text
        assert (result.problem, result.example) == (message.problem, message.example), text
    assert not isinstance(parse_line(message.example), LineError)


@pytest.mark.parametrize("label", sorted(TAG_MESSAGES))
def test_every_tag_message_is_what_its_bad_tags_produce_and_its_example_parses(label: str) -> None:
    message = TAG_MESSAGES[label]

    assert message.bad
    for text in message.bad:
        result = parse_tag(text)
        assert isinstance(result, LineError), text
        assert (result.problem, result.example) == (message.problem, message.example), text
    assert message.example.startswith("<")
    assert message.example.endswith(">")
    assert not isinstance(parse_tag(message.example[1:-1]), LineError)


def test_an_error_names_its_line_and_column() -> None:
    message = MESSAGES["unknown_setting"]

    found = errors('ax = axes x -3..3 y 0..9\n\nf = plot "x^2" onn ax\nstep 1: draw f')

    assert found == [LineError(line=3, column=16, problem=message.problem, example=message.example)]
    assert found[0].render() == f"line 3, column 16: {message.problem}. Example: {message.example}"


def test_a_source_reference_in_a_script_names_the_live_tags() -> None:
    result = parse_line("p = point on f at @r1")

    assert isinstance(result, LineError)
    assert result.column == 19
    assert result.problem == MESSAGES["source_in_script"].problem


@pytest.mark.parametrize("name", ["rate", "label", "x", "next", "live", "then", "clause"])
def test_a_keyword_cannot_name_an_object(name: str) -> None:
    found = errors(f"{name} = dial 0.5 range 0..1\nstep 1: walk {name}")

    assert GRAMMAR_WORDS == {"then", "over", "clause", "previous", "pattern", "as", "with"}
    assert (found[0].line, found[0].column) == (1, 1)
    assert found[0].problem == (
        f"{name} is a word the grammar reads as a keyword; choose another name"
    )
    assert found[0].example == "p = point on f at 1.5"


def positionless(found: Script) -> object:
    def zeroed(node: object) -> object:
        if isinstance(node, dict):
            return {
                key: 0 if key in {"line", "column"} else zeroed(value)
                for key, value in node.items()
            }
        if isinstance(node, list):
            return [zeroed(item) for item in node]
        return node

    return zeroed(found.model_dump())


@pytest.mark.parametrize(
    "source",
    [*(path.read_text() for path in EXAMPLES), PATTERN_DESCENT, BFS, TINY],
    ids=[*(path.stem for path in EXAMPLES), "descent", "bfs", "tiny"],
)
def test_a_printed_script_parses_back_to_the_same_script(source: str) -> None:
    original = script(source)

    assert positionless(script(script_text(original))) == positionless(original)


def test_script_text_writes_one_statement_a_line_in_source_order() -> None:
    lines = [
        "board side",
        "ax = axes x -0.5..2.5 y 0..5 in stage",
        'f = plot "x^2" on ax label "f(x)"',
        "lr = dial 0.1 range 0..1 by 0.05 live",
        'xs = iterate from 2 next "x - lr*2*x" count 2',
        "p = point on f at xs[k]",
        "step 1: draw ax; draw f then pop p",
        "step 2: turn lr to 0.5 over clause",
    ]
    source = "\n".join([lines[0], "# the bowl", "", *lines[1:]])

    assert script_text(script(source)).splitlines() == lines


def test_a_use_line_keeps_its_place_among_declarations() -> None:
    lines = [
        "ax = axes x -3..3 y 0..9",
        'f = plot "x^2" on ax',
        "use pattern curve_descent as d with curve f, start 2.6",
        'm = math "x" below d_p',
        "step 1: draw ax",
    ]

    assert script_text(script("\n".join(lines))).splitlines() == lines


def test_numbers_print_in_their_shortest_form() -> None:
    for written, printed in [("2.0", "2"), ("0.05", "0.05"), ("-0.5", "-0.5"), ("1e-05", "1e-05")]:
        original = script(f"a = dial {written} range {written}..9\nstep 1: walk a")

        text = script_text(original)

        assert text.splitlines()[0] == f"a = dial {printed} range {printed}..9"
        assert positionless(script(text)) == positionless(original)

    source = "keep a, b from previous\ng = graph nodes [a, b] edges [(a, b)]\nstep 1: draw g"
    assert script_text(script(source)) == source
