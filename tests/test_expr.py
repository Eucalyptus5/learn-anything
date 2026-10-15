import json
import math
import re
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from tutor.motion.expr import (
    EXPR_MAX_CHARS,
    FUNCTIONS,
    Binary,
    Budget,
    Call,
    Compare,
    EvalError,
    Index,
    Name,
    Num,
    Tuple,
    Unary,
    depth,
    evaluate,
    expr_text,
    iterate,
    names,
    parse_expr,
    size,
)
from tutor.motion.language import LineError
from tutor.motion.schema import Expr

SOURCE = Path(__file__).resolve().parent.parent / "tutor" / "motion" / "expr.py"
CASES = json.loads((Path(__file__).parent / "data" / "motion" / "expr_cases.json").read_text())
TEXT_CASES = [case for case in CASES if "text" in case]
ITERATE_CASES = [case for case in CASES if "iterate" in case]
TREE_CASES = [case for case in CASES if case["tree"] is not None]


def n(value: float) -> Num:
    return Num(value=value)


def v(name: str) -> Name:
    return Name(id=name)


def parsed(text: str) -> object:
    result = parse_expr(text)
    assert not isinstance(result, LineError), result
    return result


def test_precedence_and_associativity() -> None:
    assert parsed("1 + 2 * 3") == Binary(
        op="+", left=n(1), right=Binary(op="*", left=n(2), right=n(3))
    )
    assert parsed("2 ^ 3 ^ 2") == Binary(
        op="^", left=n(2), right=Binary(op="^", left=n(3), right=n(2))
    )
    assert parsed("-x ^ 2") == Unary(op="-", arg=Binary(op="^", left=v("x"), right=n(2)))
    assert parsed("a - b - c") == Binary(
        op="-", left=Binary(op="-", left=v("a"), right=v("b")), right=v("c")
    )
    assert parsed("x < 3") == Compare(op="<", left=v("x"), right=n(3))
    assert parsed("xs[k + 1]") == Index(target=v("xs"), at=Binary(op="+", left=v("k"), right=n(1)))
    assert parsed("clamp(x, 0, 1)") == Call(fn="clamp", args=[v("x"), n(0), n(1)])
    assert parsed("2^-1") == Binary(op="^", left=n(2), right=Unary(op="-", arg=n(1)))


def test_the_three_expressions_of_the_spec_parse() -> None:
    assert isinstance(parsed("x^2 + 1"), Binary)
    assert isinstance(parsed("(u*cos(v), u*sin(v), u^2)"), Tuple)
    assert names(parsed("x - lr * 2*x")) == {"x", "lr"}


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("sinh(x)", "sinh"),
        ("clamp(x, 1)", "clamp"),
        ("x +* 2", "unexpected"),
        ("a < b < c", "unexpected"),
        ("(" * 20 + "1" + ")" * 20, "nest"),
        ("1+" * 100 + "1", "nest"),
        ("x" * (EXPR_MAX_CHARS + 1), str(EXPR_MAX_CHARS)),
        ("x @ 2", "unexpected"),
        ("1e999", "finite"),
        ("(1, 2, 3, 4, 5)", "items"),
    ],
)
def test_a_bad_expression_is_a_line_error_with_a_working_example(text: str, words: str) -> None:
    result = parse_expr(text)

    assert isinstance(result, LineError)
    assert words in result.problem
    assert not isinstance(parse_expr(result.example), LineError), result.example


@pytest.mark.parametrize("text", ["a" * 300 + "(1)", "a" * 300 + " + 1"], ids=["call", "name"])
def test_a_long_name_is_a_bounded_line_error(text: str) -> None:
    result = parse_expr(text)

    assert isinstance(result, LineError)
    assert len(result.problem) <= 300


def test_an_expression_of_exactly_the_character_cap_parses() -> None:
    exact = "0." + "1" * (EXPR_MAX_CHARS - 2)
    assert len(exact) == EXPR_MAX_CHARS

    assert isinstance(parse_expr(exact), Num)
    assert isinstance(parse_expr(exact + "1"), LineError)


def test_an_unknown_function_names_the_nearest_listed_one() -> None:
    result = parse_expr("sinh(x)")

    assert isinstance(result, LineError)
    assert result.example == "sin(x)"


def test_positions_count_from_the_quote_in_the_script() -> None:
    result = parse_expr("x +* 2", line=4, column=20)

    assert isinstance(result, LineError)
    assert (result.line, result.column) == (4, 24)


def test_names_size_and_depth_walk_the_tree() -> None:
    tree = parsed("x - lr * 2*x")

    assert names(tree) == {"x", "lr"}
    assert size(tree) == 7
    assert depth(tree) == 4


def test_every_function_has_a_bounded_arity() -> None:
    assert set(FUNCTIONS) == {
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "exp",
        "log",
        "sqrt",
        "abs",
        "sign",
        "floor",
        "ceil",
        "round",
        "atan2",
        "clamp",
        "min",
        "max",
        "sum",
        "len",
        "diff",
    }
    for low, high in FUNCTIONS.values():
        assert 1 <= low <= high <= 8


@pytest.mark.parametrize("case", TEXT_CASES, ids=[case["text"] for case in TEXT_CASES])
def test_every_fixture_case_parses_to_its_tree_and_evaluates_to_its_value(case: dict) -> None:
    tree = parsed(case["text"])
    assert tree.model_dump(mode="json") == case["tree"]

    budget = Budget(case.get("budget") or 10000)
    if case["error"] is None:
        assert evaluate(tree, case["env"], budget) == pytest.approx(
            case["value"], rel=1e-12, abs=1e-12
        )
    else:
        with pytest.raises(EvalError) as caught:
            evaluate(tree, case["env"], budget)
        assert caught.value.kind == case["error"]


@pytest.mark.parametrize(
    "case", ITERATE_CASES, ids=[case["iterate"]["next"] for case in ITERATE_CASES]
)
def test_every_fixture_recurrence_iterates_to_its_values(case: dict) -> None:
    spec = case["iterate"]
    step = parsed(spec["next"])
    assert step.model_dump(mode="json") == case["tree"]

    env = dict(case["env"])
    budget = Budget(case.get("budget") or 10000)
    if case["error"] is None:
        assert iterate(spec["from"], step, spec["count"], env, budget) == pytest.approx(
            case["value"], rel=1e-12
        )
        assert env == case["env"]
    else:
        with pytest.raises(EvalError) as caught:
            iterate(spec["from"], step, spec["count"], env, budget)
        assert caught.value.kind == case["error"]


def test_the_shared_fixture_calls_every_allowed_function() -> None:
    called = set()
    pending = [case["tree"] for case in CASES]
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(node)
        elif isinstance(node, dict):
            if node["kind"] == "call":
                called.add(node["fn"])
            pending.extend(node.values())

    assert called == set(FUNCTIONS)


def test_the_budget_counts_every_node_entered() -> None:
    tree = parsed("x*x*x*x")

    assert evaluate(tree, {"x": 2}, Budget(7)) == 16
    with pytest.raises(EvalError) as caught:
        evaluate(tree, {"x": 2}, Budget(6))
    assert caught.value.kind == "cap"


def test_the_evaluator_never_hands_text_to_python() -> None:
    assert not re.search(r"(?<![\w.])(eval|exec|compile)\(|sympy|__import__", SOURCE.read_text())
    assert evaluate(parsed("pi"), {}, Budget(10)) == math.pi


@pytest.mark.parametrize(
    "case", TREE_CASES, ids=[case.get("text") or case["iterate"]["next"] for case in TREE_CASES]
)
def test_expr_text_round_trips_every_case(case: dict) -> None:
    tree = TypeAdapter(Expr).validate_python(case["tree"])

    assert parse_expr(expr_text(tree)) == tree


@pytest.mark.parametrize(
    ("text", "printed"),
    [
        ("x - lr*2*x", "x - lr * 2 * x"),
        ("(x + 1)^2", "(x + 1)^2"),
        ("-(x + 1)", "-(x + 1)"),
        ("a - (b - c)", "a - (b - c)"),
        ("(a - b) - c", "a - b - c"),
        ("-x^2", "-x^2"),
        ("(-x)^2", "(-x)^2"),
        ("sin(x)", "sin(x)"),
        ("xs[k + 1]", "xs[k + 1]"),
        ("(1, 2)", "(1, 2)"),
        ("x<=1", "x <= 1"),
    ],
)
def test_expr_text_adds_only_the_parentheses_precedence_needs(text: str, printed: str) -> None:
    assert expr_text(parsed(text)) == printed
