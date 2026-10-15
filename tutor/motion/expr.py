import difflib
import itertools
import math
import operator
from collections.abc import Mapping
from typing import Literal

from lark import Transformer
from lark.exceptions import UnexpectedInput, VisitError
from pydantic import ValidationError

from tutor.motion.language import (
    DEPTH_MAX,
    PARSER,
    LineError,
    _invalid,
    _number,
    _Refused,
    nesting,
    tree_depth,
    unexpected,
)
from tutor.motion.schema import Binary, Call, Compare, Expr, Index, Name, Num, Tuple, Unary

EXPR_MAX_CHARS = 400
FUNCTIONS: dict[str, tuple[int, int]] = {
    "sin": (1, 1),
    "cos": (1, 1),
    "tan": (1, 1),
    "asin": (1, 1),
    "acos": (1, 1),
    "atan": (1, 1),
    "exp": (1, 1),
    "log": (1, 1),
    "sqrt": (1, 1),
    "abs": (1, 1),
    "sign": (1, 1),
    "floor": (1, 1),
    "ceil": (1, 1),
    "round": (1, 1),
    "atan2": (2, 2),
    "clamp": (3, 3),
    "min": (1, 8),
    "max": (1, 8),
    "sum": (1, 1),
    "len": (1, 1),
    "diff": (1, 1),
}
CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}

_NEST_MAX = 8
_NAME_SHOWN = 40
_EXAMPLE = "x - lr * 2*x"
_ARITHMETIC = {"+": operator.add, "-": operator.sub, "*": operator.mul}
_COMPARE = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}
_ONE = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
}

Env = Mapping[str, float | list[float]]


class EvalError(Exception):
    def __init__(
        self, kind: Literal["domain", "index", "nonfinite", "type", "name", "cap"]
    ) -> None:
        super().__init__(kind)
        self.kind = kind


class Budget:
    def __init__(self, steps: int) -> None:
        self.steps = steps
        self.spent = 0

    def spend(self, n: int = 1) -> None:
        self.spent += n
        if self.spent > self.steps:
            raise EvalError("cap")


class _Build(Transformer):
    def expr(self, children: list) -> Expr:
        return children[0]

    def num(self, children: list) -> Num:
        return Num(value=float(children[0]))

    def name(self, children: list) -> Name:
        return Name(id=str(children[0]))

    def negate(self, children: list) -> Unary:
        return Unary(op="-", arg=children[0])

    def power(self, children: list) -> Binary:
        return Binary(op="^", left=children[0], right=children[1])

    def sum(self, children: list) -> Binary:
        left, op, right = children
        return Binary(op=str(op), left=left, right=right)

    product = sum

    def comparison(self, children: list) -> Compare:
        left, op, right = children
        return Compare(op=str(op), left=left, right=right)

    def index(self, children: list) -> Index:
        return Index(target=children[0], at=children[1])

    def vector(self, children: list) -> Tuple:
        return Tuple(items=children)

    def call(self, children: list) -> Call:
        fn = str(children[0])
        args = children[1:]
        if fn not in FUNCTIONS:
            nearest = difflib.get_close_matches(fn, FUNCTIONS, n=1)
            raise _Refused(
                f"{fn[:_NAME_SHOWN]} is not a listed function",
                f"{nearest[0]}(x)" if nearest else "sin(x)",
            )
        low, high = FUNCTIONS[fn]
        if not low <= len(args) <= high:
            count = f"{low}" if low == high else f"{low} to {high}"
            raise _Refused(f"{fn} takes {count} arguments", f"{fn}({', '.join(['x'] * low)})")
        return Call(fn=fn, args=args)


def parse_expr(text: str, *, line: int = 0, column: int = 0) -> Expr | LineError:
    if len(text) > EXPR_MAX_CHARS:
        return LineError(
            line=line,
            column=column + EXPR_MAX_CHARS + 1,
            problem=f"an expression has at most {EXPR_MAX_CHARS} characters",
            example=_EXAMPLE,
        )
    if nesting(text, _NEST_MAX):
        return LineError(
            line=line,
            column=column + 1,
            problem=f"brackets nest at most {_NEST_MAX} deep",
            example=_EXAMPLE,
        )
    try:
        tree = PARSER.parse(text, start="expr")
    except UnexpectedInput as error:
        at = error.column if isinstance(error.column, int) and error.column > 0 else len(text) + 1
        return LineError(line=line, column=column + at, problem=unexpected(error), example=_EXAMPLE)
    if tree_depth(tree) > DEPTH_MAX:
        return LineError(
            line=line,
            column=column + 1,
            problem="the expression nests too deeply",
            example=_EXAMPLE,
        )
    try:
        return _Build().transform(tree)
    except VisitError as error:
        cause = error.orig_exc
        if isinstance(cause, _Refused):
            return LineError(
                line=line, column=column + 1, problem=cause.problem, example=cause.example
            )
        if isinstance(cause, ValidationError):
            return LineError(
                line=line, column=column + 1, problem=_invalid(cause), example=_EXAMPLE
            )
        raise


_LEVELS = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 4}


def _level(expr: Expr) -> int:
    if isinstance(expr, Compare):
        return 0
    if isinstance(expr, Binary):
        return _LEVELS[expr.op]
    if isinstance(expr, Unary):
        return 3
    return 5


def _at(expr: Expr, least: int) -> str:
    text = expr_text(expr)
    return f"({text})" if _level(expr) < least else text


def expr_text(expr: Expr) -> str:
    if isinstance(expr, Num):
        return _number(expr.value)
    if isinstance(expr, Name):
        return expr.id
    if isinstance(expr, Unary):
        return f"-{_at(expr.arg, 3)}"
    if isinstance(expr, Binary) and expr.op == "^":
        # power binds tighter than unary minus on its left but takes a whole unary on its right
        return f"{_at(expr.left, 5)}^{_at(expr.right, 3)}"
    if isinstance(expr, Binary):
        level = _LEVELS[expr.op]
        return f"{_at(expr.left, level)} {expr.op} {_at(expr.right, level + 1)}"
    if isinstance(expr, Compare):
        return f"{_at(expr.left, 1)} {expr.op} {_at(expr.right, 1)}"
    if isinstance(expr, Call):
        return f"{expr.fn}({', '.join(expr_text(arg) for arg in expr.args)})"
    if isinstance(expr, Index):
        return f"{_at(expr.target, 5)}[{expr_text(expr.at)}]"
    return f"({', '.join(expr_text(item) for item in expr.items)})"


def _children(expr: Expr) -> list[Expr]:
    if isinstance(expr, Unary):
        return [expr.arg]
    if isinstance(expr, Binary | Compare):
        return [expr.left, expr.right]
    if isinstance(expr, Index):
        return [expr.target, expr.at]
    if isinstance(expr, Call):
        return list(expr.args)
    if isinstance(expr, Tuple):
        return list(expr.items)
    return []


def names(expr: Expr) -> set[str]:
    found = set()
    pending = [expr]
    while pending:
        node = pending.pop()
        if isinstance(node, Name):
            found.add(node.id)
        pending.extend(_children(node))
    return found


def size(expr: Expr) -> int:
    count = 0
    pending = [expr]
    while pending:
        count += 1
        pending.extend(_children(pending.pop()))
    return count


def depth(expr: Expr) -> int:
    deepest = 0
    pending = [(expr, 1)]
    while pending:
        node, level = pending.pop()
        deepest = max(deepest, level)
        pending.extend((child, level + 1) for child in _children(node))
    return deepest


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise EvalError("nonfinite")
    return value


def _scalar(value: float | list[float]) -> float:
    if isinstance(value, list):
        raise EvalError("type")
    return value


def _list(value: float | list[float]) -> list[float]:
    if not isinstance(value, list):
        raise EvalError("type")
    return value


def _power(base: float, exponent: float) -> float:
    if (base < 0 and math.floor(exponent) != exponent) or (base == 0 and exponent < 0):
        raise EvalError("domain")
    try:
        return math.pow(base, exponent)
    except OverflowError:
        raise EvalError("nonfinite") from None


def _call(fn: str, args: list[float | list[float]], budget: Budget) -> float | list[float]:
    if fn in ("min", "max"):
        if len(args) == 1:
            items = _list(args[0])
            if not items:
                raise EvalError("domain")
        else:
            items = [_scalar(arg) for arg in args]
        return min(items) if fn == "min" else max(items)
    if fn in ("sum", "len", "diff"):
        items = _list(args[0])
        budget.spend(len(items))
        if fn == "len":
            return float(len(items))
        if fn == "diff":
            return [b - a for a, b in itertools.pairwise(items)]
        total = 0.0
        for item in items:
            total += item
        return total
    values = [_scalar(arg) for arg in args]
    x = values[0]
    if fn == "atan2":
        return math.atan2(x, values[1])
    if fn == "clamp":
        low, high = values[1], values[2]
        if low > high:
            raise EvalError("domain")
        return min(max(x, low), high)
    if (
        (fn in ("asin", "acos") and not -1 <= x <= 1)
        or (fn == "log" and x <= 0)
        or (fn == "sqrt" and x < 0)
    ):
        raise EvalError("domain")
    if fn == "sign":
        return float((x > 0) - (x < 0))
    if fn == "round":
        return float(math.floor(x + 0.5))
    if fn == "exp":
        try:
            return math.exp(x)
        except OverflowError:
            raise EvalError("nonfinite") from None
    return float(_ONE[fn](x))


def evaluate(expr: Expr, env: Env, budget: Budget) -> float | list[float]:
    budget.spend()
    if isinstance(expr, Num):
        return expr.value
    if isinstance(expr, Name):
        if expr.id in env:
            value = env[expr.id]
            return [float(item) for item in value] if isinstance(value, list) else float(value)
        if expr.id in CONSTANTS:
            return CONSTANTS[expr.id]
        raise EvalError("name")
    if isinstance(expr, Unary):
        return -_scalar(evaluate(expr.arg, env, budget))
    if isinstance(expr, Binary | Compare):
        left = _scalar(evaluate(expr.left, env, budget))
        right = _scalar(evaluate(expr.right, env, budget))
        if isinstance(expr, Compare):
            return 1.0 if _COMPARE[expr.op](left, right) else 0.0
        if expr.op == "^":
            return _finite(_power(left, right))
        if expr.op == "/":
            if right == 0:
                raise EvalError("domain")
            return _finite(left / right)
        return _finite(_ARITHMETIC[expr.op](left, right))
    if isinstance(expr, Index):
        items = _list(evaluate(expr.target, env, budget))
        at = _scalar(evaluate(expr.at, env, budget))
        if not 0 <= at <= len(items) - 1:
            raise EvalError("index")
        low = math.floor(at)
        if low == at:
            return items[low]
        return _finite(items[low] + (items[low + 1] - items[low]) * (at - low))
    if isinstance(expr, Tuple):
        return [_scalar(evaluate(item, env, budget)) for item in expr.items]
    result = _call(expr.fn, [evaluate(arg, env, budget) for arg in expr.args], budget)
    for item in result if isinstance(result, list) else [result]:
        _finite(item)
    return result


def iterate(
    start: float, step: Expr, count: int, env: Env, budget: Budget, var: str = "x"
) -> list[float]:
    values = [_finite(float(start))]
    for _ in range(count - 1):
        value = evaluate(step, {**env, var: values[-1]}, budget)
        if isinstance(value, list):
            raise EvalError("type")
        values.append(value)
    return values
