from collections.abc import Iterator
from functools import partial
from typing import NamedTuple

from lark import (
    Lark,
    Token,
    Transformer,
    Tree,
    UnexpectedCharacters,
    UnexpectedEOF,
    UnexpectedToken,
    v_args,
)
from lark.exceptions import UnexpectedInput, VisitError
from lark.lark import PostLex
from lark.tree import Meta
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tutor.motion.schema import (
    Board,
    ClearTag,
    Declaration,
    DrawTag,
    HandTag,
    Keep,
    LookTag,
    Motion,
    Number,
    OrbitTag,
    PointTag,
    Ref,
    SceneTag,
    Script,
    Seq,
    SetTag,
    Setting,
    SourceRefSlot,
    Span,
    StepLine,
    StepTag,
    Tag,
    TakeTag,
    Text,
    Use,
    Value,
)
from tutor.tags import TAG_MAX_CHARS

SCRIPT_MAX_CHARS = 16000
SCRIPT_MAX_LINES = 160
NEST_MAX = 4
DEPTH_MAX = 48
ERRORS_MAX = 12
STEPS_MAX = 5
SETTING_KEYS = frozenset(
    {
        "on",
        "of",
        "at",
        "between",
        "to",
        "from",
        "into",
        "in",
        "below",
        "above",
        "beside",
        "left",
        "right",
        "align",
        "x",
        "y",
        "z",
        "color",
        "size",
        "label",
        "side",
        "range",
        "by",
        "next",
        "count",
        "nodes",
        "edges",
        "items",
        "capacity",
        "level",
        "rate",
        "reads",
        "code",
        "icon",
        "names",
        "phase",
        "wall",
        "react",
        "trail",
        "amplitude",
        "wavelength",
        "damping",
        "protons",
        "neutrons",
        "shells",
    }
)
FLAGS = frozenset({"live"})
GRAMMAR_WORDS = frozenset({"then", "over", "clause", "previous", "pattern", "as", "with"})

_TOKEN_SHOWN = 40
_LINE_EXAMPLES = {
    "step": "step 1: draw f",
    "keep": "keep ax from previous",
    "use": "use pattern curve_descent as d with curve f, start 2.6",
    "board": "board side",
}
_LINE_EXAMPLE = "p = point on f at 1.5"
_TAG_EXAMPLES = {
    "step": "<step 2>",
    "scene": "<scene 2>",
    "set": "<set lr 0.9>",
    "point": "<point p>",
    "look": "<look ax>",
    "orbit": "<orbit>",
    "hand": "<hand lr>",
    "take": "<take lr>",
    "draw": "<draw q = point on f at 1.5>",
    "clear": "<clear q>",
}
_TAG_EXAMPLE = "<set lr 0.9>"
_NEST_EXAMPLE = "g = graph edges [(a, b), (b, c)]"
_STEP_EXAMPLE = "step 1: draw f"
_GROUPS_EXAMPLE = "step 2: pop p; write m then turn lr to 0.5"
_GROUPS_MAX = 4
_GROUP_MOTIONS_MAX = 8
_INVALID = {
    "finite_number": "a number must be finite",
    "string_pattern_mismatch": "a name is a letter then up to 31 letters, digits or underscores",
    "string_too_long": "quoted text has at most 400 characters",
    "too_long": "a list, a step or a line holds too many items",
}


class _NamesEverywhere(PostLex):
    always_accept = ("NAME",)

    def process(self, stream: Iterator[Token]) -> Iterator[Token]:
        return stream


PARSER = Lark.open(
    "line.lark",
    rel_to=__file__,
    start=["line", "tag", "expr"],
    parser="lalr",
    lexer="contextual",
    postlex=_NamesEverywhere(),
    propagate_positions=True,
    maybe_placeholders=False,
)


class Message(NamedTuple):
    problem: str
    example: str
    bad: tuple[str, ...]


MESSAGES: dict[str, Message] = {
    "source_in_script": Message(
        "a source slot such as @r1 is written only inside a <draw ...> tag",
        "c = code of r1",
        ("p = point on f at @r1", "c = code of @r2", "c = code of @r1", "c = code @r1"),
    ),
    "quote_unclosed": Message(
        "quoted text closes on the same line",
        'f = plot "x^2" on ax',
        ('f = plot "x^2 on ax', 'm = math "a + b'),
    ),
    "missing_equals": Message(
        "a declaration is name = kind ...; a statement starts with step, keep, use or board",
        "p = point on f at 1.5",
        ("p point on f", "ax axes x -3..3", "step1: draw f", "draw f", 'f plot "x^2"'),
    ),
    "missing_kind": Message(
        "after = comes the block kind, a bare word such as point or plot",
        "p = point on f at 1.5",
        ("p =", "p = 3", 'p = "x^2"', "p = (a, b)", 'p = "x"'),
    ),
    "expression_unquoted": Message(
        "an expression goes in double quotes",
        'xs = iterate from 2.6 next "x - lr * 2*x" count 8',
        ("f = plot x^2 on ax", "xs = iterate from 2.6 next x - lr * 2*x count 8"),
    ),
    "unknown_setting": Message(
        "this word is not a setting key; a value is followed by a key from the list (on of at "
        "between to from into in below above beside left right align x y z color size label "
        "side range by next count nodes edges items capacity level rate), the flag live, a "
        "comma between targets, or the end of the line",
        "p = point on f at 1.5 label p",
        (
            'f = plot "x^2" onn ax',
            "p = point on f at 1 sized 3",
            "t = tangent of f colr primary",
            "ax = axes x -3..3 colour primary",
            "p = point on f att 1",
            "p = point at 1.5 lable x",
            'f = plot "x^2" on ax colr primary',
            "a = axes x -3..3 why 0..9",
            "s = segment between (a, b) colour primary",
            "g = graph nodes [a, b] edgs [(a, b)]",
            "lr = dial 0.1 live rnge 1",
        ),
    ),
    "missing_value": Message(
        "a setting key needs a value after it: a name, a number, a range a..b, a tuple (a, b), "
        'a list [a, b] or "quoted text"',
        "p = point on f at 1.5",
        (
            "p = point on",
            "p = point on f at",
            "p = point at ,",
            "a = axes x =",
            "a = axes x",
            'f = plot "x^2" on ax color',
            "lr = dial 0.3 range",
        ),
    ),
    "range_shape": Message(
        "a range is two numbers joined by .., such as -3..3",
        "ax = axes x -3..3 y 0..9",
        (
            "a = axes x -3..",
            "a = axes x 0..b",
            "lr = dial 0.1 range 0..high",
            "lr = dial 0.3 range 0.05..",
            "ax = axes x -3.. y 0..9",
        ),
    ),
    "list_shape": Message(
        "list items and tuple values are joined by commas; a list closes with ], and a tuple "
        "holds two or more values and closes with )",
        "g = graph nodes [a, b, c] edges [(a, b), (b, c)]",
        (
            "g = graph nodes [a b c]",
            "g = graph nodes [a, b",
            "g = graph nodes [a,]",
            "s = segment between (a)",
            "s = segment at (1 2)",
            "g = graph edges [(a b)]",
        ),
    ),
    "index_shape": Message(
        "an index is one name or one whole number, as in xs[k] or xs[3]; arithmetic belongs in "
        "a quoted expression",
        "p = point on f at xs[k]",
        ("p = point at xs[k+1]", "p = point at xs[]", "p = point at xs[1.5]"),
    ),
    "step_shape": Message(
        "a step is written step n: followed by its motions",
        "step 1: draw f",
        ("step: draw f", "step one: draw f", "step 1 draw f", "step 1. draw f"),
    ),
    "missing_motion": Message(
        "a motion is missing: after :, ; or then comes a motion such as draw f",
        "step 1: draw ax; draw f then pop p",
        ("step 1:", "step 1: draw f;", "step 1: draw f then", "step 1: ; draw f", "step 2: ;"),
    ),
    "targets_shape": Message(
        "a motion's targets are joined by commas, and a setting starts with a key",
        "step 1: visit g, a",
        ("step 1: visit g a", "step 1: draw f g", "step 1: move p 2"),
    ),
    "over_clause": Message(
        "over is always followed by clause: over clause",
        "step 3: walk k over clause",
        (
            "step 1: walk k over",
            "step 1: walk k over speech",
            "step 1: write rule over 2",
            "step 1: write rule over voice",
        ),
    ),
    "keep_shape": Message(
        "keep is written keep a, b from previous",
        "keep L, ax from previous",
        (
            "keep",
            "keep a, b",
            "keep a b from previous",
            "keep a, b from",
            "keep a from last",
            "keep from previous",
        ),
    ),
    "use_shape": Message(
        "a pattern is used as use pattern name as instance with slot value, slot value",
        "use pattern curve_descent as d with curve f, start 2.6",
        (
            "use curve_descent as d",
            "use pattern curve_descent d",
            "use pattern curve_descent as",
            "use pattern curve_descent as d curve f",
            "use pattern curve_descent",
        ),
    ),
    "fill_shape": Message(
        "each slot after with needs a value, and slots are joined by commas",
        "use pattern curve_descent as d with curve f, start 2.6",
        (
            "use pattern p as d with curve",
            "use pattern p as d with",
            "use pattern p as d with curve f,",
            "use pattern p as d with curve f start 2",
        ),
    ),
    "board_shape": Message(
        "board is followed by one board name, such as side",
        "board side",
        ("board", "board 2", 'board "side"', "board side full", "board side stage"),
    ),
}
TAG_MESSAGES: dict[str, Message] = {
    "unknown_tag": Message(
        "a tag starts with one of step, scene, set, point, look, orbit, hand, take, draw or clear",
        "<set lr 0.9>",
        ("sett lr 0.9", "show p", "lr 0.9", "2", "move p", "highlight f"),
    ),
    "set_shape": Message(
        "set is written <set dial value>, optionally followed by over clause",
        "<set lr 0.9>",
        ("set lr", "set", "set 0.9", "set lr over clause"),
    ),
    "over_clause": Message(
        "over is always followed by clause: <set lr 0.9 over clause>",
        "<set lr 0.9 over clause>",
        ("set lr 0.9 over", "set lr 0.9 over speech"),
    ),
    "needs_name": Message(
        "this tag names one object or dial",
        "<point p>",
        ("point", "look", "hand", "take", "clear", "point 3"),
    ),
    "needs_number": Message(
        "step and scene tags take a whole number",
        "<step 2>",
        ("step", "step two", "scene x", "scene"),
    ),
    "draw_shape": Message(
        "draw is written <draw name = kind ...>, like a declaration",
        "<draw q = point on f at 1.5>",
        ("draw q point on f", "draw q =", "draw = point", "draw"),
    ),
}
_SHORTCUTS = ("quote_unclosed", "source_in_script")


class LineError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    line: int = Field(ge=0)
    column: int = Field(ge=0)
    problem: str = Field(min_length=1, max_length=300)
    example: str = Field(max_length=200)

    def render(self) -> str:
        return f"line {self.line}, column {self.column}: {self.problem}. Example: {self.example}"


Statement = Declaration | StepLine | Keep | Use | Board


class _Refused(Exception):
    def __init__(self, problem: str, example: str) -> None:
        super().__init__(problem)
        self.problem = problem
        self.example = example


_CLAUSE = object()


@v_args(meta=True)
class _Build(Transformer):
    def __init__(self, line: int, shift: int) -> None:
        super().__init__()
        self.lineno = line
        self.shift = shift

    def line(self, meta: Meta, children: list) -> Statement:
        return children[0]

    def tag(self, meta: Meta, children: list) -> Tag:
        return children[0]

    def declaration(self, meta: Meta, children: list) -> Declaration:
        return self._declaration(meta.column, children)

    def _declaration(self, column: int, children: list) -> Declaration:
        name, kind, *rest = children
        if name in SETTING_KEYS | FLAGS | GRAMMAR_WORDS:
            raise _Refused(
                f"{name} is a word the grammar reads as a keyword; choose another name",
                _LINE_EXAMPLE,
            )
        value = rest.pop(0) if rest and not isinstance(rest[0], Setting) else None
        return Declaration(
            line=self.lineno,
            column=column + self.shift,
            name=name,
            kind=kind,
            value=value,
            settings=rest,
        )

    def setting(self, meta: Meta, children: list) -> Setting:
        return Setting(key=children[0], value=children[1])

    live_setting = setting

    def flag(self, meta: Meta, children: list) -> Setting:
        return Setting(key=str(children[0]), value=None)

    def key(self, meta: Meta, children: list) -> str:
        return str(children[0])

    def clause(self, meta: Meta, children: list) -> object:
        return _CLAUSE

    def step(self, meta: Meta, children: list) -> StepLine:
        n = int(children[0])
        if not 1 <= n <= STEPS_MAX:
            raise _Refused(f"a scene has at most {STEPS_MAX} steps, numbered from 1", _STEP_EXAMPLE)
        stages = children[1:]
        if len(stages) > _GROUPS_MAX:
            raise _Refused(
                f"step {n} holds {len(stages)} groups joined by then; a step holds at most "
                f"{_GROUPS_MAX}, so join motions that can play together with ;",
                _GROUPS_EXAMPLE,
            )
        for k, stage in enumerate(stages, start=1):
            if len(stage) > _GROUP_MOTIONS_MAX:
                raise _Refused(
                    f"in step {n}, group {k} holds {len(stage)} motions; a group holds at most "
                    f"{_GROUP_MOTIONS_MAX}, so split it with then",
                    _GROUPS_EXAMPLE,
                )
        return StepLine(line=self.lineno, n=n, stages=stages)

    def stage(self, meta: Meta, children: list) -> list[Motion]:
        return children

    def motion(self, meta: Meta, children: list) -> Motion:
        verb, *rest = children
        return Motion(
            line=self.lineno,
            column=meta.column + self.shift,
            verb=verb,
            targets=[item for item in rest if isinstance(item, Ref)],
            settings=[item for item in rest if isinstance(item, Setting)],
            clause=_CLAUSE in rest,
        )

    def keep(self, meta: Meta, children: list) -> Keep:
        return Keep(line=self.lineno, names=children)

    def use(self, meta: Meta, children: list) -> Use:
        pattern, name, *slots = children
        return Use(
            line=self.lineno,
            column=meta.column + self.shift,
            pattern=pattern,
            name=name,
            slots=slots,
        )

    def fill(self, meta: Meta, children: list) -> Setting:
        return Setting(key=children[0], value=children[1])

    def board(self, meta: Meta, children: list) -> Board:
        return Board(line=self.lineno, name=children[0])

    def number(self, meta: Meta, children: list) -> Number:
        return Number(value=float(children[0]))

    def ref(self, meta: Meta, children: list) -> Ref:
        if len(children) == 1:
            return Ref(name=children[0])
        index = children[1]
        return Ref(name=children[0], index=int(index) if index.type == "INT" else str(index))

    def text(self, meta: Meta, children: list) -> Text:
        token = children[0]
        return Text(text=token[1:-1], line=self.lineno, column=token.column + self.shift)

    def span(self, meta: Meta, children: list) -> Span:
        return Span(low=float(children[0]), high=float(children[1]))

    def tuple_value(self, meta: Meta, children: list) -> Seq:
        return Seq(kind="tuple", items=children)

    def list_value(self, meta: Meta, children: list) -> Seq:
        return Seq(kind="list", items=children)

    def source(self, meta: Meta, children: list) -> SourceRefSlot:
        return SourceRefSlot(id=children[0][1:])

    def step_tag(self, meta: Meta, children: list) -> StepTag:
        return StepTag(n=int(children[0]))

    def scene_tag(self, meta: Meta, children: list) -> SceneTag:
        return SceneTag(n=int(children[0]))

    def set_tag(self, meta: Meta, children: list) -> SetTag:
        return SetTag(dial=children[0], value=children[1], clause=len(children) == 3)

    def point_tag(self, meta: Meta, children: list) -> PointTag:
        return PointTag(target=children[0])

    def look_tag(self, meta: Meta, children: list) -> LookTag:
        return LookTag(target=children[0])

    def orbit_tag(self, meta: Meta, children: list) -> OrbitTag:
        return OrbitTag(target=children[0] if children else None)

    def hand_tag(self, meta: Meta, children: list) -> HandTag:
        return HandTag(dial=children[0])

    def take_tag(self, meta: Meta, children: list) -> TakeTag:
        return TakeTag(dial=children[0])

    def clear_tag(self, meta: Meta, children: list) -> ClearTag:
        return ClearTag(target=children[0])

    def draw_tag(self, meta: Meta, children: list) -> DrawTag:
        return DrawTag(declaration=self._declaration(children[0].column, children))


def tree_depth(tree: Tree) -> int:
    deepest = 0
    pending = [(tree, 1)]
    while pending:
        node, depth = pending.pop()
        deepest = max(deepest, depth)
        pending.extend((child, depth + 1) for child in node.children if isinstance(child, Tree))
    return deepest


def _crossing(text: str, cap: int, opens: str, closes: str) -> int:
    depth = 0
    quoted = False
    for column, char in enumerate(text, start=1):
        if char == '"':
            quoted = not quoted
        elif quoted:
            continue
        elif char in opens:
            depth += 1
            if depth > cap:
                return column
        elif char in closes:
            depth = max(depth - 1, 0)
    return 0


def nesting(text: str, cap: int, opens: str = "([", closes: str = ")]") -> bool:
    return _crossing(text, cap, opens, closes) > 0


def unexpected(error: UnexpectedInput) -> str:
    if isinstance(error, UnexpectedCharacters):
        return f"unexpected character '{error.char}'"
    if isinstance(error, UnexpectedEOF) or error.token.type == "$END":
        return "the line ends before it is complete"
    return f"unexpected '{error.token[:_TOKEN_SHOWN]}'"


def _fallback(text: str, start: str) -> str:
    words = text.split(maxsplit=1)
    word = words[0] if words else ""
    if start == "tag":
        return _TAG_EXAMPLES.get(word, _TAG_EXAMPLE)
    return _LINE_EXAMPLES.get(word, _LINE_EXAMPLE)


def _label(error: UnexpectedInput, start: str, table: dict[str, Message]) -> str | None:
    if isinstance(error, UnexpectedCharacters) and error.char == '"':
        return "quote_unclosed"
    if isinstance(error, UnexpectedToken) and error.token.type == "SOURCE":
        return "source_in_script"
    return error.match_examples(
        partial(PARSER.parse, start=start),
        {label: message.bad for label, message in table.items() if label not in _SHORTCUTS},
        token_type_match_fallback=True,
        use_accepts=False,
    )


def _error(error: UnexpectedInput, text: str, line: int, start: str, shift: int) -> LineError:
    column = error.column if isinstance(error.column, int) and error.column > 0 else len(text) + 1
    table = TAG_MESSAGES if start == "tag" else MESSAGES
    label = _label(error, start, table)
    if label in table:
        problem, example, _ = table[label]
    else:
        problem, example = unexpected(error), _fallback(text, start)
    return LineError(line=line, column=column + shift, problem=problem, example=example)


def _invalid(error: ValidationError) -> str:
    first = error.errors()[0]
    if first["type"] in _INVALID:
        return _INVALID[first["type"]]
    location = ".".join(str(part) for part in first["loc"])
    return f"{location}: {first['msg']}"[:300]


def _parse(text: str, line: int, start: str, shift: int) -> Statement | Tag | LineError:
    crossed = _crossing(text, NEST_MAX, "([", ")]")
    if crossed:
        return LineError(
            line=line,
            column=crossed + shift,
            problem=f"brackets nest at most {NEST_MAX} deep",
            example=_NEST_EXAMPLE,
        )
    try:
        tree = PARSER.parse(text, start=start)
    except UnexpectedInput as error:
        return _error(error, text, line, start, shift)
    if tree_depth(tree) > DEPTH_MAX:
        return LineError(
            line=line,
            column=1 + shift,
            problem="the line nests too deeply",
            example=_fallback(text, start),
        )
    try:
        return _Build(line, shift).transform(tree)
    except VisitError as error:
        cause = error.orig_exc
        if isinstance(cause, _Refused):
            return LineError(
                line=line, column=1 + shift, problem=cause.problem, example=cause.example
            )
        if isinstance(cause, ValidationError):
            return LineError(
                line=line,
                column=1 + shift,
                problem=_invalid(cause),
                example=_fallback(text, start),
            )
        raise


def parse_line(text: str, line: int = 1) -> Statement | LineError:
    return _parse(text, line, "line", 0)


def parse_tag(text: str) -> Tag | LineError:
    if len(text) > TAG_MAX_CHARS:
        return LineError(
            line=1,
            column=TAG_MAX_CHARS + 2,
            problem=f"a tag has at most {TAG_MAX_CHARS} characters",
            example=_fallback(text, "tag"),
        )
    return _parse(text, 1, "tag", 1)


def _shape(statements: list[Statement]) -> LineError | None:
    seen: set[type] = set()
    last = 0
    for statement in statements:
        broken = None
        if isinstance(statement, Board) and seen:
            broken = ("board comes once, on the first statement line", "board side")
        elif isinstance(statement, Keep) and seen - {Board}:
            broken = ("keep comes once, before any declaration", "keep ax from previous")
        elif isinstance(statement, Declaration | Use) and StepLine in seen:
            broken = ("declarations and uses come before the first step", _STEP_EXAMPLE)
        elif isinstance(statement, StepLine):
            if statement.n != last + 1:
                broken = (
                    f"step {statement.n} is out of order; steps run 1, 2, 3 without gaps",
                    _STEP_EXAMPLE,
                )
            last = statement.n
        if broken:
            problem, example = broken
            return LineError(line=statement.line, column=1, problem=problem, example=example)
        seen.add(type(statement))
    return None


def parse_script(text: str) -> Script | list[LineError]:
    lines = text.split("\n")
    if len(text) > SCRIPT_MAX_CHARS:
        problem = f"a script has at most {SCRIPT_MAX_CHARS} characters"
        return [LineError(line=0, column=0, problem=problem, example="")]
    if len(lines) > SCRIPT_MAX_LINES:
        problem = f"a script has at most {SCRIPT_MAX_LINES} lines"
        return [LineError(line=0, column=0, problem=problem, example="")]
    statements: list[Statement] = []
    errors: list[LineError] = []
    for number, raw in enumerate(lines, start=1):
        body = raw.removesuffix("\r")
        if not body.strip() or body.strip().startswith("#"):
            continue
        result = parse_line(body, number)
        if isinstance(result, LineError):
            errors.append(result)
            if len(errors) == ERRORS_MAX:
                break
        else:
            statements.append(result)
    if errors:
        return errors
    broken = _shape(statements)
    if broken:
        return [broken]
    steps = [statement for statement in statements if isinstance(statement, StepLine)]
    if not steps:
        return [
            LineError(
                line=len(lines) + 1,
                column=1,
                problem="a scene needs at least one step line",
                example="step 1: draw ax; draw f",
            )
        ]
    boards = [statement for statement in statements if isinstance(statement, Board)]
    keeps = [statement for statement in statements if isinstance(statement, Keep)]
    try:
        return Script(
            board=boards[0] if boards else None,
            keep=keeps[0] if keeps else None,
            uses=[statement for statement in statements if isinstance(statement, Use)],
            declarations=[
                statement for statement in statements if isinstance(statement, Declaration)
            ],
            steps=steps,
        )
    except ValidationError as error:
        return [LineError(line=0, column=0, problem=_invalid(error), example="")]


def _number(value: float) -> str:
    return repr(value).removesuffix(".0")


def _value(value: Value) -> str:
    if isinstance(value, Number):
        return _number(value.value)
    if isinstance(value, Span):
        return f"{_number(value.low)}..{_number(value.high)}"
    if isinstance(value, Ref):
        return value.name if value.index is None else f"{value.name}[{value.index}]"
    if isinstance(value, Text):
        return f'"{value.text}"'
    if isinstance(value, SourceRefSlot):
        return f"@{value.id}"
    items = ", ".join(_value(item) for item in value.items)
    return f"({items})" if value.kind == "tuple" else f"[{items}]"


def _settings(settings: list[Setting]) -> list[str]:
    return [s.key if s.value is None else f"{s.key} {_value(s.value)}" for s in settings]


def _motion(motion: Motion) -> str:
    words = [motion.verb]
    if motion.targets:
        words.append(", ".join(_value(target) for target in motion.targets))
    words += _settings(motion.settings)
    if motion.clause:
        words.append("over clause")
    return " ".join(words)


def script_text(script: Script) -> str:
    lines = []
    if script.board:
        lines.append(f"board {script.board.name}")
    if script.keep:
        lines.append(f"keep {', '.join(script.keep.names)} from previous")
    for statement in sorted([*script.uses, *script.declarations], key=lambda s: s.line):
        if isinstance(statement, Use):
            words = ["use pattern", statement.pattern, "as", statement.name]
            if statement.slots:
                words += ["with", ", ".join(_settings(statement.slots))]
        else:
            words = [statement.name, "=", statement.kind]
            if statement.value is not None:
                words.append(_value(statement.value))
            words += _settings(statement.settings)
        lines.append(" ".join(words))
    for step in script.steps:
        stages = ["; ".join(_motion(motion) for motion in stage) for stage in step.stages]
        lines.append(f"step {step.n}: {' then '.join(stages)}")
    return "\n".join(lines)
