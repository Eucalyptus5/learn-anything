import heapq
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from difflib import get_close_matches
from itertools import combinations, pairwise, product
from typing import Protocol

from pydantic import BaseModel, ValidationError

from tutor.motion.catalogue import (
    SLOT_VALUES,
    BlockCard,
    Catalogue,
    MotionCard,
    MoveSpec,
    Scope,
    SettingSpec,
    cut,
)
from tutor.motion.composition import composition_problems
from tutor.motion.expr import (
    CONSTANTS,
    FUNCTIONS,
    Budget,
    Env,
    EvalError,
    depth,
    evaluate,
    expr_text,
    iterate,
    names,
    parse_expr,
    size,
)
from tutor.motion.language import FLAGS, SETTING_KEYS, LineError
from tutor.motion.schema import (
    DIALS_MAX,
    MOVES_MAX,
    OBJECTS_MAX,
    SCENE_DATA_MAX_BYTES,
    BoundRef,
    CheckedValue,
    ClearTag,
    CustomBlock,
    Declaration,
    Dial,
    DialMove,
    DialValue,
    DrawTag,
    Expr,
    ExprValue,
    HandTag,
    Index,
    LiveText,
    LookTag,
    Motion,
    MotionPlan,
    Name,
    Num,
    Number,
    OrbitTag,
    PointTag,
    Problem,
    Readout,
    Ref,
    SceneData,
    SceneObject,
    SceneStep,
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
    TexText,
    TexValue,
    Tuple,
    Use,
    Value,
)
from tutor.motion.tex import parse_tex
from tutor.motion.theme import Theme
from tutor.said import NUMBER_WORDS, digit_numbers, word_numbers
from tutor.tools.citations import extract_positions

_STATEMENT_WORDS = frozenset(
    [
        "step",
        "keep",
        "use",
        "board",
        "then",
        "over",
        "clause",
        "from",
        "previous",
        "pattern",
        "as",
        "with",
    ]
)
_SIDES = ("left", "right", "above", "below")
_SHAPES = ("block", "ball")
_ATTACH_KEYS = ("on", "of", "into", "from", "between")
_MESSAGE_MAX = 220
_EXAMPLE_MAX = 120
_SHOWN_MAX = 40
_SOURCE_EXAMPLE = 'label "the learning rate"'
_ANOTHER_BLOCK = "Draw this step with another block that can hold it, such as bars or a table."
_DIAL_EXAMPLE = "k = dial 0 range 0..7 by 1"
_DIAL_VALUE = "a number, a tuple of numbers such as (0, 1), or a list of names such as [a, b]"
_TOKEN = re.compile(r"[\w./~-]+")
_CALL = re.compile(r"\b[A-Za-z_]\w*\(\s*\)")
_CAMEL = re.compile(r"[a-z]{2,}[A-Z]|[a-z][A-Z][a-z]")
_LETTER = re.compile(r"[A-Za-z]")
_SLOT = re.compile(r"\{([A-Za-z][A-Za-z0-9_]*)\}")
_SLOTS_MAX = 4
_TEX = re.compile(r"\\[A-Za-z]+")
_TEX_EXAMPLE = r'gl = math "\gamma = 0.9" below eq'
_TABLE_ROWS = 12
_TABLE_COLUMNS = 8
_PLANE_UNITS = 12
_GRID_ROWS = 8
_GRID_COLUMNS = 8
_GRID_CHARS = 6
_BOARD_SIDE = 10
_BOARD_CHARS = 4
_COLUMN_LETTERS = "abcdefghij"
_MAP_MARKS = {".": "an open cell", "#": "a wall", "S": "the start", "G": "the goal"}
_CELL_CHARS = 12
_STAGES = (2, 6)
_LOOP = (3, 6)
_EVENTS = (2, 8)
_EVENT_CHARS = 28
_PROTONS = (1, 20)
_NEUTRONS = (0, 24)
_SHELLS = (2, 8, 18, 32)
_ION = 3
_SYMBOL = re.compile(r"[A-Z][a-z]{0,2}")
_FUNNEL = (2, 8)
_LAYERS = (2, 5)
_LAYER_NODES = (1, 5)
_NETWORK_DIALS = 3
_NETWORK_PROBES = 9
_NETWORK_BOXES = 2000
_NODE_VALUE = 100
_TREE_NODES = (2, 15)
_TREE_LEVELS = 5
_TREE_LEAVES = 8
_AXIS_NAME_CHARS = 20
_LEVELS = (1, 6)
_STACK = 6
_GROUPS = 4
_ICONS = 100
_BY = (1, 1000)
_FIELD_SIDE = 12
_FIELD_SLACK = 1e-9
_ON_CIRCLE = 0.01
# A crossing's dot may sit this share of the y range off the second curve, about 3 px on a full
# board, so a meet written from rounded numbers still passes.
_CROSS_GAP = 0.005
_CROSS_LEVELS = 9
_CROSS_SAMPLES = 240
_WAVE_FORMS = ("transverse", "longitudinal", "standing")
_WAVE_KEYS = ("amplitude", "wavelength", "rate", "at", "damping")
_WAVE_PARTS = (2, 3)
_WAVELENGTHS = 12
_HALVES_SLACK = 1e-6
_ICON_KINDS = ("dot", "square", "person", "coin", "apple")
_COUNT = SettingSpec(key="count", type="expr")
_WEIGHT = SettingSpec(key="weight", type="expr")
_PANS = ("left", "right")
_PAN_KINDS = 4
_PAN_BOXES = 12
_BOX_CHARS = 4
_LOADS = ("counts", "weights")
_DOT_GROUPS = 3
_DOTS = 200
_DOT_RANGES = {"at": (0.0, 100.0), "rate": (0.25, 3.0), "capacity": (0.3, 1.0), "phase": (0.0, 2.0)}
_FLIGHT = ("wall", "react", "count")
# The fastest dot's run in box widths per unit of at at rate 1: particles.mjs's
# (SLOWEST + SPREAD) * SPEED * PACE. A dot that runs further than _FLIGHT_FRAME of the box's width
# between two frames of a thirty-a-second video can no longer be followed from frame to frame.
_FLIGHT_RUN = 0.03625
_FLIGHT_FRAME = 0.01
_FLIGHT_FPS = 30
_FLIGHT_SAMPLES = 10
_PARTED = {"pipeline": "stages", "graph": "nodes"}
_MEMBERS = 4
_BOX_PARTS = 8
_SLICES = 8
_SETS = (2, 3)
_REGION_CHARS = {2: 16, 3: 10}
_STRATA = (2, 8)
_STRATUM_NOTE = 24
_STRATA_SHAPES = ("bands", "rings")
_TAPE_BARS = 4
_TAPE_PARTS = 12
_TAPE_NAMES = 4
_TAPE_ROOM = 40
_TAPE_CHARS = {"value": 6, "over": 8, "part": 16, "bar": 10, "of": 16}
_CORNERS = (3, 8)
_MARKS = ("lengths", "angles", "height", "ticks", "shade")
_SHARP = 15.0
_STRAIGHT = 5.0
_THIN = 10
_CORNER_CHARS = 3
_STACK_MAX = 8
_FRAME_CHARS = 16
_IN_ROW = ("pipeline", "bars", "array")
_WEIGHT_CHARS = 12
_GROUP_NODES = (1, 6)
_GROUP_NAME_CHARS = 16
_EDGE = "an edge is a pair of nodes (a, b) or a pair and its weight (a, b, 5)"
_BRANCH = "an edge is a pair of a parent and its child, such as (a, b)"
_EVAL_CODES = {
    "nonfinite": "not_finite",
    "domain": "domain",
    "index": "index",
    "cap": "over_cap",
    "type": "expression",
}
_EVAL_WORDS = {
    "nonfinite": "is not finite",
    "domain": "leaves its domain",
    "index": "indexes outside its list",
    "cap": "does more work than the cap allows",
    "type": "mixes a list and a number",
}


class TagState(Protocol):
    scene: SceneData | None
    dials: Mapping[str, DialValue]
    handed: str | None
    drawn: Mapping[str, SceneObject]


class RefBinder(Protocol):
    def bind(self, slot: SourceRefSlot) -> BoundRef | None: ...


@dataclass
class _Known:
    catalogue: Catalogue
    theme: Theme
    regions: list[str]
    reserved: frozenset[str]
    refs: RefBinder | None = None
    kinds: dict[str, str] = field(default_factory=dict)
    places: dict[str, tuple[int, int]] = field(default_factory=dict)
    dials: dict[str, Dial] = field(default_factory=dict)
    objects: dict[str, SceneObject] = field(default_factory=dict)


def _reserved(theme: Theme) -> frozenset[str]:
    every_region = {region for regions in theme.boards.values() for region in regions}
    reserved = every_region | set(theme.roles) | FUNCTIONS.keys() | CONSTANTS.keys()
    return frozenset(reserved | SETTING_KEYS | FLAGS | _STATEMENT_WORDS)


def reserved_names(theme: Theme) -> frozenset[str]:
    return _reserved(theme)


def _problem(
    code: str, line: int, column: int, message: str, example: str = "", severity: str = "error"
) -> Problem:
    return Problem(
        severity=severity,
        code=code,
        line=line,
        column=column,
        message=cut(message, _MESSAGE_MAX),
        example=cut(example, _EXAMPLE_MAX),
    )


def _example(known: _Known, kind: str) -> str:
    return known.catalogue.blocks[kind].example


def _nearest(word: str, choices: list[str]) -> tuple[str, str | None]:
    found = get_close_matches(word, choices, n=1)
    if found:
        return f"the nearest is {found[0]}", found[0]
    return f"the choices are {', '.join(choices) or 'none'}", None


def _wordy(part: str) -> bool:
    return len(_LETTER.findall(part)) >= 2


def _source_shaped(token: str) -> bool:
    shape = token.rstrip(".,;:")
    dotted = shape.split(".")
    return (
        shape.startswith(("/", "./", "~/"))
        or sum(map(_wordy, shape.split("/"))) >= 2
        or sum(map(_wordy, shape.split("_"))) >= 2
        or _CAMEL.search(shape) is not None
        or (
            len(dotted) > 1
            and all(_LETTER.match(part) for part in dotted)
            and any(map(_wordy, dotted))
        )
    )


def source_problems(text: str, line: int, column: int) -> list[Problem]:
    shaped = [token for token in _TOKEN.findall(text) if _source_shaped(token)]
    refused = (
        "`" in text
        or _CALL.search(text) is not None
        or bool(shaped)
        or any(position.path for position in extract_positions(text))
    )
    if not refused:
        return []
    shown = shaped[0] if shaped else text[:40]
    message = (
        f"{shown[:_SHOWN_MAX]!r} reads like a source name or path; "
        "a prepared scene shows concept text only"
    )
    return [_problem("source_shape", line, column, message, _SOURCE_EXAMPLE)]


def _names_list(value: DialValue) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _copied(value: DialValue) -> DialValue:
    return list(value) if isinstance(value, list) else value


def _word(value: Value | None) -> str | None:
    return value.name if isinstance(value, Ref) and value.index is None else None


def _named(ref: Ref) -> Expr:
    if ref.index is None:
        return Name(id=ref.name)
    at = Name(id=ref.index) if isinstance(ref.index, str) else Num(value=float(ref.index))
    return Index(target=Name(id=ref.name), at=at)


def _replaced(expr: Expr, bound: dict[str, Expr], renames: dict[str, str]) -> Expr:
    if isinstance(expr, Name):
        if expr.id in bound:
            return bound[expr.id].model_copy(deep=True)
        return Name(id=renames.get(expr.id, expr.id))
    update: dict[str, Expr | list[Expr]] = {}
    for key in ("arg", "left", "right", "target", "at"):
        if hasattr(expr, key):
            update[key] = _replaced(getattr(expr, key), bound, renames)
    for key in ("args", "items"):
        if hasattr(expr, key):
            update[key] = [_replaced(item, bound, renames) for item in getattr(expr, key)]
    return expr.model_copy(update=update)


def _scoped(tree: Expr, scope: Scope) -> Expr | LineError:
    bound: dict[str, Expr] = {}
    for name in sorted(names(tree) & scope.slots.keys()):
        slot = scope.slots[name]
        if isinstance(slot, Text):
            parsed = parse_expr(slot.text, line=slot.line, column=slot.column)
            if isinstance(parsed, LineError):
                return parsed
            bound[name] = parsed
        elif isinstance(slot, Number):
            bound[name] = Num(value=slot.value)
        elif isinstance(slot, Ref):
            bound[name] = _named(slot)
    return _replaced(tree, bound, scope.renames)


def _readable(name: str, params: list[str], known: _Known) -> bool:
    if name in params or name in CONSTANTS or known.kinds.get(name) == "iterate":
        return True
    dial = known.dials.get(name)
    return known.kinds.get(name) == "dial" and (dial is None or not _names_list(dial.value))


def _expression(
    value: Value | None,
    spec: SettingSpec,
    line: int,
    column: int,
    scope: Scope | None,
    known: _Known,
    example: str,
) -> ExprValue | list[Problem]:
    caps = known.theme.caps
    if isinstance(value, Number):
        tree: Expr = Num(value=value.value)
    elif isinstance(value, Ref):
        tree = _named(value)
    elif isinstance(value, Text):
        line, column = value.line, value.column
        if len(value.text) > caps.expr_chars:
            message = f"{spec.key} has {len(value.text)} characters; at most {caps.expr_chars}"
            return [_problem("over_cap", line, column, message, example)]
        parsed = parse_expr(value.text, line=line, column=column)
        if not isinstance(parsed, LineError) and scope is not None:
            parsed = _scoped(parsed, scope)
        if isinstance(parsed, LineError):
            return [_problem("expression", parsed.line, parsed.column, parsed.problem, example)]
        tree = parsed
    else:
        message = f"{spec.key} takes {SLOT_VALUES['expr'][1]}, a number or a name"
        return [_problem("setting_type", line, column, message, example)]
    if size(tree) > caps.expr_nodes:
        message = f"{spec.key} has {size(tree)} terms; an expression has at most {caps.expr_nodes}"
        return [_problem("over_cap", line, column, message, example)]
    if depth(tree) > caps.expr_depth:
        message = (
            f"{spec.key} nests {depth(tree)} deep; an expression nests at most {caps.expr_depth}"
        )
        return [_problem("over_cap", line, column, message, example)]
    unknown = sorted(name for name in names(tree) if not _readable(name, spec.params, known))
    if unknown:
        params = f"its parameters are {', '.join(spec.params)}; " if spec.params else ""
        message = (
            f"{unknown[0]} is not a number dial, an iterate or a constant; {params}"
            "declare it before this line"
        )
        return [_problem("unknown_name", line, column, message, example)]
    return ExprValue(tree=tree, params=spec.params)


def _tex_texts(node: BaseModel) -> list[str]:
    found = []
    pending: list[object] = [node]
    while pending:
        item = pending.pop()
        if isinstance(item, TexText):
            found.append(item.text)
        elif isinstance(item, BaseModel):
            pending.extend(reversed(list(item.__dict__.values())))
        elif isinstance(item, list):
            pending.extend(reversed(item))
    return found


def _convert(
    value: Value | None,
    spec: SettingSpec,
    line: int,
    column: int,
    scope: Scope | None,
    known: _Known,
    example: str,
) -> CheckedValue | list[Problem]:
    kind = spec.type
    word = _word(value)
    caps = known.theme.caps
    if isinstance(value, SourceRefSlot) and kind != "source":
        takes = f"one of {', '.join(_SIDES)}" if kind == "side" else SLOT_VALUES[kind][1]
        message = f"{spec.key} takes {takes}; a source reference such as @{value.id} fills only a "
        message += "source setting"
        return [_problem("setting_type", line, column, message, example)]
    if kind == "source":
        if not isinstance(value, SourceRefSlot):
            message = (
                f"{spec.key} takes a source reference such as @r1 from this turn's tool results"
            )
            return [_problem("setting_type", line, column, message, example)]
        bound = known.refs.bind(value) if known.refs else None
        if bound is None:
            message = f"@{value.id} is no tool result of this turn; cite an id this turn returned"
            return [_problem("source_unbound", line, column, message, example)]
        if spec.kinds and bound.source not in spec.kinds:
            message = f"{spec.key} takes a {' or '.join(spec.kinds)} reference; @{value.id} is a "
            message += bound.source
            return [_problem("setting_type", line, column, message, example)]
        return bound
    if kind == "expr":
        return _expression(value, spec, line, column, scope, known, example)
    if kind == "tex" and isinstance(value, Text):
        tree = parse_tex(value.text, line=value.line, column=value.column)
        if isinstance(tree, LineError):
            return [_problem("tex", tree.line, tree.column, tree.problem, example)]
        problems = [
            problem
            for text in _tex_texts(tree)
            for problem in source_problems(text, value.line, value.column)
        ]
        return problems or TexValue(tree=tree)
    if kind == "text" and (isinstance(value, Text) or word):
        text = value if isinstance(value, Text) else Text(text=word, line=line, column=column)
        return source_problems(text.text, text.line, text.column) or text
    if kind == "number" and isinstance(value, Number):
        return value
    if kind == "span" and isinstance(value, Span):
        return value
    if (kind == "ref" or (kind == "number" and spec.dial)) and word:
        found = known.kinds.get(word)
        if found is None:
            message = f"{word} is not declared; declare it before this line"
            return [_problem("unknown_name", line, column, message, example)]
        if kind == "number":
            dial = known.dials.get(word)
            if found != "dial" or (dial is not None and not isinstance(dial.value, float)):
                message = f"{spec.key} takes a number or a number dial; {word} is of kind {found}"
                return [_problem("wrong_kind", line, column, message, example)]
        elif spec.kinds and found not in spec.kinds:
            message = f"{spec.key} takes a {' or '.join(spec.kinds)}; {word} is of kind {found}"
            return [_problem("wrong_kind", line, column, message, example)]
        return value
    if kind in ("list", "tuple") and isinstance(value, Seq) and value.kind == kind:
        if len(value.items) > caps.list_length:
            message = f"{spec.key} holds {len(value.items)} items; at most {caps.list_length}"
            return [_problem("over_cap", line, column, message, example)]
        problems = [
            problem
            for item in value.items
            if isinstance(item, Text)
            for problem in source_problems(item.text, item.line, item.column)
        ]
        return problems or value
    if kind == "region" and word:
        if word in known.regions:
            return value
        message = f"there is no region {word} on this board; its regions are "
        message += ", ".join(known.regions)
        return [_problem("unknown_region", line, column, message, example)]
    if kind == "role" and word:
        if word in known.theme.roles:
            return value
        message = f"there is no colour role {word}; the roles are {', '.join(known.theme.roles)}"
        return [_problem("unknown_role", line, column, message, example)]
    if kind == "side" and word in _SIDES:
        return value
    takes = f"one of {', '.join(_SIDES)}" if kind == "side" else SLOT_VALUES[kind][1]
    if kind == "number" and spec.dial:
        takes += " or a number dial"
    return [_problem("setting_type", line, column, f"{spec.key} takes {takes}", example)]


def _fill(
    settings: list[Setting],
    specs: list[SettingSpec],
    owner: str,
    line: int,
    column: int,
    scope: Scope | None,
    known: _Known,
    example: str,
) -> tuple[dict[str, CheckedValue], list[Problem]]:
    by_key = {spec.key: spec for spec in specs}
    checked: dict[str, CheckedValue] = {}
    problems: list[Problem] = []
    seen: set[str] = set()
    for setting in settings:
        if setting.key in seen:
            message = f"{setting.key} is set twice; set it once"
            problems.append(_problem("duplicate_setting", line, column, message, example))
            continue
        seen.add(setting.key)
        spec = by_key.get(setting.key)
        if spec is None:
            keys = ", ".join(by_key) or "none"
            message = f"{setting.key} is not a setting of {owner}; its settings are {keys}"
            problems.append(_problem("unknown_setting", line, column, message, example))
            continue
        result = _convert(setting.value, spec, line, column, scope, known, example)
        value = setting.value
        indexed = isinstance(value, Ref) and value.index is not None
        if isinstance(result, list) and indexed and owner == "callout" and spec.key == "on":
            hint = "; name the part with at, as in on gains at split_b"
            if known.kinds.get(value.name) == "array":
                hint = f'; name the cell with at, as in on {value.name} at "{value.index}"'
            result = [
                each.model_copy(update={"message": cut(each.message + hint, _MESSAGE_MAX)})
                for each in result
            ]
        paired = isinstance(result, list) and isinstance(value, Seq) and owner == "callout"
        if paired and spec.key == "at":
            on = _word(next((each.value for each in settings if each.key == "on"), None))
            if on is not None and known.kinds.get(on) == "graph":
                message = f"at names one node of {on}; a weight on an edge goes in the edge, as "
                message += "in edges [(a, b, 5)]"
                result = [each.model_copy(update={"message": message}) for each in result]
        if isinstance(result, list):
            problems += result
        else:
            checked[setting.key] = result
    for spec in specs:
        if spec.required and spec.key not in seen:
            message = f"{owner} needs the setting {spec.key}"
            problems.append(_problem("missing_setting", line, column, message, example))
    return checked, problems


def _dial_value(value: Value, line: int, column: int, known: _Known) -> Seq | list[Problem]:
    if isinstance(value, Seq) and value.kind == "tuple":
        good = all(isinstance(item, Number) for item in value.items)
    else:
        good = isinstance(value, Seq) and all(_word(item) for item in value.items)
    if not good:
        message = f"a dial's value is {_DIAL_VALUE}"
        return [_problem("setting_type", line, column, message, _DIAL_EXAMPLE)]
    if len(value.items) > known.theme.caps.list_length:
        message = f"a dial holds at most {known.theme.caps.list_length} items"
        return [_problem("over_cap", line, column, message, _DIAL_EXAMPLE)]
    return value


def _dial(declaration: Declaration, checked: dict[str, CheckedValue], live: bool) -> Dial | Problem:
    line, column = declaration.line, declaration.column
    value = checked["value"]
    if isinstance(value, Seq) and value.kind == "list":
        start: DialValue = [item.name for item in value.items]
    elif isinstance(value, Seq):
        start = [item.value for item in value.items]
    else:
        start = value.value
    span = checked.get("range")
    by = checked.get("by")
    if not _names_list(start) and not isinstance(span, Span):
        message = "a dial needs a range, such as range 0..1"
        return _problem("dial_range", line, column, message, _DIAL_EXAMPLE)
    try:
        return Dial(
            name=declaration.name,
            value=start,
            low=span.low if isinstance(span, Span) else None,
            high=span.high if isinstance(span, Span) else None,
            by=by.value if isinstance(by, Number) else None,
            live=live,
        )
    except ValidationError as error:
        message = f"{declaration.name}: {error.errors()[0]['msg']}"
        return _problem("dial_invalid", line, column, message, _DIAL_EXAMPLE)


def _readouts(
    kind: str | None, owner: str, settings: dict[str, CheckedValue], known: _Known
) -> dict[str, str]:
    if kind == "point":
        return {"x": owner, "y": owner}
    if kind == "body":
        on = settings.get("on")
        lined = isinstance(on, Ref) and known.kinds.get(on.name) == "number_line"
        return {"x": owner} if lined else {"x": owner, "y": owner}
    if kind == "tangent":
        point = settings["at"].name
        return {"slope": owner, "x": point, "y": point}
    if kind == "flow":
        return {"rate": owner}
    if kind == "containers":
        return {"level": owner, "capacity": owner}
    if kind == "brace":
        return {"length": owner}
    if kind == "area_under":
        return {"area": owner}
    if kind == "projection":
        return {"x": owner, "y": owner, "length": owner}
    if kind == "contour_plot":
        return {"level": owner}
    return {}


def _slotted(
    text: Text, owner: str, readouts: dict[str, str], known: _Known
) -> Text | LiveText | list[Problem]:
    pieces = _SLOT.split(text.text)
    words = pieces[1::2]
    if not words:
        return text
    place = (text.line, text.column)
    problems = []
    for word in dict.fromkeys(words):
        dial = known.dials.get(word)
        free = dial is not None and dial.owner is None and isinstance(dial.value, float)
        if word in readouts or free:
            continue
        allowed = (
            f"{', '.join(readouts)} or a free dial's name" if readouts else "a free dial's name"
        )
        message = f"the label of {owner} shows {{{word}}}; in braces write {allowed}"
        problems.append(_problem("label_slot", *place, message))
    if len(words) > _SLOTS_MAX:
        message = (
            f"the label of {owner} shows {len(words)} values; a label shows at most {_SLOTS_MAX}"
        )
        problems.append(_problem("label_slot", *place, message))
    if problems:
        return problems
    parts: list[str | Readout] = [
        piece if n % 2 == 0 else Readout(name=piece, owner=readouts.get(piece))
        for n, piece in enumerate(pieces)
        if piece
    ]
    return LiveText(parts=parts, line=text.line, column=text.column)


def _live_labels(
    declaration: Declaration, checked: dict[str, CheckedValue], known: _Known
) -> dict[str, CheckedValue] | list[Problem]:
    if declaration.kind not in ("prose", "callout"):
        words = checked.get("value" if declaration.kind == "label" else "label")
        tex = _TEX.search(words.text) if isinstance(words, Text) else None
        if tex:
            message = (
                f"{declaration.name}'s label holds TeX {tex.group()}; a label draws its text as "
                "written, so set a formula as a math block below or beside it, or write the "
                "letter as a word, such as gamma"
            )
            return [_problem("label_tex", words.line, words.column, message, _TEX_EXAMPLE)]
    on = checked.get("on")
    if declaration.kind == "label" and isinstance(on, Ref):
        key, owner = "value", on.name
        pinned = known.objects.get(owner)
        if pinned is None and owner not in known.dials:
            return checked
        # A contour plot's level is a different height on each of its lines, so a label pinned on
        # the plot as a whole has none to show.
        shared = pinned is not None and pinned.kind != "contour_plot"
        readouts = _readouts(pinned.kind, owner, pinned.settings, known) if shared else {}
    elif declaration.kind in ("prose", "callout"):
        key, owner, readouts = "value", declaration.name, {}
    else:
        key, owner = "label", declaration.name
        readouts = _readouts(declaration.kind, owner, checked, known)
    text = checked.get(key)
    if not isinstance(text, Text):
        return checked
    result = _slotted(text, owner, readouts, known)
    return result if isinstance(result, list) else {**checked, key: result}


def _shown(*numbers: float) -> str:
    return f"({', '.join(f'{number + 0.0:g}' for number in numbers)})"


def _vector(
    declaration: Declaration, checked: dict[str, CheckedValue], known: _Known, example: str
) -> list[Problem]:
    name, line, column = declaration.name, declaration.line, declaration.column
    origin = Seq(kind="tuple", items=[Number(value=0.0), Number(value=0.0)])
    ends: dict[str, tuple[float, ...]] = {}
    problems = []
    for key, end in (("to", "tip"), ("from", "tail")):
        value = checked.get(key, origin)
        numbers = tuple(item.value for item in value.items if isinstance(item, Number))
        if len(numbers) != 2 or len(value.items) != 2:
            message = f"{key} takes two numbers such as (3, 1)"
            problems.append(_problem("setting_type", line, column, message, example))
        ends[end] = numbers
    if problems:
        return problems
    axes = known.objects.get(checked["on"].name)
    if axes is not None:
        x, y = axes.settings["x"], axes.settings["y"]
        for end, (at_x, at_y) in ends.items():
            if x.low <= at_x <= x.high and y.low <= at_y <= y.high:
                continue
            message = (
                f"{name}'s {end} {_shown(at_x, at_y)} lies outside {axes.name}, whose ranges are "
                f"x {x.low:g}..{x.high:g} and y {y.low:g}..{y.high:g}"
            )
            problems.append(_problem("outside", line, column, message, example))
    if ends["tip"] == ends["tail"]:
        message = f"{name} has no length; its tip and tail are both {_shown(*ends['tip'])}"
        problems.append(_problem("no_length", line, column, message, example))
    return problems


def _point(
    declaration: Declaration, card: BlockCard, checked: dict[str, CheckedValue], known: _Known
) -> list[Problem]:
    name, line, column = declaration.name, declaration.line, declaration.column
    tree = checked["at"].tree
    sits = known.kinds.get(checked["on"].name)
    takes = next(spec.kinds for spec in card.settings if spec.key == "on")
    if sits == "axes" and not (isinstance(tree, Tuple) and len(tree.items) == 2):
        message = f'{name} sits on axes, so at takes a pair such as "(1, 2)"'
    elif sits == "plot" and isinstance(tree, Tuple) and "axes" in takes:
        message = f"{name} sits on a plot, so at takes one x such as 0.5"
    else:
        return []
    return [_problem("setting_type", line, column, message, card.example)]


def _body(
    declaration: Declaration, card: BlockCard, checked: dict[str, CheckedValue], known: _Known
) -> list[Problem]:
    name, line, column = declaration.name, declaration.line, declaration.column
    shape = checked.get("value")
    tree = checked["at"].tree
    sits = known.kinds.get(checked["on"].name)
    if isinstance(shape, Text) and shape.text not in _SHAPES:
        message = "a body is a block or a ball; write body block or body ball, "
        message += f"not body {shape.text}"
    elif sits == "axes" and not (isinstance(tree, Tuple) and len(tree.items) == 2):
        message = f'{name} sits on axes, so at takes a pair such as "(1, 2)"'
    elif sits == "number_line" and isinstance(tree, Tuple):
        message = f"{name} sits on a number line, so at takes one x such as 2"
    elif sits == "plot" and isinstance(tree, Tuple):
        message = f"{name} sits on a plot, so at takes one x such as 0.5"
    else:
        return []
    return [_problem("setting_type", line, column, message, card.example)]


def _touching(
    declaration: Declaration, checked: dict[str, CheckedValue], known: _Known, example: str
) -> list[Problem]:
    point = known.objects.get(checked["at"].name)
    on = point.settings.get("on") if point is not None else None
    if not isinstance(on, Ref) or known.kinds.get(on.name) != "axes":
        return []
    message = f"a tangent touches a point on a plot; {point.name} sits on axes"
    return [_problem("wrong_kind", declaration.line, declaration.column, message, example)]


def _bars(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    items = checked["items"].items
    if not items:
        message = f"{name} holds no bars; items lists each bar as a name and its height"
        return [_problem("bars_items", *place, message, example)]
    heights: dict[str, float] = {}
    twice: list[str] = []
    for item in items:
        pair = item.items if isinstance(item, Seq) and item.kind == "tuple" else []
        word = _word(pair[0]) if len(pair) == 2 else None
        if word is None or not isinstance(pair[1], Number):
            message = f"{name}'s items are pairs of a name and a number, such as (cat, 1.0)"
            return [_problem("bars_items", *place, message, example)]
        if word in heights and word not in twice:
            twice.append(word)
        heights.setdefault(word, pair[1].value)
    if twice:
        return [
            _problem("bars_items", *place, f"{name} names two bars {word}; name each once", example)
            for word in twice
        ]
    span = checked.get("range")
    if not isinstance(span, Span):
        return []
    shown = f"range {span.low:g}..{span.high:g}"
    if span.low >= span.high:
        message = f"{name}'s {shown} needs its low below its high"
        return [_problem("bars_range", *place, message, example)]
    if not span.low <= 0 <= span.high:
        message = f"{name}'s {shown} must include 0, the baseline its bars rise from"
        return [_problem("bars_range", *place, message, example)]
    return [
        _problem(
            "bars_range", *place, f"{name}'s bar {word} at {h:g} is outside its {shown}", example
        )
        for word, h in heights.items()
        if not span.low <= h <= span.high
    ]


def _funnel(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    items = checked["items"].items
    low, high = _FUNNEL
    if not low <= len(items) <= high:
        message = f"a funnel has {low} to {high} stages; {name} has {len(items)}"
        return [_problem("funnel_items", *place, message, example)]
    counts: dict[str, float] = {}
    for item in items:
        pair = item.items if isinstance(item, Seq) and item.kind == "tuple" else []
        word = _word(pair[0]) if len(pair) == 2 else None
        if word is None or not isinstance(pair[1], Number):
            message = f"{name}'s items are pairs of a name and a count, such as (visitors, 1000)"
            return [_problem("funnel_items", *place, message, example)]
        if word in counts:
            message = f"{name} names two stages {word}; name each once"
            return [_problem("funnel_items", *place, message, example)]
        count = pair[1].value
        if count <= 0:
            message = f"{name}'s stage {word} counts {count:g}; a count is above 0"
            return [_problem("funnel_items", *place, message, example)]
        before = next(reversed(counts.items()), None)
        if before is not None and count > before[1]:
            message = (
                f"{name}'s stage {word} counts {count:g}, more than {before[0]} at {before[1]:g} "
                "before it; a funnel only narrows"
            )
            return [_problem("funnel_items", *place, message, example)]
        counts[word] = count
    return []


def _pie(declaration: Declaration, checked: dict[str, CheckedValue], example: str) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    items = checked["items"].items
    if not items:
        message = f"{name} holds no slices; items lists each slice as a name and its value"
        return [_problem("pie_items", *place, message, example)]
    if len(items) > _SLICES:
        message = f"{name} holds {len(items)} slices; a pie holds at most {_SLICES}"
        return [_problem("over_cap", *place, message, example)]
    values: dict[str, float] = {}
    twice: list[str] = []
    for item in items:
        pair = item.items if isinstance(item, Seq) and item.kind == "tuple" else []
        word = _word(pair[0]) if len(pair) == 2 else None
        if word is None or not isinstance(pair[1], Number):
            message = f"{name}'s items are pairs of a name and a number, such as (rent, 900)"
            return [_problem("pie_items", *place, message, example)]
        if word in values and word not in twice:
            twice.append(word)
        values.setdefault(word, pair[1].value)
    if twice:
        return [
            _problem(
                "pie_items", *place, f"{name} names two slices {word}; name each once", example
            )
            for word in twice
        ]
    return [
        _problem(
            "outside",
            *place,
            f"{name}'s slice {word} is {value:g}; every slice needs a value above 0",
            example,
        )
        for word, value in values.items()
        if value <= 0
    ]


# Written as JavaScript's String writes it, so the cap counts what the page shows.
def _held(value: float) -> str:
    whole = value.is_integer() and abs(value) < 1e21
    return str(int(value)) if whole else repr(value)


def _venn(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    sets = [_word(item) for item in checked["nodes"].items]
    if None in sets:
        return refused("setting_type", "nodes holds names, such as [cats, dogs]")
    low, high = _SETS
    if not low <= len(sets) <= high:
        held = f"{len(sets)} set" + ("" if len(sets) == 1 else "s")
        code = "too_few" if len(sets) < low else "over_cap"
        return refused(code, f"{name} holds {held}; a venn holds {low} or {high}")
    twice = next((each for n, each in enumerate(sets) if each in sets[:n]), None)
    if twice is not None:
        return refused("venn_sets", f"{name} names two sets {twice}; name each once")

    def shown(region: frozenset[str]) -> str:
        ordered = [each for each in sets if each in region]
        return ordered[0] if len(ordered) == 1 else f"({', '.join(ordered)})"

    pairs = (
        f"{name}'s items are pairs of a region and what it holds, "
        'such as (cats, 12) or ((cats, dogs), "both")'
    )
    given: dict[frozenset[str], Number | Text] = {}
    for item in checked["items"].items:
        pair = item.items if isinstance(item, Seq) and item.kind == "tuple" else []
        if len(pair) != 2 or not isinstance(pair[1], Number | Text):
            return refused("venn_items", pairs)
        key, holds = pair
        keyed = isinstance(key, Seq) and key.kind == "tuple"
        words = [_word(each) for each in key.items] if keyed else [_word(key)]
        if None in words:
            return refused("venn_items", pairs)
        stray = next((word for word in words if word not in sets), None)
        if stray is not None:
            message = f"{name}'s region {_written(key)} names {stray}, "
            message += f"which is not one of its sets {', '.join(sets)}"
            return refused("venn_region", message)
        double = next((word for n, word in enumerate(words) if word in words[:n]), None)
        if double is not None:
            return refused("venn_region", f"{name}'s region {_written(key)} names {double} twice")
        region = frozenset(words)
        if region in given:
            message = f"{name} gives the region {shown(region)} twice; give each region once"
            return refused("venn_region", message)
        given[region] = holds
    every = [frozenset(group) for k in range(1, len(sets) + 1) for group in combinations(sets, k)]
    missing = [region for region in every if region not in given]
    if missing:
        return [
            _problem(
                "venn_region",
                *place,
                f"{name} leaves out the region {shown(region)}; "
                f"items gives each of its {len(every)} regions once",
                example,
            )
            for region in missing
        ]
    cap = _REGION_CHARS[len(sets)]
    for region, holds in given.items():
        text = holds.text if isinstance(holds, Text) else _held(holds.value)
        at = (holds.line, holds.column) if isinstance(holds, Text) else place
        if not text.strip():
            message = f"{name}'s region {shown(region)} says nothing; give it a number or text"
            return [_problem("setting_type", *at, message, example)]
        if len(text) > cap:
            message = f"a region's text in a venn of {len(sets)} sets holds at most {cap} "
            message += f"characters; {text[:_SHOWN_MAX]!r} holds {len(text)}"
            return [_problem("over_cap", *at, message, example)]
        if isinstance(holds, Text) and (problems := source_problems(text, *at)):
            return problems
    return []


def _stratum_name(item: Value) -> str | None:
    head = item.items[0] if isinstance(item, Seq) and item.kind == "tuple" else item
    return _word(head)


def _layers(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)

    def refused(code: str, message: str, at: tuple[int, int] = place) -> list[Problem]:
        return [_problem(code, *at, message, example)]

    shape = checked.get("value")
    if isinstance(shape, Text) and shape.text not in _STRATA_SHAPES:
        message = "layers are drawn as bands or rings; write layers bands or layers rings, "
        return refused("setting_type", message + f"not layers {shape.text}")
    items = checked["items"].items
    low, high = _STRATA
    if not low <= len(items) <= high:
        message = f"layers hold {low} to {high} layers; {name} has {len(items)}"
        return refused("layers_items", message)
    shaped = (
        f"{name}'s items are layers, each a name or a tuple of the name, then its thickness, "
        'a quoted note or both, such as crust, (mantle, 2900) or (core, 3500, "iron")'
    )
    seen: list[str] = []
    thick: dict[str, float | None] = {}
    for item in items:
        word = _stratum_name(item)
        rest = item.items[1:] if isinstance(item, Seq) and item.kind == "tuple" else []
        numbers = [part for part in rest if isinstance(part, Number)]
        notes = [part for part in rest if isinstance(part, Text)]
        ordered = rest == [*numbers, *notes]
        if (
            word is None
            or not ordered
            or len(numbers) > 1
            or len(notes) > 1
            or (isinstance(item, Seq) and not rest)
        ):
            return refused("layers_items", shaped)
        if word in seen:
            return refused("layers_items", f"{name} names two layers {word}; name each once")
        seen.append(word)
        thick[word] = numbers[0].value if numbers else None
        if numbers and numbers[0].value <= 0:
            message = f"{name}'s layer {word} is {numbers[0].value:g} thick; a thickness is above 0"
            return refused("layers_items", message)
        for note in notes:
            at = (note.line, note.column)
            if len(note.text) > _STRATUM_NOTE:
                message = f"a layer's note holds at most {_STRATUM_NOTE} characters; "
                message += f"{note.text[:_SHOWN_MAX]!r} holds {len(note.text)}"
                return refused("over_cap", message, at)
            if problems := source_problems(note.text, *at):
                return problems
    given = [word for word, value in thick.items() if value is not None]
    bare = [word for word, value in thick.items() if value is None]
    if given and bare:
        message = f"{name} gives {given[0]} a thickness but not {bare[0]}; give every layer one "
        return refused("layers_items", message + "or none")
    return []


# A text of n characters is written inside its part with a character's room on each side, and a
# bar is laid at least about 40 characters wide, so each part keeps (n + 2)/40 of the longest bar.
def _tape_room(text: str, share: float) -> tuple[str, str] | None:
    need = (len(text) + 2) / _TAPE_ROOM
    if share >= need - 1e-9:
        return None
    return f"{math.floor(share * 100)}%", f"{math.ceil(need * 100)}%"


def _part_bar(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)

    def refused(code: str, message: str, at: tuple[int, int] = place) -> list[Problem]:
        return [_problem(code, *at, message, example)]

    shapes = (
        f"{name}'s items are parts, each a name and its value such as (rent, 900) or "
        '(rest, 300, "?"), or stacked bars, each a name and its parts such as (Ann, [(unit, 12)])'
    )
    items = checked["items"].items
    if not items:
        return refused(
            "too_few", f"{name} holds no parts; items lists each part as a name and its value"
        )
    pairs = [item.items if isinstance(item, Seq) and item.kind == "tuple" else [] for item in items]
    stacked = [
        len(pair) == 2 and isinstance(pair[1], Seq) and pair[1].kind == "list" for pair in pairs
    ]
    if any(stacked) and not all(stacked):
        return refused("part_bar_items", shapes)
    bars: list[tuple[str | None, list[Value]]] = [(None, list(items))]
    if all(stacked):
        bars = [(_word(pair[0]), pair[1].items) for pair in pairs]
        if any(word is None for word, _ in bars):
            return refused("part_bar_items", shapes)
        if len(bars) > _TAPE_BARS:
            message = f"{name} stacks {len(bars)} bars; a part bar stacks at most {_TAPE_BARS}"
            return refused("over_cap", message)
    words = [word for word, _ in bars]
    twice = next((word for n, word in enumerate(words) if word in words[:n]), None)
    if twice is not None:
        return refused("part_bar_items", f"{name} names two bars {twice}; name each once")
    long = next((word for word in words if word and len(word) > _TAPE_CHARS["bar"]), None)
    if long is not None:
        message = f"{name}'s bar {long} has a name of {len(long)} characters; a bar's name holds "
        message += f"at most {_TAPE_CHARS['bar']}"
        return refused("over_cap", message)
    rows: list[list[tuple[str, float, Text | None]]] = []
    for word, parts in bars:
        held = name if word is None else f"{name}'s bar {word}"
        if not parts:
            return refused("too_few", f"{held} holds no parts; give it at least one")
        if len(parts) > _TAPE_PARTS:
            message = f"{held} holds {len(parts)} parts; a bar holds at most {_TAPE_PARTS}"
            return refused("over_cap", message)
        row = []
        for part in parts:
            three = part.items if isinstance(part, Seq) and part.kind == "tuple" else []
            named = _word(three[0]) if three else None
            over = three[2] if len(three) == 3 else None
            if (
                len(three) not in (2, 3)
                or named is None
                or not isinstance(three[1], Number)
                or (len(three) == 3 and not isinstance(over, Text))
            ):
                return refused("part_bar_items", shapes)
            row.append((named, three[1].value, over))
        rows.append(row)
    every = [part for row in rows for part in row]
    low = next(((word, value) for word, value, _ in every if value <= 0), None)
    if low is not None:
        message = f"{name}'s part {low[0]} is {low[1]:g}; every part needs a value above 0"
        return refused("outside", message)
    kinds = list(dict.fromkeys(word for word, _, _ in every))
    if len(kinds) > _TAPE_NAMES:
        message = f"{name} names {len(kinds)} kinds of part, {', '.join(kinds)}; a part bar "
        message += f"colours at most {_TAPE_NAMES}, so parts of one kind share a name"
        return refused("over_cap", message)
    long = next((word for word in kinds if len(word) > _TAPE_CHARS["part"]), None)
    if long is not None:
        message = f"{name}'s part {long} has a name of {len(long)} characters; a part's name "
        message += f"holds at most {_TAPE_CHARS['part']}"
        return refused("over_cap", message)
    for word, value, over in every:
        if over is None:
            text = _held(value)
            if len(text) > _TAPE_CHARS["value"]:
                message = f"{name}'s part {word} writes {text}, {len(text)} characters; a value "
                message += f"holds at most {_TAPE_CHARS['value']}"
                return refused("over_cap", message)
            continue
        at = (over.line, over.column)
        if not over.text.strip():
            message = f"{name}'s part {word} has nothing over it; "
            message += 'write the unknown, such as "?"'
            return refused("setting_type", message, at)
        if len(over.text) > _TAPE_CHARS["over"]:
            message = f"the text over a part holds at most {_TAPE_CHARS['over']} characters; "
            message += f"{over.text[:_SHOWN_MAX]!r} holds {len(over.text)}"
            return refused("over_cap", message, at)
        if problems := source_problems(over.text, *at):
            return problems
    whole = checked.get("of")
    if isinstance(whole, Text) and len(whole.text) > _TAPE_CHARS["of"]:
        message = f"of holds at most {_TAPE_CHARS['of']} characters; "
        message += f"{whole.text[:_SHOWN_MAX]!r} holds {len(whole.text)}"
        return refused("over_cap", message, (whole.line, whole.column))
    longest = max(sum(value for _, value, _ in row) for row in rows)
    for row in rows:
        for word, value, over in row:
            text = _held(value) if over is None else over.text
            room = _tape_room(text, value / longest)
            if room is not None:
                message = f"{word} is {_held(value)}, {room[0]} of the longest bar, and its text "
                message += f"needs {room[1]}. The value is the lesson's figure and stays; never "
                message += f"change it to make room. {_ANOTHER_BLOCK}"
                return refused("part_bar_room", message)
        start = 0
        for end in range(1, len(row) + 1):
            if end < len(row) and row[end][0] == row[start][0]:
                continue
            word = row[start][0]
            room = _tape_room(word, sum(value for _, value, _ in row[start:end]) / longest)
            if room is not None:
                message = f"{word} takes {room[0]} of the longest bar, and its name needs "
                message += f"{room[1]}. The figure stays and the name is never cut to a letter. "
                message += _ANOTHER_BLOCK
                return refused("part_bar_room", message)
            start = end
    return []


Corner = tuple[float, float]


def _from_sides(a: float, b: float, c: float) -> list[Corner]:
    x = (a * a + c * c - b * b) / (2 * a)
    return [(0.0, 0.0), (a, 0.0), (x, math.sqrt(max(c * c - x * x, 0.0)))]


def _turn(a: Corner, b: Corner, c: Corner) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _meet(p: Corner, q: Corner, r: Corner, s: Corner) -> bool:
    d1, d2, d3, d4 = _turn(r, s, p), _turn(r, s, q), _turn(p, q, r), _turn(p, q, s)
    if d1 * d2 < 0 and d3 * d4 < 0:
        return True

    def on(a: Corner, b: Corner, c: Corner, d: float) -> bool:
        inside = min(a[0], b[0]) <= c[0] <= max(a[0], b[0])
        return d == 0 and inside and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    return on(r, s, p, d1) or on(r, s, q, d2) or on(p, q, r, d3) or on(p, q, s, d4)


# Interior angles in degrees of a simple polygon, whichever way round its corners run.
def _angles(corners: list[Corner]) -> list[float]:
    n = len(corners)
    area = sum(_turn((0.0, 0.0), corners[i], corners[(i + 1) % n]) for i in range(n))
    angles = []
    for i, (cx, cy) in enumerate(corners):
        (px, py), (qx, qy) = corners[i - 1], corners[(i + 1) % n]
        a, b = (px - cx, py - cy), (qx - cx, qy - cy)
        cross = b[0] * a[1] - b[1] * a[0]
        dot = a[0] * b[0] + a[1] * b[1]
        angles.append(math.degrees(math.atan2(cross if area > 0 else -cross, dot)) % 360)
    return angles


def _polygon_fault(name: str, corners: list[Corner], when: str) -> str | None:
    n = len(corners)
    for i, j in combinations(range(n), 2):
        if corners[i] == corners[j]:
            x, y = corners[i]
            return f"{name}'s corners {i + 1} and {j + 1} are both at ({x:g}, {y:g}){when}"
    sides = [(corners[i], corners[(i + 1) % n]) for i in range(n)]
    for i, j in combinations(range(n), 2):
        if j - i in (1, n - 1):
            continue
        if _meet(*sides[i], *sides[j]):
            return (
                f"{name}'s sides {i + 1} and {j + 1} cross{when}; "
                "list the corners in order round the shape"
            )
    for i, angle in enumerate(_angles(corners)):
        if abs(angle - 180) < _STRAIGHT:
            return f"{name}'s corner {i + 1} is a straight 180 degrees{when}; leave it out"
        if min(angle, 360 - angle) < _SHARP:
            return (
                f"{name}'s corner {i + 1} is {angle:.1f} degrees{when}; "
                f"each corner is at least {_SHARP:g} and at most {360 - _SHARP:g}"
            )
    lengths = [math.dist(*side) for side in sides]
    short = min(range(n), key=lambda i: lengths[i])
    if lengths[short] * _THIN < max(lengths):
        return (
            f"{name}'s side {short + 1} is {lengths[short]:.3g} long{when}, under a tenth of "
            f"its longest side, {max(lengths):.3g}"
        )
    return None


def _shape(
    declaration: Declaration, checked: dict[str, CheckedValue], known: _Known, example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    items = checked["value"].items
    taken = (
        f"{name} takes its corners as pairs, such as [(0, 0), (4, 0), (4, 3)], or a triangle's "
        "three sides, such as [3, 4, 5]"
    )
    fixed: list[Corner] = []
    moving: list[tuple[str, int]] = []
    dialed: set[int] = set()
    if items and all(isinstance(item, Number) for item in items):
        sides = [item.value for item in items]
        if len(sides) != 3:
            message = f"{name} gives {len(sides)} side lengths; sides make a triangle of 3, such "
            message += "as [3, 4, 5], and any other shape takes its corners"
            return refused("setting_type", message)
        if (bad := next((side for side in sides if side <= 0), None)) is not None:
            return refused("setting_type", f"{name}'s side {bad:g} is no length; each is above 0")
        longest = max(sides)
        if longest >= sum(sides) - longest:
            a, b, c = sides
            message = f"{name}'s sides {a:g}, {b:g} and {c:g} close no triangle: {longest:g} is "
            message += "not shorter than the other two together"
            return refused("shape_sides", message)
        fixed = _from_sides(*sides)
    else:
        low, high = _CORNERS
        for i, item in enumerate(items):
            pair = item.items if isinstance(item, Seq) and item.kind == "tuple" else []
            if len(pair) != 2:
                return refused("setting_type", taken)
            numbers = []
            for k, part in enumerate(pair):
                if isinstance(part, Number):
                    numbers.append(part.value)
                    continue
                word = _word(part)
                if word is None:
                    return refused("setting_type", taken)
                kind = known.kinds.get(word)
                if kind is None:
                    message = f"{word} is not declared; declare it before this line"
                    return refused("unknown_name", message)
                dial = known.dials.get(word)
                if dial is None or not isinstance(dial.value, float) or dial.low is None:
                    message = f"a corner of {name} takes numbers or number dials; {word} is "
                    message += f"of kind {kind}" if kind != "dial" else "no number dial"
                    return refused("wrong_kind", message)
                numbers.append(dial.value)
                moving.append((word, 2 * i + k))
                dialed.add(i)
            fixed.append((numbers[0], numbers[1]))
        if not low <= len(fixed) <= high:
            code = "too_few" if len(fixed) < low else "over_cap"
            return refused(code, f"{name} has {len(fixed)} corners; a shape has {low} to {high}")
        if len(dialed) > 1:
            first, second = sorted(dialed)[:2]
            message = f"dials move corners {first + 1} and {second + 1} of {name}; "
            message += "a dial may move one corner"
            return refused("shape_dial", message)
        if dialed and len(fixed) != 3:
            message = f"a dial moves a corner of {name}, which has {len(fixed)} corners; only a "
            message += "triangle's corner may move"
            return refused("shape_dial", message)
    dials = sorted({word for word, _ in moving})
    ends = [(known.dials[word].low, known.dials[word].high) for word in dials]
    if (fault := _polygon_fault(name, fixed, "")) is not None:
        return refused("shape_corner", fault)
    facing: dict[bool, str] = {}
    for values in product(*ends) if dials else []:
        at = dict(zip(dials, values, strict=True))
        flat = [number for corner in fixed for number in corner]
        for word, slot in moving:
            flat[slot] = at[word]
        corners = list(zip(flat[::2], flat[1::2], strict=True))
        said = " and ".join(f"{word} is {at[word]:g}" for word in dials)
        if (fault := _polygon_fault(name, corners, f" when {said}")) is not None:
            return refused("shape_corner", fault)
        facing.setdefault(_turn(*corners) > 0, said)
    # The area is linear in the moving corner, so one sign at every end holds it on one side of
    # the other two corners' line across the whole range, and the ends bound every angle.
    if len(facing) == 2:
        one, other = facing.values()
        message = f"{name}'s corner {min(dialed) + 1} lies on one side of the line through the "
        message += f"other two when {one} and on the other when {other}; keep it to one side"
        return refused("shape_corner", message)
    count = len(fixed)
    nodes = checked.get("nodes")
    if isinstance(nodes, Seq):
        names = [_word(item) for item in nodes.items]
        if None in names:
            return refused("setting_type", "nodes holds names, such as [A, B, C]")
        if len(names) != count:
            message = f"{name} names {len(names)} corners and has {count}; nodes names each "
            message += "corner once"
            return refused("shape_names", message)
        twice = next((each for n, each in enumerate(names) if each in names[:n]), None)
        if twice is not None:
            return refused("shape_names", f"{name} names two corners {twice}; name each once")
        long = next((each for each in names if len(each) > _CORNER_CHARS), None)
        if long is not None:
            message = f"a corner's name holds at most {_CORNER_CHARS} characters; {long!r} holds "
            return refused("over_cap", message + str(len(long)))
    marks = checked.get("items")
    if isinstance(marks, Seq):
        listed = ", ".join(_MARKS[:-1]) + f" and {_MARKS[-1]}"
        words = [_word(item) for item in marks.items]
        if None in words:
            return refused("setting_type", f"items holds marks, any of {listed}")
        stray = next((word for word in words if word not in _MARKS), None)
        if stray is not None:
            return refused("shape_marks", f"there is no mark {stray}; the marks are {listed}")
        twice = next((each for n, each in enumerate(words) if each in words[:n]), None)
        if twice is not None:
            return refused("shape_marks", f"{name} marks {twice} twice; mark each once")
        if "height" in words and count != 3:
            message = f"height marks a triangle's height; {name} has {count} corners"
            return refused("shape_marks", message)
    return []


def _stack(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    held = len(checked["items"].items)
    if held > _STACK_MAX:
        message = f"{name} holds {held} items; a stack holds at most {_STACK_MAX}"
        return [_problem("over_cap", *place, message, example)]
    framed = checked.get("names")
    pairs = f'{name}\'s names are pairs of a box and the values it holds, such as (fact3, "n = 3")'
    given: list[str] = []
    for item in framed.items if isinstance(framed, Seq) else []:
        pair = item.items if isinstance(item, Seq) and item.kind == "tuple" else []
        box = _word(pair[0]) if len(pair) == 2 else None
        if box is None or not isinstance(pair[1], Text):
            return [_problem("setting_type", *place, pairs, example)]
        if box in given:
            message = f"{name} gives the box {box} its values twice; give each box once"
            return [_problem("setting_type", *place, message, example)]
        given.append(box)
        text, at = pair[1].text, (pair[1].line, pair[1].column)
        if not text.strip():
            message = f"{name}'s box {box} holds no values; leave it out of names instead"
            return [_problem("setting_type", *at, message, example)]
        if len(text) > _FRAME_CHARS:
            message = f"a box's values in a stack hold at most {_FRAME_CHARS} characters; "
            message += f"{text[:_SHOWN_MAX]!r} holds {len(text)}"
            return [_problem("over_cap", *at, message, example)]
        if problems := source_problems(text, *at):
            return problems
    return []


def _framed(known: _Known, steps: list[SceneStep]) -> list[Problem]:
    problems = []
    moves = [
        move for step in steps for stage in step.stages for plan in stage for move in plan.moves
    ]
    for scene_object in known.objects.values():
        framed = scene_object.settings.get("names")
        if scene_object.kind != "stack" or not isinstance(framed, Seq):
            continue
        dial = f"{scene_object.name}.items"
        held = {*known.dials[dial].value}
        held.update(item for move in moves if move.dial == dial for item in move.to)
        for item in framed.items:
            box = item.items[0].name
            if box in held:
                continue
            line, column = known.places[scene_object.name]
            message = f"{scene_object.name}'s names gives values to {box}, which it never holds; "
            message += "name a box its items start with or a push puts on it"
            problems.append(_problem("unknown_name", line, column, message))
    return problems


def _bezier(a: float, b: float, t: float) -> float:
    u = 1 - t
    return 3 * u * u * t * a + 3 * u * t * t * b + t * t * t


# ease.mjs's easer: each of the steps eases on its own curve, the bezier solved by bisection.
def _eased(ease: list[float], p: float, steps: int) -> float:
    x1, y1, x2, y2 = ease
    if p <= 0 or p >= 1:
        return min(max(p, 0.0), 1.0)
    done = min(math.floor(p * steps), steps - 1)
    part = p * steps - done
    low, high = 0.0, 1.0
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if _bezier(x1, x2, middle) < part else (low, middle)
    return (done + _bezier(y1, y2, (low + high) / 2)) / steps


# The most a motion moves its dial, as a share of its whole move, in any one frame, at the
# shortest time a clause can fit it to.
def _peak(plan: MotionPlan, theme: Theme) -> float:
    seconds = plan.duration_s / (theme.speed.most if plan.fit == "clause" else 1)
    count = max(1, math.ceil(seconds * _FLIGHT_FPS * _FLIGHT_SAMPLES))
    ease = theme.easings["standard" if plan.ease == "default" else plan.ease]
    shares = [_eased(ease, k / count, plan.steps) for k in range(count + 1)]
    shares += [1.0] * _FLIGHT_SAMPLES
    return max(shares[k + _FLIGHT_SAMPLES] - shares[k] for k in range(count + 1))


# The highest value a box's setting takes over one stage: its number, or its dial at either end.
def _highest(box: SceneObject, key: str, fallback: float, ends: list[dict]) -> float:
    value = box.settings.get(key)
    if isinstance(value, Number):
        return value.value
    if not isinstance(value, Ref):
        return fallback
    return max(each[value.name] for each in ends)


# A dot's run is rate times at along its path, so a frame's step in at moves it by rate times
# that step and a frame's step in rate by at times it; a stage's moves are summed at their peaks.
def _flights(known: _Known, steps: list[SceneStep], snapshots: list[dict]) -> list[Problem]:
    problems = []
    boxes = [o for o in known.objects.values() if o.kind == "particle_box"]
    for step, before in zip(steps, snapshots, strict=False):
        running = dict(before)
        for stage in step.stages:
            ends = dict(running)
            ends.update((m.dial, m.to) for plan in stage for m in plan.moves)
            for box in boxes:
                at = _highest(box, "at", 0.0, [running, ends])
                rate = _highest(box, "rate", 1.0, [running, ends])
                reads = {
                    box.settings[key].name: other
                    for key, other in (("at", rate), ("rate", at))
                    if isinstance(box.settings.get(key), Ref)
                }
                shares = [
                    (
                        _FLIGHT_RUN
                        * reads[m.dial]
                        * abs(m.to - running[m.dial])
                        * _peak(plan, known.theme),
                        plan,
                        m.dial,
                    )
                    for plan in stage
                    for m in plan.moves
                    if m.dial in reads and isinstance(m.to, float)
                ]
                far = sum(share for share, _, _ in shares)
                if far <= _FLIGHT_FRAME:
                    continue
                _, plan, dial = max(shares, key=lambda each: each[0])
                message = (
                    f"{box.name}'s dots would jump: {plan.verb} {dial} moves the fastest dot "
                    f"{far:.3f} of the box's width in a frame, more than {_FLIGHT_FRAME:g}; walk at "
                    "on a dial with a fine by, and turn rate only while at stands at 0"
                )
                example = "t = dial 0 range 0..40 by 0.05"
                problems.append(_problem("particle_jump", plan.line, 1, message, example))
            running = ends
    return problems


def _histogram(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    items = checked["items"].items

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    if not items:
        return refused("too_few", f"{name} holds no bins; items lists 2 or more counts")
    if len(items) == 1:
        return refused("too_few", f"{name} holds 1 bin; a histogram needs at least 2")
    if not all(isinstance(item, Number) for item in items):
        return refused("setting_type", f"{name}'s items are counts, numbers such as 12")
    for n, item in enumerate(items, start=1):
        if item.value < 0:
            return refused(
                "setting_type", f"{name}'s bin {n} holds {item.value:g}; a count is never below 0"
            )
    spans = _spans(declaration, checked, example)
    if spans:
        return spans
    span = checked.get("range")
    if not isinstance(span, Span):
        return []
    shown = f"range {span.low:g}..{span.high:g}"
    if span.low >= span.high:
        return refused("setting_type", f"{name}'s {shown} needs its low below its high")
    if span.low != 0:
        return refused("setting_type", f"{name}'s {shown} must start at 0, where every count does")
    for n, item in enumerate(items, start=1):
        if item.value > span.high:
            return refused("outside", f"{name}'s bin {n} at {item.value:g} is outside its {shown}")
    return []


# A dial is held to its whole declared range, not its start, since turn, walk and the learner can
# move it anywhere in that range.
def _gauge(
    declaration: Declaration, checked: dict[str, CheckedValue], known: _Known, example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    span, reads = checked["range"], checked["reads"]
    shown = f"range {span.low:g}..{span.high:g}"
    if span.low >= span.high:
        message = f"{name}'s range needs its low below its high"
        return [_problem("setting_type", *place, message, example)]
    if isinstance(reads, Number):
        if span.low <= reads.value <= span.high:
            return []
        message = f"{name} reads {reads.value:g}, outside its {shown}"
        return [_problem("outside", *place, message, example)]
    word = _word(reads)
    dial = known.dials.get(word) if word is not None else None
    if dial is None or dial.low is None or dial.high is None:
        return []
    if span.low <= dial.low and dial.high <= span.high:
        return []
    message = f"{name} reads {word}, which runs {dial.low:g}..{dial.high:g}, past its {shown}; "
    message += f"give {name} a range that holds every value of {word}"
    return [_problem("outside", *place, message, example)]


def _pictogram(
    declaration: Declaration,
    scope: Scope | None,
    checked: dict[str, CheckedValue],
    known: _Known,
    example: str,
) -> ExprValue | list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    items = checked["items"].items

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    if not items:
        message = f"{name} holds no groups; items lists 1 to {_GROUPS}, such as [(sick, 10)]"
        return refused("too_few", message)
    if len(items) > _GROUPS:
        return refused("over_cap", f"{name} holds {len(items)} groups; at most {_GROUPS}")
    pairs = [
        item.items
        for item in items
        if isinstance(item, Seq) and item.kind == "tuple" and len(item.items) == 2
    ]
    if len(pairs) < len(items) or not all(_word(first) for first, _ in pairs):
        return refused(
            "setting_type", f"{name}'s items are pairs of a name and a count, such as (sick, 10)"
        )
    words = [_word(first) for first, _ in pairs]
    twice = [word for n, word in enumerate(words) if word in words[:n]]
    if twice:
        return refused("duplicate_group", f"{name} names two groups {twice[0]}; name each once")
    icon = checked.get("icon")
    if isinstance(icon, Text) and icon.text not in _ICON_KINDS:
        message = f"there is no icon {icon.text}; the icons are {', '.join(_ICON_KINDS)}"
        return refused("unknown_icon", message)
    by = checked.get("by")
    low, high = _BY
    if isinstance(by, Number) and not (by.value.is_integer() and low <= by.value <= high):
        message = f"by is a whole number from {low} to {high}; {name}'s is {by.value:g}"
        return refused("setting_type", message)
    trees: list[Expr] = []
    for _, count in pairs:
        result = _expression(count, _COUNT, *place, scope, known, example)
        if isinstance(result, list):
            return result
        trees.append(result.tree)
    return ExprValue(tree=trees[0] if len(trees) == 1 else Tuple(items=trees), params=[])


# Each pan's counts and weights become expressions the page evaluates, one entry per kind of box,
# and a name keeps one weight on both pans, compared as written.
def _balance(
    declaration: Declaration,
    scope: Scope | None,
    checked: dict[str, CheckedValue],
    known: _Known,
    example: str,
) -> dict[str, CheckedValue] | list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    def joined(trees: list[Expr]) -> ExprValue:
        return ExprValue(tree=trees[0] if len(trees) == 1 else Tuple(items=trees), params=[])

    weighs: dict[str, str] = {}
    settled: dict[str, CheckedValue] = {}
    for pan in _PANS:
        items = checked[pan].items
        if not items:
            message = f"{name}'s {pan} pan holds nothing; {pan} lists 1 to {_PAN_KINDS} kinds of "
            return refused("too_few", message + "box, such as [(1, 3)]")
        if len(items) > _PAN_KINDS:
            message = f"{name}'s {pan} pan holds {len(items)} kinds of box; at most {_PAN_KINDS}"
            return refused("over_cap", message)
        counts: list[Expr] = []
        weights: list[Expr] = []
        for item in items:
            entry = item.items if isinstance(item, Seq) and item.kind == "tuple" else []
            what = entry[0] if entry else None
            word = _word(what)
            if len(entry) not in (2, 3) or not (isinstance(what, Number) or word is not None):
                message = f"{name}'s {pan} pan holds pairs of a number and how many, such as "
                message += "(1, 3), or a name, how many and its weight, such as (x, 1, 4)"
                return refused("setting_type", message)
            if isinstance(what, Number):
                if len(entry) == 3:
                    message = f"a number box weighs its own number; ({_held(what.value)}, 2) is "
                    message += f"two boxes of {_held(what.value)}, and a name takes a weight"
                    return refused("setting_type", message)
                shown = _held(what.value)
                weight: ExprValue | list[Problem] = ExprValue(tree=Num(value=what.value), params=[])
            else:
                shown = word or ""
                if len(entry) == 2:
                    message = f"{name}'s box {shown} needs its weight, as in ({shown}, 1, 4)"
                    return refused("setting_type", message)
                weight = _expression(entry[2], _WEIGHT, *place, scope, known, example)
                if isinstance(weight, list):
                    return weight
                written = expr_text(weight.tree)
                if weighs.setdefault(shown, written) != written:
                    message = f"{name} weighs {shown} as {weighs[shown]} and as {written}; a box "
                    message += "weighs the same on both pans"
                    return refused("balance_weight", message)
            if len(shown) > _BOX_CHARS:
                message = f"{name}'s box {shown} has {len(shown)} characters; a box holds at "
                return refused("over_cap", message + f"most {_BOX_CHARS}")
            count = _expression(entry[1], _COUNT, *place, scope, known, example)
            if isinstance(count, list):
                return count
            counts.append(count.tree)
            weights.append(weight.tree)
        settled[f"{pan}_counts"] = joined(counts)
        settled[f"{pan}_weights"] = joined(weights)
    return settled


# A particle box's counts become one expression the page evaluates, as a pictogram's do, and each
# number it reads, fixed or a dial, stays inside its range at every value the dial takes.
def _particle_box(
    declaration: Declaration,
    scope: Scope | None,
    checked: dict[str, CheckedValue],
    known: _Known,
    example: str,
) -> ExprValue | list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    items = checked["items"].items
    if not items:
        message = f"{name} holds no groups; items lists 1 to {_DOT_GROUPS}, such as [(oxygen, 40)]"
        return refused("too_few", message)
    if len(items) > _DOT_GROUPS:
        return refused("over_cap", f"{name} holds {len(items)} groups; at most {_DOT_GROUPS}")
    pairs = [
        item.items
        for item in items
        if isinstance(item, Seq) and item.kind == "tuple" and len(item.items) == 2
    ]
    if len(pairs) < len(items) or not all(_word(first) for first, _ in pairs):
        message = f"{name}'s items are pairs of a name and a count, such as (oxygen, 40)"
        return refused("setting_type", message)
    groups = [_word(first) for first, _ in pairs]
    twice = [group for n, group in enumerate(groups) if group in groups[:n]]
    if twice:
        return refused("duplicate_group", f"{name} names two groups {twice[0]}; name each once")
    for key, (low, high) in _DOT_RANGES.items():
        value = checked.get(key)
        if isinstance(value, Number) and not low <= value.value <= high:
            message = f"{name}'s {key} is {value.value:g}; it runs {low:g} to {high:g}"
            return refused("outside", message)
        word = _word(value) if value is not None else None
        dial = known.dials.get(word) if word is not None else None
        if dial is None or dial.low is None or dial.high is None:
            continue
        if not (low <= dial.low and dial.high <= high):
            message = f"{name}'s {key} reads {word}, which runs {dial.low:g}..{dial.high:g}, "
            return refused("outside", message + f"past {low:g}..{high:g}")
    wall = checked.get("wall")
    if isinstance(wall, Number):
        if len(groups) != 2:
            message = f"{name}'s wall parts two groups, one on each side; it holds {len(groups)}"
            return refused("particle_wall", message)
        if wall.value < 0:
            return refused("outside", f"{name}'s wall lifts at {wall.value:g}; at 0 or later")
    react = checked.get("react")
    if isinstance(react, Seq):
        named = [_word(each) for each in react.items]
        if len(named) != 3 or None in named:
            message = f"{name}'s react is three groups (a, b, c), an a meeting a b turning both c, "
            return refused("setting_type", message + "such as (sick, well, sick)")
        stray = next((each for each in named if each not in groups), None)
        if stray is not None:
            message = f"{name}'s react names {stray}, which is not one of its groups "
            return refused("particle_react", message + ", ".join(groups))
        if named[0] == named[1]:
            message = f"{name}'s react meets {named[0]} with itself; its first two groups differ"
            return refused("particle_react", message)
    trail = checked.get("trail")
    if isinstance(trail, Text) and trail.text not in groups:
        message = f"{name}'s trail names {trail.text}, which is not one of its groups "
        return refused("particle_trail", message + ", ".join(groups))
    flight = [key for key in _FLIGHT if key in checked]
    if "phase" in checked and flight:
        message = f"{name} sets phase and {flight[0]}; a wall, react or count is for a gas, so "
        return refused("particle_phase", message + "leave phase out")
    trees: list[Expr] = []
    for _, count in pairs:
        result = _expression(count, _COUNT, *place, scope, known, example)
        if isinstance(result, list):
            return result
        trees.append(result.tree)
    return ExprValue(tree=trees[0] if len(trees) == 1 else Tuple(items=trees), params=[])


def _scatter(
    declaration: Declaration, checked: dict[str, CheckedValue], known: _Known, example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    items = checked["items"].items
    if not items:
        message = f"{name} holds no dots; items lists 1 to {known.theme.caps.list_length}"
        return [_problem("too_few", *place, message, example)]
    host = known.objects.get(checked["on"].name)
    if host is None:
        return []
    paired = host.kind == "axes"
    dots: list[tuple[float, ...]] = []
    for item in items:
        if paired and isinstance(item, Seq) and item.kind == "tuple" and len(item.items) == 2:
            numbers = tuple(each.value for each in item.items if isinstance(each, Number))
        else:
            numbers = (item.value,) if not paired and isinstance(item, Number) else ()
        if len(numbers) != (2 if paired else 1):
            message = "on axes each item is a pair of numbers such as (1, 2)"
            if not paired:
                message = "on a number line each item is one number"
            return [_problem("setting_type", *place, message, example)]
        dots.append(numbers)
    x = host.settings["x"]
    y = host.settings["y"] if paired else None
    problems = []
    for dot in dots:
        if x.low <= dot[0] <= x.high and (y is None or y.low <= dot[1] <= y.high):
            continue
        if y is None:
            ranges = f"range is {x.low:g}..{x.high:g}"
        else:
            ranges = f"ranges are x {x.low:g}..{x.high:g} and y {y.low:g}..{y.high:g}"
        shown = f"{dot[0] + 0.0:g}" if y is None else _shown(*dot)
        message = f"{name}'s dot {shown} lies outside {host.name}, whose {ranges}"
        problems.append(_problem("outside", *place, message, example))
    if problems:
        return problems
    counts = Counter(dots)
    if paired:
        return [
            _problem("duplicate_dot", *place, f"{name} puts two dots at {_shown(*dot)}", example)
            for dot, count in counts.items()
            if count > 1
        ]
    return [
        _problem(
            "stacked",
            *place,
            f"{name} stacks {count} dots at {value + 0.0:g} on {host.name}; at most {_STACK}",
            example,
        )
        for (value,), count in counts.items()
        if count > _STACK
    ]


def _parametric(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    tree = checked["value"].tree
    problems = []
    if not (isinstance(tree, Tuple) and len(tree.items) == 2):
        message = f'{name}\'s value takes a pair such as "(cos(2*pi*t), sin(2*pi*t))"'
        problems.append(_problem("setting_type", *place, message, example))
    span = checked.get("range")
    if isinstance(span, Span) and span.low >= span.high:
        message = f"{name}'s range {span.low:g}..{span.high:g} needs its low below its high"
        problems.append(_problem("setting_type", *place, message, example))
    return problems


def _contour(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    tree = checked["value"].tree
    items = checked["level"].items
    low, high = _LEVELS

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    if isinstance(tree, Tuple):
        return refused("setting_type", _single(name))
    if len(items) < low:
        return refused("too_few", f"{name} lists no levels; list {low} to {high} heights")
    if len(items) > high:
        return refused("over_cap", f"{name} lists {len(items)} levels; at most {high}")
    if not all(isinstance(item, Number) for item in items):
        return refused("setting_type", f"each level of {name} is one number")
    counts = Counter(item.value for item in items)
    return [
        _problem("duplicate_level", *place, f"{name} lists level {level:g} twice", example)
        for level, count in counts.items()
        if count > 1
    ]


# A step far below its range overflows the quotient to inf, which has no floor; it is counted as
# inf and refused by the cap like any other count past it.
def _field_steps(span: Span, by: float) -> float:
    steps = (span.high - span.low) / by + _FIELD_SLACK
    return math.floor(steps) if math.isfinite(steps) else steps


def _field_centres(span: Span, by: float) -> list[float]:
    count = int(_field_steps(span, by))
    start = span.low + (span.high - span.low - count * by) / 2
    return [start + (i + 0.5) * by for i in range(count)]


def _vector_field(
    declaration: Declaration, checked: dict[str, CheckedValue], known: _Known, example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    tree = checked["value"].tree
    if not (isinstance(tree, Tuple) and len(tree.items) == 2):
        return refused("setting_type", f'{name}\'s value takes a pair such as "(-y, x)"')
    by = checked["by"].value
    if by <= 0:
        return refused("setting_type", f"{name}'s by {by:g} needs to be above 0")
    axes = known.objects.get(checked["on"].name)
    if axes is None:
        return []
    for key in ("x", "y"):
        span = axes.settings[key]
        count = _field_steps(span, by)
        runs = f"{axes.name}'s {key} range {span.low:g}..{span.high:g}"
        if count <= 0:
            return refused("too_few", f"{name}'s by {by:g} is longer than {runs}, so no arrow fits")
        if count > _FIELD_SIDE:
            message = f"{name}'s grid puts {count:g} arrows across {runs}; at most {_FIELD_SIDE}"
            return refused("over_cap", message + " a side")
    return []


def _span_of(value: CheckedValue, known: _Known) -> tuple[float, float] | None:
    if isinstance(value, Number):
        return value.value, value.value
    dial = known.dials.get(_word(value))
    return None if dial is None else (dial.low, dial.high)


def _form(value: CheckedValue | None) -> str:
    return value.text if isinstance(value, Text) else "transverse"


# A sum's parts are added point by point, so its crests can reach the sum of their amplitudes and
# the y range is held to that. A damped part fades from its own axes' left end, so where that end
# sits right of the sum's, the sum draws the part larger over the gap; 64 only keeps exp from
# overflowing.
def _wave(
    declaration: Declaration, checked: dict[str, CheckedValue], known: _Known, example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    form = _form(checked.get("value"))
    if form not in _WAVE_FORMS:
        message = "a wave is transverse, longitudinal or standing; write wave standing, "
        return refused("setting_type", f"{message}not wave {form}")
    axes = known.objects.get(checked["on"].name)
    if axes is None:
        return []
    x, y = axes.settings["x"], axes.settings["y"]
    parts = checked.get("from")
    if isinstance(parts, Seq):
        given = [key for key in ("value", *_WAVE_KEYS) if key in checked]
        if given:
            key = "form" if given[0] == "value" else given[0]
            return refused("setting_type", f"{name} adds the waves in from, so it takes no {key}")
        if len(parts.items) not in _WAVE_PARTS:
            message = f"{name} adds {len(parts.items)} waves; from holds 2 or 3, such as [a, b]"
            return refused("too_few" if len(parts.items) < 2 else "over_cap", message)
        reach = 0.0
        for item in parts.items:
            word = _word(item)
            if word is None:
                return refused("setting_type", "from takes the names of waves, such as [a, b]")
            found = known.kinds.get(word)
            if found is None:
                return refused(
                    "unknown_name", f"{word} is not declared; declare it before this line"
                )
            if found != "wave":
                return refused("wrong_kind", f"from takes waves; {word} is of kind {found}")
            part = known.objects.get(word)
            if part is None:
                return []
            if "from" in part.settings:
                return refused("wrong_kind", f"from takes waves that are not sums; {word} is one")
            if _form(part.settings.get("value")) == "longitudinal":
                message = f"{name} adds waves drawn as curves; {word} is longitudinal"
                return refused("wrong_kind", message)
            amplitude = _span_of(part.settings["amplitude"], known)
            under = known.objects.get(part.settings["on"].name)
            if amplitude is None or under is None:
                return []
            damping = part.settings.get("damping")
            lead = under.settings["x"].low - x.low
            grown = damping.value * lead if isinstance(damping, Number) and lead > 0 else 0.0
            reach += amplitude[1] * math.exp(min(grown, 64))
    else:
        if "amplitude" not in checked or "wavelength" not in checked:
            message = f"{name} needs amplitude and wavelength, or from to add waves such as [a, b]"
            return refused("missing_setting", message)
        amplitude = _span_of(checked["amplitude"], known)
        wavelength = _span_of(checked["wavelength"], known)
        if amplitude is None or wavelength is None:
            return []
        for key, (low, _) in (("amplitude", amplitude), ("wavelength", wavelength)):
            if low <= 0:
                return refused("setting_type", f"{name}'s {key} {low:g} needs to be above 0")
        damping = checked.get("damping")
        if isinstance(damping, Number) and damping.value < 0:
            message = f"{name}'s damping {damping.value:g} is below 0; a wave only fades"
            return refused("setting_type", message)
        runs = f"{axes.name}'s x range {x.low:g}..{x.high:g}"
        count = (x.high - x.low) / wavelength[0]
        if count > _WAVELENGTHS + _FIELD_SLACK:
            message = f"{name} fits {count:.3g} wavelengths across {runs}; at most {_WAVELENGTHS}"
            return refused("over_cap", message)
        if form == "standing":
            if not isinstance(checked["wavelength"], Number):
                message = f"{name} is standing, so its wavelength is a number its ends fix"
                return refused("setting_type", message)
            if "damping" in checked:
                return refused("setting_type", f"{name} is standing, so it takes no damping")
            halves = 2 * count
            if abs(halves - round(halves)) > _HALVES_SLACK:
                message = (
                    f"{name} is fixed at both ends of {runs}, so that range holds a whole number "
                    f"of half wavelengths; it holds {halves:.3g}"
                )
                return refused("outside", message)
        if form == "longitudinal":
            most = wavelength[0] / (2 * math.pi)
            if amplitude[1] >= most:
                message = (
                    f"{name}'s dots would pass each other: a longitudinal wave's amplitude stays "
                    f"below its wavelength over 2 pi, {most:.3g} here"
                )
                return refused("outside", message)
            half = (x.high - x.low) / 2
            if amplitude[1] >= half:
                message = (
                    f"{name}'s dots rest an amplitude in from each end of {runs}, so its amplitude "
                    f"stays below half that range, {half:g} here"
                )
                return refused("outside", message)
            return []
        reach = amplitude[1]
    if reach > y.high or -reach < y.low:
        message = (
            f"{name} swings {reach:g} above and below 0, past {axes.name}'s y range "
            f"{y.low:g}..{y.high:g}"
        )
        return refused("outside", message)
    return []


def _single(name: str) -> str:
    return f'{name}\'s value is one number at each (x, y), such as "4 - x^2 - y^2"'


def _axes_name(name: str, known: _Known) -> str | None:
    seen = known.objects.get(name)
    while seen is not None and seen.kind != "axes":
        on = seen.settings.get("on")
        seen = known.objects.get(on.name) if isinstance(on, Ref) else None
    return seen.name if seen is not None else None


def _brace(
    declaration: Declaration, card: BlockCard, checked: dict[str, CheckedValue], known: _Known
) -> list[Problem]:
    place = (declaration.line, declaration.column)
    items = checked["between"].items
    kinds = next(spec.kinds for spec in card.settings if spec.key == "between")

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, card.example)]

    if len(items) != 2:
        return refused(
            "over_cap", f"between holds {len(items)} items; a brace spans exactly two points"
        )
    for item in items:
        if not isinstance(item, Ref) or item.index is not None:
            if isinstance(item, Number):
                shown = f"{item.value:g}"
            elif isinstance(item, Ref):
                shown = f"{item.name}[{item.index}]"
            else:
                shown = f"a {item.kind}"
            return refused(
                "setting_type", f"between takes two points, such as (a, b); {shown} is not a name"
            )
        found = known.kinds.get(item.name)
        if found is None:
            return refused(
                "unknown_name", f"{item.name} is not declared; declare it before this line"
            )
        if found not in kinds:
            message = f"between takes a {' or '.join(kinds)}; {item.name} is of kind {found}"
            return refused("wrong_kind", message)
    first, second = (item.name for item in items)
    if first == second:
        return refused("wrong_kind", f"between takes two different points; {first} is named twice")
    axes = [_axes_name(name, known) for name in (first, second)]
    if axes[0] != axes[1]:
        message = (
            f"between takes two points on one axes; {first} is on {axes[0]} "
            f"and {second} is on {axes[1]}"
        )
        return refused("wrong_kind", message)
    return []


def _array(
    declaration: Declaration, checked: dict[str, CheckedValue], known: _Known, example: str
) -> list[Problem]:
    place = (declaration.line, declaration.column)
    items = checked["items"].items
    if not items:
        cap = known.theme.caps.list_length
        message = f"{declaration.name} holds no cells; an array holds 1 to {cap}"
        return [_problem("too_few", *place, message, example)]
    if not all(isinstance(item, Number) or _word(item) for item in items):
        message = "an array's items are numbers or names, such as [5, 2, 8] or [cat, box]"
        return [_problem("setting_type", *place, message, example)]
    words = [word for item in items if (word := _word(item))]
    return [problem for word in words for problem in source_problems(word, *place)]


def _cell(cell: Value, place: tuple[int, int], example: str) -> list[Problem]:
    if isinstance(cell, Number):
        return []
    word = _word(cell)
    if word:
        return source_problems(word, *place)
    if not isinstance(cell, Text):
        message = 'a cell is a number, a name or quoted text, such as 0, x or "page"'
        return [_problem("setting_type", *place, message, example)]
    if len(cell.text) > _CELL_CHARS:
        message = f"a cell holds at most {_CELL_CHARS} characters; {cell.text[:_SHOWN_MAX]!r} "
        message += f"holds {len(cell.text)}"
        return [_problem("over_cap", cell.line, cell.column, message, example)]
    return source_problems(cell.text, cell.line, cell.column)


def _cell_word(cell: Value) -> str | None:
    if isinstance(cell, Text):
        return cell.text
    return _word(cell)


def _begins_with_number(word: str) -> bool:
    first = word.lstrip("$ ").partition(" ")[0]
    return bool(digit_numbers(first) or word_numbers(first))


# A label can open on a number word, as "one way" does, so only a whole cell of them makes the
# column numeric.
def _makes_column_numeric(word: str) -> bool:
    first = word.lstrip("$ ").partition(" ")[0]
    whole = re.split(r"[\s-]+", word.strip().lower())
    return bool(digit_numbers(first)) or all(part in NUMBER_WORDS for part in whole)


def _table(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    rows = checked["items"].items
    if len(rows) < 2:
        message = f"{name} holds {len(rows)} rows; a table needs a header and at least one row"
        return [_problem("too_few", *place, message, example)]
    if len(rows) > _TABLE_ROWS:
        message = f"{name} holds {len(rows)} rows; at most {_TABLE_ROWS}, the header included"
        return [_problem("over_cap", *place, message, example)]
    if not all(isinstance(row, Seq) and row.kind == "tuple" for row in rows):
        message = 'each row is a tuple of cells, such as ("page", "frame"); the first is the header'
        return [_problem("setting_type", *place, message, example)]
    widest = max(len(row.items) for row in rows)
    if widest > _TABLE_COLUMNS:
        message = f"{name} holds {widest} columns; at most {_TABLE_COLUMNS}"
        return [_problem("over_cap", *place, message, example)]
    header = len(rows[0].items)
    for n, row in enumerate(rows[1:], start=2):
        if len(row.items) != header:
            message = f"row {n} of {name} holds {len(row.items)} cells; each row holds as many "
            message += f"cells as its header, {header}"
            return [_problem("setting_type", *place, message, example)]
    for row in rows:
        for cell in row.items:
            if problems := _cell(cell, place, example):
                return problems
    for n, column in enumerate(zip(*(row.items for row in rows[1:]), strict=True), start=1):
        words = [_cell_word(cell) for cell in column]
        if any(word is None or _makes_column_numeric(word) for word in words):
            for word in words:
                if word is not None and word != "?" and not _begins_with_number(word):
                    message = f"column {n} of {name} holds numbers, so every row holds a number "
                    message += (
                        f'or "?"; {word!r} is neither. Write that row\'s figure, never a word'
                    )
                    return [_problem("table_column", *place, message, example)]
    return []


# Dates must strictly increase: the line is read left to right as time passing, and two events on
# one date would put two marks and two captions on one place.
def _timeline(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    items = checked["items"].items
    low, high = _EVENTS

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    if not low <= len(items) <= high:
        code = "too_few" if len(items) < low else "over_cap"
        held = f"{len(items)} event" + ("" if len(items) == 1 else "s")
        return refused(code, f"{name} holds {held}; a timeline holds {low} to {high}")
    pairs = [
        item.items
        for item in items
        if isinstance(item, Seq) and item.kind == "tuple" and len(item.items) == 2
    ]
    if len(pairs) < len(items) or not all(
        isinstance(date, Number) and isinstance(what, Text) for date, what in pairs
    ):
        message = (
            f'{name}\'s items are pairs of a date and quoted text, such as (1947, "the transistor")'
        )
        return refused("setting_type", message)
    for date, what in pairs:
        if not what.text.strip():
            message = f"{name}'s event at {date.value:g} says nothing; its text says what happened"
            return refused("setting_type", message)
        if len(what.text) > _EVENT_CHARS:
            message = f"an event's text holds at most {_EVENT_CHARS} characters; "
            message += f"{what.text[:_SHOWN_MAX]!r} holds {len(what.text)}"
            return [_problem("over_cap", what.line, what.column, message, example)]
        if problems := source_problems(what.text, what.line, what.column):
            return problems
    for (before, _), (after, _) in pairwise(pairs):
        if after.value == before.value:
            message = f"{name} has two events at {after.value:g}; give each event its own date"
            return refused("event_order", message)
        if after.value < before.value:
            message = f"{name}'s events run earliest first; {after.value:g} comes after "
            message += f"{before.value:g}"
            return refused("event_order", message)
    return []


# Shell k holds at most 2k^2 electrons, as in chemistry, and all the electrons stay within _ION of
# the protons, so the picture is an atom or a common ion rather than a count typed wrong.
def _atom(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    symbol = checked.get("value")
    if isinstance(symbol, Text) and not _SYMBOL.fullmatch(symbol.text):
        message = f"{name}'s symbol {symbol.text[:_SHOWN_MAX]!r} is not a chemical symbol; write "
        message += "a capital letter and at most two small letters, such as Na"
        return refused("setting_type", message)
    for key, (low, high) in (("protons", _PROTONS), ("neutrons", _NEUTRONS)):
        count = checked[key].value
        if count != int(count) or not low <= count <= high:
            message = f"{name} has {count:g} {key}; an atom has a whole number from {low} to {high}"
            return refused("outside", message)
    shells = checked["shells"].items
    if not all(isinstance(item, Number) for item in shells):
        message = f"{name}'s shells are counts of electrons, innermost first, such as [2, 8, 1]"
        return refused("setting_type", message)
    if not 1 <= len(shells) <= len(_SHELLS):
        held = f"{len(shells)} shell" + ("" if len(shells) == 1 else "s")
        code = "too_few" if not shells else "over_cap"
        return refused(code, f"{name} has {held}; an atom has 1 to {len(_SHELLS)}")
    for k, (shell, cap) in enumerate(zip(shells, _SHELLS, strict=False), start=1):
        if shell.value != int(shell.value) or not 1 <= shell.value <= cap:
            message = f"{name}'s shell {k} holds {shell.value:g} electrons; shell {k} holds a "
            message += f"whole number from 1 to {cap}"
            return refused("outside", message)
    electrons = sum(shell.value for shell in shells)
    protons = checked["protons"].value
    if abs(electrons - protons) > _ION:
        message = f"{name} has {electrons:g} electrons for {protons:g} protons; an atom has as "
        message += f"many and an ion at most {_ION} more or fewer"
        return refused("outside", message)
    return []


def _network_spans(
    counts: list[int], x: list[tuple[float, float]], edges: list[list[list[tuple[float, float]]]]
) -> list[tuple[float, float]]:
    layer, spans = x, list(x)
    for k, rows in enumerate(edges):
        sums = []
        for into in rows:
            low = high = 0.0
            for (wl, wh), (vl, vh) in zip(into, layer, strict=True):
                corners = (wl * vl, wl * vh, wh * vl, wh * vh)
                low, high = low + min(corners), high + max(corners)
            sums.append((low, high))
        last = k + 2 == len(counts)
        layer = sums if last else [(max(low, 0.0), max(high, 0.0)) for low, high in sums]
        spans += layer
    return spans


# Turn, walk and the learner can leave a dial anywhere in its range, and relu lets a node value
# peak between any fixed settings. Evenly spaced settings are tried first so a refusal names a
# round one; then interval arithmetic bounds every node over the whole box of ranges, and the box
# with the worst bound is halved until each bound falls under _NODE_VALUE or a setting inside one
# is found past it. A box a value could still cross after _NETWORK_BOXES halvings is refused,
# since it cannot be shown to fit its node.
def _neural_network(
    declaration: Declaration, checked: dict[str, CheckedValue], known: _Known, example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    counted = checked["nodes"].items
    whole = [
        int(item.value)
        for item in counted
        if isinstance(item, Number) and item.value == int(item.value)
    ]
    if len(whole) < len(counted):
        message = f"{name}'s nodes lists each layer's node count, input first, such as [2, 3, 1]"
        return refused("setting_type", message)
    low, high = _LAYERS
    if not low <= len(whole) <= high:
        held = f"{len(whole)} layer" + ("" if len(whole) == 1 else "s")
        code = "too_few" if len(whole) < low else "over_cap"
        return refused(code, f"{name} has {held}; a network has {low} to {high}")
    fewest, most = _LAYER_NODES
    for n, count in enumerate(whole, start=1):
        if not fewest <= count <= most:
            code = "too_few" if count < fewest else "over_cap"
            message = f"layer {n} of {name} holds {count} nodes; a layer holds {fewest} to {most}"
            return refused(code, message)
    read: dict[str, Dial] = {}

    def value(item: Value) -> float | str | Problem:
        if isinstance(item, Number):
            return item.value
        word = _word(item)
        if word is None:
            message = f"{name}'s weights and inputs are numbers or number dials, such as 0.5 or w"
            return _problem("setting_type", *place, message, example)
        if word not in known.kinds:
            message = f"{word} is not declared; declare it before this line"
            return _problem("unknown_name", *place, message, example)
        dial = known.dials.get(word)
        if dial is None or not isinstance(dial.value, float):
            message = f"{word} is of kind {known.kinds[word]}; a weight or an input is a number "
            message += "or a number dial"
            return _problem("wrong_kind", *place, message, example)
        read[word] = dial
        return word

    def values(items: list[Value]) -> list[float | str] | list[Problem]:
        found = [value(item) for item in items]
        wrong = [each for each in found if isinstance(each, Problem)]
        return wrong[:1] or [each for each in found if not isinstance(each, Problem)]

    inputs = checked["x"].items
    if len(inputs) != whole[0]:
        message = f"{name}'s x holds {len(inputs)} values; its input layer has {whole[0]} nodes"
        return refused("setting_type", message)
    x = values(inputs)
    if x and isinstance(x[0], Problem):
        return x
    layers = checked["edges"].items
    if len(layers) != len(whole) - 1:
        held = f"{len(layers)} list" + ("" if len(layers) == 1 else "s")
        after = f"{len(whole) - 1} layer" + ("" if len(whole) == 2 else "s")
        message = f"{name}'s edges hold {held}; it needs one for each of its {after} after the "
        message += "input, each a list of node lists"
        return refused("setting_type", message)
    weights = []
    for k, layer in enumerate(layers):
        into = layer.items if isinstance(layer, Seq) and layer.kind == "list" else None
        if into is None or len(into) != whole[k + 1]:
            held = "are not a list" if into is None else f"hold {len(into)} list"
            held += "" if into is None or len(into) == 1 else "s"
            nodes = f"{whole[k + 1]} node" + ("" if whole[k + 1] == 1 else "s")
            message = f"{name}'s edges into layer {k + 2} {held}; give one list of weights for "
            message += f"each of its {nodes}"
            return refused("setting_type", message)
        rows = []
        for j, node in enumerate(into):
            items = node.items if isinstance(node, Seq) and node.kind == "list" else None
            if items is None or len(items) != whole[k]:
                has = "none" if items is None else str(len(items))
                message = f"node {j + 1} of layer {k + 2} in {name} takes {whole[k]} weights, one "
                message += f"from each node of layer {k + 1}; it has {has}"
                return refused("setting_type", message)
            row = values(items)
            if row and isinstance(row[0], Problem):
                return row
            rows.append(row)
        weights.append(rows)
    if len(read) > _NETWORK_DIALS:
        message = f"{name} reads {len(read)} dials; a network reads at most {_NETWORK_DIALS}, so "
        message += "the learner can follow what turns"
        return refused("over_cap", message)
    count = checked.get("count")
    last = len(whole) - 1
    held = isinstance(count, Number) and count.value == int(count.value) and 0 <= count.value
    if isinstance(count, Number) and not (held and count.value <= last):
        message = f"{name}'s count is {count.value:g}; it is a whole number from 0 to {last}, the "
        message += "layers after the input whose values have arrived"
        return refused("outside", message)
    word = _word(count) if count is not None else None
    counter = known.dials.get(word) if word is not None else None
    ranged = counter is not None and counter.low is not None and counter.high is not None
    if ranged and not 0 <= counter.low <= counter.high <= last:
        shown = f"{counter.low:g}..{counter.high:g}"
        message = f"{name}'s count reads {word}, which runs {shown}; a count runs 0 to {last}, "
        message += f"so give {word} a range inside 0..{last}"
        return refused("outside", message)
    names = list(read)
    ranges = [
        (dial.low, dial.high) if dial.low is not None else (dial.value, dial.value)
        for dial in read.values()
    ]

    def spans(box: list[tuple[float, float]]) -> list[tuple[float, float]]:
        at = dict(zip(names, box, strict=True))

        def span(each: float | str) -> tuple[float, float]:
            return at[each] if isinstance(each, str) else (each, each)

        edges = [[[span(w) for w in row] for row in rows] for rows in weights]
        return _network_spans(whole, [span(each) for each in x], edges)

    def where(setting: list[float], word: str = "at") -> str:
        turned = ", ".join(
            f"{dial} = {level:g}" for dial, level in zip(names, setting, strict=True)
        )
        return f" {word} {turned}" if turned else ""

    def overflow(setting: list[float]) -> list[Problem]:
        biggest = max((low for low, _ in spans([(each, each) for each in setting])), key=abs)
        if abs(biggest) < _NODE_VALUE:
            return []
        message = f"{name}'s node values reach {biggest:g}{where(setting)}; keep every value "
        message += f"under {_NODE_VALUE} in size so it fits its node"
        return refused("outside", message)

    def bound(box: list[tuple[float, float]]) -> float:
        return max(max(-low, high) for low, high in spans(box))

    probes = [
        [low + (high - low) * n / (_NETWORK_PROBES - 1) for n in range(_NETWORK_PROBES)]
        if high > low
        else [low]
        for low, high in ranges
    ]
    for setting in product(*probes):
        found = overflow(list(setting))
        if found:
            return found
    boxes, halved = [(-bound(ranges), 0, ranges)], 0
    while -boxes[0][0] >= _NODE_VALUE:
        worst, _, box = boxes[0]
        middle = [(low + high) / 2 for low, high in box]
        found = overflow(middle)
        if found:
            return found
        if halved == _NETWORK_BOXES:
            near = where(middle, "near")
            message = f"{name}'s node values may reach {-worst:g}{near}; keep every value under "
            message += f"{_NODE_VALUE} in size so it fits its node"
            return refused("outside", message)
        heapq.heappop(boxes)
        halved += 1
        widths = [
            (high - low) / (top - bottom) if top > bottom else 0.0
            for (low, high), (bottom, top) in zip(box, ranges, strict=True)
        ]
        split = widths.index(max(widths))
        for half in ((box[split][0], middle[split]), (middle[split], box[split][1])):
            part = [half if i == split else each for i, each in enumerate(box)]
            heapq.heappush(boxes, (-bound(part), halved, part))
    return []


def _stages(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    place = (declaration.line, declaration.column)
    stages = [_word(item) for item in checked["nodes"].items]
    low, high = _LOOP if declaration.kind == "cycle" else _STAGES
    if None in stages:
        return [_problem("setting_type", *place, "nodes holds names, such as [a, b]", example)]
    if not low <= len(stages) <= high:
        message = f"a {declaration.kind} joins {low} to {high} stages; this one has {len(stages)}"
        return [_problem("stage_count", *place, message, example)]
    twice = next((stage for n, stage in enumerate(stages) if stage in stages[:n]), None)
    if twice is not None:
        message = f"{twice} is named twice; each stage is named once"
        return [_problem("duplicate_stage", *place, message, example)]
    return [problem for stage in stages for problem in source_problems(stage, *place)]


def _written(value: Value) -> str:
    if isinstance(value, Ref):
        return value.name if value.index is None else f"{value.name}[{value.index}]"
    if isinstance(value, Number):
        return f"{value.value + 0.0:g}"
    if isinstance(value, Text):
        return f'"{value.text[:_SHOWN_MAX]}"'
    if isinstance(value, Span):
        return f"{value.low:g}..{value.high:g}"
    if isinstance(value, Seq):
        inner = ", ".join(_written(item) for item in value.items)
        return f"({inner})" if value.kind == "tuple" else f"[{inner}]"
    return f"@{value.id}"


def _node_names(settings: Mapping[str, object]) -> list[str | None]:
    keys = ("nodes",) if "nodes" in settings else ("left", "right")
    seqs = [settings.get(key) for key in keys]
    return [_word(item) for seq in seqs if isinstance(seq, Seq) for item in seq.items]


def _groups(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> tuple[list[str], list[str]] | list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    grouped = [key for key in ("left", "right") if key in checked]
    if "nodes" in checked and grouped:
        return refused(
            "setting_type", f"{name} takes nodes or the two groups left and right, never both"
        )
    if "nodes" in checked:
        if "names" in checked:
            message = f"{name}'s names title its two groups; give it left and right in place of "
            message += "nodes, or leave names out"
            return refused("setting_type", message)
        nodes = [_word(item) for item in checked["nodes"].items]
        if None in nodes:
            return refused("setting_type", "nodes holds names, such as [a, b]")
        return [node for node in nodes if node is not None], []
    if len(grouped) < 2:
        if not grouped:
            message = "graph needs the setting nodes, or left and right for two groups side by side"
            return refused("missing_setting", message)
        other = "right" if grouped[0] == "left" else "left"
        message = f"{name} has a {grouped[0]} group and needs a {other} group too, such as "
        message += f"{other} [x, y]"
        return refused("missing_setting", message)
    groups: list[list[str]] = []
    low, high = _GROUP_NODES
    for key in ("left", "right"):
        group = [_word(item) for item in checked[key].items]
        if None in group:
            return refused("setting_type", f"{key} holds names, such as [a, b]")
        if not low <= len(group) <= high:
            code = "too_few" if len(group) < low else "over_cap"
            held = f"{len(group)} node" + ("" if len(group) == 1 else "s")
            return refused(
                code, f"{name}'s {key} group holds {held}; a group holds {low} to {high}"
            )
        groups.append([node for node in group if node is not None])
    every = [*groups[0], *groups[1]]
    twice = next((node for n, node in enumerate(every) if node in every[:n]), None)
    if twice is not None:
        message = f"{name} names {twice} twice; each node is named once, in one group"
        return refused("duplicate_node", message)
    names = checked.get("names")
    if names is not None:
        items = names.items
        if len(items) != 2 or not all(isinstance(item, Text) for item in items):
            message = f"{name}'s names are two quoted words, the left group's then the right "
            message += 'group\'s, such as ("domain", "codomain")'
            return refused("setting_type", message)
        for key, item in zip(("left", "right"), items, strict=True):
            if not item.text.strip():
                return refused("setting_type", f"{name}'s {key} group name says nothing")
            if len(item.text) > _GROUP_NAME_CHARS:
                message = f"{name}'s {key} group name has {len(item.text)} characters; at most "
                message += f"{_GROUP_NAME_CHARS}"
                return refused("over_cap", message)
    return groups[0], groups[1]


def _graph(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    found = _groups(declaration, checked, example)
    if isinstance(found, list):
        return found
    left, right = found
    nodes = left + right
    joined: dict[frozenset[str], list[str]] = {}
    for edge in checked["edges"].items:
        shown = _written(edge)
        ends = [_word(item) for item in edge.items[:2]] if isinstance(edge, Seq) else []
        if edge.kind != "tuple" or len(edge.items) not in (2, 3) or None in ends:
            message = f"{name}'s edge {shown} is not an edge; {_EDGE}"
            return [_problem("edge_shape", *place, message, example)]
        a, b = ends
        missing = next((end for end in ends if end not in nodes), None)
        if missing is not None:
            message = f"{name}'s edge {shown} names {missing}, which is not one of its nodes; "
            message += f"its nodes are {', '.join(nodes)}"
            return [_problem("unknown_name", *place, message, example)]
        if a == b:
            message = (
                f"{name}'s edge {shown} joins {a} to itself; an edge joins two different nodes"
            )
            return [_problem("edge_shape", *place, message, example)]
        if right and (a not in left or b not in right):
            message = f"{name}'s edge {shown} runs from {a} to {b}; an edge between two groups "
            message += f"runs from a node of left to a node of right, such as ({left[0]}, "
            message += f"{right[0]})"
            return [_problem("edge_shape", *place, message, example)]
        if (first := joined.setdefault(frozenset(ends), ends)) is not ends:
            message = f"{name} joins {first[0]} and {first[1]} twice; join two nodes with one edge"
            return [_problem("edge_shape", *place, message, example)]
        weight = edge.items[2] if len(edge.items) == 3 else None
        if right and weight is not None:
            message = f"{name}'s edge {shown} carries a weight; an arrow between two groups "
            message += "carries none, so tell the amount in the narration"
            return [_problem("edge_weight", *place, message, example)]
        if weight is None or isinstance(weight, Number):
            continue
        if not isinstance(weight, Text):
            message = f"the third value of {name}'s edge {shown} is its weight; a weight is a "
            message += 'number or quoted text, such as 5 or "10 min"'
            return [_problem("edge_weight", *place, message, example)]
        text = weight.text
        if not 1 <= len(text) <= _WEIGHT_CHARS:
            message = f'{name}\'s weight "{text[:_SHOWN_MAX]}" has {len(text)} characters; a text '
            message += f"weight holds 1 to {_WEIGHT_CHARS} characters, so a longer note goes in a "
            message += "label"
            return [_problem("over_cap", weight.line, weight.column, message, example)]
        if "{" in text or "}" in text:
            message = f'{name}\'s weight "{text}" shows a dial; a weight is fixed text, and braces '
            message += "show a dial only in a label"
            return [_problem("edge_weight", weight.line, weight.column, message, example)]
        if problems := source_problems(text, weight.line, weight.column):
            return problems
    return []


# The root is the first node, and every other node hangs from exactly one parent; a node reached
# from no parent, or from two, has no one place on the page.
def _tree(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    nodes = [_word(item) for item in checked["nodes"].items]
    if None in nodes:
        return refused("setting_type", "nodes holds names, such as [a, b]")
    low, high = _TREE_NODES
    if not low <= len(nodes) <= high:
        code = "too_few" if len(nodes) < low else "over_cap"
        held = f"{len(nodes)} node" + ("" if len(nodes) == 1 else "s")
        return refused(code, f"{name} holds {held}; a tree holds {low} to {high}")
    twice = next((node for n, node in enumerate(nodes) if node in nodes[:n]), None)
    if twice is not None:
        return refused("duplicate_node", f"{name} names {twice} twice; each node is named once")
    root = nodes[0]
    parent: dict[str, str] = {}
    children: dict[str, list[str]] = {node: [] for node in nodes}
    for edge in checked["edges"].items:
        shown = _written(edge)
        ends = [_word(item) for item in edge.items] if isinstance(edge, Seq) else []
        if edge.kind != "tuple" or len(ends) != 2 or None in ends:
            return refused("edge_shape", f"{name}'s edge {shown} is not an edge; {_BRANCH}")
        up, down = ends
        missing = next((end for end in ends if end not in children), None)
        if missing is not None:
            message = f"{name}'s edge {shown} names {missing}, which is not one of its nodes; "
            message += f"its nodes are {', '.join(nodes)}"
            return refused("unknown_name", message)
        if up == down:
            message = (
                f"{name}'s edge {shown} joins {up} to itself; an edge joins a parent to a child"
            )
            return refused("edge_shape", message)
        if down == root:
            message = (
                f"{name}'s edge {shown} leads down to {root}, its root; the root is the first "
            )
            message += "node and has no parent"
            return refused("edge_shape", message)
        if down in parent:
            if parent[down] == up:
                message = f"{name} joins {up} to {down} twice; join a parent to a child once"
            else:
                message = f"{down} has two parents in {name}, {parent[down]} and {up}; in a tree "
                message += "each node hangs from one parent"
            return refused("edge_shape", message)
        parent[down] = up
        children[up].append(down)
    orphan = next((node for node in nodes[1:] if node not in parent), None)
    if orphan is not None:
        message = f"{orphan} hangs from no parent in {name}; give it an edge from its parent, as "
        message += f"in ({root}, {orphan})"
        return refused("edge_shape", message)
    depth = {root: 1}
    reached = [root]
    for node in reached:
        for child in children[node]:
            depth[child] = depth[node] + 1
            reached.append(child)
    looped = next((node for node in nodes if node not in depth), None)
    if looped is not None:
        message = f"{looped} is not below the root {root} of {name}; its parents run in a loop"
        return refused("edge_shape", message)
    if (levels := max(depth.values())) > _TREE_LEVELS:
        message = f"{name} is {levels} levels deep; a tree holds at most {_TREE_LEVELS} levels, "
        message += "the root's included"
        return refused("over_cap", message)
    if (leaves := sum(not kids for kids in children.values())) > _TREE_LEAVES:
        message = f"{name} has {leaves} nodes with no children; a tree holds at most "
        message += f"{_TREE_LEAVES}, so it fits across the board"
        return refused("over_cap", message)
    return [problem for node in nodes for problem in source_problems(node, *place)]


def _projection(
    declaration: Declaration, checked: dict[str, CheckedValue], known: _Known, example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    side, of, on = _word(checked.get("side")), checked["of"].name, checked.get("on")
    code = "setting_type"
    if side is not None and side not in ("below", "left"):
        message = (
            "side of a projection is below, for the x axis, or left, for the y axis; "
            f"{side} names neither"
        )
    elif not isinstance(on, Ref):
        return []
    elif side is not None:
        message = f"side is for a drop to an axis; {name} drops onto the line of {on.name}"
    elif on.name == of:
        code, message = "wrong_kind", f"{name} drops {of} onto its own line"
    else:
        axes = [_axes_name(each, known) for each in (of, on.name)]
        if None in axes or axes[0] == axes[1]:
            return []
        code = "wrong_kind"
        message = (
            f"{name} drops {of} onto {on.name}, but {of} is on {axes[0]} and {on.name} on {axes[1]}"
        )
    return [_problem(code, *place, message, example)]


def _parts(target: SceneObject) -> tuple[str, list[str]] | None:
    if target.kind == "bars":
        items = target.settings["items"].items
        return "bars", [item.items[0].name for item in items]
    if target.kind in _PARTED:
        return _PARTED[target.kind], [node or "" for node in _node_names(target.settings)]
    if target.kind == "array":
        return "cells", [str(n) for n in range(len(target.settings["items"].items))]
    if target.kind == "pictogram":
        return "groups", [item.items[0].name for item in target.settings["items"].items]
    return None


def _parts_named(target: SceneObject, parts: tuple[str, list[str]]) -> str:
    if target.kind == "array":
        return f"the cells 0 to {parts[1][-1]}, counted from 0"
    return f"the {parts[0]} {', '.join(parts[1])}"


def _callout(
    declaration: Declaration, checked: dict[str, CheckedValue], known: _Known, example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    target = known.objects.get(checked["on"].name) if "on" in checked else None
    if target is None:
        return []
    at, x = checked.get("at"), checked.get("x")
    parts = _parts(target)
    if isinstance(at, Text) and parts is None:
        leave = "mark its stretch with x" if target.kind == "number_line" else "leave at out"
        message = f"at names a bar, a stage, a node or an array cell; {target.name} is of kind "
        message += f"{target.kind}, so {leave}"
        return [_problem("wrong_kind", *place, message, example)]
    if isinstance(at, Text) and parts is not None and at.text not in parts[1]:
        message = f"at names {at.text}; {target.name} has {_parts_named(target, parts)}"
        if target.kind == "pictogram":
            message = f"{target.name} has no group {at.text}; its groups are {', '.join(parts[1])}"
        return [_problem("unknown_part", *place, message, example)]
    if not isinstance(x, Span):
        return []
    if target.kind != "number_line":
        message = f"x marks a stretch of a number line; {target.name} is of kind {target.kind}"
        return [_problem("wrong_kind", *place, message, example)]
    if x.low >= x.high:
        message = f"{name}'s x needs its low below its high"
        return [_problem("setting_type", *place, message, example)]
    line = target.settings["x"]
    if line.low <= x.low and x.high <= line.high:
        return []
    message = f"{name}'s x {x.low:g}..{x.high:g} runs outside {target.name}, whose x runs "
    message += f"{line.low:g}..{line.high:g}"
    return [_problem("outside", *place, message, example)]


def _box(
    declaration: Declaration, card: BlockCard, checked: dict[str, CheckedValue], known: _Known
) -> list[Problem]:
    place = (declaration.line, declaration.column)
    members = checked["of"].items
    kinds = next(spec.kinds for spec in card.settings if spec.key == "of")

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, card.example)]

    if not members:
        return refused("too_few", f"of holds 0 items; a box surrounds 1 to {_MEMBERS} objects")
    if len(members) > _MEMBERS:
        message = f"of holds {len(members)} items; a box surrounds at most {_MEMBERS} objects"
        return refused("over_cap", message)
    names: list[str] = []
    for item in members:
        name = _word(item)
        if name is None:
            message = "of takes names; name the parts with at, as in of [g] at [s, a]"
            return refused("setting_type", message)
        found = known.kinds.get(name)
        if found is None:
            return refused("unknown_name", f"{name} is not declared; declare it before this line")
        if found not in kinds:
            message = "of takes objects placed on the board, such as math, a graph or an array; "
            return refused("wrong_kind", f"{message}{name} is of kind {found}")
        if name in names:
            return refused("wrong_kind", f"of names {name} twice; name each object once")
        names.append(name)
    if any(name not in known.objects for name in names):
        return []
    first = known.objects[names[0]]
    for name in names[1:]:
        region = known.objects[name].region
        if region != first.region:
            message = f"a box surrounds objects of one region; {first.name} sits in "
            return refused("wrong_kind", f"{message}{first.region} and {name} in {region}")
    at = checked.get("at")
    if not isinstance(at, Seq):
        return []
    if not at.items:
        return refused("too_few", f"at holds 0 items; a box surrounds 1 to {_BOX_PARTS} parts")
    if len(at.items) > _BOX_PARTS:
        message = f"at holds {len(at.items)} items; a box surrounds at most {_BOX_PARTS} parts"
        return refused("over_cap", message)
    if len(names) > 1:
        message = f"at names parts of one object; of holds {', '.join(names)}"
        return refused("wrong_kind", message)
    parts = _parts(first)
    if parts is None:
        message = "at names parts of a graph, a pipeline, bars or an array; "
        message += f"{first.name} is of kind {first.kind}, so leave at out"
        return refused("wrong_kind", message)
    named: list[str] = []
    for item in at.items:
        part = item.text if isinstance(item, Text) else _word(item)
        if part is None:
            message = 'at holds names or cells in quotes, such as [s, a] or ["2", "3"]'
            return refused("setting_type", message)
        if part not in parts[1]:
            message = f"at names {part}; {first.name} has {_parts_named(first, parts)}"
            return refused("unknown_part", message)
        if part in named:
            return refused("wrong_kind", f"at names {part} twice; name each part once")
        named.append(part)
    if first.kind not in _IN_ROW:
        return []
    spots = sorted(parts[1].index(part) for part in named)
    row = parts[1][spots[0] : spots[-1] + 1]
    skipped = ", ".join(part for part in row if part not in named)
    if not skipped:
        return []
    message = f"at names {row[0]} and {row[-1]} of {first.name} but not {skipped}; a box "
    message += f"surrounds neighbours, so name {skipped} too or use two boxes"
    return refused("wrong_kind", message)


def _axes(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    names = checked.get("names")
    if names is None:
        return []
    name, place = declaration.name, (declaration.line, declaration.column)
    items = names.items
    if len(items) != 2 or not all(isinstance(item, Text) for item in items):
        message = (
            f"{name}'s names are two quoted words, the x axis's then the y axis's, "
            'such as ("time", "distance")'
        )
        return [_problem("setting_type", *place, message, example)]
    for axis, item in zip("xy", items, strict=True):
        if not item.text.strip():
            message = f"{name}'s {axis} axis name says nothing; name what {axis} measures"
            return [_problem("setting_type", *place, message, example)]
        if len(item.text) > _AXIS_NAME_CHARS:
            message = (
                f"{name}'s {axis} axis name has {len(item.text)} characters; "
                f"at most {_AXIS_NAME_CHARS}"
            )
            return [_problem("over_cap", *place, message, example)]
    return []


def _spans(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    plane = declaration.kind == "plane"
    for key in ("x", "y") if plane else ("x",):
        span = checked[key]
        width = span.high - span.low
        if span.low >= span.high:
            code, message = "setting_type", f"{name}'s {key} needs its low below its high"
        elif not plane:
            continue
        elif not (span.low.is_integer() and span.high.is_integer()):
            code = "setting_type"
            message = f"{name}'s {key} ends must be whole numbers, such as -1..5"
        elif width > _PLANE_UNITS:
            code, message = (
                "over_cap",
                f"{name}'s {key} spans {width:g} units; at most {_PLANE_UNITS}",
            )
        else:
            continue
        return [_problem(code, *place, message, example)]
    return []


def _matrix_grid(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    rows = checked["items"].items

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    if not rows:
        return refused(
            "too_few", f"{name} holds no rows; a matrix_grid holds 1 to {_GRID_ROWS} rows"
        )
    if len(rows) > _GRID_ROWS:
        return refused("over_cap", f"{name} holds {len(rows)} rows; at most {_GRID_ROWS}")
    if not all(isinstance(row, Seq) and row.kind == "list" for row in rows):
        return refused("setting_type", "each row is a list of numbers, such as [1, 0]")
    for r, row in enumerate(rows, start=1):
        if not row.items:
            return refused("too_few", f"row {r} of {name} holds no numbers")
    widest = max(len(row.items) for row in rows)
    if widest > _GRID_COLUMNS:
        return refused("over_cap", f"{name} holds {widest} columns; at most {_GRID_COLUMNS}")
    first = len(rows[0].items)
    for r, row in enumerate(rows[1:], start=2):
        if len(row.items) != first:
            message = f"row {r} of {name} holds {len(row.items)} numbers; each row holds as many "
            message += f"numbers as the first, {first}"
            return refused("setting_type", message)
    cells = [cell for row in rows for cell in row.items]
    if not all(isinstance(cell, Number) for cell in cells):
        return refused("setting_type", "a matrix_grid's cells are numbers; write symbols in math")
    for cell in cells:
        if len(written := f"{cell.value:g}") > _GRID_CHARS:
            message = f"a cell's number is written in at most {_GRID_CHARS} characters; "
            message += f"{written} takes {len(written)}"
            return refused("over_cap", message)
    span = checked.get("range")
    if not isinstance(span, Span):
        return []
    shown = f"range {span.low:g}..{span.high:g}"
    if span.low >= span.high:
        return refused("setting_type", f"{name}'s {shown} needs its low below its high")
    for r, row in enumerate(rows, start=1):
        for c, cell in enumerate(row.items, start=1):
            if not span.low <= cell.value <= span.high:
                message = f"{name}'s cell at row {r}, column {c}, {cell.value:g}, is outside its "
                return refused("outside", message + shown)
    return []


def _board_cell(r: int, c: int) -> str:
    return f"{_COLUMN_LETTERS[c]}{r + 1}"


def _board_text(value: Value) -> str | None:
    if isinstance(value, Number):
        return f"{value.value + 0.0:g}"
    return _word(value)


def _board_marks(scene_object: SceneObject) -> dict[str, str]:
    rows = scene_object.settings["items"].items
    return {
        _board_cell(r, c): mark
        for r, row in enumerate(rows)
        if isinstance(row, Text)
        for c, mark in enumerate(row.text)
    }


def _board_cells(scene_object: SceneObject) -> list[str]:
    rows = scene_object.settings["items"].items
    return [
        _board_cell(r, c)
        for r, row in enumerate(rows)
        for c in range(len(row.text if isinstance(row, Text) else row.items))
    ]


# A map row is quoted text, one character a cell, so a maze of ten columns takes a dozen characters
# a row; a list row holds numbers and names. Cells are named a1 from the top left in messages, the
# way visit names them.
def _grid(
    declaration: Declaration, checked: dict[str, CheckedValue], example: str
) -> list[Problem]:
    name, place = declaration.name, (declaration.line, declaration.column)
    rows = checked["items"].items

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, example)]

    if not rows:
        return refused("too_few", f"{name} holds no rows; a grid holds 1 to {_BOARD_SIDE} rows")
    if len(rows) > _BOARD_SIDE:
        return refused("over_cap", f"{name} holds {len(rows)} rows; at most {_BOARD_SIDE}")
    mapped = all(isinstance(row, Text) for row in rows)
    listed = all(isinstance(row, Seq) and row.kind == "list" for row in rows)
    if not mapped and not listed:
        if all(
            isinstance(row, Text) or (isinstance(row, Seq) and row.kind == "list") for row in rows
        ):
            return refused(
                "setting_type",
                f"every row of {name} takes one form: all maps in quoted text or all lists",
            )
        return refused(
            "setting_type",
            'each row is a map in quoted text, such as "S..#", or a list of cells, such as [1, 2]',
        )
    lengths = [len(row.text) if isinstance(row, Text) else len(row.items) for row in rows]
    for r, length in enumerate(lengths, start=1):
        if length == 0:
            return refused("too_few", f"row {r} of {name} holds no cells")
    if max(lengths) > _BOARD_SIDE:
        return refused("over_cap", f"{name} holds {max(lengths)} columns; at most {_BOARD_SIDE}")
    for r, length in enumerate(lengths[1:], start=2):
        if length != lengths[0]:
            message = f"row {r} of {name} holds {length} cells; each row holds as many cells as "
            message += f"the first, {lengths[0]}"
            return refused("setting_type", message)
    if mapped:
        for r, row in enumerate(rows, start=1):
            stray = next((mark for mark in row.text if mark not in _MAP_MARKS), None)
            if stray is not None:
                marks = ", ".join(f"{mark} for {what}" for mark, what in _MAP_MARKS.items())
                return refused(
                    "setting_type", f"row {r} of {name} holds {stray}; a map writes {marks}"
                )
        for mark, what in (("S", "start"), ("G", "goal")):
            count = sum(row.text.count(mark) for row in rows)
            if count > 1:
                message = f"{name} holds {count} cells marked {mark}; a map has one {what} at most"
                return refused("over_cap", message)
    else:
        for r, row in enumerate(rows):
            for c, value in enumerate(row.items):
                text = _board_text(value)
                if text is None:
                    message = "a grid's cells in a list row are numbers or names, such as 3 or Bb"
                    return refused("setting_type", message)
                if len(text) > _BOARD_CHARS:
                    message = f"a grid's cell holds at most {_BOARD_CHARS} characters; "
                    message += f"{_board_cell(r, c)} holds {text}, {len(text)}"
                    return refused("over_cap", message)
    for key, what, count in (("x", "column", lengths[0]), ("y", "row", len(rows))):
        given = checked.get(key)
        if not isinstance(given, Seq):
            continue
        if len(given.items) != count:
            message = f"{name}'s {key} gives {len(given.items)} {what} headers; "
            message += f"it has {count} {what}s"
            return refused("setting_type", message)
        for value in given.items:
            text = _board_text(value)
            if text is None or len(text) > _BOARD_CHARS:
                message = f"a header is a number or a name of at most {_BOARD_CHARS} characters, "
                message += "such as 1 or B"
                return refused("setting_type", message)
    span = checked.get("range")
    if not isinstance(span, Span):
        return []
    shown = f"range {span.low:g}..{span.high:g}"
    if span.low >= span.high:
        return refused("setting_type", f"{name}'s {shown} needs its low below its high")
    if mapped:
        message = f"{name}'s rows are maps; range shades the cells of list rows by their numbers"
        return refused("setting_type", message)
    for r, row in enumerate(rows):
        for c, value in enumerate(row.items):
            cell = _board_cell(r, c)
            if not isinstance(value, Number):
                message = f"{name}'s cell {cell}, {_word(value)}, is not a number; range shades "
                message += "cells by their numbers"
                return refused("setting_type", message)
            if not span.low <= value.value <= span.high:
                message = f"{name}'s cell {cell}, {value.value:g}, is outside its {shown}"
                return refused("outside", message)
    return []


def _label_on(
    declaration: Declaration, checked: dict[str, CheckedValue], known: _Known, example: str
) -> list[Problem]:
    on = checked.get("on")
    target = known.objects.get(on.name) if isinstance(on, Ref) else None
    if target is None or target.kind != "axes":
        return []
    message = (
        f"a label on axes {target.name} is written under them, far from any mark; pin it to the "
        "point, curve or vector it names, or caption the axes with their own label"
    )
    return [_problem("wrong_target", declaration.line, declaration.column, message, example)]


def _placement(
    declaration: Declaration, card: BlockCard, checked: dict[str, CheckedValue], known: _Known
) -> list[Problem]:
    if declaration.kind == "label":
        return _label_on(declaration, checked, known, card.example)
    if declaration.kind == "vector":
        return _vector(declaration, checked, known, card.example)
    if declaration.kind == "point":
        return _point(declaration, card, checked, known)
    if declaration.kind == "body":
        return _body(declaration, card, checked, known)
    if declaration.kind == "tangent":
        return _touching(declaration, checked, known, card.example)
    if declaration.kind == "bars":
        return _bars(declaration, checked, card.example)
    if declaration.kind == "histogram":
        return _histogram(declaration, checked, card.example)
    if declaration.kind == "funnel":
        return _funnel(declaration, checked, card.example)
    if declaration.kind == "gauge":
        return _gauge(declaration, checked, known, card.example)
    if declaration.kind == "pie":
        return _pie(declaration, checked, card.example)
    if declaration.kind == "venn":
        return _venn(declaration, checked, card.example)
    if declaration.kind == "layers":
        return _layers(declaration, checked, card.example)
    if declaration.kind == "part_bar":
        return _part_bar(declaration, checked, card.example)
    if declaration.kind == "shape":
        return _shape(declaration, checked, known, card.example)
    if declaration.kind == "stack":
        return _stack(declaration, checked, card.example)
    if declaration.kind == "scatter":
        return _scatter(declaration, checked, known, card.example)
    if declaration.kind == "parametric_curve":
        return _parametric(declaration, checked, card.example)
    if declaration.kind == "contour_plot":
        return _contour(declaration, checked, card.example)
    if declaration.kind == "vector_field":
        return _vector_field(declaration, checked, known, card.example)
    if declaration.kind == "wave":
        return _wave(declaration, checked, known, card.example)
    if declaration.kind == "brace":
        return _brace(declaration, card, checked, known)
    if declaration.kind == "projection":
        return _projection(declaration, checked, known, card.example)
    if declaration.kind == "callout":
        return _callout(declaration, checked, known, card.example)
    if declaration.kind == "box":
        return _box(declaration, card, checked, known)
    if declaration.kind == "array":
        return _array(declaration, checked, known, card.example)
    if declaration.kind == "table":
        return _table(declaration, checked, card.example)
    if declaration.kind == "matrix_grid":
        return _matrix_grid(declaration, checked, card.example)
    if declaration.kind == "grid":
        return _grid(declaration, checked, card.example)
    if declaration.kind in ("pipeline", "cycle"):
        return _stages(declaration, checked, card.example)
    if declaration.kind == "timeline":
        return _timeline(declaration, checked, card.example)
    if declaration.kind == "atom":
        return _atom(declaration, checked, card.example)
    if declaration.kind == "neural_network":
        return _neural_network(declaration, checked, known, card.example)
    if declaration.kind == "graph":
        return _graph(declaration, checked, card.example)
    if declaration.kind == "tree":
        return _tree(declaration, checked, card.example)
    if declaration.kind in ("number_line", "plane"):
        return _spans(declaration, checked, card.example)
    if declaration.kind == "axes":
        return _axes(declaration, checked, card.example)
    return []


def _object(
    declaration: Declaration,
    scope: Scope | None,
    card: BlockCard,
    checked: dict[str, CheckedValue],
    known: _Known,
) -> tuple[SceneObject, list[Dial]] | list[Problem]:
    name, line, column = declaration.name, declaration.line, declaration.column
    problems = _placement(declaration, card, checked, known)
    if problems:
        return problems
    if declaration.kind == "pictogram":
        counts = _pictogram(declaration, scope, checked, known, card.example)
        if isinstance(counts, list):
            return counts
        checked = {**checked, "counts": counts}
    if declaration.kind == "particle_box":
        counts = _particle_box(declaration, scope, checked, known, card.example)
        if isinstance(counts, list):
            return counts
        checked = {**checked, "counts": counts}
    if declaration.kind == "balance":
        loads = _balance(declaration, scope, checked, known, card.example)
        if isinstance(loads, list):
            return loads
        checked = {**checked, **loads}
    placed = [checked[s.key] for s in card.settings if s.type == "region" and s.key in checked]
    near = checked["of"].items[:1] if declaration.kind == "box" else checked.values()
    nearby = [
        known.objects[value.name].region
        for value in near
        if isinstance(value, Ref) and value.name in known.objects
    ]
    if placed:
        region = _word(placed[0])
    elif card.live_only:
        region = "code" if "code" in known.regions else known.regions[-1]
    else:
        region = (nearby or known.regions)[0]
    dials = []
    for prop in card.props:
        source = checked.get(prop.from_setting) if prop.from_setting else None
        if isinstance(prop.value, list) and isinstance(source, Seq):
            if not all(_word(item) for item in source.items):
                message = f"{prop.from_setting} holds names, such as [a, b]"
                return [_problem("setting_type", line, column, message, card.example)]
            start: DialValue = [item.name for item in source.items]
        elif isinstance(prop.value, list):
            start = list(prop.value)
        else:
            start = source.value if isinstance(source, Number) else prop.value
        try:
            dial = Dial(
                name=f"{name}.{prop.name}", value=start, low=prop.low, high=prop.high, owner=name
            )
        except ValidationError as error:
            message = f"{name}.{prop.name}: {error.errors()[0]['msg']}"
            return [_problem("dial_invalid", line, column, message, card.example)]
        dials.append(dial)
    checked = _live_labels(declaration, checked, known)
    if isinstance(checked, list):
        return checked
    scene_object = SceneObject(
        name=name,
        kind=declaration.kind,
        region=region,
        settings=checked,
        props=[dial.name for dial in dials],
        major=card.major,
        pattern=scope.instance if scope else None,
        line=line,
    )
    return scene_object, dials


def _settle(
    declaration: Declaration, scope: Scope | None, known: _Known
) -> tuple[BlockCard, dict[str, CheckedValue], bool] | list[Problem]:
    name, kind = declaration.name, declaration.kind
    line, column = declaration.line, declaration.column
    card = known.catalogue.block(kind)
    example = card.example if card else ""
    if name in known.kinds:
        message = f"{name} is already declared; choose another name"
        return [_problem("duplicate_name", line, column, message, example)]
    if name in known.reserved:
        message = (
            f"{name} is a region, a colour role, a function, a constant, a setting key or a "
            "statement word; choose another name"
        )
        return [_problem("reserved_name", line, column, message, example)]
    if card is None:
        offered = [
            k
            for k, c in known.catalogue.blocks.items()
            if known.catalogue.block(k) and not c.live_only
        ]
        hint, nearest = _nearest(kind, offered)
        message = f"there is no block kind {kind}; {hint}"
        example = known.catalogue.blocks[nearest].example if nearest else ""
        return [_problem("unknown_kind", line, column, message, example)]
    settings = [s for s in declaration.settings if s.key not in FLAGS]
    checked, problems = _fill(settings, card.settings, kind, line, column, scope, known, example)
    live = len(settings) < len(declaration.settings)
    if live and kind != "dial":
        message = f"live marks a dial the tutor may turn; a {kind} is never live"
        problems.append(_problem("live_misplaced", line, column, message, example))
    value = declaration.value
    if card.value is None and value is not None:
        message = f"a {kind} takes no value before its settings"
        problems.append(_problem("unexpected_value", line, column, message, example))
    elif card.value is not None and value is None and card.value.required:
        takes = _DIAL_VALUE if kind == "dial" else SLOT_VALUES[card.value.type][1]
        message = f"a {kind} needs a value after its kind: {takes}"
        problems.append(_problem("missing_value", line, column, message, example))
    elif card.value is not None and value is not None:
        if kind == "dial" and isinstance(value, Seq):
            result = _dial_value(value, line, column, known)
        else:
            result = _convert(value, card.value, line, column, scope, known, example)
        if isinstance(result, list):
            problems += result
        else:
            checked = {card.value.key: result, **checked}
    return problems or (card, checked, live)


def _declare(
    declaration: Declaration, scope: Scope | None, known: _Known
) -> tuple[SceneObject | None, list[Dial]] | list[Problem]:
    settled = _settle(declaration, scope, known)
    if isinstance(settled, list):
        return settled
    card, checked, live = settled
    if declaration.kind == "dial":
        dial = _dial(declaration, checked, live)
        return [dial] if isinstance(dial, Problem) else (None, [dial])
    return _object(declaration, scope, card, checked, known)


def _sequence(scene_object: SceneObject, env: Env, budget: Budget) -> list[float]:
    count = scene_object.settings["count"]
    n = count.value if isinstance(count, Number) else env[count.name]
    start = scene_object.settings["from"]
    following = scene_object.settings["next"]
    return iterate(start.value, following.tree, math.floor(n), env, budget)


def _settings(read: set[str], known: _Known) -> list[tuple[str | None, float]]:
    grid: list[tuple[str | None, float]] = [
        (name, level)
        for name in sorted(read)
        for level in (
            known.dials[name].low,
            (known.dials[name].low + known.dials[name].high) / 2,
            known.dials[name].high,
        )
    ]
    return grid or [(None, 0.0)]


def _turned(base: dict[str, DialValue], name: str | None, level: float) -> dict[str, DialValue]:
    env = dict(base)
    if name is not None:
        current = base[name]
        env[name] = [level] * len(current) if isinstance(current, list) else level
    return env


def _probe(
    tree: Expr | None,
    needed: list[str],
    read: set[str],
    base: dict[str, DialValue],
    known: _Known,
    fits: Callable[[float | list[float]], bool] | None = None,
    curve: Expr | None = None,
) -> tuple[str, str | None, float] | None:
    for name, level in _settings(read, known):
        env = _turned(base, name, level)
        budget = Budget(known.theme.caps.work)
        try:
            for inner in needed:
                env[inner] = _sequence(known.objects[inner], env, budget)
            if tree is not None:
                value = evaluate(tree, env, budget)
                if curve is not None:
                    value = [value, evaluate(curve, {**env, "x": value}, budget)]
                if fits is not None and not fits(value):
                    return "outside", name, level
        except EvalError as error:
            return error.kind, name, level
    return None


# Levels are judged on the samples that evaluate, so a surface that breaks inside its axes still
# draws its lines elsewhere; the break itself warns, as a plot's does.
def _surface(
    contour: SceneObject,
    known: _Known,
    base: dict[str, DialValue],
    sequences: list[str],
    read: set[str],
    terms: float,
) -> list[Problem]:
    caps = known.theme.caps
    name, tree = contour.name, contour.settings["value"].tree
    axes = known.objects[contour.settings["on"].name]
    line, column = known.places[name]
    example = _example(known, contour.kind)
    side = caps.surface_samples + 1
    settings = _settings(read, known)
    if side * side * len(settings) * terms > caps.work:
        message = (
            f"{name}'s surface is sampled at {side * side} points at each of {len(settings)} dial "
            f"settings, {terms:g} terms each; the work cap is {caps.work}"
        )
        return [_problem("over_cap", line, column, message, example)]
    x, y = axes.settings["x"], axes.settings["y"]
    levels = [item.value for item in contour.settings["level"].items]
    broken: Problem | None = None
    for dial, at in settings:
        where = f" at {dial} = {at:g}" if dial else ""
        env = _turned(base, dial, at)
        # The iterates were probed at these settings already, and each sample point gets what they
        # leave of one budget, as if it ran them itself.
        budget = Budget(caps.work)
        for inner in sequences:
            env[inner] = _sequence(known.objects[inner], env, budget)
        heights = []
        first: tuple[str, float, float] | None = None
        for j in range(side):
            for i in range(side):
                point = (
                    x.low + (x.high - x.low) * i / (side - 1),
                    y.low + (y.high - y.low) * j / (side - 1),
                )
                scope = {**env, "x": point[0], "y": point[1]}
                try:
                    value = evaluate(tree, scope, Budget(caps.work - budget.spent))
                except EvalError as error:
                    first = first or (error.kind, *point)
                    continue
                if not isinstance(value, float):
                    return [_problem("setting_type", line, column, _single(name), example)]
                heights.append(value)
        if not heights:
            message = f"{name} {_EVAL_WORDS[first[0]]} at every (x, y) on {axes.name}{where}"
            return [_problem(_EVAL_CODES[first[0]], line, column, message, example)]
        if first is not None and broken is None:
            message = (
                f"{name} {_EVAL_WORDS[first[0]]} at (x, y) = {_shown(*first[1:])}{where}; "
                f"the surface breaks inside {axes.name}"
            )
            broken = _problem("plot_domain", line, column, message, example, "warning")
        low, high = min(heights), max(heights)
        runs = f"where it runs {low:g}..{high:g}{',' if where else ''}{where}"
        missed = [
            _problem(
                "outside",
                line,
                column,
                f"{name}'s level {level:g} never appears on {axes.name}, {runs}",
                example,
            )
            for level in levels
            if not low < level < high
        ]
        if missed:
            return missed
    return [] if broken is None else [broken]


# The arrows share one scale over every probed setting, so a field that is zero at one setting
# still draws at another; only a field zero everywhere it is probed has nothing to draw.
def _field(
    field: SceneObject,
    known: _Known,
    base: dict[str, DialValue],
    sequences: list[str],
    read: set[str],
    terms: float,
) -> list[Problem]:
    caps = known.theme.caps
    name, tree, by = field.name, field.settings["value"].tree, field.settings["by"].value
    axes = known.objects[field.settings["on"].name]
    line, column = known.places[name]
    example = _example(known, field.kind)
    xs, ys = _field_centres(axes.settings["x"], by), _field_centres(axes.settings["y"], by)
    points, settings = len(xs) * len(ys), _settings(read, known)
    if points * len(settings) * terms > caps.work:
        message = (
            f"{name}'s field is evaluated at {points} points at each of {len(settings)} dial "
            f"settings, {terms:g} terms each; the work cap is {caps.work}"
        )
        return [_problem("over_cap", line, column, message, example)]
    broken: Problem | None = None
    strongest = 0.0
    for dial, at in settings:
        where = f" at {dial} = {at:g}" if dial else ""
        env = _turned(base, dial, at)
        budget = Budget(caps.work)
        for inner in sequences:
            env[inner] = _sequence(known.objects[inner], env, budget)
        first: tuple[str, float, float] | None = None
        drawn = 0
        for y in ys:
            for x in xs:
                scope = {**env, "x": x, "y": y}
                try:
                    u, v = evaluate(tree, scope, Budget(caps.work - budget.spent))
                except EvalError as error:
                    first = first or (error.kind, x, y)
                    continue
                drawn += 1
                strongest = max(strongest, math.hypot(u, v))
        if drawn == 0:
            message = f"{name} {_EVAL_WORDS[first[0]]} at every (x, y) on {axes.name}{where}"
            return [_problem(_EVAL_CODES[first[0]], line, column, message, example)]
        if first is not None and broken is None:
            message = (
                f"{name} {_EVAL_WORDS[first[0]]} at (x, y) = {_shown(*first[1:])}; "
                f"that square has no arrow{where}"
            )
            broken = _problem("plot_domain", line, column, message, example, "warning")
    if strongest == 0:
        message = f"{name}'s field is zero at every arrow on {axes.name}, so nothing is drawn"
        return [_problem("no_length", line, column, message, example)]
    return [] if broken is None else [broken]


def _axes_under(scene_object: SceneObject, known: _Known) -> SceneObject | None:
    on = scene_object.settings.get("on")
    if scene_object.kind != "point" or not isinstance(on, Ref):
        return None
    axes = known.objects.get(on.name)
    return axes if axes is not None and axes.kind == "axes" else None


def _within(axes: SceneObject) -> Callable[[float | list[float]], bool]:
    x, y = axes.settings["x"], axes.settings["y"]

    def fits(value: float | list[float]) -> bool:
        return (
            isinstance(value, list)
            and len(value) == 2
            and x.low <= value[0] <= x.high
            and y.low <= value[1] <= y.high
        )

    return fits


def _runs(axes: SceneObject) -> str:
    x, y = axes.settings["x"], axes.settings["y"]
    return f"whose x runs {x.low:g}..{x.high:g} and y {y.low:g}..{y.high:g}"


def _outside(name: str, axes: SceneObject, where: str) -> str:
    return f"{name}'s at puts it outside {axes.name}, {_runs(axes)}{where}"


def _along(span: Span) -> Callable[[float | list[float]], bool]:
    def fits(value: float | list[float]) -> bool:
        return not isinstance(value, list) and span.low <= value <= span.high

    return fits


def _spanned(span: Span, seen: list[float | list[float]]) -> Callable[[float | list[float]], bool]:
    def fits(value: float | list[float]) -> bool:
        seen.append(value)
        low, high = value
        return span.low <= low < high <= span.high

    return fits


def _region(name: str, plot: str, span: Span, value: list[float], where: str) -> tuple[str, str]:
    low, high = value
    for key, end in (("from", low), ("to", high)):
        if not span.low <= end <= span.high:
            runs = f"whose x runs {span.low:g}..{span.high:g}{',' if where else ''}{where}"
            return "outside", f"{name}'s {key} {end:g} lies outside {plot}, {runs}"
    if low == high:
        return "no_length", f"{name} has no width; its from and to are both {low:g}{where}"
    return "setting_type", f"{name}'s from {low:g} is not left of its to {high:g}{where}"


def _ends(vector: SceneObject) -> list[list[float]]:
    origin = Seq(kind="tuple", items=[Number(value=0.0), Number(value=0.0)])
    return [
        [item.value for item in vector.settings.get(key, origin).items] for key in ("from", "to")
    ]


# The foot is rounded so a foot on the edge of its axes is not refused for a rounding error.
def _foot(at: list[float], line: list[list[float]]) -> list[float]:
    (x0, y0), (x1, y1) = line
    dx, dy = x1 - x0, y1 - y0
    share = ((at[0] - x0) * dx + (at[1] - y0) * dy) / (dx * dx + dy * dy)
    return [round(x0 + share * dx, 9), round(y0 + share * dy, 9)]


def _dropped(
    line: list[list[float]], axes: SceneObject, seen: list[list[float]]
) -> Callable[[float | list[float]], bool]:
    inside = _within(axes)

    def fits(value: float | list[float]) -> bool:
        if not isinstance(value, list):
            return False
        seen.append(_foot(value, line))
        return inside(seen[-1])

    return fits


def _arrows(known: _Known) -> list[Problem]:
    vectors = [o for o in known.objects.values() if o.kind == "vector"]
    example = _example(known, "vector") if vectors else ""
    problems = []
    for at, vector in enumerate(vectors):
        axes = vector.settings["on"].name
        line, column = known.places[vector.name]
        tail, tip = _ends(vector)
        others = [o for o in vectors if o is not vector and o.settings["on"].name == axes]
        held = any(
            axes in _anchors(o) and o.kind not in ("vector", "label")
            for o in known.objects.values()
        )
        if tail != [0.0, 0.0] and not held and all(_ends(o)[1] != tail for o in others):
            message = (
                f"{vector.name}'s tail {_shown(*tail)} is neither the origin nor another vector's "
                f"tip, and {axes} holds nothing else for it to start from; put a point there, or "
                "point at an object with callout"
            )
            problems.append(_problem("loose_tail", line, column, message, example))
        same = next((o for o in vectors[:at] if o in others and _ends(o) == [tail, tip]), None)
        if same is not None:
            message = (
                f"{vector.name} has the same tail and tip as {same.name}, so one arrow hides the "
                "other; draw it once with one label, such as 'v = B v'"
            )
            problems.append(_problem("same_arrow", line, column, message, example, "warning"))
    return problems


def _second_axes(known: _Known) -> list[Problem]:
    axes = [o for o in known.objects.values() if o.kind == "axes"]
    problems = []
    for line in (o for o in known.objects.values() if o.kind == "number_line"):
        x = line.settings["x"]
        twin = next((a for a in axes if a.region == line.region and a.settings["x"] == x), None)
        if twin is None:
            continue
        message = (
            f"{line.name} draws a second x axis: {twin.name} already runs {x.low:g}..{x.high:g}; "
            f"drop {line.name} and mark the value on {twin.name} with a point or a projection"
        )
        place = max(known.places[line.name], known.places[twin.name])
        problems.append(_problem("second_axis", *place, message, _example(known, "projection")))
    return problems


def _searched(use: Use, known: _Known) -> list[Problem]:
    def refused(message: str) -> list[Problem]:
        return [_problem("search_window", use.line, use.column, message, example)]

    example = known.catalogue.patterns[use.pattern].example
    array = known.objects[known.objects[f"{use.name}_window"].settings["of"].items[0].name]
    if array.kind != "array":
        message = f"cells of {use.name} is {array.name}, of kind {array.kind}; binary search "
        return refused(message + "runs over an array")
    values = [
        item.value if isinstance(item, Number) else _word(item)
        for item in array.settings["items"].items
    ]
    numbers = all(isinstance(value, float) for value in values)
    if not (numbers or all(isinstance(value, str) for value in values)) or values != sorted(values):
        message = f"{array.name} is not in increasing order; binary search needs a sorted array, "
        return refused(message + "such as [3, 8, 15, 21, 30]")
    before, cells = "the array", list(range(len(values)))
    for slot, box in (("half", "halved"), ("quarter", "quartered")):
        at = known.objects[f"{use.name}_{box}"].settings["at"].items
        run = sorted(int(item.text) for item in at)
        if not set(run) <= set(cells) or cells[0] not in run and cells[-1] not in run:
            message = f"{slot} of {use.name} is not at one end of {before}; a comparison keeps "
            return refused(message + "the cells on one side of the middle cell")
        if 2 * len(run) > len(cells):
            message = f"{slot} of {use.name} keeps {len(run)} of the {len(cells)} cells of "
            return refused(message + f"{before}; a comparison keeps at most half")
        before, cells = slot, run
    found = [int(item.text) for item in known.objects[f"{use.name}_hit"].settings["at"].items]
    if len(found) != 1:
        message = f"found of {use.name} names {len(found)} cells; it names the target's one cell"
        return refused(message + ', such as ["6"]')
    if found[0] not in cells:
        message = f"found of {use.name} is cell {found[0]}, outside quarter; the target's cell "
        return refused(message + "lies in the last window")
    return []


def _searches(uses: list[Use], known: _Known) -> list[Problem]:
    return [p for use in uses if use.pattern == "binary_search" for p in _searched(use, known)]


def _belled(use: Use, known: _Known) -> list[Problem]:
    slots = {slot.key: slot.value for slot in use.slots}
    mean, sd = slots["mean"].value, slots["sd"].value
    axes = known.objects[known.objects[f"{use.name}_curve"].settings["on"].name]
    x, y = axes.settings["x"], axes.settings["y"]
    if sd <= 0:
        message = f"sd of {use.name} is {sd:g}; a standard deviation is above 0, such as 1"
    elif not x.low <= mean - sd < mean + sd <= x.high:
        message = (
            f"{use.name} marks {mean - sd:g} and {mean + sd:g}, one sd either side of its mean, "
            f"outside {axes.name}, whose x runs {x.low:g}..{x.high:g}; run x from about "
            f"{mean - 3 * sd:g} to {mean + 3 * sd:g}"
        )
    else:
        peak = 1 / (sd * math.sqrt(2 * math.pi))
        if y.low <= 0 and peak <= y.high <= 2 * peak:
            return []
        # A unit no larger than 0.8 * peak keeps the rounded-up top inside peak..2 * peak.
        unit = 10 ** math.floor(math.log10(0.8 * peak))
        top = math.ceil(1.2 * peak / unit) * unit
        if peak > y.high:
            fault = f"{use.name}'s peak, {peak:.3g} at x = {mean:g}, rises above"
        elif y.low > 0:
            fault = f"{use.name}'s tails fall to y = 0, below"
        else:
            fault = f"{use.name}'s peak, {peak:.3g} at x = {mean:g}, fills under half the height of"
        message = (
            f"{fault} {axes.name}, whose y runs {y.low:g}..{y.high:g}; "
            f"run y from 0 to about {top:g}"
        )
    example = known.catalogue.patterns[use.pattern].example
    return [_problem("bell_frame", use.line, use.column, message, example)]


def _bells(uses: list[Use], known: _Known) -> list[Problem]:
    return [p for use in uses if use.pattern == "bell_curve" for p in _belled(use, known)]


# The page draws one unit as long across as up only while the axes' ranges stay within this ratio
# (the painter's stretch cap); past it a free body's arrows stop being to scale.
FORCE_SCALE_MAX = 2


def _scaled(use: Use, known: _Known) -> list[Problem]:
    axes = known.objects[known.objects[f"{use.name}_mass"].settings["on"].name]
    x, y = axes.settings["x"], axes.settings["y"]
    ratio = (x.high - x.low) / (y.high - y.low)
    if 1 / FORCE_SCALE_MAX <= ratio <= FORCE_SCALE_MAX:
        return []
    message = (
        f"{axes.name} runs x {x.low:g}..{x.high:g} and y {y.low:g}..{y.high:g}, so its units "
        f"differ across and up and {use.name}'s arrows are not to scale; keep the ranges of "
        f"{axes.name} within {FORCE_SCALE_MAX}:1"
    )
    example = known.catalogue.patterns[use.pattern].example
    return [_problem("force_scale", use.line, use.column, message, example)]


def _scales(uses: list[Use], known: _Known) -> list[Problem]:
    return [p for use in uses if use.pattern == "free_body" for p in _scaled(use, known)]


def _circled(use: Use, known: _Known) -> list[Problem]:
    def refused(message: str) -> list[Problem]:
        return [_problem("unit_circle", use.line, use.column, message, example)]

    example = known.catalogue.patterns[use.pattern].example
    cosine, sine = _ends(known.objects[f"{use.name}_radius"])[1]
    square = cosine * cosine + sine * sine
    if abs(square - 1) > _ON_CIRCLE:
        message = (
            f"cosine {cosine:g} and sine {sine:g} of {use.name} are no point of the unit circle: "
            f"cosine^2 + sine^2 is {square:.2f}, not 1; such as cosine 0.6, sine 0.8"
        )
        return refused(message)
    span = known.objects[f"{use.name}_arc"].settings["range"]
    theta = math.atan2(sine, cosine) % (2 * math.pi)
    if span.low != 0 or abs(span.high - theta) > _ON_CIRCLE:
        message = (
            f"angle of {use.name} is {span.low:g}..{span.high:g}; the radius to "
            f"({cosine:g}, {sine:g}) turns 0..{theta:.3f} from the positive x axis"
        )
        return refused(message)
    return []


def _circles(uses: list[Use], known: _Known) -> list[Problem]:
    return [p for use in uses if use.pattern == "unit_circle" for p in _circled(use, known)]


def _height(tree: Expr, env: dict[str, DialValue], x: float, known: _Known) -> float | None:
    try:
        value = evaluate(tree, {**env, "x": x}, Budget(known.theme.caps.work))
    except EvalError:
        return None
    return value if isinstance(value, float) else None


def _roots(
    first: Expr, second: Expr, env: dict[str, DialValue], span: Span, known: _Known
) -> list[float]:
    def gap(x: float) -> float | None:
        a, b = _height(first, env, x, known), _height(second, env, x, known)
        return None if a is None or b is None else a - b

    xs = [span.low + (span.high - span.low) * i / _CROSS_SAMPLES for i in range(_CROSS_SAMPLES + 1)]
    found = [xs[-1]] if gap(xs[-1]) == 0 else []
    for low, high in pairwise(xs):
        below, above = gap(low), gap(high)
        if below == 0:
            found.append(low)
        if below is None or above is None or below * above >= 0:
            continue
        for _ in range(48):
            middle = (low + high) / 2
            inside = gap(middle)
            if inside is None:
                break
            if (inside < 0) == (below < 0):
                low, below = middle, inside
            else:
                high = middle
        found.append((low + high) / 2)
    return found


def _crossed(use: Use, known: _Known) -> list[Problem]:
    def refused(message: str) -> list[Problem]:
        return [_problem("crossing", use.line, use.column, message, example)]

    example = known.catalogue.patterns[use.pattern].example
    slots = {slot.key: slot.value for slot in use.slots}
    curves = []
    for key in ("first", "second"):
        named = known.objects.get(slots[key].name)
        if named is None or named.kind != "plot":
            kind = f"of kind {named.kind}" if named else "not an object of the scene"
            return refused(f"{key} of {use.name} is {slots[key].name}, {kind}; it names a plot")
        curves.append(named)
    one, other = curves
    if one.name == other.name:
        return refused(f"first and second of {use.name} are both {one.name}; name two plots")
    on, under = one.settings["on"].name, other.settings["on"].name
    if on != under:
        message = (
            f"first of {use.name} is on {on} and second on {under}; both curves share one axes"
        )
        return refused(message)
    first, second = one.settings["value"].tree, other.settings["value"].tree
    meet = known.objects[f"{use.name}_cross"].settings["at"].tree
    axes = known.objects[on]
    y = axes.settings["y"]
    spans = [curve.settings.get("x", axes.settings["x"]) for curve in curves]
    x = Span(low=max(span.low for span in spans), high=min(span.high for span in spans))
    base = {
        d.name: _copied(d.value)
        for d in known.dials.values()
        if d.owner is None and not _names_list(d.value)
    }
    read = sorted((names(first) | names(second) | names(meet)) & base.keys())
    settings: list[tuple[str | None, float]] = [(None, 0.0)]
    for name in read:
        low, high = known.dials[name].low, known.dials[name].high
        levels = (low + (high - low) * i / (_CROSS_LEVELS - 1) for i in range(_CROSS_LEVELS))
        settings += [(name, level) for level in levels]
    iterates = [o for o in known.objects.values() if o.kind == "iterate"]
    for name, level in settings:
        where = f" at {name} = {level:g}" if name else ""
        env = _turned(base, name, level)
        budget = Budget(known.theme.caps.work)
        try:
            for inner in iterates:
                env[inner.name] = _sequence(inner, env, budget)
            at = evaluate(meet, env, budget)
        except EvalError:
            return []
        if not isinstance(at, float):
            return []
        a, b = _height(first, env, at, known), _height(second, env, at, known)
        if a is None or b is None or abs(a - b) > _CROSS_GAP * (y.high - y.low):
            roots = _roots(first, second, env, x, known)
            shown = "none" if a is None or b is None else f"{a:.4g} and {b:.4g}"
            if roots:
                near = min(roots, key=lambda root: abs(root - at))
                truth = f"they cross at x = {near:.4g}"
            else:
                truth = f"they do not cross where x runs {x.low:g}..{x.high:g}"
            message = (
                f"meet of {use.name} is {at:.4g}{where}, where {one.name} and {other.name} are "
                f"{shown}; {truth}"
            )
            return refused(message)
        if not x.low <= at <= x.high or not y.low <= a <= y.high:
            message = (
                f"{use.name} crosses at {_shown(round(at, 4), round(a, 4))}{where}, outside where "
                f"x runs {x.low:g}..{x.high:g} and y {y.low:g}..{y.high:g}"
            )
            return refused(message)
    return []


def _crossings(uses: list[Use], known: _Known) -> list[Problem]:
    return [p for use in uses if use.pattern == "curve_crossing" for p in _crossed(use, known)]


# Wholeness and the by multiple are judged only at a dial's ends, since its middle may fall between
# whole steps; between them the page draws the whole icons a count holds.
def _crowd(
    pictogram: SceneObject,
    known: _Known,
    base: dict[str, DialValue],
    read: set[str],
    sequences: list[str],
    cap: int = _ICONS,
    unit: str = "icons",
) -> list[Problem]:
    name, settings = pictogram.name, pictogram.settings
    groups = [item.items[0].name for item in settings["items"].items]
    by = settings["by"].value if "by" in settings else 1.0
    counts = settings["counts"].tree
    place = known.places[name]

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, _example(known, pictogram.kind))]

    for dial, level in _settings(read, known):
        where = f" at {dial} = {level:g}" if dial else ""
        ends = dial is None or level in (known.dials[dial].low, known.dials[dial].high)
        env = _turned(base, dial, level)
        budget = Budget(known.theme.caps.work)
        for inner in sequences:
            env[inner] = _sequence(known.objects[inner], env, budget)
        icons = 0
        for group, tree in zip(groups, [counts] if len(groups) == 1 else counts.items, strict=True):
            count = evaluate(tree, env, budget)
            held = f"{name}'s group {group} holds"
            if not isinstance(count, float):
                return refused("setting_type", f"{held} a list{where}; a count is one number")
            if count < 0:
                return refused("setting_type", f"{held} {count:g}{where}; a count is never below 0")
            if ends and not count.is_integer():
                return refused(
                    "setting_type", f"{held} {count:g}{where}; a count is a whole number"
                )
            if ends and not (count / by).is_integer():
                message = f"{held} {count:g}{where}, not a whole number of icons at by {by:g}"
                return refused("setting_type", message)
            icons += math.floor(count / by)
        if icons > cap:
            message = f"{name} shows {icons} {unit}{where}; at most {cap} in all"
            return refused("over_cap", message)
    return []


# As a pictogram's counts are, a count is held whole only at a dial's ends; a box part way off its
# pan still stands on it, so the cap counts it.
def _pans(
    balance: SceneObject,
    known: _Known,
    base: dict[str, DialValue],
    read: set[str],
    sequences: list[str],
) -> list[Problem]:
    name, settings = balance.name, balance.settings
    place = known.places[name]

    def refused(code: str, message: str) -> list[Problem]:
        return [_problem(code, *place, message, _example(known, balance.kind))]

    def listed(tree: Expr, env: Env, budget: Budget, kinds: int) -> list[float | list[float]]:
        value = evaluate(tree, env, budget)
        return [value] if kinds == 1 else list(value) if isinstance(value, list) else [value]

    for dial, level in _settings(read, known):
        where = f" at {dial} = {level:g}" if dial else ""
        ends = dial is None or level in (known.dials[dial].low, known.dials[dial].high)
        env = _turned(base, dial, level)
        budget = Budget(known.theme.caps.work)
        for inner in sequences:
            env[inner] = _sequence(known.objects[inner], env, budget)
        for pan in _PANS:
            items = settings[pan].items
            counts = listed(settings[f"{pan}_counts"].tree, env, budget, len(items))
            weights = listed(settings[f"{pan}_weights"].tree, env, budget, len(items))
            boxes = 0
            for item, count, weight in zip(items, counts, weights, strict=True):
                what = item.items[0]
                shown = _held(what.value) if isinstance(what, Number) else _written(what)
                held = f"{name}'s {pan} pan holds"
                if not isinstance(count, float) or not isinstance(weight, float):
                    message = f"{held} a list of {shown}{where}; a count and a weight are numbers"
                    return refused("setting_type", message)
                if weight < 0:
                    message = f"{name}'s box {shown} weighs {weight:g}{where}; a weight is never "
                    return refused("setting_type", message + "below 0")
                if count < 0:
                    message = f"{held} {count:g} of {shown}{where}; a count is never below 0"
                    return refused("setting_type", message)
                if ends and not count.is_integer():
                    message = f"{held} {count:g} of {shown}{where}; a count is a whole number"
                    return refused("setting_type", message)
                boxes += math.ceil(count - 1e-9)
            if boxes > _PAN_BOXES:
                message = f"{name}'s {pan} pan holds {boxes} boxes{where}; at most {_PAN_BOXES}"
                return refused("over_cap", message)
    return []


def _bounds(known: _Known) -> list[Problem]:
    caps = known.theme.caps
    problems = []
    iterates = [o for o in known.objects.values() if o.kind == "iterate"]
    costs: dict[str, float] = {}
    for scene_object in iterates:
        line, column = known.places[scene_object.name]
        count = scene_object.settings["count"]
        following = scene_object.settings["next"]
        if isinstance(count, Ref):
            top = known.dials[count.name].high
            message = f"{scene_object.name} counts up to {count.name}'s high of {top:g}"
        else:
            top = count.value
            message = f"{scene_object.name} counts {top:g} values"
        costs[scene_object.name] = size(following.tree) * top
        if top > caps.iterate_count:
            message += f"; an iterate counts at most {caps.iterate_count}"
            problems.append(_problem("over_cap", line, column, message, _example(known, "iterate")))
        elif size(following.tree) * top > caps.work:
            message += f" of {size(following.tree)} terms each; the work cap is {caps.work}"
            problems.append(_problem("over_cap", line, column, message, _example(known, "iterate")))
    if problems:
        return problems
    base = {
        d.name: _copied(d.value)
        for d in known.dials.values()
        if d.owner is None and not _names_list(d.value)
    }
    reads: dict[str, set[str]] = {}
    needs: dict[str, set[str]] = {}

    def reach(tree: Expr) -> tuple[set[str], set[str]]:
        used = names(tree) & reads.keys()
        read = names(tree) & base.keys()
        needed: set[str] = set()
        for inner in used:
            read |= reads[inner]
            needed |= needs[inner] | {inner}
        return read, needed

    for scene_object in iterates:
        read, needed = reach(scene_object.settings["next"].tree)
        count = scene_object.settings["count"]
        reads[scene_object.name] = read | ({count.name} if isinstance(count, Ref) else set())
        needs[scene_object.name] = needed
    order = [o.name for o in iterates]
    for scene_object in known.objects.values():
        trials: list[tuple[str, Expr | None, set[str], set[str]]] = []
        if scene_object.kind == "iterate":
            name = scene_object.name
            trials.append(("next", None, reads[name], needs[name] | {name}))
        for key, value in scene_object.settings.items():
            if isinstance(value, ExprValue) and not value.params:
                trials.append((key, value.tree, *reach(value.tree)))
        axes = _axes_under(scene_object, known)
        for key, tree, read, needed in trials:
            fits = _within(axes) if axes is not None and key == "at" else None
            sequences = [n for n in order if n in needed]
            failure = _probe(tree, sequences, read, base, known, fits)
            if failure is None:
                continue
            kind, dial, level = failure
            # The groups share one budget, so a failure the budget did not cause is traced by
            # rerunning the probe's own setting group by group. A list among numbers raises
            # nowhere alone; _crowd names its group.
            if key == "counts":
                key = "items"
                if kind != "cap":
                    groups = [item.items[0].name for item in scene_object.settings["items"].items]
                    parts = tree.items if len(groups) > 1 else [tree]
                    env, budget = _turned(base, dial, level), Budget(caps.work)
                    named = None
                    try:
                        for inner in sequences:
                            env[inner] = _sequence(known.objects[inner], env, budget)
                    except EvalError:
                        broken = next(n for n in sequences if n not in env)
                        named = next(
                            g for g, part in zip(groups, parts) if broken in reach(part)[1]
                        )
                    else:
                        for group, part in zip(groups, parts, strict=True):
                            try:
                                evaluate(part, env, budget)
                            except EvalError as error:
                                if error.kind == kind:
                                    named = group
                                    break
                    if named is None:
                        continue
                    key = f"group {named}"
            if scene_object.kind == "balance":
                key = "{} pan's {}".format(*key.split("_"))
            where = f" at {dial} = {level:g}" if dial else ""
            line, column = known.places[scene_object.name]
            example = _example(known, scene_object.kind)
            if kind == "outside":
                message = _outside(scene_object.name, axes, where)
                problems.append(_problem("outside", line, column, message, example))
                break
            message = f"{scene_object.name}'s {key} {_EVAL_WORDS[kind]}{where}"
            problems.append(_problem(_EVAL_CODES[kind], line, column, message, example))
            break
    if problems:
        return problems
    for scene_object in known.objects.values():
        curve = scene_object.settings.get("value")
        if not isinstance(curve, ExprValue) or curve.params != ["x"]:
            continue
        span = scene_object.settings.get("x")
        on = scene_object.settings.get("on")
        if not isinstance(span, Span) and isinstance(on, Ref) and on.name in known.objects:
            span = known.objects[on.name].settings.get("x")
        if not isinstance(span, Span):
            continue
        _, needed = reach(curve.tree)
        samples = caps.curve_samples
        for i in range(samples):
            x = span.low + (span.high - span.low) * i / max(samples - 1, 1)
            budget = Budget(caps.work)
            env: dict[str, float | list[float]] = dict(base)
            try:
                for inner in [n for n in order if n in needed]:
                    env[inner] = _sequence(known.objects[inner], env, budget)
                evaluate(curve.tree, {**env, "x": x}, budget)
            except EvalError as error:
                line, column = known.places[scene_object.name]
                message = (
                    f"{scene_object.name} {_EVAL_WORDS[error.kind]} at x = {x:g}; "
                    "the curve breaks inside its span"
                )
                example = _example(known, scene_object.kind)
                problems.append(_problem("plot_domain", line, column, message, example, "warning"))
                break
    for scene_object in known.objects.values():
        if scene_object.kind != "parametric_curve":
            continue
        name, tree = scene_object.name, scene_object.settings["value"].tree
        axes = known.objects[scene_object.settings["on"].name]
        span = scene_object.settings.get("range", Span(low=0.0, high=1.0))
        line, column = known.places[name]
        example = _example(known, scene_object.kind)
        read, needed = reach(tree)
        read.discard("t")
        sequences = [n for n in order if n in needed]
        samples, settings = caps.curve_samples, 3 * len(read) or 1
        terms = size(tree) + sum(costs[inner] for inner in needed)
        if samples * settings * terms > caps.work:
            message = (
                f"{name}'s curve is sampled {samples} times at each of {settings} dial settings, "
                f"{terms:g} terms each; the work cap is {caps.work}"
            )
            problems.append(_problem("over_cap", line, column, message, example))
            continue
        broken = False
        for i in range(samples):
            t = span.low + (span.high - span.low) * i / (samples - 1)
            failure = _probe(tree, sequences, read, {**base, "t": t}, known, _within(axes))
            if failure is None:
                continue
            kind, dial, level = failure
            where = f" at {dial} = {level:g}" if dial else ""
            if kind == "outside":
                message = f"{name}'s curve leaves {axes.name} at t = {t:g}, {_runs(axes)}{where}"
                problems.append(_problem("outside", line, column, message, example))
                break
            if not broken:
                message = (
                    f"{name} {_EVAL_WORDS[kind]} at t = {t:g}{where}; "
                    "the curve breaks inside its range"
                )
                problems.append(_problem("plot_domain", line, column, message, example, "warning"))
                broken = True
    for scene_object in known.objects.values():
        if scene_object.kind != "contour_plot":
            continue
        tree = scene_object.settings["value"].tree
        read, needed = reach(tree)
        terms = size(tree) + sum(costs[inner] for inner in needed)
        sequences = [n for n in order if n in needed]
        problems += _surface(scene_object, known, base, sequences, read, terms)
    for scene_object in known.objects.values():
        if scene_object.kind != "vector_field":
            continue
        tree = scene_object.settings["value"].tree
        read, needed = reach(tree)
        terms = size(tree) + sum(costs[inner] for inner in needed)
        sequences = [n for n in order if n in needed]
        problems += _field(scene_object, known, base, sequences, read, terms)
    for scene_object in known.objects.values():
        if scene_object.kind != "area_under":
            continue
        name, settings = scene_object.name, scene_object.settings
        plot = known.objects[settings["of"].name]
        span = plot.settings.get("x")
        if not isinstance(span, Span):
            span = known.objects[plot.settings["on"].name].settings["x"]
        pair = Tuple(items=[settings["from"].tree, settings["to"].tree])
        read, needed = reach(pair)
        seen: list[float | list[float]] = []
        fits = _spanned(span, seen)
        failure = _probe(pair, [n for n in order if n in needed], read, base, known, fits)
        if failure is None:
            continue
        kind, dial, level = failure
        where = f" at {dial} = {level:g}" if dial else ""
        line, column = known.places[name]
        example = _example(known, scene_object.kind)
        if kind == "outside":
            code, message = _region(name, plot.name, span, seen[-1], where)
        else:
            code, message = _EVAL_CODES[kind], f"{name}'s from or to {_EVAL_WORDS[kind]}{where}"
        problems.append(_problem(code, line, column, message, example))
    for scene_object in known.objects.values():
        onto = scene_object.settings.get("on")
        if scene_object.kind != "projection" or not isinstance(onto, Ref):
            continue
        name, target = scene_object.name, known.objects[onto.name]
        axes = known.objects[target.settings["on"].name]
        source = known.objects[scene_object.settings["of"].name]
        ends, inside = _ends(target), _within(axes)
        line, column = known.places[name]
        example = _example(known, scene_object.kind)
        x, y = axes.settings["x"], axes.settings["y"]
        ranges = f"whose ranges are x {x.low:g}..{x.high:g} and y {y.low:g}..{y.high:g}"
        if source.kind == "vector":
            tail, tip = (_foot(end, ends) for end in _ends(source))
            if not inside(tip):
                message = f"{name}'s foot {_shown(*tip)} lies outside {axes.name}, {ranges}"
                problems.append(_problem("outside", line, column, message, example))
            elif not inside(tail):
                message = (
                    f"{name}'s shadow starts at {_shown(*tail)}, outside {axes.name}, {ranges}"
                )
                problems.append(_problem("outside", line, column, message, example))
            continue
        tree, host = source.settings["at"].tree, known.objects[source.settings["on"].name]
        curve = host.settings["value"].tree if host.kind == "plot" else None
        read, needed = reach(tree if curve is None else Tuple(items=[tree, curve]))
        seen: list[list[float]] = []
        fits = _dropped(ends, axes, seen)
        sequences = [n for n in order if n in needed]
        failure = _probe(tree, sequences, read, base, known, fits, curve)
        if failure is None:
            continue
        kind, dial, level = failure
        where = f" at {dial} = {level:g}" if dial else ""
        if kind == "outside":
            message = f"{name}'s foot {_shown(*seen[-1])} lies outside {axes.name}, {ranges}{where}"
            problems.append(_problem("outside", line, column, message, example))
        else:
            message = f"{name}'s foot {_EVAL_WORDS[kind]}{where}"
            problems.append(_problem(_EVAL_CODES[kind], line, column, message, example))
    for scene_object in known.objects.values():
        if scene_object.kind != "body":
            continue
        name, tree = scene_object.name, scene_object.settings["at"].tree
        host = known.objects[scene_object.settings["on"].name]
        curve = host.settings["value"].tree if host.kind == "plot" else None
        axes = known.objects[host.settings["on"].name] if curve is not None else host
        if host.kind == "number_line":
            span = host.settings["x"]
            fits, runs = _along(span), f"whose x runs {span.low:g}..{span.high:g}"
        else:
            fits, runs = _within(axes), _runs(axes)
        read, needed = reach(tree if curve is None else Tuple(items=[tree, curve]))
        sequences = [n for n in order if n in needed]
        failure = _probe(tree, sequences, read, base, known, fits, curve)
        if failure is None:
            continue
        kind, dial, level = failure
        where = f" at {dial} = {level:g}" if dial else ""
        line, column = known.places[name]
        example = _example(known, scene_object.kind)
        if kind == "outside":
            message = f"{name}'s at puts it outside {axes.name}, {runs}{where}"
            problems.append(_problem("outside", line, column, message, example))
        else:
            message = f"{name}'s at {_EVAL_WORDS[kind]}{where}"
            problems.append(_problem(_EVAL_CODES[kind], line, column, message, example))
    for scene_object in known.objects.values():
        if scene_object.kind != "pictogram":
            continue
        read, needed = reach(scene_object.settings["counts"].tree)
        problems += _crowd(scene_object, known, base, read, [n for n in order if n in needed])
    for scene_object in known.objects.values():
        if scene_object.kind != "particle_box":
            continue
        read, needed = reach(scene_object.settings["counts"].tree)
        sequences = [n for n in order if n in needed]
        problems += _crowd(scene_object, known, base, read, sequences, _DOTS, "dots")
    for scene_object in known.objects.values():
        if scene_object.kind != "balance":
            continue
        loads = [scene_object.settings[f"{pan}_{part}"].tree for pan in _PANS for part in _LOADS]
        reached = [reach(tree) for tree in loads]
        read = set().union(*(each for each, _ in reached))
        needed = set().union(*(each for _, each in reached))
        problems += _pans(scene_object, known, base, read, [n for n in order if n in needed])
    return problems


def _to(
    spec: MoveSpec,
    dial: Dial,
    current: DialValue,
    settings: dict[str, CheckedValue],
    targets: list[Ref],
) -> DialValue | str:
    name = dial.name
    if spec.to in ("append", "drop_first", "drop_last"):
        if not _names_list(current):
            return f"{name} is not a list"
        if spec.to == "drop_first":
            return current[1:]
        if spec.to == "drop_last":
            if not current:
                return f"{dial.owner} is empty, so there is no top item to take off"
            return current[:-1]
        if len(targets) < 2:
            return f"{name} needs an item to add, as the second target"
        return [*current, targets[1].name]
    if spec.to == "setting":
        value = settings.get(spec.setting)
        if not isinstance(value, Number):
            return f"{spec.setting} takes a number"
        to = value.value
    elif spec.to in ("high", "low"):
        bound = dial.high if spec.to == "high" else dial.low
        if bound is None:
            return f"{name} has no range"
        to = bound
    else:
        to = float(spec.to)
    if not isinstance(current, float):
        return f"{name} is not a number dial"
    return to


def _moves(
    card: MotionCard,
    motion: Motion,
    settings: dict[str, CheckedValue],
    known: _Known,
    running: dict[str, DialValue],
) -> list[DialMove] | list[Problem]:
    line, column, example = motion.line, motion.column, card.example
    owners = motion.targets if card.extra == "none" else motion.targets[:1]
    cap = known.theme.caps.list_length
    planned: list[tuple[str, DialValue]] = []
    pending: dict[str, DialValue] = {}
    for owner, spec in [(target.name, spec) for target in owners for spec in card.moves]:
        if spec.target == "dial":
            dial_names = [owner]
        elif spec.target == "prop":
            dial_names = [f"{owner}.{spec.prop}"]
        else:
            home = known.objects[owner].region if owner in known.objects else None
            dial_names = [
                f"{o.name}.{spec.prop}"
                for o in known.objects.values()
                if o.name != owner and o.region == home and f"{o.name}.{spec.prop}" in o.props
            ]
        for dial_name in dial_names:
            dial = known.dials.get(dial_name)
            if dial is None and owner in known.objects:
                message = f"{owner} has no {spec.prop} for {card.verb} to move"
                return [_problem("wrong_target", line, column, message, example)]
            if dial is None:
                continue
            current = pending.get(dial_name, running[dial_name])
            to = _to(spec, dial, current, settings, motion.targets)
            if isinstance(to, str):
                return [_problem("setting_type", line, column, to, example)]
            if _names_list(to) and len(to) > cap:
                message = f"{dial_name} would hold {len(to)} items; a list holds at most {cap}"
                return [_problem("over_cap", line, column, message, example)]
            if known.kinds.get(owner) == "stack" and _names_list(to) and len(to) > _STACK_MAX:
                message = f"{owner} would hold {len(to)} items; a stack holds at most {_STACK_MAX}"
                return [_problem("over_cap", line, column, message, example)]
            if isinstance(to, float) and dial.low is not None and not dial.low <= to <= dial.high:
                message = f"{dial_name} runs {dial.low} to {dial.high}; {to} is outside it"
                return [_problem("out_of_range", line, column, message, example)]
            planned.append((dial_name, to))
            pending[dial_name] = to
    if len(planned) > MOVES_MAX:
        message = f"{card.verb} would move {len(planned)} dials; a motion moves at most {MOVES_MAX}"
        return [_problem("over_cap", line, column, message, example)]
    moves = []
    for dial_name, to in planned:
        running[dial_name] = to
        moves.append(DialMove(dial=dial_name, to=_copied(to)))
    return moves


def _anchors(scene_object: SceneObject) -> set[str]:
    values = [scene_object.settings.get(key) for key in _ATTACH_KEYS]
    items = [item for v in values for item in (v.items if isinstance(v, Seq) else [v])]
    return {item.name for item in items if isinstance(item, Ref)}


def _attached(objects: dict[str, SceneObject], name: str) -> set[str]:
    group = {name}
    joining = {name}
    while joining:
        joining = {o.name for o in objects.values() if o.name not in group and _anchors(o) & group}
        group |= joining
    return group


def _shared(motion: Motion, known: _Known, example: str) -> list[Problem]:
    target = known.objects.get(motion.targets[0].name)
    if target is None:
        return []
    group = _attached(known.objects, target.name)
    others = [
        o.name
        for o in known.objects.values()
        if o.region == target.region and o.name not in group and o.kind != "iterate"
    ]
    if not others:
        return []
    message = (
        f"zoom {target.name} fills region {target.region}, which also holds "
        f"{', '.join(others)}; move them to another region or drop the zoom"
    )
    return [_problem("zoom_shared", motion.line, motion.column, message, example)]


def _motion(
    motion: Motion, known: _Known, running: dict[str, DialValue], visited: set[tuple[str, str]]
) -> MotionPlan | list[Problem]:
    line, column = motion.line, motion.column
    catalogue = known.catalogue
    card = catalogue.motion(motion.verb)
    if card is None:
        hint, nearest = _nearest(motion.verb, [v for v in catalogue.motions if catalogue.motion(v)])
        message = f"there is no motion {motion.verb}; {hint}"
        example = catalogue.motions[nearest].example if nearest else ""
        return [_problem("unknown_motion", line, column, message, example)]
    verb, example, targets = card.verb, card.example, motion.targets
    if card.extra == "none" and not targets:
        message = f"{verb} needs a target, one of: {', '.join(card.applies)}"
        return [_problem("wrong_target", line, column, message, example)]
    if card.extra != "none" and len(targets) != 2:
        message = f"{verb} takes two targets: an object, then one of its {card.extra}s"
        return [_problem("wrong_target", line, column, message, example)]
    for target in targets:
        if target.index is not None:
            message = f"a motion's target is a bare name, not {target.name}[{target.index}]"
            return [_problem("wrong_target", line, column, message, example)]
    for target in targets if card.extra == "none" else targets[:1]:
        kind = known.kinds.get(target.name)
        if kind is None:
            message = f"{target.name} is not declared; declare it before the steps"
            return [_problem("unknown_name", line, column, message, example)]
        if kind not in card.applies:
            # The list gives way when the message is cut, so the target's kind is still read.
            tail = f"; {target.name} is of kind {kind}"
            room = max(_MESSAGE_MAX - len(f"{verb} applies to {tail}"), _SHOWN_MAX)
            message = f"{verb} applies to {cut(', '.join(card.applies), room)}{tail}"
            return [_problem("wrong_target", line, column, message, example)]
    if verb == "zoom" and (shared := _shared(motion, known, example)):
        return shared
    owner = known.objects.get(targets[0].name)
    if card.extra == "node" and owner is not None and owner.kind == "grid":
        cells = _board_cells(owner)
        cell = targets[1].name
        if cell not in cells:
            message = f"{cell} is not a cell of {owner.name}; its cells run from {cells[0]} to "
            message += f"{cells[-1]}, a column letter then a row number"
            return [_problem("unknown_name", line, column, message, example)]
        if _board_marks(owner).get(cell) == "#":
            message = f"{cell} is a wall of {owner.name}; visit marks an open cell"
            return [_problem("wrong_target", line, column, message, example)]
        if (owner.name, cell) in visited:
            message = f"{cell} is already visited in {owner.name}; visit marks a cell only once, "
            message += "so a second visit draws nothing. Tell the return in the narration"
            return [_problem("wrong_target", line, column, message, example)]
    elif card.extra == "node" and owner is not None:
        stratified = owner.kind == "layers"
        if stratified:
            strata = owner.settings.get("items")
            listed = (
                [_stratum_name(item) for item in strata.items] if isinstance(strata, Seq) else []
            )
        else:
            listed = _node_names(owner.settings)
        noun = "layer" if stratified else "node"
        if targets[1].name not in listed:
            message = f"{targets[1].name} is not a {noun} of {owner.name}; its {noun}s are "
            message += ", ".join(map(str, listed))
            return [_problem("unknown_name", line, column, message, example)]
        if (owner.name, targets[1].name) in visited:
            node = targets[1].name
            if stratified:
                message = f"{node} is already marked in {owner.name}; visit marks a layer only "
                message += "once, so a second visit draws nothing. Say it again in the narration"
                return [_problem("wrong_target", line, column, message, example)]
            if owner.kind == "pipeline":
                message = f"{node} is already a stage reached in {owner.name}; visit marks a stage"
            else:
                message = f"{node} is already visited in {owner.name}; visit marks a node"
            message += (
                " only once, so a second visit draws nothing. Show the return with a callout or a "
                f"label on {owner.name}, or tell it in the narration"
            )
            back = f'back = callout "back to {node}" on {owner.name} at {node}'
            return [_problem("wrong_target", line, column, message, back)]
    settings, problems = _fill(
        motion.settings, card.settings, verb, line, column, None, known, example
    )
    if problems:
        return problems
    if card.extra == "node" and owner is not None:
        visited.add((owner.name, targets[1].name))
    start = dict(running)
    moves = [] if card.flourish else _moves(card, motion, settings, known, running)
    if moves and isinstance(moves[0], Problem):
        return moves
    durations = known.theme.durations
    duration_s = durations["flourish" if card.flourish else card.family]
    bounded = any(spec.to in ("high", "low") for spec in card.moves)
    crossed = [
        round(abs(move.to - start[move.dial]) / known.dials[move.dial].by)
        for move in moves
        if bounded and known.dials[move.dial].by is not None and isinstance(move.to, float)
    ]
    steps = max(crossed, default=0)
    if steps > 0:
        duration_s = min(steps * durations["step"], durations["walk"])
    return MotionPlan(
        verb=verb,
        family=card.family,
        targets=[target.name for target in targets],
        moves=moves,
        flourish=card.flourish,
        fit="clause" if motion.clause else "theme",
        duration_s=duration_s,
        ease=card.family if card.family in ("enter", "exit") else "standard",
        steps=max(steps, 1),
        line=line,
    )


def _steps(
    lines: list[StepLine], known: _Known
) -> tuple[list[SceneStep], list[dict[str, DialValue]], list[Problem]]:
    running = {name: _copied(dial.value) for name, dial in known.dials.items()}
    snapshots = [{name: _copied(value) for name, value in running.items()}]
    built = []
    problems: list[Problem] = []
    visited: set[tuple[str, str]] = set()
    for step in lines:
        stages = []
        for stage in step.stages:
            plans = []
            for motion in stage:
                result = _motion(motion, known, running, visited)
                if isinstance(result, list):
                    problems += result
                else:
                    plans.append(result)
            stages.append(plans)
        built.append((step.n, stages))
        snapshots.append({name: _copied(value) for name, value in running.items()})
    if problems:
        return [], snapshots, problems
    return [SceneStep(n=n, stages=stages) for n, stages in built], snapshots, []


def _drawn_early(lines: list[StepLine], known: _Known, kept: list[str]) -> list[Problem]:
    first: dict[str, tuple[int, Motion]] = {}
    for step in lines:
        for stage in step.stages:
            for motion in stage:
                if known.catalogue.motions[motion.verb].family == "enter":
                    for target in motion.targets:
                        first.setdefault(target.name, (step.n, motion))
    problems = []
    for name, (n, motion) in first.items():
        vector = known.objects.get(name)
        if vector is None or vector.kind != "vector":
            continue
        axes = vector.settings["on"].name
        if axes in kept or first.get(axes, (n + 1, motion))[0] <= n:
            continue
        message = (
            f"{name} is drawn in step {n} before {axes}, the axes it sits on, is drawn; "
            f"draw {axes} in that step or earlier"
        )
        example = _example(known, "vector")
        problems.append(_problem("drawn_early", motion.line, motion.column, message, example))
    return problems


def _prepared(
    declaration: Declaration, scope: Scope | None, known: _Known
) -> tuple[SceneObject | None, list[Dial]] | list[Problem]:
    card = known.catalogue.block(declaration.kind)
    if card is None or not card.live_only:
        return _declare(declaration, scope, known)
    message = (
        f"{declaration.kind} takes a source reference and is drawn only live; "
        "a prepared scene cannot use it"
    )
    return [_problem("source_unbound", declaration.line, declaration.column, message)]


def _custom(
    declaration: Declaration, scene_object: SceneObject, known: _Known
) -> CustomBlock | list[Problem]:
    name, line, column = declaration.name, declaration.line, declaration.column
    example = _example(known, "custom")
    reads, size, code = (scene_object.settings[key] for key in ("reads", "size", "code"))
    problems = []
    if not 1 <= len(reads.items) <= 2:
        message = f"{name} reads {len(reads.items)} dials; a custom piece reads one or two"
        problems.append(_problem("custom_reads", line, column, message, example))
    words = [_word(item) for item in reads.items]
    for word in words:
        dial = known.dials.get(word) if word else None
        if dial is None or not isinstance(dial.value, float):
            message = f"{name} reads {word}, which is not a number dial declared before it"
            if word is None:
                message = f"{name} reads a value that is not a dial; reads takes [t, a]"
            problems.append(_problem("unknown_name", line, column, message, example))
    widths = [item.value for item in size.items if isinstance(item, Number) and item.value > 0]
    if len(widths) != 2 or len(size.items) != 2:
        message = f"{name}'s size is its width and height, two positive numbers such as (4, 2)"
        problems.append(_problem("custom_size", line, column, message, example))
    cap = known.theme.custom.max_code_chars
    if not 1 <= len(code.text) <= cap:
        message = f"{name}'s code has {len(code.text)} characters; it holds 1 to {cap}"
        problems.append(_problem("over_cap", line, column, message, example))
    if problems:
        return problems
    return CustomBlock(name=name, reads=words, size=(widths[0], widths[1]), code=code.text)


def compile_draft(
    script: Script, catalogue: Catalogue, theme: Theme
) -> tuple[SceneData | None, list[Problem]]:
    expanded = catalogue.expand(script)
    if isinstance(expanded, list):
        return None, expanded
    board = script.board.name if script.board else "full"
    if board not in theme.boards:
        message = f"there is no board {board}; the boards are {', '.join(theme.boards)}"
        line = script.board.line if script.board else 0
        return None, [_problem("unknown_board", line, 1, message, "board side")]
    known = _Known(
        catalogue=catalogue,
        theme=theme,
        regions=list(theme.boards[board]),
        reserved=_reserved(theme),
    )
    problems: list[Problem] = []
    pieces: list[CustomBlock] = []
    for declaration, scope in expanded.declarations:
        if declaration.kind == "custom" and "custom" in known.kinds.values():
            message = f"{declaration.name} is a second custom piece; a scene holds one custom piece"
            place = (declaration.line, declaration.column)
            problems.append(_problem("custom_twice", *place, message))
        result = _prepared(declaration, scope, known)
        known.kinds.setdefault(declaration.name, declaration.kind)
        known.places.setdefault(declaration.name, (declaration.line, declaration.column))
        if isinstance(result, list):
            problems += result
            continue
        scene_object, dials = result
        if scene_object is not None and scene_object.kind == "custom":
            piece = _custom(declaration, scene_object, known)
            if isinstance(piece, list):
                problems += piece
                continue
            pieces.append(piece)
        if scene_object is not None:
            known.objects[scene_object.name] = scene_object
        known.dials.update((dial.name, dial) for dial in dials)
    if not problems:
        problems += _bounds(known) + _arrows(known) + _second_axes(known)
        problems += _searches(script.uses, known) + _bells(script.uses, known)
        problems += _scales(script.uses, known)
        problems += _circles(script.uses, known)
        problems += _crossings(script.uses, known)
    steps, snapshots, missteps = _steps(expanded.steps, known)
    problems += missteps
    keep = script.keep.names if script.keep else []
    if not missteps:
        problems += _drawn_early(expanded.steps, known, keep) + _framed(known, steps)
        problems += _flights(known, steps, snapshots)
    for name in keep:
        if known.kinds.get(name) in (None, "dial"):
            message = f"{name} is not an object this script declares; keep names its objects"
            problems.append(
                _problem("keep_undeclared", script.keep.line, 1, message, "keep ax from previous")
            )
    counts = [
        (len(known.objects), OBJECTS_MAX, "objects"),
        (len(known.dials), DIALS_MAX, "dials, counting each object's property dials"),
    ]
    for count, cap, what in counts:
        if count > cap:
            message = f"the scene holds {count} {what}; a scene holds at most {cap}"
            problems.append(_problem("over_cap", 0, 0, message))
    if not known.objects and not problems:
        message = "a scene needs at least one object to draw"
        problems.append(_problem("empty_scene", 0, 0, message, "ax = axes x -3..3 y 0..9"))
    problems.sort(key=lambda problem: problem.line)
    if any(problem.severity == "error" for problem in problems):
        return None, problems
    scene = SceneData(
        format="motion/1",
        board=board,
        regions=known.regions,
        keep=list(keep),
        dials=list(known.dials.values()),
        objects=list(known.objects.values()),
        steps=steps,
        snapshots=snapshots,
        experimental=bool(pieces),
        custom=pieces,
    )
    weight = len(scene.model_dump_json().encode())
    if weight > SCENE_DATA_MAX_BYTES:
        message = (
            f"the scene is {weight} bytes of data; a scene holds at most {SCENE_DATA_MAX_BYTES}"
        )
        problems.append(_problem("scene_too_large", 0, 0, message))
        return None, problems
    problems += composition_problems(scene, catalogue, theme)
    problems.sort(key=lambda problem: problem.line)
    return scene, problems


def compile_scene(
    script: Script, catalogue: Catalogue, theme: Theme
) -> tuple[SceneData | None, list[Problem]]:
    scene, problems = compile_draft(script, catalogue, theme)
    if any(problem.severity == "error" for problem in problems):
        return None, problems
    return scene, problems


def quick_check(script: Script, catalogue: Catalogue, theme: Theme) -> list[Problem]:
    return compile_scene(script, catalogue, theme)[1]


def compile_drawing(
    declaration: Declaration,
    live: TagState,
    catalogue: Catalogue,
    theme: Theme,
    refs: RefBinder | None = None,
) -> SceneObject | Problem:
    name, kind = declaration.name, declaration.kind
    line, column = declaration.line, declaration.column
    scene = live.scene
    objects = [*(scene.objects if scene else []), *live.drawn.values()]
    dials = scene.dials if scene else []
    if name in {o.name for o in objects} | {d.name for d in dials}:
        message = f"{name} is already on the board; draw under another name or clear it first"
        return _problem("duplicate_name", line, column, message)
    card = catalogue.block(kind)
    if card is None or not card.live_drawable or kind == "dial":
        drawable = sorted(
            k
            for k, c in catalogue.blocks.items()
            if c.live_drawable and catalogue.block(k) and k != "dial"
        )
        message = f"a {kind} is not drawn live; the drawable kinds are {', '.join(drawable)}"
        return _problem("not_drawable", line, column, message)
    known = _Known(
        catalogue=catalogue,
        theme=theme,
        regions=list(scene.regions if scene else theme.boards["full"]),
        reserved=_reserved(theme),
        refs=refs,
    )
    for scene_object in objects:
        known.kinds[scene_object.name] = scene_object.kind
        known.objects[scene_object.name] = scene_object
    for dial in dials:
        known.dials[dial.name] = dial
        if dial.owner is None:
            known.kinds[dial.name] = "dial"
    settled = _settle(declaration, None, known)
    if isinstance(settled, list):
        return settled[0]
    _, checked, _ = settled
    made = _object(declaration, None, card, checked, known)
    if isinstance(made, list):
        return made[0]
    scene_object, _ = made
    axes = _axes_under(scene_object, known)
    if axes is None:
        return scene_object
    tree = scene_object.settings["at"].tree
    base = {
        dial.name: _copied(live.dials[dial.name])
        for dial in dials
        if dial.owner is None and not _names_list(live.dials[dial.name])
    }
    iterates = [o for o in objects if o.kind == "iterate"]
    needed = names(tree)
    for each in reversed(iterates):
        if each.name in needed:
            needed |= names(each.settings["next"].tree)
    order = [o.name for o in iterates if o.name in needed]
    failure = _probe(tree, order, set(), base, known, _within(axes))
    if failure is None:
        return scene_object
    kind = failure[0]
    if kind == "outside":
        return _problem("outside", line, column, _outside(name, axes, ""), card.example)
    message = f"{name}'s at {_EVAL_WORDS[kind]}"
    return _problem(_EVAL_CODES[kind], line, column, message, card.example)


def _tag_problem(code: str, message: str, example: str = "") -> Problem:
    return _problem(code, 1, 1, message, example)


def _dial_problem(tag: SetTag | HandTag, live: TagState) -> Problem | Dial:
    if live.scene is None:
        message = f"the board is blank and has no dial {tag.dial}; draw on it instead"
        return _tag_problem("blank_board", message, '<draw m = math "a + b">')
    dials = {d.name: d for d in live.scene.dials if d.owner is None}
    turnable = ", ".join(name for name, d in dials.items() if d.live) or "none"
    dial = dials.get(tag.dial)
    if dial is None:
        message = f"there is no dial {tag.dial}; the live dials are {turnable}"
        return _tag_problem("unknown_dial", message)
    if not dial.live:
        message = (
            f"{tag.dial} is not live, so only the steps move it; the live dials are {turnable}"
        )
        return _tag_problem("not_live", message)
    return dial


def check_tag(
    tag: Tag,
    live: TagState,
    catalogue: Catalogue,
    theme: Theme,
    refs: RefBinder | None = None,
) -> Problem | None:
    scene = live.scene
    objects = [*(scene.objects if scene else []), *live.drawn.values()]
    on_board = [o.name for o in objects]
    targets = objects
    if isinstance(tag, StepTag | SceneTag):
        return None
    if isinstance(tag, SetTag | HandTag):
        dial = _dial_problem(tag, live)
        if isinstance(dial, Problem):
            return dial
        if isinstance(tag, HandTag):
            if not isinstance(dial.value, float):
                message = f"{tag.dial} holds several numbers; hand over a single number dial"
                return _tag_problem("setting_type", message)
            if live.handed is not None:
                message = f"the learner already holds {live.handed}; take it back first"
                return _tag_problem("owned", message, f"<take {live.handed}>")
            return None
        if live.handed == tag.dial:
            message = f"the learner holds {tag.dial}; take it back before setting it"
            return _tag_problem("owned", message, f"<take {tag.dial}>")
        value = tag.value
        if isinstance(dial.value, float):
            levels = [value.value] if isinstance(value, Number) else None
            takes = "a number"
        else:
            items = value.items if isinstance(value, Seq) and value.kind == "tuple" else []
            numbers = [item.value for item in items if isinstance(item, Number)]
            levels = numbers if len(numbers) == len(items) == len(dial.value) else None
            takes = f"a tuple of {len(dial.value)} numbers"
        if levels is None:
            return _tag_problem("setting_type", f"{tag.dial} takes {takes}")
        if any(not dial.low <= level <= dial.high for level in levels):
            message = f"{tag.dial} runs {dial.low:g} to {dial.high:g}; set it inside that range"
            return _tag_problem("out_of_range", message)
        return None
    if isinstance(tag, PointTag | LookTag | OrbitTag) and tag.target is not None:
        if tag.target not in on_board:
            message = (
                f"{tag.target} is not on the board; the objects are {', '.join(on_board) or 'none'}"
            )
            return _tag_problem("unknown_name", message)
        targets = [o for o in objects if o.name == tag.target]
    if isinstance(tag, OrbitTag) and not any("z" in o.settings for o in targets):
        message = "nothing on the board is 3D, so there is nothing to orbit; point at an object"
        return _tag_problem("no_3d", message)
    if isinstance(tag, TakeTag) and live.handed != tag.dial:
        held = f"the learner holds {live.handed}" if live.handed else "the learner holds no dial"
        return _tag_problem("not_handed", f"{tag.dial} was never handed over; {held}")
    if isinstance(tag, DrawTag):
        drawn = compile_drawing(tag.declaration, live, catalogue, theme, refs)
        return drawn if isinstance(drawn, Problem) else None
    if isinstance(tag, ClearTag) and tag.target not in live.drawn:
        drawings = ", ".join(live.drawn) or "none"
        message = (
            f"{tag.target} is not a live drawing, so it cannot be cleared; drawings: {drawings}"
        )
        return _tag_problem("not_a_drawing", message)
    return None
