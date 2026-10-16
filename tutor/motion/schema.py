import math
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tutor.motion.theme import THEME

NAME = r"^[A-Za-z][A-Za-z0-9_]{0,31}$"
LIST_MAX = 32
SCENE_DATA_MAX_BYTES = 120000
OBJECTS_MAX = 48
DIALS_MAX = 96
MOVES_MAX = 16
TEX_ATOM_MAX = 12
TEX_ROW_MAX = 120
TEX_TEXT_MAX = 80
MATRIX_MAX = 6
TEXT_MAX = 400
LIVE_PARTS_MAX = 16

Ident = Annotated[str, Field(pattern=NAME)]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Position = Annotated[int, Field(ge=0)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Number(_Model):
    kind: Literal["number"] = "number"
    value: Finite


class Ref(_Model):
    kind: Literal["ref"] = "ref"
    name: Ident
    index: Ident | Annotated[int, Field(ge=0)] | None = None


class Text(_Model):
    kind: Literal["text"] = "text"
    text: str = Field(max_length=TEXT_MAX)
    line: Position = 0
    column: Position = 0


class Span(_Model):
    kind: Literal["span"] = "span"
    low: Finite
    high: Finite


class Seq(_Model):
    kind: Literal["tuple", "list"]
    items: list["Value"] = Field(max_length=64)


class SourceRefSlot(_Model):
    kind: Literal["slot"] = "slot"
    id: Ident


Value = Annotated[Number | Ref | Text | Span | Seq | SourceRefSlot, Field(discriminator="kind")]
Seq.model_rebuild()


class Setting(_Model):
    key: str
    value: Value | None


class Declaration(_Model):
    line: Position = 0
    column: Position = 0
    name: Ident
    kind: Ident
    value: Value | None = None
    settings: list[Setting] = Field(default_factory=list, max_length=16)


class Motion(_Model):
    line: Position = 0
    column: Position = 0
    verb: Ident
    targets: list[Ref] = Field(default_factory=list, max_length=8)
    settings: list[Setting] = Field(default_factory=list, max_length=6)
    clause: bool = False


class StepLine(_Model):
    line: Position = 0
    n: int = Field(ge=1, le=5)
    stages: list[Annotated[list[Motion], Field(min_length=1, max_length=8)]] = Field(
        min_length=1, max_length=4
    )


class Keep(_Model):
    line: Position = 0
    names: list[Ident] = Field(min_length=1, max_length=16)


class Use(_Model):
    line: Position = 0
    column: Position = 0
    pattern: Ident
    name: Ident
    slots: list[Setting] = Field(default_factory=list, max_length=12)


class Board(_Model):
    line: Position = 0
    name: Ident


class Script(_Model):
    board: Board | None
    keep: Keep | None
    uses: list[Use] = Field(max_length=4)
    declarations: list[Declaration] = Field(max_length=64)
    steps: list[StepLine] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def _no_source_reference(self) -> Self:
        settings = [s for d in self.declarations for s in d.settings]
        settings += [s for u in self.uses for s in u.slots]
        settings += [
            s for step in self.steps for stage in step.stages for m in stage for s in m.settings
        ]
        values = [d.value for d in self.declarations] + [s.value for s in settings]
        stack = [value for value in values if value is not None]
        while stack:
            value = stack.pop()
            if value.kind == "slot":
                raise ValueError("source references belong only in live drawings")
            if isinstance(value, Seq):
                stack.extend(value.items)
        return self


class StepTag(_Model):
    kind: Literal["step"] = "step"
    n: int = Field(ge=1, le=5)


class SceneTag(_Model):
    kind: Literal["scene"] = "scene"
    n: int = Field(ge=1, le=12)


class SetTag(_Model):
    kind: Literal["set"] = "set"
    dial: Ident
    value: Value
    clause: bool = False


class PointTag(_Model):
    kind: Literal["point"] = "point"
    target: Ident


class LookTag(_Model):
    kind: Literal["look"] = "look"
    target: Ident


class OrbitTag(_Model):
    kind: Literal["orbit"] = "orbit"
    target: Ident | None = None


class HandTag(_Model):
    kind: Literal["hand"] = "hand"
    dial: Ident


class TakeTag(_Model):
    kind: Literal["take"] = "take"
    dial: Ident


class DrawTag(_Model):
    kind: Literal["draw"] = "draw"
    declaration: Declaration


class ClearTag(_Model):
    kind: Literal["clear"] = "clear"
    target: Ident


Tag = Annotated[
    StepTag
    | SceneTag
    | SetTag
    | PointTag
    | LookTag
    | OrbitTag
    | HandTag
    | TakeTag
    | DrawTag
    | ClearTag,
    Field(discriminator="kind"),
]


Family = Literal["enter", "exit", "emphasis", "change", "camera", "compare"]
DialNumber = Annotated[float, Field(strict=True, allow_inf_nan=False)]
DialValue = DialNumber | list[DialNumber] | list[str]


class Dial(_Model):
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,31}(\.[a-z][a-z0-9_]{0,15})?$")
    value: DialValue
    low: Finite | None = None
    high: Finite | None = None
    by: Finite | None = Field(default=None, gt=0)
    live: bool = False
    owner: str | None = None

    @model_validator(mode="after")
    def _fits_its_kind(self) -> Self:
        if (self.low is None) != (self.high is None):
            raise ValueError("low and high come together")
        ranged = self.low is not None
        if ranged and self.low >= self.high:
            raise ValueError("low must be below high")
        if self.live and self.owner is not None:
            raise ValueError("a property dial is never live")
        value = self.value
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            if len(value) > LIST_MAX:
                raise ValueError(f"a list dial holds at most {LIST_MAX} names")
            if ranged or self.live:
                raise ValueError("a list dial has no range and is never live")
            return self
        components = value if isinstance(value, list) else [value]
        if isinstance(value, list) and len(value) not in (2, 3):
            raise ValueError("a vector dial holds 2 or 3 numbers")
        if not ranged:
            raise ValueError("a number or vector dial needs low and high")
        if any(not self.low <= c <= self.high for c in components):
            raise ValueError("the value lies outside low and high")
        return self


class BoundRef(_Model):
    kind: Literal["bound"] = "bound"
    id: Ident
    source: Literal["path", "symbol", "lines"]


class Num(_Model):
    kind: Literal["num"] = "num"
    value: Finite


class Name(_Model):
    kind: Literal["name"] = "name"
    id: Ident


class Unary(_Model):
    kind: Literal["unary"] = "unary"
    op: Literal["-"]
    arg: "Expr"


class Binary(_Model):
    kind: Literal["binary"] = "binary"
    op: Literal["+", "-", "*", "/", "^"]
    left: "Expr"
    right: "Expr"


class Compare(_Model):
    kind: Literal["compare"] = "compare"
    op: Literal["<", "<=", ">", ">=", "==", "!="]
    left: "Expr"
    right: "Expr"


class Call(_Model):
    kind: Literal["call"] = "call"
    fn: Ident
    args: list["Expr"] = Field(min_length=1, max_length=8)


class Index(_Model):
    kind: Literal["index"] = "index"
    target: "Expr"
    at: "Expr"


class Tuple(_Model):
    kind: Literal["tuple"] = "tuple"
    items: list["Expr"] = Field(min_length=2, max_length=4)


Expr = Annotated[
    Num | Name | Unary | Binary | Compare | Call | Index | Tuple, Field(discriminator="kind")
]
Unary.model_rebuild()
Binary.model_rebuild()
Compare.model_rebuild()
Call.model_rebuild()
Index.model_rebuild()
Tuple.model_rebuild()


class ExprValue(_Model):
    kind: Literal["expr"] = "expr"
    tree: Expr
    params: list[Ident] = Field(max_length=3)


class TexRow(_Model):
    kind: Literal["row"] = "row"
    items: list["TexNode"] = Field(max_length=TEX_ROW_MAX)


class TexAtom(_Model):
    kind: Literal["atom"] = "atom"
    text: str = Field(min_length=1, max_length=TEX_ATOM_MAX)
    role: Literal["ident", "number", "op"]


class TexSymbol(_Model):
    kind: Literal["symbol"] = "symbol"
    name: str = Field(pattern=r"^[A-Za-z]{1,16}$|^[,;{}|]$")


class TexScripts(_Model):
    kind: Literal["scripts"] = "scripts"
    base: "TexNode"
    sub: "TexNode | None" = None
    sup: "TexNode | None" = None


class TexFrac(_Model):
    kind: Literal["frac"] = "frac"
    num: TexRow
    den: TexRow


class TexSqrt(_Model):
    kind: Literal["sqrt"] = "sqrt"
    body: TexRow


class TexAccent(_Model):
    kind: Literal["accent"] = "accent"
    accent: Literal["hat", "bar", "dot", "ddot", "tilde", "vec"]
    body: "TexNode"


class TexText(_Model):
    kind: Literal["text"] = "text"
    text: str = Field(max_length=TEX_TEXT_MAX)
    style: Literal["text", "mathrm"]


class TexFont(_Model):
    kind: Literal["font"] = "font"
    font: Literal["mathbb", "mathcal"]
    letter: str = Field(pattern=r"^[A-Za-z]$")


class TexMatrix(_Model):
    kind: Literal["matrix"] = "matrix"
    env: Literal["pmatrix", "bmatrix"]
    rows: list[Annotated[list[TexRow], Field(min_length=1, max_length=MATRIX_MAX)]] = Field(
        min_length=1, max_length=MATRIX_MAX
    )


class TexFence(_Model):
    kind: Literal["fence"] = "fence"
    open: str = Field(pattern=r"^([()\[\]|.]|\\[{}])$")
    close: str = Field(pattern=r"^([()\[\]|.]|\\[{}])$")
    body: TexRow


TexNode = Annotated[
    TexRow
    | TexAtom
    | TexSymbol
    | TexScripts
    | TexFrac
    | TexSqrt
    | TexAccent
    | TexText
    | TexFont
    | TexMatrix
    | TexFence,
    Field(discriminator="kind"),
]
TexRow.model_rebuild()
TexScripts.model_rebuild()
TexFrac.model_rebuild()
TexSqrt.model_rebuild()
TexAccent.model_rebuild()
TexMatrix.model_rebuild()
TexFence.model_rebuild()


class TexValue(_Model):
    kind: Literal["tex"] = "tex"
    tree: TexNode


class Readout(_Model):
    kind: Literal["readout"] = "readout"
    name: Ident
    owner: Ident | None


class LiveText(_Model):
    kind: Literal["live_text"] = "live_text"
    parts: list[Annotated[str, Field(max_length=TEXT_MAX)] | Readout] = Field(
        min_length=1, max_length=LIVE_PARTS_MAX
    )
    line: Position = 0
    column: Position = 0


CheckedValue = Annotated[
    Number | Ref | Text | Span | Seq | ExprValue | TexValue | BoundRef | LiveText,
    Field(discriminator="kind"),
]


class SceneObject(_Model):
    name: Ident
    kind: str
    region: str
    settings: dict[str, CheckedValue]
    props: list[str] = Field(max_length=8)
    major: bool
    pattern: str | None = None
    line: int = 0

    @model_validator(mode="after")
    def _owns_its_props(self) -> Self:
        if len(set(self.props)) != len(self.props):
            raise ValueError("props repeat")
        if any(not prop.startswith(f"{self.name}.") for prop in self.props):
            raise ValueError(f"every prop starts with {self.name}.")
        return self


class DialMove(_Model):
    dial: str
    to: DialValue


class MotionPlan(_Model):
    verb: str
    family: Family
    targets: list[str] = Field(max_length=8)
    moves: list[DialMove] = Field(max_length=MOVES_MAX)
    flourish: bool
    fit: Literal["theme", "clause"]
    duration_s: float = Field(gt=0, allow_inf_nan=False)
    ease: str
    steps: int = Field(default=1, ge=1)
    line: int = 0


class SceneStep(_Model):
    n: int = Field(ge=1, le=5)
    stages: list[Annotated[list[MotionPlan], Field(min_length=1, max_length=8)]] = Field(
        min_length=1, max_length=4
    )


class CustomTable(_Model):
    dials: list[Ident] = Field(min_length=1, max_length=2)
    grid: list[list[Finite]]
    frames: list[list[dict[str, object]]]

    @model_validator(mode="after")
    def _one_frame_per_grid_point(self) -> Self:
        if len(self.grid) != len(self.dials):
            raise ValueError("the grid holds one axis per dial")
        if len(self.frames) != math.prod(len(axis) for axis in self.grid):
            raise ValueError("the table holds one frame per grid point")
        pending: list[object] = list(self.frames)
        while pending:
            item = pending.pop()
            if isinstance(item, float) and not math.isfinite(item):
                raise ValueError("every number in a table is finite")
            if isinstance(item, dict):
                pending.extend(item.values())
            elif isinstance(item, list | tuple):
                pending.extend(item)
        return self


class CustomBlock(_Model):
    kind: Literal["custom"] = "custom"
    name: Ident
    reads: list[Ident] = Field(min_length=1, max_length=2)
    size: tuple[
        Annotated[float, Field(gt=0, allow_inf_nan=False)],
        Annotated[float, Field(gt=0, allow_inf_nan=False)],
    ]
    code: str = Field(min_length=1, max_length=THEME.custom.max_code_chars)
    table: CustomTable | None = None


class SceneData(_Model):
    format: Literal["motion/1"]
    board: str
    regions: list[str] = Field(min_length=1, max_length=3)
    keep: list[str]
    dials: list[Dial] = Field(max_length=DIALS_MAX)
    objects: list[SceneObject] = Field(min_length=1, max_length=OBJECTS_MAX)
    steps: list[SceneStep] = Field(min_length=1, max_length=5)
    snapshots: list[dict[str, DialValue]]
    experimental: bool = False
    custom: list[CustomBlock] = Field(default_factory=list, max_length=1)

    @model_validator(mode="after")
    def _adds_up(self) -> Self:
        dials = {dial.name: dial for dial in self.dials}
        if len(dials) != len(self.dials):
            raise ValueError("dial names repeat")
        objects = {o.name for o in self.objects}
        if len(objects) != len(self.objects):
            raise ValueError("object names repeat")
        for o in self.objects:
            if o.region not in self.regions:
                raise ValueError(f"{o.name} sits in an undeclared region {o.region}")
            for prop in o.props:
                if prop not in dials or dials[prop].owner != o.name:
                    raise ValueError(f"{prop} is not a dial {o.name} owns")
        pieces = [o.name for o in self.objects if o.kind == "custom"]
        if pieces != [piece.name for piece in self.custom]:
            raise ValueError("every custom object has its piece in custom, and only those")
        if self.custom and not self.experimental:
            raise ValueError("a scene with a custom piece is experimental")
        for piece in self.custom:
            if any(name not in dials or dials[name].owner is not None for name in piece.reads):
                raise ValueError(f"{piece.name} reads a dial the scene does not declare")
        if any(name not in objects for name in self.keep):
            raise ValueError("keep names an undeclared object")
        if [step.n for step in self.steps] != list(range(1, len(self.steps) + 1)):
            raise ValueError("steps are numbered 1 to n in order")
        for step in self.steps:
            for stage in step.stages:
                for plan in stage:
                    for move in plan.moves:
                        if move.dial not in dials:
                            raise ValueError(f"{move.dial} is not a declared dial")
        if len(self.snapshots) != len(self.steps) + 1:
            raise ValueError("one snapshot per step end plus the start")
        if any(snapshot.keys() != dials.keys() for snapshot in self.snapshots):
            raise ValueError("every snapshot holds every dial")
        stack = [value for o in self.objects for value in o.settings.values()]
        while stack:
            value = stack.pop()
            if value.kind in ("bound", "slot"):
                raise ValueError("source references belong only in live drawings")
            if isinstance(value, Seq):
                stack.extend(value.items)
        return self


class Problem(_Model):
    severity: Literal["error", "warning"]
    code: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    line: int = Field(ge=0)
    column: int = Field(ge=0)
    message: str = Field(min_length=1, max_length=300)
    example: str = Field(default="", max_length=200)

    def render(self) -> str:
        text = f"{self.severity}, line {self.line}, column {self.column}: {self.message}"
        return f"{text}. Example: {self.example}" if self.example else text
