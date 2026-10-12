from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

NAME = r"^[A-Za-z][A-Za-z0-9_]{0,31}$"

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
    text: str = Field(max_length=400)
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
