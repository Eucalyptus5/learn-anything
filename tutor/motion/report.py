from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tutor.motion.schema import (
    DialValue,
    LiveText,
    Readout,
    Ref,
    SceneData,
    SceneObject,
    Text,
    TexValue,
)
from tutor.motion.tex import plain

ITEMS_MAX = 160
CURVE_MIN = 2
CURVE_MAX = 64
SHOWN_ONLY = ("drawn", "opacity", "highlight")
READOUTS = {"point": ("x", "y"), "tangent": ("slope",)}

Point = tuple[float, float]
Size = Annotated[float, Field(ge=0)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Box(_Model):
    x: float
    y: float
    w: Size
    h: Size


class ObjectReport(_Model):
    name: str
    kind: str
    region: str
    box: Box
    visible: bool
    opacity: float = Field(ge=0, le=1)


class LabelReport(_Model):
    owner: str
    text: str = Field(max_length=400)
    size: float = Field(gt=0)
    box: Box
    side: Literal["left", "right", "above", "below"]
    moved: Size
    leader: bool


class RegionReport(_Model):
    name: str
    box: Box
    count: int = Field(ge=0)
    crowding: Size


class AxesFrame(_Model):
    origin: Point
    scale: Point


class Positions(_Model):
    axes: dict[str, AxesFrame]
    points: dict[str, Point]
    segments: dict[str, tuple[Point, Point]]
    curves: dict[str, Annotated[list[Point], Field(min_length=CURVE_MIN, max_length=CURVE_MAX)]]


class LayoutReport(_Model):
    step: int = Field(ge=0)
    progress: float = Field(ge=0, le=1)
    settled: bool
    dials: dict[str, DialValue]
    objects: list[ObjectReport] = Field(max_length=ITEMS_MAX)
    labels: list[LabelReport] = Field(max_length=ITEMS_MAX)
    regions: list[RegionReport] = Field(min_length=1, max_length=3)
    smallest_text: Size | None
    moved_labels: list[str]
    positions: Positions | None
    failed: str | None = Field(max_length=200)


def read_report(raw: object) -> LayoutReport | str:
    if not isinstance(raw, dict):
        return "a report is an object"
    try:
        return LayoutReport.model_validate(raw)
    except ValidationError as error:
        first = error.errors()[0]
        location = ".".join(str(part) for part in first["loc"])
        return f"{location}: {first['msg']}"


def _number(value: float) -> str:
    return f"{value:.2f}"


def _item(item: float | str) -> str:
    return item if isinstance(item, str) else _number(item)


def _dial(value: DialValue) -> str:
    if isinstance(value, float):
        return _number(value)
    if value and all(isinstance(item, float) for item in value):
        return f"({', '.join(map(_number, value))})"
    return f"[{', '.join(map(_item, value))}]"


def _axes(scene_object: SceneObject, objects: dict[str, SceneObject]) -> str | None:
    while scene_object.kind != "axes":
        ref = scene_object.settings.get("on") or scene_object.settings.get("of")
        if not isinstance(ref, Ref) or ref.name not in objects:
            return None
        scene_object = objects[ref.name]
    return scene_object.name


def _where(
    scene_object: SceneObject, objects: dict[str, SceneObject], positions: Positions | None
) -> str:
    if positions is None or scene_object.name not in positions.points:
        return ""
    frame = positions.axes.get(_axes(scene_object, objects) or "")
    if frame is None:
        return ""
    (ox, oy), (sx, sy) = frame.origin, frame.scale
    stage_x, stage_y = positions.points[scene_object.name]
    return f" at x {(stage_x - ox) / sx:.2f}, y {(oy - stage_y) / sy:.2f}"


def _line(
    scene_object: SceneObject,
    shown: ObjectReport,
    objects: dict[str, SceneObject],
    report: LayoutReport,
) -> str:
    name = scene_object.name
    line = f"- {shown.kind} {name} in {shown.region}"
    value = scene_object.settings.get("value")
    if isinstance(value, TexValue):
        line += f': "{plain(value.tree)}"'
    elif isinstance(value, Text):
        line += f': "{value.text}"'
    elif isinstance(value, LiveText):
        parts = (f"{{{p.name}}}" if isinstance(p, Readout) else p for p in value.parts)
        line += f': "{"".join(parts)}"'
    line += _where(scene_object, objects, report.positions)
    hidden = (*SHOWN_ONLY, *READOUTS.get(scene_object.kind, ()))
    for key, dial in report.dials.items():
        owner, dot, prop = key.partition(".")
        if not dot or owner != name or prop in hidden:
            continue
        if isinstance(dial, float):
            line += f", {prop} {_number(dial)}"
        else:
            line += f", {prop} {', '.join(map(_item, dial))}"
    highlight = report.dials.get(f"{name}.highlight")
    if isinstance(highlight, float) and highlight > 0:
        line += ", highlighted"
    for label in report.labels:
        if label.owner == name:
            line += f', label "{label.text}" {label.side}'
    if name in report.moved_labels:
        line += ", label moved"
    return line


def _describe(scene: SceneData, report: LayoutReport) -> str:
    objects = {scene_object.name: scene_object for scene_object in scene.objects}
    shown = {each.name: each for each in report.objects if each.visible}
    lines = [f"Step {report.step} ends with:"]
    lines += [
        _line(scene_object, shown[scene_object.name], objects, report)
        for scene_object in scene.objects
        if scene_object.name in shown
    ]
    own = [
        f"{dial.name} {_dial(report.dials[dial.name])}"
        for dial in scene.dials
        if dial.owner is None and dial.name in report.dials
    ]
    if own:
        lines.append(f"Dials: {', '.join(own)}.")
    crowding = ", ".join(f"{region.name} {region.crowding:.2f}" for region in report.regions)
    smallest = "none" if report.smallest_text is None else f"{report.smallest_text:.0f}"
    lines.append(f"Smallest text {smallest}; crowding: {crowding}.")
    if report.failed is not None:
        lines.append(f"The runtime failed here: {report.failed}.")
    return "\n".join(lines)


def describe(scene: SceneData, reports: list[LayoutReport]) -> list[str]:
    return [_describe(scene, report) for report in reports]
