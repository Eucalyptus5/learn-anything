import asyncio
import hashlib
import logging
from collections.abc import Awaitable, Callable, Container, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from tutor.motion.catalogue import CATALOGUE, Catalogue, cut
from tutor.motion.check import compile_drawing, compile_scene, source_problems
from tutor.motion.composition import (
    REFUSED_REGION,
    layout_composition_problems,
    refused_problems,
)
from tutor.motion.figures import figure_problems
from tutor.motion.geometry import (
    _labels_on_blocks,
    geometry_problems,
    label_block_problems,
    label_value_problems,
)
from tutor.motion.language import parse_line
from tutor.motion.look import (
    VARIANTS_MAX,
    LookConfig,
    LookResult,
    LookSamples,
    LookVariant,
    look,
)
from tutor.motion.report import Box, LayoutReport, _axes
from tutor.motion.schema import (
    Declaration,
    DialValue,
    Ref,
    SceneData,
    SceneObject,
    Script,
    Span,
)
from tutor.motion.theme import THEME, Theme

ITEMS = {
    1: "the quick check",
    2: "crowding and change",
    3: "say lines",
    4: "restore",
    5: "geometry",
    6: "no custom piece",
    7: "live dials and room",
}
PROBLEM_MAX_CHARS = 300
PROBLEMS_MAX = 12
DIAL_TOLERANCE = 1e-9
ROOM = "room"
ROOM_PROBE = "room_probe"
SIDES = ("x", "y", "w", "h")

logger = logging.getLogger(__name__)

Sentence = Annotated[str, Field(min_length=1, max_length=PROBLEM_MAX_CHARS)]


class Cause(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: Literal["crowded", "restore", "off_axes", "label_on_block"]
    step: int = Field(ge=1)
    region: str | None = None
    crowding: dict[str, float] = Field(default_factory=dict)
    axes: str | None = None
    dial: str | None = None
    value: DialValue | None = None
    reach: dict[Literal["x", "y"], tuple[float, float]] = Field(default_factory=dict)
    label: str | None = None


class Rejection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item: int = Field(ge=1, le=7)
    problems: list[Sentence] = Field(min_length=1, max_length=PROBLEMS_MAX)
    causes: list[Cause] = Field(default_factory=list)

    def render(self) -> str:
        head = f"Admission item {self.item} ({ITEMS[self.item]}) failed:"
        return "\n".join([head, *(f"- {problem}" for problem in self.problems)])


AdmitFn = Callable[..., Awaitable[SceneData | Rejection]]


@dataclass
class _Board:
    scene: SceneData
    dials: dict[str, DialValue]
    handed: str | None = None
    drawn: dict[str, SceneObject] = field(default_factory=dict)


def _rejected(item: int, problems: list[str], causes: Sequence[Cause] = ()) -> Rejection:
    kept = dict.fromkeys(cut(problem, PROBLEM_MAX_CHARS) for problem in problems)
    return Rejection(item=item, problems=list(kept)[:PROBLEMS_MAX], causes=list(causes))


def _crowding(ends: list[LayoutReport]) -> dict[str, float]:
    highest: dict[str, float] = {}
    for end in ends:
        for region in end.regions:
            highest[region.name] = max(region.crowding, highest.get(region.name, 0.0))
    return highest


def _crowded(
    ends: list[LayoutReport], dial: str | None = None, value: DialValue | None = None
) -> list[Cause]:
    crowding = _crowding(ends)
    return [
        Cause(
            code="crowded",
            step=n,
            region=region.name,
            crowding=crowding,
            dial=dial,
            value=value,
        )
        for n, end in enumerate(ends, start=1)
        for region in end.regions
        if region.crowding > 1.0
    ]


def _off_axes(
    scene: SceneData,
    reports: list[tuple[int, LayoutReport]],
    theme: Theme,
    dial: str | None = None,
    value: DialValue | None = None,
) -> list[Cause]:
    objects = {scene_object.name: scene_object for scene_object in scene.objects}
    reached: dict[tuple[str, str], tuple[float, float]] = {}
    left: dict[str, tuple[int, set[str]]] = {}
    for n, seen in reports:
        positions = seen.positions
        if positions is None:
            continue
        shown = {each.name for each in seen.objects if each.visible}
        for scene_object in scene.objects:
            name, axes = scene_object.name, _axes(scene_object, objects)
            frame = positions.axes.get(axes or "")
            if name not in shown or name not in positions.points:
                continue
            if axes is None or frame is None or 0 in frame.scale:
                continue
            (ox, oy), (sx, sy) = frame.origin, frame.scale
            stage_x, stage_y = positions.points[name]
            at = {"x": ((stage_x - ox) / sx, sx), "y": ((oy - stage_y) / sy, sy)}
            for axis, (data, scale) in at.items():
                low, high = reached.get((axes, axis), (data, data))
                reached[axes, axis] = (min(low, data), max(high, data))
                span = objects[axes].settings.get(axis)
                slack = theme.geometry.tolerance / abs(scale)
                if isinstance(span, Span) and not span.low - slack <= data <= span.high + slack:
                    left.setdefault(axes, (n, set()))[1].add(axis)
    return [
        Cause(
            code="off_axes",
            step=n,
            axes=axes,
            dial=dial,
            value=value,
            reach={axis: reached[axes, axis] for axis in ("x", "y") if axis in out},
        )
        for axes, (n, out) in left.items()
    ]


def _on_block(
    scene: SceneData,
    reports: list[tuple[int, LayoutReport]],
    ends: list[LayoutReport],
    theme: Theme,
) -> Cause:
    n, region, label = next(
        (n, region, label)
        for n, seen in reports
        for region, label, _ in _labels_on_blocks(scene, seen, theme)
    )
    return Cause(
        code="label_on_block", step=n, region=region, crowding=_crowding(ends), label=label
    )


def _room(scene: SceneData, catalogue: Catalogue, theme: Theme) -> SceneObject | None:
    board = _Board(scene=scene, dials={dial.name: dial.value for dial in scene.dials})
    for kind in sorted(catalogue.blocks):
        card = catalogue.block(kind)
        if card is None or not card.live_drawable:
            continue
        example = parse_line(card.example)
        if not isinstance(example, Declaration):
            continue
        probe = example.model_copy(update={"name": ROOM_PROBE})
        drawn = compile_drawing(probe, board, catalogue, theme)
        if isinstance(drawn, SceneObject):
            return drawn
    return None


def look_samples(scene: SceneData, catalogue: Catalogue, theme: Theme) -> LookSamples:
    variants = []
    for dial in scene.dials:
        if not dial.live:
            continue
        levels = (
            ("low", dial.low),
            ("middle", dial.low + (dial.high - dial.low) / 2),
            ("high", dial.high),
        )
        for end, level in levels:
            value = [level] * len(dial.value) if isinstance(dial.value, list) else level
            variants.append(LookVariant(name=f"{dial.name} {end}", dials={dial.name: value}))
    room = _room(scene, catalogue, theme)
    if room is not None:
        variants.append(LookVariant(name=ROOM, dials={}, room=room))
    return LookSamples(motion=theme.geometry.motion_samples, variants=variants[:VARIANTS_MAX])


def _same_dial(theirs: DialValue | None, ours: DialValue | None) -> bool:
    if isinstance(theirs, float) and isinstance(ours, float):
        return abs(theirs - ours) <= DIAL_TOLERANCE
    return theirs == ours


def _sides(theirs: Box, ours: Box, tolerance: float) -> list[str]:
    return [side for side in SIDES if abs(getattr(theirs, side) - getattr(ours, side)) > tolerance]


def _differences(n: int, show: LayoutReport, played: LayoutReport, tolerance: float) -> list[str]:
    found = []

    def differ(what: str, theirs: object, ours: object) -> None:
        theirs, ours = ("missing" if side is None else side for side in (theirs, ours))
        found.append(f"show({n}) and play(1..{n}) differ: {what} {theirs} against {ours}")

    def present(key: object, side: Container[object]) -> str | None:
        return "reported" if key in side else None

    def boxes(what: str, theirs: Box, ours: Box) -> None:
        for side in _sides(theirs, ours, tolerance):
            differ(f"{what} box {side}", getattr(theirs, side), getattr(ours, side))

    for key in dict.fromkeys([*played.dials, *show.dials]):
        theirs, ours = show.dials.get(key), played.dials.get(key)
        if not _same_dial(theirs, ours):
            differ(f"dial {key}", theirs, ours)
    shown = {each.name: each for each in show.objects}
    seen = {each.name: each for each in played.objects}
    for name in dict.fromkeys([*seen, *shown]):
        if name not in shown or name not in seen:
            differ(name, present(name, shown), present(name, seen))
            continue
        if shown[name].visible != seen[name].visible:
            differ(f"{name} visible", shown[name].visible, seen[name].visible)
        boxes(name, shown[name].box, seen[name].box)
    shown_labels = {(label.owner, label.text): label.box for label in show.labels}
    seen_labels = {(label.owner, label.text): label.box for label in played.labels}
    for owner, text in dict.fromkeys([*seen_labels, *shown_labels]):
        key = (owner, text)
        if key not in shown_labels or key not in seen_labels:
            differ(
                f"{owner}'s label {text!r}", present(key, shown_labels), present(key, seen_labels)
            )
            continue
        boxes(f"{owner}'s label", shown_labels[key], seen_labels[key])
    shown_regions = {region.name: region.crowding for region in show.regions}
    seen_regions = {region.name: region.crowding for region in played.regions}
    for name in dict.fromkeys([*seen_regions, *shown_regions]):
        theirs, ours = shown_regions.get(name), seen_regions.get(name)
        if theirs is None or ours is None or abs(theirs - ours) > tolerance:
            differ(f"region {name} crowding", theirs, ours)
    theirs, ours = show.smallest_text, played.smallest_text
    apart = theirs != ours if theirs is None or ours is None else abs(theirs - ours) > tolerance
    if apart:
        differ("smallest text", theirs, ours)
    if set(show.moved_labels) != set(played.moved_labels):
        differ("moved labels", sorted(show.moved_labels), sorted(played.moved_labels))
    return found


def _restores(result: LookResult, theme: Theme) -> dict[int, list[str]]:
    tolerance = theme.geometry.restore_tolerance
    played = {step.n: step.end for step in result.steps}
    restored = {each.n: each.show for each in result.restore}
    return {
        n: _differences(n, restored[n], end, tolerance)
        if n in restored
        else [f"show({n}) was never reported, so step {n} cannot be restored"]
        for n, end in played.items()
    }


def restore_problems(result: LookResult, theme: Theme) -> list[str]:
    return [problem for found in _restores(result, theme).values() for problem in found]


def _changed(before: LayoutReport, after: LayoutReport, tolerance: float) -> bool:
    was = {each.name: each.box for each in before.objects if each.visible}
    now = {each.name: each.box for each in after.objects if each.visible}
    if was.keys() != now.keys() or any(_sides(was[name], now[name], tolerance) for name in now):
        return True
    was_labels = {(label.owner, label.text): label.box for label in before.labels}
    now_labels = {(label.owner, label.text): label.box for label in after.labels}
    if was_labels.keys() != now_labels.keys():
        return True
    if any(_sides(was_labels[key], now_labels[key], tolerance) for key in now_labels):
        return True
    keys = before.dials.keys() | after.dials.keys()
    return any(not _same_dial(before.dials.get(key), after.dials.get(key)) for key in keys)


def _judged(scene: SceneData) -> set[str]:
    objects = {scene_object.name: scene_object for scene_object in scene.objects}

    def plotted(scene_object: SceneObject, key: str) -> bool:
        ref = scene_object.settings.get(key)
        return isinstance(ref, Ref) and ref.name in objects and objects[ref.name].kind == "plot"

    return {
        o.name for o in scene.objects if o.kind == "plot" or plotted(o, "on") or plotted(o, "of")
    }


def _variant_problems(
    scene: SceneData, samples: LookSamples, result: LookResult, theme: Theme
) -> tuple[list[str], list[str], list[Cause]]:
    reported = {variant.name: variant for variant in result.variants}
    problems: list[str] = []
    warnings: list[str] = []
    causes: list[Cause] = []
    reached: dict[str, str] = {}
    for variant in samples.variants:
        name, dial, value, level = variant.name, None, "", None
        if variant.room is None:
            [(dial, level)] = variant.dials.items()
            parts = level if isinstance(level, list) else [level]
            value = ", ".join(f"{part:g}" for part in parts)
            name = f"{name} ({dial} at {value})"
        gathered = reported.get(variant.name)
        if gathered is None:
            problems.append(f"{name}: the look check returned nothing for this variant")
            continue
        failed = []
        for n, end in enumerate(gathered.ends, start=1):
            if end.failed is None:
                continue
            if variant.room is None:
                failed.append(f"{name} at step {n}: {end.failed}")
            else:
                warnings.append(f"{ROOM}: {end.failed}")
        layout = layout_composition_problems(scene, gathered.ends, theme)
        found = [problem for problem in layout if problem.severity == "error"]
        found += geometry_problems(scene, gathered.ends, theme)
        failed += [f"{name}: {problem.render()}" for problem in found]
        if failed and dial is not None:
            reached.setdefault(dial, value)
            ends = list(enumerate(gathered.ends, start=1))
            causes += _crowded(gathered.ends, dial, level)
            causes += _off_axes(scene, ends, theme, dial, level)
        problems += failed
    problems += [
        f"{dial} may reach {value} while the scene plays; widen what it moves along so every "
        "value stays inside its region, and keep the range the brief asks for"
        for dial, value in reached.items()
    ]
    return problems, warnings, causes


def incomplete_look(scene: SceneData, result: LookResult) -> Rejection | None:
    refusals: dict[int, str] = {}
    if result.opening is not None and result.opening.failed is not None:
        refusals[0] = result.opening.failed
    else:
        for step in result.steps:
            if step.end.failed is not None:
                refusals[step.n] = step.end.failed
            elif step.end.step != step.n:
                refusals[step.n] = f"the runtime rolled it back to step {step.end.step}"
    found = list(result.errors)
    if result.opening is None:
        found.append("the look check reported no opening state")
    found += [problem.render() for problem in refused_problems(scene, refusals)]
    if 0 not in refusals:
        done = {step.n for step in result.steps}
        found += [
            f"the look check reported no end for step {n}"
            for n in range(1, len(scene.steps) + 1)
            if n not in done
        ]
    if not found:
        return None
    reports = [result.opening] if result.opening is not None else []
    reports += [step.end for step in result.steps]
    crowding = _crowding(reports)
    regions: dict[str, int] = {}
    for n, reason in refusals.items():
        parsed = REFUSED_REGION.match(reason)
        if parsed:
            regions.setdefault(parsed.group(1), max(n, 1))
    causes = [
        Cause(code="crowded", step=step, region=region, crowding=crowding)
        for region, step in regions.items()
    ]
    return _rejected(2, found, causes)


def admission_problems(
    scene: SceneData, samples: LookSamples, result: LookResult, theme: Theme
) -> tuple[Rejection | None, list[str]]:
    tolerance = theme.geometry.restore_tolerance
    steps = {step.n: step for step in result.steps}
    played = [steps[n] for n in range(1, len(scene.steps) + 1)]
    ends = [step.end for step in played]
    restores = _restores(result, theme)
    restored = [problem for found in restores.values() for problem in found]
    if restored:
        n = next(n for n in sorted(restores) if restores[n])
        region = max(steps[n].end.regions, key=lambda each: each.crowding)
        cause = Cause(code="restore", step=n, region=region.name, crowding=_crowding(ends))
        return _rejected(4, restored, [cause]), []
    layout = layout_composition_problems(scene, ends, theme)
    found = [problem.render() for problem in layout if problem.severity == "error"]
    warnings = [problem.render() for problem in layout if problem.severity == "warning"]
    before = result.opening
    for step in played:
        if not any(_changed(before, seen, tolerance) for seen in [*step.samples, step.end]):
            found.append(
                f"step {step.n} shows no visible change on the board, in any sample or at its "
                "end; move something or drop the step"
            )
        before = step.end
    if found:
        return _rejected(2, found, _crowded(ends)), []
    judged = _judged(scene)
    reports = []
    for step in played:
        for seen in [*step.samples, step.end]:
            reports.append((step.n, seen))
            shown = {each.name for each in seen.objects if each.visible}
            if seen.positions is None and shown & judged:
                found.append(
                    f"no positions reported at step {step.n}, progress {seen.progress:.2f}"
                )
    geometry = geometry_problems(scene, [seen for _, seen in reports], theme)
    geometry += label_value_problems(scene, ends, theme)
    positioned = [(n, seen) for n, seen in reports if seen.positions is not None]
    blocked = label_block_problems(scene, [seen for _, seen in positioned], theme)
    found += [problem.render() for problem in geometry + blocked]
    if found:
        causes = _off_axes(scene, reports, theme)
        if blocked:
            causes.append(_on_block(scene, positioned, ends, theme))
        return _rejected(5, found, causes), []
    found, rooms, causes = _variant_problems(scene, samples, result, theme)
    if found:
        return _rejected(7, found, causes), []
    return None, warnings + rooms


def short_of_brief(count: int, steps: int | None) -> str | None:
    if steps is None or count >= steps:
        return None
    return (
        f"the brief plans {steps} steps and the script has {count}; "
        "write one step per planned step, then one say line per step"
    )


def say_problems(say: list[str], count: int) -> list[str]:
    found = []
    if len(say) != count:
        found.append(
            f"there are {len(say)} say lines for {count} steps; write one say line per step"
        )
    for n, line in enumerate(say, start=1):
        found += [f"say line {n}: {problem.message}" for problem in source_problems(line, 0, 0)]
    return found


async def admit(
    script: Script,
    say: list[str],
    previous: SceneData | None,
    *,
    config: LookConfig,
    catalogue: Catalogue = CATALOGUE,
    theme: Theme = THEME,
    look_fn: Callable[..., Awaitable[LookResult]] = look,
    allow_custom: bool = False,
    steps: int | None = None,
    amounts: frozenset[float] | None = None,
) -> SceneData | Rejection:
    scene, problems = await asyncio.to_thread(compile_scene, script, catalogue, theme)
    found = [problem.render() for problem in problems if problem.severity == "error"]
    kept = script.keep.names if script.keep else []
    if kept and previous is None:
        found.append(
            f"keep names {', '.join(kept)} from a previous scene, and there is none; "
            "drop the keep line"
        )
    elif previous is not None:
        held = {scene_object.name for scene_object in previous.objects}
        found += [
            f"keep names {name}, which the previous scene does not hold"
            for name in kept
            if name not in held
        ]
    short = None if scene is None else short_of_brief(len(scene.steps), steps)
    if short is not None:
        found.append(short)
    if scene is not None and amounts is not None:
        found += await asyncio.to_thread(figure_problems, scene, amounts)
    if scene is None or found:
        return _rejected(1, found)
    found = say_problems(say, len(scene.steps))
    if found:
        return _rejected(3, found)
    custom = [o.name for o in scene.objects if o.kind == "custom"]
    if custom and not allow_custom:
        return _rejected(
            6,
            [
                f"{name} is a custom piece; a learner scene draws library blocks only"
                for name in custom
            ],
        )
    for piece in scene.custom:
        digest = hashlib.sha256(piece.code.encode()).hexdigest()
        logger.info("custom.used sha256=%s chars=%d", digest, len(piece.code))
    samples = await asyncio.to_thread(look_samples, scene, catalogue, theme)
    result = await look_fn(scene, samples=samples, config=config)
    incomplete = incomplete_look(scene, result)
    if incomplete is not None:
        return incomplete
    missing = [piece.name for piece in scene.custom if piece.name not in result.tables]
    if missing:
        return _rejected(
            6, [f"{name}: the look check built no table for this custom piece" for name in missing]
        )
    rejection, warnings = await asyncio.to_thread(admission_problems, scene, samples, result, theme)
    if rejection is not None:
        return rejection
    if scene.custom:
        pieces = [p.model_copy(update={"table": result.tables[p.name]}) for p in scene.custom]
        scene = scene.model_copy(update={"custom": pieces})
    warnings += [problem.render() for problem in problems if problem.severity == "warning"]
    logger.info(
        "admit.admitted steps=%d warnings=%d look_ms=%d", len(scene.steps), len(warnings), result.ms
    )
    return scene
