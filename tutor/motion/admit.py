import asyncio
import hashlib
import logging
from collections.abc import Awaitable, Callable, Container
from dataclasses import dataclass, field
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from tutor.motion.catalogue import CATALOGUE, Catalogue, cut
from tutor.motion.check import compile_drawing, compile_scene, source_problems
from tutor.motion.composition import layout_composition_problems
from tutor.motion.geometry import geometry_problems
from tutor.motion.language import parse_line
from tutor.motion.look import (
    VARIANTS_MAX,
    LookConfig,
    LookResult,
    LookSamples,
    LookVariant,
    look,
)
from tutor.motion.report import Box, LayoutReport
from tutor.motion.schema import Declaration, DialValue, Ref, SceneData, SceneObject, Script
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


class Rejection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item: int = Field(ge=1, le=7)
    problems: list[Sentence] = Field(min_length=1, max_length=PROBLEMS_MAX)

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


def _rejected(item: int, problems: list[str]) -> Rejection:
    kept = dict.fromkeys(cut(problem, PROBLEM_MAX_CHARS) for problem in problems)
    return Rejection(item=item, problems=list(kept)[:PROBLEMS_MAX])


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


def restore_problems(result: LookResult, theme: Theme) -> list[str]:
    tolerance = theme.geometry.restore_tolerance
    played = {step.n: step.end for step in result.steps}
    restored = {each.n: each.show for each in result.restore}
    problems = []
    for n, end in played.items():
        if n not in restored:
            problems.append(f"show({n}) was never reported, so step {n} cannot be restored")
            continue
        problems += _differences(n, restored[n], end, tolerance)
    return problems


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
) -> tuple[list[str], list[str]]:
    reported = {variant.name: variant for variant in result.variants}
    problems: list[str] = []
    warnings: list[str] = []
    reached: dict[str, str] = {}
    for variant in samples.variants:
        name, dial, value = variant.name, None, ""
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
        problems += failed
    problems += [
        f"{dial} may reach {value} while the scene plays; narrow its range so every value "
        "keeps the scene inside its regions"
        for dial, value in reached.items()
    ]
    return problems, warnings


def incomplete_look(scene: SceneData, result: LookResult) -> Rejection | None:
    found = list(result.errors)
    if result.opening is None:
        found.append("the look check reported no opening state")
    done = {step.n for step in result.steps}
    found += [
        f"the look check reported no end for step {n}"
        for n in range(1, len(scene.steps) + 1)
        if n not in done
    ]
    return _rejected(2, found) if found else None


def admission_problems(
    scene: SceneData, samples: LookSamples, result: LookResult, theme: Theme
) -> tuple[Rejection | None, list[str]]:
    tolerance = theme.geometry.restore_tolerance
    steps = {step.n: step for step in result.steps}
    played = [steps[n] for n in range(1, len(scene.steps) + 1)]
    restored = restore_problems(result, theme)
    if restored:
        return _rejected(4, restored), []
    layout = layout_composition_problems(scene, [step.end for step in played], theme)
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
        return _rejected(2, found), []
    judged = _judged(scene)
    reports = []
    for step in played:
        for seen in [*step.samples, step.end]:
            reports.append(seen)
            shown = {each.name for each in seen.objects if each.visible}
            if seen.positions is None and shown & judged:
                found.append(
                    f"no positions reported at step {step.n}, progress {seen.progress:.2f}"
                )
    found += [problem.render() for problem in geometry_problems(scene, reports, theme)]
    if found:
        return _rejected(5, found), []
    found, rooms = _variant_problems(scene, samples, result, theme)
    if found:
        return _rejected(7, found), []
    return None, warnings + rooms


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
    if scene is None or found:
        return _rejected(1, found)
    found = []
    if len(say) != len(scene.steps):
        found.append(
            f"there are {len(say)} say lines for {len(scene.steps)} steps; "
            "write one say line per step"
        )
    for n, line in enumerate(say, start=1):
        found += [f"say line {n}: {problem.message}" for problem in source_problems(line, 0, 0)]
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
