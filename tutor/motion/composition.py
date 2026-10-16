import math
import re

from pydantic import BaseModel

from tutor.motion.catalogue import Catalogue, cut
from tutor.motion.expr import names
from tutor.motion.report import Box, LayoutReport
from tutor.motion.schema import (
    CheckedValue,
    DialValue,
    ExprValue,
    LiveText,
    Problem,
    Readout,
    Ref,
    SceneData,
    SceneObject,
    Seq,
    Text,
    Value,
)
from tutor.motion.theme import Composition, Theme

_SHOWN = ("drawn", "opacity")
_MESSAGE_MAX = 220
REFUSED_REGION = re.compile(r"^layout: region (\S+) holds ")
_MEASURED_KINDS = frozenset({"axes", "math", "graph", "queue"})
_SLOT_CHARS = 6


class CompositionFacts(BaseModel):
    entering: list[list[str]]
    focus: list[list[str]]
    counted: dict[str, list[str]]
    unread: list[str]


def _problem(severity: str, code: str, line: int, message: str) -> Problem:
    return Problem(
        severity=severity,
        code=code,
        line=line,
        column=1 if line else 0,
        message=cut(message, _MESSAGE_MAX),
    )


def _shown_props(scene_object: SceneObject) -> list[str]:
    return [
        p for p in (f"{scene_object.name}.{prop}" for prop in _SHOWN) if p in scene_object.props
    ]


def _visible(scene_object: SceneObject, snapshot: dict[str, DialValue]) -> bool:
    props = _shown_props(scene_object)
    return bool(props) and all(snapshot[prop] > 0 for prop in props)


def _named(value: CheckedValue | Value) -> set[str]:
    if isinstance(value, ExprValue):
        return names(value.tree)
    if isinstance(value, Ref):
        return {value.name} | ({value.index} if isinstance(value.index, str) else set())
    if isinstance(value, Seq):
        return set().union(*(_named(item) for item in value.items))
    if isinstance(value, LiveText):
        return {p.name for p in value.parts if isinstance(p, Readout) and p.owner is None}
    return set()


def _reads(scene: SceneData) -> dict[str, set[str]]:
    dials = {dial.name for dial in scene.dials if dial.owner is None}
    reads: dict[str, set[str]] = {}
    for scene_object in scene.objects:
        named = set().union(*(_named(value) for value in scene_object.settings.values()))
        reads[scene_object.name] = (named & dials).union(
            *(reads[name] for name in named if name in reads)
        )
    return reads


def _moved(scene: SceneData, shown: list[set[str]]) -> set[str]:
    dials = {dial.name for dial in scene.dials if dial.owner is None}
    reads: dict[str, set[str]] = {}
    for scene_object in scene.objects:
        values = [
            value
            for key, value in scene_object.settings.items()
            if (scene_object.kind, key) != ("label", "on")
        ]
        owners = {
            part.owner
            for value in values
            if isinstance(value, LiveText)
            for part in value.parts
            if isinstance(part, Readout) and part.owner is not None
        }
        named = owners.union(*(_named(value) for value in values))
        reads[scene_object.name] = (named & dials).union(
            *(reads[name] for name in named if name in reads)
        )
    return set().union(*(reads[name] for name in set().union(*shown[1:])))


def _label_sizes(scene_object: SceneObject, catalogue: Catalogue) -> list[int]:
    texts = [scene_object.settings.get("label")]
    if catalogue.blocks[scene_object.kind].attach in ("on", "of"):
        texts.append(scene_object.settings.get("value"))
    sizes = [len(text.text) for text in texts if isinstance(text, Text)]
    return sizes + [
        sum(_SLOT_CHARS if isinstance(part, Readout) else len(part) for part in text.parts)
        for text in texts
        if isinstance(text, LiveText)
    ]


def _accent(scene_object: SceneObject) -> bool:
    color = scene_object.settings.get("color")
    return isinstance(color, Ref) and color.name == "accent"


def _shown(scene: SceneData) -> list[set[str]]:
    return [{o.name for o in scene.objects if _visible(o, s)} for s in scene.snapshots]


def _facts(scene: SceneData, shown: list[set[str]]) -> CompositionFacts:
    entering, focus = [], []
    for n in range(1, len(scene.steps) + 1):
        after = scene.snapshots[n]
        objects = [o for o in scene.objects if o.name in shown[n]]
        entering.append([o.name for o in objects if o.major and o.name not in shown[n - 1]])
        focus.append(
            [o.name for o in objects if after.get(f"{o.name}.highlight", 0) > 0 or _accent(o)]
        )
    counted: dict[str, list[str]] = {}
    for scene_object in scene.objects:
        if _shown_props(scene_object):
            counted.setdefault(scene_object.region, []).append(scene_object.name)
    moved = _moved(scene, shown)
    unread = [dial.name for dial in scene.dials if dial.live and dial.name not in moved]
    return CompositionFacts(entering=entering, focus=focus, counted=counted, unread=unread)


def composition_facts(scene: SceneData, catalogue: Catalogue, theme: Theme) -> CompositionFacts:
    return _facts(scene, _shown(scene))


def _object_problems(
    scene: SceneData, catalogue: Catalogue, limits: Composition, counted: dict[str, list[str]]
) -> list[Problem]:
    problems = []
    for scene_object in scene.objects:
        name, line = scene_object.name, scene_object.line
        for size in _label_sizes(scene_object, catalogue):
            if size > limits.label_chars:
                severity = "error" if size > 2 * limits.label_chars else "warning"
                message = (
                    f"{name}'s text has {size} characters; keep a label to {limits.label_chars} "
                    "and say the rest aloud"
                )
                problems.append(_problem(severity, "label_long", line, message))
        members = counted.get(scene_object.region, [])
        if len(members) > limits.objects_per_region and members[limits.objects_per_region] == name:
            message = (
                f"{name} puts more than {limits.objects_per_region} objects in region "
                f"{scene_object.region}; move some to another region or a later scene"
            )
            problems.append(_problem("error", "crowded_region", line, message))
    return problems


def _step_problems(
    n: int,
    scene: SceneData,
    catalogue: Catalogue,
    limits: Composition,
    reads: dict[str, set[str]],
    shown: list[set[str]],
    facts: CompositionFacts,
) -> list[Problem]:
    problems = []
    plans = [plan for stage in scene.steps[n - 1].stages for plan in stage]
    line = plans[0].line
    before, after = scene.snapshots[n - 1], scene.snapshots[n]
    objects = [o for o in scene.objects if o.name in shown[n]]
    declared = {o.name for o in scene.objects}
    entering = facts.entering[n - 1]
    if len(entering) > limits.new_major_per_step:
        message = (
            f"step {n} brings in {', '.join(entering)}; bring in at most "
            f"{limits.new_major_per_step} major object a step and move the rest to a later step"
        )
        problems.append(_problem("error", "one_idea", line, message))
    focus = facts.focus[n - 1]
    if len(focus) > limits.accent_focus:
        message = (
            f"step {n} ends with {', '.join(focus)} all in focus; keep {limits.accent_focus} "
            "highlighted or accent object at a time"
        )
        problems.append(_problem("error", "accent_focus", line, message))
    seen = shown[n - 1] | shown[n]
    props = [prop for o in scene.objects if o.name in seen for prop in o.props]
    dials = [dial for name in seen for dial in reads[name]]
    if all(before[name] == after[name] for name in props + dials):
        if any(plan.flourish for plan in plans):
            message = f"step {n} only flourishes; pair the flourish with a change it points at"
            problems.append(_problem("warning", "flourish_only", line, message))
        else:
            message = f"step {n} changes nothing on the board; move something or drop the step"
            problems.append(_problem("error", "no_change", line, message))
    for o in objects:
        attach = catalogue.blocks[o.kind].attach
        if attach not in ("on", "of"):
            continue
        if attach == "on" and not isinstance(o.settings.get("value"), Text | LiveText):
            continue
        subject = o.settings.get(attach)
        if isinstance(subject, Ref) and subject.name in declared and subject.name not in shown[n]:
            message = (
                f"{o.name} is shown at the end of step {n} while {subject.name} is hidden; "
                f"hide {o.name} with it"
            )
            problems.append(_problem("warning", "subject_hidden", line, message))
    if len(plans) > limits.moves_per_step:
        message = (
            f"step {n} has {len(plans)} motions; keep a step to {limits.moves_per_step} "
            "and split the rest into another step"
        )
        problems.append(_problem("warning", "busy_step", line, message))
    return problems


def refused_problems(scene: SceneData, refusals: dict[int, str]) -> list[Problem]:
    shown = _shown(scene)
    problems = []
    for n, reason in refusals.items():
        parsed = REFUSED_REGION.match(reason)
        region = parsed.group(1) if parsed else None
        inside = [o for o in scene.objects if o.region == region and o.kind in _MEASURED_KINDS]
        if n == 0:
            code, line = "load_refused", 0
            head = f"the scene does not load: {reason}"
            named = [o for o in inside if o.name in shown[0]] or inside
            change = "change what it names so it holds at the dials' starting values"
            move = "shorten it or move it to another region"
        else:
            code = "step_refused"
            line = next(plan for stage in scene.steps[n - 1].stages for plan in stage).line
            head = f"step {n} does not play: {reason}"
            entered = [o for o in inside if o.name in shown[n] - shown[n - 1]]
            named = entered or [o for o in inside if o.name in shown[n]] or inside
            change = f"change what step {n} draws"
            move = "shorten it or move it to another region or a later step"
        if region is None or not named:
            problems.append(_problem("error", code, line, f"{head}; {change}"))
            continue
        listed = [f"{o.name} (line {o.line})" for o in named]
        if len(listed) == 1:
            names = f"{listed[0]} is"
        else:
            names = f"{', '.join(listed[:-1])} and {listed[-1]} are"
        message = f"{head}; {names} too small to read in region {region}; {move}"
        problems.append(_problem("error", code, line if n else named[0].line, message))
    return problems


def composition_problems(scene: SceneData, catalogue: Catalogue, theme: Theme) -> list[Problem]:
    limits = theme.composition
    reads = _reads(scene)
    shown = _shown(scene)
    facts = _facts(scene, shown)
    problems = _object_problems(scene, catalogue, limits, facts.counted)
    for n in range(1, len(scene.steps) + 1):
        problems += _step_problems(n, scene, catalogue, limits, reads, shown, facts)
    for name in facts.unread:
        message = (
            f"the live dial {name} moves nothing on screen; have a shown object read it, "
            "or drop live"
        )
        problems.append(_problem("error", "unused_live", 0, message))
    return problems


def _apart(a: Box, b: Box) -> float:
    dx = max(0.0, b.x - (a.x + a.w), a.x - (b.x + b.w))
    dy = max(0.0, b.y - (a.y + a.h), a.y - (b.y + b.h))
    return math.hypot(dx, dy)


def layout_composition_problems(
    scene: SceneData, ends: list[LayoutReport], theme: Theme
) -> list[Problem]:
    reach = theme.geometry.leader_distance
    objects = {scene_object.name: scene_object for scene_object in scene.objects}

    def line(name: str) -> int:
        return objects[name].line if name in objects else 0

    problems = []
    for end in ends:
        n = end.step
        for region in end.regions:
            if region.crowding > 1.0:
                message = (
                    f"region {region.name} is crowded to {region.crowding:.2f} at the end of "
                    f"step {n}; move something to another region or a later step"
                )
                problems.append(_problem("error", "crowded", 0, message))
        if end.smallest_text is not None and end.smallest_text < theme.stage.min_text:
            region = max(end.regions, key=lambda each: each.crowding)
            count = f"{region.count} object" + ("" if region.count == 1 else "s")
            message = (
                f"region {region.name} holds {count} at the end of step {n} and its text "
                f"shrinks to {end.smallest_text:g}, under the minimum {theme.stage.min_text:g}; "
                "move something to another region or a later scene"
            )
            problems.append(_problem("error", "text_too_small", 0, message))
        for label in end.labels:
            if label.moved > reach:
                message = (
                    f"{label.owner}'s label moved {label.moved:.0f} from its place at the end "
                    f"of step {n}, past {reach:g}; make room beside {label.owner}"
                )
                problems.append(_problem("warning", "label_far", line(label.owner), message))
        shown = {each.name: each.box for each in end.objects if each.visible}
        led = {label.owner for label in end.labels if label.leader}
        for name, at in shown.items():
            subject = objects[name].settings.get("of") if name in objects else None
            if not isinstance(subject, Ref) or subject.name not in shown or name in led:
                continue
            far = _apart(at, shown[subject.name])
            if far > reach:
                message = (
                    f"{name} sits {far:.0f} from {subject.name} at the end of step {n} with no "
                    f"leader, past {reach:g}; keep it beside what it points at"
                )
                problems.append(_problem("warning", "subject_moved", line(name), message))
    return problems
