import contextlib
import itertools
import math
import re
from decimal import ROUND_HALF_UP, Decimal

from tutor.motion.catalogue import CATALOGUE, cut
from tutor.motion.check import _sequence
from tutor.motion.expr import Budget, Env, EvalError, evaluate
from tutor.motion.report import (
    AxesFrame,
    Box,
    LabelReport,
    LayoutReport,
    ObjectReport,
    Point,
    Positions,
    _axes,
)
from tutor.motion.schema import (
    DialValue,
    ExprValue,
    LiveText,
    Number,
    Problem,
    Ref,
    SceneData,
    SceneObject,
    Seq,
    Text,
)
from tutor.motion.theme import THEME, Theme
from tutor.said import STATED

_MESSAGE_MAX = 300
_CENT = Decimal("0.01")
# report.mjs rounds a dial to 3 decimals; the page renders a label from the unrounded value.
_ROUNDED = 0.0005
_COVERED = ("point", "tangent", "flow", "containers")
_NOT_PARTING = frozenset({"attached", "text"})
_ATTACH = {
    "point": "on",
    "body": "on",
    "tangent": "of",
    "plot": "on",
    "label": "on",
    "vector": "on",
    "brace": "between",
    "scatter": "on",
    "parametric_curve": "on",
    "contour_plot": "on",
    "vector_field": "on",
    "wave": "on",
    "area_under": "of",
    "projection": "of",
    "callout": "on",
    "box": "of",
}


def _problem(code: str, line: int, message: str) -> Problem:
    return Problem(
        severity="error", code=code, line=line, column=0, message=cut(message, _MESSAGE_MAX)
    )


def _env(scene: SceneData, sample: LayoutReport, theme: Theme) -> dict[str, float | list[float]]:
    env: dict[str, float | list[float]] = {}
    for name, value in (scene.snapshots[0] | sample.dials).items():
        if isinstance(value, float):
            env[name] = value
        elif all(isinstance(item, float) for item in value):
            env[name] = [float(item) for item in value]
    budget = Budget(theme.caps.work)
    for scene_object in scene.objects:
        if scene_object.kind == "iterate":
            with contextlib.suppress(EvalError):
                env[scene_object.name] = _sequence(scene_object, env, budget)
    return env


def _number(expr: ExprValue, env: Env, theme: Theme, x: float | None = None) -> float:
    scope = env if x is None else {**env, expr.params[0]: x}
    value = evaluate(expr.tree, scope, Budget(theme.caps.work))
    if isinstance(value, list):
        raise EvalError("type")
    return value


def _slope(value: ExprValue, env: Env, theme: Theme, x: float) -> float:
    h = 1e-4 * max(1, abs(x))
    return (_number(value, env, theme, x + h) - _number(value, env, theme, x - h)) / (2 * h)


def _stage(frame: AxesFrame, x: float, y: float) -> Point:
    (ox, oy), (sx, sy) = frame.origin, frame.scale
    return (ox + sx * x, oy - sy * y)


def _plot(
    scene_object: SceneObject, key: str, objects: dict[str, SceneObject]
) -> SceneObject | None:
    ref = scene_object.settings.get(key)
    if not isinstance(ref, Ref) or ref.name not in objects:
        return None
    plot = objects[ref.name]
    return (
        plot if plot.kind == "plot" and isinstance(plot.settings.get("value"), ExprValue) else None
    )


def _placed(
    point: SceneObject, objects: dict[str, SceneObject], env: Env, theme: Theme
) -> tuple[float, float] | None:
    plot = _plot(point, "on", objects)
    at = point.settings.get("at")
    on = point.settings.get("on")
    if (
        point.kind == "point"
        and isinstance(at, ExprValue)
        and isinstance(on, Ref)
        and on.name in objects
        and objects[on.name].kind == "axes"
    ):
        x, y = evaluate(at.tree, env, Budget(theme.caps.work))
        return x, y
    if plot is None or not isinstance(at, ExprValue):
        return None
    x = _number(at, env, theme)
    return x, _number(plot.settings["value"], env, theme, x)


def _gap(point: Point, start: Point, end: Point) -> float:
    (px, py), (ax, ay), (bx, by) = point, start, end
    length = math.hypot(bx - ax, by - ay)
    if length == 0:
        return math.hypot(px - ax, py - ay)
    return abs((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / length


def _relations(
    scene_object: SceneObject,
    objects: dict[str, SceneObject],
    positions: Positions,
    env: Env,
    theme: Theme,
    where: str,
) -> list[str]:
    g = theme.geometry
    name = scene_object.name
    frame = positions.axes.get(_axes(scene_object, objects) or "")
    if frame is None or 0 in frame.scale:
        return []
    found = []
    placed = _placed(scene_object, objects, env, theme)
    if placed is not None and name in positions.points:
        ex, ey = _stage(frame, *placed)
        px, py = positions.points[name]
        if max(abs(px - ex), abs(py - ey)) > g.tolerance:
            found.append(
                f"{name} is drawn at ({px:.1f}, {py:.1f}) at {where}, but its relations put it at "
                f"({ex:.1f}, {ey:.1f}), x {placed[0]:.3f}, y {placed[1]:.3f}"
            )
    plot, at = _plot(scene_object, "of", objects), scene_object.settings.get("at")
    if (
        plot is not None
        and isinstance(at, Ref)
        and at.name in objects
        and name in positions.segments
    ):
        touch = _placed(objects[at.name], objects, env, theme)
        if touch is not None:
            x = touch[0]
            start, end = positions.segments[name]
            gap = _gap(_stage(frame, *touch), start, end)
            if gap > g.tolerance:
                found.append(
                    f"{name} passes {gap:.1f} from where {at.name} belongs at {where}; "
                    f"the tolerance is {g.tolerance:g}"
                )
            slope = _slope(plot.settings["value"], env, theme, x)
            run = (end[0] - start[0]) * frame.scale[1]
            drawn = -(end[1] - start[1]) * frame.scale[0] / run if run else math.inf
            if abs(drawn - slope) > g.slope_tolerance * max(1, abs(slope)):
                found.append(
                    f"{name} is drawn with slope {drawn:.3f} at {where}, but {plot.name} has "
                    f"slope {slope:.3f} at x {x:.3f}"
                )
    if scene_object.kind == "plot" and name in positions.curves:
        value = scene_object.settings["value"]
        (ox, oy), (sx, sy) = frame.origin, frame.scale
        for cx, cy in positions.curves[name]:
            x = (cx - ox) / sx
            try:
                ey = oy - sy * _number(value, env, theme, x)
            except EvalError:
                continue
            if abs(cy - ey) > g.tolerance:
                found.append(
                    f"{name} is drawn through y {cy:.1f} at x {x:.3f} at {where}, but its value "
                    f"puts it at y {ey:.1f}"
                )
                break
    return found


# A body's centre stands half its size above its base, along the normal to the line or to the
# curve's stage-pixel tangent; its size is read off its drawn box, which a turned block widens by
# |cos| + |sin| and a ball's fine polygon fills.
def _resting(
    scene_object: SceneObject,
    objects: dict[str, SceneObject],
    positions: Positions,
    drawn: Box,
    env: Env,
    theme: Theme,
    where: str,
) -> list[str]:
    name, settings = scene_object.name, scene_object.settings
    host = objects[settings["on"].name]
    frame = positions.axes.get(settings["on"].name if host.kind != "plot" else _axes(host, objects))
    if frame is None or 0 in frame.scale or name not in positions.points:
        return []
    if host.kind == "axes":
        x, y = evaluate(settings["at"].tree, env, Budget(theme.caps.work))
        ex, ey = _stage(frame, x, y)
    else:
        x = _number(settings["at"], env, theme)
        curve = host.settings["value"] if host.kind == "plot" else None
        bx, by = _stage(frame, x, 0.0 if curve is None else _number(curve, env, theme, x))
        slope = 0.0 if curve is None else _slope(curve, env, theme, x)
        run, rise = frame.scale[0], -frame.scale[1] * slope
        length = math.hypot(run, rise)
        ux, uy = run / length, rise / length
        shape = settings.get("value")
        ball = isinstance(shape, Text) and shape.text == "ball"
        half = drawn.w / 2 if ball else drawn.w / (abs(ux) + abs(uy)) / 2
        ex, ey = bx + half * uy, by - half * ux
    px, py = positions.points[name]
    if max(abs(px - ex), abs(py - ey)) <= theme.geometry.tolerance:
        return []
    message = f"{name} is drawn at ({px:.1f}, {py:.1f}) at {where}, but resting on {host.name} "
    return [message + f"puts its centre at ({ex:.1f}, {ey:.1f}), x {x:.3f}"]


def _outside(inner: Box, outer: Box) -> float:
    return max(
        outer.x - inner.x,
        outer.y - inner.y,
        inner.x + inner.w - (outer.x + outer.w),
        inner.y + inner.h - (outer.y + outer.h),
    )


def _crosses(start: Point, end: Point, box: Box) -> bool:
    dx, dy = end[0] - start[0], end[1] - start[1]
    low, high = 0.0, 1.0
    for p, q in (
        (-dx, start[0] - box.x),
        (dx, box.x + box.w - start[0]),
        (-dy, start[1] - box.y),
        (dy, box.y + box.h - start[1]),
    ):
        if p == 0 and q < 0:
            return False
        if p < 0:
            low = max(low, q / p)
        if p > 0:
            high = min(high, q / p)
    if low > high:
        return False
    # A chord through a convex box's interior has its midpoint inside, so a segment that only
    # grazes an edge or a corner is told apart from one that passes through.
    t = (low + high) / 2
    x, y = start[0] + t * dx, start[1] + t * dy
    return box.x < x < box.x + box.w and box.y < y < box.y + box.h


def _nearest(point: Point, box: Box) -> Point:
    return (min(max(point[0], box.x), box.x + box.w), min(max(point[1], box.y), box.y + box.h))


def _leader(subject: Box, box: Box) -> tuple[Point, Point]:
    start = _nearest((box.x + box.w / 2, box.y + box.h / 2), subject)
    return start, _nearest(start, box)


def _apart(a: Box, b: Box) -> float:
    dx = max(0.0, b.x - (a.x + a.w), a.x - (b.x + b.w))
    dy = max(0.0, b.y - (a.y + a.h), a.y - (b.y + b.h))
    return math.hypot(dx, dy)


def _sample_problems(
    scene: SceneData, sample: LayoutReport, positions: Positions, theme: Theme, deep: set[str]
) -> list[Problem]:
    g = theme.geometry
    objects = {scene_object.name: scene_object for scene_object in scene.objects}
    where = f"step {sample.step}, progress {sample.progress:.2f}"
    shown = {each.name: each for each in sample.objects if each.visible}

    def line(name: str) -> int:
        owner = objects.get(name) or objects.get(name.partition(".")[0])
        return owner.line if owner is not None else 0

    problems = []
    env = _env(scene, sample, theme)
    for scene_object in scene.objects:
        if scene_object.name not in shown or scene_object.region in deep:
            continue
        try:
            if scene_object.kind == "body":
                drawn = shown[scene_object.name].box
                found = _resting(scene_object, objects, positions, drawn, env, theme, where)
            else:
                found = _relations(scene_object, objects, positions, env, theme, where)
        except EvalError as error:
            message = (
                f"where {scene_object.name} belongs could not be computed at {where} at the "
                f"reported dials ({error.kind})"
            )
            found = [message]
        problems += [_problem("geometry", scene_object.line, message) for message in found]
    regions = {region.name: region.box for region in sample.regions}
    for each in shown.values():
        if each.kind == "label":
            continue
        if each.region not in regions:
            message = f"{each.name} sits in region {each.region}, which {where} does not lay out"
            problems.append(_problem("outside_region", line(each.name), message))
            continue
        over = _outside(each.box, regions[each.region])
        if over > g.tolerance:
            message = (
                f"{each.name} reaches {over:.1f} past region {each.region} at {where}; "
                f"the tolerance is {g.tolerance:g}"
            )
            problems.append(_problem("outside_region", line(each.name), message))
    if not sample.settled:
        return problems
    lines = [
        (owner, pair)
        for name, points in positions.curves.items()
        if (owner := name.partition(".")[0]) in shown
        for pair in itertools.pairwise(points)
    ]
    lines += [
        (owner, pair)
        for name, pair in positions.segments.items()
        if (owner := name.partition(".")[0]) in shown
    ]
    labels = [label for label in sample.labels if label.owner in shown]
    hosts = {label.owner: _chain(objects, label.owner) for label in labels}

    # A live addition's label has no scene object to read its attachments from, so it is judged
    # as related; the page still keeps it a step from text it does not hang on.
    def related(a: str, b: str) -> bool:
        return a not in objects or b not in objects or a == b or b in hosts[a] or a in hosts[b]

    t = g.tolerance
    insets = [
        Box(x=a.x + t, y=a.y + t, w=max(0.0, a.w - 2 * t), h=max(0.0, a.h - 2 * t))
        for a in (label.box for label in labels)
    ]
    for i, label in enumerate(labels):
        owner = label.owner
        region = shown[owner].region
        if region not in regions:
            message = (
                f"the label of {owner} sits in region {region}, which {where} does not lay out"
            )
            problems.append(_problem("outside_region", line(owner), message))
        else:
            over = _outside(label.box, regions[region])
            if over > g.tolerance:
                message = (
                    f"the label of {owner} reaches {over:.1f} past region {region} at {where}; "
                    f"the tolerance is {g.tolerance:g}"
                )
                problems.append(_problem("outside_region", line(owner), message))
        for other in labels[i + 1 :]:
            a, b = label.box, other.box
            gap = max(b.x - (a.x + a.w), a.x - (b.x + b.w), b.y - (a.y + a.h), a.y - (b.y + b.h))
            stacked = a.x < b.x + b.w and b.x < a.x + a.w
            if not related(owner, other.owner):
                need = theme.spacing[2] * max(label.size, other.size) / theme.text["body"]
            elif stacked:
                need = max(g.label_gap, max(a.h, b.h) / 2)
            else:
                need = g.label_gap
            if gap < need - g.tolerance:
                message = (
                    f"the labels of {owner} and {other.owner} are {gap:.1f} apart at {where}; "
                    f"they need {need:g}"
                )
                problems.append(_problem("label_overlap", line(owner), message))
        crossed = dict.fromkeys(name for name, pair in lines if _crosses(*pair, insets[i]))
        for name in crossed:
            message = f"the label of {owner} sits on {name}'s line at {where}"
            problems.append(_problem("label_on_curve", line(owner), message))
        far = _apart(label.box, shown[label.owner].box)
        if far > g.leader_distance + g.tolerance and not label.leader:
            message = (
                f"{label.owner}'s label sits {far:.1f} from it at {where} without a leader; "
                f"past {g.leader_distance:g} a label needs one"
            )
            problems.append(_problem("label_detached", line(label.owner), message))
    for label in labels:
        if not label.leader:
            continue
        start, end = _leader(shown[label.owner].box, label.box)
        # A subject reaching into its label leaves a leader of no length, which draws nothing.
        if start == end:
            continue
        for other, inner in zip(labels, insets, strict=True):
            if _crosses(start, end, inner):
                message = (
                    f'the leader of {label.owner}\'s label "{label.text}" passes through '
                    f'{other.owner}\'s label "{other.text}" at {where}'
                )
                problems.append(_problem("leader_on_label", line(label.owner), message))
    for note in shown.values():
        name = note.name.partition(".")[0]
        if note.kind != "note" or name not in objects:
            continue
        on = objects[name].settings["on"]
        skipped = {name} | (_chain(objects, on.name) if isinstance(on, Ref) else set())
        others = [
            (each.name, each.box)
            for each in shown.values()
            if each.region == note.region
            and each.kind not in ("label", "callout")
            and ("." not in each.name or each.kind == "note")
            and each.name.partition(".")[0] not in skipped
        ]
        others += [
            (f'the label "{label.text}" of {label.owner}', label.box)
            for label in labels
            if shown[label.owner].region == note.region and label.owner not in skipped
        ]
        a = note.box
        inset = Box(x=a.x + t, y=a.y + t, w=max(0.0, a.w - 2 * t), h=max(0.0, a.h - 2 * t))
        for other, b in others:
            if not (
                inset.x < b.x + b.w
                and b.x < inset.x + inset.w
                and inset.y < b.y + b.h
                and b.y < inset.y + inset.h
            ):
                continue
            message = (
                f"{name}'s note sits on {other} at {where}; a note keeps clear of other objects "
                "and their captions"
            )
            problems.append(_problem("note_overlap", line(name), message))
    for each in scene.objects:
        if each.kind == "box" and each.name in shown:
            problems += _box_problems(each, shown, labels, t)
    return problems


def _overlapping(a: Box, b: Box, t: float) -> bool:
    return (
        a.x + t < b.x + b.w and b.x < a.x + a.w - t and a.y + t < b.y + b.h and b.y < a.y + a.h - t
    )


# A box may take in only what it names: its members, or the parts at names, with the target's
# other parts and every other laid object of its region outside its frame. Its caption sits on
# nothing of the region but its own members.
def _box_problems(
    scene_object: SceneObject,
    shown: dict[str, ObjectReport],
    labels: list[LabelReport],
    t: float,
) -> list[Problem]:
    name, frame = scene_object.name, shown[scene_object.name]
    members = [item.name for item in scene_object.settings["of"].items if isinstance(item, Ref)]
    at = scene_object.settings.get("at")
    parts = set()
    if isinstance(at, Seq):
        parts = {
            f"{members[0]}.{item.text if isinstance(item, Text) else item.name}"
            for item in at.items
        }
    near = [each for each in shown.values() if each.region == frame.region and each.name != name]
    problems = []
    for each in near:
        owner, dot, _ = each.name.partition(".")
        if dot:
            stray = bool(parts) and owner in members and each.name not in parts
        else:
            stray = owner not in members and each.kind not in (*_ATTACH, "flow")
        if stray and _overlapping(frame.box, each.box, t):
            message = f"{name} takes in {each.name}, which it does not name; "
            message += "name it too or use two boxes"
            problems.append(_problem("box_stray", scene_object.line, message))
    caption = shown.get(f"{name}.caption")
    if caption is None:
        return problems
    others = []
    for each in near:
        owner, dot, _ = each.name.partition(".")
        own = owner in members if dot else owner not in members
        if each.name == caption.name or each.kind in ("label", "callout"):
            continue
        if each.kind in ("note", "caption") or own:
            others.append((each.name, each.box))
    others += [
        (f'the label "{label.text}" of {label.owner}', label.box)
        for label in labels
        if shown[label.owner].region == frame.region
    ]
    for other, box in others:
        if _overlapping(caption.box, box, t):
            message = f"{name}'s caption sits on {other}; a caption keeps clear of other objects"
            problems.append(_problem("box_caption_overlap", scene_object.line, message))
    return problems


# Bars stand in named columns with no numeric axis, so a number line in their column is never
# theirs, and the eye still reads each bar as standing over the tick beneath it. The column a
# block lands in is the page's choice, so this reads the laid boxes rather than the script.
def _scale_under_bars(scene: SceneData, sample: LayoutReport, t: float) -> list[Problem]:
    def across(a: Box, b: Box) -> bool:
        return a.x + t < b.x + b.w and b.x < a.x + a.w - t

    def parts(each: ObjectReport) -> bool:
        card = CATALOGUE.blocks.get(each.kind)
        return "." not in each.name and (card is None or card.family not in _NOT_PARTING)

    lines = {each.name: each.line for each in scene.objects}
    shown = [each for each in sample.objects if each.visible]
    problems = []
    for scale in (each for each in shown if each.kind == "number_line"):
        for chart in (each for each in shown if each.kind == "bars"):
            floor = chart.box.y + chart.box.h - t
            between = [
                each
                for each in shown
                if parts(each)
                and each.name not in (chart.name, scale.name)
                and floor <= each.box.y
                and each.box.y + each.box.h <= scale.box.y + t
                and across(each.box, scale.box)
            ]
            if floor <= scale.box.y and across(chart.box, scale.box) and not between:
                message = (
                    f"{scale.name} stands under {chart.name} at step {sample.step}, so each bar "
                    "reads as standing over the tick beneath it; a number line is no axis of "
                    "bars. Place them side by side, with beside or in different regions"
                )
                problems.append(_problem("scale_under_bars", lines.get(scale.name, 0), message))
    return problems


def geometry_problems(
    scene: SceneData, samples: list[LayoutReport], theme: Theme = THEME
) -> list[Problem]:
    cards = CATALOGUE.blocks
    deep = {
        scene_object.region
        for scene_object in scene.objects
        if scene_object.kind in cards
        and any(setting.key == "z" for setting in cards[scene_object.kind].settings)
    }
    problems = []
    for sample in samples:
        problems += _scale_under_bars(scene, sample, theme.geometry.tolerance)
        if sample.positions is not None:
            problems += _sample_problems(scene, sample, sample.positions, theme, deep)
    return problems


# _printed and the capacities in _mark mirror printed() and readings() in labels.mjs; change both.
def _printed(value: DialValue | None) -> str:
    if not isinstance(value, float):
        return "?"
    exact = (
        repr(value) if abs(value) >= 1e21 else str(Decimal(value).quantize(_CENT, ROUND_HALF_UP))
    )
    text = exact.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _mark(scene: SceneData, sample: LayoutReport, owner: str, text: str) -> SceneObject | None:
    blocks = [
        (scene_object, scene_object.settings.get("value"))
        for scene_object in scene.objects
        if scene_object.kind == "label"
        and isinstance(ref := scene_object.settings.get("on"), Ref)
        and ref.name == owner
    ]
    exact = [block for block, value in blocks if isinstance(value, Text) and value.text == text]
    if exact:
        return exact[-1]
    capacities = {
        f"{scene_object.name}.capacity": capacity.value if isinstance(capacity, Number) else None
        for scene_object in scene.objects
        if scene_object.kind == "containers"
        and (capacity := scene_object.settings.get("capacity")) is not None
    }
    for block, value in blocks:
        if not isinstance(value, LiveText):
            continue
        pattern = ""
        for part in value.parts:
            if isinstance(part, str):
                pattern += re.escape(part)
                continue
            dial = part.name if part.owner is None else f"{part.owner}.{part.name}"
            reported = sample.dials.get(dial)
            if dial in capacities or not isinstance(reported, float):
                shown = [_printed(capacities.get(dial, reported))]
            else:
                shown = [_printed(reported + step) for step in (-_ROUNDED, 0.0, _ROUNDED)]
            pattern += f"(?:{'|'.join(map(re.escape, shown))})"
        if re.fullmatch(pattern, text):
            return block
    return None


def _chain(objects: dict[str, SceneObject], name: str) -> set[str]:
    through = set()
    scene_object = objects.get(name)
    while scene_object is not None and scene_object.kind in _ATTACH:
        ref = scene_object.settings.get(_ATTACH[scene_object.kind])
        if isinstance(ref, Seq):
            ref = ref.items[0]
        if not isinstance(ref, Ref):
            break
        through.add(ref.name)
        scene_object = objects.get(ref.name)
    return through


def _labels_on_blocks(
    scene: SceneData, sample: LayoutReport, theme: Theme
) -> list[tuple[str, str | None, Problem]]:
    if not sample.settled:
        return []
    objects = {scene_object.name: scene_object for scene_object in scene.objects}
    positions = sample.positions
    # A contour plot's curves are named <name>.<n>, one a level, and each marks its plot as lined.
    lined: set[str] = set()
    if positions is not None:
        lined = {name.partition(".")[0] for name in positions.curves} | set(positions.segments)
    shown = {each.name: each for each in sample.objects if each.visible}
    # A vector field's box is its axes'; its arrows are its lines.
    unread = lined | {
        name for name, each in objects.items() if each.kind in ("label", "vector_field")
    }
    blocks = [
        (block, each.box)
        for each in shown.values()
        if each.kind != "label" and (block := each.name.partition(".")[0]) not in unread
    ]
    t = theme.geometry.tolerance
    found = []
    for label in sample.labels:
        owner = shown.get(label.owner)
        if owner is None:
            continue
        a = label.box
        inset = Box(x=a.x + t, y=a.y + t, w=max(0.0, a.w - 2 * t), h=max(0.0, a.h - 2 * t))
        mark = _mark(scene, sample, label.owner, label.text)
        declared = mark or objects.get(label.owner)
        line = declared.line if declared is not None else 0
        skipped = {label.owner} | _chain(objects, label.owner)
        for block, b in blocks:
            apart = (
                inset.x >= b.x + b.w
                or b.x >= inset.x + inset.w
                or inset.y >= b.y + b.h
                or b.y >= inset.y + inset.h
            )
            if apart or block in skipped:
                continue
            skipped.add(block)
            message = (
                f'the label "{label.text}" of {label.owner} sits on {block} at step '
                f"{sample.step}, progress {sample.progress:.2f}"
            )
            problem = _problem("label_on_block", line, message)
            found.append((owner.region, None if mark is None else mark.name, problem))
    return found


def label_block_problems(
    scene: SceneData, samples: list[LayoutReport], theme: Theme = THEME
) -> list[Problem]:
    return [
        problem for sample in samples for *_, problem in _labels_on_blocks(scene, sample, theme)
    ]


def _shown(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _amount(value: object, env: Env, theme: Theme) -> float | None:
    if isinstance(value, Number):
        return value.value
    if isinstance(value, ExprValue):
        return _number(value, env, theme)
    if isinstance(value, Ref) and value.index is None:
        found = env.get(value.name)
        return found if isinstance(found, float) else None
    return None


def _values(
    scene_object: SceneObject, objects: dict[str, SceneObject], env: Env, theme: Theme
) -> tuple[list[float], str] | None:
    settings = scene_object.settings
    if scene_object.kind == "point":
        placed = _placed(scene_object, objects, env, theme)
        if placed is None:
            return None
        x, y = placed
        return [x, y], f"x {_shown(x)}, y {_shown(y)}"
    if scene_object.kind == "tangent":
        plot, at = _plot(scene_object, "of", objects), settings.get("at")
        if plot is None or not isinstance(at, Ref) or at.name not in objects:
            return None
        placed = _placed(objects[at.name], objects, env, theme)
        if placed is None:
            return None
        x, y = placed
        slope = _slope(plot.settings["value"], env, theme, x)
        return [slope, x, y], f"slope {_shown(slope)} at x {_shown(x)}, y {_shown(y)}"
    if scene_object.kind == "flow":
        rate = _amount(settings.get("rate"), env, theme)
        return None if rate is None else ([rate], f"rate {_shown(rate)}")
    level = _amount(settings.get("level"), env, theme)
    capacity = _amount(settings.get("capacity"), env, theme)
    if level is None or capacity is None:
        return None
    return [level, capacity], f"level {_shown(level)}, capacity {_shown(capacity)}"


def _stale(text: str, values: list[float]) -> str | None:
    for match in STATED.finditer(text):
        written = match.group()
        number = float(written.replace("\u2212", "-"))
        places = len(written.partition(".")[2])
        slack = 0.5 * 10 ** -max(places, 2) + 1e-9
        if not any(abs(number - value) <= slack for value in values):
            return written
    return None


def label_value_problems(
    scene: SceneData, ends: list[LayoutReport], theme: Theme = THEME
) -> list[Problem]:
    objects = {scene_object.name: scene_object for scene_object in scene.objects}
    free = [dial.name for dial in scene.dials if dial.owner is None]
    problems = []
    for end in ends:
        env = _env(scene, end, theme)
        dials = {name: env[name] for name in free if isinstance(env.get(name), float)}
        read = ", ".join(f"{name} {_shown(value)}" for name, value in dials.items()) or "none"
        shown = {each.name for each in end.objects if each.visible}
        for label in end.labels:
            owner = objects.get(label.owner)
            if owner is None or owner.kind not in _COVERED or owner.name not in shown:
                continue
            try:
                found = _values(owner, objects, env, theme)
            except EvalError:
                continue
            if found is None:
                continue
            values, said = found
            written = _stale(label.text, values + list(dials.values()))
            if written is None:
                continue
            message = (
                f'step {end.step}: the label "{label.text}" on {owner.name} states {written}, '
                f"but {owner.name} shows {said} and the dials read {read}; write the value it "
                "shows at this step, or remove the label before it"
            )
            mark = _mark(scene, end, owner.name, label.text)
            line = owner.line if mark is None else mark.line
            problems.append(_problem("label_value", line, message))
    return problems
