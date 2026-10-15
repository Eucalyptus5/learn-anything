import contextlib
import itertools
import math

from tutor.motion.catalogue import CATALOGUE, cut
from tutor.motion.check import _sequence
from tutor.motion.expr import Budget, Env, EvalError, evaluate
from tutor.motion.report import AxesFrame, Box, LayoutReport, Point, Positions, _axes
from tutor.motion.schema import ExprValue, Problem, Ref, SceneData, SceneObject
from tutor.motion.theme import THEME, Theme

_MESSAGE_MAX = 300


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
            h = 1e-4 * max(1, abs(x))
            value = plot.settings["value"]
            rise = _number(value, env, theme, x + h) - _number(value, env, theme, x - h)
            slope = rise / (2 * h)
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
        (name, pair)
        for name, points in positions.curves.items()
        if name in shown
        for pair in itertools.pairwise(points)
    ]
    lines += [(name, pair) for name, pair in positions.segments.items() if name in shown]
    labels = [label for label in sample.labels if label.owner in shown]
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
            if gap < g.label_gap - g.tolerance:
                message = (
                    f"the labels of {owner} and {other.owner} are {gap:.1f} apart at {where}; "
                    f"they need {g.label_gap:g}"
                )
                problems.append(_problem("label_overlap", line(owner), message))
        a, t = label.box, g.tolerance
        inner = Box(x=a.x + t, y=a.y + t, w=max(0.0, a.w - 2 * t), h=max(0.0, a.h - 2 * t))
        crossed = dict.fromkeys(name for name, pair in lines if _crosses(*pair, inner))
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
        start, end = _leader(shown[label.owner].box, label.box)
        # A subject reaching into its label leaves a leader of no length, which draws nothing.
        if not label.leader or start == end:
            continue
        for other in labels:
            a, t = other.box, g.tolerance
            inner = Box(x=a.x + t, y=a.y + t, w=max(0.0, a.w - 2 * t), h=max(0.0, a.h - 2 * t))
            if _crosses(start, end, inner):
                message = (
                    f'the leader of {label.owner}\'s label "{label.text}" passes through '
                    f'{other.owner}\'s label "{other.text}" at {where}'
                )
                problems.append(_problem("leader_on_label", line(label.owner), message))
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
        if sample.positions is not None:
            problems += _sample_problems(scene, sample, sample.positions, theme, deep)
    return problems
