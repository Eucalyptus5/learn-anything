from collections.abc import Callable
from typing import Any

from tests.motion_fakes import CARDS, box, report
from tutor.motion.catalogue import CATALOGUE
from tutor.motion.check import compile_scene
from tutor.motion.geometry import geometry_problems
from tutor.motion.language import parse_script
from tutor.motion.report import AxesFrame, LabelReport, LayoutReport, Point, Positions
from tutor.motion.schema import SceneData, Script
from tutor.motion.theme import THEME

GEO = """ax = axes x -3..3 y 0..9
f = plot "x^2" on ax
p = point on f at 1.5 label "start"
t = tangent of f at p
step 1: draw ax; draw f
step 2: pop p; sweep t
"""

WALK = """ax = axes x -3..3 y 0..9
f = plot "x^2" on ax
xs = iterate from 2.6 next "x - 0.2 * x" count 8
k = dial 0 range 0..7 by 1
p = point on f at xs[k]
step 1: draw ax; draw f; pop p
step 2: walk k
"""

TIP = """ax = axes x -3..3 y 0..9
f = plot "x^2" on ax
p = point on f at 1.5 label "start"
t = tangent of f at p
tip = label "slope" on t
step 1: draw ax; draw f
step 2: pop p then draw t
step 3: write tip
"""

AXES = {"ax": AxesFrame(origin=(800, 700), scale=(100, 60))}
AX = ("axes", "stage", box(64, 64, 1472, 772))
F = ("plot", "stage", box(500, 160, 600, 540))
P = ("point", "stage", box(940, 555, 20, 20))
T = ("tangent", "stage", box(900, 475, 100, 180))


def at(x: float, y: float) -> Point:
    return (800 + 100 * x, 700 - 60 * y)


PLACE = at(1.5, 2.25)
TOUCH = (at(1, 0.75), at(2, 3.75))


def scene_of(text: str) -> SceneData:
    script = parse_script(text)
    assert isinstance(script, Script), script
    scene, problems = compile_scene(script, CARDS, THEME)
    assert scene is not None, problems
    return scene


def end(
    point: Point = PLACE,
    segment: tuple[Point, Point] = TOUCH,
    plot: Callable[[float], float] = lambda x: x * x,
    **extra: Any,
) -> LayoutReport:
    positions = Positions(
        axes=AXES,
        points={"p": point},
        segments={"t": segment},
        curves={"f": [at(x, plot(x)) for x in range(-2, 3)]},
    )
    shown = extra.pop("shown", {"ax": AX, "f": F, "p": P, "t": T})
    return report(2, shown, **({"positions": positions} | extra))


def codes(scene: SceneData, samples: list[LayoutReport]) -> list[str]:
    return [problem.code for problem in geometry_problems(scene, samples)]


def label(owner: str, text: str, at: Any, *, moved: float = 0, leader: bool = False) -> LabelReport:
    return LabelReport(
        owner=owner, text=text, size=30, box=at, side="right", moved=moved, leader=leader
    )


def test_a_scene_drawn_where_its_relations_say_passes() -> None:
    assert geometry_problems(scene_of(GEO), [end()]) == []


def test_a_point_off_its_curve_fails_naming_the_point_and_the_step() -> None:
    problems = geometry_problems(scene_of(GEO), [end(at(1.5, 2.35))])
    first = problems[0]
    assert first.code == "geometry"
    assert "p" in first.message and "step 2" in first.message
    assert first.severity == "error" and first.line == 3 and first.column == 0


def test_the_point_tolerance_is_a_bound_in_stage_units() -> None:
    x, y = PLACE
    tolerance = THEME.geometry.tolerance
    assert codes(scene_of(GEO), [end((x, y + tolerance - 0.1))]) == []
    assert codes(scene_of(GEO), [end((x, y + tolerance + 0.1))]) == ["geometry"]


def test_a_point_on_its_curve_at_the_wrong_place_fails() -> None:
    sample = end(at(1.8, 3.24), (at(1.3, 1.44), at(2.3, 5.04)))
    assert set(codes(scene_of(GEO), [sample])) == {"geometry"}


def test_a_point_mid_walk_is_judged_at_the_dials_the_runtime_reports() -> None:
    x = 2.6 + 0.5 * (2.08 - 2.6)

    def mid(point: Point) -> LayoutReport:
        positions = Positions(axes=AXES, points={"p": point}, segments={}, curves={})
        return report(
            2,
            {"ax": AX, "f": F, "p": P},
            dials={"k": 0.5},
            progress=0.5,
            settled=False,
            positions=positions,
        )

    scene = scene_of(WALK)
    assert codes(scene, [mid(at(x, x * x))]) == []
    assert codes(scene, [mid(at(2.6, 6.76))]) == ["geometry"]


def test_a_tangent_with_the_wrong_slope_or_off_its_point_fails() -> None:
    scene = scene_of(GEO)
    assert codes(scene, [end(segment=(at(1, 1.0), at(2, 3.5)))]) == ["geometry"]
    assert codes(scene, [end(segment=(at(1, 1.25), at(2, 4.25)))]) == ["geometry"]


def test_overlapping_labels_fail_at_a_settled_end_and_not_mid_motion() -> None:
    labels = [
        label("p", "start", box(965, 540, 80, 34)),
        label("t", "slope", box(1000, 550, 80, 34)),
    ]
    scene = scene_of(GEO)
    assert codes(scene, [end(labels=labels)]) == ["label_overlap"]
    assert "label_overlap" not in codes(scene, [end(labels=labels, settled=False, progress=0.5)])


def test_a_label_far_from_its_owner_needs_a_leader() -> None:
    far = box(1300, 200, 80, 34)
    scene = scene_of(GEO)
    assert codes(scene, [end(labels=[label("p", "start", far, moved=300)])]) == ["label_detached"]
    leader = label("p", "start", far, moved=300, leader=True)
    assert codes(scene, [end(labels=[leader])]) == []


def test_an_object_outside_its_region_fails() -> None:
    shown = {"ax": AX, "f": F, "p": ("point", "stage", box(1590, 555, 20, 20)), "t": T}
    assert codes(scene_of(GEO), [end(shown=shown)]) == ["outside_region"]


def test_a_curve_drawn_from_the_wrong_function_fails() -> None:
    assert codes(scene_of(GEO), [end(plot=lambda x: x * x + 1)]) == ["geometry"]


def test_hidden_objects_are_not_judged() -> None:
    sample = end(
        at(1.5, 5.0),
        (at(0, 0), at(1, 9)),
        shown={"ax": AX, "f": F},
        hidden={"p": P, "t": T},
    )
    assert codes(scene_of(GEO), [sample]) == []


def caption(owner: str, at: Any) -> LabelReport:
    return label(owner, "start", at, moved=300, leader=True)


def test_a_caption_past_its_owners_region_fails() -> None:
    scene = scene_of(GEO)
    problems = geometry_problems(scene, [end(labels=[caption("p", box(1530, 540, 80, 34))])])
    assert [problem.code for problem in problems] == ["outside_region"]
    assert "the label of p" in problems[0].message and "step 2" in problems[0].message
    assert codes(scene, [end(labels=[caption("p", box(1400, 540, 80, 34))])]) == []


def test_a_label_object_outside_its_region_is_reported_once() -> None:
    script = parse_script(TIP)
    assert isinstance(script, Script), script
    scene, problems = compile_scene(script, CATALOGUE.with_drafts(), THEME)
    assert scene is not None, problems
    far = box(1590, 400, 80, 34)
    shown = {"ax": AX, "f": F, "p": P, "t": T, "tip": ("label", "stage", far)}
    tip = label("t", "slope", far, moved=300, leader=True)
    sample = end(shown=shown, labels=[tip]).model_copy(update={"step": 3})
    assert codes(scene, [sample]) == ["outside_region"]


def test_labels_closer_than_the_label_gap_fail() -> None:
    scene = scene_of(GEO)
    p = caption("p", box(1100, 300, 80, 34))
    near = [p, caption("t", box(1186.4, 300, 80, 34))]
    clear = [p, caption("t", box(1186.6, 300, 80, 34))]
    assert codes(scene, [end(labels=near)]) == ["label_overlap"]
    assert codes(scene, [end(labels=clear)]) == []


def test_a_label_over_a_drawn_curve_fails() -> None:
    scene = scene_of(GEO)
    problems = geometry_problems(scene, [end(labels=[caption("p", box(900, 600, 80, 34))])])
    assert {problem.code for problem in problems} == {"label_on_curve"}
    assert all("the label of p" in problem.message for problem in problems)
    assert codes(scene, [end(labels=[caption("p", box(1100, 600, 80, 34))])]) == []


def test_only_shown_lines_count() -> None:
    scene = scene_of(GEO)
    labels = [caption("p", box(905, 630, 10, 10))]
    assert codes(scene, [end(labels=labels)]) == ["label_on_curve"]
    hidden = end(labels=labels, shown={"ax": AX, "f": F, "p": P}, hidden={"t": T})
    assert codes(scene, [hidden]) == []


def test_label_rules_wait_for_a_settled_sample() -> None:
    scene = scene_of(GEO)
    moving = {"settled": False, "progress": 0.5}
    past = end(labels=[caption("p", box(1530, 540, 80, 34))], **moving)
    over = end(labels=[caption("p", box(900, 600, 80, 34))], **moving)
    assert not {"outside_region", "label_on_curve"} & set(codes(scene, [past, over]))


def test_a_label_exactly_at_the_leader_distance_needs_no_leader() -> None:
    scene = scene_of(GEO)
    shown = {"ax": AX, "f": F, "p": ("point", "stage", box(500, 170.02, 16, 16)), "t": T}
    at_reach = label("p", "start", box(480, 95.38, 80, 26.64))
    past = label("p", "start", box(480, 92.38, 80, 26.64))

    assert geometry_problems(scene, [end(shown=shown, labels=[at_reach])]) == []
    assert codes(scene, [end(shown=shown, labels=[past])]) == ["label_detached"]


def test_a_leader_through_a_labels_text_fails_naming_both_labels() -> None:
    scene = scene_of(GEO)
    high = label("p", "start", box(900, 300, 80, 34), moved=300, leader=True)
    crossed = label("t", "slope", box(900, 400, 80, 34))
    beside = label("t", "slope", box(1000, 400, 80, 34))
    problems = geometry_problems(scene, [end(labels=[high, crossed])])
    assert [problem.code for problem in problems] == ["leader_on_label"]
    message = problems[0].message
    assert '"start"' in message and '"slope"' in message and "step 2" in message
    assert problems[0].severity == "error" and problems[0].line == 3
    assert codes(scene, [end(labels=[high, beside])]) == []
    assert codes(scene, [end(labels=[high, crossed], settled=False, progress=0.5)]) == []


def test_a_leader_of_no_length_crosses_nothing() -> None:
    scene = scene_of(GEO)
    inside = label("t", "slope", box(920, 480, 60, 30), moved=300, leader=True)
    assert "leader_on_label" not in codes(scene, [end(labels=[inside])])
