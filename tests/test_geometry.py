import math
from collections.abc import Callable
from typing import Any

from tests.motion_fakes import CARDS, box, report
from tests.test_catalogue_growth import DRAFTS
from tutor.motion.catalogue import CATALOGUE, Catalogue
from tutor.motion.check import compile_scene
from tutor.motion.geometry import (
    _labels_on_blocks,
    geometry_problems,
    label_block_problems,
    label_value_problems,
)
from tutor.motion.language import parse_script
from tutor.motion.report import AxesFrame, Box, LabelReport, LayoutReport, Point, Positions
from tutor.motion.schema import LiveText, SceneData, Script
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


def scene_of(text: str, catalogue: Catalogue = CARDS) -> SceneData:
    script = parse_script(text)
    assert isinstance(script, Script), script
    scene, problems = compile_scene(script, catalogue, THEME)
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


STACK = """c = bars items [(stock, 80)]
n = prose "many pass in the rain"
t = table items [("a", "b"), (1, 2)]
s = number_line x 0..4
step 1: draw c
step 2: write n
step 3: draw t
step 4: draw s
"""
BARS = ("bars", "stage", box(400, 100, 800, 300))
SCALE = ("number_line", "stage", box(420, 500, 760, 60))


def test_a_number_line_under_bars_in_one_column_fails_naming_both() -> None:
    [problem] = geometry_problems(scene_of(STACK, CATALOGUE), [report(4, {"c": BARS, "s": SCALE})])
    assert problem.code == "scale_under_bars"
    assert "s stands under c at step 4" in problem.message
    assert "side by side" in problem.message


def test_words_between_bars_and_a_number_line_part_nothing() -> None:
    words = ("prose", "stage", box(500, 410, 600, 60))
    shown = {"c": BARS, "n": words, "s": SCALE}
    assert codes(scene_of(STACK, CATALOGUE), [report(4, shown)]) == ["scale_under_bars"]


def test_a_block_between_bars_and_a_number_line_parts_them() -> None:
    table = ("table", "stage", box(500, 410, 600, 80))
    shown = {"c": BARS, "t": table, "s": SCALE}
    assert codes(scene_of(STACK, CATALOGUE), [report(4, shown)]) == []


def test_a_number_line_beside_bars_or_above_them_passes() -> None:
    beside = ("number_line", "stage", box(1300, 200, 300, 60))
    above = ("number_line", "stage", box(420, 10, 760, 60))
    assert codes(scene_of(STACK, CATALOGUE), [report(4, {"c": BARS, "s": beside})]) == []
    assert codes(scene_of(STACK, CATALOGUE), [report(4, {"c": BARS, "s": above})]) == []


def test_a_number_line_not_yet_drawn_under_bars_passes() -> None:
    sample = report(1, {"c": BARS}, hidden={"s": SCALE})
    assert codes(scene_of(STACK, CATALOGUE), [sample]) == []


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


def test_a_point_on_axes_is_judged_at_its_pair() -> None:
    scene = scene_of(
        'ax = axes x -3..3 y 0..9\np = point on ax at "(1.5, 4)"\nstep 1: draw ax; pop p',
        CATALOGUE,
    )

    def sample(point: Point) -> LayoutReport:
        positions = Positions(axes=AXES, points={"p": point}, segments={}, curves={})
        return report(1, {"ax": AX, "p": P}, positions=positions)

    assert codes(scene, [sample(at(1.5, 4))]) == []
    assert codes(scene, [sample(at(1.5, 4.1))]) == ["geometry"]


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
    near = [p, caption("ax", box(1186.4, 300, 80, 34))]
    clear = [p, caption("ax", box(1186.6, 300, 80, 34))]
    assert codes(scene, [end(labels=near)]) == ["label_overlap"]
    assert codes(scene, [end(labels=clear)]) == []


def test_stacked_labels_need_half_a_line_apart() -> None:
    scene = scene_of(GEO)
    gap = THEME.geometry.label_gap
    p = caption("p", box(1100, 300, 80, 34))
    near = [p, caption("ax", box(1130, 334 + gap, 80, 40))]
    problems = geometry_problems(scene, [end(labels=near)])
    assert [problem.code for problem in problems] == ["label_overlap"]
    assert problems[0].message.endswith(
        f"are {gap:.1f} apart at step 2, progress 1.00; they need 20"
    )
    assert codes(scene, [end(labels=[p, caption("ax", box(1130, 354, 80, 40))])]) == []
    assert codes(scene, [end(labels=[p, caption("ax", box(1100, 240, 80, 40))])]) == []
    beside = [p, caption("ax", box(1180 + gap, 310, 80, 40))]
    assert codes(scene, [end(labels=beside)]) == []


OBSERVED = """nl = number_line x 0..16 label "observations"
ax = axes x 0..8 y -25..2 below nl
f = plot "x" on ax label "log-likelihood"
step 1: draw nl; draw ax; draw f
"""


def test_unrelated_labels_closer_than_a_step_are_a_problem() -> None:
    scene = scene_of(OBSERVED, CATALOGUE)
    shown = {
        "nl": ("number_line", "stage", box(400, 200, 600, 60)),
        "ax": ("axes", "stage", box(400, 290, 600, 400)),
        "f": ("plot", "stage", box(400, 290, 600, 400)),
    }
    positions = Positions(axes={}, points={}, segments={}, curves={})

    def sample(*labels: LabelReport) -> LayoutReport:
        return report(1, shown, positions=positions, labels=list(labels))

    observations = label("nl", "observations", box(550, 300, 300, 34))
    likelihood = label("f", "log-likelihood", box(550, 355, 300, 34))
    problems = geometry_problems(scene, [sample(observations, likelihood)])
    assert [problem.code for problem in problems] == ["label_overlap"]
    assert problems[0].message.endswith("are 21.0 apart at step 1, progress 1.00; they need 24")
    own = label("f", "maximum", box(550, 300, 300, 34))
    assert geometry_problems(scene, [sample(own, likelihood)]) == []
    hosting = label("ax", "mu", box(550, 300, 300, 34))
    assert geometry_problems(scene, [sample(hosting, likelihood)]) == []
    shown["room_probe"] = ("point", "stage", box(690, 400, 20, 20))
    probe = label("room_probe", "x = 4", box(550, 355, 300, 34))
    assert geometry_problems(scene, [sample(observations, probe)]) == []
    zoomed = [each.model_copy(update={"size": 60}) for each in (observations, likelihood)]
    problems = geometry_problems(scene, [sample(*zoomed)])
    assert problems[0].message.endswith("they need 48")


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


CALLED = """board full
nl = number_line x 0..14 label "wait minutes"
tail = callout "tail missed" on nl x 9..14 side below
step 1: draw nl; draw tail
"""


def test_a_label_over_a_callouts_arrow_fails_while_the_callout_shows() -> None:
    scene = scene_of(CALLED, DRAFTS)
    line = ("number_line", "stage", box(100, 400, 1400, 40))
    note = ("callout", "stage", box(1000, 420, 300, 200))
    positions = Positions(
        axes={"nl": AxesFrame(origin=(100, 420), scale=(100, 1))},
        points={},
        segments={"tail.arrow": ((1100, 560), (1100, 425))},
        curves={},
    )
    crossing = [caption("nl", box(1080, 470, 40, 30))]
    shown = report(1, {"nl": line, "tail": note}, labels=crossing, positions=positions)
    problems = geometry_problems(scene, [shown])
    assert [problem.message for problem in problems] == [
        "the label of nl sits on tail's line at step 1, progress 1.00"
    ]
    hidden = report(1, {"nl": line}, labels=crossing, positions=positions, hidden={"tail": note})
    assert codes(scene, [hidden]) == []


HASHED = """board full
db = prose "DB 0 holds mykey"
buckets = array items [0, 1, 2, 3, 4, 5, 6, 7] label "buckets" below db
hash = callout "hash(mykey) = 5" on buckets at "5" side above
val = prose "value hello" below buckets
step 1: write db; draw buckets
step 2: draw hash; write val
"""
DB = ("prose", "stage", box(600, 200, 400, 60))
CELLS = ("array", "stage", box(400, 400, 800, 100))
CELL_5 = ("cell", "stage", box(900, 400, 100, 100))
VAL = ("prose", "stage", box(600, 600, 300, 60))


def noted(note: Box, labels: list[LabelReport] | None = None) -> LayoutReport:
    top = min(400, note.y)
    shown = {
        "db": DB,
        "buckets": CELLS,
        "buckets.5": CELL_5,
        "hash": ("callout", "stage", box(note.x, top, note.w, max(400, note.y + note.h) - top)),
        "hash.note": ("note", "stage", note),
        "val": VAL,
    }
    segments = {"hash.arrow": ((note.x + note.w / 2, note.y + note.h), (950, 400))}
    positions = Positions(axes={}, points={}, segments=segments, curves={})
    return report(2, shown, labels=labels, positions=positions)


def test_a_callout_note_on_another_object_is_refused() -> None:
    scene = scene_of(HASHED, DRAFTS)
    clear = box(860, 300, 180, 50)
    assert codes(scene, [noted(clear)]) == []
    [problem] = geometry_problems(scene, [noted(box(860, 230, 180, 50))])
    assert (problem.code, problem.severity, problem.line) == ("note_overlap", "error", 4)
    assert problem.message == (
        "hash's note sits on db at step 2, progress 1.00; a note keeps clear of other objects "
        "and their captions"
    )
    [problem] = geometry_problems(scene, [noted(box(860, 420, 180, 50))])
    assert problem.message.startswith("hash's note sits on buckets at step 2")
    named = label("buckets", "buckets", box(900, 290, 120, 30))
    found = geometry_problems(scene, [noted(clear, [named])])
    [problem] = [each for each in found if each.code == "note_overlap"]
    assert problem.message.startswith('hash\'s note sits on the label "buckets" of buckets at')
    touching = box(860, 260 - 1e-3, 180, 50)
    assert codes(scene, [noted(touching)]) == []
    moving = noted(box(860, 230, 180, 50)).model_copy(update={"settled": False, "progress": 0.5})
    assert codes(scene, [moving]) == []


def test_a_callout_note_on_an_earlier_note_is_refused() -> None:
    text = HASHED.replace(
        "step 1:", 'more = callout "next" on buckets at "6" side above\nstep 1:'
    ).replace("draw hash;", "draw hash; draw more;")
    scene = scene_of(text, DRAFTS)
    sample = noted(box(860, 300, 180, 50))
    shown = {each.name: (each.kind, each.region, each.box) for each in sample.objects}
    later = box(960, 320, 120, 50)
    shown |= {"more": ("callout", "stage", later), "more.note": ("note", "stage", later)}
    found = geometry_problems(scene, [report(2, shown, positions=sample.positions)])
    messages = [problem.message for problem in found if problem.code == "note_overlap"]
    assert any(each.startswith("more's note sits on hash.note at step 2") for each in messages)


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


MOVED = """board side
ax = axes x -3..3 y 0..9 in stage
f = plot "x^2" on ax
lr = dial 0.1 range 0.05..0.5
xs = iterate from 2 next "x - lr*2*x" count 2
k = dial 0 range 0..1 by 1
p = point on f at xs[k]
t = tangent of f at p
s0 = label "x = 2, f(x) = 4" on p
step 1: draw ax; draw f; pop p then write s0; draw t
step 2: walk k
"""
S0 = "x = 2, f(x) = 4"
ASK = "write the value it shows at this step, or remove the label before it"
STALE = (
    f'step 2: the label "{S0}" on p states 2, but p shows x 1.6, y 2.56 and the dials read '
    f"lr 0.1, k 1; {ASK}"
)
MOVED_SHOWN = {
    "ax": ("axes", "stage", box(64, 64, 976, 772)),
    "f": ("plot", "stage", box(100, 200, 600, 500)),
    "p": ("point", "stage", box(300, 300, 20, 20)),
    "t": ("tangent", "stage", box(150, 400, 100, 100)),
}
NEAR = {"p": box(330, 300, 200, 30), "t": box(150, 520, 200, 30)}


def said(owner: str, text: str) -> LabelReport:
    return label(owner, text, NEAR.get(owner, box(100, 100, 200, 30)))


def moved_end(n: int, *labels: LabelReport) -> LayoutReport:
    x = (2.0, 1.6)[n - 1]
    y, slope = x * x, 2 * x
    positions = Positions(
        axes=AXES,
        points={"p": at(x, y)},
        segments={"t": (at(x - 1, y - slope), at(x + 1, y + slope))},
        curves={"f": [at(c, c * c) for c in range(-2, 3)]},
    )
    dials = {"lr": 0.1, "k": float(n - 1)}
    return report(
        n, MOVED_SHOWN, board="side", dials=dials, labels=list(labels), positions=positions
    )


def test_a_label_left_behind_by_its_moving_point_fails() -> None:
    scene = scene_of(MOVED, CATALOGUE)
    ends = [moved_end(1, said("p", S0)), moved_end(2, said("p", S0))]

    [problem] = label_value_problems(scene, ends)

    assert (problem.code, problem.severity, problem.line) == ("label_value", "error", 9)
    assert problem.message == STALE


def test_a_tangent_label_states_its_slope_or_a_dial() -> None:
    scene = scene_of(MOVED, CATALOGUE)

    [problem] = label_value_problems(scene, [moved_end(2, said("t", "slope 4"))])

    assert (problem.code, problem.line) == ("label_value", 8)
    assert problem.message == (
        'step 2: the label "slope 4" on t states 4, but t shows slope 3.2 at x 1.6, y 2.56 and '
        f"the dials read lr 0.1, k 1; {ASK}"
    )
    for text in ("slope 3.2", "learning rate 0.1"):
        assert label_value_problems(scene, [moved_end(2, said("t", text))]) == []


def test_a_label_that_agrees_at_every_end_passes() -> None:
    scene = scene_of(MOVED, CATALOGUE)
    ends = [moved_end(1, said("p", S0)), moved_end(2, said("p", "x = 1.6, f(x) = 2.56"))]

    assert label_value_problems(scene, ends) == []


def test_a_rendered_live_label_is_judged_as_shown() -> None:
    scene = scene_of(MOVED.replace(f'"{S0}"', '"x = {x}, f(x) = {y}"'), CATALOGUE)
    [s0] = [each for each in scene.objects if each.name == "s0"]
    assert isinstance(s0.settings["value"], LiveText)
    ends = [moved_end(1, said("p", S0)), moved_end(2, said("p", "x = 1.6, f(x) = 2.56"))]

    assert label_value_problems(scene, ends) == []


def test_digits_in_names_powers_and_coefficients_state_nothing() -> None:
    scene = scene_of(MOVED, CATALOGUE)
    texts = ("x_1 here", "x^2 curve", "x_{1}", "2x slope", "x0")

    for text in texts:
        assert label_value_problems(scene, [moved_end(2, said("p", text))]) == [], text


AT_128 = """ax = axes x -3..3 y 0..9 in stage
f = plot "x^2" on ax
p = point on f at 1.28
step 1: draw ax; draw f
step 2: pop p
"""


def test_a_value_agrees_to_two_decimals_or_its_own() -> None:
    scene = scene_of(AT_128, CATALOGUE)
    shown = {name: MOVED_SHOWN[name] for name in ("ax", "f", "p")}

    def judged(text: str) -> list[str]:
        ends = [report(2, shown, dials={}, labels=[said("p", text)])]
        return [problem.message for problem in label_value_problems(scene, ends)]

    assert judged("x = 1.28") == []
    assert judged("x = 1.280") == []
    assert judged("x = 1.3") == [
        (
            'step 2: the label "x = 1.3" on p states 1.3, but p shows x 1.28, y 1.64 and the '
            f"dials read none; {ASK}"
        )
    ]
    [stale] = judged("x = -1.28")
    assert "on p states -1.28, but" in stale


JAR = """jar = containers capacity 100 level 40
r = dial 6 range 0..10
fill = flow into jar rate r label "6 per hour"
j = label "40 of 100" on jar
step 1: draw jar then draw fill
step 2: write j; turn r to 8
"""
JAR_SHOWN = {
    "jar": ("containers", "stage", box(200, 300, 200, 300)),
    "fill": ("flow", "stage", box(400, 300, 100, 40)),
}


def test_a_flow_and_a_container_state_their_rates_and_levels() -> None:
    scene = scene_of(JAR, CATALOGUE)
    rate = label("fill", "6 per hour", box(400, 250, 120, 30))
    level = label("jar", "40 of 100", box(200, 620, 120, 30))
    first = report(1, JAR_SHOWN, dials={"r": 6.0}, labels=[rate])
    second = report(2, JAR_SHOWN, dials={"r": 8.0}, labels=[rate, level])

    assert label_value_problems(scene, [first]) == []
    [problem] = label_value_problems(scene, [second])
    assert (problem.code, problem.line) == ("label_value", 3)
    assert problem.message == (
        'step 2: the label "6 per hour" on fill states 6, but fill shows rate 8 and the dials '
        f"read r 8; {ASK}"
    )


def test_plot_and_axes_labels_are_not_read() -> None:
    scene = scene_of(MOVED, CATALOGUE)
    named = moved_end(2, said("f", "f(x) = exp(x) - 10"), said("ax", "x from -3 to 3"))

    assert label_value_problems(scene, [named]) == []


STACKED = r"""board compare
g = graph nodes [A, B, C, D] edges [(A, B), (A, C), (B, D), (C, D)] in left
q = queue items [A] in right
v = queue items [A] label "visited" below q
ord = math "\text{visit order}" below v
skip = label "skip" on g
step 1: draw g
step 2: draw q
step 3: draw v
step 4: write ord
step 5: write skip; visit g, A"""
G_BOX = box(100, 100, 600, 500)
Q_BOX = box(900, 100, 400, 60)
STACKED_SHOWN = {
    "g": ("graph", "left", G_BOX),
    "q": ("queue", "right", Q_BOX),
    "v": ("queue", "right", box(900, 300, 400, 60)),
    "ord": ("math", "right", box(900, 392, 300, 50)),
    "skip": ("label", "left", G_BOX),
}
TITLE = box(360, 110, 80, 30)
NO_LINES = Positions(axes={}, points={}, segments={}, curves={})
ON_ORD = 'the label "visited" of v sits on ord at step 5, progress 1.00'


def stacked_end(
    n: int = 5,
    overlap: float = 6,
    skip: Box = TITLE,
    *,
    shown: dict[str, Any] = STACKED_SHOWN,
    **extra: Any,
) -> LayoutReport:
    labels = [label("v", "visited", box(1000, 362 + overlap, 120, 30))] if "v" in shown else []
    labels += [label("g", "skip", skip)] if "skip" in shown else []
    fields = {"board": "compare", "labels": labels, "positions": NO_LINES} | extra
    return report(n, shown, **fields)


def test_a_label_on_another_blocks_box_fails() -> None:
    scene = scene_of(STACKED, CATALOGUE)
    [problem] = label_block_problems(scene, [stacked_end()])
    assert (problem.code, problem.severity, problem.line) == ("label_on_block", "error", 4)
    assert problem.message == ON_ORD


def test_a_label_over_its_own_blocks_part_passes() -> None:
    scene = scene_of(STACKED, CATALOGUE)
    shown = STACKED_SHOWN | {"g.A": ("node", "left", box(434, 110, 40, 30))}
    assert label_block_problems(scene, [stacked_end(overlap=1, shown=shown)]) == []


def test_a_block_and_its_part_give_one_problem_named_by_the_block() -> None:
    scene = scene_of(STACKED, CATALOGUE)
    shown = STACKED_SHOWN | {"q.A": ("item", "right", box(1000, 100, 60, 60))}
    [problem] = label_block_problems(scene, [stacked_end(overlap=-230, shown=shown)])
    assert problem.message == 'the label "visited" of v sits on q at step 5, progress 1.00'


def test_touching_within_tolerance_passes() -> None:
    scene = scene_of(STACKED, CATALOGUE)
    assert label_block_problems(scene, [stacked_end(overlap=1)]) == []


def test_a_labels_own_chain_and_lines_are_not_read() -> None:
    over = [label("p", "start", box(960, 500, 60, 30)), label("t", "slope", box(600, 300, 60, 30))]
    assert label_block_problems(scene_of(GEO), [end(labels=over)]) == []


def test_a_vector_label_inside_its_axes_is_not_read() -> None:
    text = 'ax = axes x -3..3 y 0..9\nv = vector on ax to (2, 6) label "v"\nstep 1: draw ax; draw v'
    positions = Positions(axes=AXES, points={}, segments={"v": (at(0, 0), at(2, 6))}, curves={})
    shown = {"ax": AX, "v": ("vector", "stage", box(800, 340, 200, 360))}
    beside = [label("v", "v", box(1010, 325, 30, 30))]
    sample = report(1, shown, labels=beside, positions=positions)
    assert label_block_problems(scene_of(text, DRAFTS), [sample]) == []


def test_a_contour_plots_level_lines_are_its_lines_and_leave_its_box_unread() -> None:
    text = (
        'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [3, 2]\n'
        'p = point on ax at "(1, 1)" label "p"\nstep 1: draw ax; draw c; pop p'
    )
    frame = {"ax": AxesFrame(origin=(800, 450), scale=(100, 100))}

    def ring(r: float) -> list[Point]:
        return [
            (800 + r * math.cos(t / 8 * math.pi), 450 - r * math.sin(t / 8 * math.pi))
            for t in range(17)
        ]

    positions = Positions(
        axes=frame,
        points={"p": (900, 350)},
        segments={},
        curves={"c.0": ring(100), "c.1": ring(100 * math.sqrt(2))},
    )
    square = box(600, 250, 400, 400)
    dot = ("point", "stage", box(890, 340, 20, 20))
    shown = {"ax": ("axes", "stage", square), "c": ("contour_plot", "stage", square), "p": dot}
    scene = scene_of(text, DRAFTS)
    beside = [label("p", "p", box(910, 300, 30, 30))]
    sample = report(1, shown, labels=beside, positions=positions)
    assert label_block_problems(scene, [sample]) == []
    assert codes(scene, [sample]) == []
    over = [label("p", "p", box(915, 380, 30, 30))]
    problems = geometry_problems(scene, [report(1, shown, labels=over, positions=positions)])
    assert [(p.code, p.message) for p in problems] == [
        ("label_on_curve", "the label of p sits on c's line at step 1, progress 1.00")
    ]


def test_a_contour_plots_height_on_a_point_is_a_label_on_that_block() -> None:
    text = (
        'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [3, 2] '
        'label "f = {level}"\np = point on ax at "(1, 1)"\nstep 1: draw ax; draw c; pop p'
    )
    frame = {"ax": AxesFrame(origin=(800, 450), scale=(100, 100))}
    ring = [
        (800 + 100 * math.cos(t / 8 * math.pi), 450 - 100 * math.sin(t / 8 * math.pi))
        for t in range(17)
    ]
    positions = Positions(axes=frame, points={"p": (900, 350)}, segments={}, curves={"c.0": ring})
    square = box(600, 250, 400, 400)
    dot = ("point", "stage", box(890, 340, 20, 20))
    shown = {"ax": ("axes", "stage", square), "c": ("contour_plot", "stage", square), "p": dot}
    scene = scene_of(text, DRAFTS)
    heights = [
        label("c", "f = 3", box(770, 320, 60, 20)),
        label("c", "f = 2", box(880, 330, 60, 20)),
    ]
    sample = report(1, shown, labels=heights, positions=positions)
    assert [(p.code, p.message) for p in label_block_problems(scene, [sample])] == [
        ("label_on_block", 'the label "f = 2" of c sits on p at step 1, progress 1.00')
    ]


def test_a_vector_fields_arrows_are_its_lines_and_leave_its_box_unread() -> None:
    text = (
        'ax = axes x -2..2 y -2..2\nw = vector_field "(1, 0)" on ax by 2 label "wind"\n'
        'p = point on ax at "(1, 0.8)" label "p"\nstep 1: draw ax; draw w; pop p'
    )
    frame = {"ax": AxesFrame(origin=(800, 450), scale=(100, 100))}
    positions = Positions(
        axes=frame,
        points={"p": (900, 370)},
        segments={
            f"w.{k}": ((x - 90, y), (x + 90, y))
            for k, (x, y) in enumerate([(700, 550), (900, 550), (700, 350), (900, 350)])
        },
        curves={},
    )
    square = box(600, 250, 400, 400)
    dot = ("point", "stage", box(890, 360, 20, 20))
    shown = {"ax": ("axes", "stage", square), "w": ("vector_field", "stage", square), "p": dot}
    scene = scene_of(text, DRAFTS)
    beside = [label("p", "p", box(915, 380, 30, 30)), label("w", "wind", box(770, 200, 60, 30))]
    sample = report(1, shown, labels=beside, positions=positions)
    assert label_block_problems(scene, [sample]) == []
    assert codes(scene, [sample]) == []
    over = [label("p", "p", box(915, 330, 30, 30))]
    problems = geometry_problems(scene, [report(1, shown, labels=over, positions=positions)])
    assert [(p.code, p.message) for p in problems] == [
        ("label_on_curve", "the label of p sits on w's line at step 1, progress 1.00")
    ]


def test_a_brace_label_reads_through_its_first_point_to_the_axes() -> None:
    scene = scene_of(
        GEO.replace(
            "t = tangent of f at p", "q = point on f at 2\nd = brace between (p, q)"
        ).replace("sweep t", "pop q; draw d"),
        DRAFTS,
    )
    shown = {"ax": AX, "f": F, "p": P, "q": P, "d": ("brace", "stage", box(940, 600, 120, 20))}
    over = [label("d", "gap", box(960, 640, 60, 30))]
    assert label_block_problems(scene, [end(labels=over, shown=shown)]) == []


def test_an_unseen_block_and_an_unsettled_sample_are_not_read() -> None:
    scene = scene_of(STACKED, CATALOGUE)
    shown = {name: each for name, each in STACKED_SHOWN.items() if name != "ord"}
    unseen = stacked_end(shown=shown, hidden={"ord": STACKED_SHOWN["ord"]})
    moving = stacked_end(settled=False, progress=0.5)
    assert label_block_problems(scene, [unseen, moving]) == []


LIVE = MOVED.replace(f's0 = label "{S0}" on p', 's = label "{}" on p\nnote = math "N" in stage')
LIVE = LIVE.replace("write s0", "write s").replace("walk k", "write note; walk k")


def live_end(text: str, x: float | None) -> LayoutReport:
    dials = {"lr": 0.1, "k": 1.0} | ({} if x is None else {"p.x": x})
    shown = MOVED_SHOWN | {"note": ("math", "stage", box(700, 100, 200, 60))}
    on_note = label("p", text, box(720, 110, 120, 30))
    return report(2, shown, board="side", dials=dials, labels=[on_note], positions=NO_LINES)


def test_a_live_label_block_on_a_block_is_matched_by_its_text() -> None:
    scene = scene_of(LIVE.format("x = {x}"), CATALOGUE)
    sample = live_end("x = 1.6", 1.6)

    [problem] = label_block_problems(scene, [sample])
    [(_, named, _)] = _labels_on_blocks(scene, sample, THEME)

    assert (problem.code, problem.line, named) == ("label_on_block", 9, "s")
    assert problem.message == 'the label "x = 1.6" of p sits on note at step 2, progress 1.00'


def test_a_stale_live_label_block_reports_its_own_line() -> None:
    scene = scene_of(LIVE.format("x = {x} near 9"), CATALOGUE)

    [problem] = label_value_problems(scene, [live_end("x = 1.6 near 9", 1.6)])

    assert (problem.code, problem.line) == ("label_value", 9)
    assert problem.message.startswith('step 2: the label "x = 1.6 near 9" on p states 9, but')


def test_a_live_label_block_is_rendered_as_the_page_prints_it() -> None:
    scene = scene_of(LIVE.format("x = {x}"), CATALOGUE)
    printed = [
        (-0.125, "-0.13"),
        (-0.004, "0"),
        (2.0, "2"),
        (None, "?"),
        (1e21, "1e+21"),
        (1.5e21, "1.5e+21"),
        (9.99e25, "9.99e+25"),
        (1.1420073898156842e26, "1.1420073898156842e+26"),
        (1e30, "1e+3"),
        (-1e30, "-1e+3"),
        (1e300, "1e+3"),
    ]

    for x, shown in printed:
        [problem] = label_block_problems(scene, [live_end(f"x = {shown}", x)])
        assert problem.line == 9, (x, shown)


JAR_LIVE = """jar = containers capacity 0.125 level 0.1
j = label "of {capacity}" on jar
note = math "N" in stage
step 1: draw jar then write j
step 2: write note
"""


def test_a_capacity_readout_ties_as_the_page_prints_it() -> None:
    scene = scene_of(JAR_LIVE, CATALOGUE)
    shown = {
        "jar": ("containers", "stage", box(200, 300, 200, 300)),
        "note": ("math", "stage", box(700, 100, 200, 60)),
    }

    def line(text: str) -> int:
        on_note = label("jar", text, box(720, 110, 120, 30))
        sample = report(2, shown, labels=[on_note], positions=NO_LINES)
        [problem] = label_block_problems(scene, [sample])
        return problem.line

    assert (line("of 0.13"), line("of 0.12")) == (2, 1)


def test_a_live_label_block_matches_any_value_its_rounded_dial_came_from() -> None:
    scene = scene_of(LIVE.format("x = {x}"), CATALOGUE)
    near, far = live_end("x = 0.89", 0.895), live_end("x = 0.87", 0.895)

    [(_, named, problem)] = _labels_on_blocks(scene, near, THEME)
    [(_, unnamed, fallen)] = _labels_on_blocks(scene, far, THEME)

    assert (problem.line, named) == (9, "s")
    assert (fallen.line, unnamed) == (7, None)


CUT = """board full
g = graph nodes [s, a, b, t] edges [(s, a), (s, b), (a, b), (a, t), (b, t)]
m = math "10 + 10 = 20"
cut = box of [g] at [s, a] label "S side"
step 1: draw g
step 2: write m
step 3: draw cut
"""
NODES = {
    f"g.{name}": ("node", "stage", box(700, 200 + 120 * n, 60, 60)) for n, name in enumerate("sabt")
}
RING = box(676, 176, 108, 228)
TAG = box(676, 138, 90, 30)


def ringed(frame: Box = RING, caption: Box = TAG, **extra: Any) -> LayoutReport:
    shown = {
        "g": ("graph", "stage", box(600, 130, 260, 520)),
        **NODES,
        "m": ("math", "stage", box(1000, 300, 200, 40)),
        "cut": ("box", "stage", frame),
        "cut.caption": ("caption", "stage", caption),
    }
    x, y, right, bottom = frame.x, frame.y, frame.x + frame.w, frame.y + frame.h
    corners = [(x, y), (right, y), (right, bottom), (x, bottom), (x, y)]
    positions = Positions(axes={}, points={}, segments={}, curves={"cut": corners})
    return report(3, shown, positions=positions, **extra)


def test_a_box_that_takes_in_a_part_it_does_not_name_is_refused() -> None:
    scene = scene_of(CUT, DRAFTS)
    assert codes(scene, [ringed()]) == []
    [problem] = geometry_problems(scene, [ringed(box(676, 176, 108, 290))])
    assert (problem.code, problem.severity, problem.line) == ("box_stray", "error", 4)
    assert (
        problem.message == "cut takes in g.b, which it does not name; name it too or use two boxes"
    )
    touching = box(676, 176, 108, 264 + 1e-3)
    assert codes(scene, [ringed(touching)]) == []
    moving = ringed(box(676, 176, 108, 290), settled=False, progress=0.5)
    assert codes(scene, [moving]) == []


def test_a_box_that_takes_in_an_object_between_its_members_is_refused() -> None:
    text = (
        'board full\nm1 = math "a = 1"\nm2 = math "b = 2" below m1\nm3 = math "c = 3" below m2\n'
        "same = box of [m1, m3]\nstep 1: write m1\nstep 2: write m2\nstep 3: write m3\n"
        "step 4: draw same\n"
    )
    scene = scene_of(text, DRAFTS)
    lines = {f"m{n}": ("math", "stage", box(700, 100 + 64 * n, 120, 40)) for n in (1, 2, 3)}
    frame = box(676, 140, 168, 184)
    corners = [(676, 140), (844, 140), (844, 324), (676, 324), (676, 140)]
    positions = Positions(axes={}, points={}, segments={}, curves={"same": corners})
    sample = report(4, lines | {"same": ("box", "stage", frame)}, positions=positions)
    assert [problem.message for problem in geometry_problems(scene, [sample])] == [
        "same takes in m2, which it does not name; name it too or use two boxes"
    ]


def test_a_box_caption_on_another_object_is_refused() -> None:
    scene = scene_of(CUT, DRAFTS)
    [problem] = geometry_problems(scene, [ringed(caption=box(980, 290, 90, 30))])
    assert (problem.code, problem.severity, problem.line) == ("box_caption_overlap", "error", 4)
    assert problem.message == "cut's caption sits on m; a caption keeps clear of other objects"
    [problem] = geometry_problems(scene, [ringed(caption=box(700, 430, 60, 30))])
    assert problem.message.startswith("cut's caption sits on g.b;")
    named = label("m", "sum", box(700, 140, 80, 30))
    found = geometry_problems(scene, [ringed(labels=[named])])
    assert [problem.message for problem in found if problem.code == "box_caption_overlap"] == [
        'cut\'s caption sits on the label "sum" of m; a caption keeps clear of other objects'
    ]
    moving = ringed(caption=box(980, 290, 90, 30), settled=False, progress=0.5)
    assert codes(scene, [moving]) == []


BODIES = """nl = number_line x 0..20
ax = axes x 0..10 y 0..5
ramp = plot "x/2" on ax
a = body block on nl at 4
b = body ball on ramp at 2
c = body on ax at "(6, 3)"
step 1: draw nl; draw ax; draw ramp
step 2: pop a; pop b; pop c
"""
SLOPE = (2 / math.sqrt(5), -1 / math.sqrt(5))
CENTRES = {
    "a": (300.0, 780.0),
    "b": (400 + 20 * SLOPE[1], 600 - 20 * SLOPE[0]),
    "c": (800.0, 400.0),
}


def rested(**moved: Point) -> LayoutReport:
    centres = CENTRES | moved
    frames = {
        "nl": AxesFrame(origin=(100, 800), scale=(50, 50)),
        "ax": AxesFrame(origin=(200, 700), scale=(100, 100)),
    }
    shown = {
        "nl": ("number_line", "stage", box(100, 780, 1000, 40)),
        "ax": ("axes", "stage", box(200, 200, 1000, 500)),
        "ramp": ("plot", "stage", box(200, 200, 1000, 500)),
        **{
            name: ("body", "stage", box(x - 20, y - 20, 40, 40)) for name, (x, y) in centres.items()
        },
    }
    ramp = [(200 + 100 * x, 700 - 50 * x) for x in range(11)]
    positions = Positions(axes=frames, points=centres, segments={}, curves={"ramp": ramp})
    return report(2, shown, positions=positions, dials={})


def test_a_body_drawn_on_what_it_rests_on_passes() -> None:
    scene = scene_of(BODIES, DRAFTS)
    assert codes(scene, [rested()]) == []


def test_a_body_that_floats_off_or_slides_along_its_host_is_refused() -> None:
    scene = scene_of(BODIES, DRAFTS)
    [floating] = geometry_problems(scene, [rested(a=(300.0, 770.0))])
    assert (floating.code, floating.line) == ("geometry", 4)
    assert floating.message == (
        "a is drawn at (300.0, 770.0) at step 2, progress 1.00, but resting on nl puts its "
        "centre at (300.0, 780.0), x 4.000"
    )
    dot = (400.0, 600.0)
    [sunk] = geometry_problems(scene, [rested(b=dot)])
    assert sunk.message.startswith("b is drawn at (400.0, 600.0) at step 2, progress 1.00, but")
    [moved] = geometry_problems(scene, [rested(c=(810.0, 400.0))])
    assert moved.message.endswith("resting on ax puts its centre at (800.0, 400.0), x 6.000")
