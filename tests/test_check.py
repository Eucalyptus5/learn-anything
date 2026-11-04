import math
import re
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import pytest

from tests.motion_fakes import BFS, CARDS, DESCENT, DOT, FACTS, block, spec
from tests.test_catalogue_growth import DRAFTS, GROWN
from tutor.motion.catalogue import CATALOGUE, Catalogue, load_catalogue
from tutor.motion.check import (
    check_tag,
    compile_draft,
    compile_drawing,
    compile_scene,
    quick_check,
    source_problems,
)
from tutor.motion.expr import Budget, evaluate, names, parse_expr, size
from tutor.motion.language import LineError, parse_script, parse_tag
from tutor.motion.schema import (
    BoundRef,
    DialMove,
    DialValue,
    DrawTag,
    LiveText,
    Problem,
    Readout,
    SceneData,
    SceneObject,
    Script,
    SourceRefSlot,
    Text,
)
from tutor.motion.theme import THEME, Theme
from tutor.tags import TAG_MAX_CHARS

BASE = 'ax = axes x -3..3 y 0..9\nf = plot "x^2" on ax\n'
STEP = "\nstep 1: draw ax"


def parsed(text: str) -> Script:
    script = parse_script(text)
    assert isinstance(script, Script), script
    return script


def compiled(text: str, cards: Catalogue = CARDS) -> tuple[SceneData | None, list[Problem]]:
    return compile_scene(parsed(text), cards, THEME)


def errors(text: str) -> list[Problem]:
    return [p for p in compiled(text)[1] if p.severity == "error"]


def test_the_descent_scene_compiles_into_dials_objects_steps_and_snapshots() -> None:
    scene, problems = compiled(DESCENT)
    assert [p for p in problems if p.severity == "error"] == []
    assert scene is not None
    dials = {dial.name: dial for dial in scene.dials}
    assert dials["lr"].live
    assert (dials["lr"].low, dials["lr"].high) == (0.05, 0.9)
    assert dials["d_k"].value == 0
    assert dials["d_k"].high == 7
    assert dials["d_p.opacity"].value == 0
    assert dials["f.drawn"].value == 0
    objects = {o.name: o for o in scene.objects}
    assert list(objects) == ["ax", "f", "d_xs", "d_p", "d_t", "m"]
    assert {name: o.region for name, o in objects.items()} == {
        "ax": "stage",
        "f": "stage",
        "d_xs": "stage",
        "d_p": "stage",
        "d_t": "stage",
        "m": "side",
    }
    at = objects["d_p"].settings["at"]
    assert at.kind == "expr"
    assert at.tree.model_dump() == {
        "kind": "index",
        "target": {"kind": "name", "id": "d_xs"},
        "at": {"kind": "name", "id": "d_k"},
    }
    following = objects["d_xs"].settings["next"]
    assert following.kind == "expr"
    assert names(following.tree) == {"x", "lr"}
    assert [len(step.stages) for step in scene.steps] == [1, 2, 1]
    walk = scene.steps[2].stages[0][0]
    assert walk.moves == [DialMove(dial="d_k", to=7.0)]
    assert walk.fit == "clause"
    assert walk.steps == 7
    assert walk.duration_s == pytest.approx(7 * THEME.durations["step"])
    assert scene.snapshots[0]["d_p.opacity"] == 0
    assert scene.snapshots[1]["f.drawn"] == 1
    assert scene.snapshots[2]["d_p.opacity"] == 1
    assert scene.snapshots[2]["d_k"] == 0
    assert scene.snapshots[3]["d_k"] == 7


def walked(dial: str) -> tuple[int, float]:
    scene, problems = compiled(BASE + f"{dial}\nstep 1: draw ax then walk k")
    assert scene is not None, problems
    walk = scene.steps[0].stages[1][0]
    return walk.steps, walk.duration_s


@pytest.mark.parametrize(
    ("dial", "steps"),
    [
        ("k = dial 0 range 0..7 by 1", 7),
        ("k = dial 2 range 0..7 by 1", 5),
        ("k = dial -2 range -2..2 by 1", 4),
        ("k = dial 0.5 range 0.05..0.9 by 0.05", 8),
    ],
)
def test_a_walk_takes_one_theme_step_for_each_step_of_its_dial(dial: str, steps: int) -> None:
    assert walked(dial) == (steps, pytest.approx(steps * THEME.durations["step"]))


def test_a_walk_without_steps_sweeps_in_one_change() -> None:
    assert walked("k = dial 6 range 6..9") == (1, THEME.durations["change"])


def test_a_long_walk_keeps_every_step_inside_the_walk_cap() -> None:
    assert walked("k = dial 0 range 0..40 by 1") == (40, THEME.durations["walk"])


def test_a_walk_already_at_the_top_is_one_change() -> None:
    assert walked("k = dial 7 range 0..7 by 1") == (1, THEME.durations["change"])


def test_only_a_walk_steps() -> None:
    scene, _ = compiled(DESCENT)
    assert scene is not None
    plans = [plan for step in scene.steps for stage in step.stages for plan in stage]
    assert {plan.verb for plan in plans if plan.steps != 1} == {"walk"}


def test_the_bfs_scene_moves_list_dials_by_append_and_drop() -> None:
    scene, problems = compiled(BFS)
    assert [p for p in problems if p.severity == "error"] == []
    assert scene is not None
    snapshots = scene.snapshots
    assert (snapshots[0]["q.items"], snapshots[0]["g.visited"]) == (["a"], [])
    assert (snapshots[2]["q.items"], snapshots[2]["g.visited"]) == (["b", "c"], ["a"])
    assert (snapshots[3]["q.items"], snapshots[3]["g.visited"]) == (["c", "d"], ["a", "b"])


def test_list_moves_never_change_a_dial_start_value() -> None:
    scene, _ = compiled(BFS)
    assert scene is not None
    dials = {dial.name: dial for dial in scene.dials}
    assert dials["q.items"].value == ["a"]
    assert dials["g.visited"].value == []
    lists = [dial.value for dial in scene.dials if isinstance(dial.value, list)]
    lists += [v for snapshot in scene.snapshots for v in snapshot.values() if isinstance(v, list)]
    lists += [
        move.to
        for step in scene.steps
        for stage in step.stages
        for plan in stage
        for move in plan.moves
        if isinstance(move.to, list)
    ]
    assert len({id(value) for value in lists}) == len(lists)


GRAPH = "g = graph nodes [a, b, c] edges [(a, b), (b, c)]\nstep 1: draw g\n"


def test_a_second_visit_to_one_node_is_refused() -> None:
    [problem] = compiled(GRAPH + "step 2: visit g, a\nstep 3: visit g, a")[1]
    assert (problem.code, problem.line) == ("wrong_target", 4)
    assert problem.message == (
        "a is already visited in g; visit marks a node only once, so a second visit draws"
        " nothing. Show the return with a callout or a label on g, or tell it in the narration"
    )
    assert problem.example == 'back = callout "back to a" on g at a'


def test_a_second_visit_to_one_stage_says_stages_reached() -> None:
    text = "p = pipeline nodes [a, b, c]\nstep 1: draw p\nstep 2: visit p, a\nstep 3: visit p, a"
    [problem] = compiled(text, CATALOGUE)[1]
    assert (problem.code, problem.line) == ("wrong_target", 4)
    assert problem.message == (
        "a is already a stage reached in p; visit marks a stage only once, so a second visit"
        " draws nothing. Show the return with a callout or a label on p, or tell it in the"
        " narration"
    )
    assert problem.example == 'back = callout "back to a" on p at a'


@pytest.mark.parametrize(
    ("owner", "node"),
    [
        (
            (
                "request_path = graph nodes [sender, receiver_buffer, server]"
                " edges [(sender, receiver_buffer), (receiver_buffer, server)]"
            ),
            "receiver_buffer",
        ),
        # A pipeline stage named in snake case is refused as source-shaped first.
        ("request_path = pipeline nodes [sender, receiverbuffers, server]", "receiverbuffers"),
    ],
)
def test_a_long_named_revisit_refusal_keeps_its_advice(owner: str, node: str) -> None:
    visit = f"visit request_path, {node}"
    text = f"{owner}\nstep 1: draw request_path\nstep 2: {visit}\nstep 3: {visit}"
    [problem] = compiled(text, CATALOGUE)[1]
    assert problem.message.endswith("or tell it in the narration")


@pytest.mark.parametrize(
    "owner",
    ["g = graph nodes [a, b, c] edges [(a, b), (b, c)]", "g = pipeline nodes [a, b, c]"],
)
@pytest.mark.parametrize(
    ("back", "verb"),
    [('callout "back to a" on g at a', "draw"), ('label "back to a" on g', "write")],
)
def test_a_return_shown_by_a_callout_or_a_label_passes(owner: str, back: str, verb: str) -> None:
    text = (
        f"{owner}\nback = {back}\nstep 1: draw g\nstep 2: visit g, a\nstep 3: visit g, b\n"
        f"step 4: {verb} back"
    )
    assert quick_check(parsed(text), CATALOGUE, THEME) == []


def test_a_label_on_axes_is_refused() -> None:
    text = 'ax = axes x -3..3 y -1..9\nl = label "east" on ax\nstep 1: draw ax\nstep 2: write l'
    [problem] = quick_check(parsed(text), CATALOGUE, THEME)
    assert (problem.code, problem.line) == ("wrong_target", 2)
    assert problem.message == (
        "a label on axes ax is written under them, far from any mark; pin it to the point,"
        " curve or vector it names, or caption the axes with their own label"
    )
    assert problem.example == CATALOGUE.blocks["label"].example


def test_a_label_on_a_plot_passes() -> None:
    text = (
        'ax = axes x -3..3 y -1..9\nf = plot "x^2" on ax\nl = label "east" on f\n'
        "step 1: draw ax; draw f\nstep 2: write l"
    )
    assert quick_check(parsed(text), CATALOGUE, THEME) == []


def test_a_label_on_a_number_line_passes() -> None:
    text = 'nl = number_line x -2..2\nl = label "zero" on nl\nstep 1: draw nl\nstep 2: write l'
    assert quick_check(parsed(text), CATALOGUE, THEME) == []


def test_visits_to_distinct_nodes_pass() -> None:
    assert compiled(GRAPH + "step 2: visit g, a\nstep 3: visit g, b")[1] == []


def test_a_node_name_in_another_graph_is_a_fresh_visit() -> None:
    text = (
        "board compare\n"
        "g = graph nodes [a, b, c] edges [(a, b), (b, c)] in left\n"
        "h = graph nodes [a, b] edges [(a, b)] in right\n"
        "step 1: draw g\n"
        "step 2: draw h\n"
        "step 3: visit g, a\n"
        "step 4: visit h, a"
    )
    scene, problems = compiled(text)
    assert scene is not None
    assert problems == []


WEIGHTED = [
    (
        'g = graph nodes [S, X, T] edges [(S, X, 10), (X, T, 7), (S, T, 5)] label "capacity"\n'
        'most = math "7 + 5 = 12" below g\nstep 1: draw g\nstep 2: write most'
    ),
    (
        'g = graph nodes [S, X, T] edges [(S, X, "7 of 10"), (X, T, "7 of 7"), (S, T, "3 of 5")]'
        ' label "flow of capacity"\nstep 1: draw g\nstep 2: highlight g'
    ),
    (
        'g = graph nodes [flour, dough, loaf, toast] edges [(flour, dough, "knead"), (dough, loaf,'
        ' "bake 40 min"), (loaf, toast)] label "from flour to toast"\n'
        'later = callout "next morning" on g at toast\nstep 1: draw g\nstep 2: draw later'
    ),
    (
        'g = graph nodes [camp, lake, peak] edges [(camp, lake, "2 km"), (lake, peak, "?")]'
        ' label "trail"\nstep 1: draw g\nstep 2: visit g, camp'
    ),
    (
        'board side\ng = graph nodes [leader, east, west] edges [(leader, east, "every 150 ms"),'
        ' (leader, west, "every 150 ms")] label "heartbeats" in stage\nterm = math "term = 8" in side'
        "\nstep 1: draw g\nstep 2: write term\nstep 3: zoom g"
    ),
    (
        "g = graph nodes [input, hidden, output] edges [(input, hidden, 0.5), (hidden, output, -0.4)]"
        ' label "weights"\nstep 1: draw g then highlight g'
    ),
    (
        "board full\ng = graph nodes [home, shop, park, school, gym] edges [(home, shop), (shop, park),"
        ' (shop, school), (school, gym)] label "places in town"\nstep 1: draw g\nstep 2: highlight g'
    ),
]
EDGE = "an edge is a pair of nodes (a, b) or a pair and its weight (a, b, 5)"
WEIGHT = "a weight is a number or quoted text"
LENGTH = "a text weight holds 1 to 12 characters"


def test_an_edge_naming_no_node_of_its_graph_is_refused() -> None:
    text = "g = graph nodes [a, b, c] edges [(a, d, 1)]\nstep 1: draw g"
    [problem] = [p for p in compiled(text, CATALOGUE)[1] if p.severity == "error"]
    assert problem.code == "unknown_name"
    assert "names d" in problem.message
    assert problem.message == (
        "g's edge (a, d, 1) names d, which is not one of its nodes; its nodes are a, b, c"
    )


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("g = graph nodes [a, b, c] edges [(a, d, 1)]", "names d"),
        ("g = graph nodes [a, b, c] edges [(a, b), (b, d)]", "names d"),
        ("g = graph nodes [a, b, c] edges [(a, b, 5, 6)]", EDGE),
        ("g = graph nodes [a, b, c] edges [a, b]", EDGE),
        ("g = graph nodes [a, b, c] edges [(a, (b, c))]", EDGE),
        ("g = graph nodes [a, b, c] edges [(a, b, c)]", WEIGHT),
        ("w = dial 3 range 1..9\ng = graph nodes [a, b, c] edges [(a, b, w)]", WEIGHT),
        ("g = graph nodes [a, b, c] edges [(a, b, 1..3)]", WEIGHT),
        ('g = graph nodes [a, b, c] edges [(a, b, "every 1500 ms")]', LENGTH),
        ('g = graph nodes [a, b, c] edges [(a, b, "")]', LENGTH),
        (
            'k = dial 3 range 1..9\ng = graph nodes [a, b, c] edges [(a, b, "{k} min")]',
            "a weight is fixed text",
        ),
        ('g = graph nodes [a, b, c] edges [(a, b, "app.py")]', "reads like a source name or path"),
        ("g = graph nodes [a, b, c] edges [(a, a)]", "joins a to itself"),
        ("g = graph nodes [a, b, c] edges [(a, b, 5), (b, a, 3)]", "joins a and b twice"),
        ("g = graph nodes [1, 2, 3] edges [(1, 2)]", "nodes holds names"),
        (
            'g = graph nodes [a, b, c] edges [(a, b)]\nfive = callout "5" on g at (a, b)',
            "a weight on an edge goes in the edge",
        ),
    ],
)
def test_a_broken_graph_edge_is_refused_with_its_reason(text: str, problem: str) -> None:
    drawn = "; draw five" if "five" in text else ""
    found = [p.message for p in compiled(f"{text}\nstep 1: draw g{drawn}", CATALOGUE)[1]]
    assert any(problem in message for message in found), found


def test_a_weight_is_a_number_or_a_short_text() -> None:
    for text in WEIGHTED:
        found = quick_check(parsed(text), CATALOGUE, THEME)
        assert [p for p in found if p.severity == "error"] == [], text


def test_a_text_weight_is_checked_for_source_shapes() -> None:
    text = 'g = graph nodes [a, b, c] edges [(a, b, "app.py")]\nstep 1: draw g'
    [problem] = compiled(text, CATALOGUE)[1]
    assert problem.code == "source_shape"
    assert "reads like a source name or path" in problem.message


def test_graph_edges_stay_within_the_work_caps() -> None:
    cap = THEME.caps.list_length
    nodes = [f"n{n}" for n in range(cap)]
    chain = [f"({a}, {b}, {n})" for n, (a, b) in enumerate(pairwise(nodes))]

    def text(edges: list[str]) -> str:
        return f"g = graph nodes [{', '.join(nodes)}] edges [{', '.join(edges)}]\nstep 1: draw g"

    full = [*chain, "(n0, n2, 2.5)"]
    assert len(full) == cap
    assert drafted(text(full), CATALOGUE) == []
    past = drafted(text([*full, "(n0, n3, 1)"]), CATALOGUE)
    assert past == [("over_cap", f"edges holds {cap + 1} items; at most {cap}")]


GROUPED = [
    (
        "g = graph left [apple, cherry, lime, banana] right [red, green, yellow] edges [(apple, red),"
        ' (cherry, red), (lime, green), (banana, yellow)] names ("fruit", "colour")'
        ' label "colour of each fruit"\nstep 1: draw g\nstep 2: visit g, red'
    ),
    "g = graph left [key] right [bucket] edges [(key, bucket)]\nstep 1: draw g",
    (
        "g = graph left [cat, dog, owl, fox, elk, yak] right [b0, b1, b2, b3, b4, b5] edges [(cat, b2),"
        ' (dog, b0), (owl, b2), (fox, b5), (elk, b1), (yak, b4)] names ("A", "the codomain set")'
        '\nclash = callout "two keys" on g at b2\nstep 1: draw g\nstep 2: draw clash'
    ),
    (
        "board side\ng = graph left [rain, frost] right [flood, ice, delay] edges [(rain, flood),"
        ' (frost, ice), (rain, delay), (frost, delay)] in stage\nm = math "2 + 2 = 4" in side'
        "\nstep 1: draw g\nstep 2: write m\nstep 3: zoom g"
    ),
]


def test_a_graph_of_two_groups_passes() -> None:
    for text in GROUPED:
        found = quick_check(parsed(text), CATALOGUE, THEME)
        assert [p.message for p in found if p.severity == "error"] == [], text


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("g = graph left [a, b] right [x, y] edges [(x, a)]", "runs from x to a"),
        ("g = graph left [a, b] right [x, y] edges [(a, b)]", "runs from a to b"),
        ("g = graph left [a, b] edges [(a, b)]", "needs a right group too"),
        ("g = graph right [x, y] edges [(x, y)]", "needs a left group too"),
        ("g = graph edges [(a, b)]", "graph needs the setting nodes, or left and right"),
        ("g = graph nodes [a, b] left [a] right [b] edges [(a, b)]", "never both"),
        ('g = graph nodes [a, b] edges [(a, b)] names ("x", "y")', "names title its two groups"),
        ("g = graph left [a, b, c, d, e, f, h] right [x] edges [(a, x)]", "a group holds 1 to 6"),
        ("g = graph left [a] right [r, s, t, u, v, w, x] edges [(a, x)]", "a group holds 1 to 6"),
        ("g = graph left [] right [x] edges []", "left group holds 0 nodes"),
        ("g = graph left [a, b] right [b, c] edges [(a, c)]", "names b twice"),
        ("g = graph left [a, a] right [x] edges [(a, x)]", "names a twice"),
        ("g = graph left [a] right [x] edges [(a, x, 5)]", "carries a weight"),
        ("g = graph left [1, 2] right [x] edges [(a, x)]", "left holds names"),
        ('g = graph left [a] right [x] edges [(a, x)] names ("p", "q", "r")', "two quoted words"),
        ("g = graph left [a] right [x] edges [(a, x)] names (p, q)", "two quoted words"),
        (
            'g = graph left [a] right [x] edges [(a, x)] names ("p", "the codomain sets")',
            "right group name has 17 characters; at most 16",
        ),
        ('g = graph left [a] right [x] edges [(a, x)] names (" ", "q")', "says nothing"),
        ("g = graph left [a] right [x] edges [(a, z)]", "its nodes are a, x"),
        ("g = graph left [a] right [x]", "graph needs the setting edges"),
    ],
)
def test_a_broken_graph_of_two_groups_is_refused_with_its_reason(text: str, problem: str) -> None:
    found = [p.message for p in compiled(f"{text}\nstep 1: draw g", CATALOGUE)[1]]
    assert any(problem in message for message in found), found


def test_a_visit_names_a_node_of_either_group() -> None:
    graph = "g = graph left [a, b] right [x, y] edges [(a, x), (b, y)]\nstep 1: draw g\n"
    assert compiled(graph + "step 2: visit g, a\nstep 3: visit g, y", CATALOGUE)[1] == []
    [problem] = compiled(graph + "step 2: visit g, z", CATALOGUE)[1]
    assert problem.message == "z is not a node of g; its nodes are a, b, x, y"


def test_a_callout_points_at_a_node_of_either_group() -> None:
    graph = "g = graph left [a, b] right [x, y] edges [(a, x), (b, y)]\n"
    steps = "step 1: draw g\nstep 2: draw c"
    assert compiled(graph + 'c = callout "here" on g at y\n' + steps, CATALOGUE)[1] == []
    found = compiled(graph + 'c = callout "here" on g at z\n' + steps, CATALOGUE)[1]
    assert [p.message for p in found] == ["at names z; g has the nodes a, b, x, y"]


def test_visits_to_distinct_stages_pass() -> None:
    text = "p = pipeline nodes [a, b, c]\nstep 1: draw p\nstep 2: visit p, a\nstep 3: visit p, b"
    assert compiled(text, CATALOGUE)[1] == []


def test_a_stage_name_in_another_pipeline_is_a_fresh_visit() -> None:
    text = (
        "board compare\n"
        "p = pipeline nodes [a, b, c] in left\n"
        "q = pipeline nodes [a, b] in right\n"
        "step 1: draw p\n"
        "step 2: draw q\n"
        "step 3: visit p, a\n"
        "step 4: visit q, a"
    )
    scene, problems = compiled(text, CATALOGUE)
    assert scene is not None
    assert problems == []


@pytest.mark.parametrize(
    "owner",
    ["g = graph nodes [a, b, c] edges [(a, b), (b, c)]", "g = pipeline nodes [a, b, c]"],
)
def test_a_visit_refused_for_its_settings_marks_no_node(owner: str) -> None:
    text = f"{owner}\nstep 1: draw g\nstep 2: visit g, a color accent\nstep 3: visit g, a"
    [problem] = compiled(text, CATALOGUE)[1]
    assert (problem.code, problem.line) == ("unknown_setting", 3)


BREAKS = [
    ('g = plt "x" on ax' + STEP, "unknown_kind", 3),
    ('g = plot "x" on ax range 0..1' + STEP, "unknown_setting", 3),
    ('g = plot "x"' + STEP, "missing_setting", 3),
    ('g = plot "x" on bx' + STEP, "unknown_name", 3),
    ("p = point on ax at 1" + STEP, "wrong_kind", 3),
    ('m = math "a" in corner' + STEP, "unknown_region", 3),
    ('g = plot "x" on ax color red' + STEP, "unknown_role", 3),
    ('g = plot "x +* 1" on ax' + STEP, "expression", 3),
    ('g = plot "y + 1" on ax' + STEP, "unknown_name", 3),
    (r'm = math "\foo"' + STEP, "tex", 3),
    ("step 1: dance ax", "unknown_motion", 3),
    ("step 1: pop ax", "wrong_target", 3),
    ("lr = dial 1.2 range 0..1 live" + STEP, "dial_invalid", 3),
    ("d = dial 0.5" + STEP, "dial_range", 3),
    ("pi = dial 0 range 0..1" + STEP, "reserved_name", 3),
    ("ax = axes x 0..1 y 0..1" + STEP, "duplicate_name", 3),
    (
        'k = dial 0 range 0..500 by 1\nxs = iterate from 1 next "x / 2" count k' + STEP,
        "over_cap",
        4,
    ),
    (
        'lr = dial 0.5 range 0.1..800 live\nxs = iterate from 1 next "x * lr ^ 200" count 8' + STEP,
        "not_finite",
        4,
    ),
    ("lr = dial 0.5 range 0.1..0.9 live\nstep 1: turn lr to 2", "out_of_range", 4),
    ('g = plot "x" on ax live' + STEP, "live_misplaced", 3),
    (r'm = math "\text{see src/Makefile}" in stage' + STEP, "source_shape", 3),
    ('g = plot "x" on ax label "`main`"' + STEP, "source_shape", 3),
    ("keep zz from previous\nstep 1: draw ax", "keep_undeclared", 1),
    ("board wide\nstep 1: draw ax", "unknown_board", 1),
]


@pytest.mark.parametrize(("body", "code", "line"), BREAKS, ids=[case[1] for case in BREAKS])
def test_each_break_is_an_error_on_its_line(body: str, code: str, line: int) -> None:
    if body.startswith(("keep", "board")):
        first, _, rest = body.partition("\n")
        text = f"{first}\n{BASE}{rest}"
    else:
        text = BASE + body
    found = errors(text)
    assert found, text
    first = found[0]
    assert (first.code, first.line) == (code, line), first.render()
    assert first.message
    assert len(first.render()) <= 400


def test_an_expression_error_points_inside_its_quotes() -> None:
    first = errors(BASE + 'g = plot "x +* 1" on ax' + STEP)[0]
    assert (first.code, first.column) == ("expression", 14)


def test_a_script_with_an_error_compiles_to_no_scene() -> None:
    scene, problems = compiled(BASE + "step 1: dance ax")
    assert scene is None
    assert problems


def test_an_iterate_at_the_count_cap_compiles_and_one_past_it_does_not() -> None:
    cap = THEME.caps.iterate_count

    def text(n: int) -> str:
        return BASE + f'xs = iterate from 1 next "x / 2" count {n}' + STEP

    assert errors(text(cap)) == []
    assert errors(text(cap + 1))[0].code == "over_cap"


def test_bars_stays_within_the_work_caps() -> None:
    cap = THEME.caps.list_length

    def text(pairs: list[str]) -> str:
        return f"s = bars items [{', '.join(pairs)}] range -1..{cap}\nstep 1: draw s"

    assert compiled(text([f"(b{n}, {n})" for n in range(cap)]), DRAFTS)[1] == []
    twins = compiled(text(["(b, 0)"] * cap), DRAFTS)[1]
    assert [p.code for p in twins] == ["bars_items"]
    past = compiled(text(["(b, -2)"] * (cap + 1)), DRAFTS)[1]
    assert [(p.code, p.message) for p in past] == [
        ("over_cap", f"items holds {cap + 1} items; at most {cap}")
    ]


def test_histogram_stays_within_the_work_caps() -> None:
    cap = THEME.caps.list_length

    def text(counts: list[str]) -> str:
        return f"h = histogram x 0..1 items [{', '.join(counts)}] range 0..{cap}\nstep 1: draw h"

    assert compiled(text([str(n) for n in range(cap)]), DRAFTS)[1] == []
    past = compiled(text(["-2"] * (cap + 1)), DRAFTS)[1]
    assert [(p.code, p.message) for p in past] == [
        ("over_cap", f"items holds {cap + 1} items; at most {cap}")
    ]


def test_pictogram_stays_within_the_work_caps() -> None:
    def text(sick: str, dial: str = "") -> str:
        crowd = f"crowd = pictogram items [(sick, {sick}), (healthy, 990)] icon person by 10"
        return f"{dial}{crowd}\nstep 1: draw crowd"

    assert compiled(text("10"), DRAFTS)[1] == []
    turned = "k = dial 10 range 10..20 by 10\n"
    for sick, dial, where in (("20", "", ""), ("k", turned, " at k = 20")):
        scene, past = compiled(text(sick, dial), DRAFTS)
        assert scene is None
        assert [(p.code, p.message) for p in past] == [
            ("over_cap", f"crowd shows 101 icons{where}; at most 100 in all")
        ]


def test_a_pictogram_count_error_names_its_group() -> None:
    def text(items: str) -> str:
        crowd = f"c = pictogram items [{items}] icon dot"
        return f"k = dial 3 range 3..5 by 1\n{crowd}\nstep 1: draw c\nstep 2: walk k"

    for items, code, message in (
        ('(a, 2), (b, "6/(k-3)")', "domain", "c's group b leaves its domain at k = 3"),
        ('(a, "10^k^k"), (b, 2)', "not_finite", "c's group a is not finite at k = 5"),
        ('(a, "6/(k-3)")', "domain", "c's group a leaves its domain at k = 3"),
    ):
        scene, problems = compiled(text(items), DRAFTS)
        assert scene is None
        assert [(p.code, p.message) for p in problems] == [(code, message)]


def test_pictogram_groups_share_one_work_budget() -> None:
    def summed(n: int) -> str:
        return "sum(xs)" if n == 1 else f"({summed(n // 2)}+{summed(n - n // 2)})"

    lists = ["ys", "zs", "ws"]
    following = f'"x*0+{summed(32)}*0+1"'
    head = "\n".join(
        ['xs = iterate from 1 next "x" count 64']
        + [f"{s} = iterate from 1 next {following} count 64" for s in lists]
    )

    def text(items: list[str]) -> str:
        groups = ", ".join(f'(g{i}, "{s}[0]")' for i, s in enumerate(items))
        return f"{head}\nc = pictogram items [{groups}] icon dot\nstep 1: draw c"

    for s in lists:
        assert compiled(text([s]), DRAFTS)[1] == []
    scene, problems = compiled(text(lists), DRAFTS)
    assert scene is None
    assert [(p.code, p.message) for p in problems] == [
        ("over_cap", "c's items does more work than the cap allows")
    ]


def test_a_pictogram_count_error_is_named_at_the_setting_it_fails() -> None:
    lists = ["ys", "zs", "ws", "vs", "us"]
    following = '"x*0+(' + "+".join(["sum(xs)"] * 20) + ')*0+1"'
    heavy = "\n".join(
        ["m = dial 1 range 1..64 by 1", "d = dial 4 range 3..5 by 1"]
        + ['xs = iterate from 1 next "x" count m']
        + [f"{s} = iterate from 1 next {following} count 64" for s in lists]
    )
    breaking = "\n".join(
        ["m = dial 2 range 1..5 by 1", "d = dial 4 range 3..5 by 1"]
        + ['xs = iterate from 0 next "x+1/(m-2)" count m']
    )
    for lines, items in (
        (heavy, f'(a, "{"+".join(f"{s}[0]" for s in lists)}"), (b, "6/(d-3)")'),
        (breaking, '(a, "d"), (b, "xs[0]")'),
    ):
        crowd = f"c = pictogram items [{items}] icon dot"
        scene, problems = compiled(
            f"{lines}\n{crowd}\nstep 1: draw c\nstep 2: walk m; walk d", DRAFTS
        )
        assert scene is None
        assert [(p.code, p.message) for p in problems] == [
            ("domain", "c's group b leaves its domain at d = 3")
        ]


def test_a_list_among_pictogram_groups_is_named_by_its_group() -> None:
    head = 'xs = iterate from 1 next "x+1" count 5'
    scene, problems = compiled(
        f'{head}\nc = pictogram items [(a, "xs"), (b, 2)] icon dot\nstep 1: draw c', DRAFTS
    )
    assert scene is None
    assert [(p.code, p.message) for p in problems] == [
        ("setting_type", "c's group a holds a list; a count is one number")
    ]


def test_an_append_past_the_list_cap_is_over_cap_at_its_motion() -> None:
    moves = ["enqueue q, b"] * THEME.caps.list_length
    stages = " then ".join("; ".join(moves[i : i + 8]) for i in range(0, len(moves), 8))
    text = BASE + "q = queue items [a]\nstep 1: draw ax; draw q\nstep 2: " + stages
    first = errors(text)[0]
    assert (first.code, first.line) == ("over_cap", 5)


def test_pipeline_stays_within_the_work_caps() -> None:
    def refused(count: int) -> list[tuple[str, int]]:
        stages = ", ".join(f"s{n}" for n in range(count))
        text = f"link = pipeline nodes [{stages}]\nstep 1: draw link"
        return [(p.code, p.line) for p in compiled(text, DRAFTS)[1] if p.severity == "error"]

    assert refused(2) == []
    assert refused(6) == []
    assert refused(1) == [("stage_count", 1)]
    assert refused(7) == [("stage_count", 1)]
    assert refused(THEME.caps.list_length + 1) == [("over_cap", 1)]


def test_a_pipeline_stage_shaped_like_source_is_refused() -> None:
    text = "link = pipeline nodes [request, parse_request]\nstep 1: draw link"
    problems = [p for p in compiled(text, DRAFTS)[1] if p.severity == "error"]
    assert [(p.code, p.line) for p in problems] == [("source_shape", 1)]


def test_a_cycle_joins_three_to_six_stages_each_named_once() -> None:
    def cycle(count: int) -> str:
        stages = ", ".join(f"s{n}" for n in range(count))
        return f"c = cycle nodes [{stages}]\nstep 1: draw c"

    assert drafted(cycle(3)) == []
    assert drafted(cycle(6)) == []
    for count in (0, 2, 7):
        message = f"a cycle joins 3 to 6 stages; this one has {count}"
        assert drafted(cycle(count)) == [("stage_count", message)]
    assert [code for code, _ in drafted(cycle(THEME.caps.list_length + 1))] == ["over_cap"]
    twice = "c = cycle nodes [seed, flower, seed]\nstep 1: draw c"
    assert drafted(twice) == [("duplicate_stage", "seed is named twice; each stage is named once")]
    pairs = "c = cycle nodes [(seed, 1), (plant, 2), (flower, 3)]\nstep 1: draw c"
    assert drafted(pairs) == [("setting_type", "nodes holds names, such as [a, b]")]
    source = "c = cycle nodes [request, parse_request, reply]\nstep 1: draw c"
    assert [code for code, _ in drafted(source)] == ["source_shape"]


def test_a_pipeline_still_joins_two_stages_beside_the_cycle_rule() -> None:
    text = "link = pipeline nodes [sender, receiver]\nstep 1: draw link"
    assert drafted(text) == []
    message = "a cycle joins 3 to 6 stages; this one has 2"
    loop = "c = cycle nodes [sender, receiver]\nstep 1: draw c"
    assert drafted(loop, CATALOGUE) == [("stage_count", message)]


def test_a_motion_moves_every_target_it_names() -> None:
    scene, problems = compiled(BASE + "step 1: draw ax, f")
    assert problems == []
    assert scene is not None
    assert (scene.snapshots[1]["ax.drawn"], scene.snapshots[1]["f.drawn"]) == (1, 1)
    assert scene.steps[0].stages[0][0].moves == [
        DialMove(dial="ax.drawn", to=1.0),
        DialMove(dial="f.drawn", to=1.0),
    ]


def test_a_shipped_dial_needs_a_range_only_for_a_number() -> None:
    cards = load_catalogue().with_drafts()
    first = compiled(BASE + "d = dial 0.5" + STEP, cards)[1][0]
    assert first.code == "dial_range"
    assert compiled(BASE + "d = dial [a, b]" + STEP, cards)[1] == []


def test_zoom_applies_to_graph_and_containers_only() -> None:
    text = "ax = axes x -3..3 y 0..9 in stage\nstep 1: draw ax\nstep 2: zoom ax"
    problems = compiled(text, CATALOGUE.with_drafts())[1]
    assert [p.code for p in problems] == ["wrong_target"]
    assert "zoom" in problems[0].message
    assert "axes" in problems[0].message


def test_a_zoom_needs_its_region_to_itself() -> None:
    cards = CATALOGUE.with_drafts()
    graph = "g = graph nodes [a, b, c] edges [(a, b), (b, c)] in stage\n"
    steps = "step 1: draw g\nstep 2: write m\nstep 3: zoom g"
    _, problems = compiled(graph + 'm = math "x + 1" below g\n' + steps, cards)
    assert [(p.code, p.line) for p in problems] == [("zoom_shared", 5)]
    assert problems[0].message == (
        "zoom g fills region stage, which also holds m; "
        "move them to another region or drop the zoom"
    )
    side = compiled("board side\n" + graph + 'm = math "x + 1" in side\n' + steps, cards)
    assert side[0] is not None
    assert side[1] == []
    tank = (
        'jar = containers capacity 100 level "40" in stage\n'
        "fill = flow into jar rate 6\n"
        "drain = flow from jar rate 2\n"
        "step 1: draw jar; draw fill; draw drain\n"
        "step 2: zoom jar"
    )
    flows = compiled(tank, cards)
    assert flows[0] is not None
    assert flows[1] == []


def test_a_zoom_ignores_an_iterate_in_its_region() -> None:
    text = (
        "g = graph nodes [a, b, c] edges [(a, b), (b, c)] in stage\n"
        'xs = iterate from 9.5 next "x - 1" count 10\n'
        "step 1: draw g\n"
        "step 2: zoom g"
    )
    scene, problems = compiled(text, CATALOGUE.with_drafts())
    assert scene is not None
    assert problems == []


def test_a_tex_problem_carries_the_card_example() -> None:
    first = errors(BASE + r'm = math "\foo"' + STEP)[0]
    assert (first.code, first.example) == ("tex", CARDS.blocks["math"].example)


def test_a_script_with_only_a_warning_still_compiles() -> None:
    scene, problems = compiled(BASE + 'g = plot "sqrt(x)" on ax' + STEP)
    assert scene is not None
    assert [(p.severity, p.code, p.line) for p in problems] == [("warning", "plot_domain", 3)]


def test_a_scene_of_dials_alone_is_empty() -> None:
    scene, problems = compiled("k = dial 0 range 0..7 by 1\nstep 1: walk k")
    assert scene is None
    assert [p.code for p in problems] == ["empty_scene"]


def test_a_setting_written_twice_is_an_error() -> None:
    first = errors(BASE + 'g = plot "x" on ax on ax' + STEP)[0]
    assert (first.code, first.line) == ("duplicate_setting", 3)


def test_quick_check_is_the_problem_list_of_compile() -> None:
    script = parsed(DESCENT)
    assert quick_check(script, CARDS, THEME) == compile_scene(script, CARDS, THEME)[1]


def test_compile_draft_returns_the_scene_composition_refuses() -> None:
    script = parsed(FACTS)
    scene, problems = compile_draft(script, CATALOGUE, THEME)
    assert isinstance(scene, SceneData)
    found = {p.code for p in problems if p.severity == "error"}
    assert {"one_idea", "accent_focus", "unused_live"} <= found
    assert compile_scene(script, CATALOGUE, THEME) == (None, problems)
    broken = parsed(BASE + "step 1: dance ax")
    drafted, refused = compile_draft(broken, CATALOGUE, THEME)
    assert drafted is None
    assert refused
    assert compile_scene(broken, CATALOGUE, THEME) == (None, refused)


def test_an_unapproved_kind_is_unknown_to_a_build_and_known_to_drafts() -> None:
    plot = CARDS.blocks["plot"].model_copy(update={"approved": False})
    cards = CARDS.model_copy(update={"blocks": {**CARDS.blocks, "plot": plot}})
    assert CARDS.blocks["plot"].approved
    text = BASE + "step 1: draw ax"
    assert compiled(text, cards)[1][0].code == "unknown_kind"
    assert compiled(text, cards.with_drafts())[0] is not None


@pytest.mark.parametrize(
    "text",
    [
        "`main`",
        "call main()",
        "the learning_rate knob",
        "learnRate",
        "self.x grows",
        "src/Makefile",
        "see ./run",
        "~/notes",
        "open tutor/app.py",
        "line 42 of app.py",
    ],
)
def test_source_shaped_text_is_refused(text: str) -> None:
    first = source_problems(text, 1, 1)[0]
    assert (first.severity, first.code) == ("error", "source_shape")


@pytest.mark.parametrize(
    "text",
    ["x_k", "f(x)", "e.g. a bowl", "km/h", "the main idea", "rate 0.9", "step 3 of 5", "x^2 + 1"],
)
def test_concept_text_passes(text: str) -> None:
    assert source_problems(text, 1, 1) == []


@dataclass
class Live:
    scene: SceneData | None
    dials: dict[str, DialValue]
    handed: str | None = None
    drawn: dict[str, SceneObject] = field(default_factory=dict)


def live(handed: str | None = None, drawn: dict[str, SceneObject] | None = None) -> Live:
    scene, _ = compiled(DESCENT)
    assert scene is not None
    dials = {dial.name: dial.value for dial in scene.dials}
    return Live(scene=scene, dials=dials, handed=handed, drawn=drawn or {})


EXCERPT = block(
    "excerpt",
    "text",
    "c = excerpt of @r1",
    props=DOT,
    live_drawable=True,
    settings=[spec("of", "source", kinds=["lines"], required=True)],
)
SOURCE_CARDS = CARDS.model_copy(update={"blocks": {**CARDS.blocks, "excerpt": EXCERPT}})


@dataclass
class Binder:
    source: str = "lines"

    def bind(self, slot: SourceRefSlot) -> BoundRef | None:
        return BoundRef(id=slot.id, source=self.source) if slot.id == "r1" else None


def tag_code(
    text: str, state: Live, cards: Catalogue = CARDS, refs: Binder | None = None
) -> str | None:
    tag = parse_tag(text)
    assert not isinstance(tag, LineError), tag
    problem = check_tag(tag, state, cards, THEME, refs)
    if problem is None:
        return None
    assert (problem.severity, problem.line) == ("error", 1)
    assert problem.message
    return problem.code


TAGS = [
    ("set lr 0.5", None),
    ("set lr 0.5 over clause", None),
    ("set lr 2", "out_of_range"),
    ("set d_k 3", "not_live"),
    ("set mu 1", "unknown_dial"),
    ("point d_p", None),
    ("point zz", "unknown_name"),
    ("look ax", None),
    ("hand lr", None),
    ("take lr", "not_handed"),
    ("orbit", "no_3d"),
    ("draw q = point on f at 1.5", None),
    ("draw q = tangent of f at d_p", "not_drawable"),
    ("draw f = point on f at 1", "duplicate_name"),
    ("draw q = point on f at @r1", "setting_type"),
    ("draw q = point on zz at 1", "unknown_name"),
    ("clear q", "not_a_drawing"),
    ("step 2", None),
    ("scene 2", None),
]


@pytest.mark.parametrize(("text", "code"), TAGS, ids=[case[0] for case in TAGS])
def test_a_tag_is_checked_against_the_live_view(text: str, code: str | None) -> None:
    assert tag_code(text, live()) == code


def test_a_handed_dial_refuses_set_and_a_second_hand_and_accepts_take() -> None:
    state = live(handed="lr")
    assert tag_code("set lr 0.5", state) == "owned"
    assert tag_code("hand lr", state) == "owned"
    assert tag_code("take lr", state) is None


def test_the_blank_board_takes_drawings_and_nothing_that_needs_a_scene() -> None:
    blank = Live(scene=None, dials={})
    assert tag_code("set lr 0.5", blank) == "blank_board"
    assert tag_code("orbit", blank) == "no_3d"
    assert tag_code('draw q = math "a + b"', blank) is None


def test_a_drawing_already_sent_can_be_pointed_at_and_cleared() -> None:
    q = SceneObject(
        name="q", kind="point", region="stage", settings={}, props=["q.opacity"], major=False
    )
    state = live(drawn={"q": q})
    assert tag_code("point q", state) is None
    assert tag_code("clear q", state) is None
    assert tag_code("draw q = point on f at 1", state) == "duplicate_name"


def test_a_source_setting_is_refused_in_a_prepared_scene() -> None:
    _, problems = compiled(BASE + "c = excerpt of f\nstep 1: draw ax", SOURCE_CARDS)
    assert problems[0].code == "source_unbound"


def test_a_source_slot_needs_a_binder_that_knows_its_id() -> None:
    state = live()
    assert tag_code("draw c = excerpt of @r1", state, SOURCE_CARDS) == "source_unbound"
    assert tag_code("draw c = excerpt of @r1", state, SOURCE_CARDS, Binder()) is None
    assert tag_code("draw c = excerpt of @r2", state, SOURCE_CARDS, Binder()) == "source_unbound"


def test_a_bound_source_must_be_a_kind_the_setting_takes() -> None:
    state = live()
    assert tag_code("draw c = excerpt of @r1", state, SOURCE_CARDS, Binder("path")) == (
        "setting_type"
    )
    assert tag_code("draw c = excerpt of @r1", state, SOURCE_CARDS, Binder("lines")) is None


def test_a_dial_is_never_drawn_even_when_its_card_says_so() -> None:
    dial = CARDS.blocks["dial"].model_copy(update={"live_drawable": True})
    cards = CARDS.model_copy(update={"blocks": {**CARDS.blocks, "dial": dial}})
    assert tag_code("draw w = dial 0.5 range 0..1", live(), cards) == "not_drawable"


def test_compile_drawing_is_the_draw_tags_declaration_step() -> None:
    tag = parse_tag("draw c = excerpt of @r1")
    assert isinstance(tag, DrawTag), tag
    drawn = compile_drawing(tag.declaration, live(), SOURCE_CARDS, THEME, Binder())
    assert isinstance(drawn, SceneObject), drawn
    assert drawn.settings["of"] == BoundRef(id="r1", source="lines")
    unbound = compile_drawing(tag.declaration, live(), SOURCE_CARDS, THEME)
    assert isinstance(unbound, Problem)
    assert unbound.code == "source_unbound"


CODE = "(d) => [{ kind: 'stroke', role: 'primary', points: [[0, 0], [4, d.a]] }]"
CUSTOM_LINE = f'wave = custom reads [t, a] size (4, 2) code "{CODE}"'
CUSTOM_SCENE = f"""t = dial 0 range 0..1
a = dial 1 range 0..2
{CUSTOM_LINE}
step 1: draw wave
"""
MOTION = Path(__file__).resolve().parent.parent / "tutor" / "motion"


def _errors(text: str, theme: Theme = THEME) -> list[str]:
    found = quick_check(parsed(text), CARDS.with_custom(), theme)
    return [p.render() for p in found if p.severity == "error"]


def test_the_shared_custom_scene_is_clean() -> None:
    assert _errors(CUSTOM_SCENE) == []


def test_a_custom_block_is_unknown_unless_custom_pieces_are_offered() -> None:
    found = quick_check(parsed(CUSTOM_SCENE), CARDS, THEME)
    assert "unknown_kind" in [p.code for p in found if p.severity == "error"]


def test_a_custom_block_reads_at_most_two_dials() -> None:
    found = _errors(CUSTOM_SCENE.replace("reads [t, a]", "reads [t, a, t]"))
    assert any("wave" in error and "two" in error for error in found), found


def test_a_custom_block_declares_a_positive_preferred_size() -> None:
    found = _errors(CUSTOM_SCENE.replace("size (4, 2)", "size (4, 0)"))
    assert any("size" in error for error in found), found


def test_a_custom_block_reads_only_declared_dials() -> None:
    found = _errors(CUSTOM_SCENE.replace("reads [t, a]", "reads [zeta]"))
    assert any("zeta" in error for error in found), found


def test_a_scene_holds_at_most_one_custom_piece() -> None:
    second = CUSTOM_LINE.replace("wave =", "wave2 =")
    found = _errors(CUSTOM_SCENE.replace("step 1:", f"{second}\nstep 1:"))
    assert any("one custom" in error for error in found), found


def test_custom_code_over_the_theme_cap_is_a_problem() -> None:
    limits = THEME.custom.model_copy(update={"max_code_chars": 40})
    found = _errors(CUSTOM_SCENE, THEME.model_copy(update={"custom": limits}))
    assert any("code" in error for error in found), found


def test_a_custom_piece_is_never_a_live_tag() -> None:
    tag = parse_tag(f'draw wave = custom reads [a] size (4, 2) code "{CODE}"')
    assert isinstance(tag, DrawTag), tag
    problem = check_tag(tag, Live(scene=None, dials={}), CARDS.with_custom(), THEME)
    assert problem is not None
    assert problem.code == "not_drawable"


def test_the_library_never_executes_text() -> None:
    pattern = re.compile(r"(?<![\w.])(?:exec|eval|compile)\s*\(|\bimportlib\b")
    for path in sorted(MOTION.glob("*.py")):
        assert pattern.search(path.read_text()) is None, path.name


MOVED = """board side
ax = axes x -3..3 y 0..9 in stage
f = plot "x^2" on ax
lr = dial 0.1 range 0.05..0.5
xs = iterate from 2 next "x - lr*2*x" count 2
k = dial 0 range 0..1 by 1
{point}
t = tangent of f at p
{extra}
step 1: draw ax; draw f; pop p; draw t
step 2: walk k; highlight t
"""


def moved(point: str = "p = point on f at xs[k]", extra: str = "") -> Script:
    return parsed(MOVED.format(point=point, extra=extra))


def settings_of(script: Script, name: str) -> dict[str, object]:
    scene, problems = compile_scene(script, CATALOGUE, THEME)
    assert scene is not None, problems
    return next(o.settings for o in scene.objects if o.name == name)


def slot_problems(script: Script) -> list[Problem]:
    return [p for p in compile_scene(script, CATALOGUE, THEME)[1] if p.code == "label_slot"]


def test_a_label_slot_reads_its_owner() -> None:
    script = moved('p = point on f at 1.5 label "x = {x}"')
    label = settings_of(script, "p")["label"]
    assert isinstance(label, LiveText)
    assert label.parts == ["x = ", Readout(name="x", owner="p")]
    [declaration] = [d for d in script.declarations if d.name == "p"]
    [setting] = [s for s in declaration.settings if s.key == "label"]
    assert isinstance(setting.value, Text)
    assert setting.value.text == "x = {x}"


def test_a_label_block_slot_reads_the_object_it_is_on() -> None:
    script = moved(extra='s = label "slope {slope}" on t')
    value = settings_of(script, "s")["value"]
    assert isinstance(value, LiveText)
    assert value.parts == ["slope ", Readout(name="slope", owner="t")]


def test_a_dial_slot_reads_a_free_dial() -> None:
    script = moved('p = point on f at 1.5 label "learning rate {lr}"')
    label = settings_of(script, "p")["label"]
    assert isinstance(label, LiveText)
    assert label.parts == ["learning rate ", Readout(name="lr", owner=None)]


def test_a_slot_that_is_neither_is_refused() -> None:
    script = moved('p = point on f at 1.5 label "x = {slope}"')
    [declaration] = [d for d in script.declarations if d.name == "p"]
    [setting] = [s for s in declaration.settings if s.key == "label"]
    [problem] = slot_problems(script)
    assert (problem.severity, problem.line, problem.column) == (
        "error",
        setting.value.line,
        setting.value.column,
    )
    assert problem.message == (
        "the label of p shows {slope}; in braces write x, y or a free dial's name"
    )
    graphed = parsed(
        'g = graph nodes [a, b] edges [(a, b)] label "{k2}"\nk = dial 0 range 0..1\nstep 1: draw g'
    )
    [problem] = slot_problems(graphed)
    assert problem.message == "the label of g shows {k2}; in braces write a free dial's name"
    [problem] = slot_problems(moved('p = point on f at 1.5 label "{xs}"'))
    assert (
        problem.message == "the label of p shows {xs}; in braces write x, y or a free dial's name"
    )


def test_braces_around_no_name_stay_text() -> None:
    label = settings_of(moved('p = point on f at 1.5 label "x_{1}"'), "p")["label"]
    assert label == Text(text="x_{1}", line=label.line, column=label.column)


def test_five_slots_are_refused() -> None:
    [problem] = slot_problems(moved('p = point on f at 1.5 label "{x}{y}{x}{y}{x}"'))
    assert problem.message == "the label of p shows 5 values; a label shows at most 4"


def test_a_tangent_slot_reads_its_point_and_systems_read_themselves() -> None:
    tangent = settings_of(moved(extra='s = label "at {x}" on t'), "s")["value"]
    assert isinstance(tangent, LiveText)
    assert tangent.parts == ["at ", Readout(name="x", owner="p")]
    tank = parsed(
        'jar = containers capacity 100 level 40 label "{level} of {capacity}"\n'
        "r = dial 6 range 0..10\n"
        'fill = flow into jar rate r label "{rate} per hour"\n'
        "step 1: draw jar then draw fill\n"
        "step 2: turn r to 8"
    )
    jar, fill = (settings_of(tank, name)["label"] for name in ("jar", "fill"))
    assert isinstance(jar, LiveText) and isinstance(fill, LiveText)
    assert jar.parts == [
        Readout(name="level", owner="jar"),
        " of ",
        Readout(name="capacity", owner="jar"),
    ]
    assert fill.parts == [Readout(name="rate", owner="fill"), " per hour"]


def test_a_label_on_a_refused_tangent_is_refused_not_raised() -> None:
    script = parsed(
        'ax = axes x -3..3 y 0..9 in stage\nf = plot "x^2" on ax\nt = tangent of f at ax\n'
        's = label "slope 0.7" on t\nstep 1: draw ax; draw f; draw t'
    )
    scene, problems = compile_scene(script, CATALOGUE, THEME)
    assert scene is None
    assert [(p.code, p.line) for p in problems if p.severity == "error"] == [("wrong_kind", 3)]


def test_a_label_on_a_refused_owner_is_not_judged_for_slots() -> None:
    script = parsed(
        MOVED.replace("of f at p", "of f at ax").format(
            point="p = point on f at xs[k]", extra='s = label "slope {slope}" on t'
        )
    )
    scene, problems = compile_scene(script, CATALOGUE, THEME)
    assert scene is None
    assert [(p.code, p.line) for p in problems] == [("wrong_kind", 8)]


def test_a_label_block_slot_on_a_good_owner_is_still_judged() -> None:
    [problem] = slot_problems(moved(extra='s = label "{k2}" on t'))
    assert problem.message == (
        "the label of t shows {k2}; in braces write slope, x, y or a free dial's name"
    )


TEX_BROKEN = [
    (
        r"""board side
eq = math "G = r_0 + \gamma r_1" in side
lr = dial 0.9 range 0..1 by 0.05
gl = label "\gamma = {lr}" on eq
step 1: write eq; write gl""",
        r"gl's label holds TeX \gamma; a label draws its text as written",
    ),
    (
        r"""ax = axes x -3..3 y -1..9
f = plot "x^2" on ax
name = label "\alpha" on f
step 1: draw ax; draw f; write name""",
        r"name's label holds TeX \alpha; a label draws its text as written",
    ),
    (
        r"""ax = axes x -3..3 y -1..9
f = plot "x^2" on ax label "\psi = x^2"
step 1: draw ax; draw f""",
        r"f's label holds TeX \psi; a label draws its text as written",
    ),
]

LABEL_EXAMPLES = [
    """ax = axes x 0..3 y 0..1.5
f = plot "1" on ax color primary label "flat wave"
bad = label "X rejected" on f color warning
step 1: draw ax; draw f
step 2: write bad""",
    r"""board side
rewards = bars items [(r0, -1), (r1, -1), (r2, 10)] range -2..11 label "rewards"
eq = math "G = r_0 + \gamma r_1 + \gamma^2 r_2" in side
lr = dial 0.9 range 0..1 by 0.05
gl = label "gamma = {lr}" on eq
step 1: draw rewards
step 2: write eq; write gl""",
    """ax = axes x -1..3 y -1..3
p = point on ax at "(1, 1)" label "(1,1)" color primary
u = vector on ax from (1, 1) to (1.71, 1.71) label "u = (0.71, 0.71)" color highlight
east = label "u = (1,0) east" on p
north = label "u = (0,1) north" on p
step 1: draw ax; pop p; draw u
step 2: write east; write north""",
    """board full
ax = axes x -3..3 y -1..9
f = plot "x^2" on ax color primary
name = label "a parabola" on f
step 1: draw ax; draw f
step 2: write name""",
]


def catalogue_errors(text: str) -> list[Problem]:
    return [p for p in quick_check(parsed(text), CATALOGUE, THEME) if p.severity == "error"]


@pytest.mark.parametrize(("text", "problem"), TEX_BROKEN, ids=["block", "bare", "caption"])
def test_a_label_refuses_tex_source(text: str, problem: str) -> None:
    found = catalogue_errors(text)
    [tex] = [p for p in found if p.code == "label_tex"]
    assert problem in tex.message
    assert tex.message.endswith(
        "so set a formula as a math block below or beside it, or write the letter as a word, "
        "such as gamma"
    )
    assert tex.example == r'gl = math "\gamma = 0.9" below eq'
    assert [p.code for p in found if p.code == "label_slot"] == []


def test_a_label_takes_plain_words_and_readouts() -> None:
    for text in LABEL_EXAMPLES:
        assert catalogue_errors(text) == [], text
    prose = "board side\n" r'n = prose "\gamma is the discount" in side' "\nstep 1: write n"
    callout = (
        "board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15\n"
        r'best = callout "\gamma wins" on gains at split_b side above'
        "\nstep 1: draw gains\nstep 2: draw best"
    )
    for text in (prose, callout):
        assert "label_tex" not in [p.code for p in quick_check(parsed(text), CATALOGUE, THEME)]


def test_label_tex_stays_within_the_tag_cap() -> None:
    head, tail = 'draw gl = label "', r'\gamma" on f'
    exact = head + "a" * (TAG_MAX_CHARS - len(head) - len(tail)) + tail
    assert len(exact) == TAG_MAX_CHARS
    assert tag_code(exact, live(), CATALOGUE) == "label_tex"
    assert tag_code(exact.replace(r"\gamma", "gamma"), live(), CATALOGUE) is None
    longer = parse_tag(head + "a" + exact[len(head) :])
    assert isinstance(longer, LineError)
    assert str(TAG_MAX_CHARS) in longer.problem


def drafted(text: str, cards: Catalogue = DRAFTS) -> list[tuple[str, str]]:
    return [(p.code, p.message) for p in compiled(text, cards)[1] if p.severity == "error"]


def test_vector_stays_within_the_work_caps() -> None:
    def text(tip: list[str]) -> str:
        pair = ", ".join(tip)
        return f"ax = axes x -3..3 y -2..2\nv = vector on ax to ({pair})\nstep 1: draw ax; draw v"

    assert drafted(text(["3", "2"])) == []
    two = [("setting_type", "to takes two numbers such as (3, 1)")]
    assert drafted(text(["9", "9", "9"])) == two
    assert drafted(text(["9"] * THEME.caps.list_length)) == two
    past = drafted(text(["9"] * (THEME.caps.list_length + 1)))
    assert [code for code, _ in past] == ["over_cap"]


VECTORS = [
    (
        'ax = axes x -1..4 y -1..4\na = vector on ax to (3, 1) label "first column" color primary\n'
        'b = vector on ax to (1, 2) label "second column"\n'
        "step 1: draw ax\nstep 2: draw a\nstep 3: draw b then highlight a"
    ),
    (
        'ax = axes x -3..3 y -2..2\np = point on ax at "(-3, -2)" label "start"\n'
        'v = vector on ax from (-3, -2) to (3, 2) label "v"\n'
        "step 1: draw ax; pop p; draw v then highlight v"
    ),
    (
        'ax = axes x -3..3 y -2..2\np = point on ax at "(3, 2)" label "start"\n'
        'v = vector on ax from (3, 2) to (-3, -2) label "v"\nstep 1: draw ax; pop p; draw v'
    ),
    (
        'ax = axes x -1..4 y -1..4\na = vector on ax to (2, 1) label "a"\n'
        'b = vector on ax from (2, 1) to (3, 3) label "b"\n'
        's = vector on ax to (3, 3) label "a + b" color highlight\n'
        "step 1: draw ax; draw a\nstep 2: draw b\nstep 3: draw s then highlight s"
    ),
    (
        'ax = axes x -2..2 y -1..4\nf = plot "x^2" on ax\np = point on f at 1.5\n'
        'move = vector on ax from (1.5, 2.25) to (0.5, 2.25) label "step" color accent\n'
        "step 1: draw ax; draw f\nstep 2: pop p\nstep 3: draw move then highlight move"
    ),
    (
        "board side\nax = axes x -3..3 y -3..3 in stage\n"
        'B = matrix_grid items [[-1, 0], [0, 1]] label "B" in side\n'
        'v = vector on ax to (0, 2) label "v = B v" color primary\n'
        'w = vector on ax to (2, 0) label "w" color primary\n'
        'bw = vector on ax to (-2, 0) label "B w" color accent\n'
        "step 1: draw ax; draw B\nstep 2: draw v\nstep 3: draw w then draw bw"
    ),
]


@pytest.mark.parametrize("text", VECTORS)
def test_a_vector_scene_passes_with_no_warning(text: str) -> None:
    assert compiled(text, CATALOGUE)[1] == []


def test_a_vector_tail_starts_at_the_origin_another_tip_or_something_its_axes_hold() -> None:
    loose = (
        "board side\nax = axes x 0..4 y 0..4 in stage\n"
        'a1 = array items [1, 7, 5] label "file 1" in side\n'
        'v1 = vector on ax from (1, 3) to (1, 1) label "sequential merge"\n'
        "step 1: draw ax; draw a1\nstep 2: draw v1"
    )
    message = (
        "v1's tail (1, 3) is neither the origin nor another vector's tip, and ax holds nothing "
        "else for it to start from; put a point there, or point at an object with callout"
    )
    assert drafted(loose) == [("loose_tail", message)]
    held = loose.replace("in side\n", 'in side\np = point on ax at "(1, 3)"\n')
    assert drafted(held) == []
    other = loose.replace("in side\n", "in side\nbx = axes x 0..4 y 0..4 in stage\n")
    assert drafted(other.replace("\nv1", "\nu = vector on bx to (1, 3)\nv1")) == drafted(loose)
    assert drafted(loose.replace("\nv1", "\nu = vector on ax to (1, 3)\nv1")) == []


@pytest.mark.parametrize(
    ("text", "step"),
    [
        (
            (
                'ax = axes x -1..4 y -1..4\ncat = prose "CAT"\n'
                'arr = vector on ax from (1, 1) to (1, 0) label "substitute"\n'
                "step 1: write cat\nstep 2: draw arr"
            ),
            2,
        ),
        (
            "ax = axes x -3..3 y -2..2\nv = vector on ax to (1, 1)\nstep 1: draw v\nstep 2: draw ax",
            1,
        ),
    ],
)
def test_a_vector_is_drawn_no_earlier_than_its_axes(text: str, step: int) -> None:
    name = "v" if "\nv =" in text else "arr"
    message = (
        f"{name} is drawn in step {step} before ax, the axes it sits on, is drawn; "
        "draw ax in that step or earlier"
    )
    assert ("drawn_early", message) in drafted(text)


def test_a_vector_and_its_axes_drawn_in_one_step_pass_in_either_order() -> None:
    head = "ax = axes x -3..3 y -2..2\nv = vector on ax to (1, 1)\n"
    assert drafted(f"{head}step 1: draw ax; draw v") == []
    assert drafted(f"{head}step 1: draw v; draw ax") == []
    assert drafted(f"{head}step 1: draw v then draw ax") == []
    assert drafted(f"keep ax from previous\n{head}step 1: draw v") == []


def test_two_vectors_on_one_spot_warn_and_still_admit() -> None:
    text = (
        'ax = axes x -3..3 y -3..3\nv = vector on ax to (0, 2) label "v"\n'
        'bv = vector on ax to (0, 2) label "B v" color accent\n'
        "step 1: draw ax\nstep 2: draw v; draw bv"
    )
    scene, problems = compiled(text, CATALOGUE)
    assert scene is not None, problems
    message = (
        "bv has the same tail and tip as v, so one arrow hides the other; draw it once with one "
        "label, such as 'v = B v'"
    )
    assert [(p.severity, p.code, p.message) for p in problems] == [
        ("warning", "same_arrow", message)
    ]
    stacked = text.replace('on ax to (0, 2) label "B', 'on ax from (0, 2) to (0, 0.5) label "B')
    assert compiled(stacked, CATALOGUE)[1] == []


@pytest.mark.parametrize("text", GROWN["point_on"].examples)
def test_a_point_on_axes_passes_under_the_shipped_catalogue(text: str) -> None:
    assert drafted(text, CATALOGUE) == []


@pytest.mark.parametrize(("text", "expected"), GROWN["point_on"].broken)
def test_a_point_on_axes_names_its_problem(text: str, expected: str) -> None:
    found = [message for _, message in drafted(text)]
    assert any(expected in message for message in found), found


def test_a_point_outside_its_axes_names_their_ranges_and_the_dial_that_moved_it() -> None:
    fixed = 'ax = axes x 0..4 y 0..3\np = point on ax at "(4.5, 1)"\nstep 1: draw ax; pop p'
    turned = fixed.replace('"(4.5, 1)"', '"(t, 1)"').replace("\np", "\nt = dial 2 range 0..5\np")
    whose = "p's at puts it outside ax, whose x runs 0..4 and y 0..3"
    assert drafted(fixed) == [("outside", whose)]
    assert drafted(turned) == [("outside", f"{whose} at t = 5")]


def test_a_point_on_a_plot_refuses_a_pair() -> None:
    text = (
        'ax = axes x 0..4 y 0..3\nf = plot "x/2" on ax\np = point on f at "(1, 0.5)"\n'
        "step 1: draw ax; draw f; pop p"
    )
    assert drafted(text, CATALOGUE) == [
        ("setting_type", "p sits on a plot, so at takes one x such as 0.5")
    ]


def test_point_on_stays_within_the_work_caps() -> None:
    def text(at: str) -> str:
        return f'ax = axes x 0..4 y 0..3\np = point on ax at "{at}"\nstep 1: draw ax; pop p'

    assert drafted(text("(4, 3)")) == []
    assert drafted(text("(9, 9, 9)")) == [
        ("setting_type", 'p sits on axes, so at takes a pair such as "(1, 2)"')
    ]
    ones = "*".join(["1"] * 8)
    first = "*".join([f"({ones})"] * 9)
    full, past = f"({first}, abs({ones}))", f"({first}, {ones}*1)"
    assert size(parse_expr(full)) == THEME.caps.expr_nodes
    assert size(parse_expr(past)) == THEME.caps.expr_nodes + 1
    assert drafted(text(full)) == []
    assert [code for code, _ in drafted(text(past))] == ["over_cap"]


def test_a_live_point_on_axes_outside_them_is_refused() -> None:
    board = "ax = axes x 0..4 y 0..3\nt = dial 1 range 0..5\nstep 1: draw ax"
    scene, _ = compiled(board, DRAFTS)
    assert scene is not None
    turned = Live(scene=scene, dials={**{d.name: d.value for d in scene.dials}, "t": 4.5})

    def drawn(at: str, cards: Catalogue, state: Live = turned) -> Problem | None:
        tag = parse_tag(f'draw p = point on ax at "{at}"')
        assert isinstance(tag, DrawTag), tag
        return check_tag(tag, state, cards, THEME)

    whose = "p's at puts it outside ax, whose x runs 0..4 and y 0..3"
    for at in ["(4.5, 1)", "(1, -0.5)", "(t, 1)"]:
        problem = drawn(at, DRAFTS)
        assert problem is not None and (problem.code, problem.message) == ("outside", whose), at
    at_rest = Live(scene=scene, dials={d.name: d.value for d in scene.dials})
    assert drawn("(t, 1)", DRAFTS, at_rest) is None
    for at in ["(4, 3)", "(0, 0)"]:
        assert drawn(at, DRAFTS) is None


def test_a_live_point_on_axes_reads_the_iterates_it_needs_at_the_live_values() -> None:
    board = (
        'ax = axes x 0..4 y 0..3\nlr = dial 0.5 range 0..1\nxs = iterate from 4 next "x - lr*x" '
        'count 3\nys = iterate from 1 next "x + xs[0]" count 3\nk = dial 0 range 0..2 by 1\n'
        "step 1: draw ax"
    )
    scene, _ = compiled(board, DRAFTS)
    assert scene is not None

    def drawn(at: str, k: float) -> tuple[str, str] | None:
        tag = parse_tag(f'draw p = point on ax at "{at}"')
        assert isinstance(tag, DrawTag), tag
        state = Live(scene=scene, dials={**{d.name: d.value for d in scene.dials}, "k": k})
        problem = check_tag(tag, state, DRAFTS, THEME)
        return problem and (problem.code, problem.message)

    assert drawn("(1, ys[k])", 0) is None
    whose = "p's at puts it outside ax, whose x runs 0..4 and y 0..3"
    assert drawn("(1, ys[k])", 2) == ("outside", whose)
    assert drawn("(xs[k], 1/(k - 1))", 1) == ("domain", "p's at leaves its domain")


PROSE = """board side
lr = dial 0.3 range 0.05..0.9 by 0.05{live}
m = math "x_{{k+1}} = x_k - \\alpha g" in side
stride = prose "{text}" beside m
step 1: write m
step 2: write stride; turn lr to 0.5
"""


def prose_scene(text: str, live: str = "") -> tuple[SceneData | None, list[Problem]]:
    return compiled(PROSE.format(text=text, live=live), DRAFTS)


def test_a_prose_slot_reads_a_free_dial() -> None:
    scene, problems = prose_scene("step size {lr}")
    assert scene is not None, problems
    value = next(o.settings["value"] for o in scene.objects if o.name == "stride")
    assert isinstance(value, LiveText)
    assert value.parts == ["step size ", Readout(name="lr", owner=None)]
    plain = prose_scene("step size x_{1}")[0]
    assert plain is not None
    value = next(o.settings["value"] for o in plain.objects if o.name == "stride")
    assert isinstance(value, Text)


def test_a_prose_slot_names_only_a_free_dial() -> None:
    problems = [p for p in prose_scene("at {x} and {m}")[1] if p.code == "label_slot"]
    assert [p.message for p in problems] == [
        "the label of stride shows {x}; in braces write a free dial's name",
        "the label of stride shows {m}; in braces write a free dial's name",
    ]
    [problem] = [p for p in prose_scene("{lr}{lr}{lr}{lr}{lr}")[1] if p.code == "label_slot"]
    assert problem.message == "the label of stride shows 5 values; a label shows at most 4"


def test_a_live_dial_read_by_a_shown_prose_line_moves_something() -> None:
    codes = [p.code for p in prose_scene("step size {lr}", " live")[1]]
    assert "unused_live" not in codes
    codes = [p.code for p in prose_scene("step size", " live")[1]]
    assert "unused_live" in codes


def test_brace_stays_within_the_work_caps() -> None:
    def text(spanned: list[str]) -> str:
        return (
            f"{BASE}a = point on f at 1\nb = point on f at 2\n"
            f"d = brace between ({', '.join(spanned)})\nstep 1: draw ax; draw f; draw d"
        )

    assert drafted(text(["a", "b"])) == []
    assert drafted(text(["a", "b", "nowhere"])) == [
        ("over_cap", "between holds 3 items; a brace spans exactly two points")
    ]
    past = drafted(text([f"q{n}" for n in range(THEME.caps.list_length + 1)]))
    assert [code for code, _ in past] == ["over_cap"]
    assert "a brace spans" not in past[0][1]


def test_array_stays_within_the_work_caps() -> None:
    cap = THEME.caps.list_length

    def text(n: int) -> str:
        return f"xs = array items [{', '.join(map(str, range(n)))}]\nstep 1: draw xs"

    assert drafted(text(cap)) == []
    assert [code for code, _ in drafted(text(cap + 1))] == ["over_cap"]


def test_an_array_may_repeat_a_value() -> None:
    assert drafted("xs = array items [5, 5, cat, cat]\nstep 1: draw xs") == []


def test_an_array_cell_named_like_a_source_symbol_is_refused() -> None:
    problems = drafted("xs = array items [cat, learning_rate]\nstep 1: draw xs")
    assert [code for code, _ in problems] == ["source_shape"]
    assert drafted("xs = array items [cat, page_0]\nstep 1: draw xs") == []


def test_table_stays_within_the_work_caps() -> None:
    def text(rows: int, columns: int, cell: str = '"twelve chars"') -> str:
        row = f"({', '.join([cell] * columns)})"
        return f"t = table items [{', '.join([row] * rows)}]\nstep 1: draw t"

    assert drafted(text(12, 8)) == []
    for wide in (text(13, 8), text(12, 9), text(12, 8, '"thirteen char"')):
        assert [code for code, _ in drafted(wide)] == ["over_cap"]


def test_a_table_cell_named_like_a_source_symbol_is_refused() -> None:
    problems = drafted("t = table items [(x, y), (1, learning_rate)]\nstep 1: draw t")
    assert [code for code, _ in problems] == ["source_shape"]
    assert drafted('t = table items [(x, "y = 2x"), (1, 2)]\nstep 1: draw t') == []


def live_code() -> Catalogue:
    code = DRAFTS.blocks["code"].model_copy(update={"live_drawable": True})
    return DRAFTS.model_copy(update={"blocks": {**DRAFTS.blocks, "code": code}})


@pytest.mark.parametrize("example", GROWN["code"].examples)
def test_the_code_block_takes_only_a_bound_lines_reference(example: str) -> None:
    state, cards, text = live(), live_code(), f"draw {example}"
    assert tag_code(text, state, cards) == "source_unbound"
    assert tag_code(text.replace("@r1", "@r2"), state, cards, Binder()) == "source_unbound"
    assert tag_code(text, state, cards, Binder("path")) == "setting_type"
    assert tag_code(text, state, cards, Binder()) is None


def board_of(text: str) -> Live:
    scene, problems = compiled(text, DRAFTS)
    assert scene is not None, problems
    return Live(scene=scene, dials={dial.name: dial.value for dial in scene.dials})


def test_a_code_panel_takes_the_code_region_or_else_the_board_s_last() -> None:
    tag = parse_tag("draw c = code of @r1")
    assert isinstance(tag, DrawTag), tag
    host = (MOTION / "examples" / "topological_sort.motion").read_text()
    boards = [
        (board_of("board code\nax = axes x -3..3 y 0..9 in stage\nstep 1: draw ax"), "code"),
        (board_of(host), "right"),
        (live(), "side"),
        (Live(scene=None, dials={}), "stage"),
    ]
    for state, region in boards:
        drawn = compile_drawing(tag.declaration, state, live_code(), THEME, Binder())
        assert isinstance(drawn, SceneObject), drawn
        assert drawn.region == region


def test_scatter_stays_within_the_work_caps() -> None:
    cap = THEME.caps.list_length

    def on_axes(pairs: list[str]) -> str:
        return (
            f"ax = axes x 0..{cap} y 0..1\nd = scatter on ax items [{', '.join(pairs)}]\n"
            "step 1: draw d"
        )

    def on_line(numbers: list[str]) -> str:
        return (
            f"nl = number_line x 0..12\nd = scatter on nl items [{', '.join(numbers)}]\n"
            "step 1: draw d"
        )

    assert drafted(on_axes([f"({n}, 1)" for n in range(cap)])) == []
    assert drafted(on_axes(["(99, 99)"] * (cap + 1))) == [
        ("over_cap", f"items holds {cap + 1} items; at most {cap}")
    ]
    assert drafted(on_line(["5"] * 6 + ["3"])) == []
    assert drafted(on_line(["5", "3"] + ["5"] * 6)) == [
        ("stacked", "d stacks 7 dots at 5 on nl; at most 6")
    ]


def test_a_scatter_names_each_dot_outside_its_host_with_the_host_s_ranges() -> None:
    axes = drafted(
        "ax = axes x 0..4 y 0..6\nd = scatter on ax items [(4.5, 1), (1, 1), (0, -0.5)]\n"
        "step 1: draw d"
    )
    assert axes == [
        ("outside", f"d's dot {dot} lies outside ax, whose ranges are x 0..4 and y 0..6")
        for dot in ("(4.5, 1)", "(0, -0.5)")
    ]
    line = drafted("nl = number_line x -2..2\nd = scatter on nl items [-2, 2, 2.5]\nstep 1: draw d")
    assert line == [("outside", "d's dot 2.5 lies outside nl, whose range is -2..2")]


def test_a_scatter_on_axes_refuses_a_repeated_dot_but_not_a_shared_coordinate() -> None:
    def text(items: str) -> str:
        return f"ax = axes x 0..4 y 0..6\nd = scatter on ax items [{items}]\nstep 1: draw d"

    assert drafted(text("(1, 2), (1, 3), (2, 2)")) == []
    assert drafted(text("(1, 2), (3, 4), (1, 2.0), (3, 4), (1, 2)")) == [
        ("duplicate_dot", "d puts two dots at (1, 2)"),
        ("duplicate_dot", "d puts two dots at (3, 4)"),
    ]


def test_a_scatter_item_takes_the_shape_its_host_reads() -> None:
    assert drafted(
        "ax = axes x 0..4 y 0..6\nd = scatter on ax items [(1, 2), 3]\nstep 1: draw d"
    ) == [("setting_type", "on axes each item is a pair of numbers such as (1, 2)")]
    assert drafted(
        "nl = number_line x 0..9\nd = scatter on nl items [3, (1, 2)]\nstep 1: draw d"
    ) == [("setting_type", "on a number line each item is one number")]
    assert drafted("nl = number_line x 0..9\nd = scatter on nl items [3, cat]\nstep 1: draw d") == [
        ("setting_type", "on a number line each item is one number")
    ]


def test_parametric_curve_stays_within_the_work_caps() -> None:
    caps = THEME.caps

    def text(dials: str, value: str, y: str = "-2..2") -> str:
        declared = "".join(f"{name} = dial 1 range 0..1\n" for name in dials)
        return f'ax = axes x -2..2 y {y}\n{declared}c = parametric_curve "{value}" on ax\nstep 1: draw c'

    def pair(dials: str, factors: int, second: str) -> str:
        named = [*dials, *["1"] * (factors - len(dials) - 1), "t"]
        groups = ["*".join(named[i : i + 8]) for i in range(0, factors, 8)]
        return f"({'*'.join(f'({group})' for group in groups)}, {second})"

    full, past = pair("uvw", 79, "-t"), pair("uvw", 80, "t")
    assert size(parse_expr(full)) == caps.expr_nodes
    assert size(parse_expr(past)) == caps.expr_nodes + 1
    assert drafted(text("uvw", full)) == []
    assert drafted(text("uvw", full, "1..2")) == [
        ("outside", "c's curve leaves ax at t = 0, whose x runs -2..2 and y 1..2 at u = 0")
    ]
    assert [code for code, _ in drafted(text("uvw", past, "1..2"))] == ["over_cap"]
    assert (
        12 * caps.curve_samples * caps.expr_nodes
        > caps.work
        >= 9 * caps.curve_samples * caps.expr_nodes
    )
    message = (
        f"c's curve is sampled {caps.curve_samples} times at each of 12 dial settings, "
        f"{caps.expr_nodes} terms each; the work cap is {caps.work}"
    )
    assert drafted(text("uvwk", pair("uvwk", 79, "-t"), "1..2")) == [("over_cap", message)]


def test_a_parametric_curve_value_is_a_pair_of_expressions_in_t() -> None:
    def text(value: str) -> str:
        return f'ax = axes x -2..2 y -2..2\nc = parametric_curve "{value}" on ax\nstep 1: draw c'

    assert drafted(text("(t, 2*t - 1)")) == []
    pair = 'c\'s value takes a pair such as "(cos(2*pi*t), sin(2*pi*t))"'
    for value in ["t", "sin(t) + 1", "(t, t, t)", "1"]:
        assert drafted(text(value)) == [("setting_type", pair)], value


def test_a_parametric_curve_range_runs_from_its_low_up_to_its_high() -> None:
    def text(span: str) -> str:
        return (
            'ax = axes x -2..2 y -2..2\nc = parametric_curve "(t, 0)" on ax '
            f"range {span}\nstep 1: draw c"
        )

    assert drafted(text("-1..1")) == []
    for span in ["0.5..0.5", "0.2..-0.4"]:
        message = f"c's range {span} needs its low below its high"
        assert drafted(text(span)) == [("setting_type", message)]


def test_a_parametric_curve_names_the_first_t_outside_its_axes_and_the_dial_that_moved_it() -> None:
    last = THEME.caps.curve_samples - 1
    whose = "whose x runs 0..1 and y 0..1"

    def text(value: str, extra: str = "") -> str:
        curve = f'c = parametric_curve "{value}" on ax'
        return f"ax = axes x 0..1 y 0..1\n{extra}{curve}\nstep 1: draw c"

    def leaves(t: float, where: str = "") -> list[tuple[str, str]]:
        return [("outside", f"c's curve leaves ax at t = {t:g}, {whose}{where}")]

    assert drafted(text("(t, t)")) == []
    assert drafted(text("(t, 1 - t)")) == []
    assert drafted(text("(t, t)", "t = dial 3 range 2..5\n")) == []
    assert drafted(text("(t + 0.1, t)")) == leaves((1 + math.floor(0.9 * last)) / last)
    assert drafted(text("(t, t)").replace("on ax", "on ax range -0.5..0.5")) == leaves(-0.5)
    turned = text("(k*t, t)", "k = dial 1 range 0.5..2\n")
    assert drafted(turned) == leaves((1 + math.floor(0.5 * last)) / last, " at k = 2")


def test_a_parametric_curve_that_breaks_inside_its_range_warns_as_a_plot_does() -> None:
    def text(value: str, extra: str = "") -> str:
        curve = f'c = parametric_curve "{value}" on ax'
        return f"ax = axes x -1..1 y -1..1\n{extra}{curve}\nstep 1: draw c"

    broken = "the curve breaks inside its range"
    for script, where in [
        (text("(sqrt(t - 0.5), 0)"), ""),
        (text("(sqrt(t - r), 0)", "r = dial 0 range 0..1\n"), " at r = 0.5"),
    ]:
        scene, problems = compiled(script, DRAFTS)
        assert scene is not None
        assert [(p.severity, p.code, p.message) for p in problems] == [
            ("warning", "plot_domain", f"c leaves its domain at t = 0{where}; {broken}")
        ]


def area(low: str, high: str, extra: str = "", plot: str = 'f = plot "x" on ax') -> str:
    return (
        f"ax = axes x 0..3 y 0..3\n{plot}\n{extra}A = area_under of f from {low} to {high}\n"
        "step 1: draw ax; draw f; draw A"
    )


def test_area_under_stays_within_the_work_caps() -> None:
    def bound(factors: int, wrap: str = "") -> str:
        named = ["(u + 3)", "v", "w", *["1"] * (factors - 3)]
        groups = ["*".join(named[i : i + 8]) for i in range(0, factors, 8)]
        return f'"{wrap}({"*".join(f"({group})" for group in groups)})"'

    dials = "".join(f"{name} = dial 1 range 0.5..1\n" for name in "uvw")
    full, past = bound(79, "abs"), bound(80)
    assert size(parse_expr(full.strip('"'))) == THEME.caps.expr_nodes
    assert size(parse_expr(past.strip('"'))) == THEME.caps.expr_nodes + 1
    assert drafted(area("0", full.replace("u + 3", "u + 2"), dials)) == []
    assert drafted(area("0", full, dials)) == [
        ("outside", "A's to 3.5 lies outside f, whose x runs 0..3, at u = 0.5")
    ]
    assert [code for code, _ in drafted(area("0", past, dials))] == ["over_cap"]


def test_an_area_under_bound_lies_inside_its_plot_span_or_else_its_axes_range() -> None:
    def outside(key: str, value: str, runs: str, where: str = "") -> list[tuple[str, str]]:
        return [("outside", f"A's {key} {value} lies outside f, whose x runs {runs}{where}")]

    assert drafted(area("0", "3")) == []
    assert drafted(area("0.5", "1.5", plot='f = plot "x" on ax x 0.5..1.5')) == []
    assert drafted(area("-0.5", "2")) == outside("from", "-0.5", "0..3")
    assert drafted(area("0", "3.5")) == outside("to", "3.5", "0..3")
    assert drafted(area("0", "2.5", plot='f = plot "x" on ax x 0..2')) == outside(
        "to", "2.5", "0..2"
    )
    assert drafted(area("0.2", "1", plot='f = plot "x" on ax x 0.5..2')) == outside(
        "from", "0.2", "0.5..2"
    )
    turned = area('"1 - h"', '"2 + h"', "h = dial 0.5 range 0.1..1.5\n")
    assert drafted(turned) == outside("from", "-0.5", "0..3", ", at h = 1.5")


def test_an_area_under_runs_rightward_from_its_from_to_its_to() -> None:
    assert drafted(area("2", "1")) == [("setting_type", "A's from 2 is not left of its to 1")]
    assert drafted(area("1", "t", "t = dial 2 range 0.5..3\n")) == [
        ("setting_type", "A's from 1 is not left of its to 0.5 at t = 0.5")
    ]


def test_an_area_under_has_some_width() -> None:
    assert drafted(area("1", "1")) == [("no_length", "A has no width; its from and to are both 1")]
    assert drafted(area("1", "t", "t = dial 2 range 1..3\n")) == [
        ("no_length", "A has no width; its from and to are both 1 at t = 1")
    ]
    assert drafted(area("t", "2", "t = dial 1 range 0..2\n")) == [
        ("no_length", "A has no width; its from and to are both 2 at t = 2")
    ]


def test_an_area_under_bound_that_breaks_at_a_dial_start_is_named() -> None:
    extra = "a = dial 0.3 range 0..1\nb = dial 2 range 2..3\n"
    assert drafted(area('"1/(a - 0.3) - 1/(a - 0.3)"', "b", extra)) == [
        ("domain", "A's from or to leaves its domain at b = 2")
    ]


def test_only_an_area_under_label_reads_its_area() -> None:
    labelled = area("0", "2").replace("to 2", 'to 2 label "A = {area}"')
    scene, problems = compiled(labelled, DRAFTS)
    assert scene is not None, problems
    text = next(o.settings["label"] for o in scene.objects if o.name == "A")
    assert isinstance(text, LiveText)
    assert text.parts == ["A = ", Readout(name="area", owner="A")]
    tangent = f'{BASE}p = point on f at 1\nk = tangent of f at p label "{{area}}"\nstep 1: draw k'
    assert drafted(tangent) == [
        (
            "label_slot",
            "the label of k shows {area}; in braces write slope, x, y or a free dial's name",
        )
    ]
    plot = 'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "{area}"\nstep 1: draw f'
    assert drafted(plot) == [
        ("label_slot", "the label of f shows {area}; in braces write a free dial's name")
    ]


def contoured(value: str, levels: str = "[1]", extra: str = "") -> str:
    return (
        f'ax = axes x -2..2 y -2..2\n{extra}c = contour_plot "{value}" on ax level {levels}\n'
        "step 1: draw ax; draw c"
    )


def test_contour_plot_stays_within_the_work_caps() -> None:
    caps = THEME.caps
    points = (caps.surface_samples + 1) ** 2

    def product(factors: int, first: str = "x", wrap: str = "") -> str:
        named = [first, "y", *["1"] * (factors - 2)]
        groups = ["*".join(named[i : i + 8]) for i in range(0, factors, 8)]
        return f"{wrap}({'*'.join(f'({group})' for group in groups)})"

    full, past = product(80, wrap="abs"), product(81)
    assert size(parse_expr(full)) == caps.expr_nodes
    assert size(parse_expr(past)) == caps.expr_nodes + 1
    six = "[0.5, 1, 1.5, 2, 2.5, 3]"
    assert drafted(contoured(full, six)) == []
    assert drafted(contoured(full, six.replace("]", ", 3.5]"))) == [
        ("over_cap", "c lists 7 levels; at most 6")
    ]
    many = f"[{', '.join(str(n) for n in range(caps.list_length + 1))}]"
    assert drafted(contoured(full, many)) == [
        ("over_cap", f"level holds {caps.list_length + 1} items; at most {caps.list_length}")
    ]
    assert [code for code, _ in drafted(contoured(past))] == ["over_cap"]
    dial = "u = dial 1 range 0.5..1\n"
    assert 3 * points * caps.expr_nodes > caps.work >= points * caps.expr_nodes
    assert 3 * points * 56 > caps.work >= 3 * points * 55
    assert size(parse_expr(product(28, "u"))) == 55
    assert drafted(contoured(product(28, "u"), "[0.25]", dial)) == []
    message = (
        f"c's surface is sampled at {points} points at each of 3 dial settings, 56 terms each; "
        f"the work cap is {caps.work}"
    )
    assert drafted(contoured(product(28, "u", "abs"), extra=dial)) == [("over_cap", message)]
    tag = parse_tag('draw c = contour_plot "4 - x^2 - y^2" on ax level [3, 2, 1]')
    assert isinstance(tag, DrawTag), tag
    problem = check_tag(tag, live(), DRAFTS, THEME)
    assert problem is not None
    assert problem.code == "not_drawable"


def test_a_contour_plot_lists_one_to_six_different_plain_numbers() -> None:
    hill = "4 - x^2 - y^2"
    assert drafted(contoured(hill, "[3]")) == []
    assert drafted(contoured(hill, "[3.9, 3, 2, 0, -2, -3.5]")) == []
    assert drafted(contoured(hill, "[]")) == [("too_few", "c lists no levels; list 1 to 6 heights")]
    for levels in ["[(1, 2)]", "[1, b]", '["1"]', "[[1]]"]:
        found = drafted(contoured(hill, levels, "b = dial 1 range 0..2\n"))
        assert found == [("setting_type", "each level of c is one number")], levels
    assert drafted(contoured(hill, "[2, 1, 2, 1, 2]")) == [
        ("duplicate_level", "c lists level 2 twice"),
        ("duplicate_level", "c lists level 1 twice"),
    ]
    pair = 'c\'s value is one number at each (x, y), such as "4 - x^2 - y^2"'
    assert drafted(contoured("(x, y)")) == [("setting_type", pair)]
    assert drafted(contoured("p", extra="p = dial (0, 1) range 0..1\n")) == [("setting_type", pair)]


def test_a_contour_plot_level_lies_strictly_between_the_heights_its_axes_show() -> None:
    def never(level: str, runs: str, where: str = "") -> tuple[str, str]:
        return ("outside", f"c's level {level} never appears on ax, where it runs {runs}{where}")

    hill = "4 - x^2 - y^2"
    assert drafted(contoured(hill, "[4]")) == [never("4", "-4..4")]
    assert drafted(contoured(hill, "[-4, 3, 5]")) == [never("-4", "-4..4"), never("5", "-4..4")]
    bowl, dial = "x^2 + a*y^2", "a = dial 2 range 1..3 by 1\n"
    assert drafted(contoured(bowl, "[1, 7.9]", dial)) == []
    assert drafted(contoured(bowl, "[9]", dial)) == [never("9", "0..8", ", at a = 1")]
    assert drafted(contoured("a*x + y", "[7]", "a = dial 3 range 2..4\n")) == [
        never("7", "-6..6", ", at a = 2")
    ]


def test_a_contour_plot_that_breaks_inside_its_axes_warns_as_a_plot_does() -> None:
    broken = "the surface breaks inside ax"
    for value, extra, where in [
        ("log(x) + y", "", ""),
        ("log(x - r) + y", "r = dial -3 range -3..0\n", " at r = -1.5"),
    ]:
        scene, problems = compiled(contoured(value, "[0]", extra), DRAFTS)
        assert scene is not None, problems
        assert [(p.severity, p.code, p.message) for p in problems] == [
            ("warning", "plot_domain", f"c leaves its domain at (x, y) = (-2, -2){where}; {broken}")
        ]
    assert drafted(contoured("log(x) + y", "[3]")) == [
        ("outside", "c's level 3 never appears on ax, where it runs -4.48491..2.69315")
    ]
    assert drafted(contoured("sqrt(-1 - x^2)")) == [
        ("domain", "c leaves its domain at every (x, y) on ax")
    ]


def test_a_contour_plot_reads_its_iterates_at_each_dial_setting() -> None:
    halves = 'xs = iterate from 1 next "x / 2" count 3\n'
    assert drafted(contoured("x^2 + y^2 + xs[2]", "[1, 8]", halves)) == []
    assert drafted(contoured("x^2 + y^2 + xs[2]", "[9]", halves)) == [
        ("outside", "c's level 9 never appears on ax, where it runs 0.25..8.25")
    ]
    counted = 'k = dial 2 range 1..3 by 1\nxs = iterate from 2 next "x + 1" count k\n'
    assert drafted(contoured("x + y + xs[k - 1]", "[6.5]", counted)) == [
        ("outside", "c's level 6.5 never appears on ax, where it runs -2..6, at k = 1")
    ]


def test_only_a_contour_plot_label_reads_its_level() -> None:
    labelled = contoured("4 - x^2 - y^2", '[3, 1] label "f = {level}"')
    scene, problems = compiled(labelled, DRAFTS)
    assert scene is not None, problems
    text = next(o.settings["label"] for o in scene.objects if o.name == "c")
    assert isinstance(text, LiveText)
    assert text.parts == ["f = ", Readout(name="level", owner="c")]
    pinned = contoured("4 - x^2 - y^2").replace("\nstep", '\nh = label "{level}" on c\nstep')
    assert drafted(pinned) == [
        ("label_slot", "the label of c shows {level}; in braces write a free dial's name")
    ]
    plot = 'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "{level}"\nstep 1: draw f'
    assert drafted(plot) == [
        ("label_slot", "the label of f shows {level}; in braces write a free dial's name")
    ]


def dropped(drop: str, extra: str = "", axes: str = "ax = axes x 0..4 y 0..3") -> str:
    return f"{axes}\n{extra}d = projection {drop}\nstep 1: draw ax; draw d"


def test_projection_stays_within_the_work_caps() -> None:
    def bound(factors: int, first: str) -> str:
        named = [first, "b", "c", *["1"] * (factors - 3)]
        groups = ["*".join(named[i : i + 8]) for i in range(0, factors, 8)]
        return "*".join(f"({group})" for group in groups)

    xs = ["x"] * 79
    summed = " + ".join(f"({' + '.join(xs[i : i + 8])})" for i in range(0, len(xs), 8))
    curve, at = f"abs(({summed}) / 79)", f"abs({bound(79, '(a + 2)')})"
    full, past = f"(abs({bound(78, '(a + 3)')}), 3)", f"({bound(79, '(a + 3)')}, 3)"
    for tree in (curve, at, full):
        assert size(parse_expr(tree)) == THEME.caps.expr_nodes
    assert size(parse_expr(past)) == THEME.caps.expr_nodes + 1
    dials = "".join(f"{name} = dial 1 range 0.5..1\n" for name in "abc")
    onto = f"{dials}u = vector on ax to (4, 2)\n"
    near = full.replace("a + 3", "a + 2")
    assert drafted(dropped("of p on u", f'{onto}p = point on ax at "{near}"\n')) == []
    whose = "lies outside ax, whose ranges are x 0..4 and y 0..3 at a = 0.75"
    assert drafted(dropped("of p on u", f'{onto}p = point on ax at "{full}"\n')) == [
        ("outside", f"d's foot (4.2, 2.1) {whose}")
    ]
    codes = drafted(dropped("of p on u", f'{onto}p = point on ax at "{past}"\n'))
    assert [code for code, _ in codes] == ["over_cap"]
    plotted = (
        f'{dials}f = plot "{curve}" on ax\np = point on f at "{at}"\nu = vector on ax to (1, 2)\n'
    )
    assert drafted(dropped("of p on u", plotted)) == [("outside", f"d's foot (1.65, 3.3) {whose}")]


def test_a_projection_to_an_axis_names_the_axis_by_below_or_left() -> None:
    point = 'p = point on ax at "(2, 1)"\n'
    assert drafted(dropped("of p", point)) == []
    assert drafted(dropped("of p side below", point)) == []
    assert drafted(dropped("of p side left", point)) == []
    allowed = "side of a projection is below, for the x axis, or left, for the y axis"
    for word in ("above", "right"):
        assert drafted(dropped(f"of p side {word}", point)) == [
            ("setting_type", f"{allowed}; {word} names neither")
        ]


def test_a_projection_onto_a_vector_takes_no_side() -> None:
    vectors = "a = vector on ax to (4, 2)\nb = vector on ax to (1, 3)\n"
    assert drafted(dropped("of b on a", vectors)) == []
    assert drafted(dropped("of b on a side left", vectors)) == [
        ("setting_type", "side is for a drop to an axis; d drops onto the line of a")
    ]


def test_a_projection_drops_onto_another_vector_on_the_same_axes() -> None:
    vectors = "a = vector on ax to (4, 2)\n"
    assert drafted(dropped("of a on a", vectors)) == [("wrong_kind", "d drops a onto its own line")]
    two = "bx = axes x 0..4 y 0..3\nb = vector on bx to (1, 3)\n"
    assert drafted(dropped("of b on a", vectors + two)) == [
        ("wrong_kind", "d drops b onto a, but b is on bx and a on ax")
    ]
    plotted = 'f = plot "x / 2" on bx\np = point on f at 1\n'
    assert drafted(dropped("of p on a", vectors + two + plotted)) == [
        ("wrong_kind", "d drops p onto a, but p is on bx and a on ax")
    ]


def test_a_projection_foot_lies_inside_the_axes_at_every_probed_dial_level() -> None:
    whose = "lies outside ax, whose ranges are x 0..4 and y 0..3"
    vectors = "a = vector on ax to (1, 1)\nb = vector on ax to (4, 3)\n"
    assert drafted(dropped("of b on a", vectors)) == [("outside", f"d's foot (3.5, 3.5) {whose}")]
    onto = "u = vector on ax to (4, 2)\n"
    swept = 'p = point on ax at "(t, 3)"\n'
    assert drafted(dropped("of p on u", f"{onto}t = dial 0 range 0..3.5\n{swept}")) == []
    assert drafted(dropped("of p on u", f"{onto}t = dial 0 range 0..4\n{swept}")) == [
        ("outside", f"d's foot (4.4, 2.2) {whose} at t = 4")
    ]
    steep = "u = vector on ax to (1, 2)\n"
    plotted = 'f = plot "k * x / 2" on ax\np = point on f at 3\n'
    assert drafted(dropped("of p on u", f"{steep}k = dial 1 range 0.5..1.5\n{plotted}")) == []
    assert drafted(dropped("of p on u", f"{steep}k = dial 1 range 0.5..2\n{plotted}")) == [
        ("outside", f"d's foot (1.8, 3.6) {whose} at k = 2")
    ]
    on_line = 'p = point on ax at "(2, 1)"\n'
    assert drafted(dropped("of p on u", onto + on_line)) == []


def test_a_dropped_vector_shadow_starts_inside_the_axes() -> None:
    axes = "ax = axes x -1..4 y -1..3"
    a = 'p = point on ax at "(0, 1)"\na = vector on ax to (2, 1)\n'
    assert drafted(dropped("of b on a", f"{a}b = vector on ax from (0, 1) to (1, 2)\n", axes)) == []
    assert drafted(
        dropped("of b on a", f"{a}b = vector on ax from (-1, -1) to (1, 2)\n", axes)
    ) == [
        (
            "outside",
            "d's shadow starts at (-1.2, -0.6), outside ax, whose ranges are x -1..4 and y -1..3",
        )
    ]
    for b in ("from (2, 1) to (4, 2)", "to (-1, 2)"):
        assert drafted(dropped("of b on a", f"{a}b = vector on ax {b}\n", axes)) == []


def test_only_a_projection_label_reads_x_y_and_length() -> None:
    labelled = dropped('of p label "({x}, {y}) {length}"', 'p = point on ax at "(2, 1)"\n')
    scene, problems = compiled(labelled, DRAFTS)
    assert scene is not None, problems
    text = next(o.settings["label"] for o in scene.objects if o.name == "d")
    assert isinstance(text, LiveText)
    assert text.parts == [
        "(",
        Readout(name="x", owner="d"),
        ", ",
        Readout(name="y", owner="d"),
        ") ",
        Readout(name="length", owner="d"),
    ]
    assert drafted(dropped('of p label "{area}"', 'p = point on ax at "(2, 1)"\n')) == [
        (
            "label_slot",
            "the label of d shows {area}; in braces write x, y, length or a free dial's name",
        )
    ]


GAINS = 'gains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"'
LINE = 'nl = number_line x 0..14 label "wait minutes"'


def called(target: str, setting: str, value: str = '"best objective"') -> str:
    return f"board full\n{target}\nc = callout {value} on {setting}\nstep 1: draw c"


def test_a_callout_at_names_a_part_of_its_target() -> None:
    graph = "g = graph nodes [a, b, c] edges [(a, b), (b, c)]"
    pipeline = "net = pipeline nodes [inputs, hidden, loss]"
    for target, setting in (
        (GAINS, "gains at split_b"),
        (graph, "g at a"),
        (pipeline, "net at loss"),
    ):
        assert drafted(called(target, setting)) == []
    assert drafted(called(GAINS, 'gains at "split_b"')) == []
    assert drafted(called(GAINS, "gains at split_c")) == [
        ("unknown_part", "at names split_c; gains has the bars split_a, split_b")
    ]
    assert drafted(called(pipeline, "net at output")) == [
        ("unknown_part", "at names output; net has the stages inputs, hidden, loss")
    ]
    assert drafted(called(graph, "g at d")) == [
        ("unknown_part", "at names d; g has the nodes a, b, c")
    ]
    cap = THEME.caps.list_length
    names = [f"segment{chr(97 + n // 26)}{chr(97 + n % 26)}" for n in range(cap)]
    wide = f"w = bars items [{', '.join(f'({name}, 1)' for name in names)}]"
    assert drafted(called(wide, f"w at {names[-1]}")) == []
    [(code, message)] = drafted(called(wide, "w at other"))
    assert code == "unknown_part" and message.startswith("at names other; w has the bars")
    assert len(message) <= 220


def test_a_callout_at_is_refused_on_a_target_without_named_parts() -> None:
    leave = "at names a bar, a stage, a node or an array cell"
    boxes = 'copy_a = containers capacity 30 level "20" label "copy A"'
    assert drafted(called(boxes, "copy_a")) == []
    assert drafted(called(boxes, "copy_a at top")) == [
        ("wrong_kind", f"{leave}; copy_a is of kind containers, so leave at out")
    ]
    assert drafted(called("q = queue items [a, b]", "q at a")) == [
        ("wrong_kind", f"{leave}; q is of kind queue, so leave at out")
    ]
    assert drafted(called(LINE, "nl at tail")) == [
        ("wrong_kind", f"{leave}; nl is of kind number_line, so mark its stretch with x")
    ]


def test_a_callout_x_marks_a_stretch_inside_its_number_line() -> None:
    for span in ("9..14", "0..5", "0..14"):
        assert drafted(called(LINE, f"nl x {span}")) == []
    assert drafted(called(GAINS, "gains x 0..1")) == [
        ("wrong_kind", "x marks a stretch of a number line; gains is of kind bars")
    ]
    for span in ("-1..3", "9..15"):
        assert drafted(called(LINE, f"nl x {span}")) == [
            ("outside", f"c's x {span} runs outside nl, whose x runs 0..14")
        ]
    assert drafted(called(LINE, "nl x 14..9")) == [
        ("setting_type", "c's x needs its low below its high")
    ]
    assert drafted(called(LINE, "nl x 9..9")) == [
        ("setting_type", "c's x needs its low below its high")
    ]


RAIN = "ax = axes x 0..10 y 0..5"
SECOND_AXIS = (
    "nl draws a second x axis: ax already runs 0..10; drop nl and mark the value on ax with a "
    "point or a projection"
)


def second_axis(text: str) -> Problem:
    [problem] = compiled(text, DRAFTS)[1]
    assert (problem.severity, problem.code) == ("error", "second_axis")
    assert problem.message == SECOND_AXIS
    assert problem.example == DRAFTS.blocks["projection"].example
    return problem


def test_a_number_line_below_axes_of_its_range_is_a_second_axis() -> None:
    below = f"{RAIN}\nnl = number_line x 0..10 below ax"
    assert second_axis(f"{below}\nstep 1: draw ax\nstep 2: draw nl").line == 2


def test_a_number_line_of_another_range_below_axes_is_no_second_axis() -> None:
    for span in ("0..20", "2..8"):
        text = f"{RAIN}\nnl = number_line x {span} below ax\nstep 1: draw ax\nstep 2: draw nl"
        assert compiled(text, DRAFTS)[1] == [], span


def test_a_number_line_above_axes_of_its_range_is_a_second_axis() -> None:
    second_axis(f"nl = number_line x 0..10\n{RAIN} below nl\nstep 1: draw nl\nstep 2: draw ax")


def test_a_number_line_beside_axes_of_its_range_is_a_second_axis() -> None:
    second_axis(f"{RAIN}\nnl = number_line x 0..10 beside ax\nstep 1: draw ax then draw nl")


def test_a_number_line_below_a_plot_on_axes_of_its_range_is_a_second_axis() -> None:
    plotted = f'{RAIN}\nf = plot "x / 2" on ax\nnl = number_line x 0..10 below f'
    second_axis(f"{plotted}\nstep 1: draw ax then draw f\nstep 2: draw nl")


def test_an_unplaced_number_line_in_the_region_of_axes_of_its_range_is_a_second_axis() -> None:
    second_axis(f"{RAIN}\nnl = number_line x 0..10\nstep 1: draw ax\nstep 2: draw nl")


def test_a_number_line_in_another_region_from_axes_of_its_range_is_no_second_axis() -> None:
    text = f"board side\n{RAIN} in stage\nnl = number_line x 0..10 in side\n"
    assert compiled(f"{text}step 1: draw ax\nstep 2: draw nl", DRAFTS)[1] == []


def test_an_indexed_callout_target_is_told_to_name_the_part_with_at() -> None:
    assert drafted(called(GAINS, "gains[split_b]")) == [
        ("setting_type", "on takes a name; name the part with at, as in on gains at split_b")
    ]
    arrayed = "xs = array items [5, 2, 8]"
    assert drafted(called(arrayed, "xs[1]")) == [
        ("setting_type", 'on takes a name; name the cell with at, as in on xs at "1"')
    ]
    pinned = f'{GAINS}\nv = label "gain" on gains[split_b]\nstep 1: draw gains'
    assert [message for _, message in drafted(pinned)] == ["on takes a name"]


BUCKETS = 'buckets = array items [0, 1, 2, 3, 4, 5, 6, 7] label "buckets"'


def test_a_callout_at_names_an_array_cell_by_its_position_from_0() -> None:
    for at in ('"0"', '"5"', '"7"'):
        assert drafted(called(BUCKETS, f"buckets at {at}")) == []
    for at in ('"8"', '"-1"', "five", '"05"', '" 5"'):
        [(code, message)] = drafted(called(BUCKETS, f"buckets at {at}"))
        shown = at.strip('"')
        assert (code, message) == (
            "unknown_part",
            f"at names {shown}; buckets has the cells 0 to 7, counted from 0",
        )
    assert drafted(called("one = array items [cat]", 'one at "0"')) == []
    assert drafted(called("one = array items [cat]", 'one at "1"')) == [
        ("unknown_part", "at names 1; one has the cells 0 to 0, counted from 0")
    ]


def test_the_callout_card_names_an_array_cell_by_its_position() -> None:
    card = CATALOGUE.blocks["callout"].card
    assert 'such as "5" for the sixth cell' in card
    assert "one cell of an array or a stretch" in card


@pytest.mark.parametrize("text", GROWN["callout"].examples)
def test_every_grown_callout_example_compiles_without_an_error(text: str) -> None:
    found = quick_check(parsed(text), CATALOGUE, THEME)
    assert [p.render() for p in found if p.severity == "error"] == []
    assert drafted(text, CATALOGUE) == []


@pytest.mark.parametrize(("text", "expected"), GROWN["callout"].broken)
def test_a_shipped_callout_row_still_names_its_problem(text: str, expected: str) -> None:
    found = [message for _, message in drafted(text, CATALOGUE)]
    assert any(expected in message for message in found), found


CROWD = "crowd = pictogram items [(sick, 10), (healthy, 990)] icon person by 10"


def test_a_callout_names_a_pictogram_group_once_its_on_kinds_take_one() -> None:
    for cards in (DRAFTS, CATALOGUE):
        assert drafted(called(CROWD, "crowd at sick"), cards) == []
        assert drafted(called(CROWD, "crowd"), cards) == []
        assert drafted(called(CROWD, "crowd at ill"), cards) == [
            ("unknown_part", "crowd has no group ill; its groups are sick, healthy")
        ]


def test_a_callout_value_shows_only_a_free_dial_in_braces() -> None:
    dial = "lr = dial 0.3 range 0.05..0.9 by 0.05"
    scene, problems = compiled(called(f"{dial}\n{GAINS}", "gains", '"step {lr}"'), DRAFTS)
    assert scene is not None, problems
    text = next(o.settings["value"] for o in scene.objects if o.name == "c")
    assert isinstance(text, LiveText)
    assert text.parts == ["step ", Readout(name="lr", owner=None)]
    assert drafted(called(GAINS, "gains at split_b", '"gain {x}"')) == [
        ("label_slot", "the label of c shows {x}; in braces write a free dial's name")
    ]
    assert drafted(called(f"{GAINS}\nlr = dial (0, 1) range 0..1", "gains", '"at {lr}"')) == [
        ("label_slot", "the label of c shows {lr}; in braces write a free dial's name")
    ]


def test_plane_stays_within_the_work_caps() -> None:
    def text(x: str, y: str) -> str:
        return f"pl = plane x {x} y {y}\nstep 1: draw pl"

    assert drafted(text("-6..6", "-6..6")) == []
    assert drafted(text("-6..7", "-6..6")) == [("over_cap", "pl's x spans 13 units; at most 12")]
    assert drafted(text("-6..6", "-7..6")) == [("over_cap", "pl's y spans 13 units; at most 12")]
    assert drafted(text("0..1000000000", "0..1")) == [
        ("over_cap", "pl's x spans 1e+09 units; at most 12")
    ]


def test_axes_names_are_two_short_quoted_words() -> None:
    def text(names: str) -> str:
        return f"ax = axes x -3..3 y -1..9 names {names}\nstep 1: draw ax"

    assert drafted(text('("x", "y")')) == []
    assert drafted(text('("time in s", "distance in m")')) == []
    shape = (
        "ax's names are two quoted words, the x axis's then the y axis's, "
        'such as ("time", "distance")'
    )
    assert drafted(text('("x", "y", "z")')) == [("setting_type", shape)]
    assert drafted(text('("x", 2)')) == [("setting_type", shape)]
    assert drafted(text('(x, "y")')) == [("setting_type", shape)]
    assert drafted(text('("x", " ")')) == [
        ("setting_type", "ax's y axis name says nothing; name what y measures")
    ]
    assert drafted(text(f'("{"t" * 21}", "y")')) == [
        ("over_cap", "ax's x axis name has 21 characters; at most 20")
    ]
    assert drafted(text('["x", "y"]'))[0][0] == "setting_type"


def test_a_wrong_target_keeps_its_kind_when_the_applies_list_is_cut() -> None:
    [(code, message)] = drafted(
        'a_note_near_the_top = prose "near"\nstep 1: draw a_note_near_the_top'
    )
    assert code == "wrong_target"
    assert message.startswith("draw applies to axes, plot, ")
    assert message.endswith("...; a_note_near_the_top is of kind prose")
    assert len(message) <= 220


def gridded(rows: list[str], extra: str = "") -> str:
    return f"P = matrix_grid items [{', '.join(rows)}]{extra}\nstep 1: draw P"


def test_matrix_grid_stays_within_the_work_caps() -> None:
    def square(rows: int, columns: int, cell: str = "-0.125") -> str:
        return gridded([f"[{', '.join([cell] * columns)}]"] * rows)

    assert drafted(square(8, 8)) == []
    assert drafted(square(9, 8)) == [("over_cap", "P holds 9 rows; at most 8")]
    assert drafted(square(8, 9)) == [("over_cap", "P holds 9 columns; at most 8")]
    for wide in (square(THEME.caps.list_length + 1, 1), square(1, THEME.caps.list_length + 1)):
        assert [code for code, _ in drafted(wide)] == ["over_cap"]


def test_a_matrix_grid_cell_is_measured_as_python_writes_it() -> None:
    assert drafted(gridded(["[1000000, 0.0001, -0.125]", "[0.00001, -0, 100000]"])) == []
    assert drafted(gridded(["[1234567]"])) == [
        ("over_cap", "a cell's number is written in at most 6 characters; 1.23457e+06 takes 11")
    ]


def test_a_matrix_grid_cell_is_never_a_list() -> None:
    assert drafted(gridded(["[1, [2]]"])) == [
        ("setting_type", "a matrix_grid's cells are numbers; write symbols in math")
    ]


def test_a_matrix_grid_range_takes_cells_at_both_ends_and_refuses_an_empty_span() -> None:
    assert drafted(gridded(["[0, 1]", "[0.5, 1]"], " range 0..1")) == []
    assert drafted(gridded(["[1, 1]"], " range 1..1")) == [
        ("setting_type", "P's range 1..1 needs its low below its high")
    ]


TWO = 'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\n'
SEATS = 'board full\nseats = array items [12, 13, 14, 15, 16, 17, 18, 19] label "row F seats"\n'
FLOW = "board full\ng = graph nodes [s, a, b, t] edges [(s, a), (s, b), (a, b), (a, t), (b, t)]\n"
TRIP = "board full\ntrip = pipeline nodes [pack, drive, security, gate, fly]\n"
SOLD = "board full\nsold = bars items [(mon, 3), (tue, 5), (wed, 4), (thu, 8)] range 0..10\n"


def boxed(head: str, setting: str) -> str:
    return f"{head}same = box {setting}\nstep 1: draw same"


def test_box_stays_within_the_work_caps() -> None:
    lines = "".join(f'm{n} = math "x = {n}"\n' for n in range(5))
    members = [f"m{n}" for n in range(5)]
    assert drafted(boxed(lines, f"of [{', '.join(members[:4])}]")) == []
    assert drafted(boxed(lines, f"of [{', '.join(members)}]")) == [
        ("over_cap", "of holds 5 items; a box surrounds at most 4 objects")
    ]
    cells = "board full\nrow = array items [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]\n"
    quoted = [f'"{n}"' for n in range(9)]
    assert drafted(boxed(cells, f"of [row] at [{', '.join(quoted[:8])}]")) == []
    assert drafted(boxed(cells, f"of [row] at [{', '.join(quoted)}]")) == [
        ("over_cap", "at holds 9 items; a box surrounds at most 8 parts")
    ]
    past = ", ".join(["m0"] * (THEME.caps.list_length + 1))
    assert [code for code, _ in drafted(boxed(lines, f"of [{past}]"))] == ["over_cap"]
    assert drafted(boxed(lines, "of []")) == [
        ("too_few", "of holds 0 items; a box surrounds 1 to 4 objects")
    ]


def test_a_box_names_each_member_once_by_a_bare_declared_name() -> None:
    kinds = "of takes objects placed on the board, such as math, a graph or an array"
    assert drafted(boxed(TWO, "of [newton, spring]")) == []
    assert drafted(boxed(TWO, "of [newton, apple]")) == [
        ("unknown_name", "apple is not declared; declare it before this line")
    ]
    assert drafted(boxed(TWO, "of [newton, spring, newton]")) == [
        ("wrong_kind", "of names newton twice; name each object once")
    ]
    named = "of takes names; name the parts with at, as in of [g] at [s, a]"
    assert drafted(boxed(FLOW, "of [g[s]]")) == [("setting_type", named)]
    assert drafted(boxed(TWO, "of [2]")) == [("setting_type", named)]
    marked = f'{TWO}cap = label "Newton" on newton\n'
    assert drafted(boxed(marked, "of [cap]")) == [("wrong_kind", f"{kinds}; cap is of kind label")]
    inner = f"{TWO}inner = box of [newton]\n"
    assert drafted(boxed(inner, "of [inner, spring]")) == [
        ("wrong_kind", f"{kinds}; inner is of kind box")
    ]


def test_a_box_surrounds_objects_of_one_region_and_takes_that_region() -> None:
    head = 'board side\nnewton = math "F = m a" in side\n'
    scene, problems = compiled(
        boxed(f'{head}spring = math "F = -k x" below newton\n', "of [newton, spring]"), DRAFTS
    )
    assert problems == [] and scene is not None
    assert {each.name: each.region for each in scene.objects}["same"] == "side"
    apart = f'{head}spring = math "F = -k x" in stage\n'
    assert drafted(boxed(apart, "of [newton, spring]")) == [
        (
            "wrong_kind",
            "a box surrounds objects of one region; newton sits in side and spring in stage",
        )
    ]


def refused_lines(text: str) -> list[tuple[str, int]]:
    scene, problems = compiled(text, DRAFTS)
    assert scene is None
    return [(p.code, p.line) for p in problems if p.severity == "error"]


def test_a_box_of_a_refused_first_member_is_refused_not_raised() -> None:
    head = 'board full\nm = math "\\foo"\n'
    assert refused_lines(boxed(head, "of [m]")) == [("tex", 2)]


def test_a_box_of_a_refused_later_member_is_refused_not_raised() -> None:
    head = 'board full\nn = math "F = m a"\nm = math "\\foo" below n\n'
    assert refused_lines(boxed(head, "of [n, m]")) == [("tex", 3)]


def test_a_box_at_names_the_parts_of_one_parted_member() -> None:
    for head, setting in (
        (FLOW, "of [g] at [s, a]"),
        (FLOW, 'of [g] at ["t"]'),
        (TRIP, "of [trip] at [security, gate]"),
        (SOLD, "of [sold] at [thu]"),
        (SEATS, 'of [seats] at ["2", "3"]'),
    ):
        assert drafted(boxed(head, setting)) == []
    assert drafted(boxed(TWO, "of [newton, spring] at [m]")) == [
        ("wrong_kind", "at names parts of one object; of holds newton, spring")
    ]
    leave = "at names parts of a graph, a pipeline, bars or an array"
    assert drafted(boxed(TWO, "of [newton] at [m]")) == [
        ("wrong_kind", f"{leave}; newton is of kind math, so leave at out")
    ]
    queue = "board full\nq = queue items [ann, bo, cy]\n"
    assert drafted(boxed(queue, "of [q] at [ann]")) == [
        ("wrong_kind", f"{leave}; q is of kind queue, so leave at out")
    ]
    assert drafted(boxed(SEATS, "of [seats] at []")) == [
        ("too_few", "at holds 0 items; a box surrounds 1 to 8 parts")
    ]
    for head, setting, message in (
        (FLOW, "of [g] at [s, d]", "at names d; g has the nodes s, a, b, t"),
        (SOLD, "of [sold] at [fri]", "at names fri; sold has the bars mon, tue, wed, thu"),
        (SEATS, 'of [seats] at ["8"]', "at names 8; seats has the cells 0 to 7, counted from 0"),
        (SEATS, "of [seats] at [s]", "at names s; seats has the cells 0 to 7, counted from 0"),
    ):
        assert drafted(boxed(head, setting)) == [("unknown_part", message)]
    assert drafted(boxed(FLOW, "of [g] at [s, s]")) == [
        ("wrong_kind", "at names s twice; name each part once")
    ]
    quoted = 'at holds names or cells in quotes, such as [s, a] or ["2", "3"]'
    for setting in ("of [seats] at [2]", "of [seats] at [seats[2]]"):
        assert drafted(boxed(SEATS, setting)) == [("setting_type", quoted)]


def test_a_box_at_names_neighbours_with_none_skipped() -> None:
    assert drafted(boxed(FLOW, "of [g] at [s, t]")) == []
    assert drafted(boxed(SEATS, 'of [seats] at ["4", "2", "3"]')) == []
    for head, setting, ends, skipped in (
        (SEATS, 'of [seats] at ["2", "4"]', "2 and 4 of seats", "3"),
        (TRIP, "of [trip] at [fly, pack]", "pack and fly of trip", "drive, security, gate"),
        (SOLD, "of [sold] at [mon, wed, thu]", "mon and thu of sold", "tue"),
    ):
        message = f"at names {ends} but not {skipped}; a box surrounds neighbours, so name "
        assert drafted(boxed(head, setting)) == [
            ("wrong_kind", f"{message}{skipped} too or use two boxes")
        ]


TRACK = "nl = number_line x 0..10\n"
RAMP = 'ax = axes x 0..10 y 0..5\nramp = plot "x" on ax\n'


def test_a_body_outside_its_host_names_the_dial_and_level_that_carry_it_out() -> None:
    walked = f"{TRACK}k = dial 2 range 0..12 by 2\nb = body block on nl at k\nstep 1: draw nl"
    assert drafted(walked) == [
        ("outside", "b's at puts it outside nl, whose x runs 0..10 at k = 12")
    ]
    slid = f"{RAMP}d = dial 1 range 1..8\nb = body ball on ramp at d\nstep 1: draw ax"
    assert drafted(slid) == [
        ("outside", "b's at puts it outside ax, whose x runs 0..10 and y 0..5 at d = 8")
    ]


def test_a_body_on_a_plot_is_refused_where_the_curve_leaves_the_axes_height() -> None:
    assert drafted(f"{RAMP}b = body block on ramp at 5\nstep 1: draw ax") == []
    assert drafted(f"{RAMP}b = body block on ramp at 6\nstep 1: draw ax") == [
        ("outside", "b's at puts it outside ax, whose x runs 0..10 and y 0..5")
    ]


def test_a_body_takes_block_ball_or_no_shape_word() -> None:
    for shape in ("", " block", " ball", ' "ball"'):
        assert drafted(f"{TRACK}b = body{shape} on nl at 1\nstep 1: draw nl") == []
    assert drafted(f'{TRACK}b = body "cube" on nl at 1\nstep 1: draw nl') == [
        (
            "setting_type",
            "a body is a block or a ball; write body block or body ball, not body cube",
        )
    ]


def test_a_label_pinned_on_a_body_reads_what_its_host_allows() -> None:
    pinned = 'b = body block on {} at 1\nl = label "at {{{}}}" on b\nstep 1: draw {}'
    assert drafted(TRACK + pinned.format("nl", "x", "nl")) == []
    assert drafted(TRACK + pinned.format("nl", "y", "nl")) == [
        ("label_slot", "the label of b shows {y}; in braces write x or a free dial's name")
    ]
    assert drafted(RAMP + pinned.format("ramp", "y", "ax")) == []


def test_a_gauge_holds_every_value_its_reading_can_take() -> None:
    def gauge(reads: str, span: str, dial: str = "0..150") -> str:
        head = f"t = dial {dial.split('..')[0]} range {dial}\nax = axes x 0..1 y 0..1\n"
        return f"{head}g = gauge reads {reads} range {span}\nstep 1: draw ax"

    assert drafted(gauge("t", "0..150")) == []
    assert drafted(gauge("t", "-30..50", "-20..40")) == []
    assert drafted(gauge("0", "0..60")) == []
    assert drafted(gauge("7000", "0..7000")) == []
    backwards = ("setting_type", "g's range needs its low below its high")
    assert drafted(gauge("t", "150..0")) == [backwards]
    assert drafted(gauge("t", "150..150")) == [backwards]
    past = "g reads t, which runs {}, past its range 0..150; give g a range that holds every "
    for dial in ("0..300", "-10..150", "0.5..150.5"):
        assert drafted(gauge("t", "0..150", dial)) == [
            ("outside", past.format(dial) + "value of t")
        ]
    assert drafted(gauge("200", "0..150")) == [("outside", "g reads 200, outside its range 0..150")]
    assert drafted(gauge("-1", "0..150")) == [("outside", "g reads -1, outside its range 0..150")]


def fielded(value: str, extra: str = "", axes: str = "x 0..4 y 0..4", by: str = "1") -> str:
    return (
        f'ax = axes {axes}\n{extra}w = vector_field "{value}" on ax by {by}\n'
        "step 1: draw ax; draw w"
    )


def test_vector_field_stays_within_the_work_caps() -> None:
    caps = THEME.caps
    across = "w's grid puts 13 arrows across ax's x range 0..13; at most 12 a side"
    assert drafted(fielded("(1, 0)", axes="x 0..12 y 0..12")) == []
    assert drafted(fielded("(1, 0)", axes="x 0..13 y 0..12")) == [("over_cap", across)]
    step = "+".join(f"({'+'.join(['x/64'] * 8)})" for _ in range(5))
    assert size(parse_expr(step)) == 159
    costly = f'xs = iterate from 1 next "{step}" count {caps.iterate_count}\n'
    terms = size(parse_expr("(xs[2], 1)")) + 159 * caps.iterate_count
    assert 16 * terms <= caps.work < 3 * 16 * terms
    assert drafted(fielded("(xs[2], 1)", costly)) == []
    work = "w's field is evaluated at {} points at each of {} dial settings, {} terms each; "
    work += f"the work cap is {caps.work}"
    assert drafted(fielded("(xs[2], 1)", costly, "x 0..12 y 0..12")) == [
        ("over_cap", work.format(144, 1, terms))
    ]
    dialled = costly + "k = dial 1 range 0.5..2\n"
    assert drafted(fielded("(k*xs[2], 1)", dialled)) == [
        ("over_cap", work.format(16, 3, terms + 2))
    ]
    assert drafted(fielded("(xs[2], 1)", costly, "x 0..13 y 0..12")) == [("over_cap", across)]


def test_a_vector_field_grid_holds_one_to_twelve_steps_a_side() -> None:
    assert drafted(fielded("(1, 1)", by="4")) == []
    assert drafted(fielded("(1, 0.5*x)", axes="x 0..4 y 0..3", by="1.25")) == []
    assert drafted(fielded("(1, 0)", axes="x 0..1.2 y 0..1.2", by="0.1")) == []
    assert drafted(fielded("(1, 0)", axes="x 0..12 y 0..12", by="0.9")) == [
        ("over_cap", "w's grid puts 13 arrows across ax's x range 0..12; at most 12 a side")
    ]
    assert drafted(fielded("(1, 0)", axes="x 0..4 y 0..13")) == [
        ("over_cap", "w's grid puts 13 arrows across ax's y range 0..13; at most 12 a side")
    ]
    assert drafted(fielded("(1, 0)", by="4.5")) == [
        ("too_few", "w's by 4.5 is longer than ax's x range 0..4, so no arrow fits")
    ]
    assert drafted(fielded("(1, 0)", axes="x 0..6 y 0..4", by="5")) == [
        ("too_few", "w's by 5 is longer than ax's y range 0..4, so no arrow fits")
    ]
    for by in ("0", "-1"):
        assert drafted(fielded("(1, 0)", by=by)) == [
            ("setting_type", f"w's by {by} needs to be above 0")
        ]
    tiny = drafted(fielded("(1, 0)", by="1e-308"))
    assert tiny == [
        ("over_cap", "w's grid puts inf arrows across ax's x range 0..4; at most 12 a side")
    ]


def test_a_vector_field_value_is_a_pair() -> None:
    pair = ("setting_type", 'w\'s value takes a pair such as "(-y, x)"')
    assert drafted(fielded("x*y")) == [pair]
    assert drafted(fielded("(x, y, 1)")) == [pair]
    assert drafted(fielded("p", "p = dial (0, 1) range 0..1\n")) == [pair]
    assert drafted(fielded("(-k*y, k*x)", "k = dial 1 range 0.5..2\n")) == []


def test_a_vector_field_square_that_fails_warns_and_draws_no_arrow() -> None:
    for value, extra, where in [
        ("(log(x - 1), 1)", "", ""),
        ("(log(x - r), 1)", "r = dial -1 range -1..1\n", " at r = 1"),
    ]:
        scene, problems = compiled(fielded(value, extra), DRAFTS)
        assert scene is not None, problems
        message = f"w leaves its domain at (x, y) = (0.5, 0.5); that square has no arrow{where}"
        assert [(p.severity, p.code, p.message) for p in problems] == [
            ("warning", "plot_domain", message)
        ]
    assert drafted(fielded("(log(-1 - x^2), 1)")) == [
        ("domain", "w leaves its domain at every (x, y) on ax")
    ]


def test_a_vector_field_zero_at_every_arrow_is_refused() -> None:
    zero = ("no_length", "w's field is zero at every arrow on ax, so nothing is drawn")
    assert drafted(fielded("(0, 0)")) == [zero]
    assert drafted(fielded("(k*x, 0)", "k = dial 0 range 0..0.5\n", "x -2..2 y -2..2")) == []
    assert drafted(fielded("(x - 2.5, y - 2.5)", axes="x 0..5 y 0..5")) == []
    assert drafted(fielded("(k*x - k*x, 0)", "k = dial 0 range 0..2\n")) == [zero]


def test_a_vector_field_on_refused_axes_is_refused_not_raised() -> None:
    text = fielded("(1, 0)", axes="x 0..4 y 0..4 in nowhere")
    assert refused_lines(text) == [("unknown_region", 1)]


def test_a_vector_field_on_reversed_axes_fits_no_arrow() -> None:
    assert drafted(fielded("(1, 0)", axes="x 3..-3 y 0..4")) == [
        ("too_few", "w's by 1 is longer than ax's x range 3..-3, so no arrow fits")
    ]


def test_layers_hold_two_to_eight_named_layers_thick_all_or_none() -> None:
    def layers(items: str, shape: str = "") -> str:
        return f"rock = layers {shape}items [{items}]\nstep 1: draw rock"

    assert drafted(layers("crust, mantle")) == []
    assert drafted(layers('(crust, 35, "rock"), (core, 3400)', "rings ")) == []
    assert drafted(layers(", ".join(f"s{n}" for n in range(8)), "bands ")) == []
    for count in (1, 9):
        message = f"layers hold 2 to 8 layers; rock has {count}"
        items = ", ".join(f"s{n}" for n in range(count))
        assert drafted(layers(items)) == [("layers_items", message)]
    mixed = "rock gives crust a thickness but not core; give every layer one or none"
    assert drafted(layers("(crust, 35), core")) == [("layers_items", mixed)]
    thin = "rock's layer crust is 0 thick; a thickness is above 0"
    assert drafted(layers("(crust, 0), (core, 3400)")) == [("layers_items", thin)]
    [(code, message)] = drafted(layers('(crust, "rock", 35), core'))
    assert code == "layers_items" and "then its thickness, a quoted note or both" in message
    shape = (
        "layers are drawn as bands or rings; write layers bands or layers rings, not layers cones"
    )
    assert drafted(layers("crust, core", "cones ")) == [("setting_type", shape)]


def test_visit_on_layers_names_one_of_its_layers_once() -> None:
    text = "rock = layers rings items [crust, mantle, core]\nstep 1: draw rock then visit rock, {0}"
    assert drafted(text.format("mantle")) == []
    stray = "magma is not a layer of rock; its layers are crust, mantle, core"
    assert drafted(text.format("magma")) == [("unknown_name", stray)]
    again = drafted(text.format("core") + "\nstep 2: visit rock, core")
    assert [code for code, _ in again] == ["wrong_target"]
    assert again[0][1].startswith("core is already marked in rock; visit marks a layer only once")


def test_a_funnel_holds_two_to_eight_stages_that_only_narrow() -> None:
    def funnel(counts: list[float]) -> str:
        pairs = ", ".join(f"(s{n}, {count:g})" for n, count in enumerate(counts))
        return f"f = funnel items [{pairs}]\nstep 1: draw f"

    assert drafted(funnel([1000, 200])) == []
    assert drafted(funnel([8, 7, 6, 5, 4, 3, 2, 1])) == []
    assert drafted(funnel([40, 40, 0.5])) == []
    for counts in ([1000], [9, 8, 7, 6, 5, 4, 3, 2, 1]):
        message = f"a funnel has 2 to 8 stages; f has {len(counts)}"
        assert drafted(funnel(counts)) == [("funnel_items", message)]
    assert drafted(funnel([10, 0])) == [
        ("funnel_items", "f's stage s1 counts 0; a count is above 0")
    ]
    wider = "f's stage s2 counts 150, more than s1 at 100 before it; a funnel only narrows"
    assert drafted(funnel([200, 100, 150])) == [("funnel_items", wider)]


def searched(slots: str, items: str = "3, 8, 15, 21, 30, 42, 57, 66") -> str:
    return (
        f"xs = array items [{items}]\nuse pattern binary_search as s with cells xs, {slots}\n"
        "step 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s"
    )


def test_binary_search_needs_its_array_in_increasing_order() -> None:
    slots = 'half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6"]'
    assert drafted(searched(slots)) == []
    assert drafted(searched(slots, "1, 1, 2, 3, 5, 8, 13, 21")) == []
    assert drafted(searched(slots, "ann, bo, cy, dee, eve, flo, gus, hal")) == []
    unsorted = "xs is not in increasing order; binary search needs a sorted array, such as "
    for items in ("3, 80, 15, 21, 30, 42, 57, 66", "ann, 3, cy, dee, eve, flo, gus, hal"):
        assert drafted(searched(slots, items)) == [
            ("search_window", unsorted + "[3, 8, 15, 21, 30]")
        ]


def test_each_search_window_keeps_one_end_of_at_most_half_the_one_before() -> None:
    for slots in (
        'half ["0", "1", "2"], quarter ["0"], found ["0"]',
        'half ["0", "1", "2", "3"], quarter ["2", "3"], found ["2"]',
        'half ["4", "5", "6", "7"], quarter ["4", "5"], found ["5"]',
    ):
        assert drafted(searched(slots)) == []
    side = "a comparison keeps the cells on one side of the middle cell"
    cases = [
        ('half ["2", "3", "4", "5"], quarter ["4", "5"], found ["4"]', "half", "the array"),
        ('half ["4", "5", "6", "7"], quarter ["5", "6"], found ["5"]', "quarter", "half"),
        ('half ["4", "5", "6", "7"], quarter ["1", "2"], found ["1"]', "quarter", "half"),
    ]
    for slots, slot, before in cases:
        message = f"{slot} of s is not at one end of {before}; {side}"
        assert drafted(searched(slots)) == [("search_window", message)]
    wide = 'half ["3", "4", "5", "6", "7"], quarter ["6", "7"], found ["6"]'
    assert drafted(searched(wide)) == [
        (
            "search_window",
            "half of s keeps 5 of the 8 cells of the array; a comparison keeps at most half",
        )
    ]
    wide = 'half ["4", "5", "6", "7"], quarter ["5", "6", "7"], found ["6"]'
    assert drafted(searched(wide)) == [
        (
            "search_window",
            "quarter of s keeps 3 of the 4 cells of half; a comparison keeps at most half",
        )
    ]


def test_binary_search_finds_one_cell_inside_the_last_window() -> None:
    two = 'half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6", "7"]'
    assert drafted(searched(two)) == [
        (
            "search_window",
            'found of s names 2 cells; it names the target\'s one cell, such as ["6"]',
        )
    ]
    outside = 'half ["4", "5", "6", "7"], quarter ["6", "7"], found ["5"]'
    message = "found of s is cell 5, outside quarter; the target's cell lies in the last window"
    assert drafted(searched(outside)) == [("search_window", message)]


def test_binary_search_runs_over_an_array_only() -> None:
    text = (
        "g = graph nodes [a, b, c, d] edges [(a, b), (b, c), (c, d)]\n"
        "use pattern binary_search as s with cells g, half [c, d], quarter [d], found [d]\n"
        "step 1: draw g; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s"
    )
    message = "cells of s is g, of kind graph; binary search runs over an array"
    assert drafted(text) == [("search_window", message)]


def test_a_binary_search_window_past_the_array_is_the_box_refusal() -> None:
    past = 'half ["4", "5", "6", "7", "8"], quarter ["6", "7"], found ["6"]'
    assert drafted(searched(past)) == [
        ("unknown_part", "at names 8; xs has the cells 0 to 7, counted from 0")
    ]


@pytest.mark.parametrize("text", GROWN["binary_search"].examples)
def test_every_grown_binary_search_example_passes_under_the_shipped_catalogue(text: str) -> None:
    assert drafted(text, CATALOGUE) == []


def belled(slots: str, axes: str = "x -3..3 y 0..0.5") -> str:
    return (
        f"ax = axes {axes}\nuse pattern bell_curve as n with space ax, {slots}\n"
        "step 1: draw ax; arrive n\nstep 2: spread n\nstep 3: shade n"
    )


def test_a_bell_curve_needs_a_standard_deviation_above_zero() -> None:
    assert drafted(belled('mean 0, sd 1, start "-1", end "1"')) == []
    for sd in ("0", "-1", "-0.5"):
        message = f"sd of n is {sd}; a standard deviation is above 0, such as 1"
        assert drafted(belled(f'mean 0, sd {sd}, start "-1", end "1"')) == [("bell_frame", message)]


def test_a_bell_curve_marks_one_sd_either_side_inside_its_axes() -> None:
    assert drafted(belled('mean 2, sd 1, start "2", end "3"')) == []
    assert drafted(belled('mean -2, sd 1, start "-3", end "-2"')) == []
    for mean, low, high, start, end in (
        ("2.5", 1.5, 3.5, -0.5, 5.5),
        ("-2.5", -3.5, -1.5, -5.5, 0.5),
    ):
        message = (
            f"n marks {low:g} and {high:g}, one sd either side of its mean, outside ax, whose x "
            f"runs -3..3; run x from about {start:g} to {end:g}"
        )
        text = belled(f'mean {mean}, sd 1, start "-1", end "1"')
        assert drafted(text) == [("bell_frame", message)]


def test_a_bell_curve_peak_reaches_over_half_its_axes_and_not_past_the_top() -> None:
    standard = 'mean 0, sd 1, start "-1", end "1"'
    for axes in ("x -3..3 y 0..0.4", "x -3..3 y 0..0.79", "x -3..3 y -0.1..0.5"):
        assert drafted(belled(standard, axes)) == []
    peak = "n's peak, 0.399 at x = 0,"
    cases = [
        ("x -3..3 y 0..0.35", f"{peak} rises above ax, whose y runs 0..0.35"),
        ("x -3..3 y 0..0.85", f"{peak} fills under half the height of ax, whose y runs 0..0.85"),
        ("x -3..3 y 0.5..1", "n's tails fall to y = 0, below ax, whose y runs 0.5..1"),
    ]
    for axes, fault in cases:
        message = f"{fault}; run y from 0 to about 0.5"
        assert drafted(belled(standard, axes)) == [("bell_frame", message)]
    wide = belled('mean 100, sd 15, start "100", end "130"', "x 55..145 y 0..0.1")
    message = (
        "n's peak, 0.0266 at x = 100, fills under half the height of ax, whose y runs 0..0.1; "
        "run y from 0 to about 0.04"
    )
    assert drafted(wide) == [("bell_frame", message)]


@pytest.mark.parametrize("sd", [0.045, 0.45, 1, 4.5, 4.74, 15])
def test_a_bell_curve_y_hint_names_a_frame_the_check_accepts(sd: float) -> None:
    slots = f'mean 50, sd {sd:g}, start "50", end "{50 + sd:g}"'
    x = f"x {50 - 3 * sd:g}..{50 + 3 * sd:g}"
    [(code, message)] = drafted(belled(slots, f"{x} y 0..1000"))
    top = message.rpartition("run y from 0 to about ")[2]
    assert code == "bell_frame"
    assert drafted(belled(slots, f"{x} y 0..{top}")) == []


def test_a_bell_curve_shades_between_start_and_end_read_against_its_mean_and_sd() -> None:
    scene, problems = compiled(
        belled('mean 1, sd 0.5, start "mean - sd", end "mean + 2 * sd"', "x -1..3 y 0..1"), DRAFTS
    )
    assert scene is not None, problems
    objects = {o.name: o for o in scene.objects}
    shade = objects["n_shade"].settings
    bounds = [evaluate(shade[key].tree, {}, Budget(1000)) for key in ("from", "to")]
    assert bounds == [0.5, 2]
    marks = [
        evaluate(objects[name].settings["at"].tree, {}, Budget(1000))
        for name in ("n_top", "n_low", "n_high")
    ]
    assert marks == [1, 0.5, 1.5]


@pytest.mark.parametrize("text", GROWN["bell_curve"].examples)
def test_every_grown_bell_curve_example_passes_under_the_shipped_catalogue(text: str) -> None:
    assert drafted(text, CATALOGUE) == []


def forced(axes: str) -> str:
    return (
        f"ax = axes {axes}\nuse pattern free_body as c with space ax, f1 (0, -2), "
        'name1 "weight 2 N", f2 (0, 2), name2 "normal 2 N", f3 (2, 0), name3 "push 2 N"\n'
        "step 1: draw ax; arrive c then act c"
    )


def test_a_free_body_draws_its_forces_on_axes_within_two_to_one() -> None:
    for axes in ("x -2..2 y -2..2", "x -4..4 y -2..2", "x -2..2 y -4..4"):
        assert drafted(forced(axes)) == []
    unscaled = "so its units differ across and up and c's arrows are not to scale"
    assert drafted(forced("x -5..5 y -2..2")) == [
        (
            "force_scale",
            f"ax runs x -5..5 and y -2..2, {unscaled}; keep the ranges of ax within 2:1",
        )
    ]
    assert drafted(forced("x -2..2 y -5..5")) == [
        (
            "force_scale",
            f"ax runs x -2..2 and y -5..5, {unscaled}; keep the ranges of ax within 2:1",
        )
    ]


@pytest.mark.parametrize("text", GROWN["free_body"].examples)
def test_every_grown_free_body_example_passes_under_the_shipped_catalogue(text: str) -> None:
    assert drafted(text, CATALOGUE) == []


def test_a_timeline_holds_two_to_eight_events_each_later_than_the_last() -> None:
    def timeline(*events: str) -> str:
        return f"t = timeline items [{', '.join(events)}]\nstep 1: draw t"

    def held(n: int) -> list[str]:
        return [f'({1900 + k}, "event {k}")' for k in range(n)]

    assert drafted(timeline(*held(2))) == []
    assert drafted(timeline(*held(8))) == []
    assert drafted(timeline('(-776, "first games")', '(-0.5, "a")', '(2.25, "b")')) == []
    for n, code in ((0, "too_few"), (1, "too_few"), (9, "over_cap")):
        noun = "event" if n == 1 else "events"
        message = f"t holds {n} {noun}; a timeline holds 2 to 8"
        assert drafted(timeline(*held(n))) == [(code, message)]
    order = "t's events run earliest first; 1947 comes after 1958"
    assert drafted(timeline('(1958, "chip")', '(1947, "transistor")')) == [("event_order", order)]
    same = "t has two events at 1947; give each event its own date"
    assert drafted(timeline('(1947, "a")', '(1947, "b")')) == [("event_order", same)]
    late = timeline('(1, "a")', '(2, "b")', '(3, "c")', '(2.5, "d")')
    assert drafted(late) == [("event_order", "t's events run earliest first; 2.5 comes after 3")]


def test_a_timeline_event_says_what_happened_in_at_most_28_characters() -> None:
    def timeline(text: str) -> str:
        return f't = timeline items [(1947, "transistor"), (1958, "{text}")]\nstep 1: draw t'

    assert drafted(timeline("x" * 28)) == []
    long = "an event's text holds at most 28 characters; 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxx' holds 29"
    assert drafted(timeline("x" * 29)) == [("over_cap", long)]
    empty = "t's event at 1958 says nothing; its text says what happened"
    assert drafted(timeline("")) == [("setting_type", empty)]
    assert drafted(timeline("   ")) == [("setting_type", empty)]
    assert [code for code, _ in drafted(timeline("see run_loop()"))] == ["source_shape"]
    pairs = 't\'s items are pairs of a date and quoted text, such as (1947, "the transistor")'
    for items in ("[(1947, a), (1958, b)]", '[("a", 1947), ("b", 1958)]', "[1947, 1958]"):
        assert drafted(f"t = timeline items {items}\nstep 1: draw t") == [("setting_type", pairs)]


def test_a_neural_network_holds_two_to_five_layers_of_one_to_five_nodes() -> None:
    def network(counts: list[int]) -> str:
        edges = ", ".join(
            "[" + ", ".join("[" + ", ".join(["0.1"] * a) + "]" for _ in range(b)) + "]"
            for a, b in pairwise(counts)
        )
        x = ", ".join(["1"] * counts[0])
        return f"n = neural_network nodes {counts} x [{x}] edges [{edges}]\nstep 1: draw n"

    for counts in ([1, 1], [5, 5, 5, 5, 5], [3, 1, 4]):
        assert drafted(network(counts)) == []
    assert drafted(network([2])) == [("too_few", "n has 1 layer; a network has 2 to 5")]
    many = [("over_cap", "n has 6 layers; a network has 2 to 5")]
    assert drafted(network([1] * 6)) == many
    wide = [("over_cap", "layer 3 of n holds 6 nodes; a layer holds 1 to 5")]
    assert drafted(network([2, 2, 6])) == wide
    whole = "n's nodes lists each layer's node count, input first, such as [2, 3, 1]"
    for nodes in ("[2, 1.5]", "[a, b]", '["2", "1"]'):
        text = f"n = neural_network nodes {nodes} x [1, 1] edges [[[1, 1]]]\nstep 1: draw n"
        assert drafted(text) == [("setting_type", whole)]


def test_a_neural_network_takes_one_weight_from_each_node_before() -> None:
    def network(x: str, edges: str, before: str = "") -> str:
        line = f"n = neural_network nodes [2, 2, 1] x {x} edges {edges}"
        return f"{before}{line}\nstep 1: draw n"

    good = "[[[0.5, -1], [w, 0.2]], [[1, -1]]]"
    assert drafted(network("[1, a]", good, "a = dial 1 range 0..2\nw = dial 1 range -1..1\n")) == []
    assert drafted(network("[1]", good, "w = dial 1 range -1..1\n")) == [
        ("setting_type", "n's x holds 1 values; its input layer has 2 nodes")
    ]
    short = "n's edges hold 1 list; it needs one for each of its 2 layers after the input, each "
    short += "a list of node lists"
    assert drafted(network("[1, 1]", "[[[0.5, -1], [1, 0.2]]]")) == [("setting_type", short)]
    assert drafted(network("[1, 1]", "[[[0.5, -1]], [[1, -1]]]")) == [
        (
            "setting_type",
            "n's edges into layer 2 hold 1 list; give one list of weights for each of its 2 nodes",
        )
    ]
    assert drafted(network("[1, 1]", "[[[0.5, -1], [1]], [[1, -1]]]")) == [
        (
            "setting_type",
            "node 2 of layer 2 in n takes 2 weights, one from each node of layer 1; it has 1",
        )
    ]
    flat = "n's edges into layer 3 are not a list; give one list of weights for each of its 1 node"
    assert drafted(network("[1, 1]", "[[[0.5, -1], [1, 1]], 1]")) == [("setting_type", flat)]
    numbers = "n's weights and inputs are numbers or number dials, such as 0.5 or w"
    assert drafted(network("[1, 1]", '[[[0.5, "a"], [1, 1]], [[1, -1]]]')) == [
        ("setting_type", numbers)
    ]
    unknown = [("unknown_name", "q is not declared; declare it before this line")]
    assert drafted(network("[1, q]", "[[[0.5, -1], [1, 1]], [[1, -1]]]")) == unknown
    listed = "order is of kind dial; a weight or an input is a number or a number dial"
    text = network("[1, 1]", "[[[0.5, order], [1, 1]], [[1, -1]]]", "order = dial [a, b]\n")
    assert drafted(text) == [("wrong_kind", listed)]


def test_a_neural_network_reads_at_most_three_dials_and_counts_inside_its_layers() -> None:
    dials = "".join(f"{name} = dial 1 range 0..1\n" for name in "abcd")

    def network(x: str, first: str, extra: str = "") -> str:
        line = f"n = neural_network nodes [2, 2, 1] x {x} edges [[{first}, [1, 1]], [[1, 1]]]"
        return f"{dials}{line}{extra}\nstep 1: draw n"

    assert drafted(network("[a, b]", "[c, 1]")) == []
    assert drafted(network("[a, a]", "[a, a]")) == []
    four = "n reads 4 dials; a network reads at most 3, so the learner can follow what turns"
    assert drafted(network("[a, b]", "[c, d]")) == [("over_cap", four)]
    for count in ("0", "1", "2"):
        assert drafted(network("[1, 1]", "[1, 1]", f" count {count}")) == []
    for count in ("3", "-1", "0.5"):
        message = f"n's count is {count}; it is a whole number from 0 to 2, the layers after the "
        message += "input whose values have arrived"
        assert drafted(network("[1, 1]", "[1, 1]", f" count {count}")) == [("outside", message)]
    walked = "k = dial 0 range 0..2 by 1\n"
    text = walked + network("[1, 1]", "[1, 1]", " count k")
    assert drafted(text) == []
    past = "n's count reads k, which runs 0..3; a count runs 0 to 2, so give k a range inside 0..2"
    text = "k = dial 0 range 0..3 by 1\n" + network("[1, 1]", "[1, 1]", " count k")
    assert drafted(text) == [("outside", past)]


def test_every_neural_network_value_stays_under_100_over_its_dials_whole_ranges() -> None:
    def network(x: str, weight: str, before: str = "") -> str:
        line = f"n = neural_network nodes [2, 1] x {x} edges [[[{weight}, 1]]]"
        return f"{before}{line}\nstep 1: draw n"

    assert drafted(network("[49, 50]", "1")) == []
    over = "n's node values reach 100; keep every value under 100 in size so it fits its node"
    assert drafted(network("[50, 50]", "1")) == [("outside", over)]
    under = "n's node values reach -101; keep every value under 100 in size so it fits its node"
    assert drafted(network("[-51, -50]", "1")) == [("outside", under)]
    turned = network("[10, 10]", "w", "w = dial 1 range -8..8\n")
    assert drafted(turned) == []
    turned = network("[10, 10]", "w", "w = dial 1 range -8..10\n")
    reach = "n's node values reach 110 at w = 10; keep every value under 100 in size so it fits "
    assert drafted(turned) == [("outside", reach + "its node")]
    hidden = "n = neural_network nodes [1, 1, 1] x [50] edges [[[-3]], [[1]]]\nstep 1: draw n"
    assert drafted(hidden) == []


def test_a_neural_network_value_peaking_inside_a_dials_range_is_found() -> None:
    def network(dial: str, out: str, after: str = "") -> str:
        hidden = "[[90, 0], [90, -5.625], [90, -11.25]]"
        line = f"n = neural_network nodes [2, 3, 1] x [a, 1] edges [{hidden}, [{out}]]"
        return f"a = dial {dial} range 0..1\n{line}\nstep 1: draw n{after}"

    peak = "n's node values reach 101.25 at a = 0.0625; keep every value under 100 in size so it "
    peak += "fits its node"
    assert drafted(network("0", "[18, -36, 18]", "\nstep 2: turn a to 0.0625")) == [
        ("outside", peak)
    ]
    assert drafted(network("0.0625", "[18, -36, 18]")) == [("outside", peak)]
    far = "n's node values reach 562500 at a = 0.0625; keep every value under 100 in size so it "
    far += "fits its node"
    assert drafted(network("0", "[1e5, -2e5, 1e5]")) == [("outside", far)]
    assert drafted(network("0", "[17, -34, 17]")) == []


def test_a_neural_network_too_close_to_100_to_prove_is_refused() -> None:
    def network(top: str) -> str:
        dials = f"a = dial 0 range 0..{top}\nb = dial 0 range 0..{top}\n"
        edges = "[[[2, 0], [1, 0], [0, 2], [0, 1]], [[1, -1, 1, -1]]]"
        return f"{dials}n = neural_network nodes [2, 4, 1] x [a, b] edges {edges}\nstep 1: draw n"

    assert drafted(network("49.9999999999")) == []
    close = "n's node values may reach 100 near a = 50, b = 50; keep every value under 100 in size "
    close += "so it fits its node"
    assert drafted(network("49.99999999999999")) == [("outside", close)]


@pytest.mark.parametrize("text", GROWN["neural_network"].examples)
def test_every_grown_neural_network_example_passes_with_its_drafted_card(text: str) -> None:
    assert drafted(text) == []


def test_a_pie_holds_one_to_eight_named_slices_above_zero() -> None:
    def pie(items: str) -> str:
        return f"p = pie items [{items}]\nstep 1: draw p"

    assert drafted(pie("(all, 1)")) == []
    assert drafted(pie(", ".join(f"(s{n}, 0.5)" for n in range(8)))) == []
    nine = ", ".join(f"(s{n}, 1)" for n in range(9))
    assert drafted(pie(nine)) == [("over_cap", "p holds 9 slices; a pie holds at most 8")]
    assert drafted(pie("")) == [
        ("pie_items", "p holds no slices; items lists each slice as a name and its value")
    ]
    pairs = ("pie_items", "p's items are pairs of a name and a number, such as (rent, 900)")
    assert drafted(pie("rent, food")) == [pairs]
    assert drafted(pie("(rent, 1, 2)")) == [pairs]
    assert drafted(pie("(a, 1), (b, 2), (a, 3), (b, 4)")) == [
        ("pie_items", "p names two slices a; name each once"),
        ("pie_items", "p names two slices b; name each once"),
    ]
    assert drafted(pie("(a, 0), (b, -2), (c, 0.001)")) == [
        ("outside", "p's slice a is 0; every slice needs a value above 0"),
        ("outside", "p's slice b is -2; every slice needs a value above 0"),
    ]


def _tree(nodes: str, edges: str) -> str:
    return f"t = tree nodes [{nodes}] edges [{edges}]\nstep 1: draw t"


def test_a_tree_holds_two_to_fifteen_named_nodes_each_once() -> None:
    names = [f"n{k}" for k in range(16)]

    def chained(n: int) -> str:
        edges = ", ".join(f"(n{k // 2}, n{k})" for k in range(1, n))
        return _tree(", ".join(names[:n]), edges)

    assert drafted(chained(2)) == []
    assert drafted(chained(15)) == []
    for n, code in ((1, "too_few"), (16, "over_cap")):
        noun = "node" if n == 1 else "nodes"
        assert drafted(chained(n)) == [(code, f"t holds {n} {noun}; a tree holds 2 to 15")]
    twice = [("duplicate_node", "t names a twice; each node is named once")]
    assert drafted(_tree("a, b, a", "(a, b)")) == twice
    assert drafted(_tree("1, 2", "(1, 2)")) == [
        ("setting_type", "nodes holds names, such as [a, b]")
    ]
    assert [code for code, _ in drafted(_tree("main, parse_args", "(main, parse_args)"))] == [
        "source_shape"
    ]


def test_every_tree_node_but_the_first_hangs_from_exactly_one_parent() -> None:
    assert drafted(_tree("a, b, c", "(a, b), (a, c)")) == []
    assert drafted(_tree("c, a, b", "(c, a), (a, b)")) == []
    pair = "an edge is a pair of a parent and its child, such as (a, b)"
    for edges, shown in (("(a, b, 5)", "(a, b, 5)"), ("a, b", "a"), ("(a, (b, c))", "(a, (b, c))")):
        message = f"t's edge {shown} is not an edge; {pair}"
        assert drafted(_tree("a, b, c", edges)) == [("edge_shape", message)]
    unknown = "t's edge (a, d) names d, which is not one of its nodes; its nodes are a, b"
    assert drafted(_tree("a, b", "(a, d)")) == [("unknown_name", unknown)]
    refused = {
        "(a, b), (b, b)": "t's edge (b, b) joins b to itself; an edge joins a parent to a child",
        "(b, a)": "t's edge (b, a) leads down to a, its root; the root is the first node and has "
        "no parent",
        "(a, b), (a, b)": "t joins a to b twice; join a parent to a child once",
        "(a, b), (a, c), (b, c)": "c has two parents in t, a and b; in a tree each node hangs "
        "from one parent",
        "(a, b)": "c hangs from no parent in t; give it an edge from its parent, as in (a, c)",
    }
    for edges, message in refused.items():
        nodes = "a, b" if edges in ("(a, b), (b, b)", "(b, a)", "(a, b), (a, b)") else "a, b, c"
        assert drafted(_tree(nodes, edges)) == [("edge_shape", message)], edges
    looped = "c is not below the root a of t; its parents run in a loop"
    assert drafted(_tree("a, b, c, d", "(a, b), (c, d), (d, c)")) == [("edge_shape", looped)]


def test_a_tree_holds_at_most_five_levels_and_eight_leaves() -> None:
    def chain(n: int) -> str:
        names = [chr(ord("a") + k) for k in range(n)]
        return _tree(", ".join(names), ", ".join(f"({a}, {b})" for a, b in pairwise(names)))

    def fan(n: int) -> str:
        leaves = [f"k{k}" for k in range(n)]
        return _tree(", ".join(["r", *leaves]), ", ".join(f"(r, {leaf})" for leaf in leaves))

    assert drafted(chain(5)) == []
    deep = "t is 6 levels deep; a tree holds at most 5 levels, the root's included"
    assert drafted(chain(6)) == [("over_cap", deep)]
    assert drafted(fan(8)) == []
    wide = "t has 9 nodes with no children; a tree holds at most 8, so it fits across the board"
    assert drafted(fan(9)) == [("over_cap", wide)]


def test_a_venn_holds_two_or_three_sets_and_gives_each_region_once() -> None:
    def venn(nodes: str, items: str) -> str:
        return f"v = venn nodes [{nodes}] items [{items}]\nstep 1: draw v"

    two = "(a, 1), ((a, b), 2), (b, 3)"
    three = '(a, 1), (b, 2), (c, 3), ((a, b), 4), ((b, c), 5), ((c, a), 6), ((a, b, c), "all")'
    assert drafted(venn("a, b", two)) == []
    assert drafted(venn("a, b", "(b, 3), ((b, a), 2), (a, 1)")) == []
    assert drafted(venn("a, b, c", three)) == []
    assert drafted(venn("a", "(a, 1)")) == [("too_few", "v holds 1 set; a venn holds 2 or 3")]
    assert drafted(venn("a, b, c, d", two)) == [("over_cap", "v holds 4 sets; a venn holds 2 or 3")]
    region = "venn_region"
    assert drafted(venn("a, b, c", "(a, 1), (b, 2), ((a, b, c), 3)")) == [
        (region, f"v leaves out the region {each}; items gives each of its 7 regions once")
        for each in ("c", "(a, b)", "(a, c)", "(b, c)")
    ]
    assert drafted(venn("a, b", two + ", ((b, a), 4)")) == [
        (region, "v gives the region (a, b) twice; give each region once")
    ]
    assert drafted(venn("a, b", "(a, 1), ((a, b, c), 2), (b, 3)")) == [
        (region, "v's region (a, b, c) names c, which is not one of its sets a, b")
    ]
    long = '"0123456789"'
    assert drafted(venn("a, b", f"(a, {long}), ((a, b), 2), (b, 3)")) == []
    assert drafted(venn("a, b, c", three.replace('"all"', long))) == []
    assert [
        code for code, _ in drafted(venn("a, b, c", three.replace('"all"', '"0123456789x"')))
    ] == ["over_cap"]
    assert drafted(venn("a, b", "(a, 1234567), ((a, b), 2), (b, 3)")) == []
    over = "a region's text in a venn of 3 sets holds at most 10 characters; '12345678901' holds 11"
    assert drafted(venn("a, b, c", three.replace('"all"', "12345678901"))) == [("over_cap", over)]


def test_a_stack_pushes_and_pops_at_its_top_and_holds_at_most_eight_boxes() -> None:
    text = "s = stack items [a]\nstep 1: draw s; push s, b then push s, c\nstep 2: pop_top s"
    scene, problems = compiled(text, DRAFTS)
    assert scene is not None, problems
    assert [snapshot["s.items"] for snapshot in scene.snapshots] == [
        ["a"],
        ["a", "b", "c"],
        ["a", "b"],
    ]
    assert drafted("s = stack items []\nstep 1: draw s") == []
    eight = ", ".join("abcdefgh")
    assert drafted(f"s = stack items [{eight}]\nstep 1: draw s") == []
    assert drafted(f"s = stack items [{eight}, i]\nstep 1: draw s") == [
        ("over_cap", "s holds 9 items; a stack holds at most 8")
    ]
    assert drafted(f"s = stack items [{eight}]\nstep 1: draw s; pop_top s then push s, i") == []
    assert drafted(f"s = stack items [{eight}]\nstep 1: draw s then push s, i") == [
        ("over_cap", "s would hold 9 items; a stack holds at most 8")
    ]
    assert drafted("s = stack items [a]\nstep 1: draw s; pop_top s then pop_top s") == [
        ("setting_type", "s is empty, so there is no top item to take off")
    ]
    assert drafted("q = queue items []\nstep 1: draw q; dequeue q") == []


def test_a_stack_names_values_only_for_boxes_it_holds() -> None:
    def stack(framed: str, steps: str = "step 1: draw s") -> str:
        return f"s = stack items [main] names [{framed}]\n{steps}"

    assert drafted(stack('(main, "n = 3")')) == []
    assert (
        drafted(stack('(fact, "n = 2")', "step 1: draw s; push s, fact\nstep 2: pop_top s")) == []
    )
    assert drafted(stack('(main, "lo = 10, hi = 99")')) == []
    never = "s's names gives values to fact, which it never holds; "
    never += "name a box its items start with or a push puts on it"
    assert drafted(stack('(fact, "n = 2")')) == [("unknown_name", never)]
    over = "a box's values in a stack hold at most 16 characters; 'lo = 10, hi = 100' holds 17"
    assert drafted(stack('(main, "lo = 10, hi = 100")')) == [("over_cap", over)]
    twice = "s gives the box main its values twice; give each box once"
    assert drafted(stack('(main, "a"), (main, "b")')) == [("setting_type", twice)]
    pairs = 's\'s names are pairs of a box and the values it holds, such as (fact3, "n = 3")'
    for given in ("(main, 3)", 'main, "n = 3"', '(main, "a", "b")', '("main", "a")'):
        assert drafted(stack(given)) == [("setting_type", pairs)], given


def circled(slots: str, axes: str = "x -1.5..1.5 y -1.5..1.5") -> str:
    return (
        f"ax = axes {axes}\nuse pattern unit_circle as u with space ax, {slots}\n"
        "step 1: draw ax; arrive u\nstep 2: reach u\nstep 3: across u\nstep 4: rise u"
    )


def test_a_unit_circle_radius_ends_on_the_circle() -> None:
    for slots in (
        "cosine 0.6, sine 0.8, angle 0..0.927",
        "cosine 0.995, sine 0.1, angle 0..0.1",
        "cosine -0.5, sine 0.866, angle 0..2.094",
    ):
        assert drafted(circled(slots)) == []
    off = "cosine 0.6 and sine 0.6 of u are no point of the unit circle: cosine^2 + sine^2 is "
    assert drafted(circled("cosine 0.6, sine 0.6, angle 0..0.785")) == [
        ("unit_circle", off + "0.72, not 1; such as cosine 0.6, sine 0.8")
    ]
    past = "cosine 1.2 and sine 0.8 of u are no point of the unit circle: cosine^2 + sine^2 is "
    assert drafted(circled("cosine 1.2, sine 0.8, angle 0..0.588")) == [
        ("unit_circle", past + "2.08, not 1; such as cosine 0.6, sine 0.8")
    ]


def test_a_unit_circle_angle_turns_from_the_x_axis_to_the_radius() -> None:
    for slots in (
        "cosine -0.8, sine -0.6, angle 0..3.785",
        "cosine 0.8, sine -0.6, angle 0..5.64",
    ):
        assert drafted(circled(slots)) == []
    cases = [
        ("cosine 0.6, sine 0.8, angle 0..0.5", "0..0.5", "(0.6, 0.8)", "0.927"),
        ("cosine 0.6, sine 0.8, angle 0.2..0.927", "0.2..0.927", "(0.6, 0.8)", "0.927"),
        ("cosine 0.8, sine -0.6, angle 0..0.6435", "0..0.6435", "(0.8, -0.6)", "5.640"),
        ("cosine 0.8, sine -0.6, angle -0.6435..0", "-0.6435..0", "(0.8, -0.6)", "5.640"),
    ]
    for slots, span, tip, theta in cases:
        message = (
            f"angle of u is {span}; the radius to {tip} turns 0..{theta} from the positive x axis"
        )
        assert drafted(circled(slots)) == [("unit_circle", message)]


def test_a_unit_circle_on_an_axis_is_the_vector_length_refusal() -> None:
    assert drafted(circled("cosine 1, sine 0, angle 0..6.283")) == [
        ("no_length", "u_sin_leg has no length; its tip and tail are both (1, 0)")
    ]


@pytest.mark.parametrize("text", GROWN["unit_circle"].examples)
def test_every_grown_unit_circle_example_passes_under_the_shipped_catalogue(text: str) -> None:
    assert drafted(text, CATALOGUE) == []


def test_a_balance_pan_holds_one_to_four_kinds_and_at_most_twelve_boxes() -> None:
    def balance(left: str, right: str = "(1, 2)", dials: str = "") -> str:
        return f"{dials}s = balance left [{left}] right [{right}]\nstep 1: draw s"

    assert drafted(balance("(1, 3), (2, 3), (3, 3), (4, 3)", "(5, 12)")) == []
    five = "(1, 1), (2, 1), (3, 1), (4, 1), (5, 1)"
    assert drafted(balance(five)) == [("over_cap", "s's left pan holds 5 kinds of box; at most 4")]
    assert drafted(balance("(1, 6), (2, 7)")) == [
        ("over_cap", "s's left pan holds 13 boxes; at most 12")
    ]
    turning = "k = dial 0 range 0..2\n"
    assert drafted(balance('(1, "10 + k")', dials=turning)) == []
    assert drafted(balance('(1, "11 + k")', dials=turning)) == [
        ("over_cap", "s's left pan holds 13 boxes at k = 2; at most 12")
    ]
    assert drafted(balance("(1, k)", dials="k = dial 0 range 0..2.5\n")) == [
        ("setting_type", "s's left pan holds 2.5 of 1 at k = 2.5; a count is a whole number")
    ]


def test_a_balance_name_box_keeps_one_weight_on_both_pans() -> None:
    def balance(left: str, right: str, dials: str = "") -> str:
        return f"{dials}s = balance left [{left}] right [{right}]\nstep 1: draw s"

    assert drafted(balance("(x, 1, 4), (1, 3)", "(x, 0, 4), (1, 7)")) == []
    assert drafted(balance("(x, 1, w)", "(x, 1, w), (1, 2)", "w = dial 1 range 0..3\n")) == []
    assert drafted(balance("(x, 1, 4)", "(x, 1, 4.5)")) == [
        ("balance_weight", "s weighs x as 4 and as 4.5; a box weighs the same on both pans")
    ]
    assert drafted(balance("(x, 1, w)", "(x, 1, 2)", "w = dial 1 range 0..3\n")) == [
        ("balance_weight", "s weighs x as w and as 2; a box weighs the same on both pans")
    ]
    assert drafted(balance("(0, 3)", "(0.25, 2)")) == []
    assert drafted(balance("(H2O, 1, 18)", "(2, 9)")) == []
    assert drafted(balance("(1, 1)", "(0.125, 1)")) == [
        ("over_cap", "s's box 0.125 has 5 characters; a box holds at most 4")
    ]


def _grid(items: str, rest: str = "", steps: str = "") -> str:
    return f"g = grid items [{items}]{rest}\nstep 1: draw g{steps}"


MAZE = '"S..#", ".#..", "...G"'


def test_a_grid_holds_one_to_ten_rows_and_columns_of_one_form() -> None:
    assert drafted(_grid(", ".join(['"."'] * 10))) == []
    assert drafted(_grid(", ".join(['"."'] * 11))) == [("over_cap", "g holds 11 rows; at most 10")]
    assert drafted(_grid('"' + "." * 10 + '"')) == []
    assert drafted(_grid('"' + "." * 11 + '"')) == [("over_cap", "g holds 11 columns; at most 10")]
    assert drafted(_grid("[1, 2], [3, 4]")) == []
    mixed = "every row of g takes one form: all maps in quoted text or all lists"
    assert drafted(_grid('"..", [1, 2]')) == [("setting_type", mixed)]
    uneven = "row 2 of g holds 1 cells; each row holds as many cells as the first, 2"
    assert drafted(_grid('"..", "."')) == [("setting_type", uneven)]
    assert drafted(_grid("[1, 2], [3]")) == [("setting_type", uneven)]


def test_a_map_row_writes_open_cells_walls_one_start_and_one_goal() -> None:
    assert drafted(_grid(MAZE)) == []
    assert drafted(_grid('"...", "..."')) == []
    marks = ". for an open cell, # for a wall, S for the start, G for the goal"
    assert drafted(_grid('"S.o"')) == [
        ("setting_type", f"row 1 of g holds o; a map writes {marks}")
    ]
    two = "g holds 2 cells marked G; a map has one goal at most"
    assert drafted(_grid('"G..", "..G"')) == [("over_cap", two)]


def test_a_list_cell_is_a_number_or_a_name_written_in_four_characters() -> None:
    assert drafted(_grid("[BB, Bb], [Bb, bb]")) == []
    assert drafted(_grid("[0.25, -1.5]")) == []
    long = "a grid's cell holds at most 4 characters; b1 holds 0.125, 5"
    assert drafted(_grid("[1, 0.125]")) == [("over_cap", long)]
    text = "a grid's cells in a list row are numbers or names, such as 3 or Bb"
    assert drafted(_grid('[1, "x"]')) == [("setting_type", text)]


def test_a_grid_range_shades_list_cells_that_lie_inside_it() -> None:
    assert drafted(_grid("[0, 0.5], [1, 0.25]", " range 0..1")) == []
    outside = "g's cell a2, 2, is outside its range 0..1"
    assert drafted(_grid("[0, 0.5], [2, 0.25]", " range 0..1")) == [("outside", outside)]
    maps = "g's rows are maps; range shades the cells of list rows by their numbers"
    assert drafted(_grid(MAZE, " range 0..1")) == [("setting_type", maps)]
    named = "g's cell a1, a, is not a number; range shades cells by their numbers"
    assert drafted(_grid("[a, 1]", " range 0..1")) == [("setting_type", named)]


def test_grid_headers_give_one_per_column_and_one_per_row() -> None:
    assert drafted(_grid("[1, 2], [3, 4]", " x [a, b] y [1, 2]")) == []
    columns = "g's x gives 1 column headers; it has 2 columns"
    assert drafted(_grid("[1, 2], [3, 4]", " x [a]")) == [("setting_type", columns)]
    rows = "g's y gives 3 row headers; it has 2 rows"
    assert drafted(_grid("[1, 2], [3, 4]", " y [a, b, c]")) == [("setting_type", rows)]
    header = "a header is a number or a name of at most 4 characters, such as 1 or B"
    assert drafted(_grid("[1, 2]", " x [alpha, b]")) == [("setting_type", header)]


def test_a_grid_visit_names_an_open_cell_once() -> None:
    walk = "\nstep 2: visit g, a1 then visit g, b1 then visit g, c1"
    assert drafted(_grid(MAZE, steps=walk)) == []
    assert drafted(_grid("[1, 2], [3, 4]", steps="\nstep 2: visit g, b2")) == []
    stray = "e1 is not a cell of g; its cells run from a1 to d3, a column letter then a row number"
    assert drafted(_grid(MAZE, steps="\nstep 2: visit g, e1")) == [("unknown_name", stray)]
    wall = "d1 is a wall of g; visit marks an open cell"
    assert drafted(_grid(MAZE, steps="\nstep 2: visit g, d1")) == [("wrong_target", wall)]
    again = drafted(_grid(MAZE, steps="\nstep 2: visit g, a1\nstep 3: visit g, a1"))
    assert [code for code, _ in again] == ["wrong_target"]
    assert again[0][1].startswith("a1 is already visited in g; visit marks a cell only once")


def test_a_part_bar_takes_parts_or_up_to_four_bars_of_parts() -> None:
    def tape(items: str) -> str:
        return f"t = part_bar items [{items}]\nstep 1: draw t"

    shapes = "t's items are parts, each a name and its value such as (rent, 900) or "
    shapes += (
        '(rest, 300, "?"), or stacked bars, each a name and its parts such as (Ann, [(unit, 12)])'
    )
    assert drafted(tape('(a, 12), (b, 10), (c, 8, "?")')) == []
    assert drafted(tape("(A, [(u, 1)]), (B, [(u, 1), (u, 1)])")) == []
    assert drafted(tape("(a, 1), (A, [(u, 1)])")) == [("part_bar_items", shapes)]
    assert drafted(tape("(a, 1, 2)")) == [("part_bar_items", shapes)]
    assert drafted(tape("(a, [(u, 1)], 2)")) == [("part_bar_items", shapes)]
    four = ", ".join(f"({bar}, [(u, 1)])" for bar in "ABCD")
    assert drafted(tape(four)) == []
    assert drafted(tape(four + ", (E, [(u, 1)])")) == [
        ("over_cap", "t stacks 5 bars; a part bar stacks at most 4")
    ]
    twelve = ", ".join(["(a, 1)"] * 12)
    assert drafted(tape(twelve)) == []
    assert drafted(tape(twelve + ", (a, 1)")) == [
        ("over_cap", "t holds 13 parts; a bar holds at most 12")
    ]
    assert drafted(tape("(a, 1), (b, 1), (c, 1), (d, 1)")) == []
    assert [code for code, _ in drafted(tape("(a, 1), (b, 1), (c, 1), (d, 1), (e, 1)"))] == [
        "over_cap"
    ]


def test_a_table_column_with_a_number_holds_one_in_every_row() -> None:
    def table(*rows: str) -> str:
        return f't = table items [("price", "cups"), {", ".join(rows)}]\nstep 1: draw t'

    [(code, message)] = drafted(table("(four, 80)", "(above, 60)"))
    assert code == "table_column"
    assert "column 1 of t holds numbers" in message and "'above'" in message
    assert drafted(table("(4, 80)", "(5, 60)")) == []
    assert drafted(table("(4, 80)", '("?", "?")')) == []
    assert drafted(table("(four, eighty)", '("5 dollars", "sixty cups")')) == []
    assert drafted(table("(low, fewer)", "(high, more)")) == []
    [(_, last)] = drafted(table("(4, 80)", "(5, fewer)"))
    assert "column 2 of t" in last and "'fewer'" in last


@pytest.mark.parametrize("cell", ['"$4"', "four", '"4 dollars"', '"?"', '"$1,000"', "6", '"7.5%"'])
def test_a_number_column_passes_a_cell_that_begins_with_its_number(cell: str) -> None:
    assert (
        drafted(f't = table items [("price", "cups"), (5, 80), ({cell}, 60)]\nstep 1: draw t') == []
    )


@pytest.mark.parametrize("cell", ["above 4", "over four", "low", "about $4"])
def test_a_number_column_refuses_a_cell_that_only_holds_a_number(cell: str) -> None:
    script = f't = table items [("price", "cups"), (4, 80), ("{cell}", 60)]\nstep 1: draw t'
    [(code, message)] = drafted(script)
    assert code == "table_column"
    assert "column 1 of t holds numbers" in message and repr(cell) in message


def test_a_column_of_words_with_no_bare_number_is_left_alone() -> None:
    script = 't = table items [("price", "cups"), ("below 4", 80), ("above 4", 60)]\nstep 1: draw t'
    assert drafted(script) == []


@pytest.mark.parametrize(
    "rows",
    [
        '("one way", 5), ("round trip", 8)',
        '("3D view", 5), ("side view", 8)',
    ],
)
def test_a_label_opening_on_a_number_leaves_its_column_a_column_of_words(rows: str) -> None:
    assert drafted(f't = table items [("ticket", "price"), {rows}]\nstep 1: draw t') == []


@pytest.mark.parametrize(
    ("rows", "word"),
    [
        ('("four", 80), ("above", 60)', "above"),
        ('("Four", 80), ("above", 60)', "above"),
        ('("twenty five", 80), ("above", 60)', "above"),
        ('("twenty-five", 80), ("above", 60)', "above"),
        ('("4 dollars", 80), ("low", 60)', "low"),
        ('("$4", 80), ("low", 60)', "low"),
        ('("above 4", 120), (4, 80)', "above 4"),
    ],
)
def test_a_digit_opening_or_a_whole_number_word_makes_a_column_of_numbers(
    rows: str, word: str
) -> None:
    script = f't = table items [("price", "cups"), {rows}]\nstep 1: draw t'
    [(code, message)] = drafted(script)
    assert code == "table_column"
    assert "column 1 of t holds numbers" in message and repr(word) in message


def test_a_two_word_part_name_fits_at_its_exact_share() -> None:
    def tape(items: str) -> str:
        return f"t = part_bar items [{items}]\nstep 1: draw t"

    assert drafted(tape("(will_pay, 30), (will_pass, 90)")) == []
    [(code, message)] = drafted(tape("(will_pay, 29), (will_pass, 90)"))
    assert code == "part_bar_room"
    assert message.startswith("will_pay takes 24% of the longest bar, and its name needs 25%.")
    assert "never cut to a letter" in message


def test_a_part_bar_keeps_room_in_each_part_for_its_text() -> None:
    def tape(items: str, whole: str = "") -> str:
        return f"t = part_bar items [{items}]{whole}\nstep 1: draw t"

    assert drafted(tape("(a, 9), (b, 1)")) == []
    room = "b is 10, 9% of the longest bar, and its text needs 10%. The value is the lesson's "
    room += "figure and stays; never change it to make room. Draw this step with another block "
    room += "that can hold it, such as bars or a table."
    assert drafted(tape("(a, 101), (b, 10)")) == [("part_bar_room", room)]
    assert "shorten" not in room
    [(_, named)] = drafted(tape("(a, 50), (savings_fund, 10), (b, 40)"))
    assert "savings_fund takes 10% of the longest bar, and its name needs 35%" in named
    assert "never cut to a letter" in named and named.endswith("such as bars or a table.")
    assert "shorten" not in named
    assert drafted(tape('(a, 3), (b, 1, "?")')) == []
    assert [code for code, _ in drafted(tape('(a, 9), (b, 1, "?")'))] == []
    assert [code for code, _ in drafted(tape('(a, 9), (b, 1, "x =")'))] == ["part_bar_room"]
    assert drafted(tape("(a, 1), (ab, 1), (ab, 1), (a, 1)")) == []
    assert drafted(tape("(a, 1), (abcdefgh, 1), (a, 2)")) == []
    assert [code for code, _ in drafted(tape("(a, 1), (abcdefghi, 1), (a, 2)"))] == [
        "part_bar_room"
    ]
    assert drafted(tape("(A, [(u, 1)]), (B, [(u, 9), (v, 1)])")) == []
    assert drafted(tape("(a, 123456)")) == []
    assert [code for code, _ in drafted(tape("(a, 0.12345)"))] == ["over_cap"]
    assert drafted(tape("(a, 1)", ' of "0123456789abcdef"')) == []
    assert [code for code, _ in drafted(tape("(a, 1)", ' of "0123456789abcdefg"'))] == ["over_cap"]


def shaped(value: str, rest: str = "", before: str = "") -> str:
    return f"{before}abc = shape {value}{rest}\nstep 1: draw abc"


def test_a_shape_takes_corners_or_three_sides_and_keeps_every_corner_legible() -> None:
    for value in (
        "[(0, 0), (4, 0), (4, 3)]",
        "[3, 4, 5]",
        "[(0, 0), (6, 0), (6, 3), (3, 3), (3, 5), (0, 5)]",
        "[(0, 0), (4, 3), (4, 0)]",
    ):
        assert drafted(shaped(value)) == []
    assert drafted(shaped("[1, 2, 3]")) == [
        (
            "shape_sides",
            "abc's sides 1, 2 and 3 close no triangle: 3 is not shorter than the other two together",
        )
    ]
    assert drafted(shaped("[(0, 0), (4, 0), (0, 3), (4, 3)]")) == [
        ("shape_corner", "abc's sides 2 and 4 cross; list the corners in order round the shape")
    ]
    assert drafted(shaped("[(0, 0), (4, 0), (4, 0.9)]")) == [
        (
            "shape_corner",
            "abc's corner 1 is 12.7 degrees; each corner is at least 15 and at most 345",
        )
    ]
    spike = "[(0, 0), (4, 0), (4, 4), (2.3, 4), (2, 0.3), (1.7, 4), (0, 4)]"
    assert drafted(shaped(spike)) == [
        (
            "shape_corner",
            "abc's corner 5 is 350.7 degrees; each corner is at least 15 and at most 345",
        )
    ]
    assert drafted(shaped("[(0, 0), (2, 0), (4, 0), (2, 3)]")) == [
        ("shape_corner", "abc's corner 2 is a straight 180 degrees; leave it out")
    ]
    assert drafted(shaped("[(0, 0), (5, 0), (5, 5), (4.6, 5)]")) == [
        (
            "shape_corner",
            "abc's side 3 is 0.4 long, under a tenth of its longest side, 6.79",
        )
    ]
    nine = ", ".join(f"({x}, {y})" for x, y in [(0, 0), (2, 0), (3, 1), (3, 2), (2, 3)])
    nine += ", (1, 3), (0, 2), (-0.5, 1.5), (-0.5, 0.5)"
    assert drafted(shaped(f"[{nine}]")) == [("over_cap", "abc has 9 corners; a shape has 3 to 8")]


def test_a_dial_moves_one_corner_of_a_triangle_judged_at_its_ends() -> None:
    moving = "k = dial 1 range 0..5\n"
    assert drafted(shaped("[(0, 0), (6, 0), (k, 3)]", before=moving)) == []
    assert drafted(shaped("[(0, 0), (6, 0), (3, k)]", before=moving)) == [
        (
            "shape_corner",
            "abc's corner 1 is 0.0 degrees when k is 0; each corner is at least 15 and at most 345",
        )
    ]
    two = "run = dial 4 range 3..5\nrise = dial 3 range 2..4\n"
    assert drafted(shaped("[(0, 0), (4, 0), (run, rise)]", before=two)) == []
    low = "run = dial 4 range 3..5\nrise = dial 3 range 0.5..4\n"
    message = "abc's corner 1 is 9.5 degrees when rise is 0.5 and run is 3; each corner is at "
    message += "least 15 and at most 345"
    assert drafted(shaped("[(0, 0), (4, 0), (run, rise)]", before=low)) == [
        ("shape_corner", message)
    ]
    across = "k = dial 1 range -3..3\n"
    message = "abc's corner 3 lies on one side of the line through the other two when k is -3 "
    message += "and on the other when k is 3; keep it to one side"
    assert drafted(shaped("[(0, 0), (6, 0), (3, k)]", before=across)) == [("shape_corner", message)]
    turned = shaped("[(0, 0), (6, 0), (3, k)]", before=across) + "\nstep 2: turn k to 0"
    assert drafted(turned) == [("shape_corner", message)]
    assert drafted(shaped("[(k, 0), (6, 0), (k, 3)]", before=moving)) == [
        ("shape_dial", "dials move corners 1 and 3 of abc; a dial may move one corner")
    ]
    square = "[(0, 0), (4, 0), (k, 3), (0, 3)]"
    message = "a dial moves a corner of abc, which has 4 corners; only a triangle's corner may move"
    assert drafted(shaped(square, before=moving)) == [("shape_dial", message)]
    listed = "k = dial [a, b]\n"
    message = "a corner of abc takes numbers or number dials; k is no number dial"
    assert drafted(shaped("[(0, 0), (6, 0), (k, 3)]", before=listed)) == [("wrong_kind", message)]


def test_a_shape_names_each_corner_once_and_lists_known_marks() -> None:
    triangle = "[(0, 0), (4, 0), (4, 3)]"
    assert drafted(shaped(triangle, " nodes [A, B, C] items [lengths, angles, height]")) == []
    assert drafted(shaped(triangle, " nodes [A, B]")) == [
        ("shape_names", "abc names 2 corners and has 3; nodes names each corner once")
    ]
    assert drafted(shaped(triangle, " nodes [A, B, B]")) == [
        ("shape_names", "abc names two corners B; name each once")
    ]
    assert drafted(shaped(triangle, " items [ticks, area]")) == [
        (
            "shape_marks",
            "there is no mark area; the marks are lengths, angles, height, ticks and shade",
        )
    ]
    assert drafted(shaped(triangle, " items [shade, shade]")) == [
        ("shape_marks", "abc marks shade twice; mark each once")
    ]
    assert drafted(shaped("[(0, 0), (4, 0), (4, 3), (0, 3)]", " items [height]")) == [
        ("shape_marks", "height marks a triangle's height; abc has 4 corners")
    ]


@pytest.mark.parametrize("text", GROWN["shape"].examples)
def test_every_grown_shape_example_passes_under_the_shipped_catalogue(text: str) -> None:
    assert drafted(text, CATALOGUE) == []


def crossing(meet: str, axes: str = "x 0..10 y 0..100", cost: str = "fixed + 4 * x") -> str:
    return (
        f"ax = axes {axes}\nfixed = dial 30 range 30..48 by 6\n"
        f'revenue = plot "10 * x" on ax\ncost = plot "{cost}" on ax\n'
        f'use pattern curve_crossing as be with first revenue, second cost, meet "{meet}", '
        'caption "({x}, {y})"\n'
        "step 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed"
    )


def test_a_curve_crossing_meet_sits_where_its_curves_cross() -> None:
    assert drafted(crossing("fixed / 6")) == []
    off = "meet of be is 6, where revenue and cost are 60 and 54; they cross at x = 5"
    assert drafted(crossing("fixed / 5")) == [("crossing", off)]
    apart = (
        "meet of be is 5, where revenue and cost are 50 and 80; "
        "they do not cross where x runs 0..10"
    )
    assert drafted(crossing("fixed / 6", cost="fixed + 10 * x")) == [("crossing", apart)]


def test_a_curve_crossing_meet_passes_within_its_gap_of_the_second_curve() -> None:
    assert drafted(crossing("fixed / 6 + 0.08")) == []
    assert [code for code, _ in drafted(crossing("fixed / 6 + 0.09"))] == ["crossing"]


def test_a_curve_crossing_meet_is_checked_across_the_range_of_each_dial_it_reads() -> None:
    text = (
        'ax = axes x 0..2 y 0..4\nc = dial 1 range 0..4 live\nf = plot "x^2" on ax\n'
        'h = plot "c" on ax\n'
        'use pattern curve_crossing as q with first f, second h, meet "MEET", caption "({x}, {y})"\n'
        "step 1: draw ax; arrive q\nstep 2: join q; mark q\nstep 3: turn c to 4 over clause"
    )
    assert drafted(text.replace("MEET", "sqrt(c)")) == []
    off = "meet of q is 0.5 at c = 0.5, where f and h are 0.25 and 0.5; they cross at x = 0.7071"
    assert drafted(text.replace("MEET", "c")) == [("crossing", off)]


def test_a_curve_crossing_stays_inside_its_axes_and_its_plots_spans() -> None:
    assert drafted(crossing("fixed / 6", "x 0..8 y 0..80")) == []
    above = "be crosses at (6.125, 61.25) at fixed = 36.75, outside where x runs 0..10 and y 0..60"
    assert drafted(crossing("fixed / 6", "x 0..10 y 0..60")) == [("crossing", above)]
    right = "be crosses at (7.25, 72.5) at fixed = 43.5, outside where x runs 0..7 and y 0..100"
    assert drafted(crossing("fixed / 6", "x 0..7 y 0..100")) == [("crossing", right)]
    spanned = crossing("fixed / 6").replace(
        'cost = plot "fixed + 4 * x" on ax', 'cost = plot "fixed + 4 * x" on ax x 0..6'
    )
    short = "be crosses at (6.125, 61.25) at fixed = 36.75, outside where x runs 0..6 and y 0..100"
    assert drafted(spanned) == [("crossing", short)]


def test_a_curve_crossing_takes_two_plots_on_one_axes() -> None:
    same = crossing("fixed / 6").replace("second cost", "second revenue")
    assert drafted(same.replace("join be", "walk fixed")) == [
        ("crossing", "first and second of be are both revenue; name two plots")
    ]
    vector = crossing("fixed / 6").replace("second cost", "second v")
    vector = vector.replace("use pattern", "v = vector on ax to (3, 4)\nuse pattern")
    assert drafted(vector.replace("join be", "draw cost; draw v")) == [
        ("crossing", "second of be is v, of kind vector; it names a plot")
    ]
    apart = crossing("fixed / 6").replace(
        'cost = plot "fixed + 4 * x" on ax',
        'bx = axes x 0..10 y 0..100 below ax\ncost = plot "fixed + 4 * x" on bx',
    )
    assert drafted(apart.replace("join be", "draw bx; join be")) == [
        ("crossing", "first of be is on ax and second on bx; both curves share one axes")
    ]


def test_a_particle_box_holds_at_most_two_hundred_dots_at_every_dial_value() -> None:
    def box(items: str, dials: str = "") -> str:
        return f"t = dial 0 range 0..10\n{dials}gas = particle_box items [{items}] at t\nstep 1: draw gas"

    assert drafted(box("(air, 150), (helium, 50)")) == []
    assert drafted(box("(air, 150), (helium, 51)")) == [
        ("over_cap", "gas shows 201 dots; at most 200 in all")
    ]
    turning = "k = dial 0 range 0..60 by 1\n"
    assert drafted(box("(air, 150), (helium, k)", turning)) == [
        ("over_cap", "gas shows 210 dots at k = 60; at most 200 in all")
    ]
    assert drafted(box('(air, "200 - k"), (helium, k)', turning)) == []
    assert drafted(box("(air, 12), (helium, 3), (neon, 3)")) == []


def test_a_particle_box_reads_each_number_inside_its_range_fixed_or_dialled() -> None:
    def box(settings: str, dials: str = "") -> str:
        return f"t = dial 0 range 0..10\n{dials}gas = particle_box items [(air, 20)] at t {settings}\nstep 1: draw gas"

    assert drafted(box("rate 3 capacity 0.3 phase 0")) == []
    assert drafted(box("rate h", "h = dial 1 range 0.25..3\n")) == []
    assert drafted(box("capacity v", "v = dial 1 range 0.2..1\n")) == [
        ("outside", "gas's capacity reads v, which runs 0.2..1, past 0.3..1")
    ]
    assert drafted(box("phase 2.5")) == [("outside", "gas's phase is 2.5; it runs 0 to 2")]
    assert drafted(box("rate xs", 'xs = iterate from 1 next "x + 1" count 3\n')) == [
        ("wrong_kind", "rate takes a number or a number dial; xs is of kind iterate")
    ]


def test_a_particle_box_refuses_a_motion_that_carries_a_dot_a_hundredth_of_its_width_a_frame() -> (
    None
):
    def box(dials: str, steps: str, rate: str = "") -> list[tuple[str, str]]:
        text = f"{dials}gas = particle_box items [(air, 20)] at t{rate}\nstep 1: draw gas\n{steps}"
        return [problem for problem in drafted(text) if problem[0] == "particle_jump"]

    fine = "t = dial 0 range 0..48 by 0.05\n"
    assert box(fine, "step 2: walk t") == []
    clause = box(fine, "step 2: walk t over clause")
    assert len(clause) == 1 and clause[0][1].startswith("gas's dots would jump: walk t moves")
    assert box("t = dial 0 range 0..24 by 0.05\n", "step 2: walk t over clause") == []
    assert box("t = dial 0 range 0..10\n", "step 2: turn t to 3") == []
    assert len(box("t = dial 0 range 0..10\n", "step 2: turn t to 4")) == 1
    heat = "h = dial 1 range 1..3\nt = dial 0 range 0..16 by 0.05\n"
    assert box(heat, "step 2: turn h to 3\nstep 3: walk t", " rate h") == []
    late = box(heat, "step 2: walk t\nstep 3: turn h to 3", " rate h")
    assert len(late) == 1 and "turn h moves the fastest dot" in late[0][1]
    assert len(box(heat, "step 2: turn h to 3; walk t", " rate h")) == 1


def test_a_wave_stays_inside_its_axes_and_a_sum_counts_its_parts() -> None:
    def wave(settings: str, y: str = "-2..2", more: str = "") -> str:
        return f"ax = axes x 0..12 y {y}\n{more}w = wave on ax {settings}\nstep 1: draw ax; draw w"

    assert drafted(wave("amplitude 2 wavelength 1")) == []
    assert drafted(wave("amplitude 1 wavelength 4 rate -3 damping 0")) == []
    swing = "w swings 2.5 above and below 0, past ax's y range -2..2"
    assert drafted(wave("amplitude 2.5 wavelength 4")) == [("outside", swing)]
    dial = "a = dial 1 range 0.5..1.5\n"
    assert drafted(wave("amplitude a wavelength 4", more=dial)) == []
    assert drafted(wave("amplitude a wavelength 4", y="-1..1", more=dial)) == [
        ("outside", "w swings 1.5 above and below 0, past ax's y range -1..1")
    ]
    many = "w fits 13.3 wavelengths across ax's x range 0..12; at most 12"
    assert drafted(wave("amplitude 1 wavelength 0.9")) == [("over_cap", many)]
    parts = "a = wave on ax amplitude 1 wavelength 4\nb = wave on ax amplitude 0.8 wavelength 3\n"
    assert drafted(wave("from [a, b]", more=parts)) == []
    summed = "w swings 1.8 above and below 0, past ax's y range -1.5..1.5"
    assert drafted(wave("from [a, b]", y="-1.5..1.5", more=parts)) == [("outside", summed)]


def test_a_standing_wave_holds_whole_half_wavelengths_and_longitudinal_dots_never_pass() -> None:
    def wave(form: str, x: str, settings: str) -> str:
        return f"ax = axes x {x} y -2..2\nw = wave {form} on ax {settings}\nstep 1: draw ax; draw w"

    assert drafted(wave("standing", "0..6", "amplitude 1 wavelength 4")) == []
    halves = (
        "w is fixed at both ends of ax's x range 0..5, so that range holds a whole number of "
        "half wavelengths; it holds 2.5"
    )
    assert drafted(wave("standing", "0..5", "amplitude 1 wavelength 4")) == [("outside", halves)]
    most = 4 / (2 * math.pi)
    assert drafted(wave("longitudinal", "0..12", f"amplitude {most - 0.01:.3f} wavelength 4")) == []
    passing = (
        "w's dots would pass each other: a longitudinal wave's amplitude stays below its "
        "wavelength over 2 pi, 0.637 here"
    )
    assert drafted(wave("longitudinal", "0..12", "amplitude 0.64 wavelength 4")) == [
        ("outside", passing)
    ]


def test_a_wave_over_a_failed_line_reports_only_that_line() -> None:
    good = "ax = axes x 0..12 y -2..2"
    axes = f"{good} color red"
    dial = "k = dial 5 range 0.5..1"
    far = "far = axes x 0..12 y -2..2 below ax color red"
    draw = "step 1: draw ax; draw w"
    settings = "its settings are x, y, label, names, in, below, beside, align"
    colour = [("unknown_setting", f"color is not a setting of axes; {settings}")]
    outside = [("dial_invalid", "k: Value error, the value lies outside low and high")]
    plain = "b = wave on ax amplitude 0.5 wavelength 3\nw = wave on ax from [a, b]"
    assert drafted(f"{axes}\nw = wave on ax amplitude 1 wavelength 4\n{draw}") == colour
    assert drafted(f"{good}\n{dial}\nw = wave on ax amplitude k wavelength 4\n{draw}") == outside
    assert drafted(f"{good}\n{dial}\nw = wave on ax amplitude 1 wavelength k\n{draw}") == outside
    part = "a = wave on far amplitude 1 wavelength 4"
    assert drafted(f"{good}\n{far}\n{part}\n{plain}\n{draw}") == colour
    part = "a = wave on ax amplitude k wavelength 4"
    assert drafted(f"{good}\n{dial}\n{part}\n{plain}\n{draw}") == outside


def test_a_sum_holds_a_damped_part_that_starts_right_of_its_axes() -> None:
    def summed(x: str, y: str = "-1..1") -> list[tuple[str, str]]:
        return drafted(
            f"top = axes x 0..12 y -1..1\nlow = axes x {x} y {y} below top\n"
            "a = wave on top amplitude 0.4 wavelength 2 damping 0.3\n"
            "b = wave on top amplitude 0.4 wavelength 3\n"
            "s = wave on low from [a, b]\nstep 1: draw top; draw low; draw s"
        )

    swing = "s swings 2.81986 above and below 0, past low's y range -1..1"
    assert summed("-6..12") == [("outside", swing)]
    assert summed("0..12") == []
    assert summed("2..12") == []
    assert summed("-1..12", "-2..2") == []


def test_a_longitudinal_wave_keeps_its_amplitude_below_half_its_axes() -> None:
    def wave(amplitude: str, wavelength: str) -> list[tuple[str, str]]:
        return drafted(
            f"ax = axes x 0..6 y -2..2\nw = wave longitudinal on ax amplitude {amplitude} "
            f"wavelength {wavelength}\nstep 1: draw ax; draw w"
        )

    rest = (
        "w's dots rest an amplitude in from each end of ax's x range 0..6, so its amplitude "
        "stays below half that range, 3 here"
    )
    assert wave("9", "60") == [("outside", rest)]
    assert wave("3", "60") == [("outside", rest)]
    assert wave("2.9", "60") == []


def test_an_atom_holds_whole_counts_within_its_bounds() -> None:
    def atom(protons: str, neutrons: str, shells: str) -> str:
        return f"a = atom protons {protons} neutrons {neutrons} shells {shells}\nstep 1: draw a"

    assert drafted(atom("1", "0", "[1]")) == []
    assert drafted(atom("20", "24", "[2, 8, 8, 2]")) == []
    for protons, neutrons, shown in (("0", "0", "0 protons"), ("21", "0", "21 protons")):
        bound = "1 to 20"
        message = f"a has {shown}; an atom has a whole number from {bound}"
        assert drafted(atom(protons, neutrons, "[1]")) == [("outside", message)]
    for neutrons in ("-1", "25", "2.5"):
        message = f"a has {float(neutrons):g} neutrons; an atom has a whole number from 0 to 24"
        assert drafted(atom("1", neutrons, "[1]")) == [("outside", message)]


def test_an_atom_fills_one_to_four_shells_each_within_its_capacity() -> None:
    def atom(protons: int, shells: str) -> str:
        return f"a = atom protons {protons} neutrons 0 shells {shells}\nstep 1: draw a"

    assert drafted(atom(20, "[2, 8, 9, 1]")) == []
    assert drafted(atom(20, "[1, 1, 18]")) == []
    assert drafted(atom(20, "[]")) == [("too_few", "a has 0 shells; an atom has 1 to 4")]
    five = "a has 5 shells; an atom has 1 to 4"
    assert drafted(atom(5, "[1, 1, 1, 1, 1]")) == [("over_cap", five)]
    for k, cap in enumerate((2, 8, 18, 32), start=1):
        inner = ", ".join(["1"] * (k - 1))
        shells = f"[{inner}{', ' if inner else ''}{cap + 1}]"
        message = f"a's shell {k} holds {cap + 1} electrons; shell {k} holds a whole number from "
        message += f"1 to {cap}"
        assert drafted(atom(min(20, k + cap), shells)) == [("outside", message)]
    zero = "a's shell 2 holds 0 electrons; shell 2 holds a whole number from 1 to 8"
    assert drafted(atom(3, "[2, 0, 1]")) == [("outside", zero)]
    counts = "a's shells are counts of electrons, innermost first, such as [2, 8, 1]"
    for shells in ("[2, eight]", "[(2, 8)]", '["2"]'):
        assert drafted(atom(10, shells)) == [("setting_type", counts)]


def test_an_atom_has_within_three_electrons_of_its_protons() -> None:
    def atom(protons: int, shells: str) -> str:
        return f"a = atom protons {protons} neutrons 0 shells {shells}\nstep 1: draw a"

    assert drafted(atom(11, "[2, 8, 1]")) == []
    assert drafted(atom(13, "[2, 8]")) == []
    assert drafted(atom(7, "[2, 8]")) == []
    many = (
        "a has 14 electrons for 10 protons; an atom has as many and an ion at most 3 more or fewer"
    )
    assert drafted(atom(10, "[2, 8, 4]")) == [("outside", many)]
    few = "a has 6 electrons for 10 protons; an atom has as many and an ion at most 3 more or fewer"
    assert drafted(atom(10, "[2, 4]")) == [("outside", few)]


def test_an_atom_symbol_is_a_capital_and_at_most_two_small_letters() -> None:
    def atom(symbol: str) -> str:
        return f"a = atom {symbol} protons 11 neutrons 12 shells [2, 8, 1]\nstep 1: draw a"

    for symbol in ("H", "Na", "Uue", '"Cl"'):
        assert drafted(atom(symbol)) == []
    for symbol, shown in (("na", "na"), ("NA", "NA"), ('"Sodium"', "Sodium"), ('"N a"', "N a")):
        message = f"a's symbol {shown!r} is not a chemical symbol; write a capital letter and at "
        message += "most two small letters, such as Na"
        assert drafted(atom(symbol)) == [("setting_type", message)]


@pytest.mark.parametrize("text", GROWN["atom"].examples)
def test_every_grown_atom_example_passes_where_drafted(text: str) -> None:
    assert drafted(text) == []
