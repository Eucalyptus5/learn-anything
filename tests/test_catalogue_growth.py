import re
from typing import Literal, NamedTuple

import pytest

from tests.test_catalogue import DROPPED, FIRST_MOTIONS, FIRST_PATTERNS, FIRST_SLICE, script
from tutor.motion.catalogue import CATALOGUE, Card, Catalogue, Expanded
from tutor.motion.check import quick_check
from tutor.motion.language import LineError, parse_line, parse_script, parse_tag
from tutor.motion.schema import DrawTag
from tutor.motion.theme import THEME

Role = Literal["block", "source", "motion", "pattern", "live"]


class Grown(NamedTuple):
    role: Role
    examples: tuple[str, ...]
    broken: tuple[tuple[str, str], ...]
    extends: str | None = None
    applies: tuple[str, ...] = ()


APPROVED: frozenset[str] = frozenset(
    {
        "vector",
        "bars",
        "number_line",
        "table",
        "pipeline",
        "point_on",
        "prose",
        "brace",
        "array",
        "code",
        "scatter",
        "parametric_curve",
        "area_under",
        "projection",
        "callout",
        "plane",
        "matrix_grid",
        "histogram",
        "matrix_on_space",
        "contour_plot",
        "curve_marker",
        "pictogram",
        "box",
        "body",
        "gauge",
        "vector_field",
        "derivation",
        "graph",
        "binary_search",
        "timeline",
        "funnel",
        "cycle",
        "neural_network",
        "pie",
        "tree",
        "bell_curve",
        "free_body",
        "venn",
        "unit_circle",
        "balance",
        "grid",
        "layers",
        "part_bar",
        "shape",
        "stack",
        "push",
        "pop_top",
        "curve_crossing",
        "particle_box",
        "wave",
        "atom",
    }
)
GROWN: dict[str, Grown] = {
    "vector": Grown(
        role="block",
        examples=(
            'ax = axes x -1..4 y -1..4\na = vector on ax to (3, 1) label "first column" color primary\nb = vector on ax to (1, 2) label "second column"\nstep 1: draw ax\nstep 2: draw a\nstep 3: draw b then highlight a',
            'ax = axes x -3..3 y -2..2\np = point on ax at "(-3, -2)" label "start"\nv = vector on ax from (-3, -2) to (3, 2) label "v"\nstep 1: draw ax; pop p; draw v then highlight v',
            'ax = axes x -3..3 y -2..2\np = point on ax at "(3, 2)" label "start"\nv = vector on ax from (3, 2) to (-3, -2) label "v"\nstep 1: draw ax; pop p; draw v',
            'ax = axes x -1..4 y -1..4\na = vector on ax to (2, 1) label "a"\nb = vector on ax from (2, 1) to (3, 3) label "b"\ns = vector on ax to (3, 3) label "a + b" color highlight\nstep 1: draw ax; draw a\nstep 2: draw b\nstep 3: draw s then highlight s',
            'ax = axes x -2..2 y -1..4\nf = plot "x^2" on ax\np = point on f at 1.5\nmove = vector on ax from (1.5, 2.25) to (0.5, 2.25) label "step" color accent\nstep 1: draw ax; draw f\nstep 2: pop p\nstep 3: draw move then highlight move',
            'board side\nax = axes x -3..3 y -3..3 in stage\nB = matrix_grid items [[-1, 0], [0, 1]] label "B" in side\nv = vector on ax to (0, 2) label "v = B v" color primary\nw = vector on ax to (2, 0) label "w" color primary\nbw = vector on ax to (-2, 0) label "B w" color accent\nstep 1: draw ax; draw B\nstep 2: draw v\nstep 3: draw w then draw bw',
        ),
        broken=(
            (
                "ax = axes x -3..3 y -2..2\nv = vector on ax to (4, 2)\nstep 1: draw ax; draw v",
                "v's tip (4, 2) lies outside ax",
            ),
            (
                "ax = axes x -3..3 y -2..2\nv = vector on ax to (-3, -3)\nstep 1: draw ax; draw v",
                "v's tip (-3, -3) lies outside ax",
            ),
            (
                "ax = axes x -3..3 y -2..2\nv = vector on ax from (3, 3) to (1, 1)\nstep 1: draw ax; draw v",
                "v's tail (3, 3) lies outside ax",
            ),
            (
                "ax = axes x -3..3 y -2..2\nv = vector on ax from (-4, -2) to (1, 1)\nstep 1: draw ax; draw v",
                "v's tail (-4, -2) lies outside ax",
            ),
            (
                "ax = axes x 1..4 y 1..4\nv = vector on ax to (3, 2)\nstep 1: draw ax; draw v",
                "v's tail (0, 0) lies outside ax",
            ),
            (
                "ax = axes x -3..3 y -2..2\nv = vector on ax to (1, 2, 1)\nstep 1: draw ax; draw v",
                "to takes two numbers such as (3, 1)",
            ),
            (
                "ax = axes x -3..3 y -2..2\nv = vector on ax to 3\nstep 1: draw ax; draw v",
                "to takes a tuple such as (a, b)",
            ),
            (
                "ax = axes x -3..3 y -2..2\nv = vector on ax from (1, 1) to (1, 1)\nstep 1: draw ax; draw v",
                "v has no length",
            ),
            (
                'ax = axes x -3..3 y -2..2\nf = plot "x^2" on ax\nv = vector on f to (1, 1)\nstep 1: draw ax; draw v',
                "on takes a axes; f is of kind plot",
            ),
            (
                "ax = axes x -3..3 y -2..2\nv = vector of ax to (1, 1)\nstep 1: draw ax; draw v",
                "of is not a setting of vector",
            ),
            (
                'ax = axes x -3..3 y -2..2\nf = plot "x^2" on ax\nv = vector between (ax, f) to (1, 1)\nstep 1: draw ax; draw v',
                "between is not a setting of vector",
            ),
            (
                "ax = axes x -3..3 y -2..2\nv = vector to (1, 1)\nstep 1: draw ax; draw v",
                "vector needs the setting on",
            ),
            (
                "v = vector on ax to (1, 1)\nax = axes x -3..3 y -2..2\nstep 1: draw ax; draw v",
                "ax is not declared; declare it before this line",
            ),
            (
                'board side\nax = axes x 0..4 y 0..4 in stage\na1 = array items [1, 7, 5] label "file 1" in side\nv1 = vector on ax from (1, 3) to (1, 1) label "sequential merge"\nstep 1: draw ax; draw a1\nstep 2: draw v1',
                "v1's tail (1, 3) is neither the origin nor another vector's tip",
            ),
            (
                'ax = axes x -1..4 y -1..4\ncat = prose "CAT"\narr = vector on ax from (1, 1) to (1, 0) label "substitute"\nstep 1: write cat\nstep 2: draw arr',
                "arr is drawn in step 2 before ax, the axes it sits on, is drawn",
            ),
            (
                "ax = axes x -3..3 y -2..2\nv = vector on ax to (1, 1)\nstep 1: draw v\nstep 2: draw ax",
                "v is drawn in step 1 before ax, the axes it sits on, is drawn",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "point_on": Grown(
        role="block",
        examples=(
            'ax = axes x 0..1.6 y 0..0.2 label "loss against one weight"\np = point on ax at "(0.8, 0.04)" label "w2 = {x}, L = {y}" color accent\nstep 1: draw ax\nstep 2: pop p then pulse p',
            'ax = axes x 0..4 y 0..3\np = point on ax at "(0, 0)" label "({x}, {y})"\nstep 1: draw ax\nstep 2: pop p',
            'ax = axes x 0..4 y 0..3\np = point on ax at "(4, 3)" label "({x}, {y})"\nstep 1: draw ax\nstep 2: pop p',
        ),
        broken=(
            (
                'ax = axes x 0..4 y 0..3\np = point on ax at "(4.5, 1)"\nstep 1: pop p',
                "p's at puts it outside ax",
            ),
            (
                'ax = axes x 0..4 y 0..3\np = point on ax at "(-0.5, 1)"\nstep 1: pop p',
                "p's at puts it outside ax",
            ),
            (
                'ax = axes x 0..4 y 0..3\np = point on ax at "(1, 3.5)"\nstep 1: pop p',
                "p's at puts it outside ax",
            ),
            (
                'ax = axes x 0..4 y 0..3\np = point on ax at "(1, -0.5)"\nstep 1: pop p',
                "p's at puts it outside ax",
            ),
            (
                'ax = axes x 0..4 y 0..3\nt = dial 2 range 0..5\np = point on ax at "(t, 1)"\nstep 1: pop p',
                "p's at puts it outside ax",
            ),
            (
                "ax = axes x 0..4 y 0..3\nk = dial 1 range 0..2\np = point on k at 1\nstep 1: draw ax",
                "on takes a plot or axes; k is of kind dial",
            ),
            (
                'ax = axes x 0..4 y 0..3\nm = math "y = x^2"\np = point on m at 1\nstep 1: draw ax',
                "on takes a plot or axes; m is of kind math",
            ),
            ("ax = axes x 0..4 y 0..3\np = point on ax at 1.5\nstep 1: pop p", "at takes a pair"),
            (
                'ax = axes x 0..4 y 0..3\nf = plot "x/2" on ax\np = point on f at "(1, 0.5)"\nstep 1: pop p',
                "at takes one x",
            ),
            (
                'ax = axes x 0..4 y 0..3\nf = plot "x/2" on ax\np = point on ax at "(2, 1)"\nt = tangent of f at p\nstep 1: draw t',
                "a tangent touches a point on a plot",
            ),
            (
                'p = point on ax at "(1, 2)"\nax = axes x 0..4 y 0..3\nstep 1: pop p',
                "ax is not declared; declare it before this line",
            ),
            (
                'ax = axes x 0..4 y 0..3\np = point on ax at "(t, 1)"\nt = dial 1 range 0..4\nstep 1: pop p',
                "t is not a number dial, an iterate or a constant; declare it before this line",
            ),
            (
                'ax = axes x 0..4 y 0..3\np = point on ax at "(1, 2)"\nstep 1: pop q',
                "q is not declared; declare it before the steps",
            ),
            (
                'ax = axes x 0..4 y 0..3\np = point on ax at "(1, 2)" label "slope {slope}"\nstep 1: pop p',
                "the label of p shows {slope}; in braces write x, y or a free dial's name",
            ),
        ),
        extends="point",
        applies=(),
    ),
    "prose": Grown(
        role="block",
        examples=(
            'board side\nax = axes x 0..7 y -0.4..0.4 in stage\nf = plot "0.3*cos(2*x)" on ax color primary\nperiod = prose "one swing takes 3.14 s" in side\nstep 1: draw ax; draw f\nstep 2: write period over clause\nstep 3: highlight period',
            'board side\nn = prose "n" in side align left color muted\nstep 1: write n',
            'board full\nax = axes x -3..3 y 0..9 in stage\nnote = prose "the slope shrinks at the top" below ax color accent\nstep 1: draw ax\nstep 2: write note then pulse note',
            'board side\nlr = dial 0.3 range 0.05..0.9 by 0.05\nm = math "x_{k+1} = x_k - \\alpha g" in side align right\nstride = prose "step size {lr}" beside m color highlight\nstep 1: write m\nstep 2: write stride; turn lr to 0.5',
        ),
        broken=(
            (
                'board side\nax = axes x -3..3 y 0..9 in stage\nnote = prose "near the top" on ax\nstep 1: draw ax; write note',
                "on is not a setting of prose",
            ),
            (
                'board side\nax = axes x -3..3 y 0..9 in stage\nnote = prose "near the top" of ax\nstep 1: draw ax; write note',
                "of is not a setting of prose",
            ),
            (
                'board side\nax = axes x -3..3 y 0..9 in stage\nnote = prose "near the top" between (ax, ax)\nstep 1: draw ax; write note',
                "between is not a setting of prose",
            ),
            (
                'board side\nnote = prose "near the top" below ax\nax = axes x -3..3 y 0..9 in stage\nstep 1: draw ax; write note',
                "ax is not declared; declare it before this line",
            ),
            (
                'board side\nnote = prose "x is {x}" in side\nstep 1: write note',
                "shows {x}; in braces write a free dial's name",
            ),
            (
                "board side\nnote = prose in side\nstep 1: write note",
                "a prose needs a value after its kind: text in double quotes",
            ),
            (
                "board side\nnote = prose 3 in side\nstep 1: write note",
                "value takes text in double quotes",
            ),
            (
                'board side\nnote = prose "near the top" in left\nstep 1: write note',
                "there is no region left on this board",
            ),
            (
                'board side\nnote = prose "near the top" in side align middle\nstep 1: write note',
                "align takes one of left, right, above, below",
            ),
            (
                'board side\nnote = prose "near the top" in side color red\nstep 1: write note',
                "there is no colour role red",
            ),
            (
                'board side\nnote = prose "near the top" in side live\nstep 1: write note',
                "live marks a dial the tutor may turn; a prose is never live",
            ),
            (
                'board side\nnote = prose "call stepSize first" in side\nstep 1: write note',
                "reads like a source name or path",
            ),
            (
                'board side\nnote = prose "near the top" in side\nstep 1: draw note',
                "note is of kind prose",
            ),
        ),
        extends=None,
        applies=("write", "highlight", "pulse"),
    ),
    "bars": Grown(
        role="block",
        examples=(
            'board side\nscores = bars items [(cat, 1.0), (box, 1.9)] range 0..2 label "attention scores" in stage\nsoft = math "w_i = \\frac{e^{s_i}}{\\sum_j e^{s_j}}" in side\nstep 1: draw scores\nstep 2: highlight scores; write soft',
            'tosses = bars items [(heads, 500)] label "heads in 1000 tosses"\nstep 1: draw tosses',
            'probs = bars items [(t0, 0.0), (t1, 0.025), (t2, 0.05), (t3, 0.075), (t4, 0.1), (t5, 0.125), (t6, 0.15), (t7, 0.175), (t8, 0.2), (t9, 0.225), (t10, 0.25), (t11, 0.275), (t12, 0.3), (t13, 0.325), (t14, 0.35), (t15, 0.375), (t16, 0.4), (t17, 0.425), (t18, 0.45), (t19, 0.475), (t20, 0.5), (t21, 0.525), (t22, 0.55), (t23, 0.575), (t24, 0.6), (t25, 0.625), (t26, 0.65), (t27, 0.675), (t28, 0.7), (t29, 0.725), (t30, 0.75), (t31, 1.0)] range 0..1 label "next token"\nstep 1: draw probs',
            'loss = bars items [(old, -2), (new, -0.5)] range -2..0 label "log probability"\nstep 1: draw loss then highlight loss',
        ),
        broken=(
            ("scores = bars items [] range 0..2\nstep 1: draw scores", "holds no bars"),
            (
                "scores = bars items [(t0, 0.5), (t1, 0.5), (t2, 0.5), (t3, 0.5), (t4, 0.5), (t5, 0.5), (t6, 0.5), (t7, 0.5), (t8, 0.5), (t9, 0.5), (t10, 0.5), (t11, 0.5), (t12, 0.5), (t13, 0.5), (t14, 0.5), (t15, 0.5), (t16, 0.5), (t17, 0.5), (t18, 0.5), (t19, 0.5), (t20, 0.5), (t21, 0.5), (t22, 0.5), (t23, 0.5), (t24, 0.5), (t25, 0.5), (t26, 0.5), (t27, 0.5), (t28, 0.5), (t29, 0.5), (t30, 0.5), (t31, 0.5), (t32, 0.5)] range 0..1\nstep 1: draw scores",
                "items holds 33 items; at most 32",
            ),
            (
                "scores = bars items [cat, box] range 0..2\nstep 1: draw scores",
                "pairs of a name and a number",
            ),
            (
                "scores = bars items [(cat, 1.0), (cat, 1.9)] range 0..2\nstep 1: draw scores",
                "names two bars",
            ),
            (
                "scores = bars items [(cat, 1.0), (box, 1.9)] range 0..1.8\nstep 1: draw scores",
                "outside its range",
            ),
            (
                "scores = bars items [(cat, -0.1), (box, 1.9)] range 0..2\nstep 1: draw scores",
                "outside its range",
            ),
            (
                "scores = bars items [(cat, 1.0), (box, 1.9)] range 0.1..2\nstep 1: draw scores",
                "must include 0",
            ),
            (
                "scores = bars items [(old, -2), (new, -0.5)] range -2..-0.1\nstep 1: draw scores",
                "must include 0",
            ),
            (
                "scores = bars items [(cat, 0), (box, 0)] range 0..0\nstep 1: draw scores",
                "low below its high",
            ),
            (
                "scores = bars items [(cat, 1.0), (box, 1.9)] range 2\nstep 1: draw scores",
                "range takes a range such as 0..1",
            ),
            ("scores = bars range 0..2\nstep 1: draw scores", "bars needs the setting items"),
            (
                "ax = axes x 0..3 y 0..2\nscores = bars items [(cat, 1.0), (box, 1.9)] range 0..2 on ax\nstep 1: draw scores",
                "on is not a setting of bars",
            ),
            (
                "ax = axes x 0..3 y 0..2\nscores = bars items [(cat, 1.0), (box, 1.9)] range 0..2 of ax\nstep 1: draw scores",
                "of is not a setting of bars",
            ),
            (
                "scores = bars items [(cat, 1.0), (box, 1.9)] range 0..2\nstep 1: draw scores; pop scores",
                "pop applies to point",
            ),
            (
                "scores = bars items [(cat, 1.0), (box, 1.9)] range 0..2\nstep 1: draw scores then visit scores, cat",
                "visit applies to graph, pipeline, tree, grid, layers; scores is of kind bars",
            ),
            (
                'scores = bars items [(cat, 1.0), (box, 1.9)] range 0..2 below w\nw = math "w = 0.71"\nstep 1: draw scores',
                "w is not declared; declare it before this line",
            ),
            (
                "scores = bars items [(cat, 1.0), (box, 1.9)] range 0..2\nstep 1: draw chart",
                "chart is not declared; declare it before the steps",
            ),
            (
                'scores = bars items [(cat, 1.0), (box, 1.9)] range 0..2 label "sum {total}"\nstep 1: draw scores',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "brace": Grown(
        role="block",
        examples=(
            'ax = axes x 0..3.5 y 0..4.5\nf = plot "x + 1" on ax label "f(x) = x + 1"\ndx = dial 1 range 0.25..1.25 by 0.25\na = point on f at 2 label "a = 2"\np = point on f at "2 + dx"\nd = brace between (a, p) side above label "distance {length}"\nstep 1: draw ax; draw f\nstep 2: pop a; pop p\nstep 3: draw d\nstep 4: turn dx to 0.5\n',
            'ax = axes x 0..4 y 0..5\nf = plot "x^2 / 2 + 1" on ax label "f(x)"\na = point on f at 2\nb = point on f at 2.5\nh = brace between (a, b) side above label "chord {length}" color accent\nstep 1: draw ax; draw f\nstep 2: pop a; pop b then draw h\n',
            'ax = axes x -2..2 y -1..4\nF = plot "x^2 / 2 + 1" on ax label "F(x) + 1"\nG = plot "x^2 / 2" on ax label "F(x)"\np = point on F at 1\nq = point on G at 1\nc = brace between (q, p) side left label "gap {length}"\nstep 1: draw ax; draw F\nstep 2: draw G\nstep 3: pop p; pop q then draw c\n',
            'ax = axes x -2..2 y -2..2\nf = plot "sin(x)" on ax label "sin(x)"\ng = plot "x" on ax label "x"\np = point on f at 1\nq = point on g at 1\ngap = brace between (p, q) side right label "gap {length}"\nstep 1: draw ax; draw f\nstep 2: draw g\nstep 3: pop p; pop q\nstep 4: draw gap then highlight gap\n',
        ),
        broken=(
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 2\nd = brace between (a, p) side below\np = point on f at 2.3\nstep 1: draw d\n',
                "p is not declared; declare it before this line",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 2\np = point on f at 2.3\nd = brace between (a, f)\nstep 1: draw d\n',
                "between takes a point; f is of kind plot",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 2\np = point on f at 2.3\nd = brace on f\nstep 1: draw d\n',
                "on is not a setting of brace; its settings are between, side, label, color",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 2\np = point on f at 2.3\nd = brace side below\nstep 1: draw d\n',
                "brace needs the setting between",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 2\np = point on f at 2.3\nd = brace between a\nstep 1: draw d\n',
                "between takes a tuple such as (a, b)",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 2\np = point on f at 2.3\nd = brace between (2, 2.3)\nstep 1: draw d\n',
                "between takes two points, such as (a, b); 2 is not a name",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 2\np = point on f at 2.3\nq = point on f at 3\nd = brace between (a, p, q)\nstep 1: draw d\n',
                "between holds 3 items; a brace spans exactly two points",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 2\np = point on f at 2.3\nd = brace between (a, a)\nstep 1: draw d\n',
                "between takes two different points; a is named twice",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\nbx = axes x 0..4 y 0..5 below ax\ng = plot "x" on bx\na = point on f at 2\nq = point on g at 2\nd = brace between (a, q)\nstep 1: draw d\n',
                "between takes two points on one axes; a is on ax and q is on bx",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 2\np = point on f at 2.3\nd = brace between (a, p) side up\nstep 1: draw d\n',
                "side takes one of left, right, above, below",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 2\np = point on f at 2.3\nd = brace between (a, p) label "gap {slope}"\nstep 1: draw d\n',
                "the label of d shows {slope}; in braces write length or a free dial's name",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 2\np = point on f at 2.3\nd = brace between (a, p)\nstep 1: pop d\n',
                "pop applies to point",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "array": Grown(
        role="block",
        examples=(
            'xs = array items [5, 2, 8, 3, 9, 1, 7] label "input"\nsmall = array items [2, 3, 1] label "smaller than 5" below xs\npivot = array items [5] label "pivot" beside small\nlarge = array items [8, 9, 7] label "larger than 5" beside pivot\nstep 1: draw xs then draw pivot\nstep 2: draw small\nstep 3: draw large then highlight pivot',
            'word = array items [cat] label "one token"\nstep 1: draw word',
            'tokens = array items [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] label "long text"\nstep 1: draw tokens then highlight tokens',
            'board side\nmem = array items [15, 23] label "memory" in stage\ndisk = array items [15, 23] label "disk file 1" below mem\nwal = array items [15, 23] label "log" beside mem\nstep 1: draw mem then draw disk\nstep 2: draw wal\nstep 3: highlight wal',
            'mem = array items [42, 9] label "memory"\nf2 = array items [42, 7] label "file 2" below mem\nf1 = array items [42, 5] label "file 1" below f2\nstep 1: draw f1\nstep 2: draw f2\nstep 3: draw mem then highlight mem',
            'board side\nf1 = array items [1, 7] label "file 1" in stage\nf2 = array items [3, 7] label "file 2" beside f1\nmerged = array items [1, 3, 7] label "merged file" in side\nstep 1: draw f1 then draw f2\nstep 2: draw merged then highlight merged',
        ),
        broken=(
            ("xs = array items []\nstep 1: draw xs", "holds no cells"),
            (
                "xs = array items [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]\nstep 1: draw xs",
                "items holds 33 items; at most 32",
            ),
            (
                'xs = array items ["page 0", "page 1"]\nstep 1: draw xs',
                "items are numbers or names",
            ),
            ("xs = array items [(a, 1), (b, 2)]\nstep 1: draw xs", "items are numbers or names"),
            ("xs = array items 5\nstep 1: draw xs", "items takes a list such as [a, b]"),
            ("xs = array items (5, 2, 8)\nstep 1: draw xs", "items takes a list such as [a, b]"),
            ('xs = array label "input"\nstep 1: draw xs', "array needs the setting items"),
            (
                'ax = axes x 0..3 y 0..2\nxs = array items [5, 2, 8] label "input" on ax\nstep 1: draw ax; draw xs',
                "on is not a setting of array",
            ),
            (
                'ax = axes x 0..3 y 0..2\nxs = array items [5, 2, 8] label "input" of ax\nstep 1: draw ax; draw xs',
                "of is not a setting of array",
            ),
            (
                'ax = axes x 0..3 y 0..2\nys = array items [1]\nxs = array items [5, 2, 8] label "input" between (ax, ys)\nstep 1: draw ax; draw xs',
                "between is not a setting of array",
            ),
            (
                'xs = array items [5, 2, 8] label "input"\nstep 1: draw xs; pop xs',
                "pop applies to point",
            ),
            (
                'xs = array items [5, 2, 8] label "input"\nstep 1: draw xs then visit xs, cat',
                "visit applies to graph, pipeline, tree, grid, layers; xs is of kind array",
            ),
            (
                'xs = array items [5, 2, 8] label "input"\nstep 1: draw xs then enqueue xs, cat',
                "enqueue applies to queue; xs is of kind array",
            ),
            (
                'xs = array items [5, 2, 8] label "input" below m\nm = math "x_0"\nstep 1: draw xs',
                "m is not declared; declare it before this line",
            ),
            (
                'xs = array items [5, 2, 8] label "input"\nstep 1: draw row',
                "row is not declared; declare it before the steps",
            ),
            (
                'xs = array items [5, 2, 8] label "sum {total}"\nstep 1: draw xs',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "number_line": Grown(
        role="block",
        examples=(
            'nl = number_line x -0.3..0.3 label "position in metres"\namp = math "A = 0.3" below nl\nstep 1: draw nl\nstep 2: write amp then highlight nl',
            'board side\nnl = number_line x 0.6..1.1 label "prediction y" in stage\nloss = math "L = (y - 1)^2" in side\nstep 1: draw nl\nstep 2: write loss',
            'nl = number_line x -2..2 label "advantage A"\ngood = label "above average to the right" on nl\nstep 1: draw nl then write good',
            'nl = number_line x 1..7 label "feature A" align left\nstep 1: draw nl then highlight nl',
            'nl = number_line x -0.3..0.3 label "position in metres"\nends = scatter on nl items [-0.3, 0, 0.3] label "turning points"\nax = axes x 0..4 y -0.3..0.3 label "position over time" below nl\nstep 1: draw nl then draw ends\nstep 2: draw ax',
            'ax = axes x 0..10 y 0..5 label "rain in cm by day"\nnl = number_line x 0..20 label "noon temperature in C" below ax\nstep 1: draw ax\nstep 2: draw nl',
            'board side\nm = math "mean = 14 / 6" in stage\nnl = number_line x 0..7 label "goals per match" in side\ndots = scatter on nl items [1, 2, 2, 3, 3, 3] label "matches"\nnote = label "three goals most often" on nl\nstep 1: write m then draw nl\nstep 2: draw dots\nstep 3: write note',
            'ax = axes x 0..10 y 0..5 label "rain in cm by day"\nwet = point on ax at "(6, 4)" label "wettest day"\nday = projection of wet side below label "day {x}"\nstep 1: draw ax\nstep 2: pop wet then draw day',
        ),
        broken=(
            (
                'nl = number_line x 2..2 label "advantage A"\nstep 1: draw nl',
                "nl's x needs its low below its high",
            ),
            (
                'nl = number_line x 2..-2 label "advantage A"\nstep 1: draw nl',
                "nl's x needs its low below its high",
            ),
            (
                'nl = number_line x 2 label "advantage A"\nstep 1: draw nl',
                "x takes a range such as 0..1",
            ),
            (
                'nl = number_line label "advantage A"\nstep 1: draw nl',
                "number_line needs the setting x",
            ),
            (
                'nl = number_line x -2..2 y 0..1 label "advantage A"\nstep 1: draw nl',
                "y is not a setting of number_line",
            ),
            (
                "ax = axes x -2..2 y 0..1\nnl = number_line x -2..2 on ax\nstep 1: draw nl",
                "on is not a setting of number_line",
            ),
            (
                "ax = axes x -2..2 y 0..1\nnl = number_line x -2..2 of ax\nstep 1: draw nl",
                "of is not a setting of number_line",
            ),
            (
                "nl = number_line x -2..2 in nowhere\nstep 1: draw nl",
                "there is no region nowhere on this board",
            ),
            (
                "nl = number_line x -2..2 align up\nstep 1: draw nl",
                "align takes one of left, right, above, below",
            ),
            (
                'nl = number_line x -2..2 label "advantage A"\np = point on nl at 1\nstep 1: draw nl; pop p',
                "nl is of kind number_line",
            ),
            (
                'nl = number_line x -2..2 label "advantage A"\nstep 1: pop nl',
                "pop applies to point",
            ),
            (
                'nl = number_line x -2..2 label "advantage A"\nstep 1: draw nl then write nl',
                "write applies to math, label, prose; nl is of kind number_line",
            ),
            (
                'nl = number_line x -2..2 below m\nm = math "A > 0"\nstep 1: draw nl',
                "m is not declared; declare it before this line",
            ),
            (
                'nl = number_line x -2..2 label "advantage A"\nstep 1: draw line',
                "line is not declared; declare it before the steps",
            ),
            (
                'nl = number_line x -2..2 label "A runs to {x}"\nstep 1: draw nl',
                "in braces write a free dial's name",
            ),
            (
                "ax = axes x 0..10 y 0..5\nnl = number_line x 0..10 below ax\nstep 1: draw ax\nstep 2: draw nl",
                "nl draws a second x axis: ax already runs 0..10; drop nl and mark the value on ax with a point or a projection",
            ),
            (
                "nl = number_line x 0..10\nax = axes x 0..10 y 0..5 below nl\nstep 1: draw nl\nstep 2: draw ax",
                "nl draws a second x axis: ax already runs 0..10; drop nl and mark the value on ax with a point or a projection",
            ),
            (
                "ax = axes x 0..10 y 0..5\nnl = number_line x 0..10 beside ax\nstep 1: draw ax then draw nl",
                "nl draws a second x axis: ax already runs 0..10; drop nl and mark the value on ax with a point or a projection",
            ),
            (
                'ax = axes x 0..10 y 0..5\nf = plot "x / 2" on ax\nnl = number_line x 0..10 below f\nstep 1: draw ax then draw f\nstep 2: draw nl',
                "nl draws a second x axis: ax already runs 0..10; drop nl and mark the value on ax with a point or a projection",
            ),
            (
                "ax = axes x 0..10 y 0..5\nnl = number_line x 0..10\nstep 1: draw ax\nstep 2: draw nl",
                "nl draws a second x axis: ax already runs 0..10; drop nl and mark the value on ax with a point or a projection",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "table": Grown(
        role="block",
        examples=(
            'board side\npages = table items [("page", "frame"), (0, 2), (1, 0), (2, 1), (3, 3)] label "page table" in stage\nm = math "\\text{address} = \\text{frame} \\cdot 64 + \\text{offset}" in side\nstep 1: draw pages\nstep 2: highlight pages; write m',
            "stats = table items [(n, mean), (10, 6.2)]\nstep 1: draw stats",
            'hashed = table items [("slot", "key"), (0, "apple"), (1, "banana"), (2, "cherry"), (3, "date"), (4, "fig"), (5, "grape"), (6, "kiwi"), (7, "lemon"), (8, "mango"), (9, "olive"), (10, "passionfruit")] label "eleven slots"\nstep 1: draw hashed then highlight hashed',
            'derivs = table items [(n, 0, 1, 2, 3, 4, 5, 6), ("sin at 0", 0, 1, 0, -1, 0, 1, 0)] label "derivatives of sin at 0"\nstep 1: draw derivs',
            'times = table items [(x, 1, 2, 3, 4, 5, 6, 7), (1, 1, 2, 3, 4, 5, 6, 7), (2, 2, 4, 6, 8, 10, 12, 14), (3, 3, 6, 9, 12, 15, 18, 21), (4, 4, 8, 12, 16, 20, 24, 28), (5, 5, 10, 15, 20, 25, 30, 35), (6, 6, 12, 18, 24, 30, 36, 42), (7, 7, 14, 21, 28, 35, 42, 49), (8, 8, 16, 24, 32, 40, 48, 56), (9, 9, 18, 27, 36, 45, 54, 63), (10, 10, 20, 30, 40, 50, 60, 70), (11, 11, 22, 33, 44, 55, 66, 77)] label "times table"\nstep 1: draw times',
            'board side\nlatent = table items [("code", "value"), (z, 1.2)] label "code z" in stage\nrecon = table items [("image", "digit"), (mean, 3)] label "decoded mean" below latent\ne1 = math "\\log p(3 | 1.2) = -0.2" in side\ne2 = math "\\log p(3 | -0.3) = -0.5" below e1\nstep 1: draw latent\nstep 2: draw recon\nstep 3: write e1\nstep 4: write e2',
            'board side\norig = table items [("n", "mean"), (10, 6.2)] label "one sample" in stage\nboot = table items [("draw", "mean"), (1, 5.9), (2, 6.4), (3, 6.1)] label "resamples" beside orig\nse = math "\\text{SE} \\approx 0.25" in side\nstep 1: draw orig\nstep 2: draw boot\nstep 3: write se',
            'board side\nfit = math "y = 0.8 x + 1.4" in stage\ndata = table items [(x, y), (1, 2), (2, 3.2), (3, 5), (4, 4.3)] label "data" in side\nstep 1: draw data\nstep 2: write fit',
        ),
        broken=(
            (
                'pages = table items [] label "page table"\nstep 1: draw pages',
                "needs a header and at least one row",
            ),
            (
                'pages = table items [("page", "frame")]\nstep 1: draw pages',
                "needs a header and at least one row",
            ),
            (
                'pages = table items [("page", "frame"), (0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 8), (9, 9), (10, 10), (11, 11)]\nstep 1: draw pages',
                "holds 13 rows; at most 12",
            ),
            (
                "pages = table items [(c0, c1, c2, c3, c4, c5, c6, c7, c8), (0, 0, 0, 0, 0, 0, 0, 0, 0)]\nstep 1: draw pages",
                "holds 9 columns; at most 8",
            ),
            (
                "pages = table items [page, frame]\nstep 1: draw pages",
                "each row is a tuple of cells",
            ),
            (
                "pages = table items [[page], [0]]\nstep 1: draw pages",
                "each row is a tuple of cells",
            ),
            (
                'pages = table items [("page", "frame"), (0, 2, 5)]\nstep 1: draw pages',
                "as many cells as its header",
            ),
            (
                'pages = table items [("page", "frame"), (0, 0..3)]\nstep 1: draw pages',
                "a cell is a number, a name or quoted text",
            ),
            (
                'pages = table items [("page", "frame"), (0, "physical page")]\nstep 1: draw pages',
                "a cell holds at most 12 characters",
            ),
            (
                'pages = table items [("page", "frame"), ("main.py", 2)]\nstep 1: draw pages',
                "reads like a source name or path",
            ),
            (
                'pages = table label "page table"\nstep 1: draw pages',
                "table needs the setting items",
            ),
            ("pages = table items 4\nstep 1: draw pages", "items takes a list such as [a, b]"),
            (
                'ax = axes x 0..3 y 0..3\npages = table items [("page", "frame"), (0, 2)] on ax\nstep 1: draw pages',
                "on is not a setting of table",
            ),
            (
                'ax = axes x 0..3 y 0..3\npages = table items [("page", "frame"), (0, 2)] of ax\nstep 1: draw pages',
                "of is not a setting of table",
            ),
            (
                'ax = axes x 0..3 y 0..3\npages = table items [("page", "frame"), (0, 2)] between (ax, ax)\nstep 1: draw pages',
                "between is not a setting of table",
            ),
            (
                'pages = table items [("page", "frame"), (0, 2)]\nstep 1: draw pages; pop pages',
                "pop applies to point",
            ),
            (
                'pages = table items [("page", "frame"), (0, 2)]\nstep 1: draw pages then visit pages, page',
                "visit applies to graph, pipeline, tree, grid, layers; pages is of kind table",
            ),
            (
                'pages = table items [("page", "frame"), (0, 2)]\nstep 1: write pages',
                "write applies to math, label, prose; pages is of kind table",
            ),
            (
                'pages = table items [("page", "frame"), (0, 2)] below w\nw = math "64 + 19 = 83"\nstep 1: draw pages',
                "w is not declared; declare it before this line",
            ),
            (
                'pages = table items [("page", "frame"), (0, 2)]\nstep 1: draw chart',
                "chart is not declared; declare it before the steps",
            ),
            (
                'pages = table items [("page", "frame"), (0, 2)] label "{rows} rows"\nstep 1: draw pages',
                "in braces write a free dial's name",
            ),
            (
                'pages = table items [("page", "frame"), (0, 2)] live\nstep 1: draw pages',
                "a table is never live",
            ),
            (
                'pages = table [("page", "frame"), (0, 2)]\nstep 1: draw pages',
                "a table takes no value before its settings",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "pipeline": Grown(
        role="block",
        examples=(
            'board side\nlink = pipeline nodes [sender, bottleneck, receiver] label "capacity 5 packets" in stage\nrule = math "\\text{in flight} \\leq 5" in side\nstep 1: draw link\nstep 2: visit link, sender then visit link, bottleneck\nstep 3: highlight link; write rule',
            'lookup = pipeline nodes [key, slot] label "hash, then mod 8"\nstep 1: draw lookup then visit lookup, key',
            'model = pipeline nodes [tokens, embed, attend, expand, normalize, scores] label "one pass through a small transformer"\nstep 1: draw model\nstep 2: visit model, attend',
        ),
        broken=(
            ("link = pipeline nodes [sender]\nstep 1: draw link", "a pipeline joins 2 to 6 stages"),
            (
                "link = pipeline nodes [a, b, c, d, f, g, h]\nstep 1: draw link",
                "a pipeline joins 2 to 6 stages",
            ),
            ("link = pipeline nodes []\nstep 1: draw link", "a pipeline joins 2 to 6 stages"),
            (
                "link = pipeline nodes [sender, sender, receiver]\nstep 1: draw link",
                "each stage is named once",
            ),
            (
                "link = pipeline nodes [(sender, 1), (receiver, 2)]\nstep 1: draw link",
                "nodes holds names, such as [a, b]",
            ),
            (
                'link = pipeline nodes "sender"\nstep 1: draw link',
                "nodes takes a list such as [a, b]",
            ),
            (
                'link = pipeline label "capacity 5 packets"\nstep 1: draw link',
                "pipeline needs the setting nodes",
            ),
            (
                "ax = axes x 0..3 y 0..2\nlink = pipeline nodes [sender, bottleneck, receiver] on ax\nstep 1: draw link",
                "on is not a setting of pipeline",
            ),
            (
                "ax = axes x 0..3 y 0..2\nlink = pipeline nodes [sender, bottleneck, receiver] of ax\nstep 1: draw link",
                "of is not a setting of pipeline",
            ),
            (
                "link = pipeline nodes [sender, bottleneck, receiver] between (sender, receiver)\nstep 1: draw link",
                "between is not a setting of pipeline",
            ),
            (
                "link = pipeline nodes [sender, bottleneck, receiver]\nfill = flow into link rate 6\nstep 1: draw link; draw fill",
                "into takes a containers; link is of kind pipeline",
            ),
            (
                "link = pipeline nodes [sender, bottleneck, receiver]\np = point on link at 1\nstep 1: draw link then pop p",
                "on takes a plot or axes; link is of kind pipeline",
            ),
            (
                'link = pipeline nodes [sender, bottleneck, receiver] below rule\nrule = math "\\text{in flight} \\leq 5"\nstep 1: draw link',
                "rule is not declared; declare it before this line",
            ),
            (
                "link = pipeline nodes [sender, bottleneck, receiver]\nstep 1: draw chain",
                "chain is not declared; declare it before the steps",
            ),
            (
                "link = pipeline nodes [sender, bottleneck, receiver]\nstep 1: draw link; pop link",
                "pop applies to point",
            ),
            (
                "link = pipeline nodes [sender, bottleneck, receiver]\nstep 1: draw link then enqueue link, sender",
                "enqueue applies to queue; link is of kind pipeline",
            ),
            (
                "link = pipeline nodes [sender, bottleneck, receiver]\nstep 1: draw link then zoom link",
                "zoom applies to graph, containers; link is of kind pipeline",
            ),
            (
                "link = pipeline nodes [sender, bottleneck, receiver]\nstep 1: draw link then visit link, router",
                "router is not a node of link; its nodes are sender, bottleneck, receiver",
            ),
            (
                "link = pipeline nodes [sender, bottleneck, receiver]\nstep 1: draw link then visit link",
                "visit takes two targets: an object, then one of its nodes",
            ),
            (
                'link = pipeline nodes [sender, bottleneck, receiver] label "{load} packets"\nstep 1: draw link',
                "in braces write a free dial's name",
            ),
            (
                "link = pipeline 3 nodes [sender, receiver]\nstep 1: draw link",
                "a pipeline takes no value before its settings",
            ),
            (
                "link = pipeline nodes [sender, bottleneck, receiver] live\nstep 1: draw link",
                "a pipeline is never live",
            ),
        ),
        extends=None,
        applies=("draw", "highlight", "visit"),
    ),
    "code": Grown(
        role="source",
        examples=("c = code of @r1", "rule = code of @r1"),
        broken=(
            (
                "c = code\nax = axes x -3..3 y 0..9\nstep 1: draw ax",
                "code takes a source reference",
            ),
            (
                'c = code "x = x - rate * g"\nax = axes x -3..3 y 0..9\nstep 1: draw ax',
                "code takes a source reference",
            ),
            (
                'c = code of "descent"\nax = axes x -3..3 y 0..9\nstep 1: draw ax',
                "code takes a source reference",
            ),
        ),
        extends=None,
        applies=(),
    ),
    "scatter": Grown(
        role="block",
        examples=(
            'ax = axes x 0..4 y 0..6 label "y against x"\ndata = scatter on ax items [(1, 2), (2, 3.2), (3, 5), (4, 4.3)] label "data"\nfit = plot "1.4 + 0.9*x" on ax label "fit"\nstep 1: draw ax\nstep 2: draw data\nstep 3: draw fit then highlight data',
            'ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(0, 0)] label "one sample"\nstep 1: draw ax\nstep 2: draw data',
            'ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(0, 0), (0, 6), (4, 0), (4, 6), (0.25, 2.125), (0.25, 1.125), (0.5, 2.35), (0.5, 1.35), (0.75, 2.575), (0.75, 1.575), (1, 2.8), (1, 1.8), (1.25, 3.025), (1.25, 2.025), (1.5, 3.25), (1.5, 2.25), (1.75, 3.475), (1.75, 2.475), (2, 3.7), (2, 2.7), (2.25, 3.925), (2.25, 2.925), (2.5, 4.15), (2.5, 3.15), (2.75, 4.375), (2.75, 3.375), (3, 4.6), (3, 3.6), (3.25, 4.825), (3.25, 3.825), (3.5, 5.05), (3.5, 4.05)] label "noisy data" color accent\nstep 1: draw ax\nstep 2: draw data then highlight data',
            'nl = number_line x 0..12 label "wait minutes"\nsample = scatter on nl items [0, 5, 5, 5, 5, 5, 5, 12] label "eight waits" color highlight\nstep 1: draw nl\nstep 2: draw sample',
        ),
        broken=(
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax items []\nstep 1: draw ax\nstep 2: draw data",
                "holds no dots",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(0, 0), (0, 6), (4, 0), (4, 6), (0.25, 2.125), (0.25, 1.125), (0.5, 2.35), (0.5, 1.35), (0.75, 2.575), (0.75, 1.575), (1, 2.8), (1, 1.8), (1.25, 3.025), (1.25, 2.025), (1.5, 3.25), (1.5, 2.25), (1.75, 3.475), (1.75, 2.475), (2, 3.7), (2, 2.7), (2.25, 3.925), (2.25, 2.925), (2.5, 4.15), (2.5, 3.15), (2.75, 4.375), (2.75, 3.375), (3, 4.6), (3, 3.6), (3.25, 4.825), (3.25, 3.825), (3.5, 5.05), (3.5, 4.05), (2, 2)]\nstep 1: draw ax\nstep 2: draw data",
                "items holds 33 items; at most 32",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax items [1, 2, 3]\nstep 1: draw ax\nstep 2: draw data",
                "on axes each item is a pair of numbers such as (1, 2)",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(1, 2, 3)]\nstep 1: draw ax\nstep 2: draw data",
                "on axes each item is a pair of numbers such as (1, 2)",
            ),
            (
                "nl = number_line x 0..12\nsample = scatter on nl items [(1, 2), (3, 4)]\nstep 1: draw nl\nstep 2: draw sample",
                "on a number line each item is one number",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(4.5, 1)]\nstep 1: draw ax\nstep 2: draw data",
                "data's dot (4.5, 1) lies outside ax",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(-0.5, 1)]\nstep 1: draw ax\nstep 2: draw data",
                "data's dot (-0.5, 1) lies outside ax",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(1, 6.5)]\nstep 1: draw ax\nstep 2: draw data",
                "data's dot (1, 6.5) lies outside ax",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(1, -0.5)]\nstep 1: draw ax\nstep 2: draw data",
                "data's dot (1, -0.5) lies outside ax",
            ),
            (
                "nl = number_line x 0..12\nsample = scatter on nl items [3, 12.5]\nstep 1: draw nl\nstep 2: draw sample",
                "sample's dot 12.5 lies outside nl",
            ),
            (
                "nl = number_line x 0..12\nsample = scatter on nl items [-0.5, 3]\nstep 1: draw nl\nstep 2: draw sample",
                "sample's dot -0.5 lies outside nl",
            ),
            (
                "nl = number_line x 0..12\nsample = scatter on nl items [5, 5, 5, 5, 5, 5, 5]\nstep 1: draw nl\nstep 2: draw sample",
                "sample stacks 7 dots at 5 on nl; at most 6",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(1, 2), (3, 4), (1, 2)]\nstep 1: draw ax\nstep 2: draw data",
                "data puts two dots at (1, 2)",
            ),
            (
                'ax = axes x 0..4 y 0..6\nf = plot "x/2" on ax\ndata = scatter on f items [(1, 2)]\nstep 1: draw ax\nstep 2: draw data',
                "on takes a axes or number_line; f is of kind plot",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter of ax items [(1, 2)]\nstep 1: draw ax\nstep 2: draw data",
                "of is not a setting of scatter",
            ),
            (
                "ax = axes x 0..4 y 0..6\nnl = number_line x 0..12\ndata = scatter between (ax, nl) items [(1, 2)]\nstep 1: draw ax\nstep 2: draw data",
                "between is not a setting of scatter",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(1, 2)] in stage\nstep 1: draw ax\nstep 2: draw data",
                "in is not a setting of scatter",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter items [(1, 2)]\nstep 1: draw ax\nstep 2: draw data",
                "scatter needs the setting on",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax\nstep 1: draw ax\nstep 2: draw data",
                "scatter needs the setting items",
            ),
            (
                "data = scatter on ax items [(1, 2)]\nax = axes x 0..4 y 0..6\nstep 1: draw ax\nstep 2: draw data",
                "ax is not declared; declare it before this line",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(1, 2)]\nstep 1: draw ax\nstep 2: draw cloud",
                "cloud is not declared; declare it before the steps",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(1, 2)]\nstep 1: draw ax\nstep 2: draw data; pop data",
                "pop applies to point",
            ),
            (
                "ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(1, 2)]\nstep 1: draw ax\nstep 2: draw data then visit data, a",
                "visit applies to graph, pipeline, tree, grid, layers; data is of kind scatter",
            ),
            (
                'ax = axes x 0..4 y 0..6\ndata = scatter on ax items [(1, 2)] label "mean {mean}"\nstep 1: draw ax\nstep 2: draw data',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "parametric_curve": Grown(
        role="block",
        examples=(
            'ax = axes x -0.24..0.24 y -0.15..0.15 label "position in metres"\nq = point on ax at "(0, 0)" label "+q"\ns = parametric_curve "(0.1*cos(2*pi*t), 0.1*sin(2*pi*t))" on ax label "Gaussian surface"\nstep 1: draw ax; pop q\nstep 2: draw s then highlight s',
            'ax = axes x 0..2 y 0..2 label "objective against ratio r"\nf = plot "x" on ax label "r A"\ncap = parametric_curve "(1.2, 2*t)" on ax label "1 + epsilon" color accent\nstep 1: draw ax; draw f\nstep 2: draw cap then highlight cap',
            'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(1.6*cos(2*pi*t), sin(2*pi*t))" on ax label "touches every edge"\nstep 1: draw ax; draw c',
            'ax = axes x -0.6..0.6 y -1.2..0\narc = parametric_curve "(0.3*sin(t), -0.3*cos(t))" on ax range 0..0.35 label "theta"\nstep 1: draw ax; draw arc then highlight arc',
            'ax = axes x -1..1 y -1..1\nup = parametric_curve "(0.5, t)" on ax range -1..1 color muted\nstep 1: draw ax; draw up',
            'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax\ns = dial 0 range 0..1\np = point on ax at "(cos(2*pi*s), sin(2*pi*s))" label "({x}, {y})"\nstep 1: draw ax; draw c\nstep 2: pop p then turn s to 0.25',
        ),
        broken=(
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax range 1..1\nstep 1: draw c',
                "c's range 1..1 needs its low below its high",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax range 1..0\nstep 1: draw c',
                "c's range 1..0 needs its low below its high",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax range 1\nstep 1: draw c',
                "range takes a range such as 0..1",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t) + 0.7, sin(2*pi*t))" on ax\nstep 1: draw c',
                "c's curve leaves ax at t = 0, whose x runs -1.6..1.6 and y -1..1",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(-cos(2*pi*t) - 0.7, sin(2*pi*t))" on ax\nstep 1: draw c',
                "c's curve leaves ax at t = 0, whose x runs -1.6..1.6 and y -1..1",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(1.6*sin(2*pi*t), cos(2*pi*t) + 0.1)" on ax\nstep 1: draw c',
                "c's curve leaves ax at t = 0, whose x runs -1.6..1.6 and y -1..1",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(1.6*sin(2*pi*t), -cos(2*pi*t) - 0.1)" on ax\nstep 1: draw c',
                "c's curve leaves ax at t = 0, whose x runs -1.6..1.6 and y -1..1",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(t, 0)" on ax range -1.7..0\nstep 1: draw c',
                "c's curve leaves ax at t = -1.7, whose x runs -1.6..1.6 and y -1..1",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nr = dial 1 range 0.5..1.7\nc = parametric_curve "(r*cos(2*pi*t), 0.5*r*sin(2*pi*t))" on ax\nstep 1: draw c',
                "c's curve leaves ax at t = 0, whose x runs -1.6..1.6 and y -1..1 at r = 1.7",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "t^2" on ax\nstep 1: draw c',
                'c\'s value takes a pair such as "(cos(2*pi*t), sin(2*pi*t))"',
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(t, t, t)" on ax\nstep 1: draw c',
                'c\'s value takes a pair such as "(cos(2*pi*t), sin(2*pi*t))"',
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(x, x^2)" on ax\nstep 1: draw c',
                "x is not a number dial, an iterate or a constant; its parameters are t",
            ),
            (
                "ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve on ax\nstep 1: draw c",
                "a parametric_curve needs a value after its kind",
            ),
            (
                'c = parametric_curve "(cos(2*pi*t), sin(2*pi*t))"\nstep 1: draw c',
                "parametric_curve needs the setting on",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nf = plot "x/2" on ax\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on f\nstep 1: draw c',
                "on takes a axes; f is of kind plot",
            ),
            (
                'nl = number_line x -2..2\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on nl\nstep 1: draw nl; draw c',
                "on takes a axes; nl is of kind number_line",
            ),
            (
                'm = math "x^2 + y^2 = 1"\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on m\nstep 1: draw c',
                "on takes a axes; m is of kind math",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" of ax\nstep 1: draw c',
                "of is not a setting of parametric_curve",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax x 0..1\nstep 1: draw c',
                "x is not a setting of parametric_curve",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax in stage\nstep 1: draw c',
                "in is not a setting of parametric_curve",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax color red\nstep 1: draw c',
                "there is no colour role red",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax\np = point on c at 0.25\nstep 1: draw c; pop p',
                "on takes a plot or axes; c is of kind parametric_curve",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax\np = point on ax at "(1, 0)"\nk = tangent of c at p\nstep 1: draw c; draw k',
                "of takes a plot; c is of kind parametric_curve",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax\nstep 1: pop c',
                "pop applies to point",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax\nstep 1: draw c then write c',
                "write applies to math, label, prose; c is of kind parametric_curve",
            ),
            (
                'c = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax\nax = axes x -1.6..1.6 y -1..1\nstep 1: draw c',
                "ax is not declared; declare it before this line",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(r*cos(2*pi*t), r*sin(2*pi*t))" on ax\nr = dial 0.5 range 0.1..1\nstep 1: draw c',
                "r is not a number dial, an iterate or a constant; its parameters are t; declare it before this line",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax\nstep 1: draw loop',
                "loop is not declared; declare it before the steps",
            ),
            (
                'ax = axes x -1.6..1.6 y -1..1\nc = parametric_curve "(cos(2*pi*t), sin(2*pi*t))" on ax label "radius {x}"\nstep 1: draw c',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "area_under": Grown(
        role="block",
        examples=(
            'ax = axes x 0..4 y 0..4\nf = plot "x" on ax label "f(x) = x"\nt = dial 2 range 1..4 by 0.5\np = point on f at t label "x = {x}"\nA = area_under of f from 0 to t label "A = {area}"\nstep 1: draw ax; draw f\nstep 2: pop p then draw A\nstep 3: turn t to 3\n',
            'ax = axes x -2..2 y -1..4\nf = plot "x^2" on ax label "f(x) = x^2"\nA = area_under of f from -2 to 2 label "area {area}" color primary\nstep 1: draw ax; draw f\nstep 2: draw A then highlight A\n',
            'ax = axes x -3..1 y -3..1\nf = plot "x" on ax x -2.5..0.5 label "f(x) = x"\nA = area_under of f from -2.5 to 0.5 label "signed area {area}" color warning\nstep 1: draw ax; draw f\nstep 2: draw A\n',
            'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nh = dial 0.5 range 0.1..1 by 0.1\nA = area_under of f from 0 to 2 label "A(2) = {area}"\nB = area_under of f from 2 to "2 + h" label "{area}" color accent\nstep 1: draw ax; draw f\nstep 2: draw A then draw B\nstep 3: turn h to 1\nstep 4: turn h to 0.1\n',
            'ax = axes x -4..4 y 0..0.5\nf = plot "exp(-x^2 / 2) / sqrt(2 * pi)" on ax label "null density"\nL = area_under of f from -4 to -2 color warning\nR = area_under of f from 2 to 4 label "tail {area}" color warning\nstep 1: draw ax; draw f\nstep 2: draw L; draw R\n',
        ),
        broken=(
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nA = area_under of f from -0.5 to 2\nstep 1: draw ax; draw f; draw A\n',
                "A's from -0.5 lies outside f, whose x runs 0..3",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nA = area_under of f from 0 to 3.5\nstep 1: draw ax; draw f; draw A\n',
                "A's to 3.5 lies outside f, whose x runs 0..3",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax x 0..2\nA = area_under of f from 0 to 2.5\nstep 1: draw ax; draw f; draw A\n',
                "A's to 2.5 lies outside f, whose x runs 0..2",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nh = dial 0.5 range 0.1..1.5 by 0.1\nA = area_under of f from 2 to "2 + h"\nstep 1: draw ax; draw f; draw A\n',
                "A's to 3.5 lies outside f, whose x runs 0..3, at h = 1.5",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nA = area_under of f from 2 to 1\nstep 1: draw ax; draw f; draw A\n',
                "A's from 2 is not left of its to 1",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nt = dial 2 range 0.5..3 by 0.5\nA = area_under of f from 1 to t\nstep 1: draw ax; draw f; draw A\n',
                "A's from 1 is not left of its to 0.5 at t = 0.5",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nA = area_under of f from 1 to 1\nstep 1: draw ax; draw f; draw A\n',
                "A has no width; its from and to are both 1",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nA = area_under of ax from 0 to 2\nstep 1: draw ax; draw f; draw A\n',
                "of takes a plot; ax is of kind axes",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\np = point on f at 1\nA = area_under of p from 0 to 2\nstep 1: draw ax; draw f; draw A\n',
                "of takes a plot; p is of kind point",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nA = area_under on f from 0 to 2\nstep 1: draw ax; draw f; draw A\n',
                "on is not a setting of area_under",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\na = point on f at 0\nb = point on f at 2\nA = area_under between (a, b)\nstep 1: draw ax; draw f; draw A\n',
                "between is not a setting of area_under",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nA = area_under from 0 to 2\nstep 1: draw ax; draw f; draw A\n',
                "area_under needs the setting of",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nA = area_under of f from 0\nstep 1: draw ax; draw f; draw A\n',
                "area_under needs the setting to",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nA = area_under of f to 2\nstep 1: draw ax; draw f; draw A\n',
                "area_under needs the setting from",
            ),
            (
                'ax = axes x 0..3 y 0..3\nA = area_under of f from 0 to 2\nf = plot "x" on ax\nstep 1: draw ax; draw f; draw A\n',
                "f is not declared; declare it before this line",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nA = area_under of f from 0 to t\nt = dial 2 range 1..3 by 0.5\nstep 1: draw ax; draw f; draw A\n',
                "t is not a number dial, an iterate or a constant; declare it before this line",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nA = area_under of f from (0, 1) to 2\nstep 1: draw ax; draw f; draw A\n',
                'from takes an expression in double quotes, such as "2*x", a number or a name',
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nA = area_under of f from 0 to 2 label "area {slope}"\nstep 1: draw ax; draw f; draw A\n',
                "the label of A shows {slope}; in braces write area or a free dial's name",
            ),
            (
                'ax = axes x 0..3 y 0..3\nf = plot "x" on ax label "f(x) = x"\nA = area_under of f from 0 to 2\nstep 1: draw ax; draw f; pop A\n',
                "pop applies to point",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "projection": Grown(
        role="block",
        examples=(
            'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 1.7\nb = point on f at 2.3\nda = projection of a label "x = {x}"\ndb = projection of b label "x = {x}"\nha = projection of a side left label "f = {y}"\nhb = projection of b side left label "f = {y}"\nstep 1: draw ax; draw f\nstep 2: pop a; pop b\nstep 3: draw da; draw db\nstep 4: draw ha; draw hb\n',
            'ax = axes x -1..4 y -1..3\na = vector on ax to (4, 2) label "a"\nb = vector on ax to (1, 3) label "b"\np = projection of b on a label "drop {length}" color accent\nstep 1: draw ax; draw a\nstep 2: draw b\nstep 3: draw p then highlight p\n',
            'ax = axes x 0..4 y 0..3\np = point on ax at "(4, 3)" label "p"\nd = projection of p side below label "x = {x}"\nh = projection of p side left label "y = {y}"\nstep 1: draw ax\nstep 2: pop p then draw d; draw h\n',
            'ax = axes x -3..3 y -2..2\np = point on ax at "(-3, -2)"\nd = projection of p side below label "{x}"\nh = projection of p side left label "{y}"\nstep 1: draw ax\nstep 2: pop p then draw d; draw h\n',
            'ax = axes x 0..4 y 0..3\nu = vector on ax to (4, 2) label "u"\nt = dial 0 range 0..3.5 by 0.5\np = point on ax at "(t, 3)"\nd = projection of p on u label "foot ({x}, {y})"\nstep 1: draw ax; draw u\nstep 2: pop p then draw d\nstep 3: turn t to 3.5\n',
        ),
        broken=(
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\nd = projection of a\na = point on f at 2\nstep 1: draw d\n',
                "a is not declared; declare it before this line",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 1.7\nb = point on f at 2.3\nd = projection of f\nstep 1: draw d\n',
                "of takes a point or vector; f is of kind plot",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 1.7\nb = point on f at 2.3\nd = projection of a on ax\nstep 1: draw d\n',
                "on takes a vector; ax is of kind axes",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 1.7\nb = point on f at 2.3\nd = projection of a on b\nstep 1: draw d\n',
                "on takes a vector; b is of kind point",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 1.7\nb = point on f at 2.3\nd = projection side below\nstep 1: draw d\n',
                "projection needs the setting of",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 1.7\nb = point on f at 2.3\nd = projection between (a, b)\nstep 1: draw d\n',
                "between is not a setting of projection",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 1.7\nb = point on f at 2.3\nd = projection of a side above\nstep 1: draw d\n',
                "side of a projection is below, for the x axis, or left, for the y axis; above names neither",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 1.7\nb = point on f at 2.3\nd = projection of a side right\nstep 1: draw d\n',
                "side of a projection is below, for the x axis, or left, for the y axis; right names neither",
            ),
            (
                'ax = axes x -1..4 y -1..3\na = vector on ax to (4, 2) label "a"\nb = vector on ax to (1, 3) label "b"\nd = projection of b on a side below\nstep 1: draw d\n',
                "side is for a drop to an axis; d drops onto the line of a",
            ),
            (
                'ax = axes x -1..4 y -1..3\na = vector on ax to (4, 2) label "a"\nb = vector on ax to (1, 3) label "b"\nd = projection of a on a\nstep 1: draw d\n',
                "d drops a onto its own line",
            ),
            (
                "board compare\nax = axes x -1..4 y -1..3 in left\nbx = axes x -1..4 y -1..3 in right\na = vector on ax to (4, 2)\nb = vector on bx to (1, 3)\nd = projection of b on a\nstep 1: draw d\n",
                "d drops b onto a, but b is on bx and a on ax",
            ),
            (
                "ax = axes x 0..4 y 0..3\na = vector on ax to (1, 1)\nb = vector on ax to (4, 3)\nd = projection of b on a\nstep 1: draw d\n",
                "d's foot (3.5, 3.5) lies outside ax",
            ),
            (
                "ax = axes x -1..4 y -1..3\na = vector on ax to (2, 1)\nb = vector on ax from (-1, -1) to (1, 2)\nd = projection of b on a\nstep 1: draw d\n",
                "d's shadow starts at (-1.2, -0.6), outside ax",
            ),
            (
                'ax = axes x 0..4 y 0..3\nu = vector on ax to (4, 2)\nt = dial 0 range 0..4\np = point on ax at "(t, 3)"\nd = projection of p on u\nstep 1: draw d\n',
                "d's foot (4.4, 2.2) lies outside ax, whose ranges are x 0..4 and y 0..3 at t = 4",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 1.7\nb = point on f at 2.3\nd = projection of a label "slope {slope}"\nstep 1: draw d\n',
                "the label of d shows {slope}; in braces write x, y, length or a free dial's name",
            ),
            (
                'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 1.7\nb = point on f at 2.3\nd = projection of a\nstep 1: pop d\n',
                "pop applies to point",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "callout": Grown(
        role="block",
        examples=(
            'board side\ndb = prose "DB 0 holds mykey" in stage\nbuckets = array items [0, 1, 2, 3, 4, 5, 6, 7] label "buckets" below db\nhash = callout "hash(mykey) = 5" on buckets at "5" side above\nval = prose "value hello" below buckets\nstep 1: write db\nstep 2: draw buckets\nstep 3: draw hash\nstep 4: write val\n',
            'board side\nmem = array items [15, 23] label "Memory" in stage\ndisk = array items [15, 23] label "Disk File" below mem\nlogbox = array items [15, 23] label "Log" beside mem\nreplay = callout "replay after crash" on logbox side above\nstep 1: draw mem; draw disk\nstep 2: draw logbox\nstep 3: draw replay\n',
            'board full\nkeys = array items [8, 15, 42, 23] label "keys"\npivot = callout "pivot" on keys at "2" side below color accent\nstep 1: draw keys\nstep 2: draw pivot then pulse pivot\n',
            'board full\nbuckets = array items [0, 1, 2, 3, 4, 5, 6, 7] label "buckets"\nfirst = callout "hash(a) = 0" on buckets at "0" side above\nstep 1: draw buckets\nstep 2: draw first then highlight first\n',
            'board full\nbuckets = array items [0, 1, 2, 3, 4, 5, 6, 7] label "buckets"\nlast = callout "hash(b) = 7" on buckets at "7" side right color warning\nstep 1: draw buckets\nstep 2: draw last\n',
            'board side\ng = math "G_{\\text{parent}} = 0.44" in side\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain" in stage\nbest = callout "best objective" on gains at split_b side above color accent\nstep 1: write g\nstep 2: draw gains\nstep 3: draw best then pulse best\n',
            'board full\nnet = pipeline nodes [inputs, hidden, loss] label "forward pass"\nextra = callout "one extra pass" on net at loss side below\nstep 1: draw net\nstep 2: draw extra then visit net, loss\n',
            'board full\ncopy_a = containers capacity 30 level "20" label "copy A"\nlead = callout "leader" on copy_a side above color highlight\nstep 1: draw copy_a\nstep 2: draw lead then highlight lead\n',
            'board full\nnl = number_line x 0..14 label "wait minutes"\ntail = callout "tail missed" on nl x 9..14 side below color warning\nstep 1: draw nl\nstep 2: draw tail\n',
            'board full\nnl = number_line x 0..14 label "wait minutes"\nbulk = callout "most waits" on nl x 0..5 side above\nstep 1: draw nl\nstep 2: draw bulk then highlight bulk\n',
            'board full\ng = graph nodes [a, b, c] edges [(a, b), (b, c)] label "path"\nstart = callout "start here" on g at a side left color muted\nstep 1: draw g\nstep 2: draw start then visit g, a\n',
            'board side\nlr = dial 0.3 range 0.05..0.9 by 0.05\nm = math "x_{k+1} = x_k - \\alpha g" in side\nstride = callout "step size {lr}" on m side right\nstep 1: write m\nstep 2: draw stride; turn lr to 0.5\n',
        ),
        broken=(
            (
                'board full\nbest = callout "best objective" on gains at split_b\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nstep 1: draw gains; draw best\n',
                "gains is not declared; declare it before this line",
            ),
            (
                'board full\nlr = dial 0.3 range 0.05..0.9 by 0.05\nbest = callout "step size" on lr\nstep 1: draw best\n',
                "lr is of kind dial",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\ncap = label "gain" on gains\nbest = callout "best objective" on cap\nstep 1: draw gains; write cap\nstep 2: draw best\n',
                "cap is of kind label",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "best objective" to gains\nstep 1: draw gains; draw best\n',
                "to is not a setting of callout; its settings are on, at, x, side, color",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "best objective" between (gains, gains)\nstep 1: draw gains; draw best\n',
                "between is not a setting of callout",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "best objective" side above\nstep 1: draw gains; draw best\n',
                "callout needs the setting on",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout on gains at split_b\nstep 1: draw gains; draw best\n',
                "a callout needs a value after its kind: text in double quotes",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout 3 on gains at split_b\nstep 1: draw gains; draw best\n',
                "value takes text in double quotes",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "best objective" on gains at split_c\nstep 1: draw gains; draw best\n',
                "at names split_c; gains has the bars split_a, split_b",
            ),
            (
                'board full\nnet = pipeline nodes [inputs, hidden, loss]\nextra = callout "one extra pass" on net at output\nstep 1: draw net; draw extra\n',
                "at names output; net has the stages inputs, hidden, loss",
            ),
            (
                'board full\ng = graph nodes [a, b, c] edges [(a, b), (b, c)]\nstart = callout "start here" on g at d\nstep 1: draw g; draw start\n',
                "at names d; g has the nodes a, b, c",
            ),
            (
                'board full\ncopy_a = containers capacity 30 level "20" label "copy A"\nlead = callout "leader" on copy_a at top\nstep 1: draw copy_a; draw lead\n',
                "copy_a is of kind containers, so leave at out",
            ),
            (
                'board full\nnl = number_line x 0..14 label "wait minutes"\ntail = callout "tail missed" on nl at tail\nstep 1: draw nl; draw tail\n',
                "nl is of kind number_line, so mark its stretch with x",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "best objective" on gains at 2\nstep 1: draw gains; draw best\n',
                "at takes text in double quotes",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "best objective" on gains[split_b]\nstep 1: draw gains; draw best\n',
                "on takes a name; name the part with at, as in on gains at split_b",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "best objective" on gains x 0..1\nstep 1: draw gains; draw best\n',
                "x marks a stretch of a number line; gains is of kind bars",
            ),
            (
                'board full\nnl = number_line x 0..14 label "wait minutes"\ntail = callout "tail missed" on nl x -1..3\nstep 1: draw nl; draw tail\n',
                "tail's x -1..3 runs outside nl, whose x runs 0..14",
            ),
            (
                'board full\nnl = number_line x 0..14 label "wait minutes"\ntail = callout "tail missed" on nl x 9..15\nstep 1: draw nl; draw tail\n',
                "tail's x 9..15 runs outside nl, whose x runs 0..14",
            ),
            (
                'board full\nnl = number_line x 0..14 label "wait minutes"\ntail = callout "tail missed" on nl x 14..9\nstep 1: draw nl; draw tail\n',
                "tail's x needs its low below its high",
            ),
            (
                'board full\nnl = number_line x 0..14 label "wait minutes"\ntail = callout "tail missed" on nl x 9\nstep 1: draw nl; draw tail\n',
                "x takes a range such as 0..1",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "best objective" on gains side up\nstep 1: draw gains; draw best\n',
                "side takes one of left, right, above, below",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "best objective" on gains color red\nstep 1: draw gains; draw best\n',
                "there is no colour role red",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "gain {x}" on gains at split_b\nstep 1: draw gains; draw best\n',
                "the label of best shows {x}; in braces write a free dial's name",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "call splitGain first" on gains\nstep 1: draw gains; draw best\n',
                "reads like a source name or path",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "best objective" on gains live\nstep 1: draw gains; draw best\n',
                "live marks a dial the tutor may turn; a callout is never live",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "best objective" on gains\nstep 1: draw gains; pop best\n',
                "pop applies to point",
            ),
            (
                'board full\ngains = bars items [(split_a, 0.02), (split_b, 0.11)] range 0..0.15 label "Gini gain"\nbest = callout "best objective" on gains\nstep 1: draw gains; write best\n',
                "best is of kind callout",
            ),
            (
                'board full\nbuckets = array items [0, 1, 2, 3, 4, 5, 6, 7] label "buckets"\nhash = callout "hash(mykey) = 8" on buckets at "8"\nstep 1: draw buckets; draw hash\n',
                "at names 8; buckets has the cells 0 to 7, counted from 0",
            ),
            (
                'board full\nbuckets = array items [0, 1, 2, 3, 4, 5, 6, 7] label "buckets"\nhash = callout "before the first" on buckets at "-1"\nstep 1: draw buckets; draw hash\n',
                "at names -1; buckets has the cells 0 to 7, counted from 0",
            ),
            (
                'board full\nbuckets = array items [0, 1, 2, 3, 4, 5, 6, 7] label "buckets"\nhash = callout "hash(mykey) = 5" on buckets at five\nstep 1: draw buckets; draw hash\n',
                "at names five; buckets has the cells 0 to 7, counted from 0",
            ),
            (
                'board full\nbuckets = array items [0, 1, 2, 3, 4, 5, 6, 7] label "buckets"\nhash = callout "hash(mykey) = 5" on buckets[5]\nstep 1: draw buckets; draw hash\n',
                'on takes a name; name the cell with at, as in on buckets at "5"',
            ),
            (
                'board full\nq = queue items [a, b, c]\nhead = callout "next out" on q at "0"\nstep 1: draw q; draw head\n',
                "q is of kind queue, so leave at out",
            ),
        ),
        extends=None,
        applies=("draw", "highlight", "pulse"),
    ),
    "plane": Grown(
        role="block",
        examples=(
            'pl = plane x 0..4 y 0..3 label "a 4 by 3 rectangle"\narea = math "\\text{area} = 4 \\times 3 = 12" below pl\nstep 1: draw pl\nstep 2: write area then highlight pl',
            'board full\nsq = plane x 0..1 y 0..1 label "the unit square"\none = label "area 1" on sq\nstep 1: draw sq then write one',
            'pl = plane x -6..6 y -6..6 label "twelve units each way"\nstep 1: draw pl then highlight pl',
            'board side\npl = plane x -1..5 y -1..4 in stage\nd = math "\\text{det} \\begin{pmatrix} 3 & 1 \\\\ 1 & 2 \\end{pmatrix} = 5" in side\nstep 1: draw pl\nstep 2: write d',
            'pl = plane x 1..7 y 1..3 label "x from 1 to 7" align left\nstep 1: draw pl then highlight pl',
        ),
        broken=(
            ("pl = plane x 0..0 y 0..3\nstep 1: draw pl", "pl's x needs its low below its high"),
            ("pl = plane x 3..1 y 0..3\nstep 1: draw pl", "pl's x needs its low below its high"),
            ("pl = plane x 0..4 y 2..2\nstep 1: draw pl", "pl's y needs its low below its high"),
            ("pl = plane x -6..7 y 0..3\nstep 1: draw pl", "pl's x spans 13 units; at most 12"),
            ("pl = plane x 0..4 y -7..6\nstep 1: draw pl", "pl's y spans 13 units; at most 12"),
            (
                "pl = plane x 0.5..4 y 0..3\nstep 1: draw pl",
                "pl's x ends must be whole numbers, such as -1..5",
            ),
            (
                "pl = plane x 0..4 y 0..2.5\nstep 1: draw pl",
                "pl's y ends must be whole numbers, such as -1..5",
            ),
            ("pl = plane x 4 y 0..3\nstep 1: draw pl", "x takes a range such as 0..1"),
            ("pl = plane x 0..4\nstep 1: draw pl", "plane needs the setting y"),
            ("pl = plane x 0..4 y 0..3 z 0..2\nstep 1: draw pl", "z is not a setting of plane"),
            (
                "ax = axes x 0..4 y 0..3\npl = plane x 0..4 y 0..3 on ax\nstep 1: draw pl",
                "on is not a setting of plane",
            ),
            (
                "ax = axes x 0..4 y 0..3\npl = plane x 0..4 y 0..3 of ax\nstep 1: draw pl",
                "of is not a setting of plane",
            ),
            (
                'pl = plane x 0..4 y 0..3 label "a 4 by 3 rectangle"\nv = vector on pl to (3, 1)\nstep 1: draw pl; draw v',
                "on takes a axes; pl is of kind plane",
            ),
            (
                'pl = plane x 0..4 y 0..3 label "a 4 by 3 rectangle"\np = point on pl at 1\nstep 1: draw pl; pop p',
                "on takes a plot or axes; pl is of kind plane",
            ),
            ("pl = plane x 0..4 y 0..3 in nowhere\nstep 1: draw pl", "there is no region nowhere"),
            (
                "pl = plane x 0..4 y 0..3 align up\nstep 1: draw pl",
                "align takes one of left, right, above, below",
            ),
            (
                'pl = plane x 0..4 y 0..3 label "a 4 by 3 rectangle"\nstep 1: pop pl',
                "pop applies to point",
            ),
            (
                'pl = plane x 0..4 y 0..3 label "a 4 by 3 rectangle"\nstep 1: draw pl then write pl',
                "write applies to math, label, prose; pl is of kind plane",
            ),
            (
                'pl = plane x 0..4 y 0..3 below m\nm = math "A = 12"\nstep 1: draw pl',
                "m is not declared; declare it before this line",
            ),
            (
                'pl = plane x 0..4 y 0..3 label "a 4 by 3 rectangle"\nstep 1: draw grid',
                "grid is not declared; declare it before the steps",
            ),
            (
                'pl = plane x 0..4 y 0..3 label "area {x}"\nstep 1: draw pl',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "matrix_grid": Grown(
        role="block",
        examples=(
            'board side\nP = matrix_grid items [[1, 1], [1, -1]] label "change matrix"\nxnew = matrix_grid items [[2], [1]] label "new coordinates" beside P\nm = math "x_{\\text{old}} = P x_{\\text{new}} = \\begin{pmatrix} 3 \\\\ 1 \\end{pmatrix}" in side\nstep 1: draw P\nstep 2: draw xnew\nstep 3: write m then highlight P',
            'w = matrix_grid items [[0.5]] label "one weight"\nstep 1: draw w',
            'mix = matrix_grid items [[1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1]] range 0..1 label "mix weights"\nstep 1: draw mix then highlight mix',
            'every = matrix_grid items [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]] range 0..1 label "allow all"\npast = matrix_grid items [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]] range 0..1 label "allow past" beside every\nstep 1: draw every\nstep 2: draw past then highlight past',
            'scores = matrix_grid items [[1, 1, 1], [1, 2, 1.9], [1, 1.9, 1.81]] range 0..2 label "scores"\nweights = matrix_grid items [[0.33, 0.33, 0.33], [0.2, 0.41, 0.38], [0.21, 0.41, 0.38]] range 0..1 label "softmax weights" beside scores\nstep 1: draw scores\nstep 2: draw weights then highlight weights',
        ),
        broken=(
            (
                "P = matrix_grid items []\nstep 1: draw P",
                "P holds no rows; a matrix_grid holds 1 to 8 rows",
            ),
            ("P = matrix_grid items [[]]\nstep 1: draw P", "row 1 of P holds no numbers"),
            (
                "P = matrix_grid items [[0], [1], [2], [3], [4], [5], [6], [7], [8]]\nstep 1: draw P",
                "P holds 9 rows; at most 8",
            ),
            (
                "P = matrix_grid items [[0, 1, 2, 3, 4, 5, 6, 7, 8]]\nstep 1: draw P",
                "P holds 9 columns; at most 8",
            ),
            (
                "P = matrix_grid items [1, -1]\nstep 1: draw P",
                "each row is a list of numbers, such as [1, 0]",
            ),
            (
                "P = matrix_grid items [(1, 1), (1, -1)]\nstep 1: draw P",
                "each row is a list of numbers, such as [1, 0]",
            ),
            (
                "P = matrix_grid items [[1, 1], [1]]\nstep 1: draw P",
                "row 2 of P holds 1 numbers; each row holds as many numbers as the first, 2",
            ),
            (
                "P = matrix_grid items [[a, b], [c, d]]\nstep 1: draw P",
                "a matrix_grid's cells are numbers; write symbols in math",
            ),
            (
                'P = matrix_grid items [["one", 1], [1, -1]]\nstep 1: draw P',
                "a matrix_grid's cells are numbers; write symbols in math",
            ),
            (
                "P = matrix_grid items [[1, 1], [1, xs[0]]]\nstep 1: draw P",
                "a matrix_grid's cells are numbers; write symbols in math",
            ),
            (
                "P = matrix_grid items [[0.3333333, 1], [1, -1]]\nstep 1: draw P",
                "a cell's number is written in at most 6 characters",
            ),
            (
                "P = matrix_grid items [[1, 1], [1, -1]] range 1..0\nstep 1: draw P",
                "needs its low below its high",
            ),
            (
                "P = matrix_grid items [[1, 1], [1, -1]] range 0..1\nstep 1: draw P",
                "P's cell at row 2, column 2, -1, is outside its range 0..1",
            ),
            (
                "P = matrix_grid items [[1, 1], [1, -1]] range 1\nstep 1: draw P",
                "range takes a range such as 0..1",
            ),
            (
                'P = matrix_grid label "change matrix"\nstep 1: draw P',
                "matrix_grid needs the setting items",
            ),
            ("P = matrix_grid items 4\nstep 1: draw P", "items takes a list such as [a, b]"),
            (
                "ax = axes x 0..3 y 0..3\nP = matrix_grid items [[1, 1], [1, -1]] on ax\nstep 1: draw P",
                "on is not a setting of matrix_grid",
            ),
            (
                "ax = axes x 0..3 y 0..3\nP = matrix_grid items [[1, 1], [1, -1]] of ax\nstep 1: draw P",
                "of is not a setting of matrix_grid",
            ),
            (
                "ax = axes x 0..3 y 0..3\nP = matrix_grid items [[1, 1], [1, -1]] between (ax, ax)\nstep 1: draw P",
                "between is not a setting of matrix_grid",
            ),
            (
                'P = matrix_grid items [[1, 1], [1, -1]] label "change matrix"\nstep 1: draw P; pop P',
                "pop applies to point",
            ),
            (
                'P = matrix_grid items [[1, 1], [1, -1]] label "change matrix"\nstep 1: draw P then visit P, b1',
                "visit applies to graph, pipeline, tree, grid, layers; P is of kind matrix_grid",
            ),
            (
                'P = matrix_grid items [[1, 1], [1, -1]] label "change matrix"\nstep 1: draw P then enqueue P, b1',
                "enqueue applies to queue; P is of kind matrix_grid",
            ),
            (
                'P = matrix_grid items [[1, 1], [1, -1]] label "change matrix"\nstep 1: write P',
                "write applies to math, label, prose; P is of kind matrix_grid",
            ),
            (
                'P = matrix_grid items [[1, 1], [1, -1]] below m\nm = math "x = P y"\nstep 1: draw P',
                "m is not declared; declare it before this line",
            ),
            (
                'P = matrix_grid items [[1, 1], [1, -1]] label "change matrix"\nstep 1: draw Q',
                "Q is not declared; declare it before the steps",
            ),
            (
                'P = matrix_grid items [[1, 1], [1, -1]] label "det {det}"\nstep 1: draw P',
                "in braces write a free dial's name",
            ),
            (
                "P = matrix_grid items [[1, 1], [1, -1]] live\nstep 1: draw P",
                "a matrix_grid is never live",
            ),
            (
                "P = matrix_grid [[1, 1], [1, -1]]\nstep 1: draw P",
                "a matrix_grid takes no value before its settings",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "histogram": Grown(
        role="block",
        examples=(
            'means = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13] range 0..400 label "1000 resample means"\nmid = math "\\bar{x} \\approx 6.2" below means\nstep 1: draw means\nstep 2: write mid then highlight means',
            'nulls = histogram x -6..6 items [50, 50] label "100 repeats"\nstep 1: draw nulls',
            'nulls = histogram x -8..8 items [0, 0, 0, 0, 0, 1, 2, 3, 5, 8, 12, 16, 20, 25, 28, 30, 30, 28, 25, 20, 16, 12, 8, 5, 3, 2, 1, 0, 0, 0, 0, 0] range 0..30 label "differences under the null"\nstep 1: draw nulls then highlight nulls',
            'board side\nratios = histogram x 0.8..1.4 items [0, 1, 8, 6, 3, 1] range 0..10 label "epoch 1 ratios" in side align left\nclip = math "r \\leq 1 + \\epsilon" in stage\nstep 1: write clip\nstep 2: draw ratios',
        ),
        broken=(
            ("means = histogram x 4.5..8 items []\nstep 1: draw means", "holds no bins"),
            (
                "means = histogram x 4.5..8 items [348]\nstep 1: draw means",
                "holds 1 bin; a histogram needs at least 2",
            ),
            (
                "means = histogram x 4.5..8 items [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]\nstep 1: draw means",
                "items holds 33 items; at most 32",
            ),
            (
                "means = histogram x 4.5..8 items [(a, 12), (b, 74)]\nstep 1: draw means",
                "items are counts, numbers such as 12",
            ),
            (
                "means = histogram x 4.5..8 items [low, high]\nstep 1: draw means",
                "items are counts, numbers such as 12",
            ),
            (
                "means = histogram x 4.5..8 items [12, -1, 236]\nstep 1: draw means",
                "bin 2 holds -1; a count is never below 0",
            ),
            (
                "means = histogram x 8..8 items [12, 74, 236, 348, 231, 86, 13]\nstep 1: draw means",
                "means's x needs its low below its high",
            ),
            (
                "means = histogram x 8..4.5 items [12, 74, 236, 348, 231, 86, 13]\nstep 1: draw means",
                "means's x needs its low below its high",
            ),
            (
                "means = histogram x 4.5 items [12, 74, 236, 348, 231, 86, 13]\nstep 1: draw means",
                "x takes a range such as 0..1",
            ),
            (
                "means = histogram items [12, 74, 236, 348, 231, 86, 13]\nstep 1: draw means",
                "histogram needs the setting x",
            ),
            ("means = histogram x 4.5..8\nstep 1: draw means", "histogram needs the setting items"),
            (
                "means = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13] range 0..300\nstep 1: draw means",
                "bin 4 at 348 is outside its range 0..300",
            ),
            (
                "means = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13] range 10..400\nstep 1: draw means",
                "must start at 0",
            ),
            (
                "means = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13] range -10..400\nstep 1: draw means",
                "must start at 0",
            ),
            (
                "means = histogram x 4.5..8 items [0, 0] range 0..0\nstep 1: draw means",
                "low below its high",
            ),
            (
                "means = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13] range 400\nstep 1: draw means",
                "range takes a range such as 0..1",
            ),
            (
                "means = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13] y 0..400\nstep 1: draw means",
                "y is not a setting of histogram",
            ),
            (
                "ax = axes x 4.5..8 y 0..400\nmeans = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13] on ax\nstep 1: draw ax; draw means",
                "on is not a setting of histogram",
            ),
            (
                "nl = number_line x 4.5..8\nmeans = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13] of nl\nstep 1: draw nl; draw means",
                "of is not a setting of histogram",
            ),
            (
                "means = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13]\np = point on means at 6.2\nstep 1: draw means; pop p",
                "means is of kind histogram",
            ),
            (
                "means = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13]\nstep 1: draw means; pop means",
                "pop applies to point",
            ),
            (
                "means = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13]\nstep 1: draw means then write means",
                "write applies to math, label, prose; means is of kind histogram",
            ),
            (
                'means = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13] below mid\nmid = math "\\bar{x} = 6.2"\nstep 1: draw means',
                "mid is not declared; declare it before this line",
            ),
            (
                "means = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13]\nstep 1: draw spread",
                "spread is not declared; declare it before the steps",
            ),
            (
                'means = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13] label "centre {mean}"\nstep 1: draw means',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "matrix_on_space": Grown(
        role="pattern",
        examples=(
            'ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (3, 1), second (1, 2)\nd = math "\\text{det} \\begin{pmatrix} 3 & 1 \\\\ 1 & 2 \\end{pmatrix} = 3 \\cdot 2 - 1 \\cdot 1 = 5" below ax\nstep 1: draw ax\nstep 2: arrive m\nstep 3: map m\nstep 4: write d\n',
            "ax = axes x -3..3 y -2..2\nuse pattern matrix_on_space as m with space ax, first (-3, -2), second (3, -2)\nstep 1: draw ax; arrive m then map m\n",
            "ax = axes x -3..3 y -2..2\nuse pattern matrix_on_space as m with space ax, first (3, 2), second (-3, 2)\nstep 1: draw ax; arrive m then map m\n",
            "ax = axes x -2..2 y -2..2\nuse pattern matrix_on_space as swap with space ax, first (0, 1), second (1, 0)\nstep 1: draw ax; arrive swap\nstep 2: map swap then highlight swap_col1\n",
        ),
        broken=(
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (3, 1)\nstep 1: draw ax; arrive m then map m\n",
                "pattern matrix_on_space needs the slot second",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with first (3, 1), second (1, 2)\nstep 1: draw ax; arrive m then map m\n",
                "pattern matrix_on_space needs the slot space",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (3, 1), second (1, 2), third (1, 1)\nstep 1: draw ax; arrive m then map m\n",
                "third is not a slot of matrix_on_space; its slots are space, first, second",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first 3, second (1, 2)\nstep 1: draw ax; arrive m then map m\n",
                "the slot first takes a tuple such as (a, b)",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (3, 1), second [1, 2]\nstep 1: draw ax; arrive m then map m\n",
                "the slot second takes a tuple such as (a, b)",
            ),
            (
                'ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space "ax", first (3, 1), second (1, 2)\nstep 1: draw ax; arrive m then map m\n',
                "the slot space takes a name",
            ),
            (
                'ax = axes x -1..4 y -1..4\nf = plot "x" on ax\nuse pattern matrix_on_space as m with space f, first (3, 1), second (1, 2)\nstep 1: draw ax; arrive m then map m\n',
                "on takes a axes; f is of kind plot",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (5, 1), second (1, 2)\nstep 1: draw ax; arrive m then map m\n",
                "m_col1's tip (5, 1) lies outside ax",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (3, 5), second (1, 2)\nstep 1: draw ax; arrive m then map m\n",
                "m_col1's tip (3, 5) lies outside ax",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (3, 1), second (-2, 2)\nstep 1: draw ax; arrive m then map m\n",
                "m_col2's tip (-2, 2) lies outside ax",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (3, 1), second (1, -2)\nstep 1: draw ax; arrive m then map m\n",
                "m_col2's tip (1, -2) lies outside ax",
            ),
            (
                "ax = axes x -1..0.5 y -1..4\nuse pattern matrix_on_space as m with space ax, first (0.5, 1), second (0, 2)\nstep 1: draw ax; arrive m then map m\n",
                "m_i_hat's tip (1, 0) lies outside ax",
            ),
            (
                "ax = axes x -1..4 y -1..0.5\nuse pattern matrix_on_space as m with space ax, first (3, 0.5), second (2, 0)\nstep 1: draw ax; arrive m then map m\n",
                "m_j_hat's tip (0, 1) lies outside ax",
            ),
            (
                "ax = axes x 0.5..4 y 0.5..4\nuse pattern matrix_on_space as m with space ax, first (3, 1), second (1, 2)\nstep 1: draw ax; arrive m then map m\n",
                "m_i_hat's tail (0, 0) lies outside ax",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (0, 0), second (1, 2)\nstep 1: draw ax; arrive m then map m\n",
                "m_col1 has no length; its tip and tail are both (0, 0)",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (3, 1, 0), second (1, 2)\nstep 1: draw ax; arrive m then map m\n",
                "to takes two numbers such as (3, 1)",
            ),
            (
                "use pattern matrix_on_space as m with space ax, first (3, 1), second (1, 2)\nax = axes x -1..4 y -1..4\nstep 1: draw ax; arrive m then map m\n",
                "ax is not declared; declare it before this line",
            ),
            (
                'ax = axes x -1..4 y -1..4\nm_col1 = math "x"\nuse pattern matrix_on_space as m with space ax, first (3, 1), second (1, 2)\nstep 1: draw ax; arrive m then map m\n',
                "m_col1, which use pattern matrix_on_space as m creates, is already a name",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as a_very_long_instance_name_x with space ax, first (3, 1), second (1, 2)\nstep 1: draw ax; arrive a_very_long_instance_name_x\n",
                "is over 32 characters; choose a shorter instance name",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (3, 1), second (1, 2)\nstep 1: draw ax; arrive m then apply m\n",
                "there is no motion apply",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (3, 1), second (1, 2)\nstep 1: draw ax; arrive m then pop m_col1\n",
                "pop applies to point",
            ),
            (
                "ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (3, 1), second (1, 2)\nstep 1: draw ax; arrive m then map m; highlight m_col1; highlight m_col2\n",
                "keep 1 highlighted or accent object at a time",
            ),
        ),
        extends=None,
        applies=(),
    ),
    "contour_plot": Grown(
        role="block",
        examples=(
            'ax = axes x -2..2 y -2..2\nhill = contour_plot "4 - x^2 - y^2" on ax level [3, 2, 1] label "f = {level}" color muted\np = point on ax at "(1, 1)"\neast = vector on ax from (1, 1) to (2, 1) label "u = (1, 0) east"\nnorth = vector on ax from (1, 1) to (1, 2) label "u = (0, 1) north"\nstep 1: draw ax; draw hill\nstep 2: pop p\nstep 3: draw east\nstep 4: draw north',
            'ax = axes x -2..2 y -2..2\nhill = contour_plot "4 - x^2 - y^2" on ax level [2] label "one height"\nstep 1: draw ax; draw hill',
            'ax = axes x -2..2 y -2..2 label "six heights"\nhill = contour_plot "4 - x^2 - y^2" on ax level [3.9, 3, 2, 0, -2, -3.5] color primary\nstep 1: draw ax\nstep 2: draw hill then highlight hill',
            'ax = axes x -2..2 y -2..2 label "a bowl stretched by a"\na = dial 1 range 1..4 by 1\nbowl = contour_plot "x^2 + a*y^2" on ax level [1, 2, 3]\nstep 1: draw ax; draw bowl\nstep 2: turn a to 4',
            'ax = axes x -2..2 y -2..2\nhill = contour_plot "4 - x^2 - y^2" on ax level [3, 2, 1] label "f = {level}"\np = point on ax at "(1, 1)"\ng = vector on ax from (1, 1) to (0.29, 0.29) label "gradient"\nstep 1: draw ax; draw hill\nstep 2: pop p\nstep 3: draw g then highlight g',
        ),
        broken=(
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level []\nstep 1: draw ax; draw c',
                "c lists no levels; list 1 to 6 heights",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [3.5, 3, 2.5, 2, 1, 0, -1]\nstep 1: draw ax; draw c',
                "c lists 7 levels; at most 6",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [5]\nstep 1: draw ax; draw c',
                "c's level 5 never appears on ax, where it runs -4..4",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [-4.5]\nstep 1: draw ax; draw c',
                "c's level -4.5 never appears on ax, where it runs -4..4",
            ),
            (
                'ax = axes x -2..2 y -2..2\na = dial 2 range 1..3 by 1\nc = contour_plot "x^2 + a*y^2" on ax level [9]\nstep 1: draw ax; draw c',
                "c's level 9 never appears on ax, where it runs 0..8, at a = 1",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [2, 1, 2]\nstep 1: draw ax; draw c',
                "c lists level 2 twice",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [(1, 2)]\nstep 1: draw ax; draw c',
                "each level of c is one number",
            ),
            (
                'ax = axes x -2..2 y -2..2\na = dial 2 range 1..3 by 1\nc = contour_plot "4 - x^2 - y^2" on ax level [a, 1]\nstep 1: draw ax; draw c',
                "each level of c is one number",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "(x, y)" on ax level [1]\nstep 1: draw ax; draw c',
                'c\'s value is one number at each (x, y), such as "4 - x^2 - y^2"',
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "x^2 + t^2" on ax level [1]\nstep 1: draw ax; draw c',
                "t is not a number dial, an iterate or a constant; its parameters are x, y",
            ),
            (
                "ax = axes x -2..2 y -2..2\nc = contour_plot on ax level [1]\nstep 1: draw ax; draw c",
                "a contour_plot needs a value after its kind",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" level [1]\nstep 1: draw ax; draw c',
                "contour_plot needs the setting on",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax\nstep 1: draw ax; draw c',
                "contour_plot needs the setting level",
            ),
            (
                'ax = axes x -2..2 y -2..2\nf = plot "x" on ax\nc = contour_plot "4 - x^2 - y^2" on f level [1]\nstep 1: draw ax; draw c',
                "on takes a axes; f is of kind plot",
            ),
            (
                'nl = number_line x -2..2\nc = contour_plot "4 - x^2 - y^2" on nl level [1]\nstep 1: draw nl; draw c',
                "on takes a axes; nl is of kind number_line",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" of ax level [1]\nstep 1: draw ax; draw c',
                "of is not a setting of contour_plot",
            ),
            (
                'ax = axes x -2..2 y -2..2\nbx = axes x 0..1 y 0..1\nc = contour_plot "4 - x^2 - y^2" between (ax, bx) level [1]\nstep 1: draw ax; draw c',
                "between is not a setting of contour_plot",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [1] in stage\nstep 1: draw ax; draw c',
                "in is not a setting of contour_plot",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [1] x -1..1\nstep 1: draw ax; draw c',
                "x is not a setting of contour_plot",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [1] color red\nstep 1: draw ax; draw c',
                "there is no colour role red",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [1]\np = point on c at 1\nstep 1: draw ax; draw c; pop p',
                "on takes a plot or axes; c is of kind contour_plot",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [1]\np = point on ax at "(1, 1)"\nt = tangent of c at p\nstep 1: draw ax; draw c; pop p; draw t',
                "of takes a plot; c is of kind contour_plot",
            ),
            (
                'c = contour_plot "4 - x^2 - y^2" on ax level [1]\nax = axes x -2..2 y -2..2\nstep 1: draw ax; draw c',
                "ax is not declared; declare it before this line",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "x^2 + a*y^2" on ax level [1]\na = dial 2 range 1..3 by 1\nstep 1: draw ax; draw c',
                "a is not a number dial, an iterate or a constant; its parameters are x, y; declare it before this line",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [1]\nstep 1: draw ax; draw rings',
                "rings is not declared; declare it before the steps",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [1]\nstep 1: draw ax; pop c',
                "pop applies to point",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [1]\nstep 1: draw ax; write c',
                "write applies to math, label, prose; c is of kind contour_plot",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [1] label "f = {slope}"\nstep 1: draw ax; draw c',
                "the label of c shows {slope}; in braces write level or a free dial's name",
            ),
            (
                'ax = axes x -2..2 y -2..2\nc = contour_plot "4 - x^2 - y^2" on ax level [1]\nh = label "{level}" on c\nstep 1: draw ax; draw c then write h',
                "the label of c shows {level}; in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "curve_marker": Grown(
        role="pattern",
        examples=(
            'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, fn "x^2", slider t, caption "x = {x}, f(x) = {y}"\nstep 1: draw ax\nstep 2: arrive c\nstep 3: sweep c over clause\n',
            'ax = axes x 0..2 y 0..4\nt = dial 0.9 range 0.9..1.1 by 0.1\nuse pattern curve_marker as c with space ax, fn "x^2", slider t, caption "x = {x}, y = {y}"\nstep 1: draw ax; arrive c then sweep c\n',
            'ax = axes x -3..3 y -1..1\nt = dial -3 range -3..3 by 1 live\nuse pattern curve_marker as c with space ax, fn "sin(x)", slider t, caption "sin {x} = {y}"\nstep 1: draw ax; arrive c\nstep 2: sweep c over clause\n',
            'ax = axes x 0..4 y 0..2\nh = dial 1 range 0.5..4 live\nuse pattern curve_marker as root with space ax, fn "sqrt(x)", slider h, caption "root of {h} is {y}"\nstep 1: draw ax; arrive root\nstep 2: turn h to 4 over clause\n',
        ),
        broken=(
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\ng = plot "x" on ax\nuse pattern curve_marker as c with space g, fn "x^2", slider t, caption "x = {x}"\nstep 1: draw ax; draw g; arrive c\n',
                "on takes a axes; g is of kind plot",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\ng = plot "x" on ax\nuse pattern curve_marker as c with space ax, fn "x^2", slider g, caption "x = {x}"\nstep 1: draw ax; draw g; arrive c\n',
                "g is not a number dial",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\norder = dial [a, b]\nuse pattern curve_marker as c with space ax, fn "x^2", slider order, caption "x = {x}"\nstep 1: draw ax; arrive c\n',
                "order is not a number dial",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, fn "x^2", caption "x = {x}"\nstep 1: draw ax; arrive c then sweep c\n',
                "pattern curve_marker needs the slot slider",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with fn "x^2", slider t, caption "x = {x}"\nstep 1: draw ax; arrive c then sweep c\n',
                "pattern curve_marker needs the slot space",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, slider t, caption "x = {x}"\nstep 1: draw ax; arrive c then sweep c\n',
                "pattern curve_marker needs the slot fn",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, fn "x^2", slider t\nstep 1: draw ax; arrive c then sweep c\n',
                "pattern curve_marker needs the slot caption",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, fn "x^2", slider t, caption "x = {x}", color warning\nstep 1: draw ax; arrive c then sweep c\n',
                "color is not a slot of curve_marker; its slots are space, fn, slider, caption",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, fn x, slider t, caption "x = {x}"\nstep 1: draw ax; arrive c then sweep c\n',
                'the slot fn takes an expression in double quotes, such as "2*x"',
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, fn "x^2", slider 0.5, caption "x = {x}"\nstep 1: draw ax; arrive c then sweep c\n',
                "the slot slider takes a name",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, fn "x^2", slider t, caption x\nstep 1: draw ax; arrive c then sweep c\n',
                "the slot caption takes text in double quotes",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space "ax", fn "x^2", slider t, caption "x = {x}"\nstep 1: draw ax; arrive c then sweep c\n',
                "the slot space takes a name",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, fn "x^2", slider t, caption "slope {slope}"\nstep 1: draw ax; arrive c then sweep c\n',
                "the label of c_dot shows {slope}; in braces write x, y or a free dial's name",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, fn "y^2", slider t, caption "x = {x}"\nstep 1: draw ax; arrive c then sweep c\n',
                "y is not a number dial, an iterate or a constant; its parameters are x",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, fn "x^2", slider t, caption "x = {x}"\nstep 1: draw ax; arrive c\nstep 2: turn t to 3\n',
                "t runs -1.5 to 1.5; 3.0 is outside it",
            ),
            (
                'use pattern curve_marker as c with space ax, fn "x^2", slider t, caption "x = {x}"\nax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nstep 1: draw ax; arrive c then sweep c\n',
                "ax is not declared; declare it before this line",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nc_dot = math "x"\nuse pattern curve_marker as c with space ax, fn "x^2", slider t, caption "x = {x}"\nstep 1: draw ax; arrive c then sweep c\n',
                "c_dot, which use pattern curve_marker as c creates, is already a name",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as a_very_long_instance_name_x with space ax, fn "x^2", slider t, caption "x = {x}"\nstep 1: draw ax; arrive a_very_long_instance_name_x\n',
                "is over 32 characters; choose a shorter instance name",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, fn "x^2", slider t, caption "x = {x}"\nstep 1: draw ax; arrive c then slide c\n',
                "there is no motion slide",
            ),
            (
                'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, fn "x^2", slider t, caption "x = {x}"\nstep 1: draw ax; arrive c then pop c_curve\n',
                "pop applies to point",
            ),
        ),
        extends=None,
        applies=(),
    ),
    "pictogram": Grown(
        role="block",
        examples=(
            'crowd = pictogram items [(sick, 10), (healthy, 990)] icon person by 10 label "1000 people"\nshare = math "0.01 \\times 1000 = 10" below crowd\nstep 1: draw crowd\nstep 2: highlight crowd then write share',
            'k = dial 0 range 0..6 by 1\njar = pictogram items [(coins, k)] icon coin by 1 label "coins saved"\nstep 1: draw jar\nstep 2: walk k',
            'board side\ntown = pictogram items [(foot, 20000), (bike, 10000), (bus, 30000), (car, 40000)] icon person by 1000 label "100000 commuters" in side align left\nnote = prose "most trips to work are by car" in stage\nstep 1: draw town\nstep 2: write note',
            'node = pictogram items [(ham, 6), (spam, 4)] icon dot label "one node, 10 emails"\ngini = math "1 - 0.6^2 - 0.4^2 = 0.48" beside node\nstep 1: draw node\nstep 2: write gini',
            'k = dial 0 range 0..4 by 1\nbasket = pictogram items [(kept, "12 - k"), (given, k)] icon apple label "12 apples"\nstep 1: draw basket\nstep 2: walk k then highlight basket',
            'sent = dial 5 range 5..8 by 1\nlink = pictogram items [(queued, 5), (lost, "sent - 5")] icon square label "capacity 5 packets"\nstep 1: draw link\nstep 2: turn sent to 8',
            'crowd = pictogram items [(sick, 10), (healthy, 990)] icon person by 10\nfew = callout "1 in 100" on crowd at sick side above\nstep 1: draw crowd\nstep 2: draw few',
        ),
        broken=(
            ("crowd = pictogram items [] icon person\nstep 1: draw crowd", "holds no groups"),
            (
                "crowd = pictogram items [(a, 1), (b, 1), (c, 1), (d, 1), (e2, 1)] icon dot\nstep 1: draw crowd",
                "holds 5 groups; at most 4",
            ),
            (
                "crowd = pictogram items [10, 990] icon person\nstep 1: draw crowd",
                "pairs of a name and a count",
            ),
            (
                "crowd = pictogram items [(sick, 10), (sick, 990)] icon person by 10\nstep 1: draw crowd",
                "names two groups sick",
            ),
            (
                "crowd = pictogram items [(sick, -1)] icon person\nstep 1: draw crowd",
                "a count is never below 0",
            ),
            (
                "crowd = pictogram items [(sick, 2.5)] icon person\nstep 1: draw crowd",
                "a count is a whole number",
            ),
            (
                "crowd = pictogram items [(sick, 15), (healthy, 990)] icon person by 10\nstep 1: draw crowd",
                "not a whole number of icons at by 10",
            ),
            (
                "crowd = pictogram items [(sick, 20), (healthy, 990)] icon person by 10\nstep 1: draw crowd",
                "shows 101 icons; at most 100",
            ),
            (
                "crowd = pictogram items [(sick, 101)] icon person\nstep 1: draw crowd",
                "shows 101 icons; at most 100",
            ),
            (
                "k = dial 0 range 0..60 by 1\ncrowd = pictogram items [(sick, k), (healthy, 50)] icon person\nstep 1: draw crowd\nstep 2: walk k",
                "at k = 60",
            ),
            (
                'k = dial 0 range 0..12 by 1\nbasket = pictogram items [(kept, "10 - k"), (given, k)] icon apple\nstep 1: draw basket\nstep 2: walk k',
                "at k = 12; a count is never below 0",
            ),
            (
                "k = dial 0 range 0..2.5 by 0.5\njar = pictogram items [(coins, k)] icon coin\nstep 1: draw jar\nstep 2: walk k",
                "at k = 2.5; a count is a whole number",
            ),
            (
                "jar = pictogram items [(coins, n)] icon coin\nstep 1: draw jar",
                "n is not a number dial, an iterate or a constant",
            ),
            (
                "jar = pictogram items [(coins, k)] icon coin\nk = dial 0 range 0..6 by 1\nstep 1: draw jar\nstep 2: walk k",
                "k is not a number dial, an iterate or a constant; declare it before this line",
            ),
            (
                "nl = number_line x 0..10\njar = pictogram items [(coins, nl)] icon coin\nstep 1: draw nl; draw jar",
                "nl is not a number dial",
            ),
            (
                "crowd = pictogram items [(sick, 10)] icon cat\nstep 1: draw crowd",
                "there is no icon cat; the icons are dot, square, person, coin, apple",
            ),
            ("crowd = pictogram items [(sick, 10)] icon 3\nstep 1: draw crowd", "icon takes text"),
            (
                "crowd = pictogram items [(sick, 10)] icon person by 0\nstep 1: draw crowd",
                "by is a whole number from 1 to 1000",
            ),
            (
                "crowd = pictogram items [(sick, 1001)] icon person by 1001\nstep 1: draw crowd",
                "by is a whole number from 1 to 1000",
            ),
            (
                "crowd = pictogram items [(sick, 10)] icon person by 2.5\nstep 1: draw crowd",
                "by is a whole number from 1 to 1000",
            ),
            (
                "k = dial 2 range 1..5 by 1\ncrowd = pictogram items [(sick, 10)] icon person by k\nstep 1: draw crowd",
                "by takes a number",
            ),
            (
                "crowd = pictogram icon person by 10\nstep 1: draw crowd",
                "pictogram needs the setting items",
            ),
            (
                "ax = axes x 0..10 y 0..10\ncrowd = pictogram items [(sick, 10)] icon person on ax\nstep 1: draw ax; draw crowd",
                "on is not a setting of pictogram",
            ),
            (
                "nl = number_line x 0..10\ncrowd = pictogram items [(sick, 10)] icon person of nl\nstep 1: draw nl; draw crowd",
                "of is not a setting of pictogram",
            ),
            (
                "crowd = pictogram items [(sick, 10)] icon person at 3\nstep 1: draw crowd",
                "at is not a setting of pictogram",
            ),
            (
                "crowd = pictogram items [(sick, 10)] icon person\np = point on crowd at 3\nstep 1: draw crowd; pop p",
                "crowd is of kind pictogram",
            ),
            (
                "crowd = pictogram items [(sick, 10)] icon person\nstep 1: draw crowd; pop crowd",
                "pop applies to point",
            ),
            (
                "crowd = pictogram items [(sick, 10)] icon person\nstep 1: draw crowd then write crowd",
                "write applies to math, label, prose; crowd is of kind pictogram",
            ),
            (
                'crowd = pictogram items [(sick, 10)] icon person below share\nshare = math "0.01 \\times 1000 = 10"\nstep 1: draw crowd',
                "share is not declared; declare it before this line",
            ),
            (
                "crowd = pictogram items [(sick, 10)] icon person\nstep 1: draw sample",
                "sample is not declared; declare it before the steps",
            ),
            (
                'crowd = pictogram items [(sick, 10)] icon person label "{sick} sick"\nstep 1: draw crowd',
                "in braces write a free dial's name",
            ),
            (
                'crowd = pictogram items [(sick, 10), (healthy, 990)] icon person by 10\nfew = callout "1 in 100" on crowd at ill\nstep 1: draw crowd\nstep 2: draw few',
                "crowd has no group ill; its groups are sick, healthy",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "box": Grown(
        role="block",
        examples=(
            'board side\ng = graph nodes [s, a, b, t] edges [(s, a), (s, b), (a, b), (a, t), (b, t)] in stage\ns_side = box of [g] at [s, a] label "S side" color accent\nt_side = box of [g] at [b, t] label "T side" color warning\ncut = math "10 + 10 + 10 = 30" in side\nstep 1: draw g\nstep 2: draw s_side\nstep 3: draw t_side\nstep 4: write cut\n',
            'board full\nnewton = math "F = m a"\nlaw = box of [newton] label "Newton"\nstep 1: write newton\nstep 2: draw law then pulse law\n',
            'board full\nm1 = math "F = m a"\nm2 = math "F = -k x" below m1\nm3 = math "m a = -k x" below m2\nm4 = math "a = -\\frac{k}{m} x" below m3\nmotion = box of [m1, m2, m3, m4] label "equation of motion" color highlight\nstep 1: write m1\nstep 2: write m2\nstep 3: write m3\nstep 4: write m4\nstep 5: draw motion then highlight motion\n',
            'board side\nnewton = math "F = m a" in side\nspring = math "F = -k x" below newton\nsame = box of [newton, spring] label "one force" color accent\nstep 1: write newton\nstep 2: write spring\nstep 3: draw same\n',
            'board full\nseats = array items [12, 13, 14, 15, 16, 17, 18, 19] label "row F seats"\nyours = box of [seats] at ["2"] label "your seat"\nstep 1: draw seats\nstep 2: draw yours then pulse yours\n',
            'board full\ncars = array items [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] label "train carriages"\nplatform = box of [cars] at ["0", "1", "2", "3", "4", "5", "6", "7"] label "short platform fits 8" color warning\nstep 1: draw cars\nstep 2: draw platform\n',
            'board full\ntrip = pipeline nodes [pack, drive, security, gate, fly] label "a trip abroad"\nterminal = box of [trip] at [security, gate] label "inside the terminal"\nstep 1: draw trip\nstep 2: draw terminal then visit trip, security\n',
            'board full\nsold = bars items [(mon, 3), (tue, 5), (wed, 4), (thu, 8), (fri, 9)] range 0..10 label "umbrellas sold"\nrainy = box of [sold] at [thu, fri] label "rainy days" color muted\nstep 1: draw sold\nstep 2: draw rainy then highlight rainy\n',
            'board full\ncart = array items [4, 2, 7] label "prices"\ntotal = math "4 + 2 + 7 = 13" below cart\nbill = box of [cart, total] label "one receipt" color primary\nstep 1: draw cart\nstep 2: write total\nstep 3: draw bill\n',
            'board full\ng = graph nodes [s, a, b, t] edges [(s, a), (s, b), (a, b), (a, t), (b, t)] label "flow 20"\nalone = box of [g] at [s] label "S side" color accent\nrest = box of [g] at [a, b, t] label "T side" color warning\nstep 1: draw g\nstep 2: draw alone; draw rest then visit g, s\n',
        ),
        broken=(
            (
                'board full\nsame = box of [newton] label "Newton"\nnewton = math "F = m a"\nstep 1: write newton; draw same\n',
                "newton is not declared; declare it before this line",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\nsame = box of [] label "one force"\nstep 1: write newton\nstep 2: draw same\n',
                "of holds 0 items; a box surrounds 1 to 4 objects",
            ),
            (
                'board full\nm1 = math "F = m a"\nm2 = math "F = -k x" below m1\nm3 = math "m a = -k x" below m2\nm4 = math "a = -\\frac{k}{m} x" below m3\nm5 = math "a = -4 x" below m4\nmotion = box of [m1, m2, m3, m4, m5]\nstep 1: write m1\nstep 2: write m2\nstep 3: write m3\nstep 4: write m4\nstep 5: write m5; draw motion\n',
                "of holds 5 items; a box surrounds at most 4 objects",
            ),
            (
                'board full\nseats = array items [12, 13, 14, 15, 16, 17, 18, 19] label "row F seats"\nyours = box of [seats] at [] label "your seat"\nstep 1: draw seats; draw yours\n',
                "at holds 0 items; a box surrounds 1 to 8 parts",
            ),
            (
                'board full\ncars = array items [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] label "train carriages"\nplatform = box of [cars] at ["0", "1", "2", "3", "4", "5", "6", "7", "8"]\nstep 1: draw cars; draw platform\n',
                "at holds 9 items; a box surrounds at most 8 parts",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\nsame = box of newton label "one force"\nstep 1: write newton\nstep 2: draw same\n',
                "of takes a list such as [a, b]",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\nsame = box of [newton, newton]\nstep 1: write newton\nstep 2: draw same\n',
                "of names newton twice; name each object once",
            ),
            (
                'board full\nax = axes x 0..4 y 0..9\nf = plot "x^2" on ax\np = point on f at 2\nmark = box of [p]\nstep 1: draw ax; draw f\nstep 2: pop p; draw mark\n',
                "p is of kind point",
            ),
            (
                "board full\nlr = dial 0.3 range 0.05..0.9 by 0.05\nmark = box of [lr]\nstep 1: draw mark\n",
                "lr is of kind dial",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\ncap = label "Newton" on newton\nsame = box of [cap]\nstep 1: write newton; write cap\nstep 2: draw same\n',
                "cap is of kind label",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\ninner = box of [newton]\nouter = box of [inner, spring]\nstep 1: write newton; draw inner\nstep 2: write spring; draw outer\n',
                "inner is of kind box",
            ),
            (
                'board side\nnewton = math "F = m a" in side\nspring = math "F = -k x" in stage\nsame = box of [newton, spring] label "one force"\nstep 1: write newton\nstep 2: write spring\nstep 3: draw same\n',
                "a box surrounds objects of one region; newton sits in side and spring in stage",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\nsame = box of [newton, spring] at [m]\nstep 1: write newton\nstep 2: write spring; draw same\n',
                "at names parts of one object; of holds newton, spring",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\nsame = box of [newton] at [m]\nstep 1: write newton; draw same\n',
                "newton is of kind math, so leave at out",
            ),
            (
                'board full\nq = queue items [ann, bo, cy] label "checkout line"\nfront = box of [q] at [ann]\nstep 1: draw q; draw front\n',
                "q is of kind queue, so leave at out",
            ),
            (
                'board full\nnl = number_line x 0..10 label "km walked"\nfar = box of [nl] at ["5"]\nstep 1: draw nl; draw far\n',
                "nl is of kind number_line, so leave at out",
            ),
            (
                "board full\ng = graph nodes [s, a, b, t] edges [(s, a), (s, b), (a, b), (a, t), (b, t)]\nside_s = box of [g] at [s, d]\nstep 1: draw g; draw side_s\n",
                "at names d; g has the nodes s, a, b, t",
            ),
            (
                "board full\ntrip = pipeline nodes [pack, drive, security, gate, fly]\nterminal = box of [trip] at [security, lounge]\nstep 1: draw trip; draw terminal\n",
                "at names lounge; trip has the stages pack, drive, security, gate, fly",
            ),
            (
                "board full\nsold = bars items [(mon, 3), (tue, 5), (wed, 4), (thu, 8), (fri, 9)] range 0..10\nrainy = box of [sold] at [thu, sat]\nstep 1: draw sold; draw rainy\n",
                "at names sat; sold has the bars mon, tue, wed, thu, fri",
            ),
            (
                'board full\nseats = array items [12, 13, 14, 15, 16, 17, 18, 19] label "row F seats"\nyours = box of [seats] at ["8"]\nstep 1: draw seats; draw yours\n',
                "at names 8; seats has the cells 0 to 7, counted from 0",
            ),
            (
                'board full\nseats = array items [12, 13, 14, 15, 16, 17, 18, 19] label "row F seats"\nyours = box of [seats] at ["-1"]\nstep 1: draw seats; draw yours\n',
                "at names -1; seats has the cells 0 to 7, counted from 0",
            ),
            (
                'board full\nseats = array items [12, 13, 14, 15, 16, 17, 18, 19] label "row F seats"\nyours = box of [seats] at [2]\nstep 1: draw seats; draw yours\n',
                'at holds names or cells in quotes, such as [s, a] or ["2", "3"]',
            ),
            (
                'board full\nseats = array items [12, 13, 14, 15, 16, 17, 18, 19] label "row F seats"\npair = box of [seats] at ["2", "4"]\nstep 1: draw seats; draw pair\n',
                "at names 2 and 4 of seats but not 3; a box surrounds neighbours, so name 3 too or use two boxes",
            ),
            (
                "board full\ntrip = pipeline nodes [pack, drive, security, gate, fly]\nends = box of [trip] at [pack, fly]\nstep 1: draw trip; draw ends\n",
                "at names pack and fly of trip but not drive, security, gate; a box surrounds neighbours",
            ),
            (
                "board full\ng = graph nodes [s, a, b, t] edges [(s, a), (s, b), (a, b), (a, t), (b, t)]\nside_s = box of [g] at [s, s]\nstep 1: draw g; draw side_s\n",
                "at names s twice; name each part once",
            ),
            (
                "board full\ng = graph nodes [s, a, b, t] edges [(s, a), (s, b), (a, b), (a, t), (b, t)]\nside_s = box of [g[s], g[a]]\nstep 1: draw g; draw side_s\n",
                "of takes names; name the parts with at, as in of [g] at [s, a]",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\nsame = box of [newton, spring] color red\nstep 1: write newton\nstep 2: write spring; draw same\n',
                "there is no colour role red",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\nsame = box label "one force"\nstep 1: write newton\nstep 2: write spring; draw same\n',
                "box needs the setting of",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\nsame = box "one force" of [newton, spring]\nstep 1: write newton\nstep 2: write spring; draw same\n',
                "a box takes no value before its settings",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\nsame = box of [newton, spring] in stage\nstep 1: write newton\nstep 2: write spring; draw same\n',
                "in is not a setting of box; its settings are of, at, label, color",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\nsame = box of [newton, spring] live\nstep 1: write newton\nstep 2: write spring; draw same\n',
                "live marks a dial the tutor may turn; a box is never live",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\nsame = box of [newton, spring]\nstep 1: write newton\nstep 2: write spring; write same\n',
                "same is of kind box",
            ),
            (
                'board full\nnewton = math "F = m a"\nspring = math "F = -k x" below newton\nsame = box of [newton, spring] label "see forceSum here"\nstep 1: write newton\nstep 2: write spring; draw same\n',
                "reads like a source name or path",
            ),
        ),
        extends=None,
        applies=("draw", "highlight", "pulse"),
    ),
    "body": Grown(
        role="block",
        examples=(
            'track = number_line x -0.3..0.3 label "position in metres"\ns = dial 0 range 0..0.3 by 0.1\nm = body block on track at s label "x = {x} m"\nstep 1: draw track\nstep 2: pop m\nstep 3: ghost m then walk s over clause',
            'nl = number_line x 0..10\nb = body ball on nl at 0 label "x = {x}"\nstep 1: draw nl\nstep 2: pop b',
            'nl = number_line x 0..10\nb = body block on nl at 10 label "x = {x}" color warning\nstep 1: draw nl\nstep 2: pop b then highlight b',
            "nl = number_line x 0..10\nk = dial 2 range 2..8 by 2\nb = body block on nl at k\nstep 1: draw nl then pop b\nstep 2: walk k",
            'ax = axes x 0..10 y 0..5\nramp = plot "x/2" on ax\nb = body block on ramp at 0\nstep 1: draw ax; draw ramp\nstep 2: pop b',
            'ax = axes x 0..10 y 0..5\nramp = plot "x/2" on ax\nb = body ball on ramp at 10 label "height {y}"\nstep 1: draw ax; draw ramp\nstep 2: pop b',
            'ax = axes x 0..10 y 0..5\nb = body ball on ax at "(0, 0)" label "({x}, {y})"\nstep 1: draw ax\nstep 2: pop b',
            'ax = axes x 0..10 y 0..5\nb = body on ax at "(10, 5)" label "({x}, {y})"\nstep 1: draw ax\nstep 2: pop b',
            'ax = axes x 0..2 y 0..1.2 label "a 30 degree ramp"\nramp = plot "tan(pi/6)*(2 - x)" on ax\nd = dial 0.4 range 0.4..1.6 by 0.4\nm = body block on ramp at d label "1 kg"\nstep 1: draw ax; draw ramp\nstep 2: pop m\nstep 3: walk d over clause',
            'ax = axes x 0..1 y 0..1 label "height above the datum"\nbob = body ball on ax at "(0.5, 0.5)" label "h = {y} m"\nstep 1: draw ax\nstep 2: pop bob',
        ),
        broken=(
            (
                "nl = number_line x 0..10\nb = body block on nl at 10.5\nstep 1: draw nl then pop b",
                "b's at puts it outside nl",
            ),
            (
                "nl = number_line x 0..10\nb = body block on nl at -0.5\nstep 1: draw nl then pop b",
                "b's at puts it outside nl",
            ),
            (
                "nl = number_line x 0..10\nk = dial 2 range 0..12 by 2\nb = body block on nl at k\nstep 1: draw nl then pop b\nstep 2: walk k",
                "b's at puts it outside nl",
            ),
            (
                'ax = axes x 0..10 y 0..5\nramp = plot "x/2" on ax\nb = body block on ramp at 10.5\nstep 1: draw ax; draw ramp\nstep 2: pop b',
                "b's at puts it outside ax",
            ),
            (
                'ax = axes x 0..10 y 0..5\nramp = plot "x/2" on ax\nb = body block on ramp at -0.5\nstep 1: draw ax; draw ramp\nstep 2: pop b',
                "b's at puts it outside ax",
            ),
            (
                'ax = axes x 0..10 y 0..5\nb = body ball on ax at "(10.5, 1)"\nstep 1: draw ax then pop b',
                "b's at puts it outside ax",
            ),
            (
                'ax = axes x 0..10 y 0..5\nb = body ball on ax at "(-0.5, 1)"\nstep 1: draw ax then pop b',
                "b's at puts it outside ax",
            ),
            (
                'ax = axes x 0..10 y 0..5\nb = body ball on ax at "(1, 5.5)"\nstep 1: draw ax then pop b',
                "b's at puts it outside ax",
            ),
            (
                'ax = axes x 0..10 y 0..5\nb = body ball on ax at "(1, -0.5)"\nstep 1: draw ax then pop b',
                "b's at puts it outside ax",
            ),
            (
                "nl = number_line x 0..10\nk = dial 1 range 0..2\nb = body block on k at 1\nstep 1: draw nl",
                "on takes a number_line or plot or axes; k is of kind dial",
            ),
            (
                'nl = number_line x 0..10\nm = math "F = -k x"\nb = body block on m at 1\nstep 1: draw nl',
                "on takes a number_line or plot or axes; m is of kind math",
            ),
            (
                "nl = number_line x 0..10\nb = body block at 1\nstep 1: draw nl",
                "body needs the setting on",
            ),
            (
                "ax = axes x 0..10 y 0..5\nb = body ball on ax at 1.5\nstep 1: draw ax then pop b",
                "at takes a pair",
            ),
            (
                'nl = number_line x 0..10\nb = body block on nl at "(1, 2)"\nstep 1: draw nl then pop b',
                "at takes one x",
            ),
            (
                'ax = axes x 0..10 y 0..5\nramp = plot "x/2" on ax\nb = body block on ramp at "(1, 0.5)"\nstep 1: draw ax; draw ramp\nstep 2: pop b',
                "at takes one x",
            ),
            (
                "nl = number_line x 0..10\nb = body cube on nl at 1\nstep 1: draw nl then pop b",
                "a body is a block or a ball",
            ),
            (
                "b = body block on nl at 1\nnl = number_line x 0..10\nstep 1: draw nl",
                "nl is not declared; declare it before this line",
            ),
            (
                "nl = number_line x 0..10\nb = body block on nl at k\nk = dial 1 range 0..4\nstep 1: draw nl",
                "k is not a number dial, an iterate or a constant; declare it before this line",
            ),
            (
                "nl = number_line x 0..10\nb = body block on nl at 1\nstep 1: pop q",
                "q is not declared; declare it before the steps",
            ),
            (
                'ax = axes x 0..10 y 0..5\nb = body ball on ax at "(1, 2)" label "slope {slope}"\nstep 1: draw ax then pop b',
                "the label of b shows {slope}; in braces write x, y or a free dial's name",
            ),
            (
                'nl = number_line x 0..10\nb = body block on nl at 1 label "height {y}"\nstep 1: draw nl then pop b',
                "the label of b shows {y}; in braces write x or a free dial's name",
            ),
            (
                "nl = number_line x 0..10\nb = body block on nl at 1\nstep 1: draw nl then walk b",
                "walk applies to dial; b is of kind body",
            ),
            (
                'ax = axes x 0..10 y 0..5\nramp = plot "x/2" on ax\nb = body block on ramp at 2\nt = tangent of ramp at b\nstep 1: draw ax; draw ramp then draw t',
                "at takes a point; b is of kind body",
            ),
        ),
        extends=None,
        applies=("pop", "highlight", "ghost"),
    ),
    "gauge": Grown(
        role="block",
        examples=(
            'timeout = dial 150 range 0..150\nclock = gauge reads timeout range 0..150 label "timeout {timeout} ms"\nstep 1: draw clock\nstep 2: turn timeout to 90 over clause\nstep 3: turn timeout to 0 over clause then highlight clock',
            'tyre = gauge reads 0 range 0..60 label "tyre pressure psi"\nstep 1: draw tyre',
            'engine = gauge reads 7000 range 0..7000 label "engine rpm"\nstep 1: draw engine then highlight engine',
            'board side\nchill = dial -5 range -20..40 live\nmeter = gauge reads chill range -30..50 label "outdoors {chill} C" in side align left\nnote = label "water freezes below 0" on meter\nstep 1: draw meter\nstep 2: write note\nstep 3: turn chill to 25 over clause',
            'gear = dial 1 range 1..6 by 1\nshift = gauge reads gear range 1..6 label "gear {gear}"\nstep 1: draw shift\nstep 2: walk gear over clause',
            'heat = dial 1 range 0.2..2 live\nknob = gauge reads heat range 0..2 label "temperature {heat}"\nstep 1: draw knob\nstep 2: turn heat to 0.2 over clause then highlight knob',
            'fuel = dial 0.75 range 0..1\noil = dial 40 range 10..80\ntank = gauge reads fuel range 0..1 label "fuel"\npress = gauge reads oil range 0..100 label "oil psi" beside tank\ns = math "\\frac{1}{4} \\text{ of a tank}" below tank\nstep 1: draw tank\nstep 2: draw press then turn fuel to 0.25\nstep 3: write s',
        ),
        broken=(
            (
                "timeout = dial 150 range 0..150\nclock = gauge reads timeout range 150..150\nstep 1: draw clock",
                "clock's range needs its low below its high",
            ),
            (
                "timeout = dial 150 range 0..150\nclock = gauge reads timeout range 150..0\nstep 1: draw clock",
                "clock's range needs its low below its high",
            ),
            (
                "timeout = dial 150 range 0..300\nclock = gauge reads timeout range 0..150\nstep 1: draw clock",
                "clock reads timeout, which runs 0..300, past its range 0..150",
            ),
            (
                "timeout = dial 150 range -10..150\nclock = gauge reads timeout range 0..150\nstep 1: draw clock",
                "clock reads timeout, which runs -10..150, past its range 0..150",
            ),
            (
                "clock = gauge reads 200 range 0..150\nstep 1: draw clock",
                "clock reads 200, outside its range 0..150",
            ),
            (
                "clock = gauge reads -1 range 0..150\nstep 1: draw clock",
                "clock reads -1, outside its range 0..150",
            ),
            (
                "timeout = dial 150 range 0..150\nclock = gauge range 0..150\nstep 1: draw clock",
                "gauge needs the setting reads",
            ),
            (
                "timeout = dial 150 range 0..150\nclock = gauge reads timeout\nstep 1: draw clock",
                "gauge needs the setting range",
            ),
            (
                "timeout = dial 150 range 0..150\nclock = gauge reads timeout range 150\nstep 1: draw clock",
                "range takes a range such as 0..1",
            ),
            (
                'timeout = dial 150 range 0..150\nclock = gauge reads "timeout / 2" range 0..150\nstep 1: draw clock',
                "reads takes a number",
            ),
            (
                "timeout = dial 150 range 0..150\nclock = gauge reads [timeout] range 0..150\nstep 1: draw clock",
                "reads takes a number",
            ),
            (
                "v = dial (1, 2) range 0..5\nclock = gauge reads v range 0..150\nstep 1: draw clock",
                "reads takes a number or a number dial; v is of kind dial",
            ),
            (
                "order = dial [a, b]\nclock = gauge reads order range 0..150\nstep 1: draw clock",
                "reads takes a number or a number dial; order is of kind dial",
            ),
            (
                "ax = axes x 0..150 y 0..1\nclock = gauge reads ax range 0..150\nstep 1: draw ax; draw clock",
                "reads takes a number or a number dial; ax is of kind axes",
            ),
            (
                "clock = gauge reads timeout range 0..150\ntimeout = dial 150 range 0..150\nstep 1: draw clock",
                "timeout is not declared; declare it before this line",
            ),
            (
                "timeout = dial 150 range 0..150\nclock = gauge reads timeout range 0..150\nstep 1: draw dial_face",
                "dial_face is not declared; declare it before the steps",
            ),
            (
                "timeout = dial 150 range 0..150\nclock = gauge reads timeout range 0..150 by 10\nstep 1: draw clock",
                "by is not a setting of gauge",
            ),
            (
                "ax = axes x 0..150 y 0..1\ntimeout = dial 150 range 0..150\nclock = gauge reads timeout range 0..150 on ax\nstep 1: draw ax; draw clock",
                "on is not a setting of gauge",
            ),
            (
                "nl = number_line x 0..150\ntimeout = dial 150 range 0..150\nclock = gauge reads timeout range 0..150 of nl\nstep 1: draw nl; draw clock",
                "of is not a setting of gauge",
            ),
            (
                "timeout = dial 150 range 0..150\nclock = gauge reads timeout range 0..150\nstep 1: draw clock then turn clock to 0",
                "turn applies to dial; clock is of kind gauge",
            ),
            (
                "timeout = dial 150 range 0..150\nclock = gauge reads timeout range 0..150\nstep 1: draw clock then walk clock",
                "walk applies to dial; clock is of kind gauge",
            ),
            (
                "timeout = dial 150 range 0..150\nclock = gauge reads timeout range 0..150\nstep 1: draw clock; pulse clock",
                "pulse applies to point, label, math, prose, callout",
            ),
            (
                "timeout = dial 150 range 0..150\nclock = gauge reads timeout range 0..150\nstep 1: draw clock then write clock",
                "write applies to math, label, prose; clock is of kind gauge",
            ),
            (
                "timeout = dial 150 range 0..150\nclock = gauge reads timeout range 0..150\np = point on clock at 90\nstep 1: draw clock; pop p",
                "clock is of kind gauge",
            ),
            (
                'timeout = dial 150 range 0..150\nclock = gauge reads timeout range 0..150 label "{left} ms"\nstep 1: draw clock',
                "in braces write a free dial's name",
            ),
            (
                "timeout = dial 150 range 0..150\nclock = gauge reads timeout range 0..150 below face\nstep 1: draw clock",
                "face is not declared; declare it before this line",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "vector_field": Grown(
        role="block",
        examples=(
            'ax = axes x -2..2 y -2..2 label "distance in cm"\nq = point on ax at "(0, 0)" label "+q"\nef = vector_field "(x/(x^2 + y^2)^1.5, y/(x^2 + y^2)^1.5)" on ax by 1 label "E"\nstep 1: draw ax; pop q\nstep 2: draw ef then highlight ef',
            'ax = axes x 0..12 y 0..12 label "a river, in metres"\nstream = vector_field "(1 - (y - 6)^2/36, 0)" on ax by 1 label "current"\nstep 1: draw ax; draw stream',
            'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 1)" on ax by 4 label "one arrow"\nstep 1: draw ax; draw w',
            'ax = axes x 0..4 y 0..4 label "a steady east wind"\nwind = vector_field "(1, 0)" on ax by 1 color accent\nstep 1: draw ax; draw wind then highlight wind',
            'ax = axes x 0..5 y 0..5 label "water from a spring"\nsrc = vector_field "(x - 2.5, y - 2.5)" on ax by 1 label "outflow"\nstep 1: draw ax; draw src',
            'ax = axes x -2..2 y -2..2 label "stirred tea"\nk = dial 1 range 0.5..2\nswirl = vector_field "(-k*y, k*x)" on ax by 1\nstep 1: draw ax; draw swirl\nstep 2: turn k to 2',
            'ax = axes x 0..4 y 0..3\nslope = vector_field "(1, 0.5*x)" on ax by 1.25 color muted\nstep 1: draw ax; draw slope',
        ),
        broken=(
            (
                'ax = axes x 0..13 y 0..12\nw = vector_field "(1, 0)" on ax by 1\nstep 1: draw ax; draw w',
                "w's grid puts 13 arrows across ax's x range 0..13; at most 12 a side",
            ),
            (
                'ax = axes x 0..12 y 0..12\nw = vector_field "(1, 0)" on ax by 0.9\nstep 1: draw ax; draw w',
                "w's grid puts 13 arrows across ax's x range 0..12; at most 12 a side",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 0)" on ax by 4.5\nstep 1: draw ax; draw w',
                "w's by 4.5 is longer than ax's x range 0..4, so no arrow fits",
            ),
            (
                'ax = axes x 0..6 y 0..4\nw = vector_field "(1, 0)" on ax by 5\nstep 1: draw ax; draw w',
                "w's by 5 is longer than ax's y range 0..4, so no arrow fits",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 0)" on ax by 0\nstep 1: draw ax; draw w',
                "w's by 0 needs to be above 0",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 0)" on ax by -1\nstep 1: draw ax; draw w',
                "w's by -1 needs to be above 0",
            ),
            (
                'ax = axes x 0..4 y 0..4\nk = dial 1 range 0.5..2\nw = vector_field "(1, 0)" on ax by k\nstep 1: draw ax; draw w',
                "by takes a number",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "x*y" on ax by 1\nstep 1: draw ax; draw w',
                'w\'s value takes a pair such as "(-y, x)"',
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(x, y, 1)" on ax by 1\nstep 1: draw ax; draw w',
                'w\'s value takes a pair such as "(-y, x)"',
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(cos(t), sin(t))" on ax by 1\nstep 1: draw ax; draw w',
                "t is not a number dial, an iterate or a constant; its parameters are x, y",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(log(-1 - x^2), 1)" on ax by 1\nstep 1: draw ax; draw w',
                "w leaves its domain at every (x, y) on ax",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(0, 0)" on ax by 1\nstep 1: draw ax; draw w',
                "w's field is zero at every arrow on ax, so nothing is drawn",
            ),
            (
                "ax = axes x 0..4 y 0..4\nw = vector_field on ax by 1\nstep 1: draw ax; draw w",
                "a vector_field needs a value after its kind",
            ),
            ('w = vector_field "(1, 0)" by 1\nstep 1: draw w', "vector_field needs the setting on"),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 0)" on ax\nstep 1: draw ax; draw w',
                "vector_field needs the setting by",
            ),
            (
                'ax = axes x 0..4 y 0..4\nf = plot "x" on ax\nw = vector_field "(1, 0)" on f by 1\nstep 1: draw ax; draw w',
                "on takes a axes; f is of kind plot",
            ),
            (
                'nl = number_line x 0..4\nw = vector_field "(1, 0)" on nl by 1\nstep 1: draw nl; draw w',
                "on takes a axes; nl is of kind number_line",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 0)" of ax by 1\nstep 1: draw ax; draw w',
                "of is not a setting of vector_field",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 0)" on ax by 1 x 0..2\nstep 1: draw ax; draw w',
                "x is not a setting of vector_field",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 0)" on ax by 1 in stage\nstep 1: draw ax; draw w',
                "in is not a setting of vector_field",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 0)" on ax by 1 color red\nstep 1: draw ax; draw w',
                "there is no colour role red",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 0)" on ax by 1\np = point on w at "(1, 1)"\nstep 1: draw ax; draw w; pop p',
                "on takes a plot or axes; w is of kind vector_field",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 0)" on ax by 1\nstep 1: draw ax; pop w',
                "pop applies to point",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 0)" on ax by 1\nstep 1: draw ax; draw w then write w',
                "write applies to math, label, prose; w is of kind vector_field",
            ),
            (
                'w = vector_field "(1, 0)" on ax by 1\nax = axes x 0..4 y 0..4\nstep 1: draw ax; draw w',
                "ax is not declared; declare it before this line",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(-k*y, k*x)" on ax by 1\nk = dial 1 range 0.5..2\nstep 1: draw ax; draw w',
                "k is not a number dial, an iterate or a constant; its parameters are x, y; declare it before this line",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 0)" on ax by 1\nstep 1: draw ax; draw wind',
                "wind is not declared; declare it before the steps",
            ),
            (
                'ax = axes x 0..4 y 0..4\nw = vector_field "(1, 0)" on ax by 1 label "speed {slope}"\nstep 1: draw ax; draw w',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "wave": Grown(
        role="block",
        examples=(
            'ax = axes x 0..12 y -2..2 label "position in metres"\nt = dial 0 range 0..2\nw = wave on ax amplitude 1.2 wavelength 4 rate 2 at t\nstep 1: draw ax; draw w\nstep 2: turn t to 2 over clause\nstep 3: highlight w',
            'ax = axes x 0..12 y -2..2 label "air in a pipe, in metres"\nt = dial 0 range 0..4\ns = wave longitudinal on ax amplitude 0.5 wavelength 4 at t label "sound"\nstep 1: draw ax; draw s\nstep 2: turn t to 4 over clause',
            'top = axes x 0..12 y -1..1 label "two notes"\nlow = axes x 0..12 y -1..1 below top label "heard together"\nt = dial 0 range 0..4\na = wave on top amplitude 0.45 wavelength 2 at t color accent\nb = wave on top amplitude 0.45 wavelength 2.2 at t color highlight\ns = wave on low from [a, b] color primary label "a + b"\nstep 1: draw top; draw a\nstep 2: draw b\nstep 3: draw low; draw s\nstep 4: turn t to 4 over clause',
            'ax = axes x 0..4 y -1.5..1.5 label "a guitar string"\nt = dial 0 range 0..1\ng = wave standing on ax amplitude 1 wavelength 4 rate 4 at t label "second harmonic"\nstep 1: draw ax; draw g\nstep 2: turn t to 1 over clause',
            'ax = axes x 0..12 y -2..2 label "a ripple fading out"\nt = dial 0 range 0..3\nw = wave on ax amplitude 1.5 wavelength 3 damping 0.2 at t\nstep 1: draw ax; draw w\nstep 2: turn t to 3 over clause',
            "ax = axes x 0..12 y -2..2\nw = wave transverse on ax amplitude 2 wavelength 1 rate -1 color muted\nstep 1: draw ax; draw w",
            "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude 0.1 wavelength 30\nstep 1: draw ax; draw w",
            'ax = axes x 0..12 y -2..2\na = dial 0.5 range 0.5..2\nk = dial 2 range 1..6\nw = wave on ax amplitude a wavelength k label "louder and longer"\nstep 1: draw ax; draw w\nstep 2: turn a to 2; turn k to 6',
            "ax = axes x 0..12 y -2..2\nw = wave longitudinal on ax amplitude 0.15 wavelength 1\nstep 1: draw ax; draw w",
            "ax = axes x 0..6 y -1..1\ng = wave standing on ax amplitude 1 wavelength 1\nstep 1: draw ax; draw g",
            "ax = axes x 0..6 y -2..2\na = wave on ax amplitude 0.6 wavelength 2 color accent\nb = wave on ax amplitude 0.7 wavelength 3 color highlight\nc = wave standing on ax amplitude 0.7 wavelength 6 color warning\ns = wave on ax from [a, b, c] color primary\nstep 1: draw ax; draw a\nstep 2: draw b\nstep 3: draw c\nstep 4: draw s",
        ),
        broken=(
            (
                "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude 1 wavelength 0.9\nstep 1: draw ax; draw w",
                "w fits 13.3 wavelengths across ax's x range 0..12; at most 12",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude 2.1 wavelength 4\nstep 1: draw ax; draw w",
                "w swings 2.1 above and below 0, past ax's y range -2..2",
            ),
            (
                "ax = axes x 0..12 y 0..2\nw = wave on ax amplitude 1 wavelength 4\nstep 1: draw ax; draw w",
                "w swings 1 above and below 0, past ax's y range 0..2",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude 0 wavelength 4\nstep 1: draw ax; draw w",
                "w's amplitude 0 needs to be above 0",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude 1 wavelength -2\nstep 1: draw ax; draw w",
                "w's wavelength -2 needs to be above 0",
            ),
            (
                "ax = axes x 0..12 y -2..2\na = dial 1 range 0.5..3\nw = wave on ax amplitude a wavelength 4\nstep 1: draw ax; draw w",
                "w swings 3 above and below 0, past ax's y range -2..2",
            ),
            (
                "ax = axes x 0..12 y -2..2\nk = dial 2 range 0.5..4\nw = wave on ax amplitude 1 wavelength k\nstep 1: draw ax; draw w",
                "w fits 24 wavelengths across ax's x range 0..12; at most 12",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude 1 wavelength 4 damping -0.1\nstep 1: draw ax; draw w",
                "w's damping -0.1 is below 0; a wave only fades",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave longitudinal on ax amplitude 0.7 wavelength 4\nstep 1: draw ax; draw w",
                "w's dots would pass each other: a longitudinal wave's amplitude stays below its wavelength over 2 pi, 0.637 here",
            ),
            (
                "ax = axes x 0..5 y -2..2\nw = wave standing on ax amplitude 1 wavelength 4\nstep 1: draw ax; draw w",
                "w is fixed at both ends of ax's x range 0..5, so that range holds a whole number of half wavelengths; it holds 2.5",
            ),
            (
                "ax = axes x 0..4 y -2..2\nk = dial 4 range 2..4\nw = wave standing on ax amplitude 1 wavelength k\nstep 1: draw ax; draw w",
                "w is standing, so its wavelength is a number its ends fix",
            ),
            (
                "ax = axes x 0..4 y -2..2\nw = wave standing on ax amplitude 1 wavelength 4 damping 0.1\nstep 1: draw ax; draw w",
                "w is standing, so it takes no damping",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave sideways on ax amplitude 1 wavelength 4\nstep 1: draw ax; draw w",
                "a wave is transverse, longitudinal or standing; write wave standing, not wave sideways",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude 1\nstep 1: draw ax; draw w",
                "w needs amplitude and wavelength, or from to add waves such as [a, b]",
            ),
            (
                "ax = axes x 0..12 y -2..2\na = wave on ax amplitude 1 wavelength 4\nw = wave on ax from [a]\nstep 1: draw ax; draw a; draw w",
                "w adds 1 waves; from holds 2 or 3, such as [a, b]",
            ),
            (
                "ax = axes x 0..12 y -2..2\na = wave on ax amplitude 0.4 wavelength 4\nb = wave on ax amplitude 0.4 wavelength 3\nw = wave on ax from [a, b, a, b]\nstep 1: draw ax; draw a; draw b; draw w",
                "w adds 4 waves; from holds 2 or 3, such as [a, b]",
            ),
            (
                "ax = axes x 0..12 y -2..2\na = wave on ax amplitude 1 wavelength 4\nb = wave on ax amplitude 1.5 wavelength 3\nw = wave on ax from [a, b]\nstep 1: draw ax; draw a; draw b; draw w",
                "w swings 2.5 above and below 0, past ax's y range -2..2",
            ),
            (
                "ax = axes x 0..12 y -2..2\na = wave on ax amplitude 1 wavelength 4\nb = wave on ax amplitude 1 wavelength 3\nw = wave on ax from [a, b] amplitude 1\nstep 1: draw ax; draw a; draw b; draw w",
                "w adds the waves in from, so it takes no amplitude",
            ),
            (
                "ax = axes x 0..12 y -2..2\na = wave on ax amplitude 1 wavelength 4\nb = wave on ax amplitude 1 wavelength 3\nw = wave standing on ax from [a, b]\nstep 1: draw ax; draw a; draw b; draw w",
                "w adds the waves in from, so it takes no form",
            ),
            (
                'ax = axes x 0..12 y -2..2\na = wave on ax amplitude 1 wavelength 4\nf = plot "x/12" on ax\nw = wave on ax from [a, f]\nstep 1: draw ax; draw a; draw f; draw w',
                "from takes waves; f is of kind plot",
            ),
            (
                "ax = axes x 0..12 y -2..2\na = wave on ax amplitude 1 wavelength 4\nb = wave longitudinal on ax amplitude 0.3 wavelength 4\nw = wave on ax from [a, b]\nstep 1: draw ax; draw a; draw b; draw w",
                "w adds waves drawn as curves; b is longitudinal",
            ),
            (
                "ax = axes x 0..12 y -2..2\na = wave on ax amplitude 0.5 wavelength 4\nb = wave on ax amplitude 0.5 wavelength 3\ns = wave on ax from [a, b]\nw = wave on ax from [s, a]\nstep 1: draw ax; draw a; draw b; draw s; draw w",
                "from takes waves that are not sums; s is one",
            ),
            (
                "ax = axes x 0..12 y -2..2\na = wave on ax amplitude 0.5 wavelength 4\nw = wave on ax from [a, 2]\nstep 1: draw ax; draw a; draw w",
                "from takes the names of waves, such as [a, b]",
            ),
            (
                "ax = axes x 0..12 y -2..2\na = wave on ax amplitude 0.5 wavelength 4\nw = wave on ax from [a, c]\nstep 1: draw ax; draw a; draw w",
                "c is not declared; declare it before this line",
            ),
            (
                "ax = axes x 0..12 y -2..2\nt = dial 0 range 0..2\nw = wave on ax amplitude 1 wavelength 4 rate t\nstep 1: draw ax; draw w",
                "rate takes a number",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude 1 wavelength 4 at ax\nstep 1: draw ax; draw w",
                "at takes a number or a number dial; ax is of kind axes",
            ),
            (
                'ax = axes x 0..12 y -2..2\nf = plot "x/12" on ax\nw = wave on f amplitude 1 wavelength 4\nstep 1: draw ax; draw f; draw w',
                "on takes a axes; f is of kind plot",
            ),
            (
                "w = wave amplitude 1 wavelength 4\nstep 1: draw w",
                "wave needs the setting on",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude 1 wavelength 4 x 0..6\nstep 1: draw ax; draw w",
                "x is not a setting of wave",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude 1 wavelength 4 color red\nstep 1: draw ax; draw w",
                "there is no colour role red",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude 1 wavelength 4\nstep 1: draw ax; pop w",
                "pop applies to point",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude 1 wavelength 4\np = point on w at 2\nstep 1: draw ax; draw w; pop p",
                "on takes a plot or axes; w is of kind wave",
            ),
            (
                "w = wave on ax amplitude 1 wavelength 4\nax = axes x 0..12 y -2..2\nstep 1: draw ax; draw w",
                "ax is not declared; declare it before this line",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude a wavelength 4\na = dial 1 range 0.5..2\nstep 1: draw ax; draw w",
                "a is not declared; declare it before this line",
            ),
            (
                "ax = axes x 0..12 y -2..2\nw = wave on ax amplitude 1 wavelength 4\nstep 1: draw ax; draw wav",
                "wav is not declared; declare it before the steps",
            ),
        ),
        applies=("draw", "highlight"),
    ),
    "derivation": Grown(
        role="pattern",
        examples=(
            'board side\nax = axes x 0..2 y 0..2 in stage\nf = plot "x" on ax color primary\nuse pattern derivation as d with place side, first "F(x) = \\frac{x^2}{2}", second "F(2) - F(0) = 2 - 0 = 2", third "\\int_0^2 x \\, dx = F(2) - F(0) = 2", caption "area from 0 to 2"\nstep 1: draw ax; draw f\nstep 2: begin d\nstep 3: advance d\nstep 4: conclude d\n',
            'use pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d over clause\nstep 4: highlight d_start\n',
            'board compare\nprices = bars items [(four, 1.5), (six, 1.4)] range 0..2 label "dollars per can" in left\nuse pattern derivation as six_pack with place right, first "\\frac{8.40}{6} = \\frac{840}{600}", second "= \\frac{7}{5}", third "= 1.40", caption "dollars per can"\nstep 1: draw prices\nstep 2: begin six_pack\nstep 3: advance six_pack\nstep 4: conclude six_pack then highlight prices\n',
            'board strip\nuse pattern derivation as d with place strip, first "a^2 - b^2 = (a - b)(a + b)", second "99^2 - 1 = (99 - 1)(99 + 1)", third "= 98 \\cdot 100 = 9800", caption "no long multiplication"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
        ),
        broken=(
            (
                'ax = axes x 0..2 y 0..2\nuse pattern derivation as d with place ax, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "there is no region ax on this board; its regions are stage",
            ),
            (
                'use pattern derivation as d with place side, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "there is no region side on this board; its regions are stage",
            ),
            (
                'use pattern derivation as d with place "stage", first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "the slot place takes a region name",
            ),
            (
                'use pattern derivation as d with place stage, first 3, second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "the slot first takes TeX in double quotes",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", second x, third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "the slot second takes TeX in double quotes",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third (5, 0), caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "the slot third takes TeX in double quotes",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption solution\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "the slot caption takes text in double quotes",
            ),
            (
                'use pattern derivation as d with first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "pattern derivation needs the slot place",
            ),
            (
                'use pattern derivation as d with place stage, second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "pattern derivation needs the slot first",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "pattern derivation needs the slot second",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "pattern derivation needs the slot third",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "pattern derivation needs the slot caption",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution", fourth "x - 5 = 0"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "fourth is not a slot of derivation; its slots are place, first, second, third, caption",
            ),
            (
                'use pattern derivations as d with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "there is no pattern derivations; the nearest is derivation",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third "\\det x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "\\det is not in the math subset",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "x = {x}"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "the label of d_result shows {x}; in braces write a free dial's name",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "\\frac{1}{2}"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "d_tag's label holds TeX \\frac",
            ),
            (
                'check = label "3 times 5 plus 4 is 19" on d_result\nuse pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "d_result is not declared; declare it before this line",
            ),
            (
                'd_tag = math "x"\nuse pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d\n',
                "d_tag, which use pattern derivation as d creates, is already a name",
            ),
            (
                'use pattern derivation as a_very_long_instance_name_x with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin a_very_long_instance_name_x\n',
                "is over 32 characters; choose a shorter instance name",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: finish d\n',
                "there is no motion finish",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d then pop d_result\n',
                "pop applies to point",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d\nstep 2: advance d\nstep 3: conclude d then highlight d_start; highlight d_result\n',
                "keep 1 highlighted or accent object at a time",
            ),
            (
                'use pattern derivation as d with place stage, first "3x + 4 = 19", second "3x = 15", third "x = 5", caption "the solution"\nstep 1: begin d then advance d then conclude d\n',
                "step 1 brings in d_start, d_middle, d_result; bring in at most 1 major object a step",
            ),
        ),
        extends=None,
        applies=(),
    ),
    "graph": Grown(
        role="block",
        examples=(
            'g = graph nodes [north, east, south, west] edges [(north, east), (north, south), (north, west), (east, south), (east, west), (south, west)] label "direct roads"\nstep 1: draw g\nstep 2: visit g, north',
            'g = graph nodes [S, X, T] edges [(S, X, 10), (X, T, 7), (S, T, 5)] label "capacity"\nmost = math "7 + 5 = 12" below g\nstep 1: draw g\nstep 2: write most',
            'g = graph nodes [S, X, T] edges [(S, X, "7 of 10"), (X, T, "7 of 7"), (S, T, "3 of 5")] label "flow of capacity"\nstep 1: draw g\nstep 2: highlight g',
            'g = graph nodes [flour, dough, loaf, toast] edges [(flour, dough, "knead"), (dough, loaf, "bake 40 min"), (loaf, toast)] label "from flour to toast"\nlater = callout "next morning" on g at toast\nstep 1: draw g\nstep 2: draw later',
            'g = graph nodes [camp, lake, peak] edges [(camp, lake, "2 km"), (lake, peak, "?")] label "trail"\nstep 1: draw g\nstep 2: visit g, camp',
            'board side\ng = graph nodes [leader, east, west] edges [(leader, east, "every 150 ms"), (leader, west, "every 150 ms")] label "heartbeats" in stage\nterm = math "term = 8" in side\nstep 1: draw g\nstep 2: write term\nstep 3: zoom g',
            'g = graph nodes [input, hidden, output] edges [(input, hidden, 0.5), (hidden, output, -0.4)] label "weights"\nstep 1: draw g then highlight g',
            'board full\ng = graph nodes [home, shop, park, school, gym] edges [(home, shop), (shop, park), (shop, school), (school, gym)] label "places in town"\nstep 1: draw g\nstep 2: highlight g',
            'g = graph nodes [S, A, B, T] edges [(S, A), (S, B), (A, B), (A, T), (B, T)] label "source to sink"\nstep 1: draw g\nstep 2: visit g, S',
            'g = graph nodes [S, A, B, T] edges [(S, A, 10), (S, B, 10), (A, B, 10), (A, T, 10), (B, T, 10)] label "capacity"\ncut = math "10 + 10 + 10 = 30" below g\nstep 1: draw g\nstep 2: write cut',
            'g = graph left [apple, cherry, lime, banana] right [red, green, yellow] edges [(apple, red), (cherry, red), (lime, green), (banana, yellow)] names ("fruit", "colour") label "colour of each fruit"\nstep 1: draw g\nstep 2: visit g, red',
            "g = graph left [key] right [bucket] edges [(key, bucket)]\nstep 1: draw g",
            'g = graph left [cat, dog, owl, fox, elk, yak] right [b0, b1, b2, b3, b4, b5] edges [(cat, b2), (dog, b0), (owl, b2), (fox, b5), (elk, b1), (yak, b4)] names ("A", "the codomain set")\nclash = callout "two keys" on g at b2\nstep 1: draw g\nstep 2: draw clash',
            'board side\ng = graph left [rain, frost] right [flood, ice, delay] edges [(rain, flood), (frost, ice), (rain, delay), (frost, delay)] in stage\nm = math "2 + 2 = 4" in side\nstep 1: draw g\nstep 2: write m\nstep 3: zoom g',
            'g = graph left [dog, cat, bird] right [perro, gato, pajaro] edges [(dog, perro), (cat, gato), (bird, pajaro)] names ("English", "Spanish") label "a matching"\nstep 1: draw g then highlight g',
        ),
        broken=(
            (
                "g = graph left [a, b] right [x, y] edges [(x, a)]\nstep 1: draw g",
                "runs from x to a",
            ),
            (
                "g = graph left [a, b] right [x, y] edges [(a, b)]\nstep 1: draw g",
                "runs from a to b",
            ),
            (
                "g = graph left [a, b] edges [(a, b)]\nstep 1: draw g",
                "needs a right group too",
            ),
            (
                "g = graph right [x, y] edges [(x, y)]\nstep 1: draw g",
                "needs a left group too",
            ),
            (
                "g = graph edges [(a, b)]\nstep 1: draw g",
                "graph needs the setting nodes, or left and right",
            ),
            (
                "g = graph nodes [a, b] left [a] right [b] edges [(a, b)]\nstep 1: draw g",
                "never both",
            ),
            (
                'g = graph nodes [a, b] edges [(a, b)] names ("x", "y")\nstep 1: draw g',
                "names title its two groups",
            ),
            (
                "g = graph left [a, b, c, d, e, f, h] right [x] edges [(a, x)]\nstep 1: draw g",
                "a group holds 1 to 6",
            ),
            (
                "g = graph left [a] right [r, s, t, u, v, w, x] edges [(a, x)]\nstep 1: draw g",
                "a group holds 1 to 6",
            ),
            (
                "g = graph left [] right [x] edges []\nstep 1: draw g",
                "left group holds 0 nodes",
            ),
            (
                "g = graph left [a] right [] edges []\nstep 1: draw g",
                "right group holds 0 nodes",
            ),
            (
                "g = graph left [a, b] right [b, c] edges [(a, c)]\nstep 1: draw g",
                "names b twice",
            ),
            (
                "g = graph left [a] right [x] edges [(a, x, 5)]\nstep 1: draw g",
                "carries a weight",
            ),
            (
                "g = graph left [1, 2] right [x] edges [(a, x)]\nstep 1: draw g",
                "left holds names",
            ),
            (
                'g = graph left [a] right [x] edges [(a, x)] names ("p", "q", "r")\nstep 1: draw g',
                "two quoted words",
            ),
            (
                'g = graph left [a] right [x] edges [(a, x)] names ("p", "the codomain sets")\nstep 1: draw g',
                "right group name has 17 characters; at most 16",
            ),
            (
                'g = graph left [a] right [x] edges [(a, x)] names (" ", "q")\nstep 1: draw g',
                "says nothing",
            ),
            (
                "g = graph left [a] right [x] edges [(a, z)]\nstep 1: draw g",
                "names z, which is not one of its nodes",
            ),
            (
                'g = graph left [a] right [x] edges [(a, x)]\nc = callout "here" on g at z\nstep 1: draw g; draw c',
                "at names z; g has the nodes a, x",
            ),
            (
                "g = graph left [a] right [x] edges [(a, x)]\nstep 1: visit g, z",
                "z is not a node of g; its nodes are a, x",
            ),
            (
                "g = graph nodes [a, b, c] edges [(a, d, 1)]\nstep 1: draw g",
                "names d",
            ),
            (
                "g = graph nodes [a, b, c] edges [(a, b), (b, d)]\nstep 1: draw g",
                "names d",
            ),
            (
                "g = graph nodes [a, b, c] edges [(a, b, 5, 6)]\nstep 1: draw g",
                "an edge is a pair of nodes (a, b) or a pair and its weight (a, b, 5)",
            ),
            (
                "g = graph nodes [a, b, c] edges [a, b]\nstep 1: draw g",
                "an edge is a pair of nodes (a, b) or a pair and its weight (a, b, 5)",
            ),
            (
                "g = graph nodes [a, b, c] edges [(a, (b, c))]\nstep 1: draw g",
                "an edge is a pair of nodes (a, b) or a pair and its weight (a, b, 5)",
            ),
            (
                "g = graph nodes [a, b, c] edges [(a, b, c)]\nstep 1: draw g",
                "a weight is a number or quoted text",
            ),
            (
                "w = dial 3 range 1..9\ng = graph nodes [a, b, c] edges [(a, b, w)]\nstep 1: draw g",
                "a weight is a number or quoted text",
            ),
            (
                "g = graph nodes [a, b, c] edges [(a, b, 1..3)]\nstep 1: draw g",
                "a weight is a number or quoted text",
            ),
            (
                'g = graph nodes [a, b, c] edges [(a, b, "every 1500 ms")]\nstep 1: draw g',
                "a text weight holds 1 to 12 characters",
            ),
            (
                'g = graph nodes [a, b, c] edges [(a, b, "")]\nstep 1: draw g',
                "a text weight holds 1 to 12 characters",
            ),
            (
                'k = dial 3 range 1..9\ng = graph nodes [a, b, c] edges [(a, b, "{k} min")]\nstep 1: draw g',
                "a weight is fixed text",
            ),
            (
                'g = graph nodes [a, b, c] edges [(a, b, "app.py")]\nstep 1: draw g',
                "reads like a source name or path",
            ),
            (
                "g = graph nodes [a, b, c] edges [(a, a)]\nstep 1: draw g",
                "joins a to itself",
            ),
            (
                "g = graph nodes [a, b, c] edges [(a, b, 5), (b, a, 3)]\nstep 1: draw g",
                "joins a and b twice",
            ),
            (
                "g = graph nodes [1, 2, 3] edges [(1, 2)]\nstep 1: draw g",
                "nodes holds names",
            ),
            (
                "g = graph nodes [a, b, c] edges [(a, b)] weights [5]\nstep 1: draw g",
                "unexpected 'weights'",
            ),
            (
                'g = graph nodes [a, b, c] edges [(a, b)]\nfive = callout "5" on g at (a, b)\nstep 1: draw g; draw five',
                "a weight on an edge goes in the edge",
            ),
            (
                "ax = axes x 0..4 y 0..4\ng = graph nodes [a, b] edges [(a, b, 5)] on ax\nstep 1: draw g",
                "on is not a setting of graph",
            ),
            (
                "g = graph nodes [a, b] edges [(a, b, 5)] in nowhere\nstep 1: draw g",
                "there is no region nowhere on this board",
            ),
            (
                "g = graph nodes [a, b] edges [(a, b, 5)] align up\nstep 1: draw g",
                "align takes one of left, right, above, below",
            ),
            (
                'g = graph nodes [a, b] edges [(a, b, 5)] below m\nm = math "a + b"\nstep 1: draw g',
                "m is not declared; declare it before this line",
            ),
            (
                "g = graph nodes [a, b] edges [(a, b, 5)]\nstep 1: pop g",
                "pop applies to point",
            ),
            (
                "g = graph nodes [a, b] edges [(a, b, 5)]\nstep 1: visit g, c",
                "c is not a node of g; its nodes are a, b",
            ),
        ),
        extends=None,
        applies=(),
    ),
    "binary_search": Grown(
        role="pattern",
        examples=(
            'board side\nxs = array items [3, 8, 15, 21, 30, 42, 57, 66] in stage\ngoal = math "\\text{target} = 57" in side\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6"]\nstep 1: draw xs; write goal then arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s then pulse s_hit\n',
            'xs = array items [ant, bee, cat, dog, eel, fox, gnu] label "names in order"\nuse pattern binary_search as s with cells xs, half ["0", "1", "2"], quarter ["0"], found ["0"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s; land s\n',
            'xs = array items [1, 2, 3, 4]\nuse pattern binary_search as s with cells xs, half ["2", "3"], quarter ["3"], found ["3"]\nstep 1: draw xs; arrive s\nstep 2: halve s then narrow s\nstep 3: land s\n',
            'xs = array items [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]\nuse pattern binary_search as s with cells xs, half ["8", "9", "10", "11", "12", "13", "14", "15"], quarter ["12", "13", "14", "15"], found ["13"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s then highlight s_hit\n',
            'board side\nxs = array items [5, 9, 14, 20, 27, 33, 41, 48] label "sorted ids" in stage\ncost = math "\\log_2 8 = 3" in side\nuse pattern binary_search as s with cells xs, half ["0", "1", "2"], quarter ["2"], found ["2"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s; land s\nstep 4: write cost\n',
        ),
        broken=(
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, quarter ["6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "pattern binary_search needs the slot half",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "pattern binary_search needs the slot quarter",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "pattern binary_search needs the slot found",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "pattern binary_search needs the slot cells",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6"], target 57\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "target is not a slot of binary_search; its slots are cells, half, quarter, found",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells "xs", half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "the slot cells takes a name",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half 4, quarter ["6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "the slot half takes a list such as [a, b]",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ("6", "7"), found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "the slot quarter takes a list such as [a, b]",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"], found "6"\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "the slot found takes a list such as [a, b]",
            ),
            (
                'xs = array items [3, 80, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "xs is not in increasing order; binary search needs a sorted array",
            ),
            (
                'xs = array items [ann, 3, cy, dee, eve]\nuse pattern binary_search as s with cells xs, half ["3", "4"], quarter ["3"], found ["3"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "xs is not in increasing order",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["2", "3", "4", "5"], quarter ["4", "5"], found ["4"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "half of s is not at one end of the array; a comparison keeps the cells on one side",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["3", "4", "5", "6", "7"], quarter ["6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "half of s keeps 5 of the 8 cells of the array; a comparison keeps at most half",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["2", "3"], found ["2"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "quarter of s is not at one end of half",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["5", "6"], found ["5"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "quarter of s is not at one end of half",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["5", "6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "quarter of s keeps 3 of the 4 cells of half; a comparison keeps at most half",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6", "7"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "found of s names 2 cells; it names the target's one cell",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"], found ["5"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "found of s is cell 5, outside quarter",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7", "8"], quarter ["7", "8"], found ["7"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "at names 8; xs has the cells 0 to 7, counted from 0",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "6", "7"], quarter ["6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "at names 4 and 7 of xs but not 5",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half [], quarter ["6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "at holds 0 items; a box surrounds 1 to 8 parts",
            ),
            (
                'xs = array items [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]\nuse pattern binary_search as s with cells xs, half ["9", "10", "11", "12", "13", "14", "15", "16", "17"], quarter ["14", "15", "16", "17"], found ["15"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "at holds 9 items; a box surrounds at most 8 parts",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half [4, 5, 6, 7], quarter ["6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                'at holds names or cells in quotes, such as [s, a] or ["2", "3"]',
            ),
            (
                'xs = math "x = 57"\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6"]\nstep 1: write xs; arrive s\n',
                "xs is of kind math, so leave at out",
            ),
            (
                'use pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6"]\nxs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "xs is not declared; declare it before this line",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_serch as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "there is no pattern binary_serch; the nearest is binary_search",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\ns_hit = math "57"\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n',
                "s_hit, which use pattern binary_search as s creates, is already a name",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s then highlight xs\n',
                "keep 1 highlighted or accent object at a time",
            ),
            (
                'xs = array items [3, 8, 15, 21, 30, 42, 57, 66]\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6"]\nstep 1: draw xs; arrive s\nstep 2: split s\n',
                "there is no motion split",
            ),
            (
                "g = graph nodes [a, b, c, d] edges [(a, b), (b, c), (c, d)]\nuse pattern binary_search as s with cells g, half [c, d], quarter [d], found [d]\nstep 1: draw g; arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s\n",
                "cells of s is g, of kind graph; binary search runs over an array",
            ),
        ),
        extends=None,
        applies=(),
    ),
    "timeline": Grown(
        role="block",
        examples=(
            'history = timeline items [(1947, "the transistor"), (1948, "first stored program runs"), (1958, "the integrated circuit"), (1971, "the microprocessor")] label "computing hardware"\nstep 1: draw history over clause\nstep 2: highlight history',
            'moon = timeline items [(1969, "first Moon landing"), (1972, "last Moon walk")] label "Apollo"\nstep 1: draw moon',
            'war = timeline items [(1871, "German Empire proclaimed"), (1882, "Triple Alliance formed"), (1894, "France and Russia ally"), (1904, "Entente Cordiale signed"), (1907, "Triple Entente complete"), (1908, "Austria annexes Bosnia"), (1912, "First Balkan War"), (1914, "Archduke is shot in Sarajevo")] label "the road to war"\nstep 1: draw war then highlight war',
            'board side\nclaim = prose "writing is about five thousand years old" in stage\nold = timeline items [(-3200, "writing in Sumer"), (-776, "first Olympic Games"), (1440, "printing press")] label "years" in side align left\nnote = label "before 0 is BCE" on old\nstep 1: write claim\nstep 2: draw old\nstep 3: write note',
            'launch = timeline items [(0, "liftoff"), (2.5, "boosters drop away"), (8.5, "main engine cut off")] label "minutes after liftoff"\ns = prose "about eight minutes to orbit" below launch\nstep 1: draw launch\nstep 2: write s',
            'a = timeline items [(1903, "first powered flight"), (1969, "Moon landing")] label "flight"\nb = timeline items [(1876, "telephone"), (1973, "mobile phone call")] label "talk" beside a\nstep 1: draw a\nstep 2: draw b then highlight b',
        ),
        broken=(
            (
                't = timeline items [(1947, "the transistor")]\nstep 1: draw t',
                "t holds 1 event; a timeline holds 2 to 8",
            ),
            (
                't = timeline items [(1, "a"), (2, "b"), (3, "c"), (4, "d"), (5, "e"), (6, "f"), (7, "g"), (8, "h"), (9, "i")]\nstep 1: draw t',
                "t holds 9 events; a timeline holds 2 to 8",
            ),
            (
                "t = timeline items []\nstep 1: draw t",
                "t holds 0 events; a timeline holds 2 to 8",
            ),
            (
                't = timeline items [(1947, "the transistor"), (1958, "the first chip of silicon made")]\nstep 1: draw t',
                "an event's text holds at most 28 characters; 'the first chip of silicon made' holds 30",
            ),
            (
                't = timeline items [(1947, "the transistor"), (1958, "the first integrated circuits")]\nstep 1: draw t',
                "an event's text holds at most 28 characters; 'the first integrated circuits' holds 29",
            ),
            (
                't = timeline items [(1947, "the transistor"), (1947, "the chip")]\nstep 1: draw t',
                "t has two events at 1947; give each event its own date",
            ),
            (
                't = timeline items [(1958, "the chip"), (1947, "the transistor")]\nstep 1: draw t',
                "t's events run earliest first; 1947 comes after 1958",
            ),
            (
                't = timeline items [(1947, "the transistor"), (1958, "")]\nstep 1: draw t',
                "t's event at 1958 says nothing; its text says what happened",
            ),
            (
                "t = timeline items [(1947, transistor), (1958, chip)]\nstep 1: draw t",
                "t's items are pairs of a date and quoted text",
            ),
            (
                't = timeline items [("the transistor", 1947), ("the chip", 1958)]\nstep 1: draw t',
                "t's items are pairs of a date and quoted text",
            ),
            (
                't = timeline items [(1947, "the transistor", 1), (1958, "the chip")]\nstep 1: draw t',
                "t's items are pairs of a date and quoted text",
            ),
            (
                "t = timeline items [1947, 1958]\nstep 1: draw t",
                "t's items are pairs of a date and quoted text",
            ),
            (
                't = timeline items [(1947, "the transistor"), (1958, "see run_loop()")]\nstep 1: draw t',
                "reads like a source name or path",
            ),
            (
                't = timeline label "computing"\nstep 1: draw t',
                "timeline needs the setting items",
            ),
            (
                "t = timeline items 1947..1958\nstep 1: draw t",
                "items takes a list",
            ),
            (
                'nl = number_line x 1940..1960\nt = timeline items [(1947, "the transistor"), (1958, "the chip")] on nl\nstep 1: draw nl; draw t',
                "on is not a setting of timeline",
            ),
            (
                't = timeline items [(1947, "the transistor"), (1958, "the chip")] range 1940..1960\nstep 1: draw t',
                "range is not a setting of timeline",
            ),
            (
                't = timeline items [(1947, "the transistor"), (1958, "the chip")]\nstep 1: draw era',
                "era is not declared; declare it before the steps",
            ),
            (
                't = timeline items [(1947, "the transistor"), (1958, "the chip")] below face\nstep 1: draw t',
                "face is not declared; declare it before this line",
            ),
            (
                'step 1: draw t\nt = timeline items [(1947, "the transistor"), (1958, "the chip")]',
                "declarations and uses come before the first step",
            ),
            (
                't = timeline items [(1947, "the transistor"), (1958, "the chip")]\nstep 1: draw t then write t',
                "write applies to math, label, prose; t is of kind timeline",
            ),
            (
                't = timeline items [(1947, "the transistor"), (1958, "the chip")]\nstep 1: draw t; pulse t',
                "pulse applies to point, label, math, prose, callout",
            ),
            (
                't = timeline items [(1947, "the transistor"), (1958, "the chip")]\nstep 1: draw t then turn t to 0',
                "turn applies to dial; t is of kind timeline",
            ),
            (
                't = timeline items [(1947, "the transistor"), (1958, "the chip")]\np = point on t at 1950\nstep 1: draw t; pop p',
                "t is of kind timeline",
            ),
            (
                't = timeline items [(1947, "the transistor"), (1958, "the chip")] label "{year}"\nstep 1: draw t',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "funnel": Grown(
        role="block",
        examples=(
            'signup = funnel items [(visitors, 1000), (signups, 400), (paying, 200)] label "signup flow"\nshare = math "\\frac{200}{1000} = 0.4 \\times 0.5 = 0.2" below signup\nstep 1: draw signup\nstep 2: highlight signup then write share',
            'hire = funnel items [(applied, 120), (hired, 6)] label "hiring"\nstep 1: draw hire',
            'shop = funnel items [(seen, 1000), (clicked, 640), (browsed, 410), (carted, 230), (checkout, 150), (paid, 120), (kept, 90), (renewed, 54)] label "one month of shoppers"\nstep 1: draw shop then highlight shop',
            'board side\ntrial = funnel items [(started, 400), (active, 400), (converted, 90)] label "free trial" in side align left\nnote = prose "nobody drops out before the trial ends" in stage\nstep 1: draw trial\nstep 2: write note',
        ),
        broken=(
            (
                "signup = funnel items []\nstep 1: draw signup",
                "a funnel has 2 to 8 stages; signup has 0",
            ),
            (
                "signup = funnel items [(visitors, 1000)]\nstep 1: draw signup",
                "a funnel has 2 to 8 stages; signup has 1",
            ),
            (
                "signup = funnel items [(s1, 900), (s2, 800), (s3, 700), (s4, 600), (s5, 500), (s6, 400), (s7, 300), (s8, 200), (s9, 100)]\nstep 1: draw signup",
                "a funnel has 2 to 8 stages; signup has 9",
            ),
            (
                "signup = funnel items [1000, 200]\nstep 1: draw signup",
                "pairs of a name and a count",
            ),
            (
                "signup = funnel items [(visitors, 1000), (visitors, 200)]\nstep 1: draw signup",
                "names two stages visitors",
            ),
            (
                "signup = funnel items [(visitors, 1000), (signups, 0)]\nstep 1: draw signup",
                "signup's stage signups counts 0; a count is above 0",
            ),
            (
                "signup = funnel items [(visitors, -5), (signups, -10)]\nstep 1: draw signup",
                "signup's stage visitors counts -5; a count is above 0",
            ),
            (
                "signup = funnel items [(visitors, 200), (signups, 1000)]\nstep 1: draw signup",
                "more than visitors at 200 before it; a funnel only narrows",
            ),
            (
                'signup = funnel label "signup flow"\nstep 1: draw signup',
                "funnel needs the setting items",
            ),
            (
                "ax = axes x 0..3 y 0..2\nsignup = funnel items [(visitors, 1000), (signups, 200)] on ax\nstep 1: draw ax; draw signup",
                "on is not a setting of funnel",
            ),
            (
                "ax = axes x 0..3 y 0..2\nsignup = funnel items [(visitors, 1000), (signups, 200)] of ax\nstep 1: draw ax; draw signup",
                "of is not a setting of funnel",
            ),
            (
                'signup = funnel items [(visitors, 1000), (signups, 200)]\nbest = callout "5 percent" on signup at signups\nstep 1: draw signup; draw best',
                "on takes a bars or pipeline or graph or containers or number_line or math or point or table or array or queue or pictogram; signup is of kind funnel",
            ),
            (
                "signup = funnel items [(visitors, 1000), (signups, 200)]\nstep 1: pop signup",
                "pop applies to point",
            ),
            (
                "signup = funnel items [(visitors, 1000), (signups, 200)]\nstep 1: draw signup then visit signup, signups",
                "visit applies to graph, pipeline, tree, grid, layers; signup is of kind funnel",
            ),
            (
                "signup = funnel items [(visitors, 1000), (signups, 200)]\nstep 1: write signup",
                "write applies to math, label, prose; signup is of kind funnel",
            ),
            (
                'signup = funnel items [(visitors, 1000), (signups, 200)] below w\nw = math "w = 0.2"\nstep 1: draw signup',
                "w is not declared; declare it before this line",
            ),
            (
                "signup = funnel items [(visitors, 1000), (signups, 200)]\nstep 1: draw chart",
                "chart is not declared; declare it before the steps",
            ),
            (
                'signup = funnel items [(visitors, 1000), (signups, 200)] label "rate {r}"\nstep 1: draw signup',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "cycle": Grown(
        role="block",
        examples=(
            'board side\nwater = cycle nodes [evaporation, condensation, precipitation, collection] label "the water cycle" in stage\ndrive = prose "the sun drives each turn" in side\nstep 1: draw water\nstep 2: write drive\nstep 3: highlight water',
            'life = cycle nodes [seed, seedling, flower] label "a flowering plant"\nstep 1: draw life',
            'method = cycle nodes [observe, question, hypothesize, predict, experiment, analyze] label "the scientific method"\nstep 1: draw method\nstep 2: highlight method',
            'board side\nclaim = prose "the Moon shows one face but changes its lit part" in stage\nmoon = cycle nodes [new, waxing, full, waning] label "about 29.5 days round" in side align left\nstep 1: write claim\nstep 2: draw moon then highlight moon',
            'heart = cycle nodes [fill, squeeze, relax] label "one heartbeat"\nengine = cycle nodes [intake, compression, power, exhaust] label "four strokes" beside heart\nstep 1: draw heart\nstep 2: draw engine',
        ),
        broken=(
            (
                "c = cycle nodes [day, night]\nstep 1: draw c",
                "a cycle joins 3 to 6 stages",
            ),
            (
                "c = cycle nodes [a, b, c, d, f, g, h]\nstep 1: draw c",
                "a cycle joins 3 to 6 stages",
            ),
            (
                "c = cycle nodes []\nstep 1: draw c",
                "a cycle joins 3 to 6 stages",
            ),
            (
                "c = cycle nodes [seed, flower, seed]\nstep 1: draw c",
                "each stage is named once",
            ),
            (
                "c = cycle nodes [(seed, 1), (plant, 2), (flower, 3)]\nstep 1: draw c",
                "nodes holds names, such as [a, b]",
            ),
            (
                'c = cycle nodes "seed"\nstep 1: draw c',
                "nodes takes a list such as [a, b]",
            ),
            (
                'c = cycle label "the water cycle"\nstep 1: draw c',
                "cycle needs the setting nodes",
            ),
            (
                "c = cycle nodes [request, parse_request, reply]\nstep 1: draw c",
                "reads like a source name or path",
            ),
            (
                "ax = axes x 0..3 y 0..2\nwater = cycle nodes [evaporation, condensation, precipitation, collection] on ax\nstep 1: draw water",
                "on is not a setting of cycle",
            ),
            (
                "water = cycle nodes [evaporation, condensation, precipitation, collection] between (evaporation, collection)\nstep 1: draw water",
                "between is not a setting of cycle",
            ),
            (
                "water = cycle nodes [evaporation, condensation, precipitation, collection] range 1..4\nstep 1: draw water",
                "range is not a setting of cycle",
            ),
            (
                'water = cycle nodes [evaporation, condensation, precipitation, collection] below rule\nrule = math "x"\nstep 1: draw water',
                "rule is not declared; declare it before this line",
            ),
            (
                "water = cycle nodes [evaporation, condensation, precipitation, collection]\nstep 1: draw rain",
                "rain is not declared; declare it before the steps",
            ),
            (
                "step 1: draw c\nc = cycle nodes [seed, seedling, flower]",
                "declarations and uses come before the first step",
            ),
            (
                "water = cycle nodes [evaporation, condensation, precipitation, collection]\np = point on water at 1\nstep 1: draw water then pop p",
                "on takes a plot or axes; water is of kind cycle",
            ),
            (
                "water = cycle nodes [evaporation, condensation, precipitation, collection]\nstep 1: draw water; pop water",
                "pop applies to point",
            ),
            (
                "water = cycle nodes [evaporation, condensation, precipitation, collection]\nstep 1: draw water then write water",
                "write applies to math, label, prose; water is of kind cycle",
            ),
            (
                "water = cycle nodes [evaporation, condensation, precipitation, collection]\nstep 1: draw water then visit water, evaporation",
                "visit applies to graph, pipeline, tree, grid, layers; water is of kind cycle",
            ),
            (
                "water = cycle nodes [evaporation, condensation, precipitation, collection]\nstep 1: draw water then zoom water",
                "zoom applies to graph, containers; water is of kind cycle",
            ),
            (
                "water = cycle nodes [evaporation, condensation, precipitation, collection]\nstep 1: draw water then enqueue water, rain",
                "enqueue applies to queue; water is of kind cycle",
            ),
            (
                "water = cycle nodes [evaporation, condensation, precipitation, collection]\nstep 1: draw water; pulse water",
                "pulse applies to point, label, math, prose, callout",
            ),
            (
                'water = cycle nodes [evaporation, condensation, precipitation, collection]\nnote = callout "rain" on water at precipitation\nstep 1: draw water',
                "water is of kind cycle",
            ),
            (
                'water = cycle nodes [evaporation, condensation, precipitation, collection] label "{turns} turns"\nstep 1: draw water',
                "in braces write a free dial's name",
            ),
            (
                "c = cycle 3 nodes [seed, seedling, flower]\nstep 1: draw c",
                "a cycle takes no value before its settings",
            ),
            (
                "c = cycle nodes [seed, seedling, flower] live\nstep 1: draw c",
                "a cycle is never live",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "neural_network": Grown(
        role="block",
        examples=(
            'k = dial 0 range 0..2 by 1\nw = dial 0.4 range -1..1 by 0.2\nnet = neural_network nodes [2, 3, 1] x [1, 0.5] edges [[[0.8, -0.4], [0.3, 0.9], [-0.6, 0.5]], [[1.2, w, -0.7]]] count k label "w: middle node to output"\nstep 1: draw net\nstep 2: walk k\nstep 3: turn w to -1',
            'one = neural_network nodes [1, 1] x [2] edges [[[0.5]]] label "one weight"\nstep 1: draw one',
            'k = dial 0 range 0..4 by 1\nwide = neural_network nodes [5, 5, 5, 5, 5] x [1, 0.5, -0.5, 0.2, 0.8] edges [[[0.4, -0.2, 0.3, -0.1, 0.2], [-0.2, 0.3, -0.1, 0.2, 0.4], [0.3, -0.1, 0.2, 0.4, -0.2], [-0.1, 0.2, 0.4, -0.2, 0.3], [0.2, 0.4, -0.2, 0.3, -0.1]], [[-0.2, 0.3, -0.1, 0.2, 0.4], [0.3, -0.1, 0.2, 0.4, -0.2], [-0.1, 0.2, 0.4, -0.2, 0.3], [0.2, 0.4, -0.2, 0.3, -0.1], [0.4, -0.2, 0.3, -0.1, 0.2]], [[0.3, -0.1, 0.2, 0.4, -0.2], [-0.1, 0.2, 0.4, -0.2, 0.3], [0.2, 0.4, -0.2, 0.3, -0.1], [0.4, -0.2, 0.3, -0.1, 0.2], [-0.2, 0.3, -0.1, 0.2, 0.4]], [[-0.1, 0.2, 0.4, -0.2, 0.3], [0.2, 0.4, -0.2, 0.3, -0.1], [0.4, -0.2, 0.3, -0.1, 0.2], [-0.2, 0.3, -0.1, 0.2, 0.4], [0.3, -0.1, 0.2, 0.4, -0.2]]] count k label "four layers of five"\nstep 1: draw wide\nstep 2: walk k',
            'board side\nwhy = prose "each layer mixes the one before it" in side\nk = dial 0 range 0..3 by 1\ndeep = neural_network nodes [3, 4, 4, 2] x [0.5, 1, -1] edges [[[1, 0.5, 0.2], [-0.5, 1, 0.4], [0.8, -0.3, -0.6], [0.2, 0.7, 1]], [[0.6, -0.4, 0.5, 0.3], [-0.2, 0.9, 0.1, -0.5], [0.4, 0.4, -0.8, 0.6], [1, -0.6, 0.3, 0.2]], [[0.7, -0.3, 0.5, 0.4], [-0.6, 0.8, 0.2, -0.4]]] count k in stage label "two outputs"\nstep 1: write why; draw deep\nstep 2: walk k',
            'a = dial 1 range 0..2 by 0.5\ngate = neural_network nodes [2, 1] x [a, 1] edges [[[1, -1]]] label "a is the top input"\nstep 1: draw gate\nstep 2: turn a to 2 then highlight gate',
            'half = neural_network nodes [2, 2, 1] x [1, 1] edges [[[0.5, 0.5], [1, -1]], [[1, 1]]] count 1 label "halfway"\nstep 1: draw half',
            'a = dial 1 range 0..2\nb = dial 0.5 range -1..1\nw = dial 1 range -2..2\ntrio = neural_network nodes [2, 2, 1] x [a, b] edges [[[w, 1], [1, -1]], [[1, 0.5]]] label "three dials"\nnote = label "turn any one" on trio\nstep 1: draw trio; write note\nstep 2: turn w to -2 over clause',
            'x0 = neural_network nodes [2, 1] x [1, 1] edges [[[1, 1]]] label "and"\nx1 = neural_network nodes [2, 1] x [1, 0] edges [[[1, 1]]] label "or" beside x0\nstep 1: draw x0\nstep 2: draw x1 then highlight x1',
        ),
        broken=(
            (
                "n = neural_network nodes [3] x [1, 0.5, 2] edges []\nstep 1: draw n",
                "n has 1 layer; a network has 2 to 5",
            ),
            (
                "n = neural_network nodes [1, 1, 1, 1, 1, 1] x [1] edges [[[1]], [[1]], [[1]], [[1]], [[1]]]\nstep 1: draw n",
                "n has 6 layers; a network has 2 to 5",
            ),
            (
                "n = neural_network nodes [2, 0] x [1, 0.5] edges [[]]\nstep 1: draw n",
                "layer 2 of n holds 0 nodes; a layer holds 1 to 5",
            ),
            (
                "n = neural_network nodes [2, 6] x [1, 0.5] edges [[[1, 1], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1]]]\nstep 1: draw n",
                "layer 2 of n holds 6 nodes; a layer holds 1 to 5",
            ),
            (
                "n = neural_network nodes [6, 1] x [1, 1, 1, 1, 1, 1] edges [[[1, 1, 1, 1, 1, 1]]]\nstep 1: draw n",
                "layer 1 of n holds 6 nodes; a layer holds 1 to 5",
            ),
            (
                "n = neural_network nodes [2, 1.5] x [1, 0.5] edges [[[0.8, -0.4]]]\nstep 1: draw n",
                "n's nodes lists each layer's node count, input first, such as [2, 3, 1]",
            ),
            (
                "n = neural_network nodes [a, b] x [1, 0.5] edges [[[0.8, -0.4]]]\nstep 1: draw n",
                "n's nodes lists each layer's node count, input first",
            ),
            (
                "n = neural_network nodes [2, 1] x [1, 0.5, 2] edges [[[0.8, -0.4]]]\nstep 1: draw n",
                "n's x holds 3 values; its input layer has 2 nodes",
            ),
            (
                "n = neural_network nodes [2, 1] x [1] edges [[[0.8, -0.4]]]\nstep 1: draw n",
                "n's x holds 1 values; its input layer has 2 nodes",
            ),
            (
                'n = neural_network nodes [2, 1] x [1, "half"] edges [[[0.8, -0.4]]]\nstep 1: draw n',
                "n's weights and inputs are numbers or number dials, such as 0.5 or w",
            ),
            (
                "n = neural_network nodes [2, 1] x [1, q] edges [[[0.8, -0.4]]]\nstep 1: draw n",
                "q is not declared; declare it before this line",
            ),
            (
                'p = prose "inputs"\nn = neural_network nodes [2, 1] x [1, p] edges [[[0.8, -0.4]]]\nstep 1: write p; draw n',
                "p is of kind prose; a weight or an input is a number or a number dial",
            ),
            (
                "order = dial [a, b]\nn = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, order]]]\nstep 1: draw n",
                "order is of kind dial; a weight or an input is a number or a number dial",
            ),
            (
                "n = neural_network nodes [2, 2, 1] x [1, 0.5] edges [[[0.8, -0.4], [0.3, 0.9]]]\nstep 1: draw n",
                "n's edges hold 1 list; it needs one for each of its 2 layers after the input",
            ),
            (
                "n = neural_network nodes [2, 3, 1] x [1, 0.5] edges [[[0.8, -0.4], [0.3, 0.9]], [[1, 1, 1]]]\nstep 1: draw n",
                "n's edges into layer 2 hold 2 lists; give one list of weights for each of its 3 nodes",
            ),
            (
                "n = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4, 0.2]]]\nstep 1: draw n",
                "node 1 of layer 2 in n takes 2 weights, one from each node of layer 1; it has 3",
            ),
            (
                'n = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, "big"]]]\nstep 1: draw n',
                "n's weights and inputs are numbers or number dials",
            ),
            (
                "a = dial 1 range 0..1\nb = dial 1 range 0..1\nc = dial 1 range 0..1\nd = dial 1 range 0..1\nn = neural_network nodes [2, 2, 1] x [a, b] edges [[[c, 1], [1, d]], [[1, 1]]]\nstep 1: draw n",
                "n reads 4 dials; a network reads at most 3",
            ),
            (
                "n = neural_network nodes [2, 2, 1] x [1, 0.5] edges [[[0.8, -0.4], [0.3, 0.9]], [[1, 1]]] count 3\nstep 1: draw n",
                "n's count is 3; it is a whole number from 0 to 2",
            ),
            (
                "n = neural_network nodes [2, 2, 1] x [1, 0.5] edges [[[0.8, -0.4], [0.3, 0.9]], [[1, 1]]] count -1\nstep 1: draw n",
                "n's count is -1; it is a whole number from 0 to 2",
            ),
            (
                "n = neural_network nodes [2, 2, 1] x [1, 0.5] edges [[[0.8, -0.4], [0.3, 0.9]], [[1, 1]]] count 1.5\nstep 1: draw n",
                "n's count is 1.5; it is a whole number from 0 to 2",
            ),
            (
                "k = dial 0 range 0..3 by 1\nn = neural_network nodes [2, 2, 1] x [1, 0.5] edges [[[0.8, -0.4], [0.3, 0.9]], [[1, 1]]] count k\nstep 1: draw n\nstep 2: walk k",
                "n's count reads k, which runs 0..3; a count runs 0 to 2",
            ),
            (
                "k = dial [a, b]\nn = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]] count k\nstep 1: draw n",
                "count takes a number or a number dial; k is of kind dial",
            ),
            (
                "w = dial 1 range 0..20\nn = neural_network nodes [2, 2, 1] x [10, 5] edges [[[w, 1], [1, 1]], [[1, 1]]]\nstep 1: draw n",
                "n's node values reach 120 at w = 10; keep every value under 100 in size",
            ),
            (
                "n = neural_network nodes [2, 1] x [60, 50] edges [[[1, 1]]]\nstep 1: draw n",
                "n's node values reach 110; keep every value under 100 in size",
            ),
            (
                "n = neural_network x [1, 0.5] edges [[[0.8, -0.4]]]\nstep 1: draw n",
                "neural_network needs the setting nodes",
            ),
            (
                "n = neural_network nodes [2, 1] edges [[[0.8, -0.4]]]\nstep 1: draw n",
                "neural_network needs the setting x",
            ),
            (
                "n = neural_network nodes [2, 1] x [1, 0.5]\nstep 1: draw n",
                "neural_network needs the setting edges",
            ),
            (
                "n = neural_network nodes 2..1 x [1, 0.5] edges [[[0.8, -0.4]]]\nstep 1: draw n",
                "nodes takes a list",
            ),
            (
                "n = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]] range 0..1\nstep 1: draw n",
                "range is not a setting of neural_network",
            ),
            (
                "g = graph nodes [a, b] edges [(a, b)]\nn = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]] on g\nstep 1: draw g\nstep 2: draw n",
                "on is not a setting of neural_network",
            ),
            (
                "n = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]]\nstep 1: draw net",
                "net is not declared; declare it before the steps",
            ),
            (
                "n = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]] below face\nstep 1: draw n",
                "face is not declared; declare it before this line",
            ),
            (
                "step 1: draw n\nn = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]]",
                "declarations and uses come before the first step",
            ),
            (
                "n = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]]\nstep 1: draw n then write n",
                "write applies to math, label, prose; n is of kind neural_network",
            ),
            (
                "n = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]]\nstep 1: draw n; pulse n",
                "pulse applies to point, label, math, prose, callout",
            ),
            (
                "n = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]]\nstep 1: draw n then turn n to 1",
                "turn applies to dial; n is of kind neural_network",
            ),
            (
                "n = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]]\nstep 1: draw n then walk n",
                "walk applies to dial; n is of kind neural_network",
            ),
            (
                "n = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]]\nstep 1: draw n then visit n, a",
                "visit applies to graph, pipeline, tree, grid, layers; n is of kind neural_network",
            ),
            (
                "n = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]]\np = point on n at 1\nstep 1: draw n; pop p",
                "n is of kind neural_network",
            ),
            (
                'n = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]] label "{w}"\nstep 1: draw n',
                "in braces write a free dial's name",
            ),
            (
                'n = neural_network nodes [2, 1] x [1, 0.5] edges [[[0.8, -0.4]]] label "see forward_pass()"\nstep 1: draw n',
                "reads like a source name or path",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "pie": Grown(
        role="block",
        examples=(
            'board side\nbudget = pie items [(rent, 900), (food, 450), (savings, 300), (transport, 150)] label "a monthly budget of 1800" in stage\nhalf = math "\\frac{900}{1800} = \\frac{1}{2}" in side\nstep 1: draw budget\nstep 2: highlight budget; write half',
            'whole = pie items [(everyone, 30)] label "the whole class"\nstep 1: draw whole',
            'week = pie items [(sleep, 56), (work, 40), (school, 20), (meals, 14), (travel, 10), (sport, 6), (screens, 14), (other, 8)] label "hours in a week"\nstep 1: draw week then highlight week',
            'coin = pie items [(heads, 0.5), (tails, 0.5)] label "a fair coin"\nstep 1: draw coin',
            'before = pie items [(cats, 12), (dogs, 8)] label "pets last year"\nafter = pie items [(cats, 12), (dogs, 8), (fish, 5)] label "pets this year" beside before\nnote = label "a new slice shrinks the rest" on after\nstep 1: draw before\nstep 2: draw after then write note',
        ),
        broken=(
            ("budget = pie items []\nstep 1: draw budget", "budget holds no slices"),
            (
                "budget = pie items [(a, 1), (b, 1), (c, 1), (d, 1), (e, 1), (f, 1), (g, 1), (h, 1), (k, 1)]\nstep 1: draw budget",
                "budget holds 9 slices; a pie holds at most 8",
            ),
            (
                "budget = pie items [rent, food]\nstep 1: draw budget",
                "budget's items are pairs of a name and a number",
            ),
            (
                "budget = pie items [(rent, 900, 1), (food, 450)]\nstep 1: draw budget",
                "budget's items are pairs of a name and a number",
            ),
            (
                "r = dial 900 range 0..1000\nbudget = pie items [(rent, r), (food, 450)]\nstep 1: draw budget",
                "budget's items are pairs of a name and a number",
            ),
            (
                "budget = pie items [(rent, 900), (rent, 450)]\nstep 1: draw budget",
                "budget names two slices rent; name each once",
            ),
            (
                "budget = pie items [(rent, 900), (food, 0)]\nstep 1: draw budget",
                "budget's slice food is 0; every slice needs a value above 0",
            ),
            (
                "budget = pie items [(rent, 900), (food, -50)]\nstep 1: draw budget",
                "budget's slice food is -50; every slice needs a value above 0",
            ),
            (
                'budget = pie label "a monthly budget"\nstep 1: draw budget',
                "pie needs the setting items",
            ),
            (
                "budget = pie items [(rent, 900), (food, 450)] range 0..1000\nstep 1: draw budget",
                "range is not a setting of pie",
            ),
            (
                "ax = axes x 0..1 y 0..1\nbudget = pie items [(rent, 900), (food, 450)] on ax\nstep 1: draw ax; draw budget",
                "on is not a setting of pie",
            ),
            (
                "budget = pie items [(rent, 900), (food, 450)]\nstep 1: draw budget; pop budget",
                "pop applies to point, body; budget is of kind pie",
            ),
            (
                "budget = pie items [(rent, 900), (food, 450)]\nstep 1: draw budget then write budget",
                "write applies to math, label, prose; budget is of kind pie",
            ),
            (
                "budget = pie items [(rent, 900), (food, 450)]\nstep 1: draw budget then turn budget to 0",
                "turn applies to dial; budget is of kind pie",
            ),
            (
                "budget = pie items [(rent, 900), (food, 450)]\nstep 1: draw budget; pulse budget",
                "pulse applies to point, label, math, prose, callout, box; budget is of kind pie",
            ),
            (
                'budget = pie items [(rent, 900), (food, 450)] below half\nhalf = math "\\frac{1}{2}"\nstep 1: draw budget',
                "half is not declared; declare it before this line",
            ),
            (
                "budget = pie items [(rent, 900), (food, 450)]\nstep 1: draw chart",
                "chart is not declared; declare it before the steps",
            ),
            (
                'budget = pie items [(rent, 900), (food, 450)] label "total {total}"\nstep 1: draw budget',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "tree": Grown(
        role="block",
        examples=(
            't = tree nodes [Rose, Ann, Tom, Lily, Sam, Kate] edges [(Rose, Ann), (Rose, Tom), (Ann, Lily), (Ann, Sam), (Tom, Kate)] label "three generations"\nstep 1: draw t\nstep 2: visit t, Ann',
            't = tree nodes [manager, analyst] edges [(manager, analyst)] label "reports to"\nstep 1: draw t',
            't = tree nodes [A, B, C, D, E, F, G, H, I, J, K, L, M, N, O] edges [(A, B), (A, C), (B, D), (B, E), (C, F), (C, G), (D, H), (D, I), (E, J), (E, K), (F, L), (F, M), (G, N), (G, O)] label "a full binary tree"\nstep 1: draw t\nstep 2: highlight t',
            't = tree nodes [animals, mammals, birds, carnivores, eagle, felids, canids, lion, tiger, wolf] edges [(animals, mammals), (animals, birds), (mammals, carnivores), (birds, eagle), (carnivores, felids), (carnivores, canids), (felids, lion), (felids, tiger), (canids, wolf)] label "five ranks"\nstep 1: draw t',
            'board side\np = tree nodes [S, NP, VP, Det, N, V, the, dog, barks] edges [(S, NP), (S, VP), (NP, Det), (NP, N), (VP, V), (Det, the), (N, dog), (V, barks)] label "the dog barks" in stage\nrule = prose "a sentence is a noun phrase then a verb phrase" in side\nstep 1: draw p\nstep 2: write rule',
            't = tree nodes [A, B, C, D, E] edges [(A, B), (A, C), (B, D), (B, E)] label "depth first"\nstep 1: draw t\nstep 2: visit t, A then visit t, B\nstep 3: visit t, D then visit t, E\nstep 4: visit t, C then highlight t',
            't = tree nodes [root, left, right, a, b, c, d, e, f] edges [(root, left), (root, right), (left, a), (right, b), (right, c), (right, d), (right, e), (right, f)] label "a wide fan"\nstep 1: draw t',
        ),
        broken=(
            (
                "t = tree nodes [a] edges []\nstep 1: draw t",
                "t holds 1 node; a tree holds 2 to 15",
            ),
            (
                "t = tree nodes [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] edges [(a, b), (a, c), (b, d), (b, e), (c, f), (c, g), (d, h), (d, i), (e, j), (e, k), (f, l), (f, m), (g, n), (g, o), (h, p)]\nstep 1: draw t",
                "t holds 16 nodes; a tree holds 2 to 15",
            ),
            (
                "t = tree nodes [1, 2] edges [(1, 2)]\nstep 1: draw t",
                "nodes holds names, such as [a, b]",
            ),
            (
                "t = tree nodes [a, b, a] edges [(a, b)]\nstep 1: draw t",
                "t names a twice; each node is named once",
            ),
            (
                "t = tree nodes [a, b] edges [(a, b, 5)]\nstep 1: draw t",
                "t's edge (a, b, 5) is not an edge; an edge is a pair of a parent and its child",
            ),
            (
                "t = tree nodes [a, b] edges [a, b]\nstep 1: draw t",
                "t's edge a is not an edge",
            ),
            (
                "t = tree nodes [a, b] edges [(a, d)]\nstep 1: draw t",
                "t's edge (a, d) names d, which is not one of its nodes; its nodes are a, b",
            ),
            (
                "t = tree nodes [a, b] edges [(a, b), (b, b)]\nstep 1: draw t",
                "joins b to itself",
            ),
            (
                "t = tree nodes [a, b] edges [(b, a)]\nstep 1: draw t",
                "t's edge (b, a) leads down to a, its root",
            ),
            (
                "t = tree nodes [a, b, c] edges [(a, b), (a, c), (b, c)]\nstep 1: draw t",
                "c has two parents in t, a and b",
            ),
            (
                "t = tree nodes [a, b] edges [(a, b), (a, b)]\nstep 1: draw t",
                "t joins a to b twice",
            ),
            (
                "t = tree nodes [a, b, c] edges [(a, b)]\nstep 1: draw t",
                "c hangs from no parent in t; give it an edge from its parent, as in (a, c)",
            ),
            (
                "t = tree nodes [a, b, c, d] edges [(a, b), (c, d), (d, c)]\nstep 1: draw t",
                "c is not below the root a of t; its parents run in a loop",
            ),
            (
                "t = tree nodes [a, b, c, d, e, f] edges [(a, b), (b, c), (c, d), (d, e), (e, f)]\nstep 1: draw t",
                "t is 6 levels deep; a tree holds at most 5 levels",
            ),
            (
                "t = tree nodes [r, a, b, c, d, e, f, g, h, i] edges [(r, a), (r, b), (r, c), (r, d), (r, e), (r, f), (r, g), (r, h), (r, i)]\nstep 1: draw t",
                "t has 9 nodes with no children; a tree holds at most 8",
            ),
            (
                "t = tree nodes [main, parse_args] edges [(main, parse_args)]\nstep 1: draw t",
                "reads like a source name or path",
            ),
            (
                "t = tree nodes [a, b]\nstep 1: draw t",
                "tree needs the setting edges",
            ),
            (
                "t = tree edges [(a, b)]\nstep 1: draw t",
                "tree needs the setting nodes",
            ),
            (
                "ax = axes x 0..4 y 0..4\nt = tree nodes [a, b] edges [(a, b)] on ax\nstep 1: draw t",
                "on is not a setting of tree",
            ),
            (
                "t = tree nodes [a, b] edges [(a, b)] in nowhere\nstep 1: draw t",
                "there is no region nowhere on this board",
            ),
            (
                "t = tree nodes [a, b] edges [(a, b)] align up\nstep 1: draw t",
                "align takes one of left, right, above, below",
            ),
            (
                't = tree nodes [a, b] edges [(a, b)] below m\nm = math "a + b"\nstep 1: draw t',
                "m is not declared; declare it before this line",
            ),
            (
                "t = tree nodes [a, b] edges [(a, b)]\nstep 1: pop t",
                "pop applies to point",
            ),
            (
                "t = tree nodes [a, b] edges [(a, b)]\nstep 1: draw t\nstep 2: visit t, c",
                "c is not a node of t; its nodes are a, b",
            ),
            (
                "t = tree nodes [a, b] edges [(a, b)]\nstep 1: draw t\nstep 2: visit t, a\nstep 3: visit t, a",
                "a is already visited in t",
            ),
            (
                "t = tree nodes [a, b] edges [(a, b)]\nstep 1: draw t then zoom t",
                "zoom applies to graph, containers; t is of kind tree",
            ),
            (
                't = tree nodes [a, b] edges [(a, b)] label "{depth}"\nstep 1: draw t',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight", "visit"),
    ),
    "bell_curve": Grown(
        role="pattern",
        examples=(
            'ax = axes x -3..3 y 0..0.5 label "standard normal"\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "mean - sd", end "mean + sd"\nstep 1: draw ax\nstep 2: arrive n\nstep 3: spread n\nstep 4: shade n\n',
            'ax = axes x 55..145 y 0..0.03 label "IQ scores"\nuse pattern bell_curve as iq with space ax, mean 100, sd 15, start "130", end "145"\nstep 1: draw ax; arrive iq\nstep 2: spread iq then shade iq\nstep 3: highlight iq_shade\n',
            'ax = axes x -3..3 y 0..0.5\nk = dial 1 range 1..3 by 1\nuse pattern bell_curve as band with space ax, mean 0, sd 1, start "-k", end "k"\nstep 1: draw ax; arrive band\nstep 2: spread band; shade band\nstep 3: walk k over clause\n',
            'ax = axes x -3..3 y 0..0.4\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-3", end "3"\nstep 1: draw ax; arrive n\nstep 2: spread n then shade n\n',
            'ax = axes x 0.2..0.8 y 0..7.9\nuse pattern bell_curve as w with space ax, mean 0.5, sd 0.1, start "0.2", end "mean - 2 * sd"\nstep 1: draw ax; arrive w\nstep 2: spread w then shade w\nstep 3: pulse w_top\n',
            'ax = axes x -2..2 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 1, sd 1, start "0", end "mean"\nstep 1: draw ax; arrive n\nstep 2: spread n\nstep 3: shade n\n',
        ),
        broken=(
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd 0, start "-1", end "1"\nstep 1: draw ax; arrive n\nstep 2: spread n\nstep 3: shade n\n',
                "sd of n is 0; a standard deviation is above 0, such as 1",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd -1, start "-1", end "1"\nstep 1: draw ax; arrive n\nstep 2: spread n\nstep 3: shade n\n',
                "sd of n is -1; a standard deviation is above 0, such as 1",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 2.5, sd 1, start "2", end "3"\nstep 1: draw ax; arrive n\nstep 2: spread n\nstep 3: shade n\n',
                "n marks 1.5 and 3.5, one sd either side of its mean, outside ax, whose x runs -3..3",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean -2.5, sd 1, start "-3", end "-2"\nstep 1: draw ax; arrive n\nstep 2: spread n\nstep 3: shade n\n',
                "n marks -3.5 and -1.5, one sd either side of its mean, outside ax, whose x runs -3..3",
            ),
            (
                'ax = axes x -3..3 y 0..0.35\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-1", end "1"\nstep 1: draw ax; arrive n\nstep 2: spread n\nstep 3: shade n\n',
                "n's peak, 0.399 at x = 0, rises above ax, whose y runs 0..0.35; run y from 0 to about 0.5",
            ),
            (
                'ax = axes x -3..3 y 0..0.85\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-1", end "1"\nstep 1: draw ax; arrive n\nstep 2: spread n\nstep 3: shade n\n',
                "n's peak, 0.399 at x = 0, fills under half the height of ax, whose y runs 0..0.85",
            ),
            (
                'ax = axes x -3..3 y 0.5..1\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-1", end "1"\nstep 1: draw ax; arrive n\nstep 2: spread n\nstep 3: shade n\n',
                "n's tails fall to y = 0, below ax, whose y runs 0.5..1; run y from 0 to about 0.5",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "1", end "-1"\nstep 1: draw ax; arrive n\nstep 2: spread n\nstep 3: shade n\n',
                "n_shade's from 1 is not left of its to -1",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "1", end "1"\nstep 1: draw ax; arrive n\nstep 2: spread n\nstep 3: shade n\n',
                "n_shade has no width; its from and to are both 1",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-3.5", end "1"\nstep 1: draw ax; arrive n\nstep 2: spread n\nstep 3: shade n\n',
                "n_shade's from -3.5 lies outside n_curve, whose x runs -3..3",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-1", end "mean + 4 * sd"\nstep 1: draw ax; arrive n\nstep 2: spread n\nstep 3: shade n\n',
                "n_shade's to 4 lies outside n_curve, whose x runs -3..3",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nk = dial 1 range 1..4 by 1\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-k", end "k"\nstep 1: draw ax; arrive n\nstep 2: spread n; shade n\nstep 3: walk k\n',
                "n_shade's from -4 lies outside n_curve, whose x runs -3..3, at k = 4",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with mean 0, sd 1, start "-1", end "1"\nstep 1: draw ax; arrive n\n',
                "pattern bell_curve needs the slot space",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, sd 1, start "-1", end "1"\nstep 1: draw ax; arrive n\n',
                "pattern bell_curve needs the slot mean",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, start "-1", end "1"\nstep 1: draw ax; arrive n\n',
                "pattern bell_curve needs the slot sd",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd 1, end "1"\nstep 1: draw ax; arrive n\n',
                "pattern bell_curve needs the slot start",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-1"\nstep 1: draw ax; arrive n\n',
                "pattern bell_curve needs the slot end",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-1", end "1", color warning\nstep 1: draw ax; arrive n\n',
                "color is not a slot of bell_curve; its slots are space, mean, sd, start, end",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\ng = plot "x" on ax\nuse pattern bell_curve as n with space g, mean 0, sd 1, start "-1", end "1"\nstep 1: draw ax; draw g; arrive n\n',
                "on takes a axes; g is of kind plot",
            ),
            (
                'nl = number_line x -3..3\nuse pattern bell_curve as n with space nl, mean 0, sd 1, start "-1", end "1"\nstep 1: draw nl; arrive n\n',
                "on takes a axes; nl is of kind number_line",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space "ax", mean 0, sd 1, start "-1", end "1"\nstep 1: draw ax; arrive n\n',
                "the slot space takes a name",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean "0", sd 1, start "-1", end "1"\nstep 1: draw ax; arrive n\n',
                "the slot mean takes a number",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\ns = dial 1 range 0.5..2\nuse pattern bell_curve as n with space ax, mean 0, sd s, start "-1", end "1"\nstep 1: draw ax; arrive n\n',
                "the slot sd takes a number",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start -1, end "1"\nstep 1: draw ax; arrive n\n',
                'the slot start takes an expression in double quotes, such as "2*x"',
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-1", end 1\nstep 1: draw ax; arrive n\n',
                'the slot end takes an expression in double quotes, such as "2*x"',
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-k", end "k"\nstep 1: draw ax; arrive n\n',
                "k is not a number dial, an iterate or a constant; declare it before this line",
            ),
            (
                'ax = axes x 0..6 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 3, sd 1, start "x - 1", end "4"\nstep 1: draw ax; arrive n\n',
                "x is not a number dial, an iterate or a constant; declare it before this line",
            ),
            (
                'use pattern bell_curve as n with space ax, mean 0, sd 1, start "-1", end "1"\nax = axes x -3..3 y 0..0.5\nstep 1: draw ax; arrive n\n',
                "ax is not declared; declare it before this line",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nn_top = math "x"\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-1", end "1"\nstep 1: draw ax; arrive n\n',
                "n_top, which use pattern bell_curve as n creates, is already a name",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-1", end "1"\nstep 1: draw ax; arrive n then widen n\n',
                "there is no motion widen",
            ),
            (
                'ax = axes x -3..3 y 0..0.5\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "-1", end "1"\nstep 1: draw ax; arrive n then pop n_shade\n',
                "pop applies to point, body; n_shade is of kind area_under",
            ),
        ),
        extends=None,
        applies=(),
    ),
    "free_body": Grown(
        role="pattern",
        examples=(
            'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: draw c_force1\nstep 3: draw c_force2\nstep 4: draw c_force3 then highlight c_force3\n',
            'ax = axes x -4..4 y -4..4 label "force in newtons"\nuse pattern free_body as lamp with space ax, f1 (0, -3), name1 "weight 3 N", f2 (-1.5, 1.5), name2 "left cord", f3 (1.5, 1.5), name3 "right cord"\nstep 1: draw ax; arrive lamp\nstep 2: act lamp\n',
            'board side\nax = axes x -5..5 y -5..5 label "force in newtons" in stage\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nfr = vector on ax to (-2, 0) label "friction 2 N" color primary\nnet = math "\\text{net force} = 3 - 2 = 1 \\text{ N}" in side\nstep 1: draw ax; arrive c\nstep 2: act c\nstep 3: draw fr\nstep 4: write net\n',
            'ax = axes x -4..4 y -2..2\nuse pattern free_body as b with space ax, f1 (4, 2), name1 "pull 4.5 N", f2 (-4, -2), name2 "drag 4.5 N", f3 (0, -2), name3 "weight 2 N"\nstep 1: draw ax; arrive b then act b\n',
            'ax = axes x -2..2 y -4..4\nuse pattern free_body as b with space ax, f1 (-2, 4), name1 "tension 4.5 N", f2 (2, -4), name2 "spring 4.5 N", f3 (0, -1), name3 "weight 1 N"\nstep 1: draw ax; arrive b then act b\n',
        ),
        broken=(
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "pattern free_body needs the slot space",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "pattern free_body needs the slot f1",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "pattern free_body needs the slot name1",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "pattern free_body needs the slot f2",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "pattern free_body needs the slot name2",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "pattern free_body needs the slot f3",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0)\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "pattern free_body needs the slot name3",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N", f4 (1, 1)\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "f4 is not a slot of free_body; its slots are space, f1, name1, f2, name2, f3, name3",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 4, name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "the slot f1 takes a tuple such as (a, b)",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 normal, f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "the slot name2 takes text in double quotes",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space "ax", f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "the slot space takes a name",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nramp = plot "x/2" on ax\nuse pattern free_body as c with space ramp, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "on takes a axes; ramp is of kind plot",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -6), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "c_force1's tip (0, -6) lies outside ax",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 6), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "c_force2's tip (0, 6) lies outside ax",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (6, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "c_force3's tip (6, 0) lies outside ax",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (-6, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "c_force3's tip (-6, 0) lies outside ax",
            ),
            (
                'ax = axes x 1..5 y -5..5\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 1), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "c_force1's tail (0, 0) lies outside ax",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (0, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "c_force3 has no length; its tip and tail are both (0, 0)",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4, 1), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "to takes two numbers such as (3, 1)",
            ),
            (
                'ax = axes x -5..5 y -2..2\nuse pattern free_body as c with space ax, f1 (0, -2), name1 "weight 4 N", f2 (0, 2), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "ax runs x -5..5 and y -2..2, so its units differ across and up and c's arrows are not to scale; keep the ranges of ax within 2:1",
            ),
            (
                'ax = axes x -2..2 y -5..5\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (2, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "ax runs x -2..2 and y -5..5, so its units differ across and up and c's arrows are not to scale; keep the ranges of ax within 2:1",
            ),
            (
                'use pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nax = axes x -5..5 y -5..5 label "force in newtons"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "ax is not declared; declare it before this line",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nc_mass = math "m"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "c_mass, which use pattern free_body as c creates, is already a name",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "the weight of the wooden crate pulled down by gravity is 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: act c\n',
                "c_force1's text has 60 characters; keep a label to 28",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c then shove c\n',
                "there is no motion shove",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c then act c; highlight c_force1; highlight c_force2\n',
                "keep 1 highlighted or accent object at a time",
            ),
            (
                'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c then walk c_mass\n',
                "walk applies to dial; c_mass is of kind body",
            ),
        ),
        extends=None,
        applies=(),
    ),
    "venn": Grown(
        role="block",
        examples=(
            'board side\npets = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), 5), (dogs, 9)] label "families with a pet" in stage\ntotal = math "17 + 14 - 5 = 26" in side\nstep 1: draw pets\nstep 2: write total',
            'n = venn nodes [even, prime, square] items [(even, "6, 8, 10"), (prime, "3, 5, 7"), (square, "1, 9"), ((even, prime), 2), ((even, square), 4), ((prime, square), "none"), ((even, prime, square), "none")] label "the numbers 1 to 10"\nstep 1: draw n then highlight n',
            'b = venn nodes [birds, flyers] items [(flyers, "bat, bee"), ((flyers, birds), "sparrow, eagle"), (birds, "penguin, ostrich")] label "animals"\nstep 1: draw b',
            'clubs = venn nodes [chess, choir, drama] items [(chess, "Ana"), (choir, "Ben"), (drama, "Cy"), ((chess, choir), "Dee"), ((chess, drama), "Eli"), ((choir, drama), "Fay"), ((chess, choir, drama), "Maximilian")] label "who is in which club"\nnote = label "one student is in all three" on clubs\nstep 1: draw clubs\nstep 2: write note',
            'chance = math "0.2 + 0.1 + 0.3 = 0.6"\np = venn nodes [rain, wind] items [(rain, 0.2), ((rain, wind), 0.1), (wind, 0.3)] label "chances on one day" beside chance\nstep 1: draw p\nstep 2: write chance',
        ),
        broken=(
            (
                "survey = venn nodes [cats] items [(cats, 12)]\nstep 1: draw survey",
                "survey holds 1 set; a venn holds 2 or 3",
            ),
            (
                "survey = venn nodes [a, b, c, d] items [(a, 1)]\nstep 1: draw survey",
                "survey holds 4 sets; a venn holds 2 or 3",
            ),
            (
                "survey = venn nodes [1, 2] items [(cats, 12)]\nstep 1: draw survey",
                "nodes holds names, such as [cats, dogs]",
            ),
            (
                "survey = venn nodes [cats, cats] items [(cats, 12)]\nstep 1: draw survey",
                "survey names two sets cats; name each once",
            ),
            (
                "survey = venn nodes [cats, dogs] items [(cats, 12), (dogs, 9)]\nstep 1: draw survey",
                "survey leaves out the region (cats, dogs); items gives each of its 3 regions once",
            ),
            (
                "survey = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), 5), (dogs, 9), ((dogs, cats), 1)]\nstep 1: draw survey",
                "survey gives the region (cats, dogs) twice; give each region once",
            ),
            (
                "survey = venn nodes [cats, dogs] items [(cats, 12), ((cats, fish), 5), (dogs, 9)]\nstep 1: draw survey",
                "survey's region (cats, fish) names fish, which is not one of its sets cats, dogs",
            ),
            (
                "survey = venn nodes [cats, dogs] items [(cats, 12), ((cats, cats), 5), (dogs, 9)]\nstep 1: draw survey",
                "survey's region (cats, cats) names cats twice",
            ),
            (
                "survey = venn nodes [cats, dogs] items [cats, dogs]\nstep 1: draw survey",
                "survey's items are pairs of a region and what it holds",
            ),
            (
                "survey = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), 5, 1), (dogs, 9)]\nstep 1: draw survey",
                "survey's items are pairs of a region and what it holds",
            ),
            (
                "k = dial 5 range 0..10\nsurvey = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), k), (dogs, 9)]\nstep 1: draw survey",
                "survey's items are pairs of a region and what it holds",
            ),
            (
                'survey = venn nodes [cats, dogs] items [(cats, ""), ((cats, dogs), 5), (dogs, 9)]\nstep 1: draw survey',
                "survey's region cats says nothing; give it a number or text",
            ),
            (
                'survey = venn nodes [birds, flyers] items [(birds, "penguin, ostrich!"), ((birds, flyers), "eagle"), (flyers, "bat")]\nstep 1: draw survey',
                "a region's text in a venn of 2 sets holds at most 16 characters",
            ),
            (
                'survey = venn nodes [chess, choir, drama] items [(chess, "Ana"), (choir, "Ben"), (drama, "Cy"), ((chess, choir), "Dee"), ((chess, drama), "Eli"), ((choir, drama), "Fay"), ((chess, choir, drama), "Maximiliana")]\nstep 1: draw survey',
                "a region's text in a venn of 3 sets holds at most 10 characters",
            ),
            (
                'survey = venn nodes [cats, dogs] items [(cats, "load_file.py"), ((cats, dogs), 5), (dogs, 9)]\nstep 1: draw survey',
                "reads like a source name or path",
            ),
            (
                "survey = venn items [(cats, 12), ((cats, dogs), 5), (dogs, 9)]\nstep 1: draw survey",
                "venn needs the setting nodes",
            ),
            (
                "survey = venn nodes [cats, dogs]\nstep 1: draw survey",
                "venn needs the setting items",
            ),
            (
                "survey = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), 5), (dogs, 9)] range 0..10\nstep 1: draw survey",
                "range is not a setting of venn",
            ),
            (
                "ax = axes x 0..1 y 0..1\nsurvey = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), 5), (dogs, 9)] on ax\nstep 1: draw ax; draw survey",
                "on is not a setting of venn",
            ),
            (
                "survey = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), 5), (dogs, 9)]\nstep 1: draw survey; pop survey",
                "pop applies to point, body; survey is of kind venn",
            ),
            (
                "survey = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), 5), (dogs, 9)]\nstep 1: draw survey then write survey",
                "write applies to math, label, prose; survey is of kind venn",
            ),
            (
                "survey = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), 5), (dogs, 9)]\nstep 1: draw survey then turn survey to 0",
                "turn applies to dial; survey is of kind venn",
            ),
            (
                "survey = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), 5), (dogs, 9)]\nstep 1: draw survey; pulse survey",
                "pulse applies to point, label, math, prose, callout, box; survey is of kind venn",
            ),
            (
                'survey = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), 5), (dogs, 9)] below half\nhalf = math "\\frac{1}{2}"\nstep 1: draw survey',
                "half is not declared; declare it before this line",
            ),
            (
                "survey = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), 5), (dogs, 9)]\nstep 1: draw chart",
                "chart is not declared; declare it before the steps",
            ),
            (
                'survey = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), 5), (dogs, 9)] label "total {total}"\nstep 1: draw survey',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "unit_circle": Grown(
        role="pattern",
        examples=(
            'ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0..0.927\npyth = math "\\cos^2 \\theta + \\sin^2 \\theta = 1" beside ax\nstep 1: draw ax; arrive u\nstep 2: reach u\nstep 3: across u\nstep 4: rise u\nstep 5: write pyth\n',
            "ax = axes x -1..1 y -1..1\nuse pattern unit_circle as u with space ax, cosine -0.8, sine -0.6, angle 0..3.785\nstep 1: draw ax; arrive u\nstep 2: reach u\nstep 3: across u; rise u\n",
            "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.8, sine -0.6, angle 0..5.64\nstep 1: draw ax; arrive u\nstep 2: reach u\nstep 3: across u then rise u\n",
            "ax = axes x -2..2 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine -0.5, sine 0.866, angle 0..2.094\nstep 1: draw ax; arrive u\nstep 2: reach u\nstep 3: across u; rise u then highlight u_sin_leg\n",
            "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.995, sine 0.1, angle 0..0.1\nstep 1: draw ax; arrive u\nstep 2: reach u then across u then rise u\n",
        ),
        broken=(
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with cosine 0.6, sine 0.8, angle 0..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "pattern unit_circle needs the slot space",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, sine 0.8, angle 0..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "pattern unit_circle needs the slot cosine",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, angle 0..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "pattern unit_circle needs the slot sine",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "pattern unit_circle needs the slot angle",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0..0.927, radius 1\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "radius is not a slot of unit_circle; its slots are space, cosine, sine, angle",
            ),
            (
                'ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space "ax", cosine 0.6, sine 0.8, angle 0..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u\n',
                "the slot space takes a name",
            ),
            (
                'ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine "0.6", sine 0.8, angle 0..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u\n',
                "the slot cosine takes a number",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine (0.8, 0), angle 0..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "the slot sine takes a number",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0.927\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "the slot angle takes a range such as 0..1",
            ),
            (
                'ax = axes x -1.5..1.5 y -1.5..1.5\nf = plot "x" on ax\nuse pattern unit_circle as u with space f, cosine 0.6, sine 0.8, angle 0..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u\n',
                "on takes a axes; f is of kind plot",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.6, angle 0..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "cosine 0.6 and sine 0.6 of u are no point of the unit circle: cosine^2 + sine^2 is 0.72, not 1",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 1.2, sine 0.8, angle 0..0.588\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "cosine 1.2 and sine 0.8 of u are no point of the unit circle: cosine^2 + sine^2 is 2.08, not 1",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0..0.5\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "angle of u is 0..0.5; the radius to (0.6, 0.8) turns 0..0.927 from the positive x axis",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0.2..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "angle of u is 0.2..0.927; the radius to (0.6, 0.8) turns 0..0.927 from the positive x axis",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.8, sine -0.6, angle 0..0.6435\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "angle of u is 0..0.6435; the radius to (0.8, -0.6) turns 0..5.640 from the positive x axis",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.8, sine -0.6, angle -0.6435..0\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "angle of u is -0.6435..0; the radius to (0.8, -0.6) turns 0..5.640 from the positive x axis",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0.927..0\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "u_arc's range 0.927..0 needs its low below its high",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0, sine 1, angle 0..1.571\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "u_cos_leg has no length; its tip and tail are both (0, 0)",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 1, sine 0, angle 0..6.283\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "u_sin_leg has no length; its tip and tail are both (1, 0)",
            ),
            (
                "ax = axes x -0.8..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "u_circle's curve leaves ax at t = 0.4, whose x runs -0.8..1.5 and y -1.5..1.5",
            ),
            (
                "ax = axes x -1.5..0.9 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "u_circle's curve leaves ax at t = 0, whose x runs -1.5..0.9 and y -1.5..1.5",
            ),
            (
                "use pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0..0.927\nax = axes x -1.5..1.5 y -1.5..1.5\nstep 1: draw ax; arrive u\nstep 2: reach u\n",
                "ax is not declared; declare it before this line",
            ),
            (
                'ax = axes x -1.5..1.5 y -1.5..1.5\nu_arc = math "x"\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u\n',
                "u_arc, which use pattern unit_circle as u creates, is already a name",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0..0.927\nstep 1: draw ax; arrive u then reach u\n",
                "step 1 brings in u_circle, u_arc; bring in at most 1 major object a step",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u then spin u\n",
                "there is no motion spin",
            ),
            (
                "ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0..0.927\nstep 1: draw ax; arrive u\nstep 2: reach u then pop u_radius\n",
                "pop applies to point",
            ),
        ),
        extends=None,
        applies=(),
    ),
    "balance": Grown(
        role="block",
        examples=(
            'board side\nk = dial 3 range 0..3 by 1\ns = balance left [(x, 1, 4), (1, k)] right [(1, "4 + k")] label "both sides weigh the same" in stage\neq = math "x + 3 = 7" in side\ndone = math "x = 4" below eq\nstep 1: draw s\nstep 2: write eq\nstep 3: turn k to 0 then write done',
            's = balance left [(5, 1)] right [(2, 2)] label "5 grams against 4"\nstep 1: draw s',
            'w = dial 2 range 0..6\ns = balance left [(x, 2, w), (1, 1)] right [(1, 5), (2, 0)] label "2x + 1 against 5"\nstep 1: draw s\nstep 2: turn w to 0\nstep 3: turn w to 6',
            's = balance left [(pear, 3, 150), (plum, 3, 50), (fig, 3, 40), (10, 3)] right [(500, 1), (100, 3), (20, 4), (5, 4)] label "fruit against weights"\nstep 1: draw s then highlight s',
            's = balance left [(CH4, 1, 16), (O2, 2, 32)] right [(CO2, 1, 44), (H2O, 2, 18)] label "mass in equals mass out"\nstep 1: draw s',
            'k = dial 0 range 0..4 by 1\ns = balance left [(x, 2, 3), (1, "4 - k")] right [(1, "10 - k")] label "take the same from both"\nstep 1: draw s\nstep 2: walk k',
            's = balance left [(x, 1, 6)] right [(1, 4)]\nnote = label "x > 4" on s\nstep 1: draw s\nstep 2: write note',
        ),
        broken=(
            (
                "s = balance left [] right [(1, 2)]\nstep 1: draw s",
                "s's left pan holds nothing; left lists 1 to 4 kinds of box",
            ),
            (
                "s = balance left [(1, 2)] right [(1, 1), (2, 1), (3, 1), (4, 1), (5, 1)]\nstep 1: draw s",
                "s's right pan holds 5 kinds of box; at most 4",
            ),
            (
                "s = balance left [(1, 13)] right [(1, 2)]\nstep 1: draw s",
                "s's left pan holds 13 boxes; at most 12",
            ),
            (
                "k = dial 0 range 0..13 by 1\ns = balance left [(1, 1)] right [(1, k)]\nstep 1: draw s\nstep 2: walk k",
                "s's right pan holds 13 boxes at k = 13; at most 12",
            ),
            (
                "s = balance left [(1, -1)] right [(1, 2)]\nstep 1: draw s",
                "a count is never below 0",
            ),
            (
                'k = dial 0 range 0..5 by 1\ns = balance left [(1, "4 - k")] right [(1, 2)]\nstep 1: draw s\nstep 2: walk k',
                "at k = 5; a count is never below 0",
            ),
            (
                "s = balance left [(1, 2.5)] right [(1, 2)]\nstep 1: draw s",
                "a count is a whole number",
            ),
            (
                "s = balance left [(-3, 1)] right [(1, 2)]\nstep 1: draw s",
                "s's box -3 weighs -3; a weight is never below 0",
            ),
            (
                "s = balance left [(x, 1, -2)] right [(1, 2)]\nstep 1: draw s",
                "s's box x weighs -2; a weight is never below 0",
            ),
            (
                "w = dial 1 range -2..4\ns = balance left [(x, 1, w)] right [(1, 2)]\nstep 1: draw s",
                "s's box x weighs -2 at w = -2; a weight is never below 0",
            ),
            (
                "s = balance left [3, 4] right [(1, 2)]\nstep 1: draw s",
                "s's left pan holds pairs of a number and how many",
            ),
            (
                's = balance left [("x", 1, 4)] right [(1, 2)]\nstep 1: draw s',
                "s's left pan holds pairs of a number and how many",
            ),
            (
                "s = balance left [(1, 2)] right [(1, 2, 3, 4)]\nstep 1: draw s",
                "s's right pan holds pairs of a number and how many",
            ),
            (
                "s = balance left [(3, 1, 4)] right [(1, 2)]\nstep 1: draw s",
                "a number box weighs its own number",
            ),
            (
                "s = balance left [(x, 1)] right [(1, 2)]\nstep 1: draw s",
                "s's box x needs its weight, as in (x, 1, 4)",
            ),
            (
                "s = balance left [(x, 1, 4)] right [(x, 1, 5)]\nstep 1: draw s",
                "s weighs x as 4 and as 5; a box weighs the same on both pans",
            ),
            (
                "s = balance left [(apple, 1, 4)] right [(1, 2)]\nstep 1: draw s",
                "s's box apple has 5 characters; a box holds at most 4",
            ),
            (
                "s = balance left [(12345, 1)] right [(1, 2)]\nstep 1: draw s",
                "s's box 12345 has 5 characters; a box holds at most 4",
            ),
            (
                "s = balance left [(1, n)] right [(1, 2)]\nstep 1: draw s",
                "n is not a number dial, an iterate or a constant",
            ),
            (
                "s = balance left [(1, k)] right [(1, 2)]\nk = dial 0 range 0..3 by 1\nstep 1: draw s\nstep 2: walk k",
                "k is not a number dial, an iterate or a constant; declare it before this line",
            ),
            (
                "s = balance right [(1, 2)]\nstep 1: draw s",
                "balance needs the setting left",
            ),
            (
                "s = balance left [(1, 2)]\nstep 1: draw s",
                "balance needs the setting right",
            ),
            (
                "s = balance left [(1, 2)] right [(1, 2)] range 0..10\nstep 1: draw s",
                "range is not a setting of balance",
            ),
            (
                "ax = axes x 0..1 y 0..1\ns = balance left [(1, 2)] right [(1, 2)] on ax\nstep 1: draw ax; draw s",
                "on is not a setting of balance",
            ),
            (
                "s = balance left [(1, 2)] right [(1, 2)]\nstep 1: draw s; pop s",
                "pop applies to point, body; s is of kind balance",
            ),
            (
                "s = balance left [(1, 2)] right [(1, 2)]\nstep 1: draw s then write s",
                "write applies to math, label, prose; s is of kind balance",
            ),
            (
                "s = balance left [(1, 2)] right [(1, 2)]\nstep 1: draw s then turn s to 0",
                "turn applies to dial; s is of kind balance",
            ),
            (
                "s = balance left [(1, 2)] right [(1, 2)]\nstep 1: draw s; pulse s",
                "pulse applies to point, label, math, prose, callout, box; s is of kind balance",
            ),
            (
                's = balance left [(1, 2)] right [(1, 2)] below eq\neq = math "x + 3 = 7"\nstep 1: draw s',
                "eq is not declared; declare it before this line",
            ),
            (
                "s = balance left [(1, 2)] right [(1, 2)]\nstep 1: draw scale",
                "scale is not declared; declare it before the steps",
            ),
            (
                's = balance left [(x, 1, 4)] right [(1, 4)] label "x is {x}"\nstep 1: draw s',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "grid": Grown(
        role="block",
        examples=(
            'maze = grid items ["S.#...", "..#.#.", "#...#.", "###..G"] label "shortest path"\nstep 1: draw maze\nstep 2: visit maze, a1 then visit maze, b1 then visit maze, b2\nstep 3: visit maze, b3 then visit maze, c3 then visit maze, d3\nstep 4: visit maze, d4 then visit maze, e4 then visit maze, f4',
            'one = grid items [[7]] label "one cell"\nstep 1: draw one',
            'big = grid items ["S....#....", ".##..#.##.", ".#...#..#.", ".#.###..#.", "...#....#.", "##.#.##.#.", "...#..#...", ".###..###.", ".....#....", "####.#...G"] label "a larger maze"\nstep 1: draw big\nstep 2: visit big, a1 then visit big, a2 then visit big, a3',
            'p = grid items [[BB, Bb], [Bb, bb]] x [B, b] y [B, b] label "Bb crossed with Bb"\nstep 1: draw p\nstep 2: highlight p',
            'dice = grid items [[2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 7, 8], [4, 5, 6, 7, 8, 9], [5, 6, 7, 8, 9, 10], [6, 7, 8, 9, 10, 11], [7, 8, 9, 10, 11, 12]] x [1, 2, 3, 4, 5, 6] y [1, 2, 3, 4, 5, 6] label "sum of two dice"\nstep 1: draw dice\nstep 2: visit dice, f1 then visit dice, e2 then visit dice, d3\nstep 3: visit dice, c4 then visit dice, b5 then visit dice, a6',
            'heat = grid items [[0.1, 0.3, 0.6], [0.2, 0.5, 0.9], [0.4, 0.7, 1]] range 0..1 label "warmth across a plate"\nstep 1: draw heat',
            'now = grid items [".....", "..#..", "..#..", "..#..", "....."] label "generation 1"\nlater = grid items [".....", ".....", ".###.", ".....", "....."] label "generation 2" beside now\nstep 1: draw now\nstep 2: draw later',
            'ways = grid items [[1, 1, 1, 1], [1, 2, 3, 4], [1, 3, 6, 10]] label "paths to each square"\nstep 1: draw ways\nstep 2: visit ways, b2 then visit ways, c2 then visit ways, d2\nstep 3: visit ways, b3 then visit ways, c3 then visit ways, d3',
            'chess = grid items ["#.#.#.#.", ".#.#.#.#", "#.#.#.#.", ".#.#.#.#", "#.#.#.#.", ".#.#.#.#", "#.#.#.#.", ".#.#.#.#"] label "a chessboard"\nstep 1: draw chess',
            'board side\nmaze = grid items ["S..#", ".#..", "...G"] label "a small maze" in stage\nrule = prose "a path steps only to a neighbouring open square" in side\nstep 1: draw maze\nstep 2: write rule\nstep 3: visit maze, a1 then visit maze, b1',
        ),
        broken=(
            (
                "g = grid items []\nstep 1: draw g",
                "g holds no rows; a grid holds 1 to 10 rows",
            ),
            (
                'g = grid items [".", ".", ".", ".", ".", ".", ".", ".", ".", ".", "."]\nstep 1: draw g',
                "g holds 11 rows; at most 10",
            ),
            (
                'g = grid items ["...........", "..........."]\nstep 1: draw g',
                "g holds 11 columns; at most 10",
            ),
            (
                "g = grid items [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]]\nstep 1: draw g",
                "g holds 11 columns; at most 10",
            ),
            (
                'g = grid items [""]\nstep 1: draw g',
                "row 1 of g holds no cells",
            ),
            (
                "g = grid items [[1], []]\nstep 1: draw g",
                "row 2 of g holds no cells",
            ),
            (
                'g = grid items ["S..#", "..G"]\nstep 1: draw g',
                "row 2 of g holds 3 cells; each row holds as many cells as the first, 4",
            ),
            (
                'g = grid items ["S..#", ".x.G"]\nstep 1: draw g',
                "row 2 of g holds x; a map writes . for an open cell, # for a wall, S for the start, G for the goal",
            ),
            (
                'g = grid items ["S..#", [1, 2, 3, 4]]\nstep 1: draw g',
                "every row of g takes one form: all maps in quoted text or all lists",
            ),
            (
                "g = grid items [1, 2]\nstep 1: draw g",
                'each row is a map in quoted text, such as "S..#", or a list of cells, such as [1, 2]',
            ),
            (
                "g = grid items [(1, 2), (3, 4)]\nstep 1: draw g",
                'each row is a map in quoted text, such as "S..#", or a list of cells, such as [1, 2]',
            ),
            (
                'g = grid items ["S..S", "...G"]\nstep 1: draw g',
                "g holds 2 cells marked S; a map has one start at most",
            ),
            (
                'g = grid items ["S..G", "...G"]\nstep 1: draw g',
                "g holds 2 cells marked G; a map has one goal at most",
            ),
            (
                "g = grid items [[12345, 1]]\nstep 1: draw g",
                "a grid's cell holds at most 4 characters; a1 holds 12345, 5",
            ),
            (
                "g = grid items [[1, apple]]\nstep 1: draw g",
                "a grid's cell holds at most 4 characters; b1 holds apple, 5",
            ),
            (
                'g = grid items [["ab", 1]]\nstep 1: draw g',
                "a grid's cells in a list row are numbers or names, such as 3 or Bb",
            ),
            (
                "g = grid items [[1, 2], [3, 4]] range 1..0\nstep 1: draw g",
                "g's range 1..0 needs its low below its high",
            ),
            (
                'g = grid items ["S..#", "...G"] range 0..1\nstep 1: draw g',
                "g's rows are maps; range shades the cells of list rows by their numbers",
            ),
            (
                "g = grid items [[1, a], [3, 4]] range 0..4\nstep 1: draw g",
                "g's cell b1, a, is not a number; range shades cells by their numbers",
            ),
            (
                "g = grid items [[1, 2], [3, 5]] range 0..4\nstep 1: draw g",
                "g's cell b2, 5, is outside its range 0..4",
            ),
            (
                "g = grid items [[1, 2], [3, 4]] range 4\nstep 1: draw g",
                "range takes a range such as 0..1",
            ),
            (
                "g = grid items [[1, 2], [3, 4]] x [a, b, c]\nstep 1: draw g",
                "g's x gives 3 column headers; it has 2 columns",
            ),
            (
                "g = grid items [[1, 2], [3, 4]] y [a]\nstep 1: draw g",
                "g's y gives 1 row headers; it has 2 rows",
            ),
            (
                "g = grid items [[1, 2], [3, 4]] x [apple, b]\nstep 1: draw g",
                "a header is a number or a name of at most 4 characters, such as 1 or B",
            ),
            (
                'g = grid items [[1, 2], [3, 4]] x ["a", "b"]\nstep 1: draw g',
                "a header is a number or a name",
            ),
            (
                "g = grid items [[1, 2], [3, 4]] x 3\nstep 1: draw g",
                "x takes a list such as [a, b]",
            ),
            (
                'g = grid label "a maze"\nstep 1: draw g',
                "grid needs the setting items",
            ),
            (
                "g = grid items 4\nstep 1: draw g",
                "items takes a list such as [a, b]",
            ),
            (
                'g = grid items ["S..#", ".#..", "...G"]\nstep 1: draw g\nstep 2: visit g, d1',
                "d1 is a wall of g; visit marks an open cell",
            ),
            (
                'g = grid items ["S..#", ".#..", "...G"]\nstep 1: draw g\nstep 2: visit g, e1',
                "e1 is not a cell of g; its cells run from a1 to d3, a column letter then a row number",
            ),
            (
                'g = grid items ["S..#", ".#..", "...G"]\nstep 1: draw g\nstep 2: visit g, a4',
                "a4 is not a cell of g",
            ),
            (
                'g = grid items ["S..#", ".#..", "...G"]\nstep 1: draw g\nstep 2: visit g, a1\nstep 3: visit g, a1',
                "a1 is already visited in g; visit marks a cell only once",
            ),
            (
                'g = grid items ["S..#", ".#..", "...G"]\nstep 1: draw g\nstep 2: visit g',
                "visit takes two targets",
            ),
            (
                'ax = axes x 0..3 y 0..3\ng = grid items ["S..#", "...G"] on ax\nstep 1: draw g',
                "on is not a setting of grid",
            ),
            (
                'ax = axes x 0..3 y 0..3\ng = grid items ["S..#", "...G"] of ax\nstep 1: draw g',
                "of is not a setting of grid",
            ),
            (
                'ax = axes x 0..3 y 0..3\ng = grid items ["S..#", "...G"] between (ax, ax)\nstep 1: draw g',
                "between is not a setting of grid",
            ),
            (
                'g = grid items ["S..#", "...G"] in nowhere\nstep 1: draw g',
                "there is no region nowhere on this board",
            ),
            (
                'g = grid items ["S..#", "...G"] align up\nstep 1: draw g',
                "align takes one of left, right, above, below",
            ),
            (
                'g = grid items ["S..#", "...G"] below m\nm = math "a + b"\nstep 1: draw g',
                "m is not declared; declare it before this line",
            ),
            (
                'g = grid items ["S..#", "...G"]\nstep 1: draw h',
                "h is not declared; declare it before the steps",
            ),
            (
                'g = grid items ["S..#", "...G"]\nstep 1: pop g',
                "pop applies to point",
            ),
            (
                'g = grid items ["S..#", "...G"]\nstep 1: draw g then enqueue g, a1',
                "enqueue applies to queue",
            ),
            (
                'g = grid items ["S..#", "...G"]\nstep 1: write g',
                "write applies to math, label, prose; g is of kind grid",
            ),
            (
                'g = grid items ["S..#", "...G"]\nstep 1: draw g then zoom g',
                "zoom applies to graph, containers; g is of kind grid",
            ),
            (
                'g = grid items ["S..#", "...G"] label "{moves}"\nstep 1: draw g',
                "in braces write a free dial's name",
            ),
            (
                'g = grid items ["S..#", "...G"] live\nstep 1: draw g',
                "a grid is never live",
            ),
            (
                'g = grid ["S..#", "...G"]\nstep 1: draw g',
                "a grid takes no value before its settings",
            ),
        ),
        extends=None,
        applies=("draw", "highlight", "visit"),
    ),
    "layers": Grown(
        role="block",
        examples=(
            'earth = layers rings items [(crust, 35, "thin solid rock"), (mantle, 2885, "hot slowly flowing rock"), (outer_core, 2270, "liquid iron and nickel"), (inner_core, 1216, "solid iron")] label "inside the Earth"\nstep 1: draw earth\nstep 2: visit earth, outer_core',
            'sea = layers items [(sunlit, 200, "light reaches here"), (dark, 3800, "no sunlight")] label "the open ocean"\nstep 1: draw sea',
            'cliff = layers items [(soil, 2), (sandstone, 30), (shale, 12), (limestone, 40), (coal, 3), (siltstone, 15), (mudstone, 8), (granite, 25)] label "rock strata in a cliff"\nstep 1: draw cliff then highlight cliff\nstep 2: visit cliff, coal',
            'board side\nstack = layers items [application, transport, internet, link] label "internet protocol layers" in side align left\nnote = prose "each layer only talks to the layers next to it" in stage\nstep 1: draw stack\nstep 2: write note',
            'sun = layers rings items [(corona, "outer atmosphere"), photosphere, (convective_zone, "hot gas rises"), (radiative_zone, "light seeps out"), core] label "inside the Sun"\nstep 1: draw sun\nstep 2: visit sun, core',
        ),
        broken=(
            (
                "sea = layers items []\nstep 1: draw sea",
                "layers hold 2 to 8 layers; sea has 0",
            ),
            (
                "sea = layers items [sunlit]\nstep 1: draw sea",
                "layers hold 2 to 8 layers; sea has 1",
            ),
            (
                "sea = layers items [a1, a2, a3, a4, a5, a6, a7, a8, a9]\nstep 1: draw sea",
                "layers hold 2 to 8 layers; sea has 9",
            ),
            (
                "sea = layers items [200, 3800]\nstep 1: draw sea",
                "sea's items are layers, each a name",
            ),
            (
                'sea = layers items [("sunlit", 200), ("dark", 3800)]\nstep 1: draw sea',
                "sea's items are layers, each a name",
            ),
            (
                'sea = layers items [(sunlit, "light", 200), (dark, "no light", 3800)]\nstep 1: draw sea',
                "then its thickness, a quoted note or both",
            ),
            (
                "sea = layers items [(sunlit, 200, 300), (dark, 3800)]\nstep 1: draw sea",
                "then its thickness, a quoted note or both",
            ),
            (
                "sea = layers items [sunlit, sunlit]\nstep 1: draw sea",
                "sea names two layers sunlit; name each once",
            ),
            (
                "sea = layers items [(sunlit, 0), (dark, 3800)]\nstep 1: draw sea",
                "sea's layer sunlit is 0 thick; a thickness is above 0",
            ),
            (
                "sea = layers items [(sunlit, -5), (dark, 3800)]\nstep 1: draw sea",
                "sea's layer sunlit is -5 thick; a thickness is above 0",
            ),
            (
                "sea = layers items [(sunlit, 200), dark]\nstep 1: draw sea",
                "sea gives sunlit a thickness but not dark; give every layer one or none",
            ),
            (
                'sea = layers items [(sunlit, "warm water where light reaches"), dark]\nstep 1: draw sea',
                "a layer's note holds at most 24 characters",
            ),
            (
                "sea = layers cones items [sunlit, dark]\nstep 1: draw sea",
                "layers are drawn as bands or rings; write layers bands or layers rings, not layers cones",
            ),
            (
                'sea = layers label "the open ocean"\nstep 1: draw sea',
                "layers needs the setting items",
            ),
            (
                "ax = axes x 0..3 y 0..2\nsea = layers items [sunlit, dark] on ax\nstep 1: draw ax; draw sea",
                "on is not a setting of layers",
            ),
            (
                "ax = axes x 0..3 y 0..2\nsea = layers items [sunlit, dark] of ax\nstep 1: draw ax; draw sea",
                "of is not a setting of layers",
            ),
            (
                'sea = layers items [sunlit, dark]\nbest = callout "warm" on sea at sunlit\nstep 1: draw sea; draw best',
                "sea is of kind layers",
            ),
            (
                "sea = layers items [sunlit, dark]\nstep 1: pop sea",
                "pop applies to point, body; sea is of kind layers",
            ),
            (
                "sea = layers items [sunlit, dark]\nstep 1: write sea",
                "write applies to math, label, prose; sea is of kind layers",
            ),
            (
                "sea = layers items [sunlit, dark]\nstep 1: draw sea then visit sea, shallow",
                "shallow is not a layer of sea; its layers are sunlit, dark",
            ),
            (
                "sea = layers items [sunlit, dark]\nstep 1: draw sea then visit sea, dark\nstep 2: visit sea, dark",
                "dark is already marked in sea; visit marks a layer only once",
            ),
            (
                'sea = layers items [sunlit, dark] below w\nw = math "w = 0.2"\nstep 1: draw sea',
                "w is not declared; declare it before this line",
            ),
            (
                "sea = layers items [sunlit, dark]\nstep 1: draw chart",
                "chart is not declared; declare it before the steps",
            ),
            (
                'sea = layers items [sunlit, dark] label "depth {d}"\nstep 1: draw sea',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight", "visit"),
    ),
    "part_bar": Grown(
        role="block",
        examples=(
            'board side\ntrip = part_bar items [(walk, 12), (bus, 10), (cycle, 8, "?")] of "30 pupils" in stage\nrest = math "30 - 12 - 10 = 8" in side\nstep 1: draw trip\nstep 2: write rest',
            'w = part_bar items [(whole, 1)] label "one whole"\nstep 1: draw w',
            'year = part_bar items [(winter, 1), (winter, 1), (winter, 1), (spring, 1), (spring, 1), (spring, 1), (summer, 1), (summer, 1), (summer, 1), (autumn, 1), (autumn, 1), (autumn, 1)] of "a year of months"\nstep 1: draw year',
            'cards = part_bar items [(Ann, [(unit, 5)]), (Ben, [(unit, 5), (unit, 5)]), (Cy, [(unit, 5), (unit, 5), (unit, 5)]), (Dee, [(unit, 5), (unit, 5), (unit, 5), (unit, 5)])] of "50 cards"\nstep 1: draw cards then highlight cards',
            'sweets = part_bar items [(eaten, 8), (eaten, 8), (eaten, 8), (left, 8), (left, 8)] of "40 sweets" label "three fifths eaten"\nstep 1: draw sweets',
            'share = math "48 \\div 4 = 12"\nc = part_bar items [(Ann, [(unit, 12, "?")]), (Sam, [(unit, 12, "?"), (unit, 12, "?"), (unit, 12, "?")])] of "48 stickers" below share\nstep 1: write share\nstep 2: draw c',
        ),
        broken=(
            (
                "tape = part_bar items []\nstep 1: draw tape",
                "tape holds no parts; items lists each part as a name and its value",
            ),
            (
                "tape = part_bar items [(a, 1), (a, 1), (a, 1), (a, 1), (a, 1), (a, 1), (a, 1), (a, 1), (a, 1), (a, 1), (a, 1), (a, 1), (a, 1)]\nstep 1: draw tape",
                "tape holds 13 parts; a bar holds at most 12",
            ),
            (
                "tape = part_bar items [(A, [(unit, 1)]), (B, [(unit, 1)]), (C, [(unit, 1)]), (D, [(unit, 1)]), (E, [(unit, 1)])]\nstep 1: draw tape",
                "tape stacks 5 bars; a part bar stacks at most 4",
            ),
            (
                "tape = part_bar items [(Ann, []), (Sam, [(unit, 3)])]\nstep 1: draw tape",
                "tape's bar Ann holds no parts; give it at least one",
            ),
            (
                "tape = part_bar items [(Ann, [(unit, 1)]), (Sam, [(unit, 1), (unit, 1), (unit, 1), (unit, 1), (unit, 1), (unit, 1), (unit, 1), (unit, 1), (unit, 1), (unit, 1), (unit, 1), (unit, 1), (unit, 1)])]\nstep 1: draw tape",
                "tape's bar Sam holds 13 parts; a bar holds at most 12",
            ),
            (
                "tape = part_bar items [(rent, 900), (Ann, [(unit, 12)])]\nstep 1: draw tape",
                "tape's items are parts, each a name and its value",
            ),
            (
                "tape = part_bar items [rent, food]\nstep 1: draw tape",
                "tape's items are parts, each a name and its value",
            ),
            (
                "k = dial 5 range 0..10\ntape = part_bar items [(rent, k), (food, 5)]\nstep 1: draw tape",
                "tape's items are parts, each a name and its value",
            ),
            (
                "tape = part_bar items [(rent, 900), (rest, 300, 5)]\nstep 1: draw tape",
                "tape's items are parts, each a name and its value",
            ),
            (
                'tape = part_bar items [(rent, 900, "?", 1)]\nstep 1: draw tape',
                "tape's items are parts, each a name and its value",
            ),
            (
                "tape = part_bar items [(Ann, [(unit, 1)]), (Ann, [(unit, 2)])]\nstep 1: draw tape",
                "tape names two bars Ann; name each once",
            ),
            (
                "tape = part_bar items [(Maximiliana, [(unit, 1)]), (Sam, [(unit, 2)])]\nstep 1: draw tape",
                "tape's bar Maximiliana has a name of 11 characters; a bar's name holds at most 10",
            ),
            (
                "tape = part_bar items [(rent, 900), (food, 0)]\nstep 1: draw tape",
                "tape's part food is 0; every part needs a value above 0",
            ),
            (
                "tape = part_bar items [(rent, 900), (food, -5)]\nstep 1: draw tape",
                "tape's part food is -5; every part needs a value above 0",
            ),
            (
                "tape = part_bar items [(a, 1), (b, 1), (c, 1), (d, 1), (e, 1)]\nstep 1: draw tape",
                "tape names 5 kinds of part, a, b, c, d, e; a part bar colours at most 4",
            ),
            (
                "tape = part_bar items [(transport_and_food, 1)]\nstep 1: draw tape",
                "tape's part transport_and_food has a name of 18 characters; a part's name holds at most 16",
            ),
            (
                "tape = part_bar items [(rent, 1234567)]\nstep 1: draw tape",
                "tape's part rent writes 1234567, 7 characters; a value holds at most 6",
            ),
            (
                'tape = part_bar items [(rent, 12), (rest, 8, "")]\nstep 1: draw tape',
                "tape's part rest has nothing over it",
            ),
            (
                'tape = part_bar items [(rent, 12), (rest, 8, "how many?")]\nstep 1: draw tape',
                "the text over a part holds at most 8 characters; 'how many?' holds 9",
            ),
            (
                'tape = part_bar items [(rent, 12), (rest, 8, "load.py")]\nstep 1: draw tape',
                "reads like a source name or path",
            ),
            (
                'tape = part_bar items [(rent, 12), (rest, 8)] of "a year of months!"\nstep 1: draw tape',
                "of holds at most 16 characters; 'a year of months!' holds 17",
            ),
            (
                'tape = part_bar items [(rent, 12), (rest, 8)] of "read_file"\nstep 1: draw tape',
                "reads like a source name or path",
            ),
            (
                "tape = part_bar items [(rent, 900), (tip, 10)]\nstep 1: draw tape",
                "tip is 10, 1% of the longest bar, and its text needs 10%. The value is the lesson's figure and stays",
            ),
            (
                "tape = part_bar items [(rent, 50), (savings_fund, 10), (food, 40)]\nstep 1: draw tape",
                "savings_fund takes 10% of the longest bar, and its name needs 35%. The figure stays and the name is never cut to a letter",
            ),
            (
                'tape = part_bar of "30 pupils"\nstep 1: draw tape',
                "part_bar needs the setting items",
            ),
            (
                "tape = part_bar items [(rent, 12), (rest, 8)] range 0..20\nstep 1: draw tape",
                "range is not a setting of part_bar",
            ),
            (
                "ax = axes x 0..1 y 0..1\ntape = part_bar items [(rent, 12), (rest, 8)] on ax\nstep 1: draw ax; draw tape",
                "on is not a setting of part_bar",
            ),
            (
                "tape = part_bar items [(rent, 12), (rest, 8)]\nstep 1: draw tape; pop tape",
                "pop applies to point, body; tape is of kind part_bar",
            ),
            (
                "tape = part_bar items [(rent, 12), (rest, 8)]\nstep 1: draw tape then write tape",
                "write applies to math, label, prose; tape is of kind part_bar",
            ),
            (
                "tape = part_bar items [(rent, 12), (rest, 8)]\nstep 1: draw tape then turn tape to 0",
                "turn applies to dial; tape is of kind part_bar",
            ),
            (
                "tape = part_bar items [(rent, 12), (rest, 8)]\nstep 1: draw tape; pulse tape",
                "pulse applies to point, label, math, prose, callout, box; tape is of kind part_bar",
            ),
            (
                "tape = part_bar items [(rent, 12), (rest, 8)]\nstep 1: draw tape then visit tape, rent",
                "visit applies to graph, pipeline, tree, grid, layers; tape is of kind part_bar",
            ),
            (
                'tape = part_bar items [(rent, 12), (rest, 8)] below half\nhalf = math "\\frac{1}{2}"\nstep 1: draw tape',
                "half is not declared; declare it before this line",
            ),
            (
                "tape = part_bar items [(rent, 12), (rest, 8)]\nstep 1: draw chart",
                "chart is not declared; declare it before the steps",
            ),
            (
                'tape = part_bar items [(rent, 12), (rest, 8)] label "total {total}"\nstep 1: draw tape',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "shape": Grown(
        role="block",
        examples=(
            'board side\nk = dial 1 range 0..5\nabc = shape [(0, 0), (6, 0), (k, 3)] nodes [A, B, C] items [lengths, angles, height] label "C slides parallel to AB" in stage\ntotal = math "A + B + C = 180" in side\nstep 1: draw abc\nstep 2: turn k to 3\nstep 3: write total',
            "t = shape [3, 4, 5]\nstep 1: draw t",
            'oct = shape [(2, 0), (4, 0), (6, 2), (6, 4), (4, 6), (2, 6), (0, 4), (0, 2)] nodes [P1, P2, P3, P4, P5, P6, P7, P8] items [lengths, angles, ticks, shade] label "a square with its corners cut off"\nstep 1: draw oct',
            'roof = shape [6, 5, 5] nodes [A, B, C] items [lengths, angles, height, ticks, shade] label "an isosceles roof truss"\nstep 1: draw roof then highlight roof',
            'plan = shape [(0, 0), (6, 0), (6, 3), (3, 3), (3, 5), (0, 5)] items [lengths, shade] label "an L-shaped floor plan in metres"\narea = math "6 \\times 3 + 3 \\times 2 = 24" below plan\nstep 1: draw plan\nstep 2: write area',
            'run = dial 4 range 3..5\nrise = dial 3 range 2..4\nramp = shape [(0, 0), (4, 0), (run, rise)] nodes [A, B, C] items [lengths, angles] label "a ramp"\nstep 1: draw ramp\nstep 2: turn rise to 2\nstep 3: turn run to 5',
            "board side\nsmall = shape [3, 4, 5] nodes [A, B, C] items [lengths, angles] in stage\nbig = shape [6, 8, 10] nodes [D, E, F] items [lengths, angles] in side\nstep 1: draw small\nstep 2: draw big",
        ),
        broken=(
            (
                'abc = shape "triangle"\nstep 1: draw abc',
                "value takes a list such as [a, b]",
            ),
            (
                "abc = shape\nstep 1: draw abc",
                "shape needs",
            ),
            (
                "abc = shape [(0, 0), (4, 0)]\nstep 1: draw abc",
                "abc has 2 corners; a shape has 3 to 8",
            ),
            (
                "abc = shape [(0, 0), (1, 0), (2, 1), (2, 2), (1, 3), (0, 3), (-1, 2), (-1, 1), (-0.5, 0.5)]\nstep 1: draw abc",
                "abc has 9 corners; a shape has 3 to 8",
            ),
            (
                "abc = shape [(0, 0), (4, 0), 4]\nstep 1: draw abc",
                "abc takes its corners as pairs",
            ),
            (
                "abc = shape [(0, 0), (4, 0), (4, 3, 1)]\nstep 1: draw abc",
                "abc takes its corners as pairs",
            ),
            (
                'abc = shape [(0, 0), (4, 0), (4, "3")]\nstep 1: draw abc',
                "abc takes its corners as pairs",
            ),
            (
                "abc = shape [3, 4]\nstep 1: draw abc",
                "abc gives 2 side lengths; sides make a triangle of 3",
            ),
            (
                "abc = shape [3, 4, 5, 6]\nstep 1: draw abc",
                "abc gives 4 side lengths; sides make a triangle of 3",
            ),
            (
                "abc = shape [3, 0, 5]\nstep 1: draw abc",
                "abc's side 0 is no length; each is above 0",
            ),
            (
                "abc = shape [1, 2, 5]\nstep 1: draw abc",
                "abc's sides 1, 2 and 5 close no triangle",
            ),
            (
                "abc = shape [(0, 0), (4, 0), (0, 0)]\nstep 1: draw abc",
                "abc's corners 1 and 3 are both at (0, 0)",
            ),
            (
                "abc = shape [(0, 0), (4, 0), (0, 3), (4, 3)]\nstep 1: draw abc",
                "abc's sides 2 and 4 cross; list the corners in order round the shape",
            ),
            (
                "abc = shape [(0, 0), (2, 0), (4, 0), (2, 3)]\nstep 1: draw abc",
                "abc's corner 2 is a straight 180 degrees; leave it out",
            ),
            (
                "abc = shape [(0, 0), (10, 0), (10, 1)]\nstep 1: draw abc",
                "abc's corner 1 is 5.7 degrees; each corner is at least 15 and at most 345",
            ),
            (
                "abc = shape [(0, 0), (5, 0), (5, 5), (4.6, 5)]\nstep 1: draw abc",
                "abc's side 3 is 0.4 long, under a tenth of its longest side, 6.79",
            ),
            (
                "abc = shape [(0, 0), (4, 0), (k, 3)]\nk = dial 1 range 0..4\nstep 1: draw abc",
                "k is not declared; declare it before this line",
            ),
            (
                "ax = axes x 0..4 y 0..4\nabc = shape [(0, 0), (4, 0), (ax, 3)]\nstep 1: draw abc",
                "a corner of abc takes numbers or number dials; ax is of kind axes",
            ),
            (
                "k = dial [a, b]\nabc = shape [(0, 0), (4, 0), (k, 3)]\nstep 1: draw abc",
                "a corner of abc takes numbers or number dials; k is no number dial",
            ),
            (
                "k = dial 1 range 0..2\nabc = shape [(k, 0), (4, 0), (k, 3)]\nstep 1: draw abc",
                "dials move corners 1 and 3 of abc; a dial may move one corner",
            ),
            (
                "k = dial 4 range 3..5\nabc = shape [(0, 0), (4, 0), (k, 3), (0, 3)]\nstep 1: draw abc",
                "a dial moves a corner of abc, which has 4 corners; only a triangle's corner may move",
            ),
            (
                "k = dial 1 range 0.2..4\nabc = shape [(0, 0), (4, 0), (2, k)]\nstep 1: draw abc",
                "abc's corner 1 is 5.7 degrees when k is 0.2",
            ),
            (
                "k = dial 2 range 0..2\nabc = shape [(0, 0), (4, 0), (2, k)]\nstep 1: draw abc",
                "abc's corner 1 is 0.0 degrees when k is 0",
            ),
            (
                "k = dial 1 range -3..3\nabc = shape [(0, 0), (6, 0), (3, k)]\nstep 1: draw abc",
                "abc's corner 3 lies on one side of the line through the other two when k is -3",
            ),
            (
                "abc = shape [(0, 0), (4, 0), (4, 3)] nodes [A, B]\nstep 1: draw abc",
                "abc names 2 corners and has 3; nodes names each corner once",
            ),
            (
                "abc = shape [(0, 0), (4, 0), (4, 3)] nodes [A, B, A]\nstep 1: draw abc",
                "abc names two corners A; name each once",
            ),
            (
                'abc = shape [(0, 0), (4, 0), (4, 3)] nodes ["A", B, C]\nstep 1: draw abc',
                "nodes holds names, such as [A, B, C]",
            ),
            (
                "abc = shape [(0, 0), (4, 0), (4, 3)] nodes [A, B, Apex]\nstep 1: draw abc",
                "a corner's name holds at most 3 characters; 'Apex' holds 4",
            ),
            (
                "abc = shape [(0, 0), (4, 0), (4, 3)] items [lengths, area]\nstep 1: draw abc",
                "there is no mark area; the marks are lengths, angles, height, ticks and shade",
            ),
            (
                "abc = shape [(0, 0), (4, 0), (4, 3)] items [angles, angles]\nstep 1: draw abc",
                "abc marks angles twice; mark each once",
            ),
            (
                "abc = shape [(0, 0), (4, 0), (4, 3), (0, 3)] items [height]\nstep 1: draw abc",
                "height marks a triangle's height; abc has 4 corners",
            ),
            (
                'abc = shape [(0, 0), (4, 0), (4, 3)] items ["lengths"]\nstep 1: draw abc',
                "items holds marks, any of lengths, angles",
            ),
            (
                "ax = axes x 0..4 y 0..4\nabc = shape [(0, 0), (4, 0), (4, 3)] on ax\nstep 1: draw abc",
                "on is not a setting of shape",
            ),
            (
                "abc = shape [(0, 0), (4, 0), (4, 3)]\nstep 1: draw abc\nstep 2: pop abc",
                "pop applies to point",
            ),
            (
                "step 1: draw abc\nabc = shape [(0, 0), (4, 0), (4, 3)]",
                "declarations and uses come before the first step",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "stack": Grown(
        role="block",
        examples=(
            'board side\ncalls = stack items [main] names [(main, "answer = ?"), (fact3, "n = 3"), (fact2, "n = 2"), (fact1, "n = 1")] label "call stack" in stage\nrule = math "n! = n \\times (n - 1)!" in side\nstep 1: draw calls; write rule\nstep 2: push calls, fact3\nstep 3: push calls, fact2 then push calls, fact1\nstep 4: pop_top calls\nstep 5: pop_top calls then pop_top calls',
            'edits = stack items [] label "undo history"\nstep 1: draw edits\nstep 2: push edits, typed then push edits, bolded\nstep 3: pop_top edits',
            'path = stack items [a, b, c, d, e, f, g, h] label "depth-first path"\nstep 1: draw path\nstep 2: pop_top path then highlight path',
            'calls = stack items [main] names [(main, "lo = 10, hi = 99"), (search, "lo = 55, hi = 99")] label "call stack"\nstep 1: draw calls\nstep 2: push calls, search',
            'open = stack items [] label "open brackets"\nstep 1: draw open; push open, round then push open, square\nstep 2: pop_top open\nstep 3: pop_top open',
            'calls = stack items [main] label "call stack"\nnote = label "the newest call is on top" on calls\nstep 1: draw calls; push calls, walk\nstep 2: write note',
        ),
        broken=(
            (
                "s = stack items [a, b, c, d, e, f, g, h, i]\nstep 1: draw s",
                "s holds 9 items; a stack holds at most 8",
            ),
            (
                "s = stack items [a, b, c, d, e, f, g, h]\nstep 1: draw s then push s, i",
                "s would hold 9 items; a stack holds at most 8",
            ),
            (
                "s = stack items []\nstep 1: draw s then pop_top s",
                "s is empty, so there is no top item to take off",
            ),
            (
                "s = stack items [a]\nstep 1: draw s; pop_top s\nstep 2: pop_top s",
                "s is empty, so there is no top item to take off",
            ),
            (
                "s = stack items [1, 2]\nstep 1: draw s",
                "items holds names, such as [a, b]",
            ),
            (
                "s = stack items [a] names [(a, 3)]\nstep 1: draw s",
                "s's names are pairs of a box and the values it holds",
            ),
            (
                's = stack items [a] names [a, "x = 1"]\nstep 1: draw s',
                "s's names are pairs of a box and the values it holds",
            ),
            (
                's = stack items [a] names [(a, "x = 1", "y = 2")]\nstep 1: draw s',
                "s's names are pairs of a box and the values it holds",
            ),
            (
                's = stack items [a] names [(a, "x = 1"), (a, "x = 2")]\nstep 1: draw s',
                "s gives the box a its values twice; give each box once",
            ),
            (
                's = stack items [a] names [(a, " ")]\nstep 1: draw s',
                "s's box a holds no values; leave it out of names instead",
            ),
            (
                's = stack items [main] names [(main, "lo = 10, hi = 100")]\nstep 1: draw s',
                "a box's values in a stack hold at most 16 characters",
            ),
            (
                's = stack items [main] names [(main, "load_file.py")]\nstep 1: draw s',
                "reads like a source name or path",
            ),
            (
                's = stack items [main] names [(fact2, "n = 2")]\nstep 1: draw s; push s, fact3',
                "s's names gives values to fact2, which it never holds",
            ),
            (
                's = stack label "calls"\nstep 1: draw s',
                "stack needs the setting items",
            ),
            (
                "s = stack items [a] range 0..10\nstep 1: draw s",
                "range is not a setting of stack",
            ),
            (
                "ax = axes x 0..1 y 0..1\ns = stack items [a] on ax\nstep 1: draw ax; draw s",
                "on is not a setting of stack",
            ),
            (
                "s = stack items [a]\nstep 1: draw s; pop s",
                "pop applies to point, body; s is of kind stack",
            ),
            (
                "s = stack items [a]\nstep 1: draw s; enqueue s, b",
                "enqueue applies to queue; s is of kind stack",
            ),
            (
                "s = stack items [a]\nstep 1: draw s; dequeue s",
                "dequeue applies to queue; s is of kind stack",
            ),
            (
                "s = stack items [a]\nstep 1: draw s; visit s, a",
                "visit applies to graph, pipeline, tree, grid, layers; s is of kind stack",
            ),
            (
                "s = stack items [a]\nstep 1: draw s then write s",
                "write applies to math, label, prose; s is of kind stack",
            ),
            (
                "s = stack items [a]\nstep 1: draw s then turn s to 0",
                "turn applies to dial; s is of kind stack",
            ),
            (
                "s = stack items [a]\nstep 1: draw s; pulse s",
                "pulse applies to point, label, math, prose, callout, box; s is of kind stack",
            ),
            (
                "s = stack items [a]\nstep 1: draw s; push s",
                "push takes two targets: an object, then one of its items",
            ),
            (
                's = stack items [a] below half\nhalf = math "\\frac{1}{2}"\nstep 1: draw s',
                "half is not declared; declare it before this line",
            ),
            (
                "s = stack items [a]\nstep 1: draw calls",
                "calls is not declared; declare it before the steps",
            ),
            (
                's = stack items [a] label "depth {depth}"\nstep 1: draw s',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "push": Grown(
        role="motion",
        examples=(
            "s = stack items [main]\nstep 1: draw s\nstep 2: push s, fact2",
            "s = stack items []\nstep 1: draw s; push s, a then push s, b then push s, c",
        ),
        broken=(
            (
                "q = queue items [a]\nstep 1: draw q; push q, b",
                "push applies to stack; q is of kind queue",
            ),
            (
                "s = stack items [a]\nstep 1: draw s; push s",
                "push takes two targets: an object, then one of its items",
            ),
            (
                "s = stack items [a]\nstep 1: draw s; push s, b, c",
                "push takes two targets: an object, then one of its items",
            ),
            (
                "s = stack items [a]\nstep 1: draw s; push t, b",
                "t is not declared; declare it before the steps",
            ),
            (
                "s = stack items [a, b, c, d, e, f, g]\nstep 1: draw s; push s, h then push s, i",
                "s would hold 9 items; a stack holds at most 8",
            ),
        ),
    ),
    "pop_top": Grown(
        role="motion",
        examples=(
            "s = stack items [main, fact3]\nstep 1: draw s\nstep 2: pop_top s",
            "s = stack items [a, b]\nstep 1: draw s\nstep 2: pop_top s then pop_top s then push s, c",
        ),
        broken=(
            (
                "q = queue items [a]\nstep 1: draw q; pop_top q",
                "pop_top applies to stack; q is of kind queue",
            ),
            (
                "s = stack items [a]\nstep 1: draw s; pop_top s then pop_top s",
                "s is empty, so there is no top item to take off",
            ),
            (
                "s = stack items [a]\nstep 1: draw s; pop_top",
                "pop_top needs a target, one of: stack",
            ),
            (
                "s = stack items [a]\nstep 1: draw s; pop_top t",
                "t is not declared; declare it before the steps",
            ),
        ),
    ),
    "curve_crossing": Grown(
        role="pattern",
        examples=(
            'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax\nstep 2: arrive be\nstep 3: join be\nstep 4: mark be\nstep 5: walk fixed over clause\n',
            'ax = axes x 0..8 y 0..8 names ("quantity", "price")\na = dial 5.5 range 5.5..10 by 1.5 live\ndemand = plot "a - x" on ax label "demand"\nsupply = plot "1 + 0.5 * x" on ax label "supply"\nuse pattern curve_crossing as m with first demand, second supply, meet "(a - 1) / 1.5", caption "equilibrium ({x}, {y})"\nstep 1: draw ax; arrive m\nstep 2: join m\nstep 3: mark m\nstep 4: turn a to 10 over clause\n',
            'ax = axes x 0..4 y 0..12 names ("time in s", "position in m")\ng = dial 1 range 1..4 by 1\nwalker = plot "2 * x" on ax label "walker"\nrunner = plot "12 - g * x" on ax label "runner"\nuse pattern curve_crossing as w with first walker, second runner, meet "12 / (2 + g)", caption "they meet ({x}, {y})"\nstep 1: draw ax; arrive w\nstep 2: join w then mark w\nstep 3: walk g over clause\n',
            'ax = axes x 0..2 y 0..4\nc = dial 1 range 0..4 live\nf = plot "x^2" on ax label "y = x^2" color accent\nh = plot "c" on ax label "y = c" color warning\nuse pattern curve_crossing as q with first f, second h, meet "sqrt(c)", caption "({x}, {y})"\nstep 1: draw ax; arrive q\nstep 2: join q; mark q\nstep 3: turn c to 0 over clause\nstep 4: turn c to 4 over clause\n',
            'ax = axes x -2..2 y -1.5..1.5\nk = dial 0 range -0.9..0.9 live\nwave = plot "sin(x)" on ax x -1.5..1.5 label "sin x" color accent\nflat = plot "k" on ax label "level" color warning\nuse pattern curve_crossing as s with first wave, second flat, meet "asin(k)", caption "x = {x}"\nstep 1: draw ax; arrive s\nstep 2: join s then mark s\nstep 3: walk k over clause\n',
            'ax = axes x -4..4 y -4..4\np = plot "2 * x - 1" on ax label "y = 2x - 1" color accent\nr = plot "2 - x" on ax label "y = 2 - x" color warning\nuse pattern curve_crossing as e with first p, second r, meet "1", caption "solution ({x}, {y})"\nstep 1: draw ax; arrive e\nstep 2: join e\nstep 3: mark e\n',
        ),
        broken=(
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "pattern curve_crossing needs the slot first",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "pattern curve_crossing needs the slot second",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "pattern curve_crossing needs the slot meet",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "pattern curve_crossing needs the slot caption",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "break-even ({x}, {y})", color warning\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "color is not a slot of curve_crossing; its slots are first, second, meet, caption",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet fixed, caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                'the slot meet takes an expression in double quotes, such as "2*x"',
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first "10 * x", second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "the slot first takes a name",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second 4, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "the slot second takes a name",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption x\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "the slot caption takes text in double quotes",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first ax, second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax\nstep 2: draw revenue\nstep 3: draw cost\nstep 4: mark be\n',
                'be_cross sits on axes, so at takes a pair such as "(1, 2)"',
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nv = vector on ax to (3, 4)\nuse pattern curve_crossing as be with first revenue, second v, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: draw v\nstep 3: draw cost\nstep 4: mark be\n',
                "second of be is v, of kind vector; it names a plot",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second revenue, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: mark be\nstep 3: walk fixed\n',
                "first and second of be are both revenue; name two plots",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nbx = axes x 0..10 y 0..100 below ax\nother = plot "fixed + 4 * x" on bx\nuse pattern curve_crossing as be with first revenue, second other, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: draw bx; join be\nstep 3: mark be\n',
                "first of be is on ax and second on bx; both curves share one axes",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 5", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "meet of be is 6, where revenue and cost are 60 and 54; they cross at x = 5",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 10 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "they do not cross where x runs 0..10",
            ),
            (
                'ax = axes x 0..10 y 0..60 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "be crosses at (6.125, 61.25) at fixed = 36.75, outside where x runs 0..10 and y 0..60",
            ),
            (
                'ax = axes x 0..7 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "be crosses at (7.25, 72.5) at fixed = 43.5, outside where x runs 0..7 and y 0..100",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax x 0..6 label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "be crosses at (6.125, 61.25) at fixed = 36.75, outside where x runs 0..6 and y 0..100",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "slope {slope}"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "the label of be_cross shows {slope}; in braces write x, y or a free dial's name",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "the point where the money coming in covers the money going out"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "be_readout's text has 62 characters; keep a label to 28 and say the rest aloud",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be\nstep 4: turn fixed to 60\n',
                "fixed runs 30.0 to 48.0; 60.0 is outside it",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "revenue is not declared; declare it before this line",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nbe_cross = math "x"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then walk fixed\n',
                "be_cross, which use pattern curve_crossing as be creates, is already a name",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax\nstep 2: arrive be then join be\nstep 3: mark be\n',
                "step 2 brings in revenue, cost; bring in at most 1 major object a step",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then slide be\n',
                "there is no motion slide",
            ),
            (
                'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax; arrive be\nstep 2: join be\nstep 3: mark be then pop be_readout\n',
                "pop applies to point, body; be_readout is of kind label",
            ),
        ),
        extends=None,
        applies=(),
    ),
    "particle_box": Grown(
        role="block",
        examples=(
            't = dial 0 range 0..48 by 0.05\ngas = particle_box items [(oxygen, 40), (nitrogen, 40)] at t wall 4 count "wall hits" label "two gases mixing"\nstep 1: draw gas\nstep 2: walk t',
            't = dial 0 range 0..15 by 0.05\nk = dial 0 range 0..200 by 1\ncrowd = particle_box items [(air, k)] at t rate 3 label "up to 200 dots"\nstep 1: draw crowd\nstep 2: walk k; walk t',
            's = particle_box items [(atom, 1)] at 0 rate 0.25 capacity 0.3 label "one atom"\nstep 1: draw s',
            't = dial 0 range 0..40 by 0.05\nv = dial 1 range 0.5..1\ngas = particle_box items [(air, 60)] at t capacity v count "wall hits" label "squeeze the gas"\nstep 1: draw gas\nstep 2: turn v to 0.5\nstep 3: walk t',
            't = dial 0 range 0..48 by 0.05\ntown = particle_box items [(well, 79), (sick, 1)] at t react (sick, well, sick) label "an infection spreads"\nstep 1: draw town\nstep 2: walk t then highlight town',
            't = dial 0 range 0..40 by 0.05\nflask = particle_box items [(acid, 30), (base, 30), (salt, 0)] at t react (acid, base, salt) label "acid meets base"\nstep 1: draw flask\nstep 2: walk t',
            't = dial 0 range 0..30 by 0.05\nglass = particle_box items [(water, 120), (pollen, 1)] at t trail pollen label "a random walk"\nstep 1: draw glass\nstep 2: walk t',
            'h = dial 0 range 0..2 by 0.01\nt = dial 0 range 0..20 by 0.05\nice = particle_box items [(water, 48)] at t phase h label "ice melts, then boils"\nstep 1: draw ice\nstep 2: walk h; walk t',
            'board side\nheat = dial 0.25 range 0.25..3\nt = dial 0 range 0..12 by 0.05\nair = particle_box items [(N2, 30), (O2, 10), (Ar, 2)] at t rate heat phase 2 label "air warms" in stage\nnote = prose "hotter gas, faster dots" in side\nstep 1: draw air\nstep 2: turn heat to 3\nstep 3: walk t then write note',
        ),
        broken=(
            (
                "t = dial 0 range 0..48\ngas = particle_box items [(air, 20)] at t\nstep 1: draw gas\nstep 2: turn t to 48",
                "gas's dots would jump: turn t moves the fastest dot",
            ),
            (
                "h = dial 1 range 1..3\nt = dial 0 range 0..10 by 0.05\ngas = particle_box items [(air, 20)] at t rate h\nstep 1: draw gas\nstep 2: walk t\nstep 3: turn h to 3",
                "gas's dots would jump: turn h moves the fastest dot",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [] at t\nstep 1: draw gas",
                "gas holds no groups; items lists 1 to 3",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(a, 1), (b, 1), (c, 1), (d, 1)] at t\nstep 1: draw gas",
                "gas holds 4 groups; at most 3",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [10, 20] at t\nstep 1: draw gas",
                "gas's items are pairs of a name and a count",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 10), (air, 20)] at t\nstep 1: draw gas",
                "gas names two groups air; name each once",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 150), (helium, 51)] at t\nstep 1: draw gas",
                "gas shows 201 dots; at most 200 in all",
            ),
            (
                "t = dial 0 range 0..10\nk = dial 0 range 0..201 by 1\ngas = particle_box items [(air, k)] at t\nstep 1: draw gas\nstep 2: turn k to 201",
                "gas shows 201 dots at k = 201; at most 200 in all",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, -1)] at t\nstep 1: draw gas",
                "a count is never below 0",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 2.5)] at t\nstep 1: draw gas",
                "a count is a whole number",
            ),
            (
                "gas = particle_box items [(air, 20)] at -1\nstep 1: draw gas",
                "gas's at is -1; it runs 0 to 100",
            ),
            (
                "gas = particle_box items [(air, 20)] at 101\nstep 1: draw gas",
                "gas's at is 101; it runs 0 to 100",
            ),
            (
                "t = dial 0 range 0..120\ngas = particle_box items [(air, 20)] at t\nstep 1: draw gas",
                "gas's at reads t, which runs 0..120, past 0..100",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t rate 0.2\nstep 1: draw gas",
                "gas's rate is 0.2; it runs 0.25 to 3",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t rate 3.5\nstep 1: draw gas",
                "gas's rate is 3.5; it runs 0.25 to 3",
            ),
            (
                "t = dial 0 range 0..10\nh = dial 1 range 0.1..2\ngas = particle_box items [(air, 20)] at t rate h\nstep 1: draw gas",
                "gas's rate reads h, which runs 0.1..2, past 0.25..3",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t capacity 0.2\nstep 1: draw gas",
                "gas's capacity is 0.2; it runs 0.3 to 1",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t capacity 1.2\nstep 1: draw gas",
                "gas's capacity is 1.2; it runs 0.3 to 1",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t phase -0.5\nstep 1: draw gas",
                "gas's phase is -0.5; it runs 0 to 2",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t phase 2.5\nstep 1: draw gas",
                "gas's phase is 2.5; it runs 0 to 2",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t wall 5\nstep 1: draw gas",
                "gas's wall parts two groups, one on each side; it holds 1",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(a, 5), (b, 5)] at t wall -1\nstep 1: draw gas",
                "gas's wall lifts at -1; at 0 or later",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(sick, 1), (well, 9)] at t react (sick, fine, sick)\nstep 1: draw gas",
                "gas's react names fine, which is not one of its groups sick, well",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(sick, 1), (well, 9)] at t react (sick, sick, well)\nstep 1: draw gas",
                "gas's react meets sick with itself",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(sick, 1), (well, 9)] at t react (sick, well)\nstep 1: draw gas",
                "gas's react is three groups (a, b, c)",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t trail pollen\nstep 1: draw gas",
                "gas's trail names pollen, which is not one of its groups air",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(a, 5), (b, 5)] at t wall 2 phase 1\nstep 1: draw gas",
                "gas sets phase and wall; a wall, react or count is for a gas",
            ),
            (
                't = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t phase 0 count "hits"\nstep 1: draw gas',
                "gas sets phase and count",
            ),
            (
                "gas = particle_box items [(air, 20)]\nstep 1: draw gas",
                "particle_box needs the setting at",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box at t\nstep 1: draw gas",
                "particle_box needs the setting items",
            ),
            (
                "ax = axes x 0..1 y 0..1\ngas = particle_box items [(air, 20)] at ax\nstep 1: draw ax; draw gas",
                "at takes a number or a number dial; ax is of kind axes",
            ),
            (
                "ax = axes x 0..1 y 0..1\nt = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t on ax\nstep 1: draw ax; draw gas",
                "on is not a setting of particle_box",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t range 0..10\nstep 1: draw gas",
                "range is not a setting of particle_box",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t\nstep 1: draw gas; pop gas",
                "pop applies to point, body; gas is of kind particle_box",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t\nstep 1: draw gas then write gas",
                "write applies to math, label, prose; gas is of kind particle_box",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t\nstep 1: draw gas then turn gas to 0",
                "turn applies to dial; gas is of kind particle_box",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t\nstep 1: draw gas; pulse gas",
                "pulse applies to point, label, math, prose, callout, box; gas is of kind particle_box",
            ),
            (
                "gas = particle_box items [(air, 20)] at t\nt = dial 0 range 0..10\nstep 1: draw gas",
                "t is not declared; declare it before this line",
            ),
            (
                't = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t below eq\neq = math "PV = nRT"\nstep 1: draw gas',
                "eq is not declared; declare it before this line",
            ),
            (
                "t = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t\nstep 1: draw jar",
                "jar is not declared; declare it before the steps",
            ),
            (
                't = dial 0 range 0..10\ngas = particle_box items [(air, 20)] at t label "{air} dots"\nstep 1: draw gas',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
    "atom": Grown(
        role="block",
        examples=(
            'na = atom Na protons 11 neutrons 12 shells [2, 8, 1] label "sodium"\nstep 1: draw na over clause\nstep 2: highlight na',
            'h = atom H protons 1 neutrons 0 shells [1] label "hydrogen"\nstep 1: draw h',
            'ca = atom Ca protons 20 neutrons 24 shells [2, 8, 8, 2] label "calcium-44"\nstep 1: draw ca then highlight ca',
            'board side\nclaim = prose "a chloride ion has gained one electron" in stage\ncl = atom protons 17 neutrons 18 shells [2, 8, 8] label "chloride ion" in side align left\nnote = label "18 electrons, charge -1" on cl\nstep 1: write claim\nstep 2: draw cl\nstep 3: write note',
            'na = atom Na protons 11 neutrons 12 shells [2, 8, 1] label "sodium"\ncl = atom Cl protons 17 neutrons 18 shells [2, 8, 7] label "chlorine" beside na\nstep 1: draw na\nstep 2: draw cl then highlight cl',
            'he = atom protons 2 neutrons 2 shells [2] label "helium"\ns = prose "a full first shell makes helium unreactive" below he\nstep 1: draw he\nstep 2: write s',
        ),
        broken=(
            (
                "a = atom protons 0 neutrons 0 shells [1]\nstep 1: draw a",
                "a has 0 protons; an atom has a whole number from 1 to 20",
            ),
            (
                "a = atom protons 21 neutrons 24 shells [2, 8, 8, 3]\nstep 1: draw a",
                "a has 21 protons; an atom has a whole number from 1 to 20",
            ),
            (
                "a = atom protons 10.5 neutrons 12 shells [2, 8, 1]\nstep 1: draw a",
                "a has 10.5 protons; an atom has a whole number from 1 to 20",
            ),
            (
                "a = atom protons 1 neutrons -1 shells [1]\nstep 1: draw a",
                "a has -1 neutrons; an atom has a whole number from 0 to 24",
            ),
            (
                "a = atom protons 20 neutrons 25 shells [2, 8, 8, 2]\nstep 1: draw a",
                "a has 25 neutrons; an atom has a whole number from 0 to 24",
            ),
            (
                "a = atom protons 11 neutrons 12 shells []\nstep 1: draw a",
                "a has 0 shells; an atom has 1 to 4",
            ),
            (
                "a = atom protons 20 neutrons 20 shells [2, 8, 8, 1, 1]\nstep 1: draw a",
                "a has 5 shells; an atom has 1 to 4",
            ),
            (
                "a = atom protons 11 neutrons 12 shells [3, 8]\nstep 1: draw a",
                "a's shell 1 holds 3 electrons; shell 1 holds a whole number from 1 to 2",
            ),
            (
                "a = atom protons 11 neutrons 12 shells [2, 9]\nstep 1: draw a",
                "a's shell 2 holds 9 electrons; shell 2 holds a whole number from 1 to 8",
            ),
            (
                "a = atom protons 3 neutrons 4 shells [2, 0, 1]\nstep 1: draw a",
                "a's shell 2 holds 0 electrons; shell 2 holds a whole number from 1 to 8",
            ),
            (
                "a = atom protons 3 neutrons 4 shells [1.5, 1.5]\nstep 1: draw a",
                "a's shell 1 holds 1.5 electrons; shell 1 holds a whole number from 1 to 2",
            ),
            (
                "a = atom protons 11 neutrons 12 shells [2, eight, 1]\nstep 1: draw a",
                "a's shells are counts of electrons, innermost first, such as [2, 8, 1]",
            ),
            (
                "a = atom protons 11 neutrons 12 shells [(2, 8), 1]\nstep 1: draw a",
                "a's shells are counts of electrons, innermost first, such as [2, 8, 1]",
            ),
            (
                "a = atom protons 11 neutrons 12 shells [2, 4]\nstep 1: draw a",
                "a has 6 electrons for 11 protons; an atom has as many and an ion at most 3 more or fewer",
            ),
            (
                "a = atom protons 8 neutrons 8 shells [2, 8, 2]\nstep 1: draw a",
                "a has 12 electrons for 8 protons; an atom has as many and an ion at most 3 more or fewer",
            ),
            (
                "a = atom na protons 11 neutrons 12 shells [2, 8, 1]\nstep 1: draw a",
                "a's symbol 'na' is not a chemical symbol; write a capital letter and at most two small letters, such as Na",
            ),
            (
                'a = atom "Sodium" protons 11 neutrons 12 shells [2, 8, 1]\nstep 1: draw a',
                "a's symbol 'Sodium' is not a chemical symbol",
            ),
            (
                "a = atom NA protons 11 neutrons 12 shells [2, 8, 1]\nstep 1: draw a",
                "a's symbol 'NA' is not a chemical symbol",
            ),
            (
                "a = atom neutrons 12 shells [2, 8, 1]\nstep 1: draw a",
                "atom needs the setting protons",
            ),
            (
                "a = atom protons 11 shells [2, 8, 1]\nstep 1: draw a",
                "atom needs the setting neutrons",
            ),
            (
                "a = atom protons 11 neutrons 12\nstep 1: draw a",
                "atom needs the setting shells",
            ),
            (
                "k = dial 11 range 1..20\na = atom protons k neutrons 12 shells [2, 8, 1]\nstep 1: draw a",
                "protons takes a number",
            ),
            (
                "a = atom protons 11 neutrons 12 shells 2..8\nstep 1: draw a",
                "shells takes a list",
            ),
            (
                "ax = axes x 0..1 y 0..1\na = atom protons 11 neutrons 12 shells [2, 8, 1] on ax\nstep 1: draw ax; draw a",
                "on is not a setting of atom",
            ),
            (
                "a = atom protons 11 neutrons 12 shells [2, 8, 1] range 0..3\nstep 1: draw a",
                "range is not a setting of atom",
            ),
            (
                "a = atom protons 11 neutrons 12 shells [2, 8, 1]\nstep 1: draw nucleus",
                "nucleus is not declared; declare it before the steps",
            ),
            (
                "a = atom protons 11 neutrons 12 shells [2, 8, 1] below face\nstep 1: draw a",
                "face is not declared; declare it before this line",
            ),
            (
                "step 1: draw a\na = atom protons 11 neutrons 12 shells [2, 8, 1]",
                "declarations and uses come before the first step",
            ),
            (
                "a = atom protons 11 neutrons 12 shells [2, 8, 1]\nstep 1: draw a then write a",
                "write applies to math, label, prose; a is of kind atom",
            ),
            (
                "a = atom protons 11 neutrons 12 shells [2, 8, 1]\nstep 1: draw a; pulse a",
                "pulse applies to point, label, math, prose, callout",
            ),
            (
                "a = atom protons 11 neutrons 12 shells [2, 8, 1]\nstep 1: draw a then turn a to 0",
                "turn applies to dial; a is of kind atom",
            ),
            (
                "a = atom protons 11 neutrons 12 shells [2, 8, 1]\np = point on a at 1\nstep 1: draw a; pop p",
                "a is of kind atom",
            ),
            (
                'a = atom protons 11 neutrons 12 shells [2, 8, 1] label "{charge}"\nstep 1: draw a',
                "in braces write a free dial's name",
            ),
        ),
        extends=None,
        applies=("draw", "highlight"),
    ),
}

SCRIPTED = ("block", "motion", "pattern")
CARDED = (*SCRIPTED, "source")
SOURCE_FILE = re.compile(r"\b[\w-]+\.(py|js|mjs|ts|tsx|rs|go|c|h|cpp|java|rb|toml|md|json)\b")


def kind_of(name: str, row: Grown) -> str:
    return row.extends or name.removeprefix("live:")


def _drafts() -> Catalogue:
    motions = {}
    for verb, motion in CATALOGUE.motions.items():
        applies = list(motion.applies)
        for name, row in GROWN.items():
            if verb in row.applies and kind_of(name, row) not in applies:
                applies.append(kind_of(name, row))
        motions[verb] = motion.model_copy(update={"applies": applies})
    return CATALOGUE.model_copy(update={"motions": motions}).with_drafts()


DRAFTS = _drafts()


def card_of(name: str, row: Grown, catalogue: Catalogue = DRAFTS) -> Card | None:
    if row.role == "motion":
        return catalogue.motion(kind_of(name, row))
    if row.role == "pattern":
        return catalogue.pattern(kind_of(name, row))
    return catalogue.block(kind_of(name, row))


def errors(text: str, catalogue: Catalogue) -> list[str]:
    problems = quick_check(script(text), catalogue, THEME)
    return [problem.message for problem in problems if problem.severity == "error"]


NEW_CARDED = [name for name, row in GROWN.items() if row.role in CARDED and row.extends is None]
NEW_SCRIPTED = [name for name in NEW_CARDED if GROWN[name].role in SCRIPTED]
LIVE = [name for name, row in GROWN.items() if row.role == "live"]
SOURCE = [name for name, row in GROWN.items() if row.role == "source"]
EXTENSIONS = [name for name, row in GROWN.items() if row.extends is not None]
CARDED_ROWS = [name for name, row in GROWN.items() if row.role in CARDED]
RULED = [name for name in CARDED_ROWS if GROWN[name].extends is None or name in APPROVED]
PATTERNS = [name for name in RULED if GROWN[name].role == "pattern"]
SOURCE_BROKEN = [(name, text) for name in SOURCE for text, _ in GROWN[name].broken]
SCRIPTED_EXAMPLES = [(name, example) for name in NEW_SCRIPTED for example in GROWN[name].examples]
BLOCK_VERBS = [
    (name, verb)
    for name in NEW_CARDED
    if GROWN[name].role == "block"
    for verb in GROWN[name].applies
]
BROKEN = [(name, text, expected) for name in RULED for text, expected in GROWN[name].broken]


def library_names(catalogue: Catalogue) -> list[str]:
    blocks = [kind for kind, card in catalogue.blocks.items() if not card.experimental]
    return [*blocks, *catalogue.motions, *catalogue.patterns]


def test_every_row_names_a_card_and_every_approval_a_row() -> None:
    assert [name for name, row in GROWN.items() if card_of(name, row) is None] == []
    assert sorted(APPROVED - GROWN.keys()) == []


def test_every_unapproved_card_is_a_row_awaiting_its_ruling() -> None:
    cards = {**CATALOGUE.blocks, **CATALOGUE.motions, **CATALOGUE.patterns}
    unapproved = [
        name
        for name in library_names(CATALOGUE)
        if not cards[name].approved and name not in DROPPED
    ]
    assert sorted(unapproved) == sorted(name for name in NEW_CARDED if name not in APPROVED)


def test_every_card_outside_the_first_slice_is_a_grown_row() -> None:
    first = {*FIRST_SLICE, *FIRST_MOTIONS, *FIRST_PATTERNS, *DROPPED}
    outside = [name for name in library_names(CATALOGUE) if name not in first]
    assert [name for name in outside if name not in NEW_CARDED] == []


@pytest.mark.parametrize("name", NEW_CARDED)
def test_a_grown_card_is_approved_only_when_ruled(name: str) -> None:
    card = card_of(name, GROWN[name])
    assert card is not None
    assert card.approved == (name in APPROVED)
    assert (card_of(name, GROWN[name], CATALOGUE) is not None) == (name in APPROVED)


@pytest.mark.parametrize("name", LIVE)
def test_a_live_kind_is_drawable_only_when_ruled(name: str) -> None:
    card = CATALOGUE.block(kind_of(name, GROWN[name]))
    assert card is not None
    assert card.live_drawable == (name in APPROVED)


@pytest.mark.parametrize("name", NEW_SCRIPTED)
def test_the_builder_index_lists_a_grown_item_only_once_approved(name: str) -> None:
    line = re.compile(rf"{GROWN[name].role} {re.escape(name)}[ :]")
    listed = [text for text in CATALOGUE.index_lines() if line.match(text)]
    assert len(listed) == (1 if name in APPROVED else 0)
    assert (DRAFTS.docs(name) in CATALOGUE.cards_text()) == (name in APPROVED)


@pytest.mark.parametrize("name", SOURCE)
def test_a_source_bound_card_is_live_only_and_never_offered(name: str) -> None:
    kind = kind_of(name, GROWN[name])
    for example in GROWN[name].examples:
        tag = parse_tag("draw " + example)
        assert isinstance(tag, DrawTag), tag
        assert tag.declaration.kind == kind
        assert isinstance(parse_line(example), LineError)
    named = re.compile(rf"\b{re.escape(kind)}\b")
    assert [text for text in DRAFTS.index_lines() if named.search(text)] == []
    assert DRAFTS.docs(name).startswith(f"no card named {name};")


@pytest.mark.parametrize(("name", "text"), SOURCE_BROKEN)
def test_a_source_bound_declaration_is_unknown_until_approved(name: str, text: str) -> None:
    codes = {problem.code for problem in quick_check(script(text), CATALOGUE, THEME)}
    assert ("source_unbound" if name in APPROVED else "unknown_kind") in codes


@pytest.mark.parametrize(("name", "example"), SCRIPTED_EXAMPLES)
def test_every_example_passes_where_the_item_is_loaded(name: str, example: str) -> None:
    assert errors(example, DRAFTS) == []
    assert (errors(example, CATALOGUE) == []) == (name in APPROVED)


@pytest.mark.parametrize(("name", "verb"), BLOCK_VERBS)
def test_a_grown_kind_joins_its_motions_only_when_ruled(name: str, verb: str) -> None:
    motion = CATALOGUE.motion(verb)
    assert motion is not None
    assert motion.approved
    named = [kind for kind in motion.applies if not CATALOGUE.blocks[kind].experimental]
    joined = named[0] if len(named) == 1 else f"{', '.join(named[:-1])} and {named[-1]}"
    closing = motion.card.rsplit("\n\n", 1)[-1]
    assert closing == f"Applies to {joined}."
    assert (name in motion.applies) == (name in APPROVED)
    assert (name in named) == (name in APPROVED)


@pytest.mark.parametrize("name", EXTENSIONS)
def test_an_extension_row_reads_its_extended_card(name: str) -> None:
    row = GROWN[name]
    extended = card_of(name, row, CATALOGUE)
    assert row.extends != name
    assert extended is not None
    assert extended.approved
    assert name not in {*CATALOGUE.blocks, *CATALOGUE.motions, *CATALOGUE.patterns}
    for example in row.examples:
        assert (errors(example, DRAFTS) == []) == (name in APPROVED)
        assert (errors(example, CATALOGUE) == []) == (name in APPROVED)


@pytest.mark.parametrize(("name", "text", "expected"), BROKEN)
def test_every_broken_example_names_its_problem(name: str, text: str, expected: str) -> None:
    parsed = parse_script(text)
    found = (
        [error.problem for error in parsed] if isinstance(parsed, list) else errors(text, DRAFTS)
    )
    assert any(expected in message for message in found), (name, found)


@pytest.mark.parametrize("name", CARDED_ROWS)
def test_a_grown_card_is_ascii_and_names_no_source_file(name: str) -> None:
    card = card_of(name, GROWN[name])
    assert card is not None
    dumped = card.model_dump_json()
    assert dumped.isascii()
    assert SOURCE_FILE.search(dumped) is None


@pytest.mark.parametrize("name", PATTERNS)
def test_a_grown_pattern_expands_into_blocks_and_three_to_five_steps(name: str) -> None:
    expanded = DRAFTS.expand(script(GROWN[name].examples[0]))
    assert isinstance(expanded, Expanded), expanded
    kinds = [declaration.kind for declaration, _ in expanded.declarations]
    assert [kind for kind in kinds if DRAFTS.block(kind) is None] == []
    assert 3 <= len(expanded.steps) <= 5
