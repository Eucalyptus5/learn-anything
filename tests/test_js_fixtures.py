import json
from pathlib import Path

import pytest

from tests.test_catalogue_growth import DRAFTS
from tutor.motion.check import compile_scene
from tutor.motion.language import parse_script
from tutor.motion.tex import _ACCENTS, _ENVIRONMENTS, DELIMITERS, SYMBOLS
from tutor.motion.theme import THEME

FIXTURES = Path(__file__).resolve().parent / "js" / "fixtures"
SCENES = FIXTURES / "scenes"
TEX = FIXTURES / "tex.json"
CARDS = FIXTURES / "cards.json"

SCRIPTS: dict[str, str] = {
    "dials": """ax = axes x 0..4 y 0..4
h = dial 2 range 0..4
lr = dial 0.1 range 0..1 live
p = dial (0, 0) range 0..2
f = plot "lr * x^2 + h + p[0]" on ax
step 1: draw ax, f; turn lr to 0.4
step 2: turn h to 1
step 3: turn h to 3
""",
    "queue": """q = queue items [a]
step 1: draw q; enqueue q, b
step 2: dequeue q
step 3: dequeue q
step 4: enqueue q, a
""",
    "stages": """ax = axes x 0..4 y 0..4
lr = dial 0.1 range 0..1
step 1: draw ax then turn lr to 0.4
""",
    "squares": """eq = math "a^2 + b^2 = c^2"
step 1: write eq
""",
    "squares_swapped": """eq = math "c^2 = a^2 + b^2"
step 1: write eq
""",
    "doubling": """before = math "x + x"
after = math "2x" below before
step 1: write before
step 2: write after
""",
    "layout": """ax = axes x 0..4 y 0..4
g = graph nodes [a, b, c] edges [(a, b), (b, c)] below ax
q = queue items [a] beside g
eq = math "a^2 + b^2 = c^2"
step 1: draw ax, g, q
step 2: write eq
""",
    "labels": """ax = axes x 0..4 y 0..4
f = plot "x^2 / 4" on ax
a = point on f at 1.9 label "a"
b = point on f at 2 label "b"
c = point on f at 2.1 label "c"
t = tangent of f at b label "slope"
step 1: draw ax, f; pop a, b, c
step 2: draw t
""",
    "zoom": """board side
ax = axes x 0..4 y 0..4 in stage
f = plot "x^2 / 4" on ax label "f"
g = graph nodes [a, b, c] edges [(a, b), (b, c)] label "g" in side
step 1: draw ax, f
step 2: draw g
step 3: zoom g
""",
    "descent": r"""ax = axes x -3..3 y 0..9
f = plot "x^2" on ax
lr = dial 0.1 range 0.05..0.9 live
xs = iterate from 2.5 next "x - lr * 2*x" count 8
k = dial 0 range 0..7 by 1
p = point on f at xs[k]
t = tangent of f at p
slope = label "slope 0.73" on t
rule = math "x_{k+1} = x_k - \eta f'(x_k)"
step 1: draw ax, f
step 2: pop p; draw t
step 3: write slope, rule
step 4: walk k
step 5: turn lr to 0.4
""",
    "bfs": "g = graph nodes [home, shop, park, school, lake]"
    " edges [(home, shop), (home, park), (shop, school), (shop, lake), (park, lake)]\n"
    """use pattern graph_search as s with graph g, start home
step 1: draw g; arrive s
step 2: begin s
step 3: enqueue s_q, shop; enqueue s_q, park
step 4: visit g, shop; dequeue s_q then enqueue s_q, school
step 5: visit g, park; dequeue s_q then enqueue s_q, lake
""",
    "visit": "g = graph nodes [home, shop, park, school, gym]"
    " edges [(home, shop), (shop, park), (shop, school), (school, gym)]\n"
    """step 1: draw g
step 2: visit g, home
step 3: visit g, shop then visit g, park; visit g, school
""",
    "town": "board full\n"
    "g = graph nodes [home, shop, park, school, gym]"
    " edges [(home, shop), (shop, park), (shop, school), (school, gym)]"
    ' label "places in town"\n'
    """step 1: draw g
step 2: highlight g
""",
    "road": "board full\n"
    "g = graph nodes [ny, nj, pa, md, va, nc]"
    " edges [(ny, nj), (nj, pa), (pa, md), (md, va), (va, nc)]"
    ' label "the long road down the east coast of the country" align left\n'
    "step 1: draw g\n",
    "flow": """jar = containers capacity 100 level 40 label "water tank"
fill = flow into jar rate 6 label "6 per hour"
drain = flow from jar rate 2 label "2 per hour"
step 1: draw jar
step 2: draw fill then draw drain
""",
    "rated": """c = dial 2 range 0.6..2.5 by 0.05 live
jar = containers capacity 100 level 40
fill = flow into jar rate c
step 1: draw jar; draw fill
""",
    "water": """use pattern stocks_and_flows as w with capacity 100, start 40, inflow 6, outflow 2
step 1: arrive w
step 2: run w
""",
    "motions": """ax = axes x 0..4 y 0..4
lr = dial 0.1 range 0..1 live
k = dial 0 range 0..3 by 1
f = plot "lr * x^2" on ax
a = point on f at k
b = point on f at 2
c = point on f at 3
eq = math "a^2 + b^2 = c^2"
g = graph nodes [home, shop] edges [(home, shop)]
q = queue items [home]
step 1: draw ax; draw f then pop a, b, c
step 2: write eq over clause
step 3: pulse eq
step 4: highlight a; turn lr to 0.4 over clause then ghost f; walk k
step 5: draw g; draw q then visit g, shop; enqueue q, shop then dequeue q; pulse eq
""",
    "pattern_descent": """ax = axes x -3..3 y 0..9
f = plot "x^2" on ax
lr = dial 0.1 range 0.05..0.9 live
use pattern curve_descent as d with curve f, grad "2*x", start 2.5, rate lr
step 1: draw ax, f
step 2: arrive d
step 3: descend d over clause
step 4: turn lr to 0.4
""",
    "pattern_search": "g = graph nodes [home, shop, park, lake]"
    " edges [(home, shop), (home, park), (shop, lake)]\n"
    """use pattern graph_search as s with graph g, start home
step 1: draw g; arrive s
step 2: begin s
step 3: enqueue s_q, shop; enqueue s_q, park
step 4: visit g, shop; dequeue s_q then enqueue s_q, lake
step 5: visit g, park; dequeue s_q
""",
    "pattern_flows": """use pattern stocks_and_flows as w with capacity 60, start 24, inflow 8, outflow 6
step 1: arrive w
step 2: run w over clause
""",
    "domain": """ax = axes x 0..1 y 0..2
a = dial 1 range -1..2 live
f = plot "sqrt(a^2 - 0.25) * x" on ax
step 1: draw ax, f; turn a to -1
step 2: turn a to -0.8
step 3: turn a to 1.5
""",
    "crowd": """q = queue items [a, b]
n = dial 1 range 1..40 live
c = containers capacity 40 level n
step 1: draw q
step 2: draw c
""",
    "centre": """board strip
g = graph nodes [a, b, c] edges [(a, b), (b, c)] in stage
m = math "x + 1" below g
q = queue items [a] in strip
step 1: draw g
step 2: draw q
step 3: write m
""",
    "zoomed": """g = graph nodes [a, b, c] edges [(a, b), (b, c)] in stage
step 1: draw g
step 2: zoom g
step 3: visit g, a
""",
    "reveal": """j = containers capacity 10 level 5 label "first" in stage
k = containers capacity 10 level 5 label "second" below j
step 1: draw j
step 2: draw k
""",
    "tank": """board side
jar = containers capacity 100 level 40 label "tank" in side
fill = flow into jar rate 6 label "in"
drain = flow from jar rate 2 label "out"
step 1: draw jar; draw fill; draw drain
step 2: zoom jar
""",
    "ghost": """board full
ax = axes x -3..3 y -1..9
f = plot "x^2" on ax color primary
a = dial -2 range -2.5..2.5
p = point on f at a color highlight
step 1: draw ax; draw f
step 2: pop p
step 3: ghost p then turn a to 1
""",
    "compare_queue": """board compare
p = queue items [A] in left
q = queue items [A] in right
m = math "\\text{the visit order is A then B}" below q
step 1: draw p; draw q
step 2: dequeue q then enqueue q, B; enqueue p, B; enqueue p, C; enqueue p, D; enqueue p, E
step 3: write m then pulse m
""",
    "vector": 'ax = axes x -1..4 y -1..4\na = vector on ax to (3, 1) label "first column" color primary\nb = vector on ax to (1, 2) label "second column"\nstep 1: draw ax\nstep 2: draw a\nstep 3: draw b then highlight a',
    "prose": 'board side\nax = axes x 0..7 y -0.4..0.4 in stage\nf = plot "0.3*cos(2*x)" on ax color primary\nperiod = prose "one swing takes 3.14 s" in side\nstep 1: draw ax; draw f\nstep 2: write period over clause\nstep 3: highlight period',
    "bars": 'board side\nscores = bars items [(cat, 1.0), (box, 1.9)] range 0..2 label "attention scores" in stage\nsoft = math "w_i = \\frac{e^{s_i}}{\\sum_j e^{s_j}}" in side\nstep 1: draw scores\nstep 2: highlight scores; write soft',
    "brace": 'ax = axes x 0..3.5 y 0..4.5\nf = plot "x + 1" on ax label "f(x) = x + 1"\ndx = dial 1 range 0.25..1.25 by 0.25\na = point on f at 2 label "a = 2"\np = point on f at "2 + dx"\nd = brace between (a, p) side above label "distance {length}"\nstep 1: draw ax; draw f\nstep 2: pop a; pop p\nstep 3: draw d\nstep 4: turn dx to 0.5\n',
    "array": 'xs = array items [5, 2, 8, 3, 9, 1, 7] label "input"\nsmall = array items [2, 3, 1] label "smaller than 5" below xs\npivot = array items [5] label "pivot" beside small\nlarge = array items [8, 9, 7] label "larger than 5" beside pivot\nstep 1: draw xs then draw pivot\nstep 2: draw small\nstep 3: draw large then highlight pivot',
    "number_line": 'nl = number_line x -0.3..0.3 label "position in metres"\namp = math "A = 0.3" below nl\nstep 1: draw nl\nstep 2: write amp then highlight nl',
    "table": 'board side\npages = table items [("page", "frame"), (0, 2), (1, 0), (2, 1), (3, 3)] label "page table" in stage\nm = math "\\text{address} = \\text{frame} \\cdot 64 + \\text{offset}" in side\nstep 1: draw pages\nstep 2: highlight pages; write m',
    "pipeline": 'board side\nlink = pipeline nodes [sender, bottleneck, receiver] label "capacity 5 packets" in stage\nrule = math "\\text{in flight} \\leq 5" in side\nstep 1: draw link\nstep 2: visit link, sender then visit link, bottleneck\nstep 3: highlight link; write rule',
    "point_on": 'ax = axes x 0..1.6 y 0..0.2 label "loss against one weight"\np = point on ax at "(0.8, 0.04)" label "w2 = {x}, L = {y}" color accent\nstep 1: draw ax\nstep 2: pop p then pulse p',
    "code": 'board compare\ng = graph nodes [algebra, calculus, stats, physics, ml] edges [(algebra, calculus), (algebra, stats), (calculus, physics), (calculus, ml), (stats, ml)] label "prerequisites" in left\nq = queue items [algebra] label "ready to take" in right\norder = label "order so far: algebra, calculus, stats" on q\nstep 1: draw g; highlight g\nstep 2: draw q\nstep 3: dequeue q then visit g, algebra then enqueue q, calculus; enqueue q, stats\nstep 4: dequeue q then visit g, calculus then enqueue q, physics\nstep 5: dequeue q then visit g, stats then enqueue q, ml; write order\n',
    "scatter": 'ax = axes x 0..4 y 0..6 label "y against x"\ndata = scatter on ax items [(1, 2), (2, 3.2), (3, 5), (4, 4.3)] label "data"\nfit = plot "1.4 + 0.9*x" on ax label "fit"\nstep 1: draw ax\nstep 2: draw data\nstep 3: draw fit then highlight data',
    "parametric_curve": 'ax = axes x -0.24..0.24 y -0.15..0.15 label "position in metres"\nq = point on ax at "(0, 0)" label "+q"\ns = parametric_curve "(0.1*cos(2*pi*t), 0.1*sin(2*pi*t))" on ax label "Gaussian surface"\nstep 1: draw ax; pop q\nstep 2: draw s then highlight s',
    "area_under": 'ax = axes x 0..4 y 0..4\nf = plot "x" on ax label "f(x) = x"\nt = dial 2 range 1..4 by 0.5\np = point on f at t label "x = {x}"\nA = area_under of f from 0 to t label "A = {area}"\nstep 1: draw ax; draw f\nstep 2: pop p then draw A\nstep 3: turn t to 3\n',
    "projection": 'ax = axes x 0..4 y 0..5\nf = plot "x + 1" on ax label "f(x) = x + 1"\na = point on f at 1.7\nb = point on f at 2.3\nda = projection of a label "x = {x}"\ndb = projection of b label "x = {x}"\nha = projection of a side left label "f = {y}"\nhb = projection of b side left label "f = {y}"\nstep 1: draw ax; draw f\nstep 2: pop a; pop b\nstep 3: draw da; draw db\nstep 4: draw ha; draw hb\n',
    "callout": 'board side\ndb = prose "DB 0 holds mykey" in stage\nbuckets = array items [0, 1, 2, 3, 4, 5, 6, 7] label "buckets" below db\nhash = callout "hash(mykey) = 5" on buckets at "5" side above\nval = prose "value hello" below buckets\nstep 1: write db\nstep 2: draw buckets\nstep 3: draw hash\nstep 4: write val\n',
    "plane": 'pl = plane x 0..4 y 0..3 label "a 4 by 3 rectangle"\narea = math "\\text{area} = 4 \\times 3 = 12" below pl\nstep 1: draw pl\nstep 2: write area then highlight pl',
    "matrix_grid": 'board side\nP = matrix_grid items [[1, 1], [1, -1]] label "change matrix"\nxnew = matrix_grid items [[2], [1]] label "new coordinates" beside P\nm = math "x_{\\text{old}} = P x_{\\text{new}} = \\begin{pmatrix} 3 \\\\ 1 \\end{pmatrix}" in side\nstep 1: draw P\nstep 2: draw xnew\nstep 3: write m then highlight P',
    "histogram": 'means = histogram x 4.5..8 items [12, 74, 236, 348, 231, 86, 13] range 0..400 label "1000 resample means"\nmid = math "\\bar{x} \\approx 6.2" below means\nstep 1: draw means\nstep 2: write mid then highlight means',
    "matrix_on_space": 'ax = axes x -1..4 y -1..4\nuse pattern matrix_on_space as m with space ax, first (3, 1), second (1, 2)\nd = math "\\text{det} \\begin{pmatrix} 3 & 1 \\\\ 1 & 2 \\end{pmatrix} = 3 \\cdot 2 - 1 \\cdot 1 = 5" below ax\nstep 1: draw ax\nstep 2: arrive m\nstep 3: map m\nstep 4: write d\n',
    "contour_plot": 'ax = axes x -2..2 y -2..2\nhill = contour_plot "4 - x^2 - y^2" on ax level [3, 2, 1] label "f = {level}" color muted\np = point on ax at "(1, 1)"\neast = vector on ax from (1, 1) to (2, 1) label "u = (1, 0) east"\nnorth = vector on ax from (1, 1) to (1, 2) label "u = (0, 1) north"\nstep 1: draw ax; draw hill\nstep 2: pop p\nstep 3: draw east\nstep 4: draw north',
    "curve_marker": 'ax = axes x -2..2 y 0..4\nt = dial -1.5 range -1.5..1.5 by 0.5\nuse pattern curve_marker as c with space ax, fn "x^2", slider t, caption "x = {x}, f(x) = {y}"\nstep 1: draw ax\nstep 2: arrive c\nstep 3: sweep c over clause\n',
    "pictogram": 'crowd = pictogram items [(sick, 10), (healthy, 990)] icon person by 10 label "1000 people"\nshare = math "0.01 \\times 1000 = 10" below crowd\nstep 1: draw crowd\nstep 2: highlight crowd then write share',
    "box": 'board side\ng = graph nodes [s, a, b, t] edges [(s, a), (s, b), (a, b), (a, t), (b, t)] in stage\ns_side = box of [g] at [s, a] label "S side" color accent\nt_side = box of [g] at [b, t] label "T side" color warning\ncut = math "10 + 10 + 10 = 30" in side\nstep 1: draw g\nstep 2: draw s_side\nstep 3: draw t_side\nstep 4: write cut\n',
    "box_seats": 'seats = array items [12, 13, 14, 15, 16, 17] label "row F seats"\nours = box of [seats] at ["2", "3"] label "our seats"\nstep 1: draw seats\nstep 2: draw ours\n',
    "box_bill": 'm1 = math "3 + 4 = 7"\nm2 = math "7 \\times 2 = 14" below m1\nm3 = math "14 - 5 = 9" below m2\nm4 = math "9 \\div 3 = 3" below m3\nbill = box of [m1, m2, m3, m4] label "working out the bill"\nstep 1: write m1\nstep 2: write m2\nstep 3: write m3\nstep 4: write m4\nstep 5: draw bill\n',
    "body": 'track = number_line x -0.3..0.3 label "position in metres"\ns = dial 0 range 0..0.3 by 0.1\nm = body block on track at s label "x = {x} m"\nstep 1: draw track\nstep 2: pop m\nstep 3: ghost m then walk s over clause',
    "gauge": 'timeout = dial 150 range 0..150\nclock = gauge reads timeout range 0..150 label "timeout {timeout} ms"\nstep 1: draw clock\nstep 2: turn timeout to 90 over clause\nstep 3: turn timeout to 0 over clause then highlight clock',
    "vector_field": 'ax = axes x -2..2 y -2..2 label "distance in cm"\nq = point on ax at "(0, 0)" label "+q"\nef = vector_field "(x/(x^2 + y^2)^1.5, y/(x^2 + y^2)^1.5)" on ax by 1 label "E"\nstep 1: draw ax; pop q\nstep 2: draw ef then highlight ef',
    "derivation": 'board side\nax = axes x 0..2 y 0..2 in stage\nf = plot "x" on ax color primary\nuse pattern derivation as d with place side, first "F(x) = \\frac{x^2}{2}", second "F(2) - F(0) = 2 - 0 = 2", third "\\int_0^2 x \\, dx = F(2) - F(0) = 2", caption "area from 0 to 2"\nstep 1: draw ax; draw f\nstep 2: begin d\nstep 3: advance d\nstep 4: conclude d\n',
    "graph": 'g = graph nodes [north, east, south, west] edges [(north, east), (north, south), (north, west), (east, south), (east, west), (south, west)] label "direct roads"\nstep 1: draw g\nstep 2: visit g, north',
    "binary_search": 'board side\nxs = array items [3, 8, 15, 21, 30, 42, 57, 66] in stage\ngoal = math "\\text{target} = 57" in side\nuse pattern binary_search as s with cells xs, half ["4", "5", "6", "7"], quarter ["6", "7"], found ["6"]\nstep 1: draw xs; write goal then arrive s\nstep 2: halve s\nstep 3: narrow s\nstep 4: land s then pulse s_hit\n',
    "plot": 'board full\nax = axes x -3..3 y -1..9 names ("x", "y")\nf = plot "x^2" on ax label "y = x^2"\ng = plot "x + 2" on ax label "y = x + 2"\na = point on f at -1 label "(-1, 1)"\nb = point on f at 2 label "(2, 4)"\nt = dial -3 range -3..3\nm = point on f at t\nstep 1: draw ax\nstep 2: draw f\nstep 3: draw g\nstep 4: pop a; pop b\nstep 5: pop m then turn t to 3',
    "timeline": 'history = timeline items [(1947, "the transistor"), (1948, "first stored program runs"), (1958, "the integrated circuit"), (1971, "the microprocessor")] label "computing hardware"\nstep 1: draw history over clause\nstep 2: highlight history',
    "funnel": 'signup = funnel items [(visitors, 1000), (signups, 400), (paying, 200)] label "signup flow"\nshare = math "\\frac{200}{1000} = 0.4 \\times 0.5 = 0.2" below signup\nstep 1: draw signup\nstep 2: highlight signup then write share',
    "cycle": 'board side\nwater = cycle nodes [evaporation, condensation, precipitation, collection] label "the water cycle" in stage\ndrive = prose "the sun drives each turn" in side\nstep 1: draw water\nstep 2: write drive\nstep 3: highlight water',
    "neural_network": 'k = dial 0 range 0..2 by 1\nw = dial 0.4 range -1..1 by 0.2\nnet = neural_network nodes [2, 3, 1] x [1, 0.5] edges [[[0.8, -0.4], [0.3, 0.9], [-0.6, 0.5]], [[1.2, w, -0.7]]] count k label "w: middle node to output"\nstep 1: draw net\nstep 2: walk k\nstep 3: turn w to -1',
    "pie": 'board side\nbudget = pie items [(rent, 900), (food, 450), (savings, 300), (transport, 150)] label "a monthly budget of 1800" in stage\nhalf = math "\\frac{900}{1800} = \\frac{1}{2}" in side\nstep 1: draw budget\nstep 2: highlight budget; write half',
    "tree": 't = tree nodes [Rose, Ann, Tom, Lily, Sam, Kate] edges [(Rose, Ann), (Rose, Tom), (Ann, Lily), (Ann, Sam), (Tom, Kate)] label "three generations"\nstep 1: draw t\nstep 2: visit t, Ann',
    "bell_curve": 'ax = axes x -3..3 y 0..0.5 label "standard normal"\nuse pattern bell_curve as n with space ax, mean 0, sd 1, start "mean - sd", end "mean + sd"\nstep 1: draw ax\nstep 2: arrive n\nstep 3: spread n\nstep 4: shade n\n',
    "free_body": 'ax = axes x -5..5 y -5..5 label "force in newtons"\nuse pattern free_body as c with space ax, f1 (0, -4), name1 "weight 4 N", f2 (0, 4), name2 "normal 4 N", f3 (3, 0), name3 "push 3 N"\nstep 1: draw ax; arrive c\nstep 2: draw c_force1\nstep 3: draw c_force2\nstep 4: draw c_force3 then highlight c_force3\n',
    "particle_box": 't = dial 0 range 0..48 by 0.05\ngas = particle_box items [(oxygen, 40), (nitrogen, 40)] at t wall 4 count "wall hits" label "two gases mixing"\nstep 1: draw gas\nstep 2: walk t',
    "venn": 'board side\npets = venn nodes [cats, dogs] items [(cats, 12), ((cats, dogs), 5), (dogs, 9)] label "families with a pet" in stage\ntotal = math "17 + 14 - 5 = 26" in side\nstep 1: draw pets\nstep 2: write total',
    "balance": 'board side\nk = dial 3 range 0..3 by 1\ns = balance left [(x, 1, 4), (1, k)] right [(1, "4 + k")] label "both sides weigh the same" in stage\neq = math "x + 3 = 7" in side\ndone = math "x = 4" below eq\nstep 1: draw s\nstep 2: write eq\nstep 3: turn k to 0 then write done',
    "grid": 'maze = grid items ["S.#...", "..#.#.", "#...#.", "###..G"] label "shortest path"\nstep 1: draw maze\nstep 2: visit maze, a1 then visit maze, b1 then visit maze, b2\nstep 3: visit maze, b3 then visit maze, c3 then visit maze, d3\nstep 4: visit maze, d4 then visit maze, e4 then visit maze, f4',
    "part_bar": 'board side\ntrip = part_bar items [(walk, 12), (bus, 10), (cycle, 8, "?")] of "30 pupils" in stage\nrest = math "30 - 12 - 10 = 8" in side\nstep 1: draw trip\nstep 2: write rest',
    "unit_circle": 'ax = axes x -1.5..1.5 y -1.5..1.5\nuse pattern unit_circle as u with space ax, cosine 0.6, sine 0.8, angle 0..0.927\npyth = math "\\cos^2 \\theta + \\sin^2 \\theta = 1" beside ax\nstep 1: draw ax; arrive u\nstep 2: reach u\nstep 3: across u\nstep 4: rise u\nstep 5: write pyth\n',
    "layers": 'earth = layers rings items [(crust, 35, "thin solid rock"), (mantle, 2885, "hot slowly flowing rock"), (outer_core, 2270, "liquid iron and nickel"), (inner_core, 1216, "solid iron")] label "inside the Earth"\nstep 1: draw earth\nstep 2: visit earth, outer_core',
    "shape": 'board side\nk = dial 1 range 0..5\nabc = shape [(0, 0), (6, 0), (k, 3)] nodes [A, B, C] items [lengths, angles, height] label "C slides parallel to AB" in stage\ntotal = math "A + B + C = 180" in side\nstep 1: draw abc\nstep 2: turn k to 3\nstep 3: write total',
    "stack": 'board side\ncalls = stack items [main] names [(main, "answer = ?"), (fact3, "n = 3"), (fact2, "n = 2"), (fact1, "n = 1")] label "call stack" in stage\nrule = math "n! = n \\times (n - 1)!" in side\nstep 1: draw calls; write rule\nstep 2: push calls, fact3\nstep 3: push calls, fact2 then push calls, fact1\nstep 4: pop_top calls\nstep 5: pop_top calls then pop_top calls',
    "curve_crossing": 'ax = axes x 0..10 y 0..100 names ("units sold", "dollars")\nfixed = dial 30 range 30..48 by 6\nrevenue = plot "10 * x" on ax label "revenue"\ncost = plot "fixed + 4 * x" on ax label "cost"\nuse pattern curve_crossing as be with first revenue, second cost, meet "fixed / 6", caption "break-even ({x}, {y})"\nstep 1: draw ax\nstep 2: arrive be\nstep 3: join be\nstep 4: mark be\nstep 5: walk fixed over clause\n',
    "wave": 'ax = axes x 0..12 y -2..2 label "position in metres"\nt = dial 0 range 0..2\nw = wave on ax amplitude 1.2 wavelength 4 rate 2 at t\nstep 1: draw ax; draw w\nstep 2: turn t to 2 over clause\nstep 3: highlight w',
    "atom": 'na = atom Na protons 11 neutrons 12 shells [2, 8, 1] label "sodium"\nstep 1: draw na over clause\nstep 2: highlight na',
}

EXPECTED: dict[str, dict[str, object]] = {
    "dials": {
        "snapshots": [
            {"h": 2, "lr": 0.1, "p": [0, 0]},
            {"h": 2, "lr": 0.4, "p": [0, 0]},
            {"h": 1, "lr": 0.4, "p": [0, 0]},
            {"h": 3, "lr": 0.4, "p": [0, 0]},
        ]
    },
    "queue": {"trace": [["a"], ["a", "b"], ["b"], [], ["a"]]},
    "stages": {"delay_ms": 900},
    "squares": {"leaves": {"eq": ["t2", "t3", "t4", "t6", "t7", "t8", "t10", "t11"]}},
    "squares_swapped": {
        "leaves": {"eq": ["t2", "t3", "t4", "t6", "t7", "t8", "t10", "t11"]},
        "from_squares": {
            "moves": [["t9", "t1"], ["t8", "t4"], ["t1", "t5"], ["t4", "t8"], ["t5", "t9"]],
            "fadeOut": [],
            "fadeIn": [],
        },
    },
    "doubling": {
        "leaves": {"before": ["t1", "t2", "t3"], "after": ["t1", "t2"]},
        "moves": [["t1", "t2"]],
        "fadeOut": ["t2", "t3"],
        "fadeIn": ["t1"],
    },
    "layout": {"order": ["ax", "g", "q", "eq"]},
    "labels": {"owners": ["a", "b", "c", "t"]},
    "zoom": {"visible": ["ax", "f"]},
    "descent": {"owners": ["t"], "turned": 0.4},
    "bfs": {"enqueued": 3, "entering": ["shop", "park"], "visited": ["home", "shop", "park"]},
    "visit": {"trace": [[], ["home"], ["home", "shop"], ["home", "shop", "park", "school"]]},
    "town": {"caption": "places in town"},
    "road": {"caption": "the long road down the east coast of the country"},
    "flow": {"labels": ["2 per hour", "6 per hour"]},
    "rated": {"turned": 2.35},
    "water": {"capacity": 50, "over": 10},
    "motions": {"joined": 1, "clause": 2, "pulse": 3, "turned": 4},
    "pattern_descent": {"pattern": "curve_descent"},
    "pattern_search": {"pattern": "graph_search"},
    "pattern_flows": {"pattern": "stocks_and_flows"},
    "domain": {"broken": 0},
    "crowd": {"crowded": 40},
    "centre": {"regions": {"g": "stage", "m": "stage", "q": "strip"}},
    "reveal": {"owners": ["j", "k"]},
    "zoomed": {"zoomed": "g"},
    "tank": {"group": ["jar", "fill", "drain"]},
    "ghost": {"ghosted": 3},
    "compare_queue": {"pulsed": "m"},
    "vector": {"ends": {"a": [[0, 0], [3, 1]], "b": [[0, 0], [1, 2]]}},
    "prose": {"prose": "period", "glyphs": 18},
    "bars": {"parts": ["scores.cat", "scores.box"]},
    "brace": {"labels": {"d": "distance 0.71"}},
    "array": {"cells": {"xs": 7, "small": 3, "pivot": 1, "large": 3}},
    "number_line": {"span": [-0.3, 0.3], "ticks": 7},
    "table": {"rows": {"pages": 5}},
    "pipeline": {
        "stages": ["sender", "bottleneck", "receiver"],
        "visited": ["sender", "bottleneck"],
    },
    "point_on": {"at": {"p": [0.8, 0.04]}, "labels": {"p": "w2 = 0.8, L = 0.04"}},
    "code": {
        "code": "c",
        "region": "right",
        "glyphs": 140,
        "view": {
            "label": "reference",
            "first": None,
            "lines": [
                "ready = nodes with no edges in",
                "while ready is not empty:",
                "    n = take front of ready",
                "    add n to order",
                "    for each edge (n, m):",
                "        remove the edge",
                "        if m has no edges in:",
                "            add m to ready",
            ],
        },
    },
    "scatter": {"dots": {"data": [[1, 2], [2, 3.2], [3, 5], [4, 4.3]]}},
    "parametric_curve": {
        "curves": {"s": {"centre": [0, 0], "radius": 0.1, "start": [0.1, 0], "points": 64}}
    },
    "area_under": {"areas": {"A": [2, 2, 4.5]}, "spans": {"A": [[0, 2], [0, 2], [0, 3]]}},
    "projection": {
        "feet": {
            "da": [[1.7, 0], [1.7, 0], [1.7, 0], [1.7, 0]],
            "db": [[2.3, 0], [2.3, 0], [2.3, 0], [2.3, 0]],
            "ha": [[0, 2.7], [0, 2.7], [0, 2.7], [0, 2.7]],
            "hb": [[0, 3.3], [0, 3.3], [0, 3.3], [0, 3.3]],
        },
        "lengths": {
            "da": [2.7, 2.7, 2.7, 2.7],
            "db": [3.3, 3.3, 3.3, 3.3],
            "ha": [1.7, 1.7, 1.7, 1.7],
            "hb": [2.3, 2.3, 2.3, 2.3],
        },
    },
    "callout": {"aims": {"hash": "buckets.5"}, "notes": {"hash": "hash(mykey) = 5"}},
    "plane": {"spans": {"pl": [[0, 4], [0, 3]]}, "numbers": {"pl": 8}},
    "matrix_grid": {"grids": {"P": [2, 2], "xnew": [2, 1]}},
    "histogram": {"bins": {"means": [12, 74, 236, 348, 231, 86, 13]}},
    "matrix_on_space": {
        "ends": {
            "m_i_hat": [[0, 0], [1, 0]],
            "m_j_hat": [[0, 0], [0, 1]],
            "m_col1": [[0, 0], [3, 1]],
            "m_col2": [[0, 0], [1, 2]],
        }
    },
    "contour_plot": {"levels": {"hill": [3, 2, 1]}, "radii": {"hill": [1, 1.414214, 1.732051]}},
    "curve_marker": {
        "at": {"c_dot": [[-1.5, 2.25], [-1.5, 2.25], [1.5, 2.25]]},
        "readouts": {"c_dot": [None, "x = -1.5, f(x) = 2.25", "x = 1.5, f(x) = 2.25"]},
        "curves": {"c_curve": {"start": [-2, 4], "end": [2, 4], "points": 64}},
    },
    "pictogram": {"icons": {"crowd": [["sick", 1], ["healthy", 99]]}},
    "box": {
        "boxes": {"s_side": ["g.s", "g.a"], "t_side": ["g.b", "g.t"]},
        "captions": {"s_side": "S side", "t_side": "T side"},
    },
    "box_seats": {"boxes": {"ours": ["seats.2", "seats.3"]}},
    "box_bill": {"boxes": {"bill": ["m1", "m2", "m3", "m4"]}},
    "body": {"rests": {"m": ["track", 0.3]}, "labels": {"m": "x = 0.3 m"}},
    "gauge": {"needles": {"clock": [150, 90, 0]}, "labels": {"clock": "timeout 0 ms"}},
    "vector_field": {"arrows": {"ef": 16}},
    "derivation": {
        "lines": ["d_start", "d_middle", "d_result"],
        "tag": "d_tag",
        "region": "side",
        "entered": [
            [],
            ["d_start"],
            ["d_start", "d_middle"],
            ["d_start", "d_middle", "d_result", "d_tag"],
        ],
        "tags": {"d_result": [None, None, None, "area from 0 to 2"]},
    },
    "graph": {},
    "binary_search": {
        "windows": {
            "s_window": ["xs"],
            "s_halved": ["xs.4", "xs.5", "xs.6", "xs.7"],
            "s_quartered": ["xs.6", "xs.7"],
            "s_hit": ["xs.6"],
        },
        "entered": [
            ["s_window"],
            ["s_window", "s_halved"],
            ["s_window", "s_halved", "s_quartered"],
            ["s_window", "s_halved", "s_quartered", "s_hit"],
        ],
        "captions": {"s_window": "search window", "s_hit": "found"},
    },
    "plot": {
        "names": {"ax": ["x", "y"]},
        "colors": {"f": "accent", "g": "highlight"},
        "numbers": {"ax": 11},
    },
    "timeline": {
        "dates": {"history": [1947, 1948, 1958, 1971]},
        "labels": {"history": "computing hardware"},
    },
    "funnel": {
        "parts": ["signup.visitors", "signup.signups", "signup.paying"],
        "widths": [1, 0.4, 0.2],
    },
    "cycle": {
        "stages": ["evaporation", "condensation", "precipitation", "collection"],
        "labels": {"water": "the water cycle"},
    },
    "neural_network": {
        "values": {
            "net": [
                [["1", "0.5"], [], []],
                [["1", "0.5"], ["0.6", "0.75", "0"], ["1.02"]],
                [["1", "0.5"], ["0.6", "0.75", "0"], ["-0.03"]],
            ]
        },
        "labels": {"net": "w: middle node to output"},
    },
    "pie": {
        "shares": {"budget": [900 / 1800, 450 / 1800, 300 / 1800, 150 / 1800]},
        "labels": {"budget": "a monthly budget of 1800"},
    },
    "tree": {
        "levels": [["Rose"], ["Ann", "Tom"], ["Lily", "Sam", "Kate"]],
        "children": {"Rose": ["Ann", "Tom"], "Ann": ["Lily", "Sam"], "Tom": ["Kate"]},
        "caption": "three generations",
    },
    "bell_curve": {
        "entered": [
            [],
            ["n_curve", "n_top"],
            ["n_curve", "n_top", "n_low", "n_high"],
            ["n_curve", "n_top", "n_low", "n_high", "n_shade"],
        ],
        "at": {"n_top": [0, 0.398942], "n_low": [-1, 0.241971], "n_high": [1, 0.241971]},
        "areas": {"n_shade": 0.682689},
    },
    "free_body": {
        "ends": {
            "c_force1": [[0, 0], [0, -4]],
            "c_force2": [[0, 0], [0, 4]],
            "c_force3": [[0, 0], [3, 0]],
        },
        "labels": {"c_force1": "weight 4 N", "c_force2": "normal 4 N", "c_force3": "push 3 N"},
        "entered": [
            [],
            ["c_force1"],
            ["c_force1", "c_force2"],
            ["c_force1", "c_force2", "c_force3"],
        ],
    },
    "balance": {
        "texts": [["x", "1"], ["1"]],
        "counts": [[[1, 3], [7]], [[1, 3], [7]], [[1, 0], [4]]],
        "labels": {"s": "both sides weigh the same"},
    },
    "grid": {
        "walls": ["c1", "c2", "e2", "a3", "e3", "a4", "b4", "c4"],
        "start": "a1",
        "goal": "f4",
        "path": ["a1", "b1", "b2", "b3", "c3", "d3", "d4", "e4", "f4"],
        "caption": "shortest path",
    },
    "particle_box": {
        "groups": ["oxygen", "nitrogen"],
        "dots": [40, 40],
        "labels": {"gas": "two gases mixing"},
    },
    "venn": {
        "sets": ["cats", "dogs"],
        "texts": ["12", "5", "9"],
        "members": [[0], [0, 1], [1]],
        "labels": {"pets": "families with a pet"},
    },
    "part_bar": {
        "parts": ["walk", "bus", "cycle"],
        "values": ["12", "10", None],
        "over": [None, None, "?"],
        "whole": "30 pupils",
    },
    "unit_circle": {
        "ends": {
            "u_radius": [[0, 0], [0.6, 0.8]],
            "u_cos_leg": [[0, 0], [0.6, 0]],
            "u_sin_leg": [[0.6, 0], [0.6, 0.8]],
        },
        "curves": {
            "u_circle": {"radius": 1, "start": [1, 0], "end": [1, 0]},
            "u_arc": {"radius": 0.3, "start": [0.3, 0], "end": [0.18, 0.24]},
        },
        "labels": {
            "u_circle": "unit circle",
            "u_arc": "theta",
            "u_cos_leg": "cos theta",
            "u_sin_leg": "sin theta",
        },
    },
    "layers": {
        "parts": ["earth.crust", "earth.mantle", "earth.outer_core", "earth.inner_core"],
        "thick": [35, 2885, 2270, 1216],
        "names": ["crust", "mantle", "outer core", "inner core"],
        "notes": [
            "thin solid rock",
            "hot slowly flowing rock",
            "liquid iron and nickel",
            "solid iron",
        ],
        "visited": "outer_core",
    },
    "shape": {
        "corners": [
            [[0, 0], [6, 0], [1, 3]],
            [[0, 0], [6, 0], [3, 3]],
            [[0, 0], [6, 0], [3, 3]],
        ],
        "degrees": [[72, 31, 77], [45, 45, 90], [45, 45, 90]],
        "lengths": [["6", "5.83", "3.16"], ["6", "4.24", "4.24"], ["6", "4.24", "4.24"]],
        "height": "h = 3",
        "labels": {"abc": "C slides parallel to AB"},
    },
    "stack": {
        "steps": [
            ["main"],
            ["main", "fact3"],
            ["main", "fact3", "fact2", "fact1"],
            ["main", "fact3", "fact2"],
            ["main"],
        ],
        "frames": {"main": "answer = ?", "fact3": "n = 3", "fact2": "n = 2", "fact1": "n = 1"},
        "labels": {"calls": "call stack"},
    },
    "curve_crossing": {
        "dials": {"fixed": [30, 30, 30, 30, 48]},
        "at": {"be_cross": [[5, 50], [5, 50], [5, 50], [5, 50], [8, 80]]},
        "readouts": {"be_cross": [None, None, None, "break-even (5, 50)", "break-even (8, 80)"]},
        "curves": {
            "revenue": [[[0, 0], [10, 100]]] * 5,
            "cost": [[[0, 30], [10, 70]]] * 4 + [[[0, 48], [10, 88]]],
        },
    },
    "wave": {"marked": "w", "time": [0, 2, 2]},
    "atom": {
        "particles": {"na": {"protons": 11, "neutrons": 12, "shells": [2, 8, 1]}},
        "labels": {"na": "sodium"},
    },
}


def scene_fixture(name: str) -> str:
    script = parse_script(SCRIPTS[name])
    assert not isinstance(script, list), "\n".join(error.render() for error in script)
    data, problems = compile_scene(script, DRAFTS, THEME)
    assert data is not None, "\n".join(problem.render() for problem in problems)
    dump = json.loads(
        json.dumps({"scene": data.model_dump(mode="json"), "expected": EXPECTED[name]})
    )
    return json.dumps(dump, indent=1, sort_keys=True) + "\n"


def tex_fixture() -> str:
    tables = {
        "accents": list(_ACCENTS),
        "delimiters": sorted(DELIMITERS),
        "environments": list(_ENVIRONMENTS),
        "symbols": sorted(SYMBOLS),
    }
    return json.dumps(tables, indent=1, sort_keys=True) + "\n"


def cards_fixture() -> str:
    tables = {
        "motions": {
            verb: {"applies": card.applies, "extra": card.extra}
            for verb, card in DRAFTS.motions.items()
        },
        "blocks": {kind: {"attach": card.attach} for kind, card in DRAFTS.blocks.items()},
    }
    return json.dumps(tables, indent=1, sort_keys=True) + "\n"


def write_scene_fixtures() -> None:
    SCENES.mkdir(parents=True, exist_ok=True)
    for name in SCRIPTS:
        (SCENES / f"{name}.json").write_text(scene_fixture(name))
    TEX.write_text(tex_fixture())
    CARDS.write_text(cards_fixture())


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_the_scene_fixture_is_current(name: str) -> None:
    assert (SCENES / f"{name}.json").read_text() == scene_fixture(name)


def test_every_scene_fixture_comes_from_a_script() -> None:
    assert sorted(path.stem for path in SCENES.glob("*.json")) == sorted(SCRIPTS)


def test_the_tex_fixture_is_current() -> None:
    assert TEX.read_text() == tex_fixture()


def test_the_cards_fixture_is_current() -> None:
    assert CARDS.read_text() == cards_fixture()
