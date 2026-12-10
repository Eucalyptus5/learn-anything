import random
import re
from collections import Counter
from itertools import combinations

import pytest

from tests.test_direct_board import EIGHT, EVERY_LINK, FIVE_STEPS, GRAPH, board
from tutor.direct.board import Board
from tutor.direct.reply import read_reply
from tutor.direct.scene import (
    GRAPH_LINKS_MAX,
    GRAPH_NODES_MAX,
    NAME_CHARS_MAX,
    ROW_ITEMS_MAX,
    STACK_BELOW_GRAPH_MAX,
    Change,
    SceneFault,
    Send,
    StageScene,
    compiled,
    now,
    script,
    sends,
)
from tutor.motion.catalogue import CATALOGUE
from tutor.motion.check import _reserved, compile_scene, reserved_names
from tutor.motion.language import parse_script
from tutor.motion.theme import THEME

SEQUENCES = 500
SEQUENCE_LINES = 20
STARTS = ("GRAPH", "GRAPH", "GRAPH", "QUEUE", "STACK", "ARRAY", "CLEAR")
CHANGES = (
    *["VISIT"] * 5,
    *["ENQUEUE", "PUSH"] * 3,
    *["DEQUEUE", "POP"] * 2,
    "QUEUE",
    "STACK",
)
START_ODDS = 0.06
STRAY_ODDS = 0.15
NODE_NAMES = "ABCDEFG"
ITEM_NAMES = "ABCDEFGHnsgr"
OUTSIDE = ("e", "x", "AB", "A1", "1", "New York")
LIBRARY_WORDS = {
    *("g", "r", "graph", "nodes", "edges", "queue", "stack", "items", "label", "below"),
    *("step", "then", "draw", "visit", "enqueue", "dequeue", "push", "pop_top"),
}


def staged(*lines: str) -> StageScene:
    made, refusals = board(*lines)
    assert refusals == []
    assert made.scene is not None
    return made.scene


def shown(scene: StageScene) -> tuple[list[str], list[str]]:
    last = compiled(scene).snapshots[-1]
    return last.get("g.visited", []), last.get("r.items", [])


def strayed(rng: random.Random, names: list[str]) -> list[str]:
    if names and rng.random() < STRAY_ODDS:
        names[rng.randrange(len(names))] = rng.choice(OUTSIDE)
    return names


def drawn(rng: random.Random, scene: StageScene | None) -> str:
    starts = scene is None or rng.random() < START_ODDS
    match rng.choice(STARTS if starts else CHANGES):
        case "GRAPH":
            nodes = strayed(rng, rng.sample(NODE_NAMES, rng.randint(1, GRAPH_NODES_MAX + 1)))
            pairs = list(combinations(nodes, 2))
            links = rng.sample(pairs, rng.randint(0, min(len(pairs), GRAPH_LINKS_MAX + 1)))
            linked = {node for link in links for node in link}
            lone = [node for node in nodes if node not in linked]
            return "GRAPH: " + ", ".join([*(f"{a}-{b}" for a, b in links), *lone])
        case "QUEUE" | "STACK" as word:
            most = rng.choice([STACK_BELOW_GRAPH_MAX + 1, ROW_ITEMS_MAX + 1])
            items = strayed(rng, rng.choices(ITEM_NAMES, k=rng.randint(0, most)))
            return f"{word}: " + (", ".join(items) or "empty")
        case "VISIT":
            stray = scene is None or not scene.nodes or rng.random() < STRAY_ODDS
            return f"VISIT: {rng.choice(NODE_NAMES if stray else scene.nodes)}"
        case "ENQUEUE" | "PUSH" as word:
            return f"{word}: {strayed(rng, [rng.choice(ITEM_NAMES)])[0]}"
        case "ARRAY":
            return "ARRAY: 1, 2, 3"
        case word:
            return word


def test_reserved_names_holds_the_librarys_words() -> None:
    assert reserved_names(THEME) == _reserved(THEME)
    assert {"e", "pi", "left", "in"} <= reserved_names(THEME)


def test_script_is_in_the_catalogues_forms() -> None:
    assert script(staged(*FIVE_STEPS)).splitlines() == [
        "g = graph nodes [A, B, C, D, E] edges [(A, B), (A, C), (B, D), (C, D), (C, E), (D, E)]",
        'r = queue items [A] label "queue" below g',
        "step 1: draw g",
        "step 2: draw r",
        "step 3: visit g, A",
        "step 4: dequeue r",
        "step 5: enqueue r, B",
    ]
    assert script(staged("GRAPH: A, B", "VISIT: B")).splitlines() == [
        "g = graph nodes [A, B] edges []",
        "step 1: draw g",
        "step 2: visit g, B",
    ]
    assert script(staged("STACK: empty", "PUSH: A", "POP")).splitlines() == [
        'r = stack items [] label "stack"',
        "step 1: draw r",
        "step 2: push r, A",
        "step 3: pop_top r",
    ]


def test_a_folded_script_starts_from_what_was_showing() -> None:
    scene = staged("GRAPH: A-B, C", "STACK: A", "VISIT: A", "VISIT: C", "POP", "PUSH: B")
    assert scene.folded is True
    assert script(scene).splitlines() == [
        "g = graph nodes [A, B, C] edges [(A, B)]",
        'r = stack items [] label "stack" below g',
        "step 1: draw g; draw r then visit g, A; visit g, C",
        "step 2: push r, B",
    ]


def test_now_is_the_state_after_every_step() -> None:
    assert now(staged(*FIVE_STEPS)) == (["A"], ["B"])
    scene = staged(*FIVE_STEPS, "ENQUEUE: C")
    assert now(scene) == (["A"], ["B", "C"])
    assert (scene.visited, scene.items) == (["A"], ["B"])
    assert now(staged("STACK: A, B", "PUSH: C", "POP", "POP")) == ([], ["A"])
    assert now(staged(GRAPH, "VISIT: C", "VISIT: A")) == (["C", "A"], [])


def test_the_owners_graph_compiles() -> None:
    data = compiled(staged(*FIVE_STEPS))
    assert len(data.steps) == 5
    assert data.snapshots[-1]["g.visited"] == ["A"]
    assert data.snapshots[-1]["r.items"] == ["B"]


def test_the_fullest_scene_compiles_inside_every_cap() -> None:
    scene = staged(
        EVERY_LINK,
        "VISIT: A",
        "VISIT: B",
        "VISIT: C",
        "VISIT: D",
        f"QUEUE: {EIGHT}",
        "VISIT: E",
        "DEQUEUE",
        "ENQUEUE: I",
        "DEQUEUE",
        "ENQUEUE: J",
    )
    assert len(scene.visited) == GRAPH_NODES_MAX
    assert len(scene.links) == GRAPH_LINKS_MAX
    assert (len(scene.items), scene.drawn_row) == (ROW_ITEMS_MAX, True)
    parsed = parse_script(script(scene))
    assert not isinstance(parsed, list)
    data, problems = compile_scene(parsed, CATALOGUE, THEME)
    assert problems == []
    assert data.snapshots[-1]["g.visited"] == ["A", "B", "C", "D", "E"]
    assert data.snapshots[-1]["r.items"] == ["C", "D", "E", "F", "G", "H", "I", "J"]


def test_a_fold_keeps_the_picture() -> None:
    before = staged(*FIVE_STEPS)
    after = staged(*FIVE_STEPS, "ENQUEUE: C")
    first, second = sends(after)
    assert shown(first.scene) == shown(before) == (["A"], ["B"])
    assert shown(second.scene) == (["A"], ["B", "C"])


def test_a_new_row_folds_to_the_graph_alone() -> None:
    before = staged(GRAPH, "QUEUE: A, B", "VISIT: A", "DEQUEUE")
    after = staged(GRAPH, "QUEUE: A, B", "VISIT: A", "DEQUEUE", "STACK: C")
    first, second = sends(after)
    assert shown(before) == (["A"], ["B"])
    kept = compiled(first.scene).snapshots[-1]
    assert (kept["g.visited"], kept["r.drawn"]) == (["A"], 0.0)
    drawn_again = compiled(second.scene).snapshots[-1]
    assert (drawn_again["g.visited"], drawn_again["r.items"]) == (["A"], ["C"])
    assert drawn_again["r.drawn"] == 1.0


def test_sends() -> None:
    graph = staged(GRAPH)
    assert sends(graph) == [Send(scene=graph, play=1)]
    row = staged("STACK: A, B")
    assert sends(row) == [Send(scene=row, play=1)]
    beneath = staged(GRAPH, "QUEUE: A")
    assert sends(beneath) == [Send(scene=beneath, play=2)]
    full = staged(*FIVE_STEPS)
    assert sends(full) == [Send(scene=full, play=5)]
    folded = staged(*FIVE_STEPS, "ENQUEUE: C")
    first, second = sends(folded)
    assert (first.scene.steps, first.play) == ([], None)
    assert first.scene.scene_id == folded.scene_id
    assert (first.scene.visited, first.scene.items) == (["A"], ["B"])
    assert second == Send(scene=folded, play=2)
    after = staged(*FIVE_STEPS, "ENQUEUE: C", "VISIT: B")
    assert sends(after) == [Send(scene=after, play=3)]
    for scene in (graph, full, folded):
        assert sends(scene, settle=True) == [Send(scene=scene, play=None)]


def test_a_scene_the_library_refuses_is_a_fault() -> None:
    scene = staged(GRAPH)
    with pytest.raises(SceneFault):
        compiled(scene.model_copy(update={"visited": ["Z"]}))
    with pytest.raises(SceneFault):
        compiled(scene.model_copy(update={"steps": [Change(verb="dequeue", item=None)]}))
    with pytest.raises(SceneFault):
        compiled(scene.model_copy(update={"nodes": ["A", "B)"]}))
    with pytest.raises(SceneFault):
        compiled(scene.model_copy(update={"steps": [Change(verb="visit", item="A")] * 5}))


def test_every_accepted_scene_compiles() -> None:
    rng = random.Random(21)
    seen: Counter[str] = Counter()
    for _ in range(SEQUENCES):
        made = Board()
        accepted: set[str] = set()
        for _ in range(SEQUENCE_LINES):
            was = made.scene
            line = drawn(rng, was)
            [data] = read_reply(line)
            refusal = made.apply(data)
            if refusal is not None:
                seen[refusal.reason] += 1
                assert made.scene is was
                continue
            scene = made.scene
            assert made.picture is None or scene is None
            if scene is None:
                continue
            assert scene is not was
            accepted |= set(re.findall(r"\w+", data.body)) - {"empty"}
            for send in sends(scene):
                last = compiled(send.scene).snapshots[-1]
                assert (last.get("g.visited", []), last.get("r.items", [])) == now(send.scene)
            assert last.get("g.drawn", 1.0) == last.get("r.drawn", 1.0) == 1.0
            written = set(re.findall(r"[A-Za-z_]\w*", script(scene)))
            assert written - LIBRARY_WORDS <= accepted
            assert all(len(name) <= NAME_CHARS_MAX for name in written - LIBRARY_WORDS)
            replaced = scene.folded and scene.steps[0].verb == "row" and was.row is not None
            seen["scene"] += 1
            seen["row replaced"] += replaced
            seen["sixth step"] += scene.folded and not replaced
            seen["stack beneath a graph"] += bool(scene.nodes) and scene.row == "stack"
            seen["queue beneath a graph"] += bool(scene.nodes) and scene.row == "queue"
            seen["row alone"] += not scene.nodes
            seen["every node visited"] += len(now(scene)[0]) == GRAPH_NODES_MAX
            seen["every link"] += len(scene.links) == GRAPH_LINKS_MAX
            seen["full row"] += len(now(scene)[1]) == ROW_ITEMS_MAX
    assert seen["scene"] >= 3000
    for kind in ("stack beneath a graph", "queue beneath a graph", "row alone"):
        assert seen[kind] >= 200, kind
    for kind in ("name", "limit", "no_target"):
        assert seen[kind] >= 200, kind
    for kind in ("row replaced", "sixth step", "full row"):
        assert seen[kind] >= 50, kind
    assert seen["every node visited"]
    assert seen["every link"]
