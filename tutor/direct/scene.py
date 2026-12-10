from typing import Literal, NamedTuple

from pydantic import BaseModel

from tutor.motion.catalogue import CATALOGUE
from tutor.motion.check import compile_scene
from tutor.motion.language import STEPS_MAX, parse_script
from tutor.motion.schema import SceneData
from tutor.motion.theme import THEME

GRAPH_NODES_MAX = 5
GRAPH_LINKS_MAX = 10
NAME_CHARS_MAX = 1
ROW_ITEMS_MAX = 8
STACK_BELOW_GRAPH_MAX = 2
SCENE_STEPS_MAX = STEPS_MAX

_MOTIONS = {
    "row": "draw r",
    "visit": "visit g, {}",
    "enqueue": "enqueue r, {}",
    "dequeue": "dequeue r",
    "push": "push r, {}",
    "pop": "pop_top r",
}


class Change(BaseModel):
    verb: Literal["row", "visit", "enqueue", "dequeue", "push", "pop"]
    item: str | None


class StageScene(BaseModel):
    scene_id: str
    nodes: list[str]
    links: list[tuple[str, str]]
    row: Literal["queue", "stack"] | None
    drawn_row: bool
    items: list[str]
    visited: list[str]
    steps: list[Change]
    folded: bool


class SceneFault(Exception):
    pass


class Send(NamedTuple):
    scene: StageScene
    play: int | None


def script(scene: StageScene) -> str:
    lines, entry = [], []
    if scene.nodes:
        edges = ", ".join(f"({a}, {b})" for a, b in scene.links)
        lines.append(f"g = graph nodes [{', '.join(scene.nodes)}] edges [{edges}]")
        entry.append("draw g")
    if scene.row is not None:
        below = " below g" if scene.nodes else ""
        items = ", ".join(scene.items)
        lines.append(f'r = {scene.row} items [{items}] label "{scene.row}"{below}')
        if scene.drawn_row:
            entry.append("draw r")
    stages = ["; ".join(entry)]
    if scene.visited:
        stages.append("; ".join(f"visit g, {node}" for node in scene.visited))
    lines.append(f"step 1: {' then '.join(stages)}")
    lines += [
        f"step {n}: {_MOTIONS[change.verb].format(change.item)}"
        for n, change in enumerate(scene.steps, start=2)
    ]
    return "\n".join(lines)


def compiled(scene: StageScene) -> SceneData:
    parsed = parse_script(script(scene))
    if isinstance(parsed, list):
        raise SceneFault("parse")
    data, problems = compile_scene(parsed, CATALOGUE, THEME)
    if data is None:
        raise SceneFault(next(problem.code for problem in problems if problem.severity == "error"))
    return data


def sends(scene: StageScene, settle: bool = False) -> list[Send]:
    if settle:
        return [Send(scene, None)]
    if scene.folded:
        return [Send(scene.model_copy(update={"steps": [], "folded": False}), None), Send(scene, 2)]
    return [Send(scene, len(scene.steps) + 1)]


def now(scene: StageScene) -> tuple[list[str], list[str]]:
    visited, items = list(scene.visited), list(scene.items)
    for change in scene.steps:
        match change.verb:
            case "visit":
                visited.append(change.item)
            case "enqueue" | "push":
                items.append(change.item)
            case "dequeue":
                del items[0]
            case "pop":
                del items[-1]
    return visited, items
