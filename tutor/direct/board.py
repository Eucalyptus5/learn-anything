import re
from collections.abc import Iterable
from itertools import groupby
from typing import Literal

from pydantic import BaseModel

# the page mirrors every *_MAX name in this module, so the scene's limits are not imported by name
from tutor.direct import scene as stage
from tutor.direct.reply import Data
from tutor.motion.check import reserved_names, source_problems
from tutor.motion.theme import THEME

OUTLINE_PARTS_MIN = 3
OUTLINE_PARTS_FIRST_MAX = 10
OUTLINE_PARTS_MAX = 12
OUTLINE_GROUPS_MAX = 4
OUTLINE_PART_NAME_CHARS_MAX = 48
OUTLINE_GROUP_NAME_CHARS_MAX = 32

ARRAY_CELLS_MIN = 1
ARRAY_CELLS_MAX = 16
ARRAY_CELL_CHARS_MAX = 6
ARRAY_ARROWS_MAX = 3
ARRAY_ARROW_LABEL_CHARS_MAX = 10

TABLE_COLUMNS_MIN = 2
TABLE_COLUMNS_MAX = 6
TABLE_HEADER_CELL_CHARS_MAX = 14
TABLE_ROW_CELL_CHARS_MAX = 28
TABLE_ROWS_MAX = 8

CHAIN_STEPS_MAX = 6
CHAIN_STEP_CHARS_MAX = 90

Reason = Literal["shape", "limit", "no_target", "source", "fixed", "name", "placeholder"]
RowKind = Literal["queue", "stack"]

# stand-in words for examples of the line grammar: a field equal to one was copied, not written
PLACEHOLDERS = frozenset(
    {
        "part1",
        "part2",
        "part3",
        "cell1",
        "cell2",
        "head1",
        "head2",
        "step1",
        "node1",
        "node2",
        "item1",
        "item2",
    }
)

_NAME = re.compile(rf"[A-Za-z][A-Za-z0-9]{{0,{stage.NAME_CHARS_MAX - 1}}}")
_RESERVED = reserved_names(THEME)
# a mark other than the hyphen is a link of the wrong shape; a word the library refuses is a name
_MISJOINED = re.compile(r"[^\w ]")
_ROW_OF = {"ENQUEUE": "queue", "PUSH": "stack", "DEQUEUE": "queue", "POP": "stack"}


class Refusal(BaseModel):
    keyword: str
    body: str
    reason: Reason


class Part(BaseModel):
    n: int
    name: str
    group: str | None
    state: Literal["left", "here", "passed"]


class Arrow(BaseModel):
    label: str
    cell: int


class ArrayPicture(BaseModel):
    kind: Literal["array"]
    cells: list[str]
    arrows: list[Arrow]
    mark: int | None


class TablePicture(BaseModel):
    kind: Literal["table"]
    header: list[str]
    rows: list[list[str]]
    mark: int | None


class ChainPicture(BaseModel):
    kind: Literal["chain"]
    steps: list[str]
    mark: int | None


Picture = ArrayPicture | TablePicture | ChainPicture


class _Refused(Exception):
    def __init__(self, reason: Reason) -> None:
        super().__init__(reason)
        self.reason: Reason = reason


def _plain(text: str) -> bool:
    return all(" " <= char <= "~" for char in text)


def _fields(text: str, sep: str | None = None) -> list[str]:
    # split() and strip() drop a tab or a no-break space unseen, so the check comes first
    if not _plain(text):
        raise _Refused("shape")
    fields = [field.strip() for field in text.split(sep)]
    if not fields or not all(fields):
        raise _Refused("shape")
    if not PLACEHOLDERS.isdisjoint(fields):
        raise _Refused("placeholder")
    return fields


def _number(field: str) -> int:
    if not (field.isascii() and field.isdigit()):
        raise _Refused("shape")
    # int() raises past 4300 digits, and three digits already exceed every count
    return int(field.lstrip("0")[:3] or "0")


def _read_arrows(text: str) -> list[Arrow]:
    arrows = []
    for field in _fields(text, ","):
        label, *cell = _fields(field, "@")
        if len(cell) != 1:
            raise _Refused("shape")
        arrows.append(Arrow(label=label, cell=_number(cell[0])))
    if len(arrows) > ARRAY_ARROWS_MAX or any(
        len(arrow.label) > ARRAY_ARROW_LABEL_CHARS_MAX for arrow in arrows
    ):
        raise _Refused("limit")
    return arrows


def _exist(numbers: Iterable[int], count: int) -> None:
    if any(not 1 <= number <= count for number in numbers):
        raise _Refused("no_target")


def _scan(fields: Iterable[str]) -> None:
    if any(source_problems(field, 0, 0) for field in fields):
        raise _Refused("source")


def _one(body: str) -> str:
    fields = _fields(body, ",")
    if len(fields) != 1:
        raise _Refused("shape")
    return fields[0]


def _names(names: Iterable[str]) -> None:
    if not all(_NAME.fullmatch(name) and name not in _RESERVED for name in names):
        raise _Refused("name")


def _row_max(kind: RowKind, beneath: bool) -> int:
    return stage.STACK_BELOW_GRAPH_MAX if beneath and kind == "stack" else stage.ROW_ITEMS_MAX


def _after(scene: stage.StageScene, change: stage.Change, fold: bool = False) -> stage.StageScene:
    fold = fold or len(scene.steps) == stage.SCENE_STEPS_MAX - 1
    if fold:
        visited, items = stage.now(scene)
        start = {"visited": visited, "items": items, "drawn_row": scene.row is not None}
        scene = scene.model_copy(update={**start, "steps": []})
    return scene.model_copy(update={"steps": [*scene.steps, change], "folded": fold})


class Board:
    def __init__(self) -> None:
        self.parts: list[Part] = []
        self.picture: Picture | None = None
        self.scene: stage.StageScene | None = None
        self.closing: Literal["done", "stopped"] | None = None
        self.ended = False
        self._scenes = 0
        self._table_refused = False

    def apply(self, data: Data) -> Refusal | None:
        try:
            self._take(data.keyword, data.body)
        except _Refused as refused:
            return Refusal(keyword=data.keyword, body=data.body, reason=refused.reason)
        return None

    def reply_over(self) -> None:
        self._table_refused = False

    def open_parts(self) -> list[Part]:
        return [part for part in self.parts if part.state != "passed"]

    def text(self) -> str:
        lines = ["Outline:" if self.parts else "Outline: none"]
        for group, parts in groupby(self.parts, lambda part: part.group):
            if group is not None:
                lines.append(f"  {group}")
            for part in parts:
                state = "" if part.state == "left" else f" ({part.state})"
                lines.append(f"    {part.n}. {part.name}{state}")
        scene = self.scene
        if scene is not None:
            visited, items = stage.now(scene)
            if scene.nodes:
                linked = {node for link in scene.links for node in link}
                lone = [node for node in scene.nodes if node not in linked]
                lines.append("Graph: " + ", ".join([*map("-".join, scene.links), *lone]))
                lines.append("Visited: " + (", ".join(visited) or "none"))
            if scene.row is not None:
                lines.append(f"{scene.row.capitalize()}: " + (", ".join(items) or "empty"))
        match self.picture:
            case None if scene is None:
                lines.append("Stage: empty")
            case ArrayPicture(cells=cells, arrows=arrows, mark=mark):
                lines.append("Array: " + ", ".join(cells))
                if arrows:
                    pointed = ", ".join(f"{arrow.label} at {arrow.cell}" for arrow in arrows)
                    lines.append(f"Arrows: {pointed}")
                if mark is not None:
                    lines.append(f"Marked: cell {mark}")
            case TablePicture(header=header, rows=rows, mark=mark):
                lines.append("Table: " + ", ".join(header))
                lines.extend(f"  {n}. " + ", ".join(row) for n, row in enumerate(rows, 1))
                if mark is not None:
                    lines.append(f"Marked: row {mark}")
            case ChainPicture(steps=steps, mark=mark):
                lines.append("Chain:")
                lines.extend(f"  {n}. {step}" for n, step in enumerate(steps, 1))
                if mark is not None:
                    lines.append(f"Marked: step {mark}")
        return "\n".join(lines)

    def _take(self, keyword: str, body: str) -> None:
        match keyword:
            case "OUTLINE":
                self._outline(body)
            case "HERE":
                self._here(body)
            case "PASSED":
                self._passed(body)
            case "ADD":
                self._add(body)
            case "ARRAY":
                self._array(body)
            case "ARROWS":
                self._arrows(body)
            case "TABLE":
                self._table_refused = True
                self._table(body)
                self._table_refused = False
            case "ROW":
                self._row(body)
            case "STEP":
                self._step(body)
            case "MARK":
                self._mark(body)
            case "GRAPH":
                self._graph(body)
            case "QUEUE" | "STACK":
                self._scene_row(keyword.lower(), body)
            case "VISIT":
                self._visit(body)
            case "ENQUEUE" | "PUSH":
                self._put_on(keyword, body)
            case "DEQUEUE" | "POP":
                self._take_off(keyword)
            case "CLEAR":
                self.picture = self.scene = None
            case "CLOSE":
                closing = _one(body)
                if closing not in ("done", "stopped"):
                    raise _Refused("shape")
                self.closing = closing
            case "END":
                if self.closing is None:
                    raise _Refused("no_target")
                self.ended = True

    def _outline(self, body: str) -> None:
        if self.parts:
            raise _Refused("fixed")
        segments = _fields(body, "|")
        named: list[tuple[str | None, str]] = []
        for segment in segments:
            *head, names = _fields(segment, ":")
            if len(head) > 1:
                raise _Refused("shape")
            named.extend((head[0] if head else None, name) for name in _fields(names, ";"))
        if (
            not OUTLINE_PARTS_MIN <= len(named) <= OUTLINE_PARTS_FIRST_MAX
            or len(segments) > OUTLINE_GROUPS_MAX
            or any(len(name) > OUTLINE_PART_NAME_CHARS_MAX for _, name in named)
            or any(group and len(group) > OUTLINE_GROUP_NAME_CHARS_MAX for group, _ in named)
        ):
            raise _Refused("limit")
        _scan({text for pair in named for text in pair if text})
        self.parts = [
            Part(n=n, name=name, group=group, state="left")
            for n, (group, name) in enumerate(named, 1)
        ]

    def _here(self, body: str) -> None:
        n = _number(_one(body))
        _exist([n], len(self.parts))
        self.parts = [
            part
            if part.state == "passed"
            else part.model_copy(update={"state": "here" if part.n == n else "left"})
            for part in self.parts
        ]

    def _passed(self, body: str) -> None:
        numbers = {_number(field) for field in _fields(body)}
        _exist(numbers, len(self.parts))
        self.parts = [
            part.model_copy(update={"state": "passed"}) if part.n in numbers else part
            for part in self.parts
        ]

    def _add(self, body: str) -> None:
        if not body or not _plain(body):
            raise _Refused("shape")
        if body in PLACEHOLDERS:
            raise _Refused("placeholder")
        if len(body) > OUTLINE_PART_NAME_CHARS_MAX or len(self.parts) >= OUTLINE_PARTS_MAX:
            raise _Refused("limit")
        if not self.parts:
            raise _Refused("no_target")
        _scan([body])
        last = self.parts[-1]
        self.parts = [*self.parts, Part(n=last.n + 1, name=body, group=last.group, state="left")]

    def _array(self, body: str) -> None:
        cells_text, *arrows_text = _fields(body, "|")
        if len(arrows_text) > 1:
            raise _Refused("shape")
        cells = _fields(cells_text, ",")
        arrows = _read_arrows(arrows_text[0]) if arrows_text else []
        if not ARRAY_CELLS_MIN <= len(cells) <= ARRAY_CELLS_MAX or any(
            len(cell) > ARRAY_CELL_CHARS_MAX for cell in cells
        ):
            raise _Refused("limit")
        _exist((arrow.cell for arrow in arrows), len(cells))
        _scan([*cells, *(arrow.label for arrow in arrows)])
        self.picture = ArrayPicture(kind="array", cells=cells, arrows=arrows, mark=None)
        self.scene = None

    def _arrows(self, body: str) -> None:
        arrows = _read_arrows(body)
        array = self.picture
        if not isinstance(array, ArrayPicture):
            raise _Refused("no_target")
        _exist((arrow.cell for arrow in arrows), len(array.cells))
        _scan(arrow.label for arrow in arrows)
        self.picture = array.model_copy(update={"arrows": arrows})

    def _table(self, body: str) -> None:
        header = _fields(body, ",")
        if not TABLE_COLUMNS_MIN <= len(header) <= TABLE_COLUMNS_MAX or any(
            len(cell) > TABLE_HEADER_CELL_CHARS_MAX for cell in header
        ):
            raise _Refused("limit")
        _scan(header)
        self.picture = TablePicture(kind="table", header=header, rows=[], mark=None)
        self.scene = None

    def _row(self, body: str) -> None:
        cells = _fields(body, ",")
        # the rows under a refused TABLE line were written for it, not for the table still up
        held = isinstance(self.picture, TablePicture) and not self._table_refused
        table = self.picture if held else None
        if table is not None and len(cells) != len(table.header):
            raise _Refused("shape")
        if any(len(cell) > TABLE_ROW_CELL_CHARS_MAX for cell in cells) or (
            table is not None and len(table.rows) >= TABLE_ROWS_MAX
        ):
            raise _Refused("limit")
        if table is None:
            raise _Refused("no_target")
        _scan(cells)
        self.picture = table.model_copy(update={"rows": [*table.rows, cells]})

    def _step(self, body: str) -> None:
        if not body or not _plain(body):
            raise _Refused("shape")
        if body in PLACEHOLDERS:
            raise _Refused("placeholder")
        chain = self.picture
        if not isinstance(chain, ChainPicture):
            chain = ChainPicture(kind="chain", steps=[], mark=None)
        if len(body) > CHAIN_STEP_CHARS_MAX or len(chain.steps) >= CHAIN_STEPS_MAX:
            raise _Refused("limit")
        _scan([body])
        self.picture = chain.model_copy(update={"steps": [*chain.steps, body]})
        self.scene = None

    def _mark(self, body: str) -> None:
        mark = None if body == "none" else _number(_one(body))
        match self.picture:
            case None:
                raise _Refused("no_target")
            case ArrayPicture(cells=items) | TablePicture(rows=items) | ChainPicture(steps=items):
                if mark is not None:
                    _exist([mark], len(items))
                self.picture = self.picture.model_copy(update={"mark": mark})

    def _stage(self, scene: stage.StageScene) -> None:
        self.scene = scene
        self.picture = None

    def _start(
        self, nodes: list[str], links: list[tuple[str, str]], row: RowKind | None, items: list[str]
    ) -> None:
        self._scenes += 1
        self._stage(
            stage.StageScene(
                scene_id=f"direct-{self._scenes}",
                nodes=nodes,
                links=links,
                row=row,
                drawn_row=row is not None,
                items=items,
                visited=[],
                steps=[],
                folded=False,
            )
        )

    def _graph(self, body: str) -> None:
        nodes: list[str] = []
        links: list[tuple[str, str]] = []
        for field in _fields(body, ","):
            ends = _fields(field, "-")
            if (
                len(ends) > 2
                or len(set(ends)) < len(ends)
                or set(ends) in map(set, links)
                or any(_MISJOINED.search(end) for end in ends)
            ):
                raise _Refused("shape")
            if len(ends) == 2:
                links.append((ends[0], ends[1]))
            nodes += [end for end in ends if end not in nodes]
        _names(nodes)
        if len(nodes) > stage.GRAPH_NODES_MAX or len(links) > stage.GRAPH_LINKS_MAX:
            raise _Refused("limit")
        _scan(nodes)
        self._start(nodes, links, None, [])

    def _scene_row(self, kind: RowKind, body: str) -> None:
        items = _fields(body, ",")
        if items == ["empty"]:
            items = []
        _names(items)
        graph = self.scene if self.scene is not None and self.scene.nodes else None
        if len(items) > _row_max(kind, graph is not None):
            raise _Refused("limit")
        _scan(items)
        if graph is None:
            self._start([], [], kind, items)
            return
        drawn = _after(graph, stage.Change(verb="row", item=None), fold=graph.row is not None)
        self._stage(drawn.model_copy(update={"row": kind, "items": items, "drawn_row": False}))

    def _visit(self, body: str) -> None:
        node = _one(body)
        scene = self.scene
        if scene is None or node not in scene.nodes or node in stage.now(scene)[0]:
            raise _Refused("no_target")
        self._stage(_after(scene, stage.Change(verb="visit", item=node)))

    def _put_on(self, keyword: str, body: str) -> None:
        item = _one(body)
        _names([item])
        scene = self.scene
        if scene is None or scene.row != _ROW_OF[keyword]:
            raise _Refused("no_target")
        if len(stage.now(scene)[1]) >= _row_max(scene.row, bool(scene.nodes)):
            raise _Refused("limit")
        _scan([item])
        self._stage(_after(scene, stage.Change(verb=keyword.lower(), item=item)))

    def _take_off(self, keyword: str) -> None:
        scene = self.scene
        if scene is None or scene.row != _ROW_OF[keyword] or not stage.now(scene)[1]:
            raise _Refused("no_target")
        self._stage(_after(scene, stage.Change(verb=keyword.lower(), item=None)))
