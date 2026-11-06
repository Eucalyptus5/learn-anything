import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from tutor.cost import TurnUsage
from tutor.lesson import Scene, Step
from tutor.motion.admit import Rejection
from tutor.motion.builder import BuilderSettings
from tutor.motion.catalogue import (
    CATALOGUE,
    BlockCard,
    Catalogue,
    MotionCard,
    MoveSpec,
    PatternCard,
    PropSpec,
    SettingSpec,
)
from tutor.motion.check import compile_scene
from tutor.motion.language import parse_script
from tutor.motion.look import (
    LookConfig,
    LookResult,
    LookSamples,
    RestoreLook,
    StepLook,
    VariantLook,
)
from tutor.motion.report import (
    Box,
    LabelReport,
    LayoutReport,
    ObjectReport,
    Positions,
    RegionReport,
)
from tutor.motion.schema import CustomTable, DialValue, SceneData, Script
from tutor.motion.theme import THEME
from tutor.prompt import TurnPrompt
from tutor.reasoning import TurnChunk


def spec(key: str, kind: str, **extra: Any) -> SettingSpec:
    return SettingSpec(key=key, type=kind, **extra)


def prop(name: str, value: float | list[str], **extra: Any) -> PropSpec:
    if isinstance(value, list):
        return PropSpec(name=name, value=value, **extra)
    return PropSpec(name=name, value=value, **({"low": 0.0, "high": 1.0} | extra))


STROKE = [prop("drawn", 0.0), prop("opacity", 1.0), prop("highlight", 0.0)]
DOT = [prop("opacity", 0.0), prop("highlight", 0.0)]


def block(kind: str, family: str, example: str, **extra: Any) -> BlockCard:
    fields: dict[str, Any] = {
        "value": None,
        "settings": [],
        "props": STROKE,
        "attach": None,
        "major": False,
        "live_drawable": False,
        "summary": f"a {kind}",
        "card": f"{kind}: the test card.",
        "approved": True,
    }
    return BlockCard(kind=kind, family=family, example=example, **(fields | extra))


def motion(verb: str, family: str, applies: list[str], example: str, **extra: Any) -> MotionCard:
    fields: dict[str, Any] = {
        "settings": [],
        "moves": [],
        "flourish": False,
        "extra": "none",
        "summary": f"{verb} its target",
        "card": f"{verb}: the test card.",
        "approved": True,
    }
    return MotionCard(
        verb=verb, family=family, applies=applies, example=example, **(fields | extra)
    )


def _moves(name: str, to: float | str) -> list[MoveSpec]:
    return [MoveSpec(target="prop", prop=name, to=to)]


KINDS = [
    "axes",
    "plot",
    "point",
    "tangent",
    "math",
    "graph",
    "queue",
    "containers",
    "flow",
    "callout",
    "label",
]

_BLOCKS = [
    block(
        "axes",
        "spaces",
        "ax = axes x -3..3 y 0..9",
        settings=[
            spec("x", "span", required=True),
            spec("y", "span", required=True),
            spec("in", "region"),
            spec("label", "text"),
        ],
    ),
    block(
        "plot",
        "functions",
        'f = plot "x^2" on ax',
        major=True,
        value=spec("value", "expr", required=True, params=["x"]),
        settings=[
            spec("on", "ref", kinds=["axes"], required=True),
            spec("color", "role"),
            spec("label", "text"),
        ],
    ),
    block(
        "point",
        "attached",
        "p = point on f at 1.5",
        attach="on",
        live_drawable=True,
        props=DOT,
        settings=[
            spec("on", "ref", kinds=["plot"], required=True),
            spec("at", "expr", required=True, dial=True),
            spec("label", "text"),
            spec("color", "role"),
        ],
    ),
    block(
        "tangent",
        "attached",
        "t = tangent of f at p",
        attach="of",
        settings=[
            spec("of", "ref", kinds=["plot"], required=True),
            spec("at", "ref", kinds=["point"], required=True),
            spec("color", "role"),
        ],
    ),
    block(
        "callout",
        "attached",
        'c = callout "the minimum" of p',
        props=DOT,
        attach="of",
        value=spec("value", "text", required=True),
        settings=[spec("of", "ref", required=True)],
    ),
    block(
        "label",
        "attached",
        'slope = label "slope 0.73" on t',
        attach="on",
        live_drawable=True,
        value=spec("value", "text", required=True),
        settings=[spec("on", "ref", required=True), spec("color", "role")],
    ),
    block(
        "iterate",
        "control",
        'xs = iterate from 2.6 next "x - lr * 2*x" count 8',
        props=[],
        settings=[
            spec("from", "number", required=True),
            spec("next", "expr", required=True, params=["x"]),
            spec("count", "number", required=True, dial=True),
        ],
    ),
    block(
        "dial",
        "control",
        "lr = dial 0.3 range 0.05..0.9 live",
        props=[],
        value=spec("value", "number", required=True),
        settings=[spec("range", "span"), spec("by", "number")],
    ),
    block(
        "math",
        "text",
        'm = math "a^2 + b^2 = c^2"',
        major=True,
        live_drawable=True,
        value=spec("value", "tex", required=True),
        settings=[spec("in", "region"), spec("below", "ref"), spec("color", "role")],
    ),
    block(
        "graph",
        "structures",
        "g = graph nodes [a, b] edges [(a, b)]",
        major=True,
        props=[*STROKE, prop("visited", [])],
        settings=[
            spec("nodes", "list", required=True),
            spec("edges", "list", required=True),
            spec("in", "region"),
        ],
    ),
    block(
        "queue",
        "structures",
        "q = queue items [a]",
        props=[*STROKE, prop("items", [], from_setting="items")],
        settings=[spec("items", "list", required=True), spec("below", "ref"), spec("in", "region")],
    ),
    block(
        "containers",
        "systems",
        "jar = containers capacity 100 level 0.4",
        major=True,
        props=[*STROKE, prop("level", 0.0, from_setting="level")],
        settings=[
            spec("capacity", "number", required=True),
            spec("level", "number", required=True),
            spec("in", "region"),
        ],
    ),
    block(
        "flow",
        "systems",
        "i = flow into jar rate 0.2",
        settings=[
            spec("into", "ref", kinds=["containers"]),
            spec("from", "ref", kinds=["containers"]),
            spec("rate", "number", required=True, dial=True),
        ],
    ),
]

CUSTOM = block(
    "custom",
    "control",
    'w = custom reads [t] size (4, 2) code "(d) => []"',
    major=True,
    experimental=True,
    settings=[
        spec("reads", "list", required=True),
        spec("size", "tuple", required=True),
        spec("code", "text", required=True),
    ],
)

_MOTIONS = [
    motion(
        "draw",
        "enter",
        ["axes", "plot", "graph", "queue", "containers", "flow", "custom"],
        "step 1: draw ax",
        moves=_moves("drawn", 1.0),
    ),
    motion("write", "enter", ["math", "label"], "step 1: write m", moves=_moves("drawn", 1.0)),
    motion("pop", "enter", ["point", "callout"], "step 1: pop p", moves=_moves("opacity", 1.0)),
    motion("sweep", "enter", ["tangent"], "step 1: sweep t", moves=_moves("drawn", 1.0)),
    motion("fade_out", "exit", KINDS, "step 2: fade_out p", moves=_moves("opacity", 0.0)),
    motion("highlight", "emphasis", KINDS, "step 2: highlight p", moves=_moves("highlight", 1.0)),
    motion("pulse", "emphasis", KINDS, "step 2: pulse p", flourish=True),
    motion(
        "turn",
        "change",
        ["dial"],
        "step 2: turn lr to 0.5",
        settings=[spec("to", "number", required=True)],
        moves=[MoveSpec(target="dial", to="setting")],
    ),
    motion(
        "walk", "change", ["dial"], "step 2: walk k", moves=[MoveSpec(target="dial", to="high")]
    ),
    motion(
        "visit",
        "change",
        ["graph"],
        "step 2: visit g, a",
        extra="node",
        moves=_moves("visited", "append"),
    ),
    motion(
        "enqueue",
        "change",
        ["queue"],
        "step 2: enqueue q, b",
        extra="item",
        moves=_moves("items", "append"),
    ),
    motion(
        "dequeue", "change", ["queue"], "step 2: dequeue q", moves=_moves("items", "drop_first")
    ),
    motion(
        "fill",
        "change",
        ["containers"],
        "step 2: fill jar to 0.8",
        settings=[spec("to", "number", required=True)],
        moves=_moves("level", "setting"),
    ),
]

_DESCENT_PATTERN = PatternCard(
    name="curve_descent",
    summary="a point stepping down a curve by a rate",
    slots=[
        spec("curve", "ref", kinds=["plot"], required=True),
        spec("grad", "expr", required=True, params=["x"]),
        spec("start", "number", required=True),
        spec("rate", "ref", kinds=["dial"], required=True),
    ],
    lines=[
        'xs = iterate from start next "x - rate * grad" count 8',
        "k = dial 0 range 0..7 by 1",
        "p = point on curve at xs[k]",
        "t = tangent of curve at p",
    ],
    beats={"arrive": "pop p; sweep t", "descend": "walk k"},
    card="curve_descent: the test card.",
    example='use pattern curve_descent as d with curve f, grad "2*x", start 2.6, rate lr',
    approved=True,
)

CARDS = Catalogue(
    families=CATALOGUE.families,
    blocks={card.kind: card for card in [*_BLOCKS, CUSTOM]},
    motions={card.verb: card for card in _MOTIONS},
    patterns={_DESCENT_PATTERN.name: _DESCENT_PATTERN},
)

DESCENT = r"""board side
ax = axes x -3..3 y 0..9
f = plot "x^2" on ax
lr = dial 0.3 range 0.05..0.9 live
use pattern curve_descent as d with curve f, grad "2*x", start 2.6, rate lr
m = math "x_{k+1} = x_k - \eta f'(x_k)" in side
step 1: draw ax; draw f
step 2: arrive d then write m
step 3: descend d over clause"""

BFS = """g = graph nodes [a, b, c, d] edges [(a, b), (a, c), (b, d)]
q = queue items [a] below g
step 1: draw g; draw q
step 2: visit g, a; dequeue q then enqueue q, b; enqueue q, c
step 3: visit g, b; dequeue q then enqueue q, d"""


FACTS = """board side
ax = axes x -3..3 y 0..9 in stage
f = plot "x^2" on ax color accent
g = plot "x + 1" on ax
m = math "y = x^2" in side
lr = dial 0.5 range 0..1 live
step 1: draw ax; draw f; draw g
step 2: write m then highlight g"""


TINY = """ax = axes x -3..3 y 0..9
f = plot "x^2" on ax
p = point on f at 1.5 label "start"
step 1: draw ax; draw f
step 2: pop p
"""
TINY3 = TINY + "step 3: fade_out p\n"

Placed = dict[str, tuple[str, str, Box]]


def box(x: float, y: float, w: float = 40.0, h: float = 30.0) -> Box:
    return Box(x=x, y=y, w=w, h=h)


AX_BOX = box(64, 64, 1472, 772)


def report(
    step: int,
    shown: Placed,
    *,
    board: str = "full",
    labels: list[LabelReport] | None = None,
    dials: dict[str, DialValue] | None = None,
    positions: Positions | None = None,
    progress: float = 1.0,
    settled: bool = True,
    smallest: float | None = 30.0,
    crowding: float = 0.2,
    moved: list[str] | None = None,
    hidden: Placed | None = None,
) -> LayoutReport:
    objects = [
        ObjectReport(name=name, kind=kind, region=region, box=at, visible=True, opacity=1.0)
        for name, (kind, region, at) in shown.items()
    ]
    objects += [
        ObjectReport(name=name, kind=kind, region=region, box=at, visible=False, opacity=0.0)
        for name, (kind, region, at) in (hidden or {}).items()
    ]
    regions = [
        RegionReport(
            name=name,
            box=box(rect.x, rect.y, rect.w, rect.h),
            count=sum(region == name for _, region, _ in shown.values()),
            crowding=crowding,
        )
        for name, rect in THEME.boards[board].items()
    ]
    return LayoutReport(
        step=step,
        progress=progress,
        settled=settled,
        dials=dials or {},
        objects=objects,
        labels=labels or [],
        regions=regions,
        smallest_text=smallest,
        moved_labels=moved or [],
        positions=positions,
        failed=None,
    )


def canned_look(scene: SceneData, ends: list[LayoutReport]) -> LookResult:
    return LookResult(
        opening=ends[0],
        steps=[
            StepLook(n=n, samples=[end], end=end, screenshot=f"{n}.png")
            for n, end in enumerate(ends, start=1)
        ],
        restore=[RestoreLook(n=n, show=end) for n, end in enumerate(ends, start=1)],
        variants=[],
        errors=[],
        ms=0,
    )


class FakeLook:
    def __init__(
        self,
        ends: list[LayoutReport],
        *,
        restore: list[LayoutReport] | None = None,
        samples: list[list[LayoutReport]] | None = None,
        variant_ends: dict[str, list[LayoutReport]] | None = None,
        errors: list[str] | None = None,
        tables: dict[str, CustomTable] | None = None,
        once: bool = False,
        opening: LayoutReport | None = None,
    ) -> None:
        self.ends = ends
        self.restore = ends if restore is None else restore
        self.samples = [[] for _ in ends] if samples is None else samples
        self.variant_ends = variant_ends or {}
        self.errors = errors or []
        self.tables = tables or {}
        self.once = once
        self.opening = report(0, {}) if opening is None else opening
        self.asked: list[LookSamples] = []

    async def __call__(
        self, scene: SceneData, *, samples: LookSamples, config: LookConfig
    ) -> LookResult:
        variant_ends = {} if self.once and self.asked else self.variant_ends
        self.asked.append(samples)
        played = zip(self.ends, self.samples, strict=True)
        return LookResult(
            opening=self.opening,
            steps=[
                StepLook(n=n, samples=seen, end=end, screenshot=None)
                for n, (end, seen) in enumerate(played, start=1)
            ],
            restore=[RestoreLook(n=n, show=show) for n, show in enumerate(self.restore, start=1)],
            variants=[
                VariantLook(name=variant.name, ends=variant_ends.get(variant.name, self.ends))
                for variant in samples.variants
            ],
            errors=self.errors,
            ms=5,
            tables=self.tables,
        )


FAKE_CHILD = """import json
import os
import sys
from pathlib import Path

request = json.loads(sys.stdin.read())
out = Path(request["config"]["out"])
(out / "request.json").write_text(json.dumps(request))
(out / "environ.json").write_text(json.dumps(sorted(os.environ)))
text = Path(sys.argv[1]).read_text()
if text:
    print(text)
sys.exit(int(sys.argv[2]))
"""


SCENE = Scene(
    id="descent",
    title="Stepping down the bowl",
    show="gradient descent on x squared from 2.6 at a rate the learner can turn",
    steps=[
        Step(show="the axes and the parabola"),
        Step(show="the start point and the update rule"),
        Step(show="the point walking down, one step per iterate"),
    ],
)

SAY = ["The axes and the bowl.", "The start point.", "The first step down."]
MODEL = "muse-spark-1.3-contributor"


class Round(NamedTuple):
    calls: list[tuple[str, str]]
    tokens: int = 500
    finish: str = "tool_calls"
    prose: str = ""
    hang: bool = False
    raises: BaseException | None = None


class ScriptedStream:
    def __init__(
        self,
        chunks: list[TurnChunk],
        finish_reason: str,
        usage: TurnUsage,
        hang: bool,
        raises: BaseException | None = None,
    ) -> None:
        self._chunks = chunks
        self._hang = hang
        self._raises = raises
        self.finish_reason = finish_reason
        self.usage = usage
        self.ran_out = finish_reason == "length"
        self.first_chunk_ms: int | None = None
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[TurnChunk]:
        try:
            if self._hang:
                await asyncio.Event().wait()
            if self._raises is not None:
                raise self._raises
            for chunk in self._chunks:
                yield chunk
        finally:
            self.closed = True


class ScriptedReasoning:
    def __init__(self, rounds: list[Round]) -> None:
        self._rounds = rounds
        self.prompts: list[TurnPrompt] = []
        self.max_tokens: list[int | None] = []
        self.settings: list[tuple[object, ...]] = []
        self.streams: list[ScriptedStream] = []

    def start_turn(
        self,
        prompt: TurnPrompt,
        tools: Sequence[dict] | None = None,
        effort: str | None = None,
        max_tokens: int | None = None,
        tool_choice: str | None = None,
        model: str | None = None,
        response_format: dict | None = None,
    ) -> ScriptedStream:
        n = len(self.prompts) + 1
        scripted = self._rounds[n - 1]
        self.prompts.append(prompt)
        self.max_tokens.append(max_tokens)
        self.settings.append((tools, effort, tool_choice, model))
        chunks = [TurnChunk(kind="spoken", text=scripted.prose)] if scripted.prose else []
        chunks += [
            TurnChunk(kind="tool_call", text=text, tool_call_id=f"call-{n}-{i}", tool_name=name)
            for i, (name, text) in enumerate(scripted.calls, start=1)
        ]
        usage = TurnUsage(prompt_tokens=1000, completion_tokens=scripted.tokens)
        stream = ScriptedStream(chunks, scripted.finish, usage, scripted.hang, scripted.raises)
        self.streams.append(stream)
        return stream


class FakeAdmit:
    def __init__(
        self, results: list[SceneData | Rejection], *, always: Rejection | None = None
    ) -> None:
        self._results = list(results)
        self._always = always
        self.calls: list[tuple[Script, list[str], SceneData | None]] = []
        self.configs: list[LookConfig] = []
        self.allowed: list[bool] = []
        self.steps: list[int | None] = []
        self.amounts: list[frozenset[float] | None] = []

    async def __call__(
        self,
        script: Script,
        say: list[str],
        previous: SceneData | None,
        *,
        config: LookConfig,
        catalogue: object,
        theme: object,
        allow_custom: bool,
        steps: int | None = None,
        amounts: frozenset[float] | None = None,
    ) -> SceneData | Rejection:
        self.calls.append((script, say, previous))
        self.amounts.append(amounts)
        self.configs.append(config)
        self.allowed.append(allow_custom)
        self.steps.append(steps)
        return self._always or self._results.pop(0)


def tiny() -> SceneData:
    script = parse_script(TINY)
    assert isinstance(script, Script), script
    scene, problems = compile_scene(script, CARDS, THEME)
    assert scene is not None, problems
    return scene


def descent_data() -> SceneData:
    script = parse_script(DESCENT)
    assert isinstance(script, Script), script
    scene, problems = compile_scene(script, CARDS, THEME)
    assert scene is not None, problems
    return scene


def settings(tmp_path: Path, rounds: int = 6, timeout_s: float = 600) -> BuilderSettings:
    return BuilderSettings(
        model=MODEL,
        effort="high",
        max_tokens=128000,
        rounds=rounds,
        timeout_s=timeout_s,
        look=LookConfig(chrome="/nonexistent/chrome", timeout_s=60, out=tmp_path),
    )


def call(name: str, **body: object) -> tuple[str, str]:
    return name, json.dumps(body)


def submit(script: str = TINY, say: list[str] | None = None) -> tuple[str, str]:
    return call("submit", script=script, say=SAY if say is None else say)


def look_call(script: str = TINY3, say: list[str] | None = None) -> tuple[str, str]:
    return call("look", script=script, say=SAY if say is None else say)
