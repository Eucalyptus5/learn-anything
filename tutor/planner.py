import asyncio
import json
import logging
import re
import time
from collections.abc import Collection, Iterable, Sequence
from typing import TYPE_CHECKING

from pydantic import ValidationError

from tutor.lesson import Depth, LessonPlan, Mode, RouteEntry, Scene
from tutor.motion.catalogue import CATALOGUE, Catalogue
from tutor.prompt import Message, TurnPrompt
from tutor.reasoning import ReasoningClient
from tutor.tools.citations import extract_positions

if TYPE_CHECKING:
    from tutor.subject_map import MapView

logger = logging.getLogger(__name__)

PLAN_TOOL = "write_plan"
NO_TOOL_CALL = "planner: error: no tool call"
EMPTY_REPLY = "planner: error: empty reply"
POSITION_REFUSED = "planner: error: the plan names a source position"
TEACH_MISSING = "planner: error: a step has no teach line"
NAMES_REFUSED = "planner: error: a show line names pieces the list lacks: "
NEEDS = "needs:"
FULL_MIN = 4.0
BRIEF_MIN = 2.5
_ERROR = "planner: error: "
TOKEN = re.compile(r"(?<![A-Za-z0-9_])[a-z][a-z0-9_]*(?![A-Za-z0-9_])")


def planner_pieces(catalogue: Catalogue) -> str:
    lines = catalogue.index_text().split("\n")
    return "\n".join(line for line in lines if not line.startswith("motion "))


PIECES = planner_pieces(CATALOGUE)
PLANNER_PROMPT = (
    """
You plan a spoken lesson on one subject for one learner. A tutor teaches it aloud, scene by
scene, and one picture per scene is drawn from your words alone. You produce exactly one call
to write_plan and no prose.

Write a profile of the learner in a few sentences. Say only what the learner said and what
follows directly from it; invent no knowledge, gaps or preferences.

Write the scenes in teaching order. Each scene is one picture teaching one idea; a second idea
gets its own scene. A scene has a title under eight words, a show line saying what the picture
must show as a whole, and three to five steps. Each step has a teach line and a show line. The
teach line is what the voice teaches while the step is drawn, written about the subject, never
about the picture. The show line is the one visible change to the picture, written so that a
builder who has only that scene can draw it, with the numbers and the case. Every step adds,
moves or changes something on the canvas; no step only restates or keeps what is already there.

Each scene stands alone. Never refer to another scene or another picture, earlier or later;
where an earlier number matters, repeat the number. Never put a scene number on the canvas.

Text on the canvas is short labels, numbers and equations. A label is at most five words.
Explaining is the voice's job and goes in teach, so no caption, note or bubble holds a sentence.
The builder draws only the pieces listed under Pieces at the end, and nothing else. A show
line that adds a piece names it by its name in that list, written as listed, such as
number_line or curve_descent, and gives its numbers, as in stocks_and_flows: the tank starts
at 84 of 120; inflow 9, outflow 6. A show line holds no code, no place on the board and no
region; the builder lays the pieces out. A pattern is several pieces that arrive and move
together; name one where the scene is what its line describes. Prefer plain pieces: axes,
plot, point, vector, bars, box, label and math. A show line names a piece the list lacks in one
way only: when nothing in the list suits a step, its show line begins needs:, names the
missing piece, then says the picture in plain words, as in needs: a phase-portrait block;
paths spiralling in to one point.

The tutor asks a step's question, waits for the answer, then shows that step. Put a question
in ask only where predicting or explaining helps the learner, never one per scene by habit.
The step that carries a question is the step whose picture answers it. A scene's title, and
every step before the step that carries a question, never states, teaches or draws that
question's answer.

Connect the first new idea to what the learner said they know. Motivate each new quantity
before using it. Introduce every term and every piece of a formula in the scene that first
uses it, never later. Where the learner has an obvious objection or a simpler alternative,
give it a scene, and give one scene to each likely misconception at the place where it would
arise.

When a claim holds only in one case, such as one sign or one regime, say which case. Call a
quantity that is maximized an objective, not a loss.

Never write a file path, a line number or a name from source code: the tutor finds those by
searching while it teaches, and the pictures show only the idea. Write a library's or a
runtime's name without a file extension (Node, not Node.js). Scene ids are short, unique,
lowercase: letters, digits and hyphens.
""".strip()
    + "\n\nPieces:\n"
    + PIECES
)

RERUN = """

This is a rerun. The conversation above is what the learner and the tutor have said since the
plan was last written. The scenes whose ids are listed as protected are drawn or being drawn,
have their narration written or being written, are being shown to the learner, or come before
such a scene: return them exactly as they are, in the same positions, and never insert a scene
before them. Revise what comes after them for this learner: rewrite or drop any unprotected
scene, append scenes past the end if the learner needs them, and say in the profile what
changed."""


def _parameters() -> dict[str, object]:
    schema = LessonPlan.model_json_schema()
    schema.pop("title")
    for prop in schema["properties"].values():
        prop.pop("title")
    for definition in schema["$defs"].values():
        definition.pop("title")
        for prop in definition["properties"].values():
            prop.pop("title")
    schema["$defs"]["Step"]["required"] = ["teach", "show"]
    return schema


def named_paths(texts: Iterable[str]) -> int:
    return sum(1 for text in texts for position in extract_positions(text) if position.path)


def _named_paths(plan: LessonPlan) -> int:
    texts = [plan.profile]
    for scene in plan.scenes:
        texts += [scene.title, scene.show]
        texts += [text for step in scene.steps for text in (step.teach, step.show, step.ask)]
    return named_paths(texts)


def unknown_names(plan: LessonPlan, shown: str) -> list[str]:
    known = frozenset(TOKEN.findall(shown))
    unknown: list[str] = []
    for scene in plan.scenes:
        for show in [scene.show, *(step.show for step in scene.steps)]:
            for name in TOKEN.findall(show.split(NEEDS, 1)[0]):
                if "_" in name and name not in known and name not in unknown:
                    unknown.append(name)
    return unknown


PLAN_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": PLAN_TOOL,
            "description": (
                "Hand over the lesson plan: profile is the learner in a few sentences, scenes "
                "is the lesson in teaching order, each with three to five steps."
            ),
            "parameters": _parameters(),
        },
    }
]


def plan_prompt(
    subject: str,
    starting_from: str,
    folder: bool,
    plan: LessonPlan | None,
    protected: Sequence[str],
    transcript: list[Message],
) -> TurnPrompt:
    lines = [f"Subject: {subject}"]
    if starting_from:
        lines.append(f"Starting from: {starting_from}")
    if folder:
        lines.append("A folder of source code is attached; the tutor can search it while teaching.")
    system = PLANNER_PROMPT
    if plan is not None:
        system += RERUN
        lines.append(f"Protected: {', '.join(protected) or 'none'}")
        lines.append(f"Current plan: {plan.model_dump_json(by_alias=True)}")
    return TurnPrompt(system=system, history=list(transcript), user_text="\n".join(lines))


async def run_planner(
    reasoning: ReasoningClient,
    prompt: TurnPrompt,
    max_tokens: int,
    effort: str,
    model: str | None = None,
) -> LessonPlan | str:
    start = time.perf_counter()
    prose = 0
    call = None
    stream = reasoning.start_turn(
        prompt,
        tools=PLAN_TOOLS,
        effort=effort,
        max_tokens=max_tokens,
        # Meta's endpoint refuses tool_choice "required"
        tool_choice="auto",
        model=model,
    )
    async for chunk in stream:
        if chunk.kind == "spoken":
            prose += len(chunk.text)
        elif chunk.kind == "tool_call" and call is None:
            call = chunk
    if prose:
        logger.info("planner.prose chars=%d", prose)
    if call is None or not call.tool_name:
        if prose:
            return NO_TOOL_CALL
        logger.info("planner.empty finish=%s", stream.finish_reason)
        return EMPTY_REPLY
    if call.tool_name != PLAN_TOOL:
        logger.warning("planner.unexpected_tool chars=%d", len(call.text))
        return f"planner: error: unexpected tool {call.tool_name}"
    if stream.finish_reason == "length":
        logger.info("planner.truncated chars=%d", len(call.text))
        return f"planner: error: truncated at {max_tokens} tokens"
    try:
        body = json.loads(call.text)
    except (ValueError, RecursionError):
        logger.warning("planner.tool_arguments chars=%d", len(call.text))
        return "planner: error: arguments are not valid JSON"
    try:
        plan = LessonPlan.model_validate(body)
    except ValidationError as exc:
        reasons: list[str] = []
        for error in exc.errors():
            where = (
                "extra"
                if error["type"] == "extra_forbidden"
                else ".".join(str(part) for part in error["loc"])
            )
            reasons.append(f"{where or 'body'}: {error['msg']}")
        logger.warning("planner.invalid errors=%d", len(reasons))
        return f"planner: error: {'; '.join(reasons)}"
    untaught = sum(1 for scene in plan.scenes for step in scene.steps if not step.teach.strip())
    if untaught:
        logger.warning("planner.teach_missing count=%d", untaught)
        return TEACH_MISSING
    named = await asyncio.to_thread(_named_paths, plan)
    if named:
        logger.warning("planner.positions count=%d", named)
        return POSITION_REFUSED
    unknown = unknown_names(plan, PIECES)
    if unknown:
        logger.warning("planner.names count=%d", len(unknown))
        return NAMES_REFUSED + ", ".join(unknown)
    logger.info(
        "planner.call ms=%d finish=%s scenes=%d steps=%d",
        int((time.perf_counter() - start) * 1000),
        stream.finish_reason,
        len(plan.scenes),
        sum(len(scene.steps) for scene in plan.scenes),
    )
    return plan


def key_step(scene: Scene) -> int:
    return next(n for n, step in enumerate(scene.steps, start=1) if step.kind == "predict")


def mode_for(chain: list[str], start: str) -> Mode:
    return "worked" if start in chain[:2] else "open"


def route_minutes(route: list[RouteEntry]) -> float:
    minutes = {"full": FULL_MIN, "brief": BRIEF_MIN, "skip": 0.0}
    return sum(minutes[entry.depth] for entry in route)


def route_fault(
    view: "MapView",
    route: list[RouteEntry],
    start: str,
    taught: Sequence[str],
    unsettled: Collection[str],
    current: list[RouteEntry] | None,
    idea: str | None,
) -> str | None:
    # subject_map imports this module for the piece list
    from tutor.subject_map import prerequisites

    ids = [item.id for item in view.ideas]
    named = [entry.idea for entry in route]
    for name in named:
        if name not in ids:
            return f"{_ERROR}the route holds {name}, which the map lacks"
    for name in named:
        if named.count(name) > 1:
            return f"{_ERROR}the route holds {name} more than once"
    for name in ids:
        if name not in named:
            return f"{_ERROR}the route lacks {name}; it must hold every idea of the map once"
    if current is None:
        first = next((entry.idea for entry in route if entry.depth != "skip"), "nothing")
        if first != start:
            return f"{_ERROR}the route opens on {first}; it must open on the start, {start}"
    for n, entry in enumerate(route):
        if entry.depth == "skip" or entry.idea == start:
            continue
        needs = prerequisites(view, entry.idea)
        for later in route[n + 1 :]:
            if later.idea in needs and later.depth != "skip":
                return (
                    f"{_ERROR}the route teaches {entry.idea} before its prerequisite {later.idea}"
                )
    for entry in route:
        if entry.idea in unsettled and entry.depth != "brief":
            return (
                f"{_ERROR}{entry.idea} is in the brief set, so the route must teach it brief, "
                f"not {entry.depth}"
            )
    opening = route[named.index(start)].depth
    if start not in unsettled and opening != "full":
        return (
            f"{_ERROR}the start, {start}, is outside the brief set, so the route must teach it "
            f"full, not {opening}"
        )
    if current is not None and idea is not None:
        cut = [entry.idea for entry in current].index(idea)
        for n, (old, new) in enumerate(zip(current, route, strict=True)):
            if (n <= cut or old.idea in taught) and old != new:
                return (
                    f"{_ERROR}the route changes the entry for {old.idea}; keep every entry up "
                    f"to and including {idea} as it is"
                )
    return None


def scene_fault(
    scene: Scene,
    view: "MapView",
    depth: Depth,
    taught: Collection[str],
    first: bool,
    unsettled: bool,
) -> str | None:
    if any(not step.teach.strip() for step in scene.steps):
        return TEACH_MISSING
    plan = LessonPlan(profile="", scenes=[scene])
    if _named_paths(plan):
        return POSITION_REFUSED
    unknown = unknown_names(plan, PIECES)
    if unknown:
        return NAMES_REFUSED + ", ".join(unknown)
    idea = scene.id
    asks = [(n, step) for n, step in enumerate(scene.steps, start=1) if step.ask]
    for n, step in enumerate(scene.steps, start=1):
        if step.ask and step.kind is None:
            return f"{_ERROR}step {n} asks without a kind"
        if not step.ask and step.kind is not None:
            return f"{_ERROR}step {n} has a kind but no ask"
    if not 2 <= len(asks) <= 3:
        noun = "question" if len(asks) == 1 else "questions"
        return f"{_ERROR}the scene asks {len(asks)} {noun}; it must ask 2 or 3"
    predicts = [(n, step) for n, step in asks if step.kind == "predict"]
    if len(predicts) != 1:
        return (
            f"{_ERROR}the scene holds {len(predicts)} predict asks; it must hold exactly one, "
            f"on {idea}"
        )
    ((key, predict),) = predicts
    if predict.idea != idea:
        return (
            f"{_ERROR}the predict at step {key} targets {predict.idea or 'no idea'}; it must "
            f"target the scene's idea, {idea}"
        )
    last = scene.steps[-1]
    if last.kind != "explain_back" or last.idea != idea:
        what = f"{last.kind} on {last.idea or 'no idea'}" if last.ask else "nothing"
        return (
            f"{_ERROR}the last step, {len(scene.steps)}, asks {what}; it must ask explain_back "
            f"on {idea}"
        )
    for n, step in asks:
        if step.kind == "check" and step.idea != idea and step.idea not in taught:
            return (
                f"{_ERROR}the check at step {n} targets {step.idea or 'no idea'}, which is "
                f"neither {idea} nor an idea already taught"
            )
    count = len(scene.steps)
    if depth == "brief" and count != 3:
        return f"{_ERROR}a brief scene has 3 steps; this one has {count}"
    if depth != "brief" and view.idea(idea).threshold and count != 5:
        return (
            f"{_ERROR}{idea} is a threshold idea, so its full scene has 5 steps; this one has "
            f"{count}"
        )
    if depth != "brief" and not 4 <= count <= 5:
        return f"{_ERROR}a full scene has 4 or 5 steps; this one has {count}"
    if first and key != 1:
        return f"{_ERROR}scene one asks its predict at step {key}; it must ask it at step 1"
    if unsettled and not any(step.kind == "check" and step.idea == idea for _, step in asks):
        return f"{_ERROR}{idea} is unsettled, so the scene must hold a check on it"
    return None
