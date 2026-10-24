import asyncio
import json
import logging
import re
import time
from collections.abc import Collection, Iterable, Sequence
from typing import TYPE_CHECKING, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tutor.lesson import Depth, LessonPlan, Mode, RouteEntry, Scene, Step
from tutor.motion.catalogue import CATALOGUE, Catalogue
from tutor.prompt import Message, TurnPrompt
from tutor.reasoning import ReasoningClient, ToolFailure, call_tool, untitled_schema
from tutor.tools.citations import extract_positions

if TYPE_CHECKING:
    from tutor.probe import ProbeReport
    from tutor.record import LearnerRecord
    from tutor.scorer import Background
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
            if n <= cut and old != new:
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


class SceneDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_by_name=True, validate_by_alias=True)

    title: str = Field(
        alias="heading",
        min_length=1,
        max_length=80,
        description="Required. The scene's title, under eight words.",
    )
    show: str = Field(
        min_length=1, max_length=600, description="Required. What the picture must show as a whole."
    )
    steps: list[Step] = Field(min_length=3, max_length=5)


class RouteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: str = Field(min_length=1, max_length=800)
    route: list[RouteEntry] = Field(min_length=1, max_length=12)
    scene: SceneDraft


class SceneArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene: SceneDraft
    route: list[RouteEntry] | None = None
    mode: Mode | None = None


class Commit(NamedTuple):
    profile: str
    route: list[RouteEntry]
    scene: Scene


class SceneUpdate(NamedTuple):
    scene: Scene
    route: list[RouteEntry] | None
    mode: Mode | None


def _tool_parameters(model: type[BaseModel]) -> dict[str, object]:
    schema = untitled_schema(model)
    schema["$defs"]["Step"]["required"] = ["teach", "show"]
    return schema


ROUTE_TOOL = "write_route"
ROUTE_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": ROUTE_TOOL,
            "description": (
                "Hand over the learner profile, the route (every map idea once, in teaching "
                "order, with its depth) and scene one, which teaches the start idea."
            ),
            "parameters": _tool_parameters(RouteArgs),
        },
    }
]
SCENE_TOOL = "write_scene"
SCENE_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": SCENE_TOOL,
            "description": (
                "Hand over the next scene, and the whole revised route and the new mode, or null "
                "for each."
            ),
            "parameters": _tool_parameters(SceneArgs),
        },
    }
]

ROUTE_PROMPT = (
    """
You plan a spoken lesson for one learner after a short probe of what they already know, and you
write its first scene. A voice tutor teaches the lesson aloud, scene by scene, and one picture
per scene is drawn from your words alone. You produce exactly one call to write_route and no
prose.

You are given the subject, its map (each idea with its prerequisites in needs, its threshold
flag, its expectations, misconceptions and questions, and the map's pairs), the probe's
results, the learner's goal and background, the start idea, the mode, the brief ideas and the
held ideas. Code chose the start, the mode and the brief and held ideas from the probe; follow
them exactly.

Profile. Write the learner in a few sentences: only what they said and what the probe showed.
Invent no knowledge, gaps or preferences.

Route. List every idea of the map exactly once, in teaching order, each with a depth: full,
brief or skip. Mark skip every idea the probe showed the learner knows and every held idea
(the tutor teaches held ideas separately before scene one). The first idea not marked skip is
the start. Every other idea not marked skip comes after all of its prerequisites that are not
marked skip. Mark brief every brief idea; the start is brief when it is listed as brief, and
full otherwise. Size the route to about 30 minutes of teaching, counting about 4 minutes for a
full idea and 2.5 for a brief one; ideas beyond that may be brief.

Scene one teaches the start idea, and only it. Its prediction was already asked: at the probe's
end the tutor asked the learner the start idea's predict question from the map, and the learner
answered it. Step 1 carries that question: its ask is the map's predict question text, its kind
is predict, its idea is the start. Step 1's teach line teaches the answer to that prediction.

Scenes. A scene has a heading under eight words, a show line saying what the picture must show
as a whole, and its steps: 4 or 5 for a full idea, 3 for a brief one, and exactly 5 for a
threshold idea taught in full, holding two worked examples. Each step has a teach line and a
show line. The teach line is what the voice teaches while the step is drawn, written about the
subject, never about the picture. The show line is the one visible change to the picture,
written so that a builder who has only that scene can draw it, with the numbers and the case.
Every step adds, moves or changes something on the canvas; no step only restates or keeps what
is already there.

Asks. Two or three steps of a scene ask the learner something; the others have an empty ask,
no kind, an empty idea and no expects. A step that asks has its question in ask, its kind, the
id of the idea it targets, and one to three expects: the short points a complete answer to its
question contains. The kinds:
- predict: exactly one per scene, on the scene's idea. The step that holds it is the key step,
  and its teach line teaches the prediction's answer.
- check: a question on the scene's idea, or on an idea already taught. When the scene's idea is
  a brief idea, the scene holds a check on it.
- explain_back: the last step always asks the learner to explain the scene's idea back.
The tutor asks a step's question, waits for the answer, then shows that step. The step that
carries a question is the step whose picture and teach line answer it. A scene's heading, and
every step before the step that carries a question, never states, teaches or draws that
question's answer.

Mode. In worked mode, teach with worked steps the learner follows, ask predictions as a choice
between two or three spoken options, and make the explain-back a completion prompt the learner
finishes, such as: so the total grows when... In open mode, ask open predictions, make
checks "what would break if" questions, and ask for a two-sentence explain-back. Every question
is spoken and answered aloud, so it is short and holds no formula the listener would have to
see.

Each scene stands alone. Never refer to another scene or another picture, earlier or later;
where an earlier number matters, repeat the number. Never put a scene number on the canvas.
Introduce every term and every piece of a formula in the scene that first uses it. Use the
map's misconceptions where they would arise: a step can state a common belief, say plainly it
is wrong, and give the reason.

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

When a claim holds only in one case, such as one sign or one regime, say which case. All text
is plain English in ASCII. Never write a file path, a line number or a name from source code:
the tutor finds those by searching while it teaches, and the pictures show only the idea.
""".strip()
    + "\n\nPieces:\n"
    + PIECES
)

SCENE_PROMPT = (
    """
You write the next scene of a spoken lesson for one learner. A voice tutor teaches the lesson
aloud, scene by scene, and one picture per scene is drawn from your words alone. You produce
exactly one call to write_scene and no prose.

You are given the subject, its map (each idea with its prerequisites in needs, its threshold
flag, its expectations, misconceptions and questions, and the map's pairs), the route (every
idea in teaching order with its depth: full, brief or skip), the mode, the scenes taught so
far, the learner record (each idea's status and the misconceptions seen so far), and the idea
to teach next with its depth and whether it is a threshold idea and whether the probe left it
unsettled.

The scene teaches the given idea, and only it, at the given depth. Build on the scenes so far
and on what the record shows: where the record shows a misconception, address it where it would
arise.

Route and mode. You may revise the rest of the route and the mode for this learner. To revise
the route, return the whole route: every idea of the map exactly once, every entry up to and
including the idea you are writing exactly as it is now, and later entries reordered or given a
new depth as the learner needs, each idea not marked skip after all of its prerequisites that
are not marked skip. When the learner's last three answers were solid and fast, you may mark
later route ideas brief or skip. To change the mode, return the new mode. To keep the route or the
mode as it is, leave that field out of the call entirely.

Scenes. A scene has a heading under eight words, a show line saying what the picture must show
as a whole, and its steps: 4 or 5 for a full idea, 3 for a brief one, and exactly 5 for a
threshold idea taught in full, holding two worked examples. Each step has a teach line and a
show line. The teach line is what the voice teaches while the step is drawn, written about the
subject, never about the picture. The show line is the one visible change to the picture,
written so that a builder who has only that scene can draw it, with the numbers and the case.
Every step adds, moves or changes something on the canvas; no step only restates or keeps what
is already there. A teach line, a show line and an ask are each at most 300 characters.

Asks. Two or three steps of a scene ask the learner something; the others have an empty ask,
no kind, an empty idea and no expects. A step that asks has its question in ask, its kind, the
id of the idea it targets, and one to three expects: the short points a complete answer to its
question contains. The kinds:
- predict: exactly one per scene, on the scene's idea. The step that holds it is the key step,
  and its teach line teaches the prediction's answer.
- check: a question on the scene's idea, or on an idea already taught. When the scene's idea is
  unsettled, the scene holds a check on it.
- explain_back: the last step always asks the learner to explain the scene's idea back.
The tutor asks a step's question, waits for the answer, then shows that step. The step that
carries a question is the step whose picture and teach line answer it. A scene's heading, and
every step before the step that carries a question, never states, teaches or draws that
question's answer.

Mode. In worked mode, teach with worked steps the learner follows, ask predictions as a choice
between two or three spoken options, and make the explain-back a completion prompt the learner
finishes, such as: so the total grows when... In open mode, ask open predictions, make
checks "what would break if" questions, and ask for a two-sentence explain-back. Every question
is spoken and answered aloud, so it is short and holds no formula the listener would have to
see.

Each scene stands alone. Never refer to another scene or another picture, earlier or later;
where an earlier number matters, repeat the number. Never put a scene number on the canvas.
Introduce every term and every piece of a formula in the scene that first uses it, even when an
earlier scene introduced it. Use the map's misconceptions where they would arise: a step can
state a common belief, say plainly it is wrong, and give the reason.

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

When a claim holds only in one case, such as one sign or one regime, say which case. All text
is plain English in ASCII. Never write a file path, a line number or a name from source code:
the tutor finds those by searching while it teaches, and the pictures show only the idea.
""".strip()
    + "\n\nPieces:\n"
    + PIECES
)


def _brief(report: "ProbeReport", start: str, top: str) -> list[str]:
    brief = [idea for idea in report.unsettled if idea not in report.held]
    if start == top and start not in brief:
        brief.append(start)
    return brief


def _subject_lines(subject: str, folder: bool) -> list[str]:
    lines = [f"Subject: {subject}"]
    if folder:
        lines.append("A folder of source code is attached; the tutor can search it while teaching.")
    return lines


async def write_route(
    reasoning: ReasoningClient,
    subject: str,
    folder: bool,
    view: "MapView",
    report: "ProbeReport",
    reading: "Background | None",
    start: str,
    mode: Mode,
    fault: str | None,
    *,
    model: str,
    effort: str,
    max_tokens: int,
    timeout_s: float,
) -> Commit | ToolFailure:
    from tutor.subject_map import _fit, main_chain

    brief = _brief(report, start, main_chain(view)[-1])
    results = "\n".join(
        f"- {result.idea}: {result.result} ({'confirmed' if result.confirmed else 'label'})"
        for result in report.results
    )
    if reading is None:
        goal = built = "not read yet"
    else:
        goal, built = reading.goal, "yes" if reading.built else "no"
    lines = [
        *_subject_lines(subject, folder),
        f"Map: {view.model_dump_json(by_alias=True)}",
        f"Probe results:\n{results or 'none'}",
        f"Known from the probe: {', '.join(report.known) or 'none'}",
        f"Learner's goal: {goal}",
        f"Has built or used related things: {built}",
        f"Start: {start}",
        f"Mode: {mode}",
        f"Brief ideas: {', '.join(brief) or 'none'}",
        f"Held ideas: {', '.join(report.held) or 'none'}",
        f"Prediction already asked on {start}: {view.idea(start).predict.text}",
    ]
    if fault is not None:
        lines.append(
            f"Your previous call was rejected: {fault}. "
            f"Call {ROUTE_TOOL} again with the whole route and scene."
        )
    body = await call_tool(
        reasoning,
        TurnPrompt(system=ROUTE_PROMPT, user_text="\n".join(lines)),
        ROUTE_TOOLS,
        model=model,
        effort=effort,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )
    if isinstance(body, ToolFailure):
        return body
    try:
        args = RouteArgs.model_validate(body)
    except ValidationError as exc:
        return ToolFailure("refused", f"{_ERROR}the route does not fit {ROUTE_TOOL}: {_fit(exc)}")
    scene = Scene(id=start, title=args.scene.title, show=args.scene.show, steps=args.scene.steps)
    found = route_fault(view, args.route, start, [], brief, None, None)
    if found is None:
        depth = next(entry.depth for entry in args.route if entry.idea == start)
        found = await asyncio.to_thread(scene_fault, scene, view, depth, [], True, start in brief)
    if found is not None:
        return ToolFailure("refused", found)
    return Commit(args.profile, args.route, scene)


async def write_scene(
    reasoning: ReasoningClient,
    subject: str,
    folder: bool,
    view: "MapView",
    route: list[RouteEntry],
    mode: Mode,
    plan: LessonPlan,
    record: "LearnerRecord",
    report: "ProbeReport",
    idea: str,
    fault: str | None,
    *,
    model: str,
    effort: str,
    max_tokens: int,
    timeout_s: float,
) -> SceneUpdate | ToolFailure:
    from tutor.subject_map import _fit, main_chain

    start = plan.scenes[0].id
    brief = _brief(report, start, main_chain(view)[-1])
    depth = next(entry.depth for entry in route if entry.idea == idea)
    flags = (
        f"depth {depth}; threshold {'yes' if view.idea(idea).threshold else 'no'}; "
        f"unsettled {'yes' if idea in brief else 'no'}"
    )
    scenes = json.dumps([scene.model_dump(by_alias=True) for scene in plan.scenes])
    lines = [
        *_subject_lines(subject, folder),
        f"Map: {view.model_dump_json(by_alias=True)}",
        f"Route: {json.dumps([entry.model_dump() for entry in route])}",
        f"Mode: {mode}",
        f"Scenes so far: {scenes}",
        f"Learner record:\n{record.text(view) or 'none'}",
        f"Next idea: {idea} ({flags})",
    ]
    if fault is not None:
        lines.append(
            f"Your previous call was rejected: {fault}. "
            f"Call {SCENE_TOOL} again with the whole scene."
        )
    body = await call_tool(
        reasoning,
        TurnPrompt(system=SCENE_PROMPT, user_text="\n".join(lines)),
        SCENE_TOOLS,
        model=model,
        effort=effort,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )
    if isinstance(body, ToolFailure):
        return body
    try:
        args = SceneArgs.model_validate(body)
    except ValidationError as exc:
        return ToolFailure("refused", f"{_ERROR}the scene does not fit {SCENE_TOOL}: {_fit(exc)}")
    scene = Scene(id=idea, title=args.scene.title, show=args.scene.show, steps=args.scene.steps)
    taught = [written.id for written in plan.scenes]
    found = await asyncio.to_thread(scene_fault, scene, view, depth, taught, False, idea in brief)
    if found is None and args.route is not None:
        found = route_fault(view, args.route, start, taught, brief, route, idea)
    if found is not None:
        return ToolFailure("refused", found)
    return SceneUpdate(scene, args.route, args.mode)
