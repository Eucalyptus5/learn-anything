import asyncio
import hashlib
import json
import logging
import shutil
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tutor.config import Settings
from tutor.lesson import BuiltScene, Figure, Scene, figure_lines
from tutor.motion.admit import (
    PROBLEM_MAX_CHARS,
    PROBLEMS_MAX,
    AdmitFn,
    Cause,
    Rejection,
    admission_problems,
    admit,
    incomplete_look,
    look_samples,
    say_problems,
    short_of_brief,
)
from tutor.motion.catalogue import CATALOGUE, Catalogue, cut
from tutor.motion.check import compile_scene
from tutor.motion.figures import UNSET_FIGURE, allowed_numbers, figure_problems
from tutor.motion.language import (
    ERRORS_MAX,
    SCRIPT_MAX_CHARS,
    LineError,
    parse_script,
    script_text,
)
from tutor.motion.look import LookConfig, LookResult, LookSamples, look, look_text
from tutor.motion.repair import (
    REPAIR_LOOKS_MAX,
    Repair,
    Repaired,
    group_stages,
    rename_keywords,
    repair_compiled,
    repair_layout,
)
from tutor.motion.schema import SceneData, Script
from tutor.motion.theme import THEME, Theme
from tutor.prompt import Message, ToolCall, ToolCallFunction, TurnPrompt
from tutor.reasoning import ReasoningClient, TurnChunk
from tutor.visuals import StepLine

CHECK_TOOL = "check"
LOOK_TOOL = "look"
SUBMIT_TOOL = "submit"
LOOK_DIRS_MAX = 200
REPLY_MAX_CHARS = 8000
LOOK_PASS = "Admission: submit would pass."
LOOK_REFUSED = "Admission: submit would be refused."
FIGURE_REFUSED = "That build ended on a refused figure."
CLEAN_NEXT = "Next: run look with the script and its say lines."
AUTO_SUBMITTED = "The library submitted this script with these say lines, and admission refused it:"
NO_TOOL_CALL = "scene: error: no tool call"
EMPTY_REPLY = "scene: error: empty reply"
NOT_JSON = "the arguments are not valid JSON; send one JSON object with the fields the tool lists"
REPO = Path(__file__).resolve().parents[2]

logger = logging.getLogger(__name__)

_HERE = Path(__file__).parent
GRAMMAR = (_HERE / "grammar.md").read_text(encoding="ascii").strip()
EXAMPLES = {
    path.stem: path.read_text(encoding="ascii").strip()
    for path in sorted((_HERE / "examples").glob("*.motion"))
}

REPAIRED_HEAD = (
    "The library repaired your script; check, look and submit repeat these repairs on the same "
    "script, and an admitted scene keeps them:"
)
REPAIR_RULE = """- The library repairs some refusals itself and lists each repair at the top of a
  reply: a second major object in a step moves to the next step, a crowded region folds a label
  into its owner or moves an object to another region, extra focus is dropped, a keyword or
  reserved name is renamed, a step over 4 groups has groups joined to play together, and axes
  widen to hold every value a live dial reaches. Keep a live dial's range as the brief asks;
  never narrow it to fit."""

RULES = f"""You compose one scene of a spoken lesson as a script in the line language below, plus
its say lines. The scene is built from typed blocks, motions and patterns from the catalogue;
never write code and never give coordinates.

Rules:
- Use regions, not positions: place each object in a region of the board, or below, above,
  beside or aligned with another object.
- Use colour roles, not codes: color takes a theme role, never a hex code or a colour name.
- Write one step per planned step and one say line per step, in step order. Each say line is
  under 120 characters and names what its step shows.
- Teach the concept only: no file paths, code names or line numbers anywhere in the scene.
- Write derivatives and ratios in math, not in labels: a label such as dy/dx reads as a path
  and is refused.
- Work in a loop: draft the whole script and its say lines, run check until it is clean, then
  run look with the script and the say lines; fix anything it says submit would refuse or any
  step whose description differs from its show line, unless a block refused a figure and you
  swapped it, and look again.
- When look says submit would pass, the library submits that script with those say lines at
  once and the build ends; never call submit after a passing look.
- Work each value out from the dial that sets it: write it as a formula of that dial or, for
  each result of a repeated rule, as an iterate whose next reads the dial, shown by a point at
  xs[k] with k walked or turned. Never type in a number the scene can work out, and never
  scale the change by a second dial.
- Draw only the lesson's listed figures and the amounts in the show lines. A figure never changes
  to fit a block. When a block refuses a figure, use another block that can hold it, even if the
  show line names the refused one.
- A scale stacked under a chart shares the chart's scale; otherwise they sit apart.
- A title names what every part of the picture shows, and the parts of one picture share one unit.
- Every card the catalogue offers is printed under Cards; read a card before using its block,
  motion or pattern.
{REPAIR_RULE}"""

_EXAMPLE_BLOCKS = [f"Example ({name}):\n{text}" for name, text in EXAMPLES.items()]


class ScriptArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    script: str = Field(min_length=1, max_length=SCRIPT_MAX_CHARS)


class SubmitArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    script: str = Field(min_length=1, max_length=SCRIPT_MAX_CHARS)
    say: list[StepLine] = Field(min_length=3, max_length=5)


class LookArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    script: str = Field(min_length=1, max_length=SCRIPT_MAX_CHARS)
    say: list[StepLine] = Field(min_length=3, max_length=5)


class LookReply(NamedTuple):
    text: str
    passed: bool


def _untitled(value: object) -> object:
    if isinstance(value, dict):
        return {key: _untitled(item) for key, item in value.items() if key != "title"}
    if isinstance(value, list):
        return [_untitled(item) for item in value]
    return value


def _tool(name: str, description: str, model: type[BaseModel]) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": _untitled(model.model_json_schema()),
        },
    }


BUILDER_TOOLS: list[dict[str, object]] = [
    _tool(
        CHECK_TOOL,
        "Run the quick check on a whole script. Returns clean or every problem with its line "
        "and an example.",
        ScriptArgs,
    ),
    _tool(
        LOOK_TOOL,
        "Lay the script out in the real runtime and return, as text, the end state of every "
        "step and any layout problem. Give the say lines too: when submit would pass "
        "admission, the library submits the scene with them and the build ends.",
        LookArgs,
    ),
    _tool(
        SUBMIT_TOOL,
        "Hand over the finished script and one say line per step.",
        SubmitArgs,
    ),
]


def builder_prompt(
    subject: str,
    profile: str,
    scene: Scene,
    previous_script: str | None,
    catalogue: Catalogue,
    theme: Theme,
    error: str = "",
    figures: Sequence[Figure] | None = None,
) -> TurnPrompt:
    index = "Catalogue:\n" + catalogue.index_text()
    cards = "Cards:\n" + catalogue.cards_text()
    system = "\n\n".join([RULES, GRAMMAR, index, cards, *_EXAMPLE_BLOCKS])
    n = len(scene.steps)
    lines = [
        f"Subject: {subject}",
        f"Profile: {profile}",
        f"Title: {scene.title}",
        f"Show: {scene.show}",
        *figure_lines(figures or []),
        "Steps:",
        *(f"{number}. {step.show}" for number, step in enumerate(scene.steps, start=1)),
        f"Write exactly {n} steps and {n} say lines.",
    ]
    user_text = "\n".join(lines)
    if previous_script is not None:
        user_text += "\n\nPrevious scene's script:\n" + previous_script
    if error:
        user_text += f"\n\nThe previous attempt failed: {error}\nBuild the scene again."
    return TurnPrompt(system=system, user_text=user_text)


def prompt_hash() -> str:
    fixed = "\n\n".join([RULES, GRAMMAR, *_EXAMPLE_BLOCKS])
    return hashlib.sha256(fixed.encode()).hexdigest()


def _repaired(text: str, catalogue: Catalogue, theme: Theme) -> Repaired | list[LineError]:
    renamed, renames = rename_keywords(text, catalogue)
    grouped, groups = group_stages(renamed)
    done = renames + groups
    parsed = parse_script(grouped)
    if isinstance(parsed, list) and done:
        parsed, done = parse_script(text), []
    if isinstance(parsed, list):
        return parsed
    return repair_compiled(parsed, catalogue, theme, done)


async def _prepared(
    text: str, catalogue: Catalogue, theme: Theme, memo: dict[str, Repaired]
) -> Repaired | list[LineError]:
    if text not in memo:
        found = await asyncio.to_thread(_repaired, text, catalogue, theme)
        if isinstance(found, list):
            return found
        memo[text] = found
    return memo[text]


def _head(repairs: list[Repair]) -> str:
    if not repairs:
        return ""
    return "\n".join([REPAIRED_HEAD, *(repair.text for repair in repairs), "", ""])


def _compiled(
    script: Script, catalogue: Catalogue, theme: Theme
) -> tuple[SceneData | None, list[str]]:
    scene, problems = compile_scene(script, catalogue, theme)
    ordered = sorted(problems, key=lambda problem: problem.severity != "error")
    return scene, [problem.render() for problem in ordered[:ERRORS_MAX]]


def _check(
    script: Script, catalogue: Catalogue, theme: Theme, amounts: frozenset[float] | None = None
) -> str:
    scene, lines = _compiled(script, catalogue, theme)
    if scene is None:
        return "\n".join(lines)
    unset = [] if amounts is None else figure_problems(scene, amounts)
    if unset:
        return "\n".join([*unset, *lines])
    counts = f"{len(scene.steps)} steps, {len(scene.objects)} objects, {len(scene.dials)} dials"
    clean = f"clean: {counts}"
    return "\n".join([clean, *lines, CLEAN_NEXT])


async def answer_check(
    args: ScriptArgs,
    catalogue: Catalogue,
    theme: Theme,
    memo: dict[str, Repaired] | None = None,
    amounts: frozenset[float] | None = None,
) -> str:
    repaired = await _prepared(args.script, catalogue, theme, {} if memo is None else memo)
    if isinstance(repaired, list):
        return "\n".join(error.render() for error in repaired)
    reply = await asyncio.to_thread(_check, repaired.script, catalogue, theme, amounts)
    return _head(repaired.repairs) + reply


def fresh_look_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    fresh = Path(tempfile.mkdtemp(prefix="look-", dir=root))
    looks = sorted(root.glob("look-*"), key=lambda path: path.stat().st_mtime, reverse=True)
    for stale in looks[LOOK_DIRS_MAX:]:
        shutil.rmtree(stale)
    return fresh


def _verdict(
    scene: SceneData, samples: LookSamples, result: LookResult, theme: Theme, steps: int | None
) -> Rejection | None:
    short = short_of_brief(len(scene.steps), steps)
    if short is not None:
        return Rejection(item=1, problems=[short])
    rejection = incomplete_look(scene, result)
    if rejection is None:
        rejection, _ = admission_problems(scene, samples, result, theme)
    return rejection


def _looked(scene: SceneData, result: LookResult, rejection: Rejection | None, room: int) -> str:
    verdict = LOOK_PASS if rejection is None else f"{LOOK_REFUSED}\n{rejection.render()}"
    text = cut(look_text(scene, result), room - len(verdict) - 2)
    return f"{text}\n\n{verdict}"


CauseSubject = tuple[str, str | int | None]


def _subject(cause: Cause) -> CauseSubject:
    if cause.code == "off_axes":
        return cause.code, cause.axes
    return cause.code, cause.region if cause.code in ("crowded", "label_on_block") else cause.step


def _relaid(
    repaired: Repaired,
    causes: list[Cause],
    refused: set[CauseSubject],
    catalogue: Catalogue,
    theme: Theme,
) -> tuple[Cause, Repaired, SceneData] | None:
    for cause in causes:
        if _subject(cause) in refused:
            continue
        laid = repair_layout(repaired.script, [cause], catalogue, theme, repaired.repairs)
        if laid is None:
            continue
        again = repair_compiled(laid.script, catalogue, theme, laid.repairs)
        scene, _ = compile_scene(again.script, catalogue, theme)
        if scene is not None:
            return cause, again, scene
        refused.add(_subject(cause))
    return None


def _stays(cause: Cause, answer: SceneData | Rejection | None) -> bool:
    # a widening is kept within WIDENINGS_MAX rather than undone
    if cause.code == "off_axes" or not isinstance(answer, Rejection):
        return False
    return _subject(cause) in {_subject(each) for each in answer.causes}


async def judge_look(
    args: LookArgs,
    catalogue: Catalogue,
    theme: Theme,
    config: LookConfig,
    memo: dict[str, Repaired] | None = None,
    steps: int | None = None,
    amounts: frozenset[float] | None = None,
) -> LookReply:
    memo = {} if memo is None else memo
    repaired = await _prepared(args.script, catalogue, theme, memo)
    if isinstance(repaired, list):
        return LookReply("\n".join(error.render() for error in repaired), passed=False)
    scene, lines = await asyncio.to_thread(_compiled, repaired.script, catalogue, theme)
    if scene is None:
        return LookReply(_head(repaired.repairs) + "\n".join(lines), passed=False)
    if amounts is not None:
        unset = await asyncio.to_thread(figure_problems, scene, amounts)
        if unset:
            problems = [cut(problem, PROBLEM_MAX_CHARS) for problem in unset[:PROBLEMS_MAX]]
            refusal = Rejection(item=1, problems=problems).render()
            return LookReply(f"{_head(repaired.repairs)}{LOOK_REFUSED}\n{refusal}", passed=False)

    async def looked_at(scene: SceneData) -> tuple[LookResult, Rejection | None]:
        samples = await asyncio.to_thread(look_samples, scene, catalogue, theme)
        out = await asyncio.to_thread(fresh_look_dir, config.out)
        result = await look(scene, samples=samples, config=config.model_copy(update={"out": out}))
        return result, await asyncio.to_thread(_verdict, scene, samples, result, theme, steps)

    looked = repaired.looked
    seen = [repaired.script]
    refused: set[CauseSubject] = set()
    result, rejection = await looked_at(scene)
    while rejection is not None and not looked and len(seen) <= REPAIR_LOOKS_MAX:
        causes = rejection.causes
        relaid = await asyncio.to_thread(_relaid, repaired, causes, refused, catalogue, theme)
        if relaid is None:
            break
        cause, better, laid = relaid
        if better.script in seen:
            break
        seen.append(better.script)
        found, judged = await looked_at(laid)
        if _stays(cause, judged):
            refused.add(_subject(cause))
            continue
        repaired, scene, result, rejection = better, laid, found, judged
    looked = looked or rejection is None or bool(rejection.causes)
    memo[args.script] = repaired.model_copy(update={"looked": looked})
    said = say_problems(args.say, len(scene.steps))
    if rejection is None and said:
        rejection = Rejection(item=3, problems=said[:PROBLEMS_MAX])
    head = _head(repaired.repairs)
    reply = await asyncio.to_thread(_looked, scene, result, rejection, REPLY_MAX_CHARS - len(head))
    return LookReply(head + reply, passed=rejection is None)


async def answer_look(
    args: LookArgs,
    catalogue: Catalogue,
    theme: Theme,
    config: LookConfig,
    memo: dict[str, Repaired] | None = None,
    steps: int | None = None,
    amounts: frozenset[float] | None = None,
) -> str:
    return (await judge_look(args, catalogue, theme, config, memo, steps, amounts)).text


class BuilderSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    effort: str
    max_tokens: int = Field(gt=0)
    rounds: int = Field(ge=1, le=40)
    timeout_s: float = Field(gt=0)
    look: LookConfig


def builder_settings(cfg: Settings) -> BuilderSettings:
    return BuilderSettings(
        model=cfg.scene_model or cfg.reasoning_model,
        effort=cfg.scene_effort,
        max_tokens=cfg.scene_max_tokens,
        rounds=cfg.scene_rounds,
        timeout_s=cfg.scene_timeout_s,
        look=LookConfig(
            chrome=cfg.look_chrome, timeout_s=cfg.look_timeout_s, out=REPO / cfg.look_dir
        ),
    )


class Admitted(BaseModel):
    model_config = ConfigDict(extra="forbid")

    script: str
    data: SceneData
    say: list[str]
    rounds: int
    tools: dict[str, int]
    rejections: int = Field(ge=0, le=1)
    output_tokens: int
    repairs: list[str] = Field(default_factory=list)


TOOL_ARGS: dict[str, type[BaseModel]] = {
    CHECK_TOOL: ScriptArgs,
    LOOK_TOOL: LookArgs,
    SUBMIT_TOOL: SubmitArgs,
}


def _arguments(name: str, text: str) -> BaseModel | str:
    if name not in TOOL_ARGS:
        return f"unknown tool {name}; the tools are check, look and submit"
    try:
        body = json.loads(text)
    except (ValueError, RecursionError):
        return NOT_JSON
    try:
        return TOOL_ARGS[name].model_validate(body)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(str(part) for part in error["loc"]) or "arguments"
        return f"{where}: {error['msg']}"


async def _submit(
    args: SubmitArgs,
    previous: SceneData | None,
    settings: BuilderSettings,
    catalogue: Catalogue,
    theme: Theme,
    admit_fn: AdmitFn,
    allow_custom: bool,
    memo: dict[str, Repaired],
    steps: int,
    amounts: frozenset[float] | None,
) -> SceneData | Rejection:
    repaired = await _prepared(args.script, catalogue, theme, memo)
    if isinstance(repaired, list):
        problems = [cut(error.render(), PROBLEM_MAX_CHARS) for error in repaired[:PROBLEMS_MAX]]
        return Rejection(item=1, problems=problems)

    async def admitted(script: Script) -> SceneData | Rejection:
        out = await asyncio.to_thread(fresh_look_dir, settings.look.out)
        return await admit_fn(
            script,
            args.say,
            previous,
            config=settings.look.model_copy(update={"out": out}),
            catalogue=catalogue,
            theme=theme,
            allow_custom=allow_custom,
            steps=steps,
            amounts=amounts,
        )

    looked = repaired.looked
    seen = [repaired.script]
    refused: set[CauseSubject] = set()
    answer = await admitted(repaired.script)
    while isinstance(answer, Rejection) and not looked and len(seen) <= REPAIR_LOOKS_MAX:
        causes = answer.causes
        relaid = await asyncio.to_thread(_relaid, repaired, causes, refused, catalogue, theme)
        if relaid is None:
            break
        cause, better, _ = relaid
        if better.script in seen:
            break
        seen.append(better.script)
        judged = await admitted(better.script)
        if _stays(cause, judged):
            refused.add(_subject(cause))
            continue
        repaired, answer = better, judged
    looked = looked or isinstance(answer, SceneData) or bool(answer.causes)
    memo[args.script] = repaired.model_copy(update={"looked": looked})
    return answer


def _ms(since: float) -> int:
    return int((time.perf_counter() - since) * 1000)


def _failed(reason: str, error: str) -> str:
    logger.info("builder.failed reason=%s", reason)
    return error


def _refuses_a_figure(answer: str | SceneData | Rejection) -> bool:
    if isinstance(answer, SceneData):
        return False
    return UNSET_FIGURE in (answer if isinstance(answer, str) else answer.render())


def _exchanged(
    exchange: list[Message], calls: list[TurnChunk], replies: list[str]
) -> list[Message]:
    asked = Message(
        role="assistant",
        content="",
        tool_calls=[
            ToolCall(
                id=call.tool_call_id or "",
                function=ToolCallFunction(name=call.tool_name or "", arguments=call.text),
            )
            for call in calls
        ],
    )
    answered = [
        Message(role="tool", content=reply, tool_call_id=call.tool_call_id or "")
        for call, reply in zip(calls, replies, strict=True)
    ]
    return [*exchange, asked, *answered]


async def _build(
    reasoning: ReasoningClient,
    prompt: TurnPrompt,
    previous: SceneData | None,
    settings: BuilderSettings,
    catalogue: Catalogue,
    theme: Theme,
    admit_fn: AdmitFn,
    allow_custom: bool,
    start: float,
    steps: int,
    amounts: frozenset[float] | None,
    figure_refused: asyncio.Event,
) -> Admitted | str:
    left = settings.max_tokens
    spent = 0
    rejections = 0
    tools: dict[str, int] = {}
    exchange: list[Message] = []
    memo: dict[str, Repaired] = {}
    for n in range(1, settings.rounds + 1):
        stream = reasoning.start_turn(
            prompt.model_copy(update={"tool_exchange": exchange}),
            tools=BUILDER_TOOLS,
            effort=settings.effort,
            max_tokens=left,
            # Meta's endpoint refuses tool_choice "required"
            tool_choice="auto",
            model=settings.model,
        )
        prose = False
        calls: list[TurnChunk] = []
        async for chunk in stream:
            if chunk.kind == "spoken" and chunk.text:
                prose = True
            elif chunk.kind == "tool_call":
                calls.append(chunk)
        tokens = 0 if stream.usage is None else stream.usage.completion_tokens
        spent += tokens
        left -= tokens
        logger.info(
            "builder.round n=%d calls=%d tokens=%d finish=%s ran_out=%s",
            n,
            len(calls),
            tokens,
            stream.finish_reason,
            stream.ran_out,
        )
        if stream.finish_reason == "length":
            return _failed(
                "truncated", f"scene: error: truncated at {settings.max_tokens} output tokens"
            )
        if not calls:
            return _failed("no_tool_call", NO_TOOL_CALL) if prose else _failed("empty", EMPTY_REPLY)
        replies = []
        for call in calls:
            began = time.perf_counter()
            name = call.tool_name or ""
            tools[name] = tools.get(name, 0) + 1
            args = _arguments(name, call.text)
            answer: str | SceneData | Rejection
            lead = ""
            if isinstance(args, str):
                answer = args
            elif isinstance(args, ScriptArgs):
                answer = await answer_check(args, catalogue, theme, memo, amounts)
            elif isinstance(args, LookArgs):
                judged = await judge_look(
                    args, catalogue, theme, settings.look, memo, steps, amounts
                )
                answer = judged.text
                if judged.passed:
                    logger.info("builder.auto_submit round=%d", n)
                    tools[SUBMIT_TOOL] = tools.get(SUBMIT_TOOL, 0) + 1
                    lead = judged.text.removesuffix(f"\n\n{LOOK_PASS}")
                    args = SubmitArgs(script=args.script, say=args.say)
            if isinstance(args, SubmitArgs):
                answer = await _submit(
                    args,
                    previous,
                    settings,
                    catalogue,
                    theme,
                    admit_fn,
                    allow_custom,
                    memo,
                    steps,
                    amounts,
                )
                if isinstance(answer, Rejection):
                    rejections += 1
                    logger.info("builder.rejected item=%d count=%d", answer.item, rejections)
            scripted = isinstance(args, ScriptArgs | LookArgs | SubmitArgs)
            if scripted and _refuses_a_figure(answer):
                figure_refused.set()
            elif scripted:
                figure_refused.clear()
            logger.info("builder.tool round=%d tool=%s ms=%d", n, name, _ms(began))
            kept = memo.get(args.script) if scripted else None
            repairs = [] if kept is None else kept.repairs
            if repairs:
                kinds = ",".join(repair.kind for repair in repairs)
                logger.info("builder.repaired round=%d tool=%s kinds=%s", n, name, kinds)
            if isinstance(answer, SceneData):
                logger.info(
                    "builder.admitted rounds=%d tokens=%d rejections=%d ms=%d",
                    n,
                    spent,
                    rejections,
                    _ms(start),
                )
                return Admitted(
                    script=script_text(kept.script) if kept and kept.repairs else args.script,
                    data=answer,
                    say=args.say,
                    rounds=n,
                    tools=tools,
                    rejections=rejections,
                    output_tokens=spent,
                    repairs=[repair.text for repair in repairs],
                )
            if isinstance(answer, Rejection) and rejections > 1:
                return _failed("rejected_twice", f"scene: error: rejected twice: {answer.render()}")
            if isinstance(answer, Rejection):
                fix = (
                    f"{answer.render()}\nFix it and submit again. "
                    "One more rejection ends the build."
                )
                if lead:
                    tail = f"\n\n{LOOK_PASS}\n{AUTO_SUBMITTED}\n{fix}"
                    answer = cut(lead, REPLY_MAX_CHARS - len(tail)) + tail
                else:
                    answer = _head(repairs) + fix
            replies.append(cut(answer, REPLY_MAX_CHARS))
        exchange = _exchanged(exchange, calls, replies)
        if left <= 0:
            return _failed("budget", f"scene: error: spent the {settings.max_tokens} output tokens")
    return _failed("rounds", f"scene: error: no admitted submit in {settings.rounds} rounds")


async def run_build(
    reasoning: ReasoningClient,
    subject: str,
    profile: str,
    scene: Scene,
    previous_script: str | None,
    previous: SceneData | None,
    error: str = "",
    *,
    settings: BuilderSettings,
    catalogue: Catalogue = CATALOGUE,
    theme: Theme = THEME,
    admit_fn: AdmitFn = admit,
    allow_custom: bool = False,
    figures: Sequence[Figure] | None = None,
    check_figures: bool = True,
) -> Admitted | str:
    start = time.perf_counter()
    catalogue = catalogue.with_custom() if allow_custom else catalogue
    prompt = builder_prompt(
        subject, profile, scene, previous_script, catalogue, theme, error, figures
    )
    amounts = allowed_numbers(figures, scene) if figures is not None and check_figures else None
    figure_refused = asyncio.Event()
    try:
        async with asyncio.timeout(settings.timeout_s):
            result = await _build(
                reasoning,
                prompt,
                previous,
                settings,
                catalogue,
                theme,
                admit_fn,
                allow_custom,
                start,
                len(scene.steps),
                amounts,
                figure_refused,
            )
    except TimeoutError:
        result = _failed("timeout", f"scene: error: timed out after {settings.timeout_s}s")
    if isinstance(result, str) and figure_refused.is_set():
        return f"{result}\n{FIGURE_REFUSED}"
    return result


async def build_scene(
    reasoning: ReasoningClient,
    subject: str,
    profile: str,
    scene: Scene,
    previous: BuiltScene | None,
    error: str = "",
    *,
    settings: BuilderSettings,
    version: int = 1,
    figures: Sequence[Figure] | None = None,
    check_figures: bool = True,
) -> BuiltScene | str:
    script, data = (None, None) if previous is None else (previous.script, previous.data)
    result = await run_build(
        reasoning,
        subject,
        profile,
        scene,
        script,
        data,
        error,
        settings=settings,
        figures=figures,
        check_figures=check_figures,
    )
    if isinstance(result, str):
        return result
    return BuiltScene(
        scene_id=scene.id, version=version, say=result.say, script=result.script, data=result.data
    )
