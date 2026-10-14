import asyncio
import hashlib
import json
import logging
import shutil
import tempfile
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tutor.config import Settings
from tutor.lesson import BuiltScene, Scene
from tutor.motion.admit import (
    PROBLEM_MAX_CHARS,
    PROBLEMS_MAX,
    AdmitFn,
    Rejection,
    admission_problems,
    admit,
    incomplete_look,
    look_samples,
)
from tutor.motion.catalogue import CATALOGUE, Catalogue, cut
from tutor.motion.check import compile_scene
from tutor.motion.language import ERRORS_MAX, SCRIPT_MAX_CHARS, parse_script
from tutor.motion.look import LookConfig, LookResult, LookSamples, look, look_text
from tutor.motion.schema import SceneData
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
CLEAN_NEXT = "Next: run look, then submit."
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

RULES = """You compose one scene of a spoken lesson as a script in the line language below, plus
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
- Work in a loop: draft the whole script, run check until it is clean, run look once, fix
  anything it says submit would refuse or any step whose description differs from its show
  line, then call submit with the script and the say lines.
- Every card the catalogue offers is printed under Cards; read a card before using its block,
  motion or pattern."""

_EXAMPLE_BLOCKS = [f"Example ({name}):\n{text}" for name, text in EXAMPLES.items()]


class ScriptArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    script: str = Field(min_length=1, max_length=SCRIPT_MAX_CHARS)


class SubmitArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    script: str = Field(min_length=1, max_length=SCRIPT_MAX_CHARS)
    say: list[StepLine] = Field(min_length=3, max_length=5)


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
        "step, any layout problem and whether submit would pass admission.",
        ScriptArgs,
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
) -> TurnPrompt:
    index = "Catalogue:\n" + "\n".join(catalogue.index_lines())
    cards = "Cards:\n" + catalogue.cards_text()
    system = "\n\n".join([RULES, GRAMMAR, index, cards, *_EXAMPLE_BLOCKS])
    n = len(scene.steps)
    lines = [
        f"Subject: {subject}",
        f"Profile: {profile}",
        f"Title: {scene.title}",
        f"Show: {scene.show}",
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


def _compiled(
    script: str, catalogue: Catalogue, theme: Theme
) -> tuple[SceneData | None, list[str]]:
    parsed = parse_script(script)
    if isinstance(parsed, list):
        return None, [error.render() for error in parsed]
    scene, problems = compile_scene(parsed, catalogue, theme)
    ordered = sorted(problems, key=lambda problem: problem.severity != "error")
    return scene, [problem.render() for problem in ordered[:ERRORS_MAX]]


def _check(script: str, catalogue: Catalogue, theme: Theme) -> str:
    scene, lines = _compiled(script, catalogue, theme)
    if scene is None:
        return "\n".join(lines)
    counts = f"{len(scene.steps)} steps, {len(scene.objects)} objects, {len(scene.dials)} dials"
    clean = f"clean: {counts}"
    return "\n".join([clean, *lines, CLEAN_NEXT])


async def answer_check(args: ScriptArgs, catalogue: Catalogue, theme: Theme) -> str:
    return await asyncio.to_thread(_check, args.script, catalogue, theme)


def fresh_look_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    fresh = Path(tempfile.mkdtemp(prefix="look-", dir=root))
    looks = sorted(root.glob("look-*"), key=lambda path: path.stat().st_mtime, reverse=True)
    for stale in looks[LOOK_DIRS_MAX:]:
        shutil.rmtree(stale)
    return fresh


def _looked(scene: SceneData, samples: LookSamples, result: LookResult, theme: Theme) -> str:
    rejection = incomplete_look(scene, result)
    if rejection is None:
        rejection, _ = admission_problems(scene, samples, result, theme)
    verdict = LOOK_PASS if rejection is None else f"{LOOK_REFUSED}\n{rejection.render()}"
    text = cut(look_text(scene, result), REPLY_MAX_CHARS - len(verdict) - 2)
    return f"{text}\n\n{verdict}"


async def answer_look(
    args: ScriptArgs, catalogue: Catalogue, theme: Theme, config: LookConfig
) -> str:
    scene, lines = await asyncio.to_thread(_compiled, args.script, catalogue, theme)
    if scene is None:
        return "\n".join(lines)
    samples = await asyncio.to_thread(look_samples, scene, catalogue, theme)
    out = await asyncio.to_thread(fresh_look_dir, config.out)
    result = await look(scene, samples=samples, config=config.model_copy(update={"out": out}))
    return await asyncio.to_thread(_looked, scene, samples, result, theme)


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


TOOL_ARGS: dict[str, type[BaseModel]] = {
    CHECK_TOOL: ScriptArgs,
    LOOK_TOOL: ScriptArgs,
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
) -> SceneData | Rejection:
    parsed = await asyncio.to_thread(parse_script, args.script)
    if isinstance(parsed, list):
        problems = [cut(error.render(), PROBLEM_MAX_CHARS) for error in parsed[:PROBLEMS_MAX]]
        return Rejection(item=1, problems=problems)
    out = await asyncio.to_thread(fresh_look_dir, settings.look.out)
    return await admit_fn(
        parsed,
        args.say,
        previous,
        config=settings.look.model_copy(update={"out": out}),
        catalogue=catalogue,
        theme=theme,
        allow_custom=allow_custom,
    )


def _ms(since: float) -> int:
    return int((time.perf_counter() - since) * 1000)


def _failed(reason: str, error: str) -> str:
    logger.info("builder.failed reason=%s", reason)
    return error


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
) -> Admitted | str:
    left = settings.max_tokens
    spent = 0
    rejections = 0
    tools: dict[str, int] = {}
    exchange: list[Message] = []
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
            "builder.round n=%d calls=%d tokens=%d finish=%s",
            n,
            len(calls),
            tokens,
            stream.finish_reason,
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
            if isinstance(args, str):
                answer = args
            elif isinstance(args, ScriptArgs) and name == CHECK_TOOL:
                answer = await answer_check(args, catalogue, theme)
            elif isinstance(args, ScriptArgs):
                answer = await answer_look(args, catalogue, theme, settings.look)
            else:
                answer = await _submit(
                    args, previous, settings, catalogue, theme, admit_fn, allow_custom
                )
                if isinstance(answer, Rejection):
                    rejections += 1
                    logger.info("builder.rejected item=%d count=%d", answer.item, rejections)
            logger.info("builder.tool round=%d tool=%s ms=%d", n, name, _ms(began))
            if isinstance(answer, SceneData):
                logger.info(
                    "builder.admitted rounds=%d tokens=%d rejections=%d ms=%d",
                    n,
                    spent,
                    rejections,
                    _ms(start),
                )
                return Admitted(
                    script=args.script,
                    data=answer,
                    say=args.say,
                    rounds=n,
                    tools=tools,
                    rejections=rejections,
                    output_tokens=spent,
                )
            if isinstance(answer, Rejection) and rejections > 1:
                return _failed("rejected_twice", f"scene: error: rejected twice: {answer.render()}")
            if isinstance(answer, Rejection):
                answer = (
                    f"{answer.render()}\nFix it and submit again. "
                    "One more rejection ends the build."
                )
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
) -> Admitted | str:
    start = time.perf_counter()
    catalogue = catalogue.with_custom() if allow_custom else catalogue
    prompt = builder_prompt(subject, profile, scene, previous_script, catalogue, theme, error)
    try:
        async with asyncio.timeout(settings.timeout_s):
            return await _build(
                reasoning,
                prompt,
                previous,
                settings,
                catalogue,
                theme,
                admit_fn,
                allow_custom,
                start,
            )
    except TimeoutError:
        return _failed("timeout", f"scene: error: timed out after {settings.timeout_s}s")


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
) -> BuiltScene | str:
    script, data = (None, None) if previous is None else (previous.script, previous.data)
    result = await run_build(
        reasoning, subject, profile, scene, script, data, error, settings=settings
    )
    if isinstance(result, str):
        return result
    return BuiltScene(
        scene_id=scene.id, version=version, say=result.say, script=result.script, data=result.data
    )
