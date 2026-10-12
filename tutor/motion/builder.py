import asyncio
import hashlib
import shutil
import tempfile
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from tutor.lesson import Scene
from tutor.motion.catalogue import Catalogue
from tutor.motion.check import compile_scene
from tutor.motion.language import ERRORS_MAX, SCRIPT_MAX_CHARS, parse_script
from tutor.motion.look import LookConfig, LookSamples, look, look_text
from tutor.motion.schema import SceneData
from tutor.motion.theme import Theme
from tutor.prompt import TurnPrompt
from tutor.visuals import StepLine

DOCS_TOOL = "docs"
CHECK_TOOL = "check"
LOOK_TOOL = "look"
SUBMIT_TOOL = "submit"
LOOK_DIRS_MAX = 200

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
- Work in a loop: draft the whole script, run check on it, fix every problem, run look,
  compare each step's description with its show line, fix what differs, then call submit once
  with the script and the say lines.
- docs with a kind gives the full card of a block, motion or pattern; read it before using
  one the index leaves unclear."""

_EXAMPLE_BLOCKS = [f"Example ({name}):\n{text}" for name, text in EXAMPLES.items()]


class DocsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = Field(min_length=1, max_length=40)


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
    _tool(DOCS_TOOL, "Return the full card of one block, motion or pattern.", DocsArgs),
    _tool(
        CHECK_TOOL,
        "Run the quick check on a whole script. Returns clean or every problem with its line "
        "and an example.",
        ScriptArgs,
    ),
    _tool(
        LOOK_TOOL,
        "Lay the script out in the real runtime and return, as text, the end state of every "
        "step and any layout problem.",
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
    system = "\n\n".join([RULES, GRAMMAR, index, *_EXAMPLE_BLOCKS])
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


def answer_docs(args: DocsArgs, catalogue: Catalogue) -> str:
    return catalogue.docs(args.kind)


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
    return "\n".join([clean, *lines])


async def answer_check(args: ScriptArgs, catalogue: Catalogue, theme: Theme) -> str:
    return await asyncio.to_thread(_check, args.script, catalogue, theme)


def fresh_look_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    fresh = Path(tempfile.mkdtemp(prefix="look-", dir=root))
    looks = sorted(root.glob("look-*"), key=lambda path: path.stat().st_mtime, reverse=True)
    for stale in looks[LOOK_DIRS_MAX:]:
        shutil.rmtree(stale)
    return fresh


async def answer_look(
    args: ScriptArgs, catalogue: Catalogue, theme: Theme, config: LookConfig
) -> str:
    scene, lines = await asyncio.to_thread(_compiled, args.script, catalogue, theme)
    if scene is None:
        return "\n".join(lines)
    out = await asyncio.to_thread(fresh_look_dir, config.out)
    result = await look(
        scene,
        samples=LookSamples(motion=1, variants=[]),
        config=config.model_copy(update={"out": out}),
    )
    return await asyncio.to_thread(look_text, scene, result)
