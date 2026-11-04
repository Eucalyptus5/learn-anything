import asyncio
import logging
import re
import time
from collections.abc import Sequence
from itertools import pairwise

import httpx2
from openai import APIError
from pydantic import BaseModel, ConfigDict, ValidationError

from tutor.lesson import Figure, LessonPlan, Scene, ScriptChunk, figure_lines
from tutor.planner import named_paths
from tutor.prompt import DONE_HEADING, FACTS_LINE, Told, TurnPrompt, answers_lines, told_lines
from tutor.reasoning import ReasoningClient, TurnChunk
from tutor.said import stand_ins
from tutor.subject_map import CATCH_UP_SUFFIX

logger = logging.getLogger(__name__)

SCRIPT_TOOL = "write_script"
SCRIPT_ERROR = "script: error: "
STRETCH_WORDS = 300
_CALL_ERRORS = (APIError, TimeoutError, httpx2.ReadError, httpx2.RemoteProtocolError)

SCRIPT_PROMPT = f"""
You write the spoken script for one scene of a lesson that a tutor teaches aloud to one
learner. Each step of the scene has a teach line, the idea the voice teaches, and a drawing that
plays beside the learner while that idea is taught. You produce exactly one call to write_script
and no prose.

IT EXPLAINS THE TOPIC, AND THE ANIMATION GOES WITH IT. It doesnt explain the animation, the animation explains the topic.

Write the chunks in playing order. Every step gets one chunk that teaches that step's teach line in
your own words, saying the idea, why it holds and what follows from it, while the drawing plays
beside it. Every chunk is set in the running example you are given, never with a placeholder for its
people, things or numbers, and never tells the learner how long or in what form to answer; a fact of
the example already told this lesson is referred to briefly, its numbers said again only when a
question's answer works on them, and its other told details are never attached again, so only the
example's protagonist is named again. A chunk never says what appears, where anything sits, what a
label or caption reads, or what colour or shape something is, and never says "you see", "look at" or
"here we have". Numbers and quantities are spoken as part of the explanation, never as a reading of the
screen. Teach only this step's idea and never get ahead of a later step's teach line. A step given
without a teach line is taught from the idea its drawing stands for, under the same rules. A step
that asks gets a second chunk, its question, placed just before the step's own chunk and marked
question true. The question chunk ends on the question, put in words close to the ask line, saying a
number already told only when the question needs it, as the number itself and never a made-up name
for it. The question never asks what its own chunk has just stated, and it keeps any reason the
step's ask line holds. {FACTS_LINE} In a script, a fact that an earlier chunk of this scene says
counts as already told. Every other chunk is marked question false.

The step that asks is the step whose teach line and drawing are the answer to its question, and
you are told them so you can hold them back. No chunk before the question, the question itself
included, may state, hint at or work out the answer, or give the numbers that answer it. The
step's own chunk, after the question, teaches the answer. It plays after the learner has
answered and the tutor has already said whether they were right, so it never says whether they
were right, and it must also make sense if the question was skipped.

The input may list the lesson's figures. An amount you state is one of these, and you never state
one a pending question asks for.

The input lists what the learner has said so far, oldest first. Build on those lines without
saying them back: never quote or restate the learner's words, and never teach or ask as new a
point the learner has already made; take it as known and carry on from it. The input may list
questions already done with: put twice already, or answered by the learner. A script never puts a
listed question again, in any words, nor asks again for the idea it asks for; when a step's ask
line would, its question chunk asks instead one short question that has the learner use that idea
for the next small step in the running example. A chunk plays later
than it was written, after answers you have not seen, so every chunk opens straight on the step's
idea: it never tells the learner they were right and never echoes their words.

The first chunk opens the scene. It may play straight after the end of the previous scene, so
it can begin with a short turn from that scene, but it never repeats it. It never refers to an
earlier session, as in "last time": the previous scene played moments ago in this same session.
When the input says the scene is a catch-up, its first chunk opens the catch-up in your own words
as another angle on the running example, and the catch-up may bring numbers of the example not
yet told.

The chunks are synthesized to audio. Write plain spoken English in ASCII only: no symbols, no
equations in symbols, no markdown, no lists, no angle brackets. Say Greek letters and operators
as words, such as theta, epsilon, times and over. End every chunk with a full stop, a question
mark or an exclamation mark. Never name a scene number or a step number aloud.
""".strip()

SCRIPT_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": SCRIPT_TOOL,
            "description": "Hand over the scene's spoken script: its chunks in playing order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "chunks": {
                        "type": "array",
                        "description": "The chunks in playing order.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "step": {
                                    "type": "integer",
                                    "description": "The step this chunk belongs to, from 1.",
                                },
                                "question": {
                                    "type": "boolean",
                                    "description": (
                                        "True for the question put just before an asking "
                                        "step's own chunk; false for a step's own narration."
                                    ),
                                },
                                "text": {
                                    "type": "string",
                                    "description": "The spoken words: plain ASCII sentences.",
                                },
                            },
                            "required": ["step", "question", "text"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["chunks"],
                "additionalProperties": False,
            },
        },
    }
]


SCREEN_PHRASES: tuple[str, ...] = (
    r"(you|we) (can |now |will )?see",
    r"look at",
    r"on (the )?screen",
    r"the screen",
    r"the (picture|canvas|board|diagram|animation|drawing)",
    r"appears",
    r"pops up",
    r"is drawn",
    r"we (just )?(draw|drew)",
    r"labell?ed",
    r"(a|the) label",
    r"(it|that|which) (reads|says)",
    r"on the (left|right)",
    r"in the corner",
    r"here (we have|is our picture|are our axes)",
)
_SCREEN_FAULT = "; teach the idea and never say what is drawn"
_SCREEN = [re.compile(rf"\b{phrase}\b", re.IGNORECASE) for phrase in SCREEN_PHRASES]


def screen_phrase(text: str) -> str | None:
    for pattern in _SCREEN:
        found = pattern.search(text)
        if found is not None:
            return found.group(0).lower()
    return None


class _Script(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunks: list[ScriptChunk]


def _spell(order: list[tuple[int, bool]]) -> str:
    return ", ".join(f"question {n}" if question else f"step {n}" for n, question in order)


def chunk_order(scene: Scene) -> list[tuple[int, bool]]:
    order: list[tuple[int, bool]] = []
    for n, step in enumerate(scene.steps, start=1):
        if step.ask:
            order.append((n, True))
        order.append((n, False))
    return order


def script_fault(scene: Scene, chunks: list[ScriptChunk]) -> str | None:
    found = [(chunk.step, chunk.question) for chunk in chunks]
    wanted = chunk_order(scene)
    if found != wanted:
        return f"the chunks run {_spell(found) or 'empty'}; they must run {_spell(wanted)}"
    for chunk in chunks:
        name = f"the {'question' if chunk.question else 'chunk'} for step {chunk.step}"
        text = chunk.text.strip()
        if not text:
            return f"{name} is empty"
        if not text.isascii():
            odd = ", ".join(sorted({ascii(char) for char in text if not char.isascii()}))
            return f"{name} has characters outside ASCII: {odd}"
        if "<" in text or ">" in text:
            return f"{name} has an angle bracket"
        if text[-1] not in ".?!":
            return f"{name} does not end with a full stop, a question mark or an exclamation mark"
        if chunk.question and not text.endswith("?"):
            return f"{name} does not end with a question mark"
        found = stand_ins(text)
        if found:
            return (
                f"{name} says '{found[0]}'; name the running example's own people, things and "
                "numbers, never a made-up name for a told number, and never say how to shape an "
                "answer"
            )
    for chunk in chunks:
        phrase = screen_phrase(chunk.text)
        if phrase is not None:
            name = f"the {'question' if chunk.question else 'chunk'} for step {chunk.step}"
            return f"{name} describes the screen ('{phrase}'){_SCREEN_FAULT}"
    asks = [n for n, chunk in enumerate(chunks) if chunk.question]
    bounds = [(-1, "the scene's start")]
    bounds += [(n, f"question {chunks[n].step}") for n in asks]
    bounds.append((len(chunks), "the scene's end"))
    for (first, start), (last, end) in pairwise(bounds):
        words = sum(len(chunk.text.split()) for chunk in chunks[first + 1 : last])
        inner = first >= 0 and last < len(chunks)
        limit = STRETCH_WORDS if inner or not asks else STRETCH_WORDS // 2
        if words > limit:
            return (
                f"the script runs {words} words without a question from {start} to {end}; "
                f"keep this stretch under {limit} words"
            )
    return None


def script_prompt(
    subject: str,
    starting_from: str,
    example: str | None,
    plan: LessonPlan,
    n: int,
    rejected: str | None,
    *,
    told: Told,
    answers: list[str],
    done: list[str] | None = None,
    figures: Sequence[Figure] = (),
) -> TurnPrompt:
    scene = plan.scenes[n - 1]
    previous = plan.scenes[n - 2].title if n > 1 else "none; this scene opens the lesson"
    lines = [f"Subject: {subject}"]
    if starting_from:
        lines.append(f"Starting from: {starting_from}")
    if example is not None:
        lines.append(f"The running example: {example}")
    lines += figure_lines(figures)
    lines += told_lines(told)
    lines += answers_lines(answers)
    if done:
        lines += [DONE_HEADING, *(f"- {question}" for question in done)]
    lines += [f"Previous scene: {previous}", f"This scene: {scene.title}"]
    if scene.id.endswith(CATCH_UP_SUFFIX):
        lines.append(
            "This scene is a catch-up: its first chunk opens the catch-up as another angle on "
            "the running example."
        )
    lines += [f"As a whole it shows: {scene.show}", "Its steps:"]
    for k, step in enumerate(scene.steps, start=1):
        taught = bool(step.teach.strip())
        if taught:
            lines += [f"{k}. Teach: {step.teach}", f"   Drawn meanwhile: {step.show}"]
        else:
            lines.append(f"{k}. {step.show}")
        if step.ask:
            lines.append(f"   Step {k} asks first: {step.ask}")
            lines.append(
                f"   Step {k}'s teach line and drawing are the answer: no chunk before the "
                "question may give them."
                if taught
                else f"   Step {k}'s picture, above, is the answer: no chunk before the question "
                "may give it."
            )
    lines.append(f"Write the chunks in this order: {_spell(chunk_order(scene))}.")
    text = "\n".join(lines)
    if rejected is not None:
        text += (
            f"\n\nYour previous call was rejected: {rejected}. Call write_script again with the "
            "whole scene."
        )
    return TurnPrompt(system=SCRIPT_PROMPT, user_text=text)


async def _attempt(
    reasoning: ReasoningClient,
    prompt: TurnPrompt,
    scene: Scene,
    *,
    model: str,
    effort: str,
    max_tokens: int,
    timeout_s: float,
) -> list[ScriptChunk] | tuple[str, str]:
    call: TurnChunk | None = None
    stream = reasoning.start_turn(
        prompt,
        tools=SCRIPT_TOOLS,
        effort=effort,
        max_tokens=max_tokens,
        # Meta's endpoint refuses tool_choice "required"
        tool_choice="auto",
        model=model,
    )
    try:
        async with asyncio.timeout(timeout_s) as bound:
            async for chunk in stream:
                if chunk.kind == "tool_call" and call is None:
                    call = chunk
    except _CALL_ERRORS as error:
        await stream.cancel()
        if bound.expired():
            return "timeout", "timeout"
        return "call", f"call failed: {type(error).__name__}"
    if call is None or not call.tool_name:
        return "no_tool_call", "no tool call"
    if call.tool_name != SCRIPT_TOOL:
        return "unexpected_tool", f"unexpected tool {call.tool_name}"
    if stream.finish_reason == "length":
        return "truncated", f"truncated at {max_tokens} tokens"
    try:
        chunks = _Script.model_validate_json(call.text).chunks
    except ValidationError as exc:
        fit = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or 'body'}: {item['msg']}"
            for item in exc.errors()
        )
        return "arguments", f"the arguments do not fit write_script: {fit}"
    fault = script_fault(scene, chunks)
    if fault is not None:
        ordered = [(chunk.step, chunk.question) for chunk in chunks] == chunk_order(scene)
        if not ordered:
            return "order", fault
        return ("screen" if fault.endswith(_SCREEN_FAULT) else "text"), fault
    if await asyncio.to_thread(named_paths, [chunk.text for chunk in chunks]):
        return "position", "the script names a source position"
    return chunks


async def write_script(
    reasoning: ReasoningClient,
    subject: str,
    starting_from: str,
    example: str | None,
    plan: LessonPlan,
    n: int,
    *,
    told: Told,
    answers: list[str],
    done: list[str] | None = None,
    figures: Sequence[Figure] = (),
    model: str,
    effort: str,
    max_tokens: int,
    timeout_s: float,
) -> list[ScriptChunk] | str:
    scene = plan.scenes[n - 1]
    rejected: str | None = None
    for attempt in (1, 2):
        logger.info("script.started scene_id=%s attempt=%d", scene.id, attempt)
        start = time.perf_counter()
        outcome = await _attempt(
            reasoning,
            script_prompt(
                subject,
                starting_from,
                example,
                plan,
                n,
                rejected,
                told=told,
                answers=answers,
                done=done,
                figures=figures,
            ),
            scene,
            model=model,
            effort=effort,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
        if isinstance(outcome, list):
            logger.info(
                "script.written scene_id=%s attempt=%d ms=%d chunks=%d",
                scene.id,
                attempt,
                int((time.perf_counter() - start) * 1000),
                len(outcome),
            )
            return outcome
        code, rejected = outcome
        logger.info("script.rejected scene_id=%s attempt=%d reason=%s", scene.id, attempt, code)
    return f"{SCRIPT_ERROR}{rejected}"
