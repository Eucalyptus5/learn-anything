import asyncio
import logging
from collections.abc import Sequence
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tutor.prompt import TurnPrompt
from tutor.reasoning import ReasoningClient, ToolFailure, call_tool, untitled_schema
from tutor.subject_map import MapCore, MapQuestion, Misconception, _fit

logger = logging.getLogger(__name__)

SCORE_ERROR = "score: error: "
HINT_GIVEN = "Hint given: "
FILL_IN_ASKED = "Fill-in asked: "
PUT_POINTS = (
    "A point the tutor said aloud while putting the pending question, such as the moment the "
    "question is set at, need not be in the answer for the answer to hold it. The reason or "
    "result the question asks for must still come from the answer, and an answer that gives no "
    "listed point of its own holds none of them."
)

Mark = Literal["covered", "partial", "missing"]
Status = Literal["solid", "partial", "wrong"]


class PriorIdea(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    misconceptions: list[Misconception]


class ScoreInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    put: list[str] = Field(default_factory=list)
    expects: list[str]
    misconceptions: list[Misconception]
    prior: list[PriorIdea]
    terms: list[str]
    told: list[str] = Field(default_factory=list)
    answer: str
    confidence_reply: str | None = None


class PriorHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idea: str = Field(description="The id of the prerequisite whose misconception matched.")
    misconception: int = Field(
        description="The 0-based place of the matched belief in that prerequisite's list."
    )


class TermHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    term: str = Field(description="The misused term, exactly as it appears in terms.")
    idea: str = Field(description="The id of the prerequisite that term belongs to.")


class ScoreResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    marks: list[Mark] = Field(
        description="One mark per expect, in the order given: covered, partial or missing."
    )
    misconception: int | None = Field(
        default=None,
        description="The 0-based place of the idea's own misconception the answer states, or null.",
    )
    prior: PriorHit | None = Field(
        default=None, description="A prerequisite's misconception the answer states, or null."
    )
    misused_term: TermHit | None = Field(
        default=None, description="A prerequisite's term the answer misuses, or null."
    )
    confidence: Literal["sure", "guess"] | None = Field(
        default=None,
        description="sure or guess when the learner said how confident they are, else null.",
    )


class Scored(NamedTuple):
    status: Status
    agreed: bool
    results: list[ScoreResult]


def score_input(
    view: MapCore,
    idea_id: str,
    question: MapQuestion,
    answer: str,
    hint: str | None = None,
    blank: str | None = None,
    *,
    told: Sequence[str] = (),
    put: Sequence[str] = (),
) -> ScoreInput:
    idea = view.idea(idea_id)
    prior = [PriorIdea(id=n, misconceptions=view.idea(n).misconceptions) for n in idea.needs]
    if blank is not None:
        answer = f"{FILL_IN_ASKED}{blank}\n{answer}"
    return ScoreInput(
        question=question.text,
        put=list(put),
        expects=question.expects,
        misconceptions=idea.misconceptions,
        prior=prior,
        terms=view.terms,
        told=list(told),
        answer=answer if hint is None else f"{HINT_GIVEN}{hint}\n{answer}",
    )


def result_fault(item: ScoreInput, result: ScoreResult) -> str | None:
    if len(result.marks) != len(item.expects):
        return f"{SCORE_ERROR}marks: {len(result.marks)} marks for {len(item.expects)} expects"
    if result.misconception is not None and not 0 <= result.misconception < len(
        item.misconceptions
    ):
        return (
            f"{SCORE_ERROR}misconception: {result.misconception} is out of range for "
            f"{len(item.misconceptions)} misconceptions"
        )
    prior = {p.id: p.misconceptions for p in item.prior}
    if result.prior is not None:
        if result.prior.idea not in prior:
            return f"{SCORE_ERROR}prior: {result.prior.idea} is not a given prerequisite"
        if not 0 <= result.prior.misconception < len(prior[result.prior.idea]):
            return (
                f"{SCORE_ERROR}prior: misconception {result.prior.misconception} is out of "
                f"range for {result.prior.idea}"
            )
    if result.misused_term is not None:
        if result.misused_term.term not in item.terms:
            return f"{SCORE_ERROR}misused_term: {result.misused_term.term!r} is not a given term"
        if result.misused_term.idea not in prior:
            return (
                f"{SCORE_ERROR}misused_term: {result.misused_term.idea} is not a given prerequisite"
            )
    return None


def status_of(result: ScoreResult) -> Status:
    if result.misconception is not None:
        return "wrong"
    if all(mark == "covered" for mark in result.marks):
        return "solid"
    if all(mark == "missing" for mark in result.marks):
        return "wrong"
    return "partial"


def agree(runs: list[ScoreResult | str]) -> Scored:
    results = [run for run in runs if isinstance(run, ScoreResult)]
    statuses = {status_of(result) for result in results}
    if len(results) == len(runs) and len(statuses) == 1:
        return Scored(statuses.pop(), True, results)
    return Scored("partial", False, results)


SCORE_TOOL = "score_answer"
SCORE_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": SCORE_TOOL,
            "description": (
                "Hand over one mark per expect and any matched misconception, prerequisite "
                "misconception, misused term and stated confidence."
            ),
            "parameters": untitled_schema(ScoreResult),
        },
    }
]

SCORER_PROMPT = f"""
You score one spoken answer from a learner against a short rubric. The answer is a speech
recognizer's transcript, so it may hold misheard words, false starts and filler; judge what the
learner meant, not how it is phrased. You produce exactly one call to score_answer and no prose.

You are given, as JSON: the question the tutor asked, called the pending question; put, what the
tutor said aloud while putting the pending question, each time it was put, oldest first;
expects, the points a complete answer contains; misconceptions, the beliefs about this idea that
are known to be wrong, each with its correction; prior, the idea's prerequisites, each with its
id and its own misconceptions; terms, the subject's technical words; told, the details of the
running example, such as numbers, names and places, the tutor has already said this lesson; the
answer; and confidence_reply, the learner's reply when asked whether they were sure or guessing,
or null.

marks: one mark per expect, in the order given.
- covered: the answer gives the point's idea, in any words, or something that clearly implies it.
- partial: the answer gets part of the point, or gestures at it without saying it clearly.
- missing: the answer does not say it, says something else, or contradicts it.
A number or name listed in told need not be said again for the point to count as covered: the
tutor has already said it, so an answer that gives the point's idea without it covers the point.
{PUT_POINTS} A point the answer holds this way is marked covered.
Mark only what the answer says. Do not credit a point because the learner would probably know
it, and do not credit a point the answer states and then takes back. An answer such as "I don't
know" or "not yet" marks every expect missing. A line that starts Hint given: is the tutor's hint
before the answer, not the learner's words, and a point only the hint names is not covered.
A line that starts Fill-in asked: is the question the tutor asked the learner to complete, with
what in the place of the missing part or a written blank there, and the answer is the word or
words that go in that place; mark each expect against that question with the learner's words in
that place.

misconception: the 0-based place in misconceptions of a belief the answer states or clearly
relies on, or null. Only a belief the answer actually holds counts, not one it mentions in
order to reject. When the answer holds more than one, give the one it relies on most.

prior: when the answer states or relies on one of a prerequisite's misconceptions, the
prerequisite's id and the 0-based place of that belief in its list; else null.

misused_term: when the answer uses one of the terms wrongly, in a way that shows a prerequisite
is not understood, the term exactly as it appears in terms and the id of the prerequisite in
prior it belongs to; else null. A term that is only mispronounced or misheard is not misused.

confidence: sure when confidence_reply or the answer says the learner is confident, guess when
it says they are unsure or guessing, else null.

When misconception, prior, misused_term or confidence has no value, leave that field out of the call entirely instead of writing null.

Be strict and consistent: the same answer should get the same marks every time.
""".strip()


async def _run(
    reasoning: ReasoningClient,
    item: ScoreInput,
    *,
    model: str,
    effort: str,
    max_tokens: int,
    timeout_s: float,
) -> ScoreResult | str:
    body = await call_tool(
        reasoning,
        TurnPrompt(system=SCORER_PROMPT, user_text=item.model_dump_json()),
        SCORE_TOOLS,
        model=model,
        effort=effort,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )
    if isinstance(body, ToolFailure):
        return f"{body.code}: {body.detail}"
    try:
        result = ScoreResult.model_validate(body)
    except ValidationError as exc:
        return f"refused: {SCORE_ERROR}the result does not fit {SCORE_TOOL}: {_fit(exc)}"
    fault = result_fault(item, result)
    return result if fault is None else f"refused: {fault}"


async def score(
    reasoning: ReasoningClient,
    item: ScoreInput,
    runs: int,
    *,
    model: str,
    effort: str,
    max_tokens: int,
    timeout_s: float,
) -> Scored:
    found = await asyncio.gather(
        *(
            _run(
                reasoning,
                item,
                model=model,
                effort=effort,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
            )
            for _ in range(runs)
        )
    )
    return agree(found)


class Background(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: str = Field(
        min_length=1,
        max_length=300,
        description="What the learner wants from the subject, in their own words.",
    )
    built: bool = Field(
        description="True when the learner has built or used something related to the subject."
    )
    reaches: str | None = Field(
        default=None,
        description=(
            "The id of the highest main-chain idea the answer shows the learner using, if any."
        ),
    )


BACKGROUND_TOOL = "read_background"
BACKGROUND_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": BACKGROUND_TOOL,
            "description": (
                "Hand over the learner's goal in their own words, whether they have built or "
                "used related things, and the highest main-chain idea they show they use."
            ),
            "parameters": untitled_schema(Background),
        },
    }
]

BACKGROUND_PROMPT = """
You read a learner's first reply in a spoken lesson. The tutor asked what brings them to the
subject; the reply is a speech recognizer's transcript, so it may hold misheard words, false
starts and filler. You are given the subject, the question the tutor asked, the learner's answer,
when the learner said it earlier, where they are starting from, and the subject's main chain of
ideas, simplest first, each as its id and title. You produce exactly one call to read_background
and no prose.

goal: what the learner wants from the subject, in their own words, at most 300 characters. Keep
their wording and drop only filler and false starts. When the reply names no goal, give the
subject as they would say it.

built: true when the learner says they have built, used or worked with something related to
the subject, else false.

reaches: the id of the highest idea in the main chain that the answer shows the learner using,
exactly as the chain gives it. Count an idea only when the answer uses it or plainly relies on
it, not when it only names the subject or a word from a title. When the answer shows none of
them, leave reaches out of the call entirely.
""".strip()


async def read_background(
    reasoning: ReasoningClient,
    subject: str,
    question: str,
    answer: str,
    starting_from: str,
    chain: list[tuple[str, str]],
    *,
    model: str,
    effort: str,
    max_tokens: int,
    timeout_s: float,
) -> Background | None:
    lines = [f"Subject: {subject}", f"Question: {question}", f"Answer: {answer}"]
    if starting_from:
        lines.append(f"Starting from: {starting_from}")
    lines += ["Main chain, simplest first:", *(f"- {idea}: {title}" for idea, title in chain)]
    body = await call_tool(
        reasoning,
        TurnPrompt(system=BACKGROUND_PROMPT, user_text="\n".join(lines)),
        BACKGROUND_TOOLS,
        model=model,
        effort=effort,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )
    if isinstance(body, ToolFailure):
        logger.warning("lead.background_failed reason=%s", body.code)
        return None
    try:
        found = Background.model_validate(body)
    except ValidationError:
        logger.warning("lead.background_failed reason=refused")
        return None
    if found.reaches not in {idea for idea, _ in chain}:
        return found.model_copy(update={"reaches": None})
    return found


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    same: bool = Field(
        description="True when the spoken question has the same best answer as the map question."
    )
    in_example: bool = Field(description="True when the spoken question is set in the example.")


JUDGE_MAX_TOKENS = 5000
JUDGE_TIMEOUT_S = 60.0
JUDGE_TOOL = "judge_question"
JUDGE_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": JUDGE_TOOL,
            "description": (
                "Hand over whether the spoken question has the map question's best answer and "
                "whether it is set in the running example."
            ),
            "parameters": untitled_schema(Verdict),
        },
    }
]

JUDGE_PROMPT = """
You check one question a tutor spoke aloud in a lesson against the question the lesson planned.
You are given the planned question, the points its best answer contains, the running example the
lesson is set in, and the question as spoken. You produce exactly one call to judge_question and
no prose.

same: true when a learner who gave the planned question's best answer would also have answered
the spoken question fully and well; the wording, the order and the setting may differ. False
when the spoken question asks for something else, asks for more or less than those points, or
asks more than one thing.

in_example: true when the spoken question is set in the running example, using its situation,
names or numbers; false when it is abstract or set somewhere else.
""".strip()


async def judge(
    reasoning: ReasoningClient,
    question: str,
    expects: list[str],
    example: str,
    spoken: str,
    *,
    model: str,
    effort: str,
) -> Verdict | None:
    lines = [
        f"Planned question: {question}",
        "Its best answer contains:",
        *(f"- {expect}" for expect in expects),
        f"The running example: {example}",
        f"Spoken question: {spoken}",
    ]
    body = await call_tool(
        reasoning,
        TurnPrompt(system=JUDGE_PROMPT, user_text="\n".join(lines)),
        JUDGE_TOOLS,
        model=model,
        effort=effort,
        max_tokens=JUDGE_MAX_TOKENS,
        timeout_s=JUDGE_TIMEOUT_S,
    )
    if isinstance(body, ToolFailure):
        return None
    try:
        return Verdict.model_validate(body)
    except ValidationError:
        return None
