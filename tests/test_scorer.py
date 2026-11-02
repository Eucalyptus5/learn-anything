import asyncio
import hashlib
import json

from tests.fakes import FakeStream, FakeWriter, small
from tutor.reasoning import TurnChunk
from tutor.scorer import (
    BACKGROUND_PROMPT,
    BACKGROUND_TOOL,
    BACKGROUND_TOOLS,
    HINT_GIVEN,
    JUDGE_PROMPT,
    JUDGE_TOOL,
    JUDGE_TOOLS,
    SCORE_TOOL,
    SCORE_TOOLS,
    SCORER_PROMPT,
    Background,
    PriorHit,
    ScoreInput,
    ScoreResult,
    TermHit,
    Verdict,
    agree,
    judge,
    read_background,
    result_fault,
    score,
    score_input,
    status_of,
)
from tutor.subject_map import main_chain, map_view

SCORER_PROMPT_SHA = "b2a46ccc945c91246474255d40df93d533bc330ef26c6eb016a45a84df752374"
SCORER_SCHEMA_SHA = "a4fda2133b490e4c91ea74bb1f9a79035994884c033b77bac19c34d0fafd5eea"
CALL = {"model": "muse", "effort": "high", "max_tokens": 5000, "timeout_s": 60.0}
HANG_GUARD_S = 20.0

view = map_view(small())
clip = view.idea("clip")


def item() -> ScoreInput:
    return score_input(view, "clip", clip.explain, "it caps the ratio")


def result(marks: list[str], **rest: object) -> ScoreResult:
    return ScoreResult(marks=marks, **rest)


def scored_call(args: dict, hold: asyncio.Event | None = None) -> FakeStream:
    call = TurnChunk(
        kind="tool_call", text=json.dumps(args), tool_call_id="c", tool_name=SCORE_TOOL
    )
    return FakeStream([call], hold=hold)


def background_call(args: dict) -> FakeStream:
    call = TurnChunk(
        kind="tool_call", text=json.dumps(args), tool_call_id="c", tool_name=BACKGROUND_TOOL
    )
    return FakeStream([call])


def judge_call(args: dict) -> FakeStream:
    call = TurnChunk(
        kind="tool_call", text=json.dumps(args), tool_call_id="c", tool_name=JUDGE_TOOL
    )
    return FakeStream([call])


def test_score_input_gathers_the_prerequisites() -> None:
    given = item()

    assert [p.id for p in given.prior] == ["ratio", "advantage", "baseline"]
    for prior in given.prior:
        assert prior.misconceptions == view.idea(prior.id).misconceptions
    assert given.terms == view.terms
    assert given.expects == clip.explain.expects
    assert given.question == clip.explain.text
    assert given.misconceptions == clip.misconceptions
    assert given.answer == "it caps the ratio"
    assert given.confidence_reply is None


def test_a_hinted_answer_carries_its_hint() -> None:
    given = score_input(view, "clip", clip.explain, "it caps the ratio", "Think of the cap.")

    plain = score_input(view, "clip", clip.explain, "it caps the ratio")
    hint, said = given.answer.split("\n")

    assert hint == f"{HINT_GIVEN}Think of the cap."
    assert said == plain.answer == "it caps the ratio"
    flat = " ".join(SCORER_PROMPT.split())
    assert f"A line that starts {HINT_GIVEN.strip()} is the tutor's hint" in flat
    assert "a point only the hint names is not covered" in flat


def test_a_filled_blank_is_scored_with_its_sentence() -> None:
    sentence = "Her phone does not keep the full what schedule?"

    filled = score_input(view, "clip", clip.explain, "the kitchen", blank=sentence)
    hinted = score_input(
        view, "clip", clip.explain, "the kitchen", hint="Look at Dallas.", blank=sentence
    )
    plain = score_input(view, "clip", clip.explain, "the kitchen", blank=None)

    assert filled.answer == f"Fill-in asked: {sentence}\nthe kitchen"
    assert hinted.answer == f"Hint given: Look at Dallas.\nFill-in asked: {sentence}\nthe kitchen"
    assert plain.answer == "the kitchen"


def test_the_scorer_prompt_reads_a_fill_in() -> None:
    assert "Fill-in asked" in SCORER_PROMPT
    assert SCORER_PROMPT.isascii()


async def test_a_told_detail_rides_with_the_answer() -> None:
    source = ["one in one hundred"]
    given = score_input(view, "clip", clip.explain, "it depends how common it is", told=source)
    source.append("Austin")
    marks = {"marks": ["covered"] * len(clip.explain.expects)}
    told, plain = scored_call(marks), scored_call(marks)

    await score(FakeWriter([told]), given, 1, **CALL)
    await score(FakeWriter([plain]), item(), 1, **CALL)

    assert json.loads(told.prompt.user_text)["told"] == ["one in one hundred"]
    assert json.loads(plain.prompt.user_text)["told"] == []


def test_the_scorer_prompt_lets_a_told_detail_go_unsaid() -> None:
    flat = " ".join(SCORER_PROMPT.split())

    assert "told, the details of the running example" in flat
    assert "the tutor has already said this lesson; the answer;" in flat
    assert (
        "A number or name listed in told need not be said again for the point to count as covered"
        in flat
    )
    assert "- covered: the answer gives the point's idea, in any words" in flat
    assert SCORER_PROMPT.isascii()


def test_status() -> None:
    assert status_of(result(["covered", "covered"])) == "solid"
    assert status_of(result(["covered", "missing"])) == "partial"
    assert status_of(result(["partial", "partial"])) == "partial"
    assert status_of(result(["partial", "missing"])) == "partial"
    assert status_of(result(["missing", "missing"])) == "wrong"
    assert status_of(result(["covered", "covered"], misconception=0)) == "wrong"
    prior = PriorHit(idea="ratio", misconception=0)
    assert status_of(result(["covered"], prior=prior)) == "solid"
    term = TermHit(term="policy", idea="ratio")
    assert status_of(result(["covered"], misused_term=term)) == "solid"


def test_agreement() -> None:
    solid = result(["covered"])
    partial = result(["partial", "covered"])

    assert tuple(agree([solid, solid, solid]))[:2] == ("solid", True)
    assert tuple(agree([solid, solid, partial]))[:2] == ("partial", False)
    assert tuple(agree([solid, solid, "map: error"]))[:2] == ("partial", False)
    assert tuple(agree([solid]))[:2] == ("solid", True)


def test_result_fault() -> None:
    two = item().model_copy(update={"expects": ["Clip the ratio.", "Use 1.2."]})
    cases = [
        (two, result(["covered"] * 3), "marks"),
        (item(), result(["covered"], misconception=7), "misconception"),
        (item(), result(["covered"], prior=PriorHit(idea="trust", misconception=0)), "prior"),
        (
            item(),
            result(["covered"], misused_term=TermHit(term="gradient", idea="ratio")),
            "misused_term",
        ),
    ]

    for given, found, field in cases:
        fault = result_fault(given, found)
        assert fault is not None and fault.startswith(f"score: error: {field}: ")
    assert result_fault(item(), result(["covered"], misconception=1)) is None
    assert result_fault(item(), result(["covered"], prior=PriorHit(idea="clip", misconception=0)))
    out_of_range = PriorHit(idea="baseline", misconception=1)
    assert result_fault(item(), result(["covered"], prior=out_of_range)).startswith(
        "score: error: prior: "
    )


def test_a_term_hit_names_a_prerequisite() -> None:
    term = view.terms[0]

    def hit(idea: str) -> str | None:
        return result_fault(item(), result(["covered"], misused_term=TermHit(term=term, idea=idea)))

    assert hit("ratio") is None
    for idea in ("trust", "clip"):
        fault = hit(idea)
        assert fault is not None and fault.startswith("score: error: misused_term: ")


async def test_three_runs_start_together() -> None:
    holds = [asyncio.Event() for _ in range(3)]
    marks = [["covered"], ["partial"], ["missing"]]
    streams = [scored_call({"marks": m}, hold) for m, hold in zip(marks, holds, strict=True)]
    writer = FakeWriter(streams)

    task = asyncio.create_task(score(writer, item(), 3, **CALL))
    await asyncio.wait_for(
        asyncio.gather(*(stream.started.wait() for stream in streams)), HANG_GUARD_S
    )

    assert len(writer.calls) == 3
    assert not task.done()
    for hold in reversed(holds):
        hold.set()
    scored = await asyncio.wait_for(task, HANG_GUARD_S)

    assert [r.marks for r in scored.results] == marks
    assert (scored.status, scored.agreed) == ("partial", False)
    for stream in streams:
        assert stream.prompt.system == SCORER_PROMPT
        assert stream.prompt.user_text == item().model_dump_json()
        assert stream.request["tools"] == SCORE_TOOLS
        assert stream.request["max_tokens"] == 5000


async def test_a_refused_run_disagrees() -> None:
    solid = {"marks": ["covered"]}
    streams = [
        scored_call(solid),
        scored_call({"marks": ["covered", "covered"]}),
        scored_call(solid),
    ]

    scored = await score(FakeWriter(streams), item(), 3, **CALL)

    assert (scored.status, scored.agreed) == ("partial", False)
    assert len(scored.results) == 2
    unfit = [scored_call(solid), scored_call(solid), scored_call({"marks": ["covered"], "x": 1})]
    assert tuple(await score(FakeWriter(unfit), item(), 3, **CALL))[:2] == ("partial", False)
    three = [scored_call(solid) for _ in range(3)]
    assert tuple(await score(FakeWriter(three), item(), 3, **CALL))[:2] == ("solid", True)


async def test_read_background() -> None:
    args = {"goal": "ship a bot", "built": True}
    plain = background_call(args)
    started = background_call(args)

    found = await read_background(
        FakeWriter([plain]), "PPO", "What brings you here?", "I want to ship a bot", "", [], **CALL
    )
    await read_background(
        FakeWriter([started]), "PPO", "What brings you here?", "a bot", "some RL", [], **CALL
    )
    long = await read_background(
        FakeWriter([background_call({"goal": "g" * 301, "built": False})]),
        "PPO",
        "What brings you here?",
        "a bot",
        "",
        [],
        **CALL,
    )

    assert found == Background(goal="ship a bot", built=True)
    assert plain.prompt.system == BACKGROUND_PROMPT
    assert plain.request["tools"] == BACKGROUND_TOOLS
    assert "I want to ship a bot" in plain.prompt.user_text
    assert "Starting from:" not in plain.prompt.user_text
    assert "\nStarting from: some RL" in started.prompt.user_text
    assert long is None


async def test_the_reading_reaches_an_idea_in_the_chain() -> None:
    chain = [(idea, view.idea(idea).title) for idea in main_chain(view)]
    reached = background_call({"goal": "ship a bot", "built": True, "reaches": "advantage"})
    unknown = background_call({"goal": "ship a bot", "built": True, "reaches": "unknown-id"})
    off_chain = background_call({"goal": "ship a bot", "built": True, "reaches": "ratio"})
    asked = ("PPO", "What brings you here?", "I weigh returns against a baseline", "", chain)

    found = await read_background(FakeWriter([reached]), *asked, **CALL)
    lost = await read_background(FakeWriter([unknown]), *asked, **CALL)
    branch = await read_background(FakeWriter([off_chain]), *asked, **CALL)

    assert found is not None and found.reaches == "advantage"
    assert lost is not None and lost.reaches is None
    assert branch is not None and branch.reaches is None
    lines = reached.prompt.user_text.splitlines()
    assert [f"- {idea}: {title}" for idea, title in chain] == [
        line for line in lines if line.startswith("- ")
    ]
    assert [idea for idea, _ in chain] == ["policy", "returns", "advantage", "clip", "ppo"]
    assert "reaches" in BACKGROUND_PROMPT


async def test_the_judge_returns_its_verdict() -> None:
    question = clip.explain
    spoken = "When Rover's new policy moves the turn from 0.3 to 0.2, what does clipping do?"
    verdict = judge_call({"same": True, "in_example": False})
    malformed = judge_call({"same": "maybe"})
    asked = (question.text, list(question.expects), view.example, spoken)

    found = await judge(FakeWriter([verdict]), *asked, model="muse", effort="minimal")
    broken = await judge(FakeWriter([malformed]), *asked, model="muse", effort="minimal")

    assert found == Verdict(same=True, in_example=False)
    assert broken is None
    assert verdict.prompt.system == JUDGE_PROMPT
    assert verdict.request["tools"] == JUDGE_TOOLS
    assert verdict.request["effort"] == "minimal"
    text = verdict.prompt.user_text
    assert question.text in text and spoken in text and view.example in text
    assert all(expect in text for expect in question.expects)


def test_the_judge_lets_a_question_state_its_answer() -> None:
    assert "gives the answer away" not in JUDGE_PROMPT
    assert "answer away" not in JUDGE_PROMPT
    assert "asks more than one thing" in JUDGE_PROMPT
    assert "asks for more or less than those points" in JUDGE_PROMPT
    assert JUDGE_PROMPT.isascii()


def test_the_scorer_schema_is_the_measured_one() -> None:
    both = {"input": ScoreInput.model_json_schema(), "result": ScoreResult.model_json_schema()}
    text = json.dumps(both, sort_keys=True)
    assert hashlib.sha256(text.encode()).hexdigest() == SCORER_SCHEMA_SHA


def test_the_scorer_prompt_is_the_draft() -> None:
    assert hashlib.sha256((SCORER_PROMPT + "\n").encode()).hexdigest() == SCORER_PROMPT_SHA
