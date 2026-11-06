import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Callable

import httpx2
import pytest
from openai import APIError

from tests.fakes import FakeStream, FakeWriter, small
from tests.test_planner import ROUTE_TOOL, SCENE_ONE, commit_args, routed, tool_call
from tests.test_reasoning import (
    DONE,
    USAGE_FRAME,
    _delta_frame,
    _FailingBody,
    _parked_client,
    _ParkedBody,
    _raw_client,
    _settings,
    _tool_delta,
)
from tests.test_session import LESSON
from tutor.lesson import Figure, LessonPlan, Scene, ScriptChunk, Step
from tutor.planner import named_paths
from tutor.prompt import FACTS_LINE, Told
from tutor.reasoning import ReasoningClient, ToolFailure, TurnChunk
from tutor.script import (
    DONE_HEADING,
    SCRIPT_PROMPT,
    SCRIPT_TOOL,
    SCRIPT_TOOLS,
    STRETCH_WORDS,
    chunk_order,
    screen_phrase,
    script_fault,
    script_prompt,
    write_script,
)

STARTING = "I know policy gradients"
EXAMPLE = small().example
GOOD = [
    {
        "step": 1,
        "question": False,
        "text": "Here are the old and the new policy over three actions.",
    },
    {"step": 2, "question": True, "text": "Pick one action. What is the ratio where they agree?"},
    {"step": 2, "question": False, "text": "Where the two agree, the ratio is exactly one."},
    {"step": 3, "question": False, "text": "Across all three actions the ratio moves around one."},
]
UNASKED = [GOOD[0], GOOD[2], GOOD[3]]
OUT_OF_ORDER = (
    "the chunks run step 1, step 2, step 3; they must run step 1, question 2, step 2, step 3"
)
SETTINGS = {"model": "glm-5.3", "effort": "low", "max_tokens": 4000}
TAUGHT = LessonPlan(
    profile="Knows policy gradients; new to clipping.",
    scenes=[
        Scene(
            id="taught",
            title="The ratio",
            show="The probability ratio between the new and the old policy",
            steps=[
                Step(
                    teach="The ratio compares how likely the new policy makes an action.",
                    show="The old and the new policy over three actions",
                ),
                Step(
                    teach="Where the two policies agree, the ratio is exactly one.",
                    show="Their ratio at one action",
                    ask="What is the ratio where they agree?",
                ),
                Step(
                    teach="A ratio far from one means the update moved the policy a lot.",
                    show="The ratio across all three actions",
                ),
            ],
        )
    ],
)
OWNER_RULE = (
    "IT EXPLAINS THE TOPIC, AND THE ANIMATION GOES WITH IT. It doesnt explain the animation, "
    "the animation explains the topic."
)


def call(arguments: object, name: str = SCRIPT_TOOL) -> TurnChunk:
    text = arguments if isinstance(arguments, str) else json.dumps({"chunks": arguments})
    return TurnChunk(kind="tool_call", text=text, tool_call_id="call-s", tool_name=name)


def chunks(rows: list[dict[str, object]]) -> list[ScriptChunk]:
    return [ScriptChunk.model_validate(row) for row in rows]


def edited(index: int, text: str) -> list[ScriptChunk]:
    rows = [dict(row) for row in GOOD]
    rows[index]["text"] = text
    return chunks(rows)


async def write(
    writer: FakeWriter | ReasoningClient, timeout_s: float = 30.0
) -> list[ScriptChunk] | str:
    return await write_script(
        writer,
        "PPO",
        STARTING,
        EXAMPLE,
        LESSON,
        1,
        told=Told(),
        answers=[],
        **SETTINGS,
        timeout_s=timeout_s,
    )


def rejections(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in caplog.messages if m.startswith("script.rejected")]


def test_the_prompt_and_tool_are_the_prototypes() -> None:
    assert (
        hashlib.sha256(SCRIPT_PROMPT.encode()).hexdigest()
        == "58ca7ca7a34ce02495c6999b438959de911285e0073f3667b304a60489ba0ca0"
    )
    tools = json.dumps(SCRIPT_TOOLS, sort_keys=True, separators=(",", ":")).encode()
    assert (
        hashlib.sha256(tools).hexdigest()
        == "f48809440e49f396ab1ff0ab39de4939a3dc20de7e8600bfe8c664b62ff2d025"
    )


def test_the_prompt_carries_the_owner_rule_verbatim() -> None:
    assert OWNER_RULE in SCRIPT_PROMPT.splitlines()
    assert "say what that step's picture shows" not in SCRIPT_PROMPT
    assert "Narrate exactly that step" not in SCRIPT_PROMPT


def test_the_writer_input_carries_teach_before_the_drawing() -> None:
    text = script_prompt(
        "PPO", STARTING, EXAMPLE, TAUGHT, 1, None, told=Told(), answers=[]
    ).user_text
    assert text.split("Its steps:\n", 1)[1] == (
        "1. Teach: The ratio compares how likely the new policy makes an action.\n"
        "   Drawn meanwhile: The old and the new policy over three actions\n"
        "2. Teach: Where the two policies agree, the ratio is exactly one.\n"
        "   Drawn meanwhile: Their ratio at one action\n"
        "   Step 2 asks first: What is the ratio where they agree?\n"
        "   Step 2's teach line and drawing are the answer: no chunk before the question may "
        "give them.\n"
        "3. Teach: A ratio far from one means the update moved the policy a lot.\n"
        "   Drawn meanwhile: The ratio across all three actions\n"
        "Write the chunks in this order: step 1, question 2, step 2, step 3."
    )


def test_the_writer_input_lists_the_figures() -> None:
    figures = [Figure(quantity="demand", at="at four dollars", value=80, unit="cups")]
    text = script_prompt(
        "PPO", STARTING, EXAMPLE, LESSON, 1, None, told=Told(figures=figures), answers=[]
    ).user_text
    lines = text.splitlines()
    assert lines.count("The lesson's figures, one per quantity:") == 1
    assert lines[lines.index("The lesson's figures, one per quantity:") + 1] == (
        "- demand at four dollars: 80 cups"
    )
    flat = " ".join(SCRIPT_PROMPT.split())
    assert "An amount you state is one of these" in flat
    assert "you never state one a pending question asks for" in flat
    bare = script_prompt("PPO", STARTING, EXAMPLE, LESSON, 1, None, told=Told(), answers=[])
    assert "figures" not in bare.user_text


def test_the_writer_input_is_the_prototypes() -> None:
    prompt = script_prompt("PPO", STARTING, EXAMPLE, LESSON, 1, None, told=Told(), answers=[])
    assert prompt.system == SCRIPT_PROMPT
    assert prompt.user_text == (
        "Subject: PPO\n"
        "Starting from: I know policy gradients\n"
        f"The running example: {EXAMPLE}\n"
        "Already told this lesson: nothing yet.\n"
        "What the learner has said: nothing yet.\n"
        "Previous scene: none; this scene opens the lesson\n"
        "This scene: The ratio\n"
        "As a whole it shows: The probability ratio between the new and the old policy\n"
        "Its steps:\n"
        "1. The old and the new policy over three actions\n"
        "2. Their ratio at one action\n"
        "   Step 2 asks first: What is the ratio where they agree?\n"
        "   Step 2's picture, above, is the answer: no chunk before the question may give it.\n"
        "3. The ratio across all three actions\n"
        "Write the chunks in this order: step 1, question 2, step 2, step 3."
    )
    second = script_prompt(
        "PPO", STARTING, EXAMPLE, LESSON, 2, None, told=Told(), answers=[]
    ).user_text.splitlines()
    assert second[5] == "Previous scene: The ratio"
    assert second[6] == "This scene: The clip"
    assert second[-1] == "Write the chunks in this order: step 1, step 2, step 3."
    bare = script_prompt(
        "PPO", "", EXAMPLE, LESSON, 1, None, told=Told(), answers=[]
    ).user_text.splitlines()
    assert bare[:5] == [
        "Subject: PPO",
        f"The running example: {EXAMPLE}",
        "Already told this lesson: nothing yet.",
        "What the learner has said: nothing yet.",
        "Previous scene: none; this scene opens the lesson",
    ]
    assert not any(line.startswith("Starting from") for line in bare)


def test_chunks_out_of_order_are_refused_with_the_prototypes_reason() -> None:
    scene = LESSON.scenes[0]
    assert chunk_order(scene) == [(1, False), (2, True), (2, False), (3, False)]
    assert script_fault(scene, chunks(GOOD)) is None
    assert script_fault(scene, chunks(UNASKED)) == OUT_OF_ORDER
    assert script_fault(scene, []) == (
        "the chunks run empty; they must run step 1, question 2, step 2, step 3"
    )
    swapped = chunks([GOOD[0], GOOD[2], GOOD[1], GOOD[3]])
    assert script_fault(scene, swapped) == (
        "the chunks run step 1, step 2, question 2, step 3; "
        "they must run step 1, question 2, step 2, step 3"
    )


def test_each_text_rule_refuses() -> None:
    scene = LESSON.scenes[0]
    cases = [
        (edited(0, "   "), "the chunk for step 1 is empty"),
        (
            edited(3, "The ratio moves \u2014 caf\u00e9 style."),
            "the chunk for step 3 has characters outside ASCII: '\\u2014', '\\xe9'",
        ),
        (edited(2, "The ratio <step 2> is one."), "the chunk for step 2 has an angle bracket"),
        (
            edited(0, "Here are the old and the new policy"),
            (
                "the chunk for step 1 does not end with a full stop, a question mark or an "
                "exclamation mark"
            ),
        ),
        (
            edited(1, "Pick one action and say the ratio where they agree."),
            "the question for step 2 does not end with a question mark",
        ),
    ]
    for script, reason in cases:
        assert script_fault(scene, script) == reason
    assert script_fault(scene, edited(3, "  Across all three it moves.  ")) is None


def test_screen_phrases_are_found() -> None:
    cases = [
        ("You can see the curve.", "you can see"),
        ("A box appears for the old policy.", "appears"),
        ("It is labeled old prob.", "labeled"),
        ("On the left a dot sits.", "on the left"),
        ("It reads best x is four.", "it reads"),
        ("We now see a line.", "we now see"),
        ("Here we have the axes.", "here we have"),
    ]
    assert [screen_phrase(text) for text, _ in cases] == [phrase for _, phrase in cases]


def test_teaching_sentences_pass() -> None:
    for text in [
        "The ratio is one point five, so the new policy makes this action half again as likely.",
        "Gradient descent moves against the slope, because the slope points uphill.",
        (
            "If the advantage is negative, clipping stops the update from pushing the action "
            "too far down."
        ),
        "So where do you think the minimum sits?",
    ]:
        assert screen_phrase(text) is None


def test_a_screen_describing_chunk_is_refused() -> None:
    scene = LESSON.scenes[0]
    assert script_fault(scene, edited(0, "A box appears for the old policy.")) == (
        "the chunk for step 1 describes the screen ('appears'); teach the idea and never say "
        "what is drawn"
    )
    assert script_fault(scene, edited(1, "What do you see?")) == (
        "the question for step 2 describes the screen ('you see'); teach the idea and never say "
        "what is drawn"
    )


async def test_a_screen_refusal_retries_with_its_reason(caplog: pytest.LogCaptureFixture) -> None:
    rows = [dict(row) for row in GOOD]
    rows[0]["text"] = "A box appears for the old policy."
    writer = FakeWriter([FakeStream([call(rows)]), FakeStream([call(GOOD)])])
    with caplog.at_level(logging.INFO, logger="tutor.script"):
        assert await write(writer) == chunks(GOOD)
    assert rejections(caplog) == ["script.rejected scene_id=ratio attempt=1 reason=screen"]
    assert writer.prompts[1].user_text.endswith(
        "Your previous call was rejected: the chunk for step 1 describes the screen ('appears'); "
        "teach the idea and never say what is drawn. Call write_script again with the whole scene."
    )


async def test_two_screen_drafts_fail_the_script(caplog: pytest.LogCaptureFixture) -> None:
    first = [dict(row) for row in GOOD]
    first[0]["text"] = "A box appears for the old policy."
    second = [dict(row) for row in GOOD]
    second[1]["text"] = "What do you see?"
    writer = FakeWriter([FakeStream([call(first)]), FakeStream([call(second)])])
    with caplog.at_level(logging.INFO, logger="tutor.script"):
        result = await write(writer)
    assert result == (
        "script: error: the question for step 2 describes the screen ('you see'); teach the idea "
        "and never say what is drawn"
    )
    assert rejections(caplog) == [
        "script.rejected scene_id=ratio attempt=1 reason=screen",
        "script.rejected scene_id=ratio attempt=2 reason=screen",
    ]


async def test_the_retry_carries_the_rejection_line(caplog: pytest.LogCaptureFixture) -> None:
    valid = FakeStream(
        [
            TurnChunk(kind="spoken", text="Here is the script."),
            call(GOOD),
            call(UNASKED),
        ]
    )
    writer = FakeWriter([FakeStream([call(UNASKED)]), valid])
    with caplog.at_level(logging.INFO, logger="tutor.script"):
        result = await write(writer)
    assert result == chunks(GOOD)
    first, second = writer.prompts
    assert first == script_prompt(
        "PPO", STARTING, EXAMPLE, LESSON, 1, None, told=Told(), answers=[]
    )
    assert second.system == SCRIPT_PROMPT
    assert second.user_text == first.user_text + (
        f"\n\nYour previous call was rejected: {OUT_OF_ORDER}. "
        "Call write_script again with the whole scene."
    )
    expected = {
        "tools": SCRIPT_TOOLS,
        "effort": "low",
        "max_tokens": 4000,
        "tool_choice": "auto",
        "model": "glm-5.3",
    }
    assert writer.calls == [expected, expected]
    assert rejections(caplog) == ["script.rejected scene_id=ratio attempt=1 reason=order"]
    (written,) = [m for m in caplog.messages if m.startswith("script.written")]
    assert re.fullmatch(r"script\.written scene_id=ratio attempt=2 ms=\d+ chunks=4", written)
    logged = " ".join(caplog.messages)
    assert not any(row["text"] in logged for row in GOOD)
    assert "Subject" not in logged and SCRIPT_TOOL not in logged

    caplog.clear()
    unended = [dict(row) for row in GOOD]
    unended[0]["text"] = "Here are the old and the new policy"
    writer = FakeWriter([FakeStream([call(unended)]), FakeStream([call(GOOD)])])
    with caplog.at_level(logging.INFO, logger="tutor.script"):
        assert await write(writer) == chunks(GOOD)
    assert rejections(caplog) == ["script.rejected scene_id=ratio attempt=1 reason=text"]
    assert writer.prompts[1].user_text.endswith(
        "Your previous call was rejected: the chunk for step 1 does not end with a full stop, "
        "a question mark or an exclamation mark. Call write_script again with the whole scene."
    )


async def test_each_script_attempt_logs_its_start(caplog: pytest.LogCaptureFixture) -> None:
    writer = FakeWriter([FakeStream([call(UNASKED)]), FakeStream([call(GOOD)])])
    with caplog.at_level(logging.INFO, logger="tutor.script"):
        assert await write(writer) == chunks(GOOD)
    started, rejected, restarted, written = [m for m in caplog.messages if m.startswith("script.")]
    assert started == "script.started scene_id=ratio attempt=1"
    assert rejected == "script.rejected scene_id=ratio attempt=1 reason=order"
    assert restarted == "script.started scene_id=ratio attempt=2"
    assert re.fullmatch(r"script\.written scene_id=ratio attempt=2 ms=\d+ chunks=4", written)


async def test_a_script_naming_a_path_is_refused(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = asyncio.to_thread
    threaded: list[tuple[object, tuple[object, ...]]] = []

    async def recording(func: object, /, *args: object, **kwargs: object) -> object:
        threaded.append((func, args))
        return await real(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", recording)
    rows = [dict(row) for row in GOOD]
    rows[3]["text"] = "The ratio is computed in tutor/session.py across all three actions."
    writer = FakeWriter([FakeStream([call(rows)]), FakeStream([call(rows)])])
    with caplog.at_level(logging.INFO, logger="tutor.script"):
        result = await write(writer)
    assert result == "script: error: the script names a source position"
    assert writer.prompts[1].user_text.endswith(
        "Your previous call was rejected: the script names a source position. "
        "Call write_script again with the whole scene."
    )
    assert threaded == [(named_paths, ([row["text"] for row in rows],))] * 2
    assert rejections(caplog) == [
        "script.rejected scene_id=ratio attempt=1 reason=position",
        "script.rejected scene_id=ratio attempt=2 reason=position",
    ]
    assert "tutor/session.py" not in " ".join(caplog.messages)


async def test_a_client_error_or_timeout_is_a_failed_attempt(
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = APIError("upstream", httpx2.Request("POST", "https://reasoning.invalid"), body=None)
    failed = FakeStream([], raises=error)
    outlasts = FakeStream([TurnChunk(kind="spoken", text="Hm.")], hold=asyncio.Event())
    writer = FakeWriter([failed, outlasts])
    with caplog.at_level(logging.INFO, logger="tutor.script"):
        result = await write(writer, timeout_s=0.01)
    assert result == "script: error: timed out after 0.01 s"
    assert writer.prompts[1].user_text.endswith(
        "Your previous call was rejected: the call failed: APIError. "
        "Call write_script again with the whole scene."
    )
    assert rejections(caplog) == [
        "script.rejected scene_id=ratio attempt=1 reason=call",
        "script.rejected scene_id=ratio attempt=2 reason=timeout",
    ]
    assert (failed.cancels, outlasts.cancels) == (1, 1)

    caplog.clear()
    inner = [FakeStream([], raises=TimeoutError()), FakeStream([], raises=httpx2.ReadError("x"))]
    with caplog.at_level(logging.INFO, logger="tutor.script"):
        result = await write(FakeWriter(inner))
    assert result == "script: error: the call failed: ReadError"
    assert [stream.cancels for stream in inner] == [1, 1]
    assert rejections(caplog) == [
        "script.rejected scene_id=ratio attempt=1 reason=call",
        "script.rejected scene_id=ratio attempt=2 reason=call",
    ]

    broken = FakeStream([], raises=RuntimeError("client closed"))
    with pytest.raises(RuntimeError, match="client closed"):
        await write(FakeWriter([broken]))

    held = FakeStream([], hold=asyncio.Event())
    task = asyncio.create_task(write(FakeWriter([held])))
    await held.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def script_calls(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in caplog.messages if m.startswith("script.call ")]


async def written_over_http(
    http_client: httpx2.AsyncClient, caplog: pytest.LogCaptureFixture, timeout_s: float = 30.0
) -> list[ScriptChunk] | str:
    caplog.set_level(logging.INFO, logger="tutor.script")
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    client = ReasoningClient(_settings(), http_client=http_client)
    result = await write(client, timeout_s=timeout_s)
    await client.aclose()
    return result


async def test_an_attempt_with_no_call_and_no_usage_logs_that_it_ran_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cut = _delta_frame({}, "stop") + DONE

    result = await written_over_http(_raw_client(cut, []), caplog)

    assert result == "script: error: no tool call"
    assert rejections(caplog) == [
        "script.rejected scene_id=ratio attempt=1 reason=no_tool_call",
        "script.rejected scene_id=ratio attempt=2 reason=no_tool_call",
    ]
    lines = script_calls(caplog)
    assert len(lines) == 2
    for line in lines:
        assert re.fullmatch(
            r"script\.call name=ratio ms=\d+ finish=stop prompt_tokens=None "
            r"completion_tokens=None ran_out=True",
            line,
        )


async def test_an_attempt_with_a_call_and_usage_logs_its_tokens_and_has_not_run_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    arguments = json.dumps({"chunks": GOOD})
    body = (
        _delta_frame(_tool_delta(0, arguments, "call-s", SCRIPT_TOOL))
        + _delta_frame({}, "tool_calls")
        + USAGE_FRAME
        + DONE
    )

    assert await written_over_http(_raw_client(body, []), caplog) == chunks(GOOD)

    (line,) = script_calls(caplog)
    assert re.fullmatch(
        r"script\.call name=ratio ms=\d+ finish=tool_calls prompt_tokens=5 "
        r"completion_tokens=3 ran_out=False",
        line,
    )


async def test_a_timed_out_attempt_logs_the_line_and_has_not_run_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parked = _ParkedBody([_delta_frame({"content": "Hm."})], asyncio.Event(), [])

    result = await written_over_http(_parked_client(parked, []), caplog, timeout_s=0.01)

    assert result == "script: error: timed out after 0.01 s"
    assert rejections(caplog)[-1] == "script.rejected scene_id=ratio attempt=2 reason=timeout"
    lines = script_calls(caplog)
    assert len(lines) == 2
    for line in lines:
        assert re.fullmatch(
            r"script\.call name=ratio ms=\d+ finish=None prompt_tokens=None "
            r"completion_tokens=None ran_out=False",
            line,
        )


@pytest.mark.parametrize(
    ("answer", "named"),
    [
        (
            lambda: httpx2.Response(400, json={"error": {"message": "refused"}}),
            "BadRequestError",
        ),
        (
            lambda: httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, stream=_FailingBody()
            ),
            "ReadError",
        ),
    ],
    ids=["refused_request", "dropped_stream"],
)
async def test_a_failed_call_logs_the_line_and_has_not_run_out(
    answer: Callable[[], httpx2.Response], named: str, caplog: pytest.LogCaptureFixture
) -> None:
    transport = httpx2.MockTransport(lambda _: answer())

    result = await written_over_http(httpx2.AsyncClient(transport=transport), caplog)

    assert result == f"script: error: the call failed: {named}"
    assert rejections(caplog)[-1] == "script.rejected scene_id=ratio attempt=2 reason=call"
    lines = script_calls(caplog)
    assert len(lines) == 2
    for line in lines:
        assert re.fullmatch(
            r"script\.call name=ratio ms=\d+ finish=None prompt_tokens=None "
            r"completion_tokens=None ran_out=False",
            line,
        )


async def test_truncation_and_bad_arguments_refuse(caplog: pytest.LogCaptureFixture) -> None:
    cut = [FakeStream([call(GOOD)], finish_reason="length") for _ in range(2)]
    with caplog.at_level(logging.INFO, logger="tutor.script"):
        assert await write(FakeWriter(cut)) == "script: error: truncated at 4000 tokens"
    assert rejections(caplog)[-1] == "script.rejected scene_id=ratio attempt=2 reason=truncated"

    caplog.clear()
    missing = call([{"step": 1, "question": False}])
    zero = call([{"step": 0, "question": False, "text": ""}])
    writer = FakeWriter([FakeStream([missing]), FakeStream([zero])])
    with caplog.at_level(logging.INFO, logger="tutor.script"):
        result = await write(writer)
    assert writer.prompts[1].user_text.endswith(
        "Your previous call was rejected: the arguments do not fit write_script: chunks.0.text: "
        "Field required. Call write_script again with the whole scene."
    )
    assert result == (
        "script: error: the arguments do not fit write_script: chunks.0.step: Input should be "
        "greater than or equal to 1; chunks.0.text: String should have at least 1 character"
    )
    assert rejections(caplog) == [
        "script.rejected scene_id=ratio attempt=1 reason=arguments",
        "script.rejected scene_id=ratio attempt=2 reason=arguments",
    ]
    writer = FakeWriter([FakeStream([call("not json")]), FakeStream([call(GOOD)])])
    assert await write(writer) == chunks(GOOD)
    assert "rejected: the arguments do not fit write_script: body: Invalid JSON" in (
        writer.prompts[1].user_text
    )

    caplog.clear()
    stray = [
        FakeStream([TurnChunk(kind="spoken", text="No call.")]),
        FakeStream([call(GOOD, name="write_plan")]),
    ]
    with caplog.at_level(logging.INFO, logger="tutor.script"):
        assert await write(FakeWriter(stray)) == "script: error: unexpected tool write_plan"
    assert rejections(caplog) == [
        "script.rejected scene_id=ratio attempt=1 reason=no_tool_call",
        "script.rejected scene_id=ratio attempt=2 reason=unexpected_tool",
    ]


def asking(*steps: int) -> Scene:
    return Scene(
        id="stretch",
        title="The ratio",
        show="The probability ratio between the new and the old policy",
        steps=[
            Step(
                teach="The ratio compares the new policy with the old one.",
                show="One more bar",
                ask="What happens next?" if n in steps else "",
            )
            for n in range(1, 5)
        ],
    )


def spoken(scene: Scene, words: dict[int, int]) -> list[ScriptChunk]:
    rows: list[ScriptChunk] = []
    for step, question in chunk_order(scene):
        if question:
            rows.append(ScriptChunk(step=step, question=True, text=" ".join(["why"] * 10) + "?"))
        else:
            text = " ".join(["ratio"] * words.get(step, 10)) + "."
            rows.append(ScriptChunk(step=step, question=False, text=text))
    return rows


def stretch(n: int, a: str, b: str, m: int) -> str:
    return (
        f"the script runs {n} words without a question from {a} to {b}; "
        f"keep this stretch under {m} words"
    )


def test_a_long_stretch_is_refused() -> None:
    scene = asking(2, 4)

    assert STRETCH_WORDS == 300
    assert script_fault(scene, spoken(scene, {2: 150, 3: 151})) == (
        stretch(301, "question 2", "question 4", 300)
    )
    assert script_fault(scene, spoken(scene, {2: 150, 3: 150})) is None
    assert script_fault(scene, spoken(scene, {4: 151})) == (
        stretch(151, "question 4", "the scene's end", 150)
    )
    assert script_fault(scene, spoken(scene, {4: 150})) is None


def test_a_long_opening_is_refused() -> None:
    scene = asking(3, 4)

    assert script_fault(scene, spoken(scene, {1: 75, 2: 76})) == (
        stretch(151, "the scene's start", "question 3", 150)
    )
    assert script_fault(scene, spoken(scene, {1: 75, 2: 75})) is None


def test_a_script_without_a_question_is_one_stretch() -> None:
    scene = asking()

    assert script_fault(scene, spoken(scene, {1: 271})) == (
        stretch(301, "the scene's start", "the scene's end", 300)
    )
    assert script_fault(scene, spoken(scene, {1: 270})) is None


async def test_stand_ins_refuse_route_and_script_text() -> None:
    steps = list(SCENE_ONE.steps)
    steps[1] = steps[1].model_copy(update={"teach": "Start from the first thing the ratio does."})
    stood = SCENE_ONE.model_copy(update={"steps": steps})

    refused, _ = await routed(tool_call(ROUTE_TOOL, commit_args(scene_one=stood)))
    fault = script_fault(LESSON.scenes[0], edited(0, "Answer in two words what the ratio is."))

    assert isinstance(refused, ToolFailure) and refused.code == "refused"
    assert "'the first thing'" in refused.detail
    assert fault is not None and "'answer in two'" in fault
    assert "never a made-up name for a told number" in fault and "by what it is" not in fault


def test_the_script_prompt_carries_the_facts_line() -> None:
    assert SCRIPT_PROMPT.count(FACTS_LINE) == 1


def test_the_script_reads_the_told_list() -> None:
    told = script_prompt(
        "PPO",
        STARTING,
        EXAMPLE,
        LESSON,
        1,
        None,
        told=Told(sentences=["Maya orders lunch."]),
        answers=[],
    )
    fresh = script_prompt("PPO", STARTING, EXAMPLE, LESSON, 1, None, told=Told(), answers=[])

    lines = told.user_text.splitlines()
    assert "Already told this lesson:" in lines and "- Maya orders lunch." in lines
    assert "Already told this lesson: nothing yet." in fresh.user_text.splitlines()
    assert "with its own people, things and numbers" not in " ".join(SCRIPT_PROMPT.split())


def test_a_script_question_says_a_told_number_only_when_needed() -> None:
    flat = " ".join(SCRIPT_PROMPT.split())

    assert "close to the ask line, saying a number already told only when the question" in flat
    assert "never a made-up name for it" in flat and "by what it is" not in flat


def test_the_script_input_lists_the_learner() -> None:
    heard = script_prompt(
        "PPO",
        STARTING,
        EXAMPLE,
        LESSON,
        1,
        None,
        told=Told(),
        answers=["the server keeps the menu", "I dont know"],
    )
    fresh = script_prompt("PPO", STARTING, EXAMPLE, LESSON, 1, None, told=Told(), answers=[])

    lines = heard.user_text.splitlines()
    start = lines.index("What the learner has said, oldest first:")
    assert lines[start + 1 : start + 3] == ["- the server keeps the menu", "- I dont know"]
    assert "What the learner has said: nothing yet." in fresh.user_text.splitlines()


def test_the_script_prompt_builds_on_the_learner() -> None:
    flat = " ".join(SCRIPT_PROMPT.split())
    assert "without saying them back" in flat
    assert "already made" in flat


def test_a_script_never_opens_on_the_learner() -> None:
    flat = " ".join(SCRIPT_PROMPT.split())

    assert "plays later than it was written" in flat
    assert "never tells the learner they were right" in flat
    assert "never echoes their words" in flat
    assert "opens straight on the step's idea" in flat


def test_a_script_never_puts_a_spent_idea_again() -> None:
    done = ["The ratio: What does the ratio compare?"]
    lines = script_prompt(
        "PPO", STARTING, EXAMPLE, LESSON, 1, None, told=Told(), answers=[], done=done
    ).user_text.splitlines()
    fresh = script_prompt("PPO", STARTING, EXAMPLE, LESSON, 1, None, told=Told(), answers=[])
    flat = " ".join(SCRIPT_PROMPT.split())

    start = lines.index(DONE_HEADING)
    assert lines[start + 1] == "- The ratio: What does the ratio compare?"
    assert start < lines.index("This scene: The ratio")
    assert DONE_HEADING not in fresh.user_text
    assert "never puts a listed question again, in any words" in flat
    assert "use that idea for the next small step" in flat
