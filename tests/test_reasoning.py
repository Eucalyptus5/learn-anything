import asyncio
import http.client
import io
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace

import httpx2
import pytest
from openai import APIError
from openai.types.chat import ChatCompletionChunk

from tests.fakes import FakeStream, FakeWriter
from tutor.config import Settings
from tutor.cost import EMBER, TurnUsage
from tutor.prompt import TurnPrompt
from tutor.reasoning import (
    ReasoningClient,
    ToolCallAccumulator,
    ToolFailure,
    TurnChunk,
    TurnStream,
    absent_empties,
    call_strict,
    call_tool,
    parse_chunk,
    response_format,
    strict_schema,
)
from tutor.subject_map import CatchUp, MapVerdict

HANG_GUARD_S = 20.0


def _chunk(**delta_fields: object) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(index=0, delta=SimpleNamespace(**delta_fields))]
    )


def _fragment(index: int, **fields: object) -> SimpleNamespace:
    return SimpleNamespace(index=index, **fields)


def test_reasoning_delta_becomes_reasoning_chunk() -> None:
    chunk = parse_chunk(_chunk(reasoning_content="the pool is bounded"), ToolCallAccumulator())
    assert chunk is not None
    assert chunk.kind == "reasoning"
    assert chunk.text == "the pool is bounded"

    typed = ChatCompletionChunk.model_validate(
        {
            "id": "chunk-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {"index": 0, "delta": {"reasoning_content": "the pool is bounded"}},
            ],
        }
    )
    from_sdk = parse_chunk(typed, ToolCallAccumulator())
    assert from_sdk is not None
    assert from_sdk.kind == "reasoning"
    assert from_sdk.text == "the pool is bounded"


def test_content_delta_becomes_spoken_chunk() -> None:
    chunk = parse_chunk(_chunk(content="the connection pool"), ToolCallAccumulator())
    assert chunk is not None
    assert chunk.kind == "spoken"
    assert chunk.text == "the connection pool"
    assert chunk.tool_call_id is None
    assert chunk.tool_name is None


def test_reasoning_alias_field_accepted() -> None:
    chunk = parse_chunk(_chunk(reasoning="weighing two call sites"), ToolCallAccumulator())
    assert chunk is not None
    assert chunk.kind == "reasoning"
    assert chunk.text == "weighing two call sites"


def test_usage_only_chunk_yields_no_text() -> None:
    usage = SimpleNamespace(prompt_tokens=210, completion_tokens=64, total_tokens=274)
    chunk = SimpleNamespace(choices=[], usage=usage)
    assert parse_chunk(chunk, ToolCallAccumulator()) is None


def test_empty_choices_list_is_skipped() -> None:
    assert parse_chunk(SimpleNamespace(choices=[]), ToolCallAccumulator()) is None
    assert parse_chunk(SimpleNamespace(), ToolCallAccumulator()) is None
    assert parse_chunk(SimpleNamespace(choices=None), ToolCallAccumulator()) is None
    assert parse_chunk(SimpleNamespace(choices=[SimpleNamespace()]), ToolCallAccumulator()) is None


def test_null_content_is_skipped() -> None:
    assert parse_chunk(_chunk(content=None), ToolCallAccumulator()) is None
    assert parse_chunk(_chunk(content=""), ToolCallAccumulator()) is None
    assert parse_chunk(_chunk(), ToolCallAccumulator()) is None


def test_tool_call_fragments_accumulate_by_index() -> None:
    accumulator = ToolCallAccumulator()

    opening = _chunk(
        tool_calls=[
            _fragment(
                0,
                id="call_a",
                function=SimpleNamespace(name="search_code", arguments='{"pat'),
            )
        ]
    )
    assert parse_chunk(opening, accumulator) is None
    assert accumulator.ready() == []

    middle = _chunk(tool_calls=[_fragment(0, function=SimpleNamespace(arguments='tern": "acq'))])
    assert parse_chunk(middle, accumulator) is None
    assert accumulator.ready() == []

    closing = _chunk(tool_calls=[_fragment(0, function=SimpleNamespace(arguments='uire"}'))])
    assert parse_chunk(closing, accumulator) is None

    emitted = accumulator.ready()
    assert len(emitted) == 1
    assert emitted[0].kind == "tool_call"
    assert emitted[0].tool_call_id == "call_a"
    assert emitted[0].tool_name == "search_code"
    assert emitted[0].text == '{"pattern": "acquire"}'

    assert accumulator.ready() == []


def test_two_indices_yield_two_chunks() -> None:
    accumulator = ToolCallAccumulator()

    fragments = [
        _fragment(0, id="call_a", function=SimpleNamespace(name="search_code", arguments='{"pat')),
        _fragment(1, id="call_b", function=SimpleNamespace(name="read_file", arguments='{"pa')),
        _fragment(0, function=SimpleNamespace(arguments='tern": "acq')),
        _fragment(1, function=SimpleNamespace(arguments='th": "tutor/tts')),
        _fragment(0, function=SimpleNamespace(arguments='uire"}')),
    ]
    for fragment in fragments:
        assert parse_chunk(_chunk(tool_calls=[fragment]), accumulator) is None

    tail = _fragment(1, function=SimpleNamespace(arguments='.py"}'))
    assert parse_chunk(_chunk(tool_calls=[tail]), accumulator) is None

    emitted = accumulator.ready()
    assert len(emitted) == 2
    assert [chunk.kind for chunk in emitted] == ["tool_call", "tool_call"]
    assert [chunk.tool_call_id for chunk in emitted] == ["call_a", "call_b"]
    assert [chunk.tool_name for chunk in emitted] == ["search_code", "read_file"]
    assert emitted[0].text == '{"pattern": "acquire"}'
    assert emitted[1].text == '{"path": "tutor/tts.py"}'
    assert accumulator.ready() == []


FAKE_BASE = "https://reasoning.invalid/v1"
FAKE_KEY = "sk-test-not-a-real-key"

PROMPT = TurnPrompt(
    system="you are the tutor", history=[], tool_context=[], user_text="walk me through it"
)


def _settings(**overrides: object) -> Settings:
    fields: dict[str, object] = {"reasoning_api_base": FAKE_BASE, "reasoning_api_key": FAKE_KEY}
    return Settings(_env_file=None, **{**fields, **overrides})


def _frame(payload: dict[str, object]) -> str:
    return "data: " + json.dumps(payload) + "\n\n"


def _delta_frame(delta: dict[str, object], finish_reason: str | None = None) -> str:
    return _frame(
        {
            "id": "c",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
    )


def _tool_delta(
    index: int, arguments: str, call_id: str | None = None, name: str | None = None
) -> dict[str, object]:
    function: dict[str, str] = {"arguments": arguments}
    if name is not None:
        function["name"] = name
    call: dict[str, object] = {"index": index, "function": function}
    if call_id is not None:
        call["id"] = call_id
        call["type"] = "function"
    return {"tool_calls": [call]}


USAGE_FRAME = _frame(
    {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }
)
DONE = "data: [DONE]\n\n"


def _sse_body(deltas: list[dict[str, object]], finish_reason: str | None = None) -> str:
    frames = [_delta_frame(delta) for delta in deltas]
    if finish_reason is not None:
        frames.append(_delta_frame({}, finish_reason))
    return "".join(frames) + USAGE_FRAME + DONE


def _handler(
    body: str, bodies: list[dict[str, object]]
) -> Callable[[httpx2.Request], httpx2.Response]:
    def handle(request: httpx2.Request) -> httpx2.Response:
        assert request.headers["authorization"] == f"Bearer {FAKE_KEY}"
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    return handle


def _raw_client(body: str, bodies: list[dict[str, object]]) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(_handler(body, bodies)))


def _mock_client(
    deltas: list[dict[str, object]], bodies: list[dict[str, object]]
) -> httpx2.AsyncClient:
    return _raw_client(_sse_body(deltas), bodies)


TWO_THEN_THREE: list[dict[str, object]] = [
    {"reasoning_content": "the pool is bounded"},
    {"reasoning_content": " by max_size"},
    {"content": "the connection pool"},
    {"content": " holds at most"},
    {"content": " sixteen sockets"},
]


async def test_reasoning_chunks_precede_spoken_chunks() -> None:
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_mock_client(TWO_THEN_THREE, bodies))

    chunks = [chunk async for chunk in client.start_turn(PROMPT)]
    await client.aclose()

    assert [chunk.kind for chunk in chunks] == [
        "reasoning",
        "reasoning",
        "spoken",
        "spoken",
        "spoken",
    ]
    assert [chunk.text for chunk in chunks] == [
        "the pool is bounded",
        " by max_size",
        "the connection pool",
        " holds at most",
        " sixteen sockets",
    ]


async def test_spoke_flag_set_on_first_content() -> None:
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_mock_client(TWO_THEN_THREE, bodies))

    stream = client.start_turn(PROMPT)
    assert stream.spoke is False

    seen = 0
    async for chunk in stream:
        seen += 1
        if chunk.kind == "reasoning":
            assert stream.spoke is False
        else:
            assert stream.spoke is True

    await client.aclose()

    assert seen == 5
    assert stream.spoke is True


async def test_first_spoken_ms_recorded_once() -> None:
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_mock_client(TWO_THEN_THREE, bodies))

    stream = client.start_turn(PROMPT)
    assert stream.first_spoken_ms is None

    recorded: int | None = None
    async for chunk in stream:
        if chunk.kind == "reasoning":
            assert stream.first_spoken_ms is None
            continue
        if recorded is None:
            recorded = stream.first_spoken_ms
            assert isinstance(recorded, int)
            assert recorded >= 0
        assert stream.first_spoken_ms == recorded

    await client.aclose()

    assert stream.first_spoken_ms == recorded


async def test_first_chunk_ms_recorded() -> None:
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_mock_client(TWO_THEN_THREE, bodies))

    stream = client.start_turn(PROMPT)
    assert stream.first_chunk_ms is None

    chunks = []
    async for chunk in stream:
        chunks.append(chunk)
        assert isinstance(stream.first_chunk_ms, int)
        assert stream.first_chunk_ms >= 0
    assert len(chunks) == 5

    silent = ReasoningClient(_settings(), http_client=_mock_client([], bodies))
    quiet = silent.start_turn(PROMPT)
    assert [chunk async for chunk in quiet] == []

    await client.aclose()
    await silent.aclose()

    assert isinstance(quiet.first_chunk_ms, int)
    assert quiet.first_chunk_ms >= 0
    assert quiet.spoke is False
    assert quiet.first_spoken_ms is None


async def test_client_reuses_one_http_client() -> None:
    bodies: list[dict[str, object]] = []
    http = _mock_client(TWO_THEN_THREE, bodies)
    client = ReasoningClient(_settings(), http_client=http)

    first = [chunk async for chunk in client.start_turn(PROMPT)]
    second = [chunk async for chunk in client.start_turn(PROMPT)]

    assert len(first) == 5
    assert len(second) == 5
    assert len(bodies) == 2

    await client.aclose()
    assert http.is_closed is True


async def test_warm_makes_no_request() -> None:
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_mock_client(TWO_THEN_THREE, bodies))

    client.warm()
    await client.aclose()

    assert bodies == []


async def test_start_turn_arguments_override_settings() -> None:
    bodies: list[dict[str, object]] = []
    cfg = _settings(reasoning_effort="medium", reasoning_max_tokens=123)
    client = ReasoningClient(cfg, http_client=_mock_client(TWO_THEN_THREE, bodies))

    assert [chunk async for chunk in client.start_turn(PROMPT)]

    assert bodies[0]["model"] == "muse-spark-1.3-contributor"
    assert bodies[0]["reasoning_effort"] == "medium"
    assert bodies[0]["max_tokens"] == 123
    assert bodies[0]["stream"] is True
    assert bodies[0]["stream_options"] == {"include_usage": True}
    assert bodies[0]["messages"] == PROMPT.messages()
    assert "tools" not in bodies[0]

    tools = [
        {"type": "function", "function": {"name": "search_code", "parameters": {"type": "object"}}}
    ]
    assert [
        chunk
        async for chunk in client.start_turn(PROMPT, tools=tools, effort="high", max_tokens=77)
    ]

    await client.aclose()

    assert bodies[1]["reasoning_effort"] == "high"
    assert bodies[1]["max_tokens"] == 77
    assert bodies[1]["tools"] == tools


async def test_tool_choice_reaches_the_request() -> None:
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_mock_client(TWO_THEN_THREE, bodies))
    tools = [
        {"type": "function", "function": {"name": "push_app", "parameters": {"type": "object"}}}
    ]

    assert [chunk async for chunk in client.start_turn(PROMPT, tools=tools)]
    assert [chunk async for chunk in client.start_turn(PROMPT, tools=tools, tool_choice="required")]

    await client.aclose()

    assert "tool_choice" not in bodies[0]
    assert bodies[1]["tool_choice"] == "required"


async def test_the_model_keyword_replaces_the_settings_model() -> None:
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_mock_client(TWO_THEN_THREE, bodies))

    assert [chunk async for chunk in client.start_turn(PROMPT)]
    assert [chunk async for chunk in client.start_turn(PROMPT, model="draw-1")]

    await client.aclose()

    assert bodies[0]["model"] == "muse-spark-1.3-contributor"
    assert bodies[1]["model"] == "draw-1"


class _Talk:
    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": "you teach by asking"},
            {"role": "user", "content": "two pointers on a sorted list"},
        ]


async def test_start_turn_takes_any_conversation() -> None:
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_mock_client(TWO_THEN_THREE, bodies))
    talk = _Talk()

    assert [chunk async for chunk in client.start_turn(talk, effort="medium", model=EMBER)]
    await client.aclose()

    assert bodies[0]["messages"] == talk.messages()
    assert (bodies[0]["model"], bodies[0]["reasoning_effort"]) == (EMBER, "medium")


async def test_start_turn_can_turn_retries_off() -> None:
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if len(requests) < 3:
            return httpx2.Response(
                500, headers={"retry-after-ms": "1"}, json={"error": {"message": "upstream"}}
            )
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse_body(TWO_THEN_THREE)
        )

    client = ReasoningClient(
        _settings(), http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    )

    with pytest.raises(APIError):
        async for _ in client.start_turn(PROMPT, retries=0):
            pass
    assert len(requests) == 1

    assert len([chunk async for chunk in client.start_turn(PROMPT)]) == 5
    await client.aclose()

    assert len(requests) == 3


class _ParkedBody(httpx2.AsyncByteStream):
    def __init__(self, head: list[str], release: asyncio.Event, tail: list[str]) -> None:
        self._head = head
        self._release = release
        self._tail = tail
        self.parked = asyncio.Event()
        self.closes = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for frame in self._head:
            yield frame.encode()
        self.parked.set()
        await self._release.wait()
        for frame in self._tail:
            yield frame.encode()

    async def aclose(self) -> None:
        self.closes += 1


def _parked_client(body: _ParkedBody, bodies: list[dict[str, object]]) -> httpx2.AsyncClient:
    def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handle))


async def _collect(stream: TurnStream, got_first: asyncio.Event) -> list[TurnChunk]:
    seen: list[TurnChunk] = []
    async for chunk in stream:
        seen.append(chunk)
        got_first.set()
    return seen


FIRST = _delta_frame({"content": "the pool"})
SECOND = _delta_frame({"content": " is bounded"})


async def test_cancel_closes_the_response() -> None:
    release = asyncio.Event()
    body = _ParkedBody([FIRST], release, [SECOND])
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_parked_client(body, bodies))
    stream = client.start_turn(PROMPT)
    got_first = asyncio.Event()
    consumer = asyncio.create_task(_collect(stream, got_first))

    await got_first.wait()
    await stream.cancel()
    assert body.closes == 1

    release.set()
    chunks = await consumer
    await client.aclose()

    assert [chunk.text for chunk in chunks] == ["the pool"]
    assert stream.spoke is True


async def test_cancel_is_idempotent() -> None:
    release = asyncio.Event()
    body = _ParkedBody([FIRST], release, [])
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_parked_client(body, bodies))
    stream = client.start_turn(PROMPT)
    got_first = asyncio.Event()
    consumer = asyncio.create_task(_collect(stream, got_first))

    await got_first.wait()
    await stream.cancel()
    await stream.cancel()
    assert body.closes == 1

    release.set()
    assert [chunk.text for chunk in await consumer] == ["the pool"]
    await stream.cancel()
    assert body.closes == 1

    untouched = client.start_turn(PROMPT)
    await untouched.cancel()
    await untouched.cancel()
    assert len(bodies) == 1

    plain = ReasoningClient(_settings(), http_client=_mock_client(TWO_THEN_THREE, bodies))
    finished = plain.start_turn(PROMPT)
    assert len([chunk async for chunk in finished]) == 5
    await finished.cancel()

    await client.aclose()
    await plain.aclose()


async def test_cancelled_error_propagates_to_caller() -> None:
    release = asyncio.Event()
    body = _ParkedBody([FIRST], release, [SECOND])
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_parked_client(body, bodies))
    stream = client.start_turn(PROMPT)
    got_first = asyncio.Event()
    consumer = asyncio.create_task(_collect(stream, got_first))

    await got_first.wait()
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer
    await client.aclose()

    assert consumer.cancelled()
    assert body.closes == 1


async def test_cancel_before_first_chunk_is_clean() -> None:
    release = asyncio.Event()
    body = _ParkedBody([], release, [FIRST])
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_parked_client(body, bodies))
    stream = client.start_turn(PROMPT)
    consumer = asyncio.create_task(_collect(stream, asyncio.Event()))

    await body.parked.wait()
    await stream.cancel()
    assert body.closes == 1

    release.set()
    assert await consumer == []
    assert stream.spoke is False
    assert len(bodies) == 1
    await client.aclose()

    unsent: list[dict[str, object]] = []
    quiet = ReasoningClient(_settings(), http_client=_parked_client(body, unsent))
    fresh = quiet.start_turn(PROMPT)
    await fresh.cancel()
    assert [chunk async for chunk in fresh] == []
    assert unsent == []
    assert fresh.spoke is False
    await quiet.aclose()


async def test_cancel_stops_the_consumer() -> None:
    park = asyncio.Event()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        _, _, raw_headers = head.partition(b"\r\n")
        headers = http.client.parse_headers(io.BytesIO(raw_headers))
        await reader.readexactly(int(headers["content-length"]))
        frame = FIRST.encode()
        writer.write(
            b"HTTP/1.1 200 OK\r\n"
            b"content-type: text/event-stream\r\n"
            b"transfer-encoding: chunked\r\n"
            b"\r\n" + f"{len(frame):x}\r\n".encode() + frame + b"\r\n"
        )
        await writer.drain()
        await park.wait()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = ReasoningClient(_settings(reasoning_api_base=f"http://127.0.0.1:{port}/v1"))
    try:
        stream = client.start_turn(PROMPT)
        got_first = asyncio.Event()
        consumer = asyncio.create_task(_collect(stream, got_first))

        await got_first.wait()
        await stream.cancel()
        async with asyncio.timeout(HANG_GUARD_S):
            chunks = await consumer

        assert [chunk.text for chunk in chunks] == ["the pool"]
        assert stream.spoke is True
    finally:
        park.set()
        server.close()
        await server.wait_closed()
        await client.aclose()


REASONING_ONLY: list[dict[str, object]] = [
    {"reasoning_content": "the pool is bounded"},
    {"reasoning_content": " by max_size"},
]


async def test_reasoning_only_turn_leaves_spoke_false(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(
        _settings(), http_client=_raw_client(_sse_body(REASONING_ONLY, "stop"), bodies)
    )

    stream = client.start_turn(PROMPT)
    chunks = [chunk async for chunk in stream]
    await client.aclose()

    assert [chunk.kind for chunk in chunks] == ["reasoning", "reasoning"]
    assert [chunk.text for chunk in chunks] == ["the pool is bounded", " by max_size"]
    assert stream.spoke is False
    assert stream.first_spoken_ms is None
    assert stream.finish_reason == "stop"
    assert "silent_turn" in caplog.text
    assert "prompt_tokens=5" in caplog.text
    assert "completion_tokens=3" in caplog.text
    assert "the pool is bounded" not in caplog.text
    assert "max_size" not in caplog.text

    caplog.clear()
    spoken = ReasoningClient(_settings(), http_client=_mock_client(TWO_THEN_THREE, bodies))
    assert len([chunk async for chunk in spoken.start_turn(PROMPT)]) == 5
    await spoken.aclose()
    assert "silent_turn" not in caplog.text


async def test_truncated_stream_mid_reasoning_completes(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    bodies: list[dict[str, object]] = []
    cut = "".join(_delta_frame(delta) for delta in REASONING_ONLY)
    client = ReasoningClient(_settings(), http_client=_raw_client(cut, bodies))

    stream = client.start_turn(PROMPT)
    chunks = [chunk async for chunk in stream]
    await client.aclose()

    assert [chunk.kind for chunk in chunks] == ["reasoning", "reasoning"]
    assert [chunk.text for chunk in chunks] == ["the pool is bounded", " by max_size"]
    assert stream.spoke is False
    assert stream.first_spoken_ms is None
    assert stream.finish_reason is None
    assert "silent_turn" in caplog.text
    assert "prompt_tokens=None" in caplog.text
    assert "completion_tokens=None" in caplog.text


async def test_length_finish_reason_recorded() -> None:
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(
        _settings(), http_client=_raw_client(_sse_body(REASONING_ONLY, "length"), bodies)
    )
    stream = client.start_turn(PROMPT)
    assert [chunk.kind async for chunk in stream] == ["reasoning", "reasoning"]
    await client.aclose()

    assert stream.finish_reason == "length"
    assert stream.spoke is False

    cut_short = (
        _delta_frame({"reasoning_content": "the pool is bounded"})
        + _delta_frame({"content": "the connection pool"})
        + _delta_frame({"content": " holds at"}, "length")
        + USAGE_FRAME
        + DONE
    )
    spoken = ReasoningClient(_settings(), http_client=_raw_client(cut_short, bodies))
    stream = spoken.start_turn(PROMPT)
    assert [chunk.kind async for chunk in stream] == ["reasoning", "spoken", "spoken"]
    await spoken.aclose()

    assert stream.finish_reason == "length"
    assert stream.spoke is True


async def test_zero_chunk_stream_completes(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    bodies: list[dict[str, object]] = []
    for body in ("", DONE):
        caplog.clear()
        client = ReasoningClient(_settings(), http_client=_raw_client(body, bodies))
        stream = client.start_turn(PROMPT)
        assert [chunk async for chunk in stream] == []
        await client.aclose()

        assert stream.spoke is False
        assert stream.first_spoken_ms is None
        assert stream.finish_reason is None
        assert "silent_turn" in caplog.text
    assert len(bodies) == 2


async def test_tool_call_only_turn_drains_with_spoke_false(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    release = asyncio.Event()
    head = [
        _delta_frame({"reasoning_content": "two call sites"}),
        _delta_frame(_tool_delta(0, '{"pat', call_id="call_a", name="search_code")),
        _delta_frame(_tool_delta(0, 'tern": "acq')),
        _delta_frame(_tool_delta(0, 'uire"}')),
    ]
    tail = [
        _delta_frame(_tool_delta(1, '{"pa', call_id="call_b", name="read_file")),
        _delta_frame(_tool_delta(1, 'th": "tutor/tts.py"}')),
        _delta_frame({}, "tool_calls"),
        USAGE_FRAME,
        DONE,
    ]
    body = _ParkedBody(head, release, tail)
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_parked_client(body, bodies))
    stream = client.start_turn(PROMPT)
    seen: list[TurnChunk] = []

    async def consume() -> None:
        async for chunk in stream:
            seen.append(chunk)

    consumer = asyncio.create_task(consume())
    await body.parked.wait()

    assert [chunk.kind for chunk in seen] == ["reasoning", "tool_call"]
    assert seen[1].tool_call_id == "call_a"
    assert seen[1].tool_name == "search_code"
    assert seen[1].text == '{"pattern": "acquire"}'

    release.set()
    await consumer
    await client.aclose()

    assert [chunk.kind for chunk in seen] == ["reasoning", "tool_call", "tool_call"]
    assert seen[2].tool_call_id == "call_b"
    assert seen[2].tool_name == "read_file"
    assert seen[2].text == '{"path": "tutor/tts.py"}'
    assert stream.spoke is False
    assert stream.first_spoken_ms is None
    assert stream.finish_reason == "tool_calls"
    assert "silent_turn" in caplog.text

    unparsed = _tool_delta(0, '{"pattern": "acq', call_id="call_c", name="search_code")
    partial = ReasoningClient(
        _settings(), http_client=_raw_client(_sse_body([unparsed], "tool_calls"), bodies)
    )
    stream = partial.start_turn(PROMPT)
    chunks = [chunk async for chunk in stream]
    await partial.aclose()

    assert len(chunks) == 1
    assert chunks[0].kind == "tool_call"
    assert chunks[0].tool_call_id == "call_c"
    assert chunks[0].tool_name == "search_code"
    assert chunks[0].text == '{"pattern": "acq'
    assert stream.finish_reason == "tool_calls"
    assert stream.spoke is False


def _usage_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in caplog.messages if m.startswith("model.usage ")]


PRICED_USAGE_FRAME = _frame(
    {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "total_tokens": 1500,
            "prompt_tokens_details": {"cached_tokens": 200},
        },
    }
)


async def test_a_finished_stream_logs_its_usage_and_price(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    cfg = _settings()
    body = "".join(_delta_frame(delta) for delta in TWO_THEN_THREE) + PRICED_USAGE_FRAME + DONE
    client = ReasoningClient(cfg, http_client=_raw_client(body, []))

    assert len([chunk async for chunk in client.start_turn(PROMPT)]) == 5
    await client.aclose()

    priced = "prompt_tokens=1000 completion_tokens=500 cached_tokens=200 usd=0.000180"
    assert _usage_lines(caplog) == [f"model.usage model={cfg.reasoning_model} {priced}"]


async def test_usage_log_prices_by_model(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    body = "".join(_delta_frame(delta) for delta in TWO_THEN_THREE) + PRICED_USAGE_FRAME + DONE
    client = ReasoningClient(_settings(), http_client=_raw_client(body, []))

    assert len([chunk async for chunk in client.start_turn(PROMPT, model=EMBER)]) == 5
    await client.aclose()

    priced = "prompt_tokens=1000 completion_tokens=500 cached_tokens=200 usd=0.000331"
    assert _usage_lines(caplog) == [f"model.usage model={EMBER} {priced}"]


async def test_a_stream_without_usage_logs_none_and_its_finish_reason(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    frames = [_delta_frame(delta) for delta in TWO_THEN_THREE]
    body = "".join(frames) + _delta_frame({}, "stop") + DONE
    client = ReasoningClient(_settings(), http_client=_raw_client(body, []))

    assert len([chunk async for chunk in client.start_turn(PROMPT, model="draw-1")]) == 5
    await client.aclose()

    assert _usage_lines(caplog) == ["model.usage model=draw-1 usage=none finish_reason=stop"]


@pytest.mark.parametrize(
    ("ending", "ran_out"),
    [
        (_delta_frame({}, "stop") + USAGE_FRAME, False),
        (_delta_frame({}, "stop"), True),
        (_delta_frame({}, "length") + USAGE_FRAME, True),
    ],
    ids=["stop_with_usage", "stop_without_usage", "length_with_usage"],
)
async def test_a_stream_runs_out_on_length_or_a_missing_usage_report(
    ending: str, ran_out: bool
) -> None:
    body = "".join(_delta_frame(delta) for delta in TWO_THEN_THREE) + ending + DONE
    client = ReasoningClient(_settings(), http_client=_raw_client(body, []))
    stream = client.start_turn(PROMPT)

    assert len([chunk async for chunk in stream]) == 5
    await client.aclose()

    assert stream.ran_out is ran_out


@pytest.mark.parametrize(
    ("ending", "tokens", "ran_out"),
    [
        (
            _delta_frame({}, "stop"),
            "finish_reason=stop prompt_tokens=None completion_tokens=None",
            True,
        ),
        (
            _delta_frame({}, "stop") + USAGE_FRAME,
            "finish_reason=stop prompt_tokens=5 completion_tokens=3",
            False,
        ),
        (
            _delta_frame({}, "length") + USAGE_FRAME,
            "finish_reason=length prompt_tokens=5 completion_tokens=3",
            True,
        ),
    ],
    ids=["stop_without_usage", "stop_with_usage", "length_with_usage"],
)
async def test_a_silent_stream_logs_its_counts_limit_and_time(
    ending: str,
    tokens: str,
    ran_out: bool,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    now = [100.0]
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])
    bodies: list[dict[str, object]] = []
    body = "".join(_delta_frame(delta) for delta in REASONING_ONLY) + ending + DONE
    client = ReasoningClient(_settings(), http_client=_raw_client(body, bodies))

    stream = client.start_turn(PROMPT, max_tokens=1234)
    now[0] = 100.25
    assert [chunk.kind async for chunk in stream] == ["reasoning", "reasoning"]
    await client.aclose()

    assert bodies[0]["max_tokens"] == 1234
    assert [m for m in caplog.messages if m.startswith("silent_turn ")] == [
        f"silent_turn {tokens} reasoning_chars=31 max_tokens=1234 ms=250 ran_out={ran_out}"
    ]
    assert "the pool is bounded" not in caplog.text
    assert "max_size" not in caplog.text


async def test_a_silent_stream_logs_the_settings_limit_when_the_call_names_none(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    client = ReasoningClient(
        _settings(reasoning_max_tokens=777),
        http_client=_raw_client(_sse_body(REASONING_ONLY, "stop"), []),
    )

    assert len([chunk async for chunk in client.start_turn(PROMPT)]) == 2
    await client.aclose()

    (line,) = [m for m in caplog.messages if m.startswith("silent_turn ")]
    assert " max_tokens=777 " in line


async def test_a_stream_that_spoke_without_usage_logs_no_silent_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    body = (
        "".join(_delta_frame(delta) for delta in TWO_THEN_THREE) + _delta_frame({}, "stop") + DONE
    )
    client = ReasoningClient(_settings(), http_client=_raw_client(body, []))
    stream = client.start_turn(PROMPT)

    assert len([chunk async for chunk in stream]) == 5
    await client.aclose()

    assert stream.spoke is True
    assert stream.ran_out is True
    assert "silent_turn" not in caplog.text


async def test_a_cancelled_stream_has_not_run_out() -> None:
    release = asyncio.Event()
    body = _ParkedBody([FIRST], release, [SECOND, DONE])
    client = ReasoningClient(_settings(), http_client=_parked_client(body, []))
    stream = client.start_turn(PROMPT)
    got_first = asyncio.Event()
    consumer = asyncio.create_task(_collect(stream, got_first))

    await got_first.wait()
    await stream.cancel()
    release.set()
    await consumer
    await client.aclose()

    assert stream.usage is None
    assert stream.ran_out is False


async def test_a_cancelled_stream_logs_usage_none_once(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    cfg = _settings()
    release = asyncio.Event()
    body = _ParkedBody([FIRST], release, [SECOND, PRICED_USAGE_FRAME, DONE])
    client = ReasoningClient(cfg, http_client=_parked_client(body, []))
    stream = client.start_turn(PROMPT)
    got_first = asyncio.Event()
    consumer = asyncio.create_task(_collect(stream, got_first))

    await got_first.wait()
    await stream.cancel()
    release.set()
    assert [chunk.text for chunk in await consumer] == ["the pool"]
    await stream.cancel()
    await client.aclose()

    assert _usage_lines(caplog) == [
        f"model.usage model={cfg.reasoning_model} usage=none finish_reason=None"
    ]


class _FailingBody(httpx2.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield FIRST.encode()
        raise httpx2.ReadError("connection reset")


async def test_a_failing_stream_logs_usage_none(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    cfg = _settings()

    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_FailingBody()
        )

    client = ReasoningClient(
        cfg, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    )
    seen: list[TurnChunk] = []
    with pytest.raises(httpx2.ReadError):
        async for chunk in client.start_turn(PROMPT):
            seen.append(chunk)
    await client.aclose()

    assert [chunk.text for chunk in seen] == ["the pool"]
    assert _usage_lines(caplog) == [
        f"model.usage model={cfg.reasoning_model} usage=none finish_reason=None"
    ]


async def test_the_usage_line_holds_no_prompt_text(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="tutor.reasoning")
    prompt = TurnPrompt(
        system="zanzibar quokka", history=[], tool_context=[], user_text="marzipan heliotrope"
    )
    body = _sse_body(TWO_THEN_THREE)
    client = ReasoningClient(_settings(), http_client=_raw_client(body, []))

    assert len([chunk async for chunk in client.start_turn(prompt)]) == 5
    await client.aclose()

    (line,) = _usage_lines(caplog)
    for word in ("zanzibar", "quokka", "marzipan", "heliotrope", FAKE_KEY, "Bearer"):
        assert word not in line
    assert "prompt_tokens=5 completion_tokens=3" in line


CALL = {"model": "muse", "effort": "high", "max_tokens": 900, "timeout_s": 30.0}
MAP_CORE_TOOLS = [
    {"type": "function", "function": {"name": "write_map_core", "parameters": {"type": "object"}}}
]
USAGE = TurnUsage(prompt_tokens=5, completion_tokens=3)
FORM = response_format("write_review", MapVerdict)
UPSTREAM = APIError("upstream", httpx2.Request("POST", "https://reasoning.invalid"), body=None)


def tool(name: str, args: object) -> TurnChunk:
    text = args if isinstance(args, str) else json.dumps(args)
    return TurnChunk(kind="tool_call", text=text, tool_call_id="call-m", tool_name=name)


async def called(stream: FakeStream, **overrides: object) -> dict[str, object] | ToolFailure:
    return await call_tool(FakeWriter([stream]), PROMPT, MAP_CORE_TOOLS, **{**CALL, **overrides})


async def strict(stream: FakeStream, **overrides: object) -> dict[str, object] | ToolFailure:
    return await call_strict(FakeWriter([stream]), PROMPT, FORM, **{**CALL, **overrides})


async def test_call_tool_returns_the_arguments() -> None:
    stream = FakeStream([tool("write_map_core", {"a": 1})])

    assert await called(stream) == {"a": 1}
    assert stream.request["tools"] == MAP_CORE_TOOLS
    assert stream.request["tool_choice"] == "auto"
    assert stream.request["model"] == "muse"
    assert stream.request["effort"] == "high"
    assert stream.request["max_tokens"] == 900


async def test_call_tool_failures() -> None:
    good = tool("write_map_core", {"a": 1})
    held = FakeStream([good], hold=asyncio.Event())

    assert (await called(FakeStream([], finish_reason="stop"))).code == "no_tool_call"
    assert (await called(FakeStream([tool("write_plan", {"a": 1})]))).code == "unexpected_tool"
    assert (await called(FakeStream([good], finish_reason="length"))).code == "truncated"
    assert (await called(FakeStream([tool("write_map_core", "{")]))).code == "json"
    assert (await called(FakeStream([good], raises=UPSTREAM))).code == "call"
    assert (await called(held, timeout_s=0.01)).code == "timeout"
    assert held.cancels == 1


async def test_call_tool_logs_its_span(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")

    await called(FakeStream([tool("write_map_core", {"a": 1})], usage=USAGE))

    (line,) = [m for m in caplog.messages if m.startswith("tool.call ")]
    assert line.startswith("tool.call name=write_map_core ")
    assert " ms=" in line
    assert " finish=tool_calls" in line
    assert " prompt_tokens=5" in line
    assert " completion_tokens=3" in line


SPAN_ANSWERS = {
    "tool.call": _tool_delta(0, '{"a": 1}', "call-m", "write_map_core"),
    "strict.call": {"content": '{"a": 1}'},
}


async def spanned(
    span: str, reasoning: ReasoningClient, **overrides: object
) -> dict[str, object] | ToolFailure:
    if span == "tool.call":
        return await call_tool(reasoning, PROMPT, MAP_CORE_TOOLS, **{**CALL, **overrides})
    return await call_strict(reasoning, PROMPT, FORM, **{**CALL, **overrides})


def span_line(caplog: pytest.LogCaptureFixture, span: str) -> str:
    (line,) = [m for m in caplog.messages if m.startswith(f"{span} name=")]
    return line


@pytest.mark.parametrize("span", SPAN_ANSWERS)
@pytest.mark.parametrize(
    ("ending", "tail"),
    [
        (
            _delta_frame({}, "stop") + USAGE_FRAME,
            "finish=stop prompt_tokens=5 completion_tokens=3 ran_out=False",
        ),
        (
            _delta_frame({}, "tool_calls") + USAGE_FRAME,
            "finish=tool_calls prompt_tokens=5 completion_tokens=3 ran_out=False",
        ),
        (
            _delta_frame({}, "length") + USAGE_FRAME,
            "finish=length prompt_tokens=5 completion_tokens=3 ran_out=True",
        ),
        (
            _delta_frame({}, "stop"),
            "finish=stop prompt_tokens=None completion_tokens=None ran_out=True",
        ),
        (
            _delta_frame({}, "tool_calls"),
            "finish=tool_calls prompt_tokens=None completion_tokens=None ran_out=True",
        ),
    ],
    ids=[
        "stop_with_usage",
        "tool_calls_with_usage",
        "length_with_usage",
        "stop_without_usage",
        "tool_calls_without_usage",
    ],
)
async def test_a_call_line_ends_with_whether_it_ran_out(
    span: str, ending: str, tail: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    body = _delta_frame(SPAN_ANSWERS[span]) + ending + DONE
    client = ReasoningClient(_settings(), http_client=_raw_client(body, []))

    await spanned(span, client)
    await client.aclose()

    assert span_line(caplog, span).endswith(f" {tail}")


@pytest.mark.parametrize("span", SPAN_ANSWERS)
async def test_a_call_past_its_time_bound_has_not_run_out(
    span: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    body = _ParkedBody([_delta_frame(SPAN_ANSWERS[span])], asyncio.Event(), [])
    client = ReasoningClient(_settings(), http_client=_parked_client(body, []))

    found = await spanned(span, client, timeout_s=0.01)
    await client.aclose()

    assert found.code == "timeout"
    assert span_line(caplog, span).endswith(" completion_tokens=None ran_out=False")


async def test_start_turn_sends_a_response_format() -> None:
    bodies: list[dict[str, object]] = []
    client = ReasoningClient(_settings(), http_client=_mock_client(TWO_THEN_THREE, bodies))
    form = {"type": "json_schema", "json_schema": {"name": "f", "strict": True, "schema": {}}}

    assert [chunk async for chunk in client.start_turn(PROMPT, response_format=form)]
    assert [chunk async for chunk in client.start_turn(PROMPT)]

    await client.aclose()

    assert bodies[0]["response_format"] == form
    assert "response_format" not in bodies[1]


async def test_call_strict_reads_the_content(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    stream = FakeStream([], finish_reason="stop", content=['{"a": ', "1}"], usage=USAGE)

    assert await strict(stream) == {"a": 1}
    assert stream.request["response_format"] == FORM
    assert "tools" not in stream.request
    (line,) = [m for m in caplog.messages if m.startswith("strict.call ")]
    assert line.startswith("strict.call name=write_review ")
    assert " ms=" in line
    assert " finish=stop" in line
    assert " prompt_tokens=5" in line
    assert " completion_tokens=3" in line


async def test_call_strict_failures() -> None:
    held = FakeStream([], finish_reason="stop", content=['{"a": 1}'], hold=asyncio.Event())

    assert (await strict(FakeStream([], finish_reason="length", content=['{"a"']))).code == (
        "truncated"
    )
    assert (await strict(FakeStream([], finish_reason="stop", content=["{"]))).code == "json"
    raising = FakeStream([], finish_reason="stop", content=["{"], raises=UPSTREAM)
    assert (await strict(raising)).code == "call"
    assert (await strict(held, timeout_s=0.01)).code == "timeout"
    assert held.cancels == 1


def test_the_strict_schema_closes_every_object() -> None:
    schema = strict_schema(MapVerdict)
    objects: list[dict] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            assert "title" not in node
            if "properties" in node:
                objects.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(schema)
    assert len(objects) == 2
    for node in objects:
        assert node["additionalProperties"] is False
        assert node["required"] == list(node["properties"])


def test_absent_empties_drops_forced_empties() -> None:
    forced = {"ask": "", "kind": None, "idea": "", "expects": []}
    data = {
        "heading": "Choosing actions by chance",
        "show": "bars for two actions",
        "steps": [{"teach": f"Line {k}.", "show": f"bar {k}", **forced} for k in (1, 2, 3)],
    }

    kept = absent_empties(data, CatchUp)

    assert [sorted(step) for step in kept["steps"]] == [["show", "teach"]] * 3
    assert CatchUp.model_validate(kept).steps[0].teach == "Line 1."

    data["steps"][0] = {"teach": "", "show": "", **forced}
    assert absent_empties(data, CatchUp)["steps"][0] == {"show": ""}
