import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple, Protocol, get_args

import httpx2
from openai import APIError, AsyncOpenAI, AsyncStream
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionChunk
from pydantic import BaseModel

from tutor.config import Settings
from tutor.cost import TurnUsage, turn_cost_usd
from tutor.prompt import TurnPrompt

logger = logging.getLogger(__name__)

CALL_ERRORS = (APIError, TimeoutError, httpx2.ReadError, httpx2.RemoteProtocolError)


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


class TurnChunk(BaseModel):
    kind: Literal["reasoning", "spoken", "tool_call"]
    text: str
    tool_call_id: str | None = None
    tool_name: str | None = None


@dataclass
class _PartialCall:
    call_id: str | None = None
    name: str | None = None
    arguments: str = ""


class ToolCallAccumulator:
    def __init__(self) -> None:
        self._partial: dict[int, _PartialCall] = {}
        self._emitted: set[int] = set()

    def add(self, fragment: object) -> None:
        index = getattr(fragment, "index", None)
        if not isinstance(index, int):
            return
        partial = self._partial.setdefault(index, _PartialCall())
        call_id = getattr(fragment, "id", None)
        if call_id:
            partial.call_id = call_id
        function = getattr(fragment, "function", None)
        name = getattr(function, "name", None)
        if name:
            partial.name = name
        arguments = getattr(function, "arguments", None)
        if arguments:
            partial.arguments += arguments

    def _emit(self, index: int) -> TurnChunk:
        partial = self._partial[index]
        self._emitted.add(index)
        return TurnChunk(
            kind="tool_call",
            text=partial.arguments,
            tool_call_id=partial.call_id,
            tool_name=partial.name,
        )

    def ready(self) -> list[TurnChunk]:
        chunks: list[TurnChunk] = []
        for index in sorted(self._partial):
            if index in self._emitted:
                continue
            try:
                json.loads(self._partial[index].arguments)
            except json.JSONDecodeError:
                continue
            chunks.append(self._emit(index))
        return chunks

    def flush(self) -> list[TurnChunk]:
        pending = [index for index in sorted(self._partial) if index not in self._emitted]
        return [self._emit(index) for index in pending]


def _turn_usage(raw_usage: CompletionUsage, reasoning_chars: int) -> TurnUsage:
    details = getattr(raw_usage, "prompt_tokens_details", None)
    cached_tokens = getattr(details, "cached_tokens", 0) or 0
    return TurnUsage(
        prompt_tokens=raw_usage.prompt_tokens,
        completion_tokens=raw_usage.completion_tokens,
        cached_tokens=cached_tokens,
        reasoning_chars=reasoning_chars,
    )


def parse_chunk(chunk: object, tool_calls: ToolCallAccumulator) -> TurnChunk | None:
    choices = getattr(chunk, "choices", None)
    if not choices:
        return None
    delta = getattr(choices[0], "delta", None)
    if delta is None:
        return None

    for fragment in getattr(delta, "tool_calls", None) or ():
        tool_calls.add(fragment)

    reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
    if isinstance(reasoning, str) and reasoning:
        return TurnChunk(kind="reasoning", text=reasoning)

    content = getattr(delta, "content", None)
    if isinstance(content, str) and content:
        return TurnChunk(kind="spoken", text=content)

    return None


class TurnStream:
    def __init__(self, client: AsyncOpenAI, request: dict[str, object], start: float) -> None:
        self._client = client
        self._request = request
        self._start = start
        self._stream: AsyncStream[ChatCompletionChunk] | None = None
        self._cancelled = False
        self.spoke = False
        self.finish_reason: str | None = None
        self.first_chunk_ms: int | None = None
        self.first_spoken_ms: int | None = None
        self.usage: TurnUsage | None = None

    async def _drain(self) -> AsyncIterator[TurnChunk]:
        if self._cancelled:
            return
        stream = await self._client.chat.completions.create(**self._request)
        self._stream = stream
        tool_calls = ToolCallAccumulator()
        reasoning_chars = 0
        raw_usage: CompletionUsage | None = None
        try:
            if self._cancelled:
                return
            async for raw in stream:
                if self._cancelled:
                    return
                if self.first_chunk_ms is None:
                    self.first_chunk_ms = _elapsed_ms(self._start)
                    logger.debug("llm_first_chunk ms=%d", self.first_chunk_ms)
                choices = getattr(raw, "choices", None)
                reason = getattr(choices[0], "finish_reason", None) if choices else None
                if reason:
                    self.finish_reason = reason
                usage = getattr(raw, "usage", None)
                if usage is not None:
                    raw_usage = usage
                chunk = parse_chunk(raw, tool_calls)
                for call in tool_calls.ready():
                    yield call
                if chunk is None:
                    continue
                if chunk.kind == "reasoning":
                    reasoning_chars += len(chunk.text)
                if chunk.kind == "spoken" and not self.spoke:
                    self.spoke = True
                    self.first_spoken_ms = _elapsed_ms(self._start)
                    logger.debug("llm_first_spoken ms=%d", self.first_spoken_ms)
                yield chunk
            if raw_usage is not None:
                self.usage = _turn_usage(raw_usage, reasoning_chars)
            if self._cancelled:
                return
            for call in tool_calls.flush():
                yield call
            if not self.spoke:
                logger.info(
                    "silent_turn finish_reason=%s prompt_tokens=%s completion_tokens=%s"
                    " reasoning_chars=%d max_tokens=%d ms=%d ran_out=%s",
                    self.finish_reason,
                    self.usage.prompt_tokens if self.usage else None,
                    self.usage.completion_tokens if self.usage else None,
                    reasoning_chars,
                    self._request["max_tokens"],
                    _elapsed_ms(self._start),
                    self.ran_out,
                )
        except (httpx2.ReadError, httpx2.RemoteProtocolError):
            if not self._cancelled:
                raise
        finally:
            model = self._request["model"]
            if raw_usage is None:
                logger.info(
                    "model.usage model=%s usage=none finish_reason=%s", model, self.finish_reason
                )
            else:
                usage = _turn_usage(raw_usage, reasoning_chars)
                logger.info(
                    "model.usage model=%s prompt_tokens=%d completion_tokens=%d cached_tokens=%d"
                    " usd=%.6f",
                    model,
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    usage.cached_tokens,
                    turn_cost_usd(usage, model),
                )
            await stream.close()

    def __aiter__(self) -> AsyncIterator[TurnChunk]:
        return self._drain()

    @property
    def ran_out(self) -> bool:
        # a stream cut at its token budget may still say stop, but it never sends a usage chunk
        return not self._cancelled and (self.finish_reason == "length" or self.usage is None)

    async def cancel(self) -> None:
        self._cancelled = True
        if self._stream is not None:
            await self._stream.close()


class Conversation(Protocol):
    def messages(self) -> Sequence[Mapping[str, object]]: ...


class ReasoningClient:
    def __init__(self, cfg: Settings, http_client: httpx2.AsyncClient | None = None) -> None:
        self._cfg = cfg
        injected = {"http_client": http_client} if http_client is not None else {}
        self._client = AsyncOpenAI(
            api_key=cfg.reasoning_api_key.get_secret_value(),
            base_url=cfg.reasoning_api_base,
            **injected,
        )

    def warm(self) -> None:
        # openai imports its resource modules and probes the platform on first use, which would
        # otherwise land on the event loop inside the first turn
        _ = self._client.chat.completions
        self._client.platform_headers()

    def start_turn(
        self,
        prompt: Conversation,
        tools: Sequence[dict] | None = None,
        effort: str | None = None,
        max_tokens: int | None = None,
        tool_choice: str | None = None,
        model: str | None = None,
        response_format: dict[str, object] | None = None,
        *,
        retries: int | None = None,
    ) -> TurnStream:
        request: dict[str, object] = {
            "model": model if model is not None else self._cfg.reasoning_model,
            "messages": prompt.messages(),
            "reasoning_effort": effort if effort is not None else self._cfg.reasoning_effort,
            "max_tokens": max_tokens if max_tokens is not None else self._cfg.reasoning_max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools is not None:
            request["tools"] = list(tools)
        if tool_choice is not None:
            request["tool_choice"] = tool_choice
        if response_format is not None:
            request["response_format"] = response_format
        client = self._client
        if retries is not None:
            client = client.with_options(max_retries=retries)
        return TurnStream(client, request, time.perf_counter())

    async def aclose(self) -> None:
        await self._client.close()


class ToolFailure(NamedTuple):
    code: str
    detail: str


async def _bounded(
    stream: TurnStream, span: str, name: str, timeout_s: float
) -> tuple[list[TurnChunk], ToolFailure | None]:
    chunks: list[TurnChunk] = []
    failure = None
    start = time.perf_counter()
    try:
        async with asyncio.timeout(timeout_s) as bound:
            async for chunk in stream:
                chunks.append(chunk)
    except CALL_ERRORS as error:
        await stream.cancel()
        if bound.expired():
            failure = ToolFailure("timeout", f"timed out after {timeout_s:g} s")
        else:
            failure = ToolFailure("call", f"the call failed: {type(error).__name__}")
    usage = stream.usage
    logger.info(
        "%s name=%s ms=%d finish=%s prompt_tokens=%s completion_tokens=%s ran_out=%s",
        span,
        name,
        _elapsed_ms(start),
        stream.finish_reason,
        usage.prompt_tokens if usage else None,
        usage.completion_tokens if usage else None,
        stream.ran_out,
    )
    return chunks, failure


def _json_object(text: str, what: str) -> dict[str, object] | ToolFailure:
    try:
        body = json.loads(text)
    except (ValueError, RecursionError):
        return ToolFailure("json", f"the {what} is not valid JSON")
    if not isinstance(body, dict):
        return ToolFailure("json", f"the {what} is not a JSON object")
    return body


async def call_tool(
    reasoning: ReasoningClient,
    prompt: TurnPrompt,
    tools: list[dict[str, object]],
    *,
    model: str,
    effort: str,
    max_tokens: int,
    timeout_s: float,
) -> dict[str, object] | ToolFailure:
    name = tools[0]["function"]["name"]
    stream = reasoning.start_turn(
        prompt,
        tools=tools,
        effort=effort,
        max_tokens=max_tokens,
        # Meta's endpoint refuses tool_choice "required"
        tool_choice="auto",
        model=model,
    )
    chunks, failure = await _bounded(stream, "tool.call", name, timeout_s)
    if failure is not None:
        return failure
    call = next((chunk for chunk in chunks if chunk.kind == "tool_call"), None)
    if call is None or not call.tool_name:
        return ToolFailure("no_tool_call", f"the reply holds no call to {name}")
    if call.tool_name != name:
        return ToolFailure("unexpected_tool", f"the reply calls {call.tool_name}, not {name}")
    if stream.finish_reason == "length":
        return ToolFailure("truncated", f"the call was cut off at {max_tokens} tokens")
    return _json_object(call.text, "arguments")


def untitled_schema(model: type[BaseModel]) -> dict[str, object]:
    schema = model.model_json_schema()

    def strip(node: object, names: bool = False) -> None:
        if isinstance(node, dict):
            if not names and isinstance(node.get("title"), str):
                node.pop("title")
            for key, value in node.items():
                strip(value, names=key in ("properties", "$defs") and not names)
        elif isinstance(node, list):
            for item in node:
                strip(item)

    strip(schema)
    return schema


def strict_schema(model: type[BaseModel]) -> dict[str, object]:
    schema = untitled_schema(model)

    def close(node: object) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("properties"), dict):
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            for value in node.values():
                close(value)
        elif isinstance(node, list):
            for item in node:
                close(item)

    close(schema)
    return schema


def response_format(name: str, model: type[BaseModel]) -> dict[str, object]:
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": strict_schema(model)},
    }


def _nested_model(annotation: object) -> type[BaseModel] | None:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for arg in get_args(annotation):
        found = _nested_model(arg)
        if found is not None:
            return found
    return None


def absent_empties(node: object, model: type[BaseModel]) -> object:
    # strict decoding writes every key, so a field the model leaves optional arrives as "", []
    # or null; dropping it lets validation judge it as omitted
    if not isinstance(node, dict):
        return node
    fields = {(field.alias or name): field for name, field in model.model_fields.items()}
    kept = {}
    for key, value in node.items():
        field = fields.get(key)
        if field is not None and not field.is_required() and value in ("", [], None):
            continue
        inner = _nested_model(field.annotation) if field is not None else None
        if inner is not None and isinstance(value, list):
            value = [absent_empties(item, inner) for item in value]
        elif inner is not None:
            value = absent_empties(value, inner)
        kept[key] = value
    return kept


async def call_strict(
    reasoning: ReasoningClient,
    prompt: TurnPrompt,
    form: dict[str, object],
    *,
    model: str,
    effort: str,
    max_tokens: int,
    timeout_s: float,
) -> dict[str, object] | ToolFailure:
    stream = reasoning.start_turn(
        prompt, effort=effort, max_tokens=max_tokens, model=model, response_format=form
    )
    chunks, failure = await _bounded(stream, "strict.call", form["json_schema"]["name"], timeout_s)
    if failure is not None:
        return failure
    if stream.finish_reason == "length":
        return ToolFailure("truncated", f"the reply was cut off at {max_tokens} tokens")
    return _json_object("".join(c.text for c in chunks if c.kind == "spoken"), "reply")
