import ast
import asyncio
import contextlib
import itertools
import json
import logging
import re
import sys
import threading
import time
import traceback
import typing
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterator, Sequence
from pathlib import Path

import av
import httpx2
import numpy as np
import pytest
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack
from openai import APIError
from pydantic import ValidationError

from tests.fakes import FakeStream as WriterStream
from tests.fakes import (
    FakeWriter,
    core,
    edited,
    local_peer,
    numbered_frames,
    rest,
    small,
    strict,
)
from tests.motion_fakes import CARDS, DESCENT, descent_data
from tests.test_input_path import HeldRecognizer
from tests.test_reasoning import DONE, USAGE_FRAME, _delta_frame, _settings, _tool_delta
from tests.test_transport import FakeChannel
from tutor.adapt import Due
from tutor.captions import CaptionLog
from tutor.chunker import split_clauses
from tutor.constants import FRAME_SAMPLES, SAMPLE_RATE
from tutor.endpointer import LONG_WINDOW_MS, SILENCE_WINDOW_MS
from tutor.input_path import (
    START_FRAMES,
    EndOfTurn,
    InputEvent,
    InputPath,
    PartialTranscript,
    SpeechStarted,
)
from tutor.ladder import WEAK, AskState, Ladder, PendingKind
from tutor.lead_in import lead_in_sentence, lead_in_stages
from tutor.lesson import (
    GO_ON_TEXT,
    GREETING_TEXT,
    LEADS,
    LESSON_DONE,
    OPENING_TEXT,
    PUMP_TEXT,
    AskKind,
    BuiltScene,
    Cursor,
    Figure,
    LessonPlan,
    LessonState,
    Mode,
    RouteEntry,
    Scene,
    ScriptChunk,
    Step,
    lesson_block,
)
from tutor.map_cache import MapStore, map_key
from tutor.motion.builder import FIGURE_REFUSED, BuilderSettings
from tutor.motion.check import compile_scene
from tutor.motion.expr import Budget, EvalError, evaluate, parse_expr
from tutor.motion.language import parse_script
from tutor.motion.look import LookConfig
from tutor.motion.schema import Script
from tutor.motion.theme import THEME
from tutor.opening import (
    ASK_KINDS,
    ASK_PROMPT,
    CHECK_ENDS,
    DRIFTED_ENDS,
    FOLLOW_UP_LINE,
    GREETING_PROMPT,
    HELLO_PROMPT,
    HOLD_PROMPT,
    INTRO_PROMPT,
    LEAD_PROMPT,
    LOST_ENDS_LINE,
    PROBE_PROMPT,
    PUT_HEADING,
    QUIET_INTRO_LINE,
    SPOKEN_HEADING,
    WAIT_PROMPT,
    greeting_text,
    hello_text,
    hold_text,
    intro_text,
)
from tutor.planner import ROUTE_TOOL, SCENE_PROMPT, SCENE_TOOL, route_fault, scene_fault
from tutor.probe import PROBE_CAP_S, Ask
from tutor.prompt import (
    LESSON_PROMPT,
    SEARCH_CODE_TOOL,
    TOLD_NUMBERS,
    Cut,
    Message,
    Told,
    TurnPrompt,
    cut_line,
)
from tutor.reasoning import ReasoningClient, ToolFailure, TurnChunk
from tutor.reply import (
    AFTER_REVEAL_LINE,
    DIRECTIONS,
    FILL_IN_LINE,
    LIVE_PROMPT,
    PREDICT_LINE,
    REVEAL_LOST,
    REVEAL_WORKED,
    RUNG_TEXT,
    SAY_BACK_LINE,
    SOLID_LINE,
    SURE_PENDING_LINE,
)
from tutor.retrieval import CATCH_UP_PROMPT, REWRITE_PROMPT, STEP_PROMPT, Aside, return_aside
from tutor.said import example_terms, retold
from tutor.scorer import (
    BACKGROUND_PROMPT,
    BACKGROUND_TOOL,
    FILL_IN_ASKED,
    HINT_GIVEN,
    JUDGE_TOOL,
    SCORE_TOOL,
    Background,
    Verdict,
)
from tutor.script import DONE_HEADING, SCRIPT_TOOL
from tutor.session import (
    BAD_ARGUMENTS,
    GREETING_QUESTION,
    HINT_AFTER_S,
    HOLD_GAP_S,
    LESSON_SYNC_TIMEOUT_S,
    LONG_WAIT_S,
    QUIET_TEXT,
    SCRIPT_ANSWERS,
    SPOKEN_DEPTH,
    SURE_QUESTION,
    WAIT_TEACH_S,
    Coming,
    Flush,
    TurnLoop,
    TurnLoopConfig,
    _logged_fault,
)
from tutor.speech import Chunk, OnPlay, OnSpoken
from tutor.subject_map import (
    CATCH_UP_SUFFIX,
    MAP_CHECK_FORMAT,
    MAP_CORE_PROMPT,
    MAP_CORE_TOOL,
    MAP_REST_FORMAT,
    MapQuestion,
    MapVerdict,
    QuestionKind,
    ReviewFault,
    catch_up_scene,
    main_chain,
    map_prompt_text,
    map_view,
    rest_text,
    write_map_core,
    write_map_rest,
)
from tutor.tags import Marker
from tutor.tools.models import (
    GroundingVerdict,
    Position,
    SearchBudget,
    SearchMatch,
    SearchResult,
)
from tutor.tools.provenance import TurnRegistry
from tutor.transport import INBOUND_CAPACITY, Connection
from tutor.visual_tools import VOICE_VISUAL_TOOLS
from tutor.visuals import QUESTION, YOUR_PREDICTION, LessonCheckpoint

HANG_GUARD_S = 20.0
INTRO_CLAUSE = "Picture a robot learning to walk."
HELD = "The lesson is being put together."
GREETED = "What brings you to PPO, and have you built anything like it?"
WAITED = "Nearly there."
HOLD_DELTAS = ["Nearly there. ", "Keep your last guess in mind."]
HOLD_CLAUSES = ["Nearly there.", "Keep your last guess in mind."]
CAUGHT_UP = "Look at the same robot from another side."
STEPPED = "Clipping keeps each update close to the last policy."
REWRITTEN = "Rover turns there."
GREETING_SAID = f"Hi, today is PPO. {GREETED}"
HELLO = "Hello, today we look at PPO."
OPENED = f"{HELLO} {GREETING_SAID}"
VOICED = {
    HELLO_PROMPT: [HELLO],
    HOLD_PROMPT: [HELD],
    GREETING_PROMPT: ["Hi, today is PPO. ", GREETED],
    WAIT_PROMPT: [WAITED],
    ASK_PROMPT: ["Where does it start?"],
    CATCH_UP_PROMPT: [CAUGHT_UP],
    STEP_PROMPT: [STEPPED],
    REWRITE_PROMPT: [REWRITTEN],
}
# a hint that put the pending question again would be cut, so the fake gives a fresh clue
HINTED = ["Think of the last bar. ", "Where does it stop?"]
HINT_CLAUSES = ["Think of the last bar.", "Where does it stop?"]
HINT_KINDS = (ASK_KINDS["hint"], ASK_KINDS["hint_again"])
REST_FORMAT = typing.cast(dict, MAP_REST_FORMAT["json_schema"])["name"]
REVIEW_FORMAT = typing.cast(dict, MAP_CHECK_FORMAT["json_schema"])["name"]
SIDE_CALLS = (
    MAP_CORE_TOOL,
    BACKGROUND_TOOL,
    REST_FORMAT,
    REVIEW_FORMAT,
    SCORE_TOOL,
    ROUTE_TOOL,
    SCENE_TOOL,
    JUDGE_TOOL,
)
TICK_S = 0.25
SYSTEM = "you tutor an engineer through a codebase"
SUBJECT = "the inbound frame queue"
USER_TEXT = "walk me through tutor/transport.py"
SECOND_TEXT = "and where does tutor/playout.py fit"
FIRST_PARTIAL = "walk me"
PARTIAL_TEXT = "walk me through"
GROUNDED_PATH = "tutor/transport.py"
UNGROUNDED_PATH = "tutor/playout.py"
UNPARSEABLE_PATH = "tutor/my transport.py"
SPOKEN_DELTAS = ["It lives in ", "the reader. ", "It drains ", "the track."]
SPOKEN_CLAUSES = ["It lives in the reader.", "It drains the track."]
FOLLOW_DELTAS = [" Both call sites ", "drain it."]
PATH_DELTAS = [
    f"It lives in {GROUNDED_PATH}. ",
    f"And the other copy of the same reader sits in {UNGROUNDED_PATH}. ",
    "Both call sites drain it.",
]
PATH_CLAUSES = [
    f"It lives in {GROUNDED_PATH}.",
    f"And the other copy of the same reader sits in {UNGROUNDED_PATH}.",
    "Both call sites drain it.",
]
LINE_DELTAS = [f"It lives in {GROUNDED_PATH} line 24. ", "And the reader drains the track."]
LINE_CLAUSES = [
    f"It lives in {GROUNDED_PATH} line 24.",
    "And the reader drains the track.",
]
COUNT_DELTAS = [f"It lives in {GROUNDED_PATH} line 24. ", "There are 3 callers of it."]
SPLIT_LINE = 4021
SPLIT_DELTAS = [
    "It lives there. The queue reader that drains ",
    (
        "the inbound audio track hands every frame it pulls to the resampler and then to the "
        "voice detector and after both of those steps have run does it reach the code that sits "
        f"on line {SPLIT_LINE} of that same file and it never blocks."
    ),
]
SPLIT_CLAUSES = [
    "It lives there.",
    (
        "The queue reader that drains the inbound audio track hands every frame it pulls to the "
        "resampler and then to the voice detector and after both of those steps have run does it "
        "reach the code that sits on line"
    ),
    f"{SPLIT_LINE} of that same file and it never blocks.",
]
CHAINED_CLAUSES = [
    "It lives in the reader.",
    "It drains the track.",
    "Both call sites drain it.",
]
REASONING_TEXT = "weighing two call sites"
MODEL_QUERY = "class Connection"
MODEL_GLOBS = ["tutor/transport.py"]
SEARCH_ARGUMENTS = json.dumps({"query": MODEL_QUERY, "globs": MODEL_GLOBS})
SEARCH_CALL_ID = "call-search-1"
SEARCH_CALL = TurnChunk(
    kind="tool_call", text=SEARCH_ARGUMENTS, tool_call_id=SEARCH_CALL_ID, tool_name="search_code"
)
TRUNCATED_ARGUMENTS = json.dumps({"query": "def recv", "globs": MODEL_GLOBS})
BAD_ARGUMENT_BODIES = [
    pytest.param(json.dumps({"query": MODEL_QUERY, "globs": []}), id="empty-globs"),
    pytest.param(json.dumps({"query": MODEL_QUERY}), id="missing-globs"),
    pytest.param(json.dumps({"query": MODEL_QUERY, "globs": MODEL_GLOBS[0]}), id="globs-string"),
    pytest.param(SEARCH_ARGUMENTS.removesuffix("]}"), id="truncated-json"),
]
VISUAL_TOOL = "clear_diagram"
VISUAL_ARGUMENTS = json.dumps({"mermaid": "graph TD; reader-->queue"})
VISUAL_CALL_ID = "call-visual-1"
DIAGRAM_ARGUMENTS = json.dumps(
    {"id": "reader", "kind": "flowchart", "source": "graph TD; reader-->queue", "title": "reader"}
)
CLEAR_ARGUMENTS = "{}"
CLEAR_PAYLOAD = {"type": "diagram.clear"}
GROUNDED_HIGHLIGHT = json.dumps({"path": GROUNDED_PATH, "start_line": 24, "end_line": 24})
UNGROUNDED_HIGHLIGHT = json.dumps({"path": UNGROUNDED_PATH, "start_line": 30, "end_line": 30})
RATE_LIMIT_DETAIL = "quota exhausted for project acct-9"
TURN_TASK = "turn-1"
DRAIN_TASK = "turn-1-drain"
STAGER_TASK = "turn-1-stager"
SPECULATION_TASK = "turn-1-speculation"
SECOND_PATH = "tutor/resample.py"
CARRY_DELTAS = [
    "Line 30 is the reader. ",
    f"It lives in the queue reader inside {GROUNDED_PATH}. ",
    "Line 24 is where it drains.",
]
CARRY_CLAUSES = [
    f"It lives in the queue reader inside {GROUNDED_PATH}.",
    "Line 24 is where it drains.",
]
FIRST_CLAUSE_DELTA = "It lives in the reader. "
PADDING_DELTA = "It drains the track. "
# One delta reaches the chunker, SPOKEN_DEPTH sit in the queue, and the next put blocks.
QUEUE_FULL_DELTAS = SPOKEN_DEPTH + 2
CONCEPT_TEXT = "teach me ppo"
CONCEPT_PARTIAL = "teach me"
STARTING_FROM = "I know policy gradients"
CONCEPT_DELTAS = ["We run 10 epochs ", "on 2048 samples. ", "Look in setup.py ", "for the flags."]
CONCEPT_CLAUSES = ["We run 10 epochs on 2048 samples.", "Look in setup.py for the flags."]
SEARCH_SPAN = re.compile(r"^turn\.search turn_id=turn-1 ms=250$")
SPOKEN_SPAN = re.compile(r"^turn\.spoken turn_id=\S+ ms=750$")

SILENCE_WINDOW_FRAMES = -(-SILENCE_WINDOW_MS * SAMPLE_RATE // (1000 * FRAME_SAMPLES))
SPEECH_FRAMES = 4 * START_FRAMES
LEAD_FRAMES = SPEECH_FRAMES + SILENCE_WINDOW_FRAMES  # END_OF_TURN lands on the last of these
BURST_SILENCE_FRAMES = 60
BURST_SPEECH_FRAMES = 4 * START_FRAMES
BURST_FRAMES = BURST_SILENCE_FRAMES + BURST_SPEECH_FRAMES
PACED_PROBABILITIES = (
    [0.9] * SPEECH_FRAMES
    + [0.0] * (SILENCE_WINDOW_FRAMES + BURST_SILENCE_FRAMES)
    + [0.9] * BURST_SPEECH_FRAMES
)


def found(path: str = GROUNDED_PATH) -> SearchResult:
    return SearchResult(
        tool="search",
        query=MODEL_QUERY,
        globs=MODEL_GLOBS,
        matches=[SearchMatch(path=path, line=24, text="        self._inbound = queue")],
        truncated=False,
        oversized=False,
        byte_count=64,
    )


def found_many() -> SearchResult:
    return SearchResult(
        tool="search",
        query=MODEL_QUERY,
        globs=MODEL_GLOBS,
        matches=[
            SearchMatch(path=GROUNDED_PATH, line=24, text="        self._inbound = queue"),
            SearchMatch(path=UNGROUNDED_PATH, line=30, text="        frame = await self.recv()"),
            SearchMatch(path=SECOND_PATH, line=41, text="        return self._state.resample(pcm)"),
        ],
        truncated=False,
        oversized=False,
        byte_count=192,
    )


BUILDER = BuilderSettings(
    model="draw-0",
    effort="high",
    max_tokens=128000,
    rounds=6,
    timeout_s=600,
    look=LookConfig(chrome="/nonexistent/chrome", timeout_s=60, out=Path("/nonexistent/look")),
)


def config(root: Path) -> TurnLoopConfig:
    return TurnLoopConfig(
        system=SYSTEM,
        subject=SUBJECT,
        root=root,
        planned=False,
        builder=BUILDER,
        cue_ack_grace_s=0,
    )


def concept_cfg() -> TurnLoopConfig:
    return TurnLoopConfig(
        system=SYSTEM,
        subject="PPO",
        starting_from=STARTING_FROM,
        root=None,
        planned=False,
        builder=BUILDER,
        cue_ack_grace_s=0,
    )


def default_cfg() -> TurnLoopConfig:
    return TurnLoopConfig(
        system=SYSTEM,
        subject="PPO",
        starting_from=STARTING_FROM,
        builder=BUILDER,
        cue_ack_grace_s=0,
        lesson=taught(LESSON),
    )


class FakeClock:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> float:
        elapsed = self.calls * TICK_S
        self.calls += 1
        return elapsed


class HeldPace:
    def __init__(self, log: list[tuple[str, object]] | None = None) -> None:
        self._log = log
        self.waits: list[float] = []
        self.held = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, wait: float) -> None:
        self.waits.append(wait)
        if self._log is not None:
            self._log.append(("pace", wait))
        self.held.set()
        await self.release.wait()
        self.release.clear()

    def release_once(self) -> None:
        self.held.clear()
        self.release.set()


class ScriptedSource:
    def __init__(self, script: list[InputEvent | asyncio.Event]) -> None:
        self._script = script
        self.blocked = asyncio.Event()
        self.keyterms: list[list[str]] = []
        self.windows: list[int] = []

    def set_keyterms(self, terms: list[str]) -> None:
        self.keyterms.append(terms)

    def set_end_window(self, ms: int) -> None:
        self.windows.append(ms)

    async def events(self) -> AsyncIterator[InputEvent]:
        for item in self._script:
            if isinstance(item, asyncio.Event):
                self.blocked.set()
                await item.wait()
            else:
                yield item


class SerialSource:
    def __init__(self, texts: list[str]) -> None:
        self._texts = texts
        self.windows: list[int] = []

    def set_end_window(self, ms: int) -> None:
        self.windows.append(ms)

    async def events(self) -> AsyncIterator[InputEvent]:
        for n, text in enumerate(self._texts, start=1):
            yield EndOfTurn(text=text)
            turns = [task for task in asyncio.all_tasks() if task.get_name() == f"turn-{n}"]
            await asyncio.wait(turns)


class RecordingSource:
    def __init__(self, path: InputPath) -> None:
        self._path = path
        self.seen: list[InputEvent] = []

    def set_end_window(self, ms: int) -> None:
        self._path.set_end_window(ms)

    async def events(self) -> AsyncIterator[InputEvent]:
        async for event in self._path.events():
            self.seen.append(event)
            yield event


class SearchFailed(Exception):
    pass


class FakeSearch:
    def __init__(
        self,
        log: list[tuple[str, object]],
        result: SearchResult,
        gate: asyncio.Event | None = None,
        fails: str | None = None,
        later: SearchResult | None = None,
        holds: str | None = None,
    ) -> None:
        self._log = log
        self._result = result
        self._gate = gate
        self._fails = fails
        self._later = later
        self._holds = holds
        self.calls: list[tuple[str, list[str], Path, SearchBudget]] = []
        self.entered = asyncio.Event()
        self.held = asyncio.Event()

    async def __call__(
        self, query: str, globs: Sequence[str], root: Path, budget: SearchBudget
    ) -> SearchResult:
        self.calls.append((query, list(globs), root, budget))
        self.entered.set()
        if self._gate is not None and (self._holds is None or self._holds == query):
            self.held.set()
            try:
                await self._gate.wait()
            except asyncio.CancelledError:
                self._log.append(("search_cancelled", query))
                raise
        if query == self._fails:
            raise SearchFailed
        self._log.append(("search_done", query))
        # rg answers on a later tick; a result landing inside the caller's own step would let
        # the pump race a stager that does not exist yet.
        settled = asyncio.get_running_loop().create_future()
        settled.get_loop().call_soon(settled.set_result, None)
        await settled
        if self._later is not None and len(self.calls) > 1:
            return self._later
        return self._result


class FakeRegistry:
    def __init__(self, log: list[tuple[str, object]]) -> None:
        self._log = log

    def open_turn(self, turn_id: str) -> None:
        self._log.append(("open_turn", turn_id))

    def record(self, turn_id: str, result: SearchResult) -> None:
        self._log.append(("record", turn_id))

    def abandon(self, turn_id: str) -> None:
        self._log.append(("abandon", turn_id))

    def verify_chunk(self, turn_id: str, text: str, source: str = "model") -> GroundingVerdict:
        return GroundingVerdict(ok=True)


class RecordingRegistry(FakeRegistry):
    def __init__(self, log: list[tuple[str, object]]) -> None:
        super().__init__(log)
        self.verified: list[tuple[str, str, str]] = []

    def verify_chunk(self, turn_id: str, text: str, source: str = "model") -> GroundingVerdict:
        self.verified.append((turn_id, text, source))
        return GroundingVerdict(ok=True)


class TrippingRegistry(FakeRegistry):
    def __init__(self, log: list[tuple[str, object]], trip: asyncio.Event, clause: str) -> None:
        super().__init__(log)
        self._trip = trip
        self._clause = clause

    def verify_chunk(self, turn_id: str, text: str, source: str = "model") -> GroundingVerdict:
        if source == "model" and text == self._clause:
            self._trip.set()
        return GroundingVerdict(ok=True)


class FakeSpeaker:
    def __init__(
        self,
        log: list[tuple[str, object]],
        gate: asyncio.Event | None = None,
        hold_at: int = 2,
        timings: Sequence[tuple[int, int]] = (),
    ) -> None:
        self._log = log
        self._gate = gate
        self._hold_at = hold_at
        self._timings = timings
        self.utterances: list[list[str]] = []
        self.chunks: list[Chunk] = []
        self.openers: list[str] = []
        self.received = asyncio.Event()
        self.held = asyncio.Event()
        self.finished = asyncio.Event()

    async def speak_opener(self, key: str) -> None:
        self.openers.append(key)
        self._log.append(("speak_opener", key))

    async def speak(
        self, chunks: AsyncIterator[Chunk], on_play: OnPlay, on_spoken: OnSpoken
    ) -> None:
        spoken: list[str] = []
        self.utterances.append(spoken)
        try:
            async for chunk in chunks:
                spoken.append(chunk.text)
                self._log.append(("speak", chunk.text))
                index = len(self.chunks)
                self.chunks.append(chunk)
                lead_ms, audio_ms = self._timings[index] if index < len(self._timings) else (0, 0)
                await on_play(chunk, lead_ms)
                await on_spoken(chunk, lead_ms, audio_ms)
                self.received.set()
                if self._gate is not None and len(spoken) >= self._hold_at:
                    self.held.set()
                    await self._gate.wait()
                # playing takes seconds beside a check's millisecond, and this fake plays at once
                await HOPS.settled()
        except asyncio.CancelledError:
            self._log.append(("speak_cancelled", len(spoken)))
            raise
        self.finished.set()


VISUAL_PAYLOAD_TYPES = frozenset(
    {"diagram.push", "diagram.clear", "source.highlight", "app.push", "lesson.scene"}
)


def sent(log: list[tuple[str, object]], kind: str) -> list[dict[str, object]]:
    return [p for name, p in log if name == "send_json" and p["type"] == kind]


def without_seq(payload: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in payload.items() if key != "seq"}


class LoggingTransport:
    def __init__(self, log: list[tuple[str, object]]) -> None:
        self._log = log
        self.handlers: list[Callable[[dict[str, object]], None]] = []

    def flush_playout(self) -> None:
        self._log.append(("flush_playout", None))

    async def send_json(self, payload: dict[str, object]) -> None:
        self._log.append(("send_json", payload))

    def send_json_nowait(self, payload: dict[str, object]) -> bool:
        self._log.append(("send_json", payload))
        return True

    def on_json(self, handler: Callable[[dict[str, object]], None]) -> None:
        self.handlers.append(handler)


def visual_call(name: str, arguments: str, call_id: str) -> TurnChunk:
    return TurnChunk(kind="tool_call", text=arguments, tool_call_id=call_id, tool_name=name)


class HeldTransport(LoggingTransport):
    def __init__(self, log: list[tuple[str, object]]) -> None:
        super().__init__(log)
        self.held = asyncio.Event()
        self.release = asyncio.Event()

    async def send_json(self, payload: dict[str, object]) -> None:
        self._log.append(("send_json", payload))
        if payload["type"] not in VISUAL_PAYLOAD_TYPES:
            return
        self.held.set()
        await self.release.wait()


class ChannelClosed(Exception):
    pass


class ClosedTransport(LoggingTransport):
    async def send_json(self, payload: dict[str, object]) -> None:
        raise ChannelClosed()


class ClosedListeningTransport(LoggingTransport):
    async def send_json(self, payload: dict[str, object]) -> None:
        if payload["type"] == "state" and payload["state"] == "listening":
            raise ChannelClosed()
        self._log.append(("send_json", payload))


class ClosedCanvasTransport(LoggingTransport):
    async def send_json(self, payload: dict[str, object]) -> None:
        if payload["type"] in VISUAL_PAYLOAD_TYPES:
            raise ChannelClosed()
        self._log.append(("send_json", payload))


class RateLimited(Exception):
    pass


class FakeStream:
    def __init__(
        self,
        chunks: list[TurnChunk],
        log: list[tuple[str, object]],
        received: asyncio.Event,
        gate: asyncio.Event | None = None,
        holds_at: int = 0,
        close_gate: asyncio.Event | None = None,
        raises: BaseException | None = None,
        ran_out: bool = False,
    ) -> None:
        self._chunks = chunks
        self._log = log
        self._received = received
        self._gate = gate
        self._holds_at = holds_at
        self._close_gate = close_gate
        self._raises = raises
        self.iterations = 0
        self.cancels = 0
        self.yielded = 0
        self.finish_reason: str | None = None
        self.usage = None
        self.ran_out = ran_out
        self.closed = False
        self.ended = asyncio.Event()
        self.entered = asyncio.Event()
        self.held = asyncio.Event()
        self.filled = asyncio.Event()
        self.closing = asyncio.Event()

    async def _drain(self) -> AsyncIterator[TurnChunk]:
        self._log.append(("stream_open", self._received.is_set()))
        self.entered.set()
        try:
            for chunk in self._chunks:
                if self._gate is not None and self.yielded == self._holds_at:
                    self.held.set()
                    await self._gate.wait()
                self.yielded += 1
                if self.yielded == QUEUE_FULL_DELTAS:
                    self.filled.set()
                yield chunk
            if self._raises is not None:
                raise self._raises
        finally:
            self._log.append(("stream_closed", self.yielded))
            self.closed = True
            self.ended.set()
            if self._close_gate is not None:
                self.closing.set()
                await self._close_gate.wait()
                self._log.append(("stream_released", self.yielded))

    def __aiter__(self) -> AsyncIterator[TurnChunk]:
        self.iterations += 1
        return self._drain()

    async def cancel(self) -> None:
        self.cancels += 1


class FakeReasoning:
    def __init__(
        self,
        log: list[tuple[str, object]],
        chunks: list[TurnChunk],
        received: asyncio.Event,
        follow_up: list[TurnChunk] | None = None,
        gate: asyncio.Event | None = None,
        fails: str | None = None,
        holds_at: int = 0,
        close_gate: asyncio.Event | None = None,
        turns: list[list[TurnChunk]] | None = None,
        follow_up_gate: asyncio.Event | None = None,
        stream_raises: BaseException | None = None,
        scripts: Sequence[list[TurnChunk]] | None = None,
        script_gates: Sequence[asyncio.Event] | None = None,
        script_raises: BaseException | None = None,
        side: dict[str, Sequence[list[TurnChunk] | BaseException]] | None = None,
        side_gates: dict[str, Sequence[asyncio.Event | None]] | None = None,
        catch_up_gates: dict[str, asyncio.Event] | None = None,
        voice_holds: dict[int, asyncio.Event] | None = None,
        voiced: dict[str, Sequence[list[TurnChunk]]] | None = None,
        voiced_gates: dict[str, Sequence[asyncio.Event | None]] | None = None,
        verdicts: dict[str, Sequence[list[TurnChunk]]] | None = None,
        verdict_gates: dict[str, Sequence[asyncio.Event | None]] | None = None,
        label_holds: dict[int, asyncio.Event] | None = None,
        voiced_ran_out: dict[str, Sequence[bool]] | None = None,
        voiced_holds: dict[str, Sequence[int]] | None = None,
    ) -> None:
        self._log = log
        self._verdicts = {planned: deque(queued) for planned, queued in (verdicts or {}).items()}
        self._verdict_gates = {planned: deque(g) for planned, g in (verdict_gates or {}).items()}
        self._voiced = {system: deque(queued) for system, queued in (voiced or {}).items()}
        self._voiced_gates = {system: deque(g) for system, g in (voiced_gates or {}).items()}
        self._voiced_ran_out = {system: deque(r) for system, r in (voiced_ran_out or {}).items()}
        self._voiced_holds = {system: deque(h) for system, h in (voiced_holds or {}).items()}
        self.voiced_raises: dict[str, BaseException] = {}
        self.voiced: list[TurnPrompt] = []
        self.voiced_streams: list[FakeStream] = []
        self.voice_seen = asyncio.Event()
        self._catch_up_gates = catch_up_gates or {}
        self._voice_holds = voice_holds or {}
        self._label_holds = label_holds or {}
        self._turned = 0
        self._chunks = chunks
        self._stream_raises = stream_raises
        self._follow_up = follow_up if follow_up is not None else []
        self._received = received
        self._gate = gate
        self._fails = fails
        self._holds_at = holds_at
        self._close_gate = close_gate
        self._turns = deque(turns) if turns is not None else deque()
        self._follow_up_gate = follow_up_gate
        self._scripts = deque(scripts) if scripts is not None else deque()
        self._script_gates = deque(script_gates) if script_gates is not None else deque()
        self._script_raises = script_raises
        self.prompts: list[TurnPrompt] = []
        self.tools: list[list[dict] | None] = []
        self.max_tokens: list[int | None] = []
        self.tool_choices: list[str | None] = []
        self.models: list[str | None] = []
        self.efforts: list[str | None] = []
        self.streams: list[FakeStream] = []
        self.started = asyncio.Event()
        self.script_prompts: list[TurnPrompt] = []
        self.script_models: list[str | None] = []
        self.script_streams: list[FakeStream] = []
        self.scripts_open: list[int] = []
        self.script_started = asyncio.Event()
        self._side = {name: deque(queued) for name, queued in (side or {}).items()}
        self._side_gates = {name: deque(gates) for name, gates in (side_gates or {}).items()}
        self.every: list[tuple[str, TurnPrompt]] = []
        self.side_prompts: dict[str, list[TurnPrompt]] = {name: [] for name in SIDE_CALLS}
        self.side_requests: dict[str, list[dict[str, object]]] = {name: [] for name in SIDE_CALLS}
        self.side_streams: dict[str, list[FakeStream]] = {name: [] for name in SIDE_CALLS}
        self.side_seen = asyncio.Event()

    async def sided(self, name: str, count: int) -> None:
        while len(self.side_prompts[name]) < count:
            self.side_seen.clear()
            await self.side_seen.wait()

    async def voicing(self, count: int) -> None:
        while len(self.voiced_streams) < count:
            self.voice_seen.clear()
            await self.voice_seen.wait()

    async def scripted(self, count: int) -> None:
        while len(self.script_prompts) < count:
            self.script_started.clear()
            await self.script_started.wait()

    def start_turn(
        self,
        prompt: TurnPrompt,
        tools: Sequence[dict] | None = None,
        effort: str | None = None,
        max_tokens: int | None = None,
        tool_choice: str | None = None,
        model: str | None = None,
        response_format: dict | None = None,
    ) -> FakeStream:
        if response_format is not None:
            name = response_format["json_schema"]["name"]
        else:
            name = tools[0]["function"]["name"] if tools else "voice"
        self.every.append((name, prompt))
        if name in SIDE_CALLS:
            return self._side_call(name, prompt, model, effort, max_tokens, response_format)
        if prompt.system in VOICED:
            return self._voiced_call(prompt)
        if tools and tools[0]["function"]["name"] == SCRIPT_TOOL:
            self.scripts_open.append(sum(not stream.closed for stream in self.script_streams))
            self.script_prompts.append(prompt)
            self.script_models.append(model)
            self._log.append(("script", prompt.user_text))
            (this,) = [
                line.removeprefix("This scene: ")
                for line in prompt.user_text.splitlines()
                if line.startswith("This scene: ")
            ]
            if this in CATCH_UPS:
                chunks = scene_script(CATCH_UPS[this])
                gate = self._catch_up_gates.get(CATCH_UPS[this].id)
            elif self._scripts:
                chunks = self._scripts.popleft()
                gate = self._script_gates.popleft() if self._script_gates else None
            else:
                chunks, gate = [TurnChunk(kind="spoken", text="")], asyncio.Event()
            raises, self._script_raises = self._script_raises, None
            stream = FakeStream(chunks, self._log, self._received, gate, raises=raises)
            stream.finish_reason = "tool_calls" if chunks else "stop"
            self.script_streams.append(stream)
            self.script_started.set()
            return stream
        self.prompts.append(prompt)
        self.tools.append(list(tools) if tools is not None else None)
        self.max_tokens.append(max_tokens)
        self.tool_choices.append(tool_choice)
        self.models.append(model)
        self.efforts.append(effort)
        self._log.append(("start_turn", prompt.user_text))
        if prompt.user_text == self._fails:
            raise RateLimited(RATE_LIMIT_DETAIL)
        answering = bool(prompt.tool_exchange)
        labelled = None
        if answering:
            chunks = self._follow_up
        elif self._turns:
            chunks = self._turns.popleft()
            labelled = self._label_holds.get(self._turned)
            self._turned += 1
        else:
            chunks = self._chunks
        held = self._voice_holds.get(len(self.streams))
        at = 0 if held else self._holds_at
        if labelled is not None:
            held, at = labelled, 1
        stream = FakeStream(
            chunks,
            self._log,
            self._received,
            held or (self._follow_up_gate if answering else self._gate),
            at,
            None if self.streams else self._close_gate,
            self._stream_raises,
        )
        self.streams.append(stream)
        self.started.set()
        return stream

    def _voiced_call(self, prompt: TurnPrompt) -> FakeStream:
        self.voiced.append(prompt)
        self._log.append(("voiced", prompt.user_text))
        queued = self._voiced.get(prompt.system)
        gates = self._voiced_gates.get(prompt.system)
        gate = gates.popleft() if gates else None
        runs = self._voiced_ran_out.get(prompt.system)
        ran_out = runs.popleft() if runs else False
        holds = self._voiced_holds.get(prompt.system)
        holds_at = holds.popleft() if holds else 0
        lines = prompt.user_text.splitlines()
        if queued:
            chunks = queued.popleft()
        elif prompt.system == ASK_PROMPT and lines[1] in HINT_KINDS:
            chunks = spoken_chunks(HINTED)
        else:
            pending = [
                line.removeprefix("Pending question: ")
                for line in lines
                if line.startswith("Pending question: ")
            ]
            chunks = spoken_chunks(pending or VOICED[prompt.system])
        raises = self.voiced_raises.pop(prompt.system, None)
        stream = FakeStream(
            chunks, self._log, self._received, gate, holds_at, raises=raises, ran_out=ran_out
        )
        self.voiced_streams.append(stream)
        self.voice_seen.set()
        return stream

    def _side_call(
        self,
        name: str,
        prompt: TurnPrompt,
        model: str | None,
        effort: str | None,
        max_tokens: int | None,
        response_format: dict | None,
    ) -> FakeStream:
        self.side_prompts[name].append(prompt)
        self.side_requests[name].append(
            {"model": model, "effort": effort, "max_tokens": max_tokens}
        )
        self._log.append(("side", name))
        queued = self._side.get(name)
        gates = self._side_gates.get(name)
        if name == JUDGE_TOOL:
            (planned,) = [
                line.removeprefix("Planned question: ")
                for line in prompt.user_text.splitlines()
                if line.startswith("Planned question: ")
            ]
            queued, gates = self._verdicts.get(planned), self._verdict_gates.get(planned)
        reply = queued.popleft() if queued else None
        gate = gates.popleft() if gates else None
        raises = reply if isinstance(reply, BaseException) else None
        if reply is None and name == BACKGROUND_TOOL:
            # an unscripted reading fails at once, so the introduction never waits on it
            chunks = [TurnChunk(kind="spoken", text="")]
        elif reply is None and name == JUDGE_TOOL:
            chunks = verdict_call(True, True)
        elif reply is None:
            chunks, gate = [TurnChunk(kind="spoken", text="")], asyncio.Event()
        else:
            chunks = [] if raises is not None else typing.cast(list[TurnChunk], reply)
        stream = FakeStream(chunks, self._log, self._received, gate, raises=raises)
        stream.finish_reason = "stop" if response_format is not None else "tool_calls"
        self.side_streams[name].append(stream)
        self.side_seen.set()
        return stream


class PacingVad:
    def __init__(
        self,
        probabilities: list[float],
        consumed: asyncio.Event,
        drained: asyncio.Event,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self._probabilities = list(probabilities)
        self._consumed = consumed
        self._drained = drained
        self._loop = loop

    def __call__(self, frame: np.ndarray) -> float:
        probability = self._probabilities.pop(0)
        self._loop.call_soon_threadsafe(self._consumed.set)
        if not self._probabilities:
            self._loop.call_soon_threadsafe(self._drained.set)
        return probability

    def reset(self) -> None:
        return None


class PacedTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(
        self, frames: list[av.AudioFrame], pace: asyncio.Event, emitted: asyncio.Event
    ) -> None:
        super().__init__()
        self._frames = deque(frames)
        self._pace = pace
        self._emitted = emitted

    async def recv(self) -> av.AudioFrame:
        await self._pace.wait()
        self._pace.clear()
        if not self._frames:
            raise MediaStreamError
        frame = self._frames.popleft()
        self._emitted.set()
        return frame


def session_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == "tutor.session"]


def spoken_chunks(deltas: list[str]) -> list[TurnChunk]:
    return [TurnChunk(kind="spoken", text=delta) for delta in deltas]


async def test_the_reasoning_call_starts_with_no_search_ahead_of_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    deltas = [TurnChunk(kind="reasoning", text=REASONING_TEXT), *spoken_chunks(SPOKEN_DELTAS)]
    reasoning = FakeReasoning(log, deltas, speaker.received)
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert search.calls == []
    assert speaker.openers == []
    steps = [name for name, _ in log]
    assert "search_done" not in steps
    assert steps.index("open_turn") < steps.index("start_turn")
    assert ("start_turn", USER_TEXT) in log
    assert ("stream_open", False) in log
    assert [tool["function"]["name"] for tool in reasoning.tools[0]] == [
        "search_code",
        "clear_diagram",
        "highlight_source",
    ]

    prompt = reasoning.prompts[0]
    assert prompt.tool_context == []
    assert prompt.user_text == USER_TEXT
    assert SYSTEM in prompt.system
    assert SUBJECT in prompt.system
    assert speaker.utterances == [SPOKEN_CLAUSES]

    messages = session_messages(caplog)
    assert any(SPOKEN_SPAN.match(message) for message in messages)
    assert all(USER_TEXT not in message for message in messages)
    await loop.aclose()


async def test_every_played_chunk_logs_its_timing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log, timings=[(0, 2400), (1200, 1800)])
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        FakeSearch(log, found()),
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
    await loop.aclose()

    assert speaker.utterances == [SPOKEN_CLAUSES]
    first, second = (chunk.id for chunk in speaker.chunks)
    lines = [
        line
        for line in session_messages(caplog)
        if line.startswith(("chunk.played ", "turn.spoken "))
    ]
    assert lines[:2] == [
        f"chunk.played turn_id=turn-1 chunk_id={first} lead_ms=0 audio_ms=2400",
        f"chunk.played turn_id=turn-1 chunk_id={second} lead_ms=1200 audio_ms=1800",
    ]
    assert len(lines) == 3
    assert lines[2].startswith("turn.spoken turn_id=turn-1 ")


async def played_once(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> FakeSpeaker:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log, timings=[(0, 2400), (1200, 1800)])
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        FakeSearch(log, found()),
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
    await loop.aclose()
    return speaker


async def test_each_clause_logs_chunk_started_just_before_chunk_played(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    speaker = await played_once(tmp_path, caplog)

    assert speaker.utterances == [SPOKEN_CLAUSES]
    first, second = (chunk.id for chunk in speaker.chunks)
    lines = [
        line
        for line in session_messages(caplog)
        if line.startswith(("chunk.started ", "chunk.played "))
    ]
    assert lines == [
        f"chunk.started turn_id=turn-1 chunk_id={first} lead_ms=0",
        f"chunk.played turn_id=turn-1 chunk_id={first} lead_ms=0 audio_ms=2400",
        f"chunk.started turn_id=turn-1 chunk_id={second} lead_ms=1200",
        f"chunk.played turn_id=turn-1 chunk_id={second} lead_ms=1200 audio_ms=1800",
    ]
    messages = session_messages(caplog)
    for n, line in enumerate(messages):
        if line.startswith("chunk.started "):
            assert messages[n + 1].startswith("chunk.played ")


async def test_a_reply_logs_its_first_clause_once_before_its_first_chunk_started(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    speaker = await played_once(tmp_path, caplog)

    assert speaker.utterances == [SPOKEN_CLAUSES]
    lines = [
        line
        for line in session_messages(caplog)
        if line.startswith(("speak.first_clause ", "chunk.started "))
    ]
    assert lines[0] == "speak.first_clause turn_id=turn-1"
    assert [line for line in lines if line.startswith("speak.first_clause ")] == [lines[0]]
    assert len(lines) == 1 + len(SPOKEN_CLAUSES)


async def test_frames_keep_arriving_while_a_turn_is_in_flight(tmp_path: Path) -> None:
    assert BURST_FRAMES > INBOUND_CAPACITY
    pc = local_peer()
    connection = Connection(pc)
    consumed = asyncio.Event()
    drained = asyncio.Event()
    pace = asyncio.Event()
    emitted = asyncio.Event()
    finishing = asyncio.Event()
    running_loop = asyncio.get_running_loop()
    vad = PacingVad(PACED_PROBABILITIES, consumed, drained, running_loop)
    unheld = threading.Event()
    unheld.set()
    recognizer = HeldRecognizer(
        "finish", unheld, lambda: running_loop.call_soon_threadsafe(finishing.set), USER_TEXT
    )
    path = InputPath(connection, vad, recognizer)
    source = RecordingSource(path)
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    gate = asyncio.Event()
    search = FakeSearch(log, found(), gate=gate)
    reasoning = FakeReasoning(log, [SEARCH_CALL], speaker.received)
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        connection,
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())
    pc.emit("datachannel", FakeChannel())
    pc.emit("track", PacedTrack(numbered_frames(len(PACED_PROBABILITIES)), pace, emitted))

    for _ in range(LEAD_FRAMES):
        consumed.clear()
        pace.set()
        await asyncio.wait_for(consumed.wait(), HANG_GUARD_S)
    # EndOfTurn waits for a frame after finish() completes, so one burst frame carries it
    await asyncio.wait_for(finishing.wait(), HANG_GUARD_S)
    await asyncio.to_thread(recognizer.drain)
    consumed.clear()
    pace.set()
    await asyncio.wait_for(consumed.wait(), HANG_GUARD_S)
    await asyncio.wait_for(search.entered.wait(), HANG_GUARD_S)

    for _ in range(BURST_FRAMES - 1):
        emitted.clear()
        pace.set()
        await asyncio.wait_for(emitted.wait(), HANG_GUARD_S)

    assert connection.dropped_frames == 0
    await asyncio.wait_for(drained.wait(), HANG_GUARD_S)

    assert connection.dropped_frames == 0
    assert len(search.calls) == 1
    assert [name for name, _ in log if name == "speak"] == []
    endpoints = [event for event in source.seen if not isinstance(event, PartialTranscript)]
    assert endpoints == [SpeechStarted(), EndOfTurn(text=USER_TEXT), SpeechStarted()]

    gate.set()
    pace.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert connection.dropped_frames == 0
    await loop.aclose()
    await path.aclose()
    await connection.close()


async def test_aclose_cancels_a_turn_still_in_flight(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    gate = asyncio.Event()
    search = FakeSearch(log, found(), gate=gate)
    reasoning = FakeReasoning(log, [SEARCH_CALL], speaker.received)
    release = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), release])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(search.entered.wait(), HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    steps = [name for name, _ in log]
    assert "search_done" not in steps
    assert steps.index("search_cancelled") < steps.index("abandon")
    turn_ids = [turn_id for name, turn_id in log if name == "open_turn"]
    assert [turn_id for name, turn_id in log if name == "abandon"] == turn_ids
    assert "speak" not in steps
    assert len(reasoning.prompts) == 1

    release.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert "speak" not in [name for name, _ in log]
    assert len(reasoning.prompts) == 1


async def test_a_stream_with_no_spoken_chunk_is_asked_again(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(
        log,
        spoken_chunks(SPOKEN_DELTAS),
        speaker.received,
        turns=[[TurnChunk(kind="reasoning", text=REASONING_TEXT)]],
    )
    source = ScriptedSource(
        [EndOfTurn(text=USER_TEXT), speaker.finished, EndOfTurn(text=SECOND_TEXT)]
    )
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert speaker.utterances == [SPOKEN_CLAUSES, SPOKEN_CLAUSES]
    assert [prompt.user_text for prompt in reasoning.prompts] == [USER_TEXT, USER_TEXT, SECOND_TEXT]
    turn_ids = [turn_id for name, turn_id in log if name == "open_turn"]
    assert len(set(turn_ids)) == 2
    assert "abandon" not in [name for name, _ in log]
    assert search.calls == []
    await loop.aclose()


async def test_a_failing_search_in_the_model_round_is_reported_and_the_loop_keeps_running(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found(), fails=MODEL_QUERY)
    turns = [[SEARCH_CALL], spoken_chunks(SPOKEN_DELTAS)]
    reasoning = FakeReasoning(
        log, [], speaker.received, follow_up=spoken_chunks(SPOKEN_DELTAS), turns=turns
    )
    source = SerialSource([USER_TEXT, SECOND_TEXT])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    messages = session_messages(caplog)
    assert [message for message in messages if message.startswith("turn.reasoning_failed")] == [
        "turn.reasoning_failed turn_id=turn-1 error=SearchFailed"
    ]
    assert [message for message in messages if message.startswith("turn.failed")] == []
    assert search.calls == [(MODEL_QUERY, MODEL_GLOBS, tmp_path, SearchBudget())]
    assert "record" not in [name for name, _ in log]
    assert speaker.utterances == [[], SPOKEN_CLAUSES]
    assert [prompt.user_text for prompt in reasoning.prompts] == [USER_TEXT, SECOND_TEXT]
    captured = [record.getMessage() for record in caplog.records]
    assert all(USER_TEXT not in message and SECOND_TEXT not in message for message in captured)
    await loop.aclose()


async def test_a_tool_call_chunk_never_reaches_the_speaker(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    deltas = [
        TurnChunk(kind="reasoning", text=REASONING_TEXT),
        TurnChunk(
            kind="tool_call",
            text=VISUAL_ARGUMENTS,
            tool_call_id=VISUAL_CALL_ID,
            tool_name=VISUAL_TOOL,
        ),
    ]
    follow_up = [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received, follow_up=follow_up)
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert speaker.utterances == [SPOKEN_CLAUSES]
    spoken = [text for name, text in log if name == "speak"]
    assert all(VISUAL_ARGUMENTS not in str(text) for text in spoken)
    assert all(REASONING_TEXT not in str(text) for text in spoken)

    recorded = [payload for name, payload in log if name in ("open_turn", "record", "abandon")]
    assert recorded == ["turn-1"]
    assert search.calls == []

    assert len(reasoning.prompts) == 2
    exchange = reasoning.prompts[1].tool_exchange
    assert [message.role for message in exchange] == ["assistant", "tool"]
    assert exchange[0].tool_calls[0].id == VISUAL_CALL_ID
    assert exchange[1].tool_call_id == VISUAL_CALL_ID
    assert VISUAL_TOOL in exchange[1].content
    assert exchange[1].content.startswith(f"{VISUAL_TOOL}: error:")

    assert all(VISUAL_ARGUMENTS not in message for message in session_messages(caplog))
    await loop.aclose()


async def test_a_search_code_call_dispatches_one_search_and_one_follow_up(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    result = found()
    registry = RecordingRegistry(log)
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    follow_up = spoken_chunks(SPOKEN_DELTAS)
    reasoning = FakeReasoning(log, [SEARCH_CALL], speaker.received, follow_up=follow_up)
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        registry,
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert search.calls == [(MODEL_QUERY, MODEL_GLOBS, tmp_path, SearchBudget())]
    assert len(reasoning.prompts) == 2
    assert reasoning.tools == [[SEARCH_CODE_TOOL, *VOICE_VISUAL_TOOLS], None]
    assert reasoning.prompts[0].tool_context == []

    exchange = reasoning.prompts[1].tool_exchange
    assert exchange[0].tool_calls[0].id == SEARCH_CALL_ID
    assert exchange[0].tool_calls[0].function.name == "search_code"
    assert exchange[0].tool_calls[0].function.arguments == SEARCH_ARGUMENTS
    assert exchange[1].tool_call_id == SEARCH_CALL_ID
    assert exchange[1].content == result.model_dump_json()

    steps = [name for name, _ in log]
    assert steps.index("start_turn") < steps.index("search_done") < steps.index("record")
    assert [turn_id for name, turn_id in log if name == "record"] == ["turn-1"]
    lead_in = lead_in_sentence([result])
    assert speaker.utterances == [[lead_in, *SPOKEN_CLAUSES]]
    assert ("turn-1", lead_in, "lead_in") in registry.verified
    assert log.index(("record", "turn-1")) < log.index(("speak", lead_in))

    messages = session_messages(caplog)
    assert any(SEARCH_SPAN.match(message) for message in messages)
    assert all(MODEL_QUERY not in message for message in messages)
    await loop.aclose()


async def test_a_tool_round_does_not_glue_the_sentences_around_it(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    result = found()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    deltas = [
        TurnChunk(kind="spoken", text="It lives there."),
        TurnChunk(
            kind="tool_call",
            text=SEARCH_ARGUMENTS,
            tool_call_id=SEARCH_CALL_ID,
            tool_name="search_code",
        ),
    ]
    follow_up = [TurnChunk(kind="spoken", text="Diagram incoming for the pool.")]
    gate = asyncio.Event()
    reasoning = FakeReasoning(
        log, deltas, speaker.received, follow_up=follow_up, follow_up_gate=gate
    )
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    speaker.received.clear()
    await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    assert speaker.utterances == [["It lives there.", lead_in_sentence([result])]]
    gate.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert speaker.utterances == [
        ["It lives there.", lead_in_sentence([result]), "Diagram incoming for the pool."]
    ]
    await loop.aclose()


async def free_turn(
    cfg: TurnLoopConfig, chunks: list[TurnChunk], follow_up: list[TurnChunk] | None = None
) -> tuple[FakeSpeaker, FakeSearch, FakeReasoning, list[str]]:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(log, chunks, speaker.received, follow_up=follow_up)
    lines = Lines()
    watched = logging.getLogger("tutor.session")
    level = watched.level
    watched.setLevel(logging.INFO)
    watched.addHandler(lines)
    try:
        loop = TurnLoop(
            cfg,
            ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished]),
            search,
            speaker,
            LoggingTransport(log),
            reasoning,
            FakeRegistry(log),
            FakeClock(),
        )
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await loop.aclose()
    finally:
        watched.removeHandler(lines)
        watched.setLevel(level)
    return speaker, search, reasoning, lines.starting("reply.cut")


async def test_a_free_turn_stops_at_its_first_question(tmp_path: Path) -> None:
    asked = spoken_chunks(["Right. Is it A?", " And B?"])
    speaker, _, reasoning, cuts = await free_turn(concept_cfg(), asked)
    assert speaker.utterances == [["Right.", "Is it A?"]]
    assert cuts == ["reply.cut turn_id=turn-1 chars=7"]
    assert reasoning.streams[0].cancels == 1

    calling = [*asked, SEARCH_CALL, TurnChunk(kind="spoken", text=" Or C?")]
    speaker, search, reasoning, cuts = await free_turn(config(tmp_path), calling)
    assert speaker.utterances == [["Right.", "Is it A?"]]
    assert cuts == ["reply.cut turn_id=turn-1 chars=13"]
    assert search.calls == [(MODEL_QUERY, MODEL_GLOBS, tmp_path, SearchBudget())]
    assert len(reasoning.prompts) == 1

    follow_up = spoken_chunks(["Here. Is it A?", " And B?"])
    speaker, _, reasoning, cuts = await free_turn(config(tmp_path), [SEARCH_CALL], follow_up)
    assert speaker.utterances == [[lead_in_sentence([found()]), "Here.", "Is it A?"]]
    assert cuts == ["reply.cut turn_id=turn-1 chars=7"]
    assert reasoning.streams[1].cancels == 1

    asked = spoken_chunks(["Is it A?"])
    speaker, search, reasoning, cuts = await free_turn(
        config(tmp_path), [*asked, SEARCH_CALL], spoken_chunks(["Here. Is it B?"])
    )
    assert speaker.utterances == [["Is it A?"]]
    assert cuts == []
    assert search.calls == [(MODEL_QUERY, MODEL_GLOBS, tmp_path, SearchBudget())]
    assert len(reasoning.prompts) == 1


async def test_a_payload_in_the_stream_never_reaches_the_speaker(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    deltas = [
        TurnChunk(kind="spoken", text="The pool is a free list. "),
        TurnChunk(kind="spoken", text='```json\n{"type":"diagram"}\n```'),
        TurnChunk(kind="spoken", text=" The acquire path takes a slot from it."),
    ]
    reasoning = FakeReasoning(log, deltas, speaker.received)
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert speaker.utterances == [
        [
            "The pool is a free list.",
            "The acquire path takes a slot from it.",
        ]
    ]
    dropped = [m for m in session_messages(caplog) if m.startswith("turn.markup_dropped")]
    assert dropped == ["turn.markup_dropped turn_id=turn-1 fence=1"]
    await loop.aclose()


async def test_a_rate_limit_ends_the_turn_and_keeps_the_loop_running(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    deltas = [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received, fails=USER_TEXT)
    source = ScriptedSource(
        [EndOfTurn(text=USER_TEXT), speaker.finished, EndOfTurn(text=SECOND_TEXT)]
    )
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert speaker.utterances == [[], SPOKEN_CLAUSES]
    assert search.calls == []

    messages = session_messages(caplog)
    assert [message for message in messages if message.startswith("turn.reasoning_failed")] == [
        "turn.reasoning_failed turn_id=turn-1 error=RateLimited"
    ]
    assert [message for message in messages if message.startswith("turn.failed")] == []
    assert any(message.startswith("turn.spoken turn_id=turn-1 ") for message in messages)

    captured = [record.getMessage() for record in caplog.records]
    assert all(RATE_LIMIT_DETAIL not in message for message in captured)
    assert all(USER_TEXT not in message and SECOND_TEXT not in message for message in captured)
    await loop.aclose()


async def test_each_reasoning_stream_is_iterated_once(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    result = found()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    deltas = [SEARCH_CALL]
    deltas += [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    follow_up = [TurnChunk(kind="spoken", text=delta) for delta in FOLLOW_DELTAS]
    gate = asyncio.Event()
    reasoning = FakeReasoning(
        log, deltas, speaker.received, follow_up=follow_up, follow_up_gate=gate
    )
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    speaker.received.clear()
    await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    assert speaker.utterances == [CHAINED_CLAUSES[:2]]
    gate.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert [stream.iterations for stream in reasoning.streams] == [1, 1]
    assert len([name for name, _ in log if name == "start_turn"]) == 2
    assert speaker.utterances == [CHAINED_CLAUSES]
    await loop.aclose()


def turn_task(name: str = TURN_TASK) -> asyncio.Task[None]:
    turns = [task for task in asyncio.all_tasks() if task.get_name() == name]
    assert len(turns) == 1
    return turns[0]


def drain_task() -> asyncio.Task[None]:
    drains = [task for task in asyncio.all_tasks() if task.get_name() == DRAIN_TASK]
    assert len(drains) == 1
    return drains[0]


class WorkerHops:
    def __init__(self) -> None:
        self.flying = 0
        self.landed = asyncio.Event()
        self._settling: asyncio.Task[None] | None = None

    async def _settle(self) -> None:
        loop = asyncio.get_running_loop()
        # a finished hop wakes its task a loop pass later, and that task can start the next hop
        while self.flying or loop._ready:
            if self.flying:
                self.landed.clear()
                await self.landed.wait()
            else:
                # one loop pass and no clock, so nothing here waits on wall-clock time
                await asyncio.sleep(0)

    async def settled(self) -> None:
        # one poller, since two would each see the other's wake-up as work still to do
        if self._settling is None or self._settling.done():
            self._settling = asyncio.ensure_future(self._settle())
        await asyncio.shield(self._settling)


HOPS = WorkerHops()


@pytest.fixture(autouse=True)
def worker_hops(monkeypatch: pytest.MonkeyPatch) -> None:
    real = asyncio.to_thread
    hops = WorkerHops()
    monkeypatch.setitem(globals(), "HOPS", hops)

    async def counted(func: Callable[..., object], /, *args: object, **kwargs: object) -> object:
        hops.flying += 1
        try:
            return await real(func, *args, **kwargs)
        finally:
            hops.flying -= 1
            hops.landed.set()

    monkeypatch.setattr(asyncio, "to_thread", counted)


async def test_settled_waits_out_a_chain_of_worker_hops() -> None:
    release = threading.Event()
    started = asyncio.Event()
    steps: list[str] = []

    async def chain() -> None:
        started.set()
        await asyncio.to_thread(release.wait, HANG_GUARD_S)
        steps.append("first")
        await asyncio.to_thread(steps.append, "second")
        steps.append("third")

    running = asyncio.create_task(chain())
    settling = asyncio.gather(HOPS.settled(), HOPS.settled())
    await started.wait()
    assert HOPS.flying == 1 and not settling.done()
    release.set()
    await asyncio.wait_for(settling, HANG_GUARD_S)

    assert steps == ["first", "second", "third"]
    assert running.done()


async def test_settled_leaves_a_step_held_on_a_gate() -> None:
    gate = asyncio.Event()
    held = asyncio.create_task(gate.wait())

    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)

    assert not held.done()
    gate.set()
    await held


async def pull_past(source: ScriptedSource, gate: asyncio.Event) -> None:
    # the learner speaks once the checks in flight have landed; a gate holds any step a test races
    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)
    source.blocked.clear()
    gate.set()
    await asyncio.wait_for(source.blocked.wait(), HANG_GUARD_S)


async def test_a_barge_in_before_the_first_chunk_cancels_the_drain(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    deltas = [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received, gate=gate)
    release = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), release])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].entered.wait(), HANG_GUARD_S)
    drain = drain_task()

    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert drain.cancelled()
    assert reasoning.streams[0].cancels == 0
    assert speaker.utterances == [[]]
    assert ("abandon", "turn-1") in log

    release.set()
    await asyncio.wait_for(running, HANG_GUARD_S)


async def test_a_barge_in_on_a_full_spoken_queue_cancels_the_drain(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    search = FakeSearch(log, found())
    deltas = [TurnChunk(kind="spoken", text=FIRST_CLAUSE_DELTA)]
    deltas += [TurnChunk(kind="spoken", text=PADDING_DELTA) for _ in range(2 * QUEUE_FULL_DELTAS)]
    reasoning = FakeReasoning(log, deltas, speaker.received)
    release = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), release])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].filled.wait(), HANG_GUARD_S)
    drain = drain_task()

    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert drain.cancelled()
    assert reasoning.streams[0].yielded == QUEUE_FULL_DELTAS
    assert speaker.utterances == [[SPOKEN_CLAUSES[0]]]
    assert ("abandon", "turn-1") in log

    release.set()
    await asyncio.wait_for(running, HANG_GUARD_S)


async def test_speech_start_mid_synthesis_cancels_flushes_and_takes_the_next_turn(
    tmp_path: Path,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    deltas = [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received, gate=gate, holds_at=3)
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [EndOfTurn(text=USER_TEXT), barge, SpeechStarted(), resume, EndOfTurn(text=SECOND_TEXT)]
    )
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    drain = drain_task()
    assert speaker.utterances == [[SPOKEN_CLAUSES[0]]]
    turn = turn_task()

    log.append(("barge", None))
    await pull_past(source, barge)
    gate.set()
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)

    assert turn.cancelled()
    assert drain.cancelled()
    assert reasoning.streams[0].cancels == 0
    steps = [name for name, _ in log]
    (sync,) = sent(log, "lesson.sync")
    assert log.index(("send_json", sync)) < steps.index("flush_playout")
    assert (
        steps.index("barge")
        < steps.index("flush_playout")
        < steps.index("stream_closed")
        < steps.index("speak_cancelled")
        < log.index(("abandon", "turn-1"))
    )
    assert ("stream_closed", 3) in log
    assert speaker.utterances == [[SPOKEN_CLAUSES[0]]]
    assert ("open_turn", "turn-2") not in log

    resume.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert log.index(("abandon", "turn-1")) < log.index(("open_turn", "turn-2"))
    assert speaker.utterances == [[SPOKEN_CLAUSES[0]], SPOKEN_CLAUSES]
    assert [entry for entry in log if entry[0] == "speak_cancelled"] == [("speak_cancelled", 1)]
    await loop.aclose()


async def test_speech_start_with_no_utterance_in_flight_still_flushes_playout(
    tmp_path: Path,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    source = ScriptedSource([SpeechStarted(), EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    steps = [name for name, _ in log]
    assert steps.index("flush_playout") < steps.index("open_turn") < steps.index("speak")
    assert "abandon" not in steps
    assert "speak_cancelled" not in steps
    assert search.calls == []
    assert speaker.utterances == [SPOKEN_CLAUSES]
    await loop.aclose()


async def test_a_clause_past_the_chunker_at_speech_start_is_never_spoken(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    result = found_many()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    follow_up = spoken_chunks(SPOKEN_DELTAS)
    reasoning = FakeReasoning(log, [SEARCH_CALL], speaker.received, follow_up=follow_up)
    trip = asyncio.Event()
    registry = TrippingRegistry(log, trip, SPOKEN_CLAUSES[0])
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), trip, SpeechStarted()])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        registry,
        FakeClock(),
        pace=HeldPace(),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert SPOKEN_CLAUSES[0] not in [text for name, text in log if name == "speak"]
    assert speaker.utterances == [[lead_in_sentence([result])]]
    steps = [name for name, _ in log]
    assert steps.index("flush_playout") < log.index(("abandon", "turn-1"))
    await loop.aclose()


async def test_a_second_speech_start_during_cancellation_is_idempotent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    close_gate = asyncio.Event()
    deltas = [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    reasoning = FakeReasoning(
        log, deltas, speaker.received, gate=gate, holds_at=3, close_gate=close_gate
    )
    barge = asyncio.Event()
    second = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [
            EndOfTurn(text=USER_TEXT),
            barge,
            SpeechStarted(),
            second,
            SpeechStarted(),
            resume,
            EndOfTurn(text=SECOND_TEXT),
        ]
    )
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())

        await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
        await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
        turn = turn_task()

        await pull_past(source, barge)
        steps = [name for name, _ in log]
        assert steps.count("flush_playout") == 1
        await asyncio.wait_for(reasoning.streams[0].closing.wait(), HANG_GUARD_S)
        assert ("stream_closed", 3) in log

        await pull_past(source, second)
        steps = [name for name, _ in log]
        assert steps.count("flush_playout") == 2
        assert steps.count("speak_cancelled") == 1
        assert steps.count("abandon") == 0

        close_gate.set()
        await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
        assert turn.cancelled()
        assert ("stream_released", 3) in log
        assert [name for name, _ in log].count("abandon") == 1

        hold.set()
        gate.set()
        resume.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    steps = [name for name, _ in log]
    assert steps.count("flush_playout") == 2
    assert steps.count("speak_cancelled") == 1
    assert steps.count("abandon") == 1
    assert log.index(("abandon", "turn-1")) < log.index(("open_turn", "turn-2"))
    assert speaker.utterances == [[SPOKEN_CLAUSES[0]], SPOKEN_CLAUSES]
    messages = session_messages(caplog)
    assert [message for message in messages if message.startswith("turn.failed")] == []
    await loop.aclose()


async def test_aclose_during_cancellation_lets_the_turn_finish_its_cleanup(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    close_gate = asyncio.Event()
    deltas = spoken_chunks(SPOKEN_DELTAS)
    reasoning = FakeReasoning(
        log, deltas, speaker.received, gate=gate, holds_at=3, close_gate=close_gate
    )
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), barge, SpeechStarted(), resume])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())

        await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
        await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
        turn = turn_task()

        await pull_past(source, barge)
        await asyncio.wait_for(reasoning.streams[0].closing.wait(), HANG_GUARD_S)
        assert ("stream_closed", 3) in log
        assert [name for name, _ in log].count("abandon") == 0

        closing = asyncio.create_task(loop.aclose())
        close_gate.set()
        await asyncio.wait_for(closing, HANG_GUARD_S)

        assert turn.cancelled()
        assert [name for name, _ in log].count("abandon") == 1
        assert ("stream_released", 3) in log
        messages = session_messages(caplog)
        assert [message for message in messages if message.startswith("turn.failed")] == []

        resume.set()
        await asyncio.wait_for(running, HANG_GUARD_S)


async def test_a_cancelled_turns_tool_results_do_not_ground_the_next_turn(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    first = found()
    second = found(UNGROUNDED_PATH)
    registry = TurnRegistry()
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold)
    search = FakeSearch(log, first, later=second)
    follow_up = spoken_chunks(PATH_DELTAS)
    reasoning = FakeReasoning(log, [SEARCH_CALL], speaker.received, follow_up=follow_up)
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [EndOfTurn(text=USER_TEXT), barge, SpeechStarted(), resume, EndOfTurn(text=SECOND_TEXT)]
    )
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        registry,
        FakeClock(),
    )
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())

        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
        assert registry.known("turn-1", Position(path=GROUNDED_PATH, line=24))
        turn = turn_task()

        await pull_past(source, barge)
        hold.set()
        await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
        assert turn.cancelled()
        assert not registry.known("turn-1", Position(path=GROUNDED_PATH, line=24))

        resume.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert not registry.known("turn-2", Position(path=GROUNDED_PATH, line=24))
    assert registry.known("turn-2", Position(path=UNGROUNDED_PATH, line=24))
    assert speaker.utterances == [
        [lead_in_sentence([first]), PATH_CLAUSES[0]],
        [lead_in_sentence([second]), PATH_CLAUSES[1], PATH_CLAUSES[2]],
    ]
    messages = session_messages(caplog)
    assert "turn.chunk_withheld turn_id=turn-2 source=model ungrounded=1" in messages
    await loop.aclose()


@pytest.mark.parametrize("arguments", BAD_ARGUMENT_BODIES)
async def test_unusable_search_code_arguments_answer_the_call_without_searching(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, arguments: str
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    deltas = [
        TurnChunk(
            kind="tool_call",
            text=arguments,
            tool_call_id=SEARCH_CALL_ID,
            tool_name="search_code",
        )
    ]
    follow_up = [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received, follow_up=follow_up)
    source = ScriptedSource(
        [EndOfTurn(text=USER_TEXT), speaker.finished, EndOfTurn(text=SECOND_TEXT)]
    )
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert search.calls == []
    assert "record" not in [name for name, _ in log]

    assert len(reasoning.prompts) == 4
    exchange = reasoning.prompts[1].tool_exchange
    assert exchange[0].tool_calls[0].id == SEARCH_CALL_ID
    assert exchange[1].tool_call_id == SEARCH_CALL_ID
    assert exchange[1].content == BAD_ARGUMENTS

    assert speaker.utterances == [SPOKEN_CLAUSES, SPOKEN_CLAUSES]
    spoken = [text for name, text in log if name == "speak"]
    assert all(arguments not in str(text) for text in spoken)

    messages = session_messages(caplog)
    assert [message for message in messages if message.startswith("turn.failed")] == []
    assert [message for message in messages if message.startswith("turn.reasoning_failed")] == []
    assert all(arguments not in message for message in messages)
    await loop.aclose()


async def test_a_tool_call_missing_its_id_is_dropped_from_the_exchange(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    result = found()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    deltas = [
        TurnChunk(kind="tool_call", text=TRUNCATED_ARGUMENTS, tool_name="search_code"),
        TurnChunk(
            kind="tool_call",
            text=SEARCH_ARGUMENTS,
            tool_call_id=SEARCH_CALL_ID,
            tool_name="search_code",
        ),
    ]
    follow_up = [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received, follow_up=follow_up)
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert search.calls == [(MODEL_QUERY, MODEL_GLOBS, tmp_path, SearchBudget())]

    assert len(reasoning.prompts) == 2
    exchange = reasoning.prompts[1].tool_exchange
    assert [call.id for call in exchange[0].tool_calls] == [SEARCH_CALL_ID]
    assert [message.tool_call_id for message in exchange[1:]] == [SEARCH_CALL_ID]
    assert exchange[1].content == result.model_dump_json()

    assert speaker.utterances == [[lead_in_sentence([result])] + SPOKEN_CLAUSES]
    spoken = [text for name, text in log if name == "speak"]
    assert all(TRUNCATED_ARGUMENTS not in str(text) for text in spoken)

    messages = session_messages(caplog)
    assert "turn.tool_call_incomplete turn_id=turn-1" in messages
    assert [message for message in messages if message.startswith("turn.failed")] == []
    assert [message for message in messages if message.startswith("turn.reasoning_failed")] == []
    await loop.aclose()


async def test_a_lone_tool_call_missing_its_id_skips_the_follow_up(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    deltas = [TurnChunk(kind="tool_call", text=TRUNCATED_ARGUMENTS, tool_name="search_code")]
    deltas += [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received)
    source = ScriptedSource(
        [EndOfTurn(text=USER_TEXT), speaker.finished, EndOfTurn(text=SECOND_TEXT)]
    )
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert [prompt.user_text for prompt in reasoning.prompts] == [USER_TEXT, SECOND_TEXT]
    assert reasoning.tools == [
        [SEARCH_CODE_TOOL, *VOICE_VISUAL_TOOLS],
        [SEARCH_CODE_TOOL, *VOICE_VISUAL_TOOLS],
    ]
    assert search.calls == []

    assert speaker.utterances == [SPOKEN_CLAUSES, SPOKEN_CLAUSES]
    spoken = [text for name, text in log if name == "speak"]
    assert all(TRUNCATED_ARGUMENTS not in str(text) for text in spoken)

    messages = session_messages(caplog)
    assert [message for message in messages if message.startswith("turn.tool_call_incomplete")] == [
        "turn.tool_call_incomplete turn_id=turn-1",
        "turn.tool_call_incomplete turn_id=turn-2",
    ]
    assert [message for message in messages if message.startswith("turn.failed")] == []
    assert [message for message in messages if message.startswith("turn.reasoning_failed")] == []
    await loop.aclose()


async def test_a_visual_tool_call_reaches_the_channel_before_the_sentence_that_follows_it(
    tmp_path: Path,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    deltas = [visual_call("clear_diagram", CLEAR_ARGUMENTS, VISUAL_CALL_ID)]
    reasoning = FakeReasoning(log, deltas, speaker.received, follow_up=spoken_chunks(SPOKEN_DELTAS))
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    pushes = sent(log, "diagram.clear")
    assert [without_seq(payload) for payload in pushes] == [CLEAR_PAYLOAD]
    assert log.index(("send_json", pushes[0])) < log.index(("speak", SPOKEN_CLAUSES[0]))
    assert reasoning.prompts[1].tool_exchange[1].content == "clear_diagram: sent"
    assert [tool["function"]["name"] for tool in reasoning.tools[0]] == [
        "search_code",
        "clear_diagram",
        "highlight_source",
    ]
    assert reasoning.tools[1] is None
    assert speaker.utterances == [SPOKEN_CLAUSES]
    assert search.calls == []
    await loop.aclose()


async def test_a_payload_on_a_cancelled_turn_is_never_sent(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    result = found()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    gate = asyncio.Event()
    deltas = [
        visual_call("clear_diagram", CLEAR_ARGUMENTS, VISUAL_CALL_ID),
        TurnChunk(kind="spoken", text=SPOKEN_DELTAS[0]),
    ]
    reasoning = FakeReasoning(log, deltas, speaker.received, gate=gate, holds_at=1)
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), barge, SpeechStarted(), resume])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    turn = turn_task()
    drain = drain_task()

    await pull_past(source, barge)
    gate.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)

    assert turn.cancelled()
    assert drain.cancelled()
    assert sent(log, "diagram.clear") == []
    assert len(reasoning.prompts) == 1
    assert ("abandon", "turn-1") in log

    resume.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await loop.aclose()


async def test_a_barge_in_during_a_push_sends_nothing_further(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    result = found()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    deltas = [
        visual_call("clear_diagram", CLEAR_ARGUMENTS, VISUAL_CALL_ID),
        visual_call("clear_diagram", CLEAR_ARGUMENTS, "call-visual-2"),
    ]
    reasoning = FakeReasoning(log, deltas, speaker.received, follow_up=spoken_chunks(SPOKEN_DELTAS))
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), barge, SpeechStarted(), resume])
    transport = HeldTransport(log)
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        transport,
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(transport.held.wait(), HANG_GUARD_S)
    turn = turn_task()
    drain = drain_task()

    await pull_past(source, barge)
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)

    assert turn.cancelled()
    assert drain.cancelled()
    assert len(sent(log, "diagram.clear")) == 1
    assert len(reasoning.prompts) == 1
    assert ("abandon", "turn-1") in log
    steps = [name for name, _ in log]
    assert steps.index("flush_playout") < log.index(("abandon", "turn-1"))

    resume.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await loop.aclose()


async def test_grounding_reaches_the_channel_before_a_highlight_and_an_ungrounded_one_is_an_error_string(
    tmp_path: Path,
) -> None:
    log: list[tuple[str, object]] = []
    result = found()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    deltas = [
        SEARCH_CALL,
        visual_call("highlight_source", GROUNDED_HIGHLIGHT, VISUAL_CALL_ID),
        visual_call("highlight_source", UNGROUNDED_HIGHLIGHT, "call-visual-2"),
    ]
    reasoning = FakeReasoning(log, deltas, speaker.received, follow_up=spoken_chunks(SPOKEN_DELTAS))
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        TurnRegistry(),
        FakeClock(),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert [without_seq(payload) for payload in sent(log, "source.highlight")] == [
        {"type": "source.highlight", "path": GROUNDED_PATH, "start_line": 24, "end_line": 24}
    ]
    exchange = reasoning.prompts[1].tool_exchange
    assert [message.content for message in exchange[1:]] == [
        result.model_dump_json(),
        "highlight_source: sent",
        f"highlight_source: error: ungrounded highlight {UNGROUNDED_PATH!r}:30",
    ]
    assert speaker.utterances == [[lead_in_sentence([result])] + SPOKEN_CLAUSES]
    await loop.aclose()


async def test_a_transport_error_in_a_push_ends_the_drain_and_the_next_turn_is_taken(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    deltas = [visual_call("clear_diagram", CLEAR_ARGUMENTS, VISUAL_CALL_ID)]
    reasoning = FakeReasoning(log, deltas, speaker.received, follow_up=spoken_chunks(SPOKEN_DELTAS))
    source = SerialSource([USER_TEXT, SECOND_TEXT])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        ClosedCanvasTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    messages = session_messages(caplog)
    assert "turn.reasoning_failed turn_id=turn-1 error=ChannelClosed" in messages
    assert "turn.reasoning_failed turn_id=turn-2 error=ChannelClosed" in messages
    assert [prompt.user_text for prompt in reasoning.prompts] == [USER_TEXT, SECOND_TEXT]
    assert speaker.utterances == [[], []]
    await loop.aclose()


async def test_a_push_diagram_in_the_voice_stream_is_unrouted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    deltas = [visual_call("push_diagram", DIAGRAM_ARGUMENTS, VISUAL_CALL_ID)]
    reasoning = FakeReasoning(log, deltas, speaker.received, follow_up=spoken_chunks(SPOKEN_DELTAS))
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    exchange = reasoning.prompts[1].tool_exchange
    assert exchange[1].content == "push_diagram is not available in this turn"
    assert not any(sent(log, kind) for kind in VISUAL_PAYLOAD_TYPES)
    assert "turn.tool_unrouted turn_id=turn-1 tool=push_diagram" in session_messages(caplog)
    assert speaker.utterances == [SPOKEN_CLAUSES]
    await loop.aclose()


async def test_the_tool_round_carries_its_own_token_cap_and_the_follow_up_the_default(
    tmp_path: Path,
) -> None:
    log: list[tuple[str, object]] = []
    result = found()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    deltas = [SEARCH_CALL]
    reasoning = FakeReasoning(log, deltas, speaker.received, follow_up=spoken_chunks(SPOKEN_DELTAS))
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    cfg = config(tmp_path)
    loop = TurnLoop(
        cfg,
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert reasoning.max_tokens == [cfg.tool_round_max_tokens, None]
    await loop.aclose()


async def test_an_ungrounded_chunk_is_withheld_from_the_speaker(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    result = found()
    registry = TurnRegistry()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    follow_up = spoken_chunks(PATH_DELTAS)
    reasoning = FakeReasoning(log, [SEARCH_CALL], speaker.received, follow_up=follow_up)
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        registry,
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert speaker.utterances == [[lead_in_sentence([result]), PATH_CLAUSES[0], PATH_CLAUSES[2]]]

    messages = session_messages(caplog)
    assert "turn.chunk_withheld turn_id=turn-1 source=model ungrounded=1" in messages
    assert all(UNGROUNDED_PATH not in message for message in messages)
    await loop.aclose()


async def test_a_bare_count_is_withheld_from_the_speaker(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    result = found()
    registry = TurnRegistry()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    follow_up = spoken_chunks(COUNT_DELTAS)
    reasoning = FakeReasoning(log, [SEARCH_CALL], speaker.received, follow_up=follow_up)
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        registry,
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert speaker.utterances == [[lead_in_sentence([result]), LINE_CLAUSES[0]]]

    messages = session_messages(caplog)
    assert "turn.chunk_withheld turn_id=turn-1 source=model ungrounded=1" in messages
    await loop.aclose()


async def test_a_recorded_position_reaches_the_speaker_unchanged(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    result = found()
    registry = TurnRegistry()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    follow_up = spoken_chunks(LINE_DELTAS)
    reasoning = FakeReasoning(log, [SEARCH_CALL], speaker.received, follow_up=follow_up)
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        registry,
        FakeClock(),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert speaker.utterances == [[lead_in_sentence([result])] + LINE_CLAUSES]
    await loop.aclose()


async def test_last_turns_position_does_not_authorize_this_turn(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    first = found()
    second = found(UNGROUNDED_PATH)
    registry = TurnRegistry()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, first, later=second)
    follow_up = spoken_chunks(PATH_DELTAS)
    reasoning = FakeReasoning(log, [SEARCH_CALL], speaker.received, follow_up=follow_up)
    source = ScriptedSource(
        [EndOfTurn(text=USER_TEXT), speaker.finished, EndOfTurn(text=SECOND_TEXT)]
    )
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        registry,
        FakeClock(),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert speaker.utterances == [
        [lead_in_sentence([first]), PATH_CLAUSES[0], PATH_CLAUSES[2]],
        [lead_in_sentence([second]), PATH_CLAUSES[1], PATH_CLAUSES[2]],
    ]
    await loop.aclose()


async def test_a_lead_in_the_gate_cannot_reparse_is_withheld(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    result = found(UNPARSEABLE_PATH)
    registry = TurnRegistry()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    follow_up = spoken_chunks(SPOKEN_DELTAS)
    reasoning = FakeReasoning(log, [SEARCH_CALL], speaker.received, follow_up=follow_up)
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        registry,
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert lead_in_sentence([result]) not in [text for name, text in log if name == "speak"]
    assert speaker.utterances == [SPOKEN_CLAUSES]

    messages = session_messages(caplog)
    assert "turn.chunk_withheld turn_id=turn-1 source=lead_in ungrounded=1" in messages
    assert all(UNPARSEABLE_PATH not in message for message in messages)
    await loop.aclose()


async def test_a_tool_result_answering_an_abandoned_turn_reaches_nobody(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    registry = TurnRegistry()
    speaker = FakeSpeaker(log)
    gate = asyncio.Event()
    search = FakeSearch(log, found(UNGROUNDED_PATH), gate=gate)
    deltas = [SEARCH_CALL]
    follow_up = [TurnChunk(kind="spoken", text=delta) for delta in PATH_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received, follow_up=follow_up)
    release = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), release])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        registry,
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(search.held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    gate.set()
    release.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert len(search.calls) == 1
    assert ("search_cancelled", MODEL_QUERY) in log
    assert ("search_done", MODEL_QUERY) not in log
    assert not registry.known("turn-1", Position(path=UNGROUNDED_PATH, line=24))
    assert not registry.known("turn-1", Position(path=UNGROUNDED_PATH))
    assert speaker.utterances == [[]]
    assert PATH_CLAUSES[1] not in [text for name, text in log if name == "speak"]


async def test_a_line_number_split_across_the_cut_never_reaches_the_speaker(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    registry = TurnRegistry()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    deltas = [TurnChunk(kind="spoken", text=delta) for delta in SPLIT_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received)
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        registry,
        FakeClock(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    clauses, remainder = split_clauses("".join(SPLIT_DELTAS), 40)
    spoken = [text for name, text in log if name == "speak"]
    assert clauses + [remainder] == SPLIT_CLAUSES
    assert speaker.utterances == [SPLIT_CLAUSES[:2]]
    assert all(str(SPLIT_LINE) not in chunk for chunk in spoken)

    messages = session_messages(caplog)
    assert "turn.chunk_withheld turn_id=turn-1 source=model ungrounded=1" in messages
    await loop.aclose()


async def test_a_stage_waits_out_the_gap_and_stops_once_the_model_speaks(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    result = found_many()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result, later=found())
    gate = asyncio.Event()
    follow_up = spoken_chunks(SPOKEN_DELTAS)
    reasoning = FakeReasoning(
        log, [SEARCH_CALL], speaker.received, follow_up=follow_up, follow_up_gate=gate
    )
    source = ScriptedSource(
        [EndOfTurn(text=USER_TEXT), speaker.finished, EndOfTurn(text=SECOND_TEXT)]
    )
    pace = HeldPace()
    cfg = config(tmp_path)
    loop = TurnLoop(
        cfg,
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
        pace=pace,
    )
    running = asyncio.create_task(loop.run())
    lead_in = lead_in_sentence([result])
    stages = list(lead_in_stages(result))

    await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)
    stagers = [task for task in asyncio.all_tasks() if task.get_name() == STAGER_TASK]
    assert len(stagers) == 1
    assert speaker.utterances == [[lead_in]]
    assert search.calls == [(MODEL_QUERY, MODEL_GLOBS, tmp_path, SearchBudget())]
    assert pace.waits == [cfg.stage_gap_ms / 1000]

    speaker.received.clear()
    pace.release_once()
    await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)
    assert speaker.utterances == [[lead_in, stages[0]]]
    assert pace.waits == [cfg.stage_gap_ms / 1000] * 2
    assert not stagers[0].done()

    gate.set()
    await asyncio.wait_for(speaker.finished.wait(), HANG_GUARD_S)
    assert stagers[0].done()
    assert stagers[0].cancelled()

    pace.release_once()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert pace.waits == [cfg.stage_gap_ms / 1000] * 2
    assert speaker.utterances == [
        [lead_in, stages[0], *SPOKEN_CLAUSES],
        [lead_in_sentence([found()]), *SPOKEN_CLAUSES],
    ]
    await loop.aclose()


async def test_every_stage_is_verified_as_a_lead_in_chunk_on_the_turn(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    result = found_many()
    registry = RecordingRegistry(log)
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    gate = asyncio.Event()
    follow_up = spoken_chunks(SPOKEN_DELTAS)
    reasoning = FakeReasoning(
        log, [SEARCH_CALL], speaker.received, follow_up=follow_up, follow_up_gate=gate
    )
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    pace = HeldPace()
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        registry,
        FakeClock(),
        pace=pace,
    )
    running = asyncio.create_task(loop.run())
    stages = list(lead_in_stages(result))

    for _ in stages[:2]:
        await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)
        speaker.received.clear()
        pace.release_once()
        await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    gate.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    lead_in = lead_in_sentence([result])
    assert speaker.utterances == [[lead_in, *stages[:2], *SPOKEN_CLAUSES]]
    assert ("turn-1", lead_in, "lead_in") in registry.verified
    for sentence in stages[:2]:
        assert ("turn-1", sentence, "lead_in") in registry.verified
    sources = {source for _, text, source in registry.verified if text in stages}
    assert sources == {"lead_in"}
    assert [source for _, text, source in registry.verified if text in SPOKEN_CLAUSES] == [
        "model",
        "model",
    ]
    await loop.aclose()


async def test_a_stage_never_lends_its_path_to_the_model_stream(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    result = found_many()
    registry = TurnRegistry()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    gate = asyncio.Event()
    follow_up = spoken_chunks(CARRY_DELTAS)
    reasoning = FakeReasoning(
        log, [SEARCH_CALL], speaker.received, follow_up=follow_up, follow_up_gate=gate
    )
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    pace = HeldPace()
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        registry,
        FakeClock(),
        pace=pace,
    )
    running = asyncio.create_task(loop.run())
    stages = list(lead_in_stages(result))

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        for _ in stages[:2]:
            await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)
            speaker.received.clear()
            pace.release_once()
            await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
        gate.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert UNGROUNDED_PATH in stages[1]
    assert speaker.utterances == [[lead_in_sentence([result]), *stages[:2], *CARRY_CLAUSES]]
    assert CARRY_DELTAS[0].strip() not in [text for name, text in log if name == "speak"]
    messages = session_messages(caplog)
    assert "turn.chunk_withheld turn_id=turn-1 source=model ungrounded=1" in messages
    assert [message for message in messages if message.startswith("turn.stage")] == [
        "turn.stage turn_id=turn-1 n=1",
        "turn.stage turn_id=turn-1 n=2",
        "turn.stage turn_id=turn-1 n=3",
    ]
    await loop.aclose()


async def test_the_first_spoken_chunk_mid_stage_rides_the_turns_one_iterator(
    tmp_path: Path,
) -> None:
    log: list[tuple[str, object]] = []
    result = found_many()
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, result)
    gate = asyncio.Event()
    follow_up = spoken_chunks(SPOKEN_DELTAS)
    reasoning = FakeReasoning(
        log, [SEARCH_CALL], speaker.received, follow_up=follow_up, follow_up_gate=gate
    )
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    pace = HeldPace()
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
        pace=pace,
    )
    running = asyncio.create_task(loop.run())
    stages = list(lead_in_stages(result))

    for _ in stages[:2]:
        await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)
        speaker.received.clear()
        pace.release_once()
        await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)
    gate.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert len(speaker.utterances) == 1
    assert speaker.utterances == [[lead_in_sentence([result]), *stages[:2], *SPOKEN_CLAUSES]]
    assert len([entry for entry in log if entry[0] == "speak"]) == 3 + len(SPOKEN_CLAUSES)
    await loop.aclose()


async def test_a_stalled_speaker_holds_the_next_stage_back(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    result = found_many()
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold)
    search = FakeSearch(log, result)
    gate = asyncio.Event()
    follow_up = spoken_chunks(SPOKEN_DELTAS)
    reasoning = FakeReasoning(
        log, [SEARCH_CALL], speaker.received, follow_up=follow_up, follow_up_gate=gate
    )
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    pace = HeldPace(log)
    cfg = config(tmp_path)
    loop = TurnLoop(
        cfg,
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
        pace=pace,
    )
    running = asyncio.create_task(loop.run())
    lead_in = lead_in_sentence([result])
    stages = list(lead_in_stages(result))

    await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)
    speaker.received.clear()
    pace.release_once()
    await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    assert speaker.utterances == [[lead_in, stages[0]]]

    log.append(("gate_released", None))
    hold.set()
    await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)

    assert pace.waits == [cfg.stage_gap_ms / 1000] * 2
    paces = [i for i, entry in enumerate(log) if entry[0] == "pace"]
    assert log.index(("speak", stages[0])) < log.index(("gate_released", None)) < paces[1]

    gate.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert pace.waits == [cfg.stage_gap_ms / 1000] * 2
    assert speaker.utterances == [[lead_in, stages[0], *SPOKEN_CLAUSES]]
    await loop.aclose()


def speculative(root: Path) -> TurnLoopConfig:
    cfg = TurnLoopConfig(
        system=SYSTEM,
        subject=SUBJECT,
        root=root,
        speculative_reasoning=True,
        planned=False,
        builder=BUILDER,
    )
    assert cfg.speculative_reasoning
    return cfg


def speculation_task() -> asyncio.Task[None]:
    tasks = [task for task in asyncio.all_tasks() if task.get_name() == SPECULATION_TASK]
    assert len(tasks) == 1
    return tasks[0]


def spoken_spans(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [message for message in session_messages(caplog) if message.startswith("turn.spoken")]


async def test_partials_are_ignored_with_speculation_off(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    deltas = [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received)
    endpoint = asyncio.Event()
    source = ScriptedSource(
        [
            PartialTranscript(text=PARTIAL_TEXT),
            endpoint,
            EndOfTurn(text=USER_TEXT),
            speaker.finished,
        ]
    )
    cfg = config(tmp_path)
    assert cfg.speculative_reasoning is False
    loop = TurnLoop(
        cfg,
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(source.blocked.wait(), HANG_GUARD_S)
    log.remove(("send_json", {"type": "lesson.attach", "epoch": 1, "seq": 1}))
    assert search.calls == []
    assert reasoning.prompts == []
    assert log == []

    await pull_past(source, endpoint)
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert search.calls == []
    assert [entry for entry in log if entry[0] == "start_turn"] == [("start_turn", USER_TEXT)]
    assert speaker.utterances == [SPOKEN_CLAUSES]
    await loop.aclose()


async def test_a_partial_issues_the_request_and_a_matching_final_reuses_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received, gate=gate)
    endpoint = asyncio.Event()
    source = ScriptedSource(
        [
            PartialTranscript(text=""),
            PartialTranscript(text=PARTIAL_TEXT),
            endpoint,
            EndOfTurn(text=USER_TEXT),
            speaker.finished,
        ]
    )
    loop = TurnLoop(
        speculative(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())

        await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
        await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
        assert search.calls == []
        assert [entry for entry in log if entry[0] == "start_turn"] == [
            ("start_turn", PARTIAL_TEXT)
        ]
        assert ("stream_open", False) in log
        assert reasoning.streams[0].iterations == 1
        assert reasoning.prompts[0].tool_context == []
        assert speaker.openers == []
        assert speaker.utterances == []

        await pull_past(source, endpoint)
        assert [entry for entry in log if entry[0] == "start_turn"] == [
            ("start_turn", PARTIAL_TEXT)
        ]

        gate.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert search.calls == []
    assert [entry for entry in log if entry[0] == "start_turn"] == [("start_turn", PARTIAL_TEXT)]
    assert reasoning.streams[-1].iterations == 1
    assert speaker.openers == []
    assert speaker.utterances == [SPOKEN_CLAUSES]
    assert [entry for entry in log if entry[0] == "open_turn"] == [("open_turn", TURN_TASK)]
    assert "record" not in [name for name, _ in log]
    assert "abandon" not in [name for name, _ in log]
    assert len(spoken_spans(caplog)) == 1
    messages = session_messages(caplog)
    assert all(PARTIAL_TEXT not in message for message in messages)
    await loop.aclose()


async def test_a_speculated_reply_drops_a_filler_sentence(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    gate = asyncio.Event()
    deltas = ["Got it, ", "good question. ", *SPOKEN_DELTAS]
    reasoning = FakeReasoning(log, spoken_chunks(deltas), speaker.received, gate=gate)
    endpoint = asyncio.Event()
    source = ScriptedSource(
        [
            PartialTranscript(text=PARTIAL_TEXT),
            endpoint,
            EndOfTurn(text=USER_TEXT),
            speaker.finished,
        ]
    )
    loop = TurnLoop(
        speculative(tmp_path),
        source,
        FakeSearch(log, found()),
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
        await pull_past(source, endpoint)
        gate.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert [entry for entry in log if entry[0] == "start_turn"] == [("start_turn", PARTIAL_TEXT)]
    assert speaker.utterances == [SPOKEN_CLAUSES]
    cuts = [m for m in session_messages(caplog) if m.startswith("said.cut")]
    assert cuts == ["said.cut turn_id=turn-1 kind=filler"]
    await loop.aclose()


CUT_FILLER = "Got it,\nthat's the 'reader' part. "


async def cut_lines(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, captions: CaptionLog | None
) -> list[str]:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    gate = asyncio.Event()
    deltas = [*SPOKEN_DELTAS[:2], CUT_FILLER, *SPOKEN_DELTAS[2:]]
    reasoning = FakeReasoning(log, spoken_chunks(deltas), speaker.received, gate=gate)
    endpoint = asyncio.Event()
    source = ScriptedSource(
        [
            PartialTranscript(text=PARTIAL_TEXT),
            endpoint,
            EndOfTurn(text=USER_TEXT),
            speaker.finished,
        ]
    )
    loop = TurnLoop(
        speculative(tmp_path),
        source,
        FakeSearch(log, found()),
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
        captions=captions,
    )
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
        await pull_past(source, endpoint)
        gate.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
    await loop.aclose()
    if captions is not None:
        await captions.aclose()
    assert speaker.utterances == [SPOKEN_CLAUSES]
    return [m for m in session_messages(caplog) if m.startswith("said.cut")]


async def test_a_cut_line_logs_the_cut_sentence(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cuts = await cut_lines(tmp_path, caplog, CaptionLog(tmp_path / "captions.jsonl"))

    assert cuts == [f"said.cut turn_id=turn-1 kind=filler text={CUT_FILLER!r}"]
    assert "\n" not in cuts[0]


async def test_a_speculative_round_carries_no_visual_tools(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received, gate=gate)
    endpoint = asyncio.Event()
    source = ScriptedSource(
        [
            PartialTranscript(text=""),
            PartialTranscript(text=PARTIAL_TEXT),
            endpoint,
            EndOfTurn(text=USER_TEXT),
            speaker.finished,
        ]
    )
    loop = TurnLoop(
        speculative(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await pull_past(source, endpoint)
    gate.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert reasoning.tools == [[SEARCH_CODE_TOOL]]
    assert search.calls == []
    assert not any(sent(log, kind) for kind in VISUAL_PAYLOAD_TYPES)
    assert speaker.utterances == [SPOKEN_CLAUSES]
    await loop.aclose()


async def test_a_later_partial_cancels_and_reissues_the_request(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    deltas = [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received, gate=gate)
    longer = asyncio.Event()
    endpoint = asyncio.Event()
    source = ScriptedSource(
        [
            PartialTranscript(text=FIRST_PARTIAL),
            longer,
            PartialTranscript(text=PARTIAL_TEXT),
            endpoint,
            EndOfTurn(text=USER_TEXT),
            speaker.finished,
        ]
    )
    loop = TurnLoop(
        speculative(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())

        await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
        await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
        first = speculation_task()
        reasoning.started.clear()

        await pull_past(source, longer)
        await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
        await asyncio.wait_for(reasoning.streams[1].held.wait(), HANG_GUARD_S)

        assert first.cancelled()
        assert reasoning.streams[0].cancels == 0
        assert [entry for entry in log if entry[0] == "start_turn"] == [
            ("start_turn", FIRST_PARTIAL),
            ("start_turn", PARTIAL_TEXT),
        ]
        opens = [i for i, entry in enumerate(log) if entry == ("open_turn", TURN_TASK)]
        assert len(opens) == 2
        assert log.index(("stream_closed", 0)) < log.index(("abandon", TURN_TASK)) < opens[1]
        assert [name for name, _ in log].count("abandon") == 1
        assert speaker.utterances == []

        await pull_past(source, endpoint)
        gate.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert [name for name, _ in log].count("start_turn") == 2
    assert reasoning.streams[-1].iterations == 1
    assert speaker.utterances == [SPOKEN_CLAUSES]
    assert search.calls == []
    assert [name for name, _ in log].count("abandon") == 1
    assert len(spoken_spans(caplog)) == 1
    await loop.aclose()


async def test_a_mismatching_final_discards_the_speculation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    deltas = [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received, gate=gate)
    endpoint = asyncio.Event()
    source = ScriptedSource(
        [
            PartialTranscript(text=PARTIAL_TEXT),
            endpoint,
            EndOfTurn(text=SECOND_TEXT),
            speaker.finished,
        ]
    )
    loop = TurnLoop(
        speculative(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())

        await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
        await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
        speculation = speculation_task()
        reasoning.started.clear()

        await pull_past(source, endpoint)
        await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
        gate.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert speculation.cancelled()
    assert reasoning.streams[0].cancels == 0
    assert [entry for entry in log if entry[0] == "start_turn"] == [
        ("start_turn", PARTIAL_TEXT),
        ("start_turn", SECOND_TEXT),
    ]
    opens = [i for i, entry in enumerate(log) if entry == ("open_turn", TURN_TASK)]
    assert len(opens) == 2
    assert (
        log.index(("stream_closed", 0))
        < log.index(("abandon", TURN_TASK))
        < opens[1]
        < log.index(("start_turn", SECOND_TEXT))
    )
    assert [name for name, _ in log].count("abandon") == 1
    assert search.calls == []
    assert speaker.utterances == [SPOKEN_CLAUSES]
    assert len(spoken_spans(caplog)) == 1
    await loop.aclose()


async def test_speech_start_cancels_the_speculation(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    deltas = [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received, gate=gate)
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [
            PartialTranscript(text=PARTIAL_TEXT),
            barge,
            SpeechStarted(),
            resume,
            EndOfTurn(text=USER_TEXT),
            speaker.finished,
        ]
    )
    loop = TurnLoop(
        speculative(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    speculation = speculation_task()
    reasoning.started.clear()

    await pull_past(source, barge)
    await asyncio.wait_for(asyncio.wait([speculation]), HANG_GUARD_S)
    assert speculation.cancelled()
    assert reasoning.streams[0].cancels == 0
    steps = [name for name, _ in log]
    assert steps.index("flush_playout") < steps.index("stream_closed") < steps.index("abandon")
    assert speaker.utterances == []

    await pull_past(source, resume)
    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    gate.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert [entry for entry in log if entry[0] == "start_turn"] == [
        ("start_turn", PARTIAL_TEXT),
        ("start_turn", USER_TEXT),
    ]
    assert log.index(("abandon", TURN_TASK)) < log.index(("start_turn", USER_TEXT))
    assert speaker.utterances == [SPOKEN_CLAUSES]
    assert search.calls == []
    await loop.aclose()


async def test_aclose_cancels_a_speculation_in_flight(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    deltas = [TurnChunk(kind="spoken", text=delta) for delta in SPOKEN_DELTAS]
    reasoning = FakeReasoning(log, deltas, speaker.received, gate=gate)
    release = asyncio.Event()
    source = ScriptedSource([PartialTranscript(text=PARTIAL_TEXT), release])
    loop = TurnLoop(
        speculative(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    speculation = speculation_task()

    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speculation.cancelled()
    assert ("stream_closed", 0) in log
    assert reasoning.streams[0].cancels == 0
    assert ("abandon", TURN_TASK) in log
    assert speaker.openers == []
    assert speaker.utterances == []

    release.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert speaker.utterances == []
    assert search.calls == []
    assert [name for name, _ in log].count("start_turn") == 1


async def test_a_failed_speculation_is_reported_and_the_final_starts_its_own_call(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(
        log, spoken_chunks(SPOKEN_DELTAS), speaker.received, fails=PARTIAL_TEXT
    )
    endpoint = asyncio.Event()
    source = ScriptedSource(
        [
            PartialTranscript(text=PARTIAL_TEXT),
            endpoint,
            EndOfTurn(text=USER_TEXT),
            speaker.finished,
        ]
    )
    loop = TurnLoop(
        speculative(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())

        await asyncio.wait_for(source.blocked.wait(), HANG_GUARD_S)
        assert [entry for entry in log if entry[0] == "start_turn"] == [
            ("start_turn", PARTIAL_TEXT)
        ]
        assert speaker.utterances == []

        await pull_past(source, endpoint)
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert search.calls == []
    assert [entry for entry in log if entry[0] == "start_turn"] == [
        ("start_turn", PARTIAL_TEXT),
        ("start_turn", USER_TEXT),
    ]
    assert speaker.utterances == [SPOKEN_CLAUSES]
    messages = session_messages(caplog)
    assert [message for message in messages if message.startswith("turn.speculation_failed")] == [
        "turn.speculation_failed turn_id=turn-1 error=RateLimited"
    ]
    assert [message for message in messages if message.startswith("turn.failed")] == []
    assert len(spoken_spans(caplog)) == 1
    captured = [record.getMessage() for record in caplog.records]
    assert all(PARTIAL_TEXT not in message for message in captured)
    assert all(RATE_LIMIT_DETAIL not in message for message in captured)
    await loop.aclose()


async def test_a_claimed_speculation_that_fails_ends_the_turn_as_a_reasoning_failure(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    gate = asyncio.Event()
    search = FakeSearch(log, found(), gate=gate, fails=MODEL_QUERY)
    turns = [[SEARCH_CALL], spoken_chunks(SPOKEN_DELTAS)]
    reasoning = FakeReasoning(
        log, [], speaker.received, follow_up=spoken_chunks(SPOKEN_DELTAS), turns=turns
    )
    endpoint = asyncio.Event()
    second = asyncio.Event()
    source = ScriptedSource(
        [
            PartialTranscript(text=PARTIAL_TEXT),
            endpoint,
            EndOfTurn(text=USER_TEXT),
            second,
            EndOfTurn(text=SECOND_TEXT),
            speaker.finished,
        ]
    )
    loop = TurnLoop(
        speculative(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())

        await asyncio.wait_for(search.held.wait(), HANG_GUARD_S)
        speculation = speculation_task()

        await pull_past(source, endpoint)
        turn = turn_task()
        assert speaker.openers == []
        assert speaker.utterances == [[]]

        gate.set()
        await asyncio.wait_for(asyncio.wait([speculation, turn]), HANG_GUARD_S)
        assert not turn.cancelled()
        assert turn.exception() is None
        assert isinstance(speculation.exception(), SearchFailed)
        assert speaker.utterances == [[]]
        assert len(reasoning.prompts) == 1
        assert [entry for entry in log if entry[0] in ("open_turn", "record", "abandon")] == [
            ("open_turn", TURN_TASK)
        ]

        await pull_past(source, second)
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert search.calls == [(MODEL_QUERY, MODEL_GLOBS, tmp_path, SearchBudget())]
    assert speaker.utterances == [[], SPOKEN_CLAUSES]
    assert [prompt.user_text for prompt in reasoning.prompts] == [PARTIAL_TEXT, SECOND_TEXT]
    messages = session_messages(caplog)
    assert [message for message in messages if message.startswith("turn.reasoning_failed")] == [
        "turn.reasoning_failed turn_id=turn-1 error=SearchFailed"
    ]
    assert [message for message in messages if message.startswith("turn.failed")] == []
    assert [message for message in messages if message.startswith("turn.speculation_failed")] == []
    assert len(spoken_spans(caplog)) == 2
    captured = [record.getMessage() for record in caplog.records]
    assert all(PARTIAL_TEXT not in message for message in captured)
    await loop.aclose()


def states(log: list[tuple[str, object]]) -> list[str]:
    return [str(payload["state"]) for payload in sent(log, "state")]


def captioned(log: list[tuple[str, object]], text: str) -> int:
    return log.index(("send_json", next(c for c in sent(log, "caption") if c["text"] == text)))


def states_between(log: list[tuple[str, object]], earlier: str, later: str) -> list[str]:
    return states(log[captioned(log, earlier) : captioned(log, later)])


async def test_a_concept_turn_makes_one_call_with_no_tools_and_no_search() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    source = SerialSource([CONCEPT_TEXT])
    loop = TurnLoop(
        concept_cfg(),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert search.calls == []
    assert speaker.openers == []
    assert reasoning.tools == [None]
    prompt = reasoning.prompts[0]
    assert prompt.tool_context == []
    assert prompt.user_text == CONCEPT_TEXT
    assert "Subject: PPO" in prompt.system
    assert f"Starting from: {STARTING_FROM}" in prompt.system
    assert speaker.utterances == [SPOKEN_CLAUSES]
    assert ("open_turn", "turn-1") in log
    await loop.aclose()


async def test_a_concept_turn_sends_thinking_then_speaking_then_listening() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log, timings=[(700, 2400)])
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    source = SerialSource([CONCEPT_TEXT])
    loop = TurnLoop(
        concept_cfg(),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        SetClock(),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert [without_seq(p) for p in sent(log, "state")] == [
        {"type": "state", "state": state, "interrupted": False, "lead_ms": lead_ms}
        for state, lead_ms in (("thinking", 0), ("speaking", 700), ("listening", 0))
    ]
    speaking = log.index(("send_json", sent(log, "state")[1]))
    assert log.index(("speak", SPOKEN_CLAUSES[0])) < speaking < captioned(log, SPOKEN_CLAUSES[0])
    await loop.aclose()


async def test_chunk_ids_rise_by_one_across_turns() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    source = SerialSource([CONCEPT_TEXT, "why clip"])
    loop = TurnLoop(
        concept_cfg(),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert speaker.chunks == [
        Chunk(1, SPOKEN_CLAUSES[0]),
        Chunk(2, SPOKEN_CLAUSES[1]),
        Chunk(3, SPOKEN_CLAUSES[0]),
        Chunk(4, SPOKEN_CLAUSES[1]),
    ]
    await loop.aclose()


async def test_every_spoken_clause_is_captioned_once_it_reaches_the_playout() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    source = SerialSource([CONCEPT_TEXT])
    loop = TurnLoop(
        concept_cfg(),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    captions = sent(log, "caption")
    assert [p["text"] for p in captions] == SPOKEN_CLAUSES
    for caption in captions:
        assert caption["turn_id"] == "turn-1"
        assert caption["lead_ms"] == 0
        assert log.index(("speak", caption["text"])) < log.index(("send_json", caption))
    await loop.aclose()


async def test_the_learner_text_reaches_the_channel_before_the_call() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    source = SerialSource([CONCEPT_TEXT])
    loop = TurnLoop(
        concept_cfg(),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    transcript = {"type": "transcript", "turn_id": "turn-1", "text": CONCEPT_TEXT, "seq": 2}
    assert sent(log, "transcript") == [transcript]
    assert log.index(("send_json", transcript)) < log.index(("start_turn", CONCEPT_TEXT))
    await loop.aclose()


async def captioned_run(
    tmp_path: Path, texts: list[str]
) -> tuple[list[dict[str, object]], list[tuple[str, object]]]:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    captions = CaptionLog(tmp_path / "captions.jsonl")
    loop = TurnLoop(
        concept_cfg(),
        SerialSource(texts),
        FakeSearch(log, found()),
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        captions=captions,
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)
    await loop.aclose()
    await captions.aclose()

    lines = (tmp_path / "captions.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines], log


async def test_a_learner_turn_and_its_reply_are_saved_as_the_page_saw_them(tmp_path: Path) -> None:
    rows, log = await captioned_run(tmp_path, [CONCEPT_TEXT])

    shown = [("tutor", c["turn_id"], c["text"]) for c in sent(log, "caption")]
    assert [c[2] for c in shown] == SPOKEN_CLAUSES
    assert [(r["who"], r["turn_id"], r["text"]) for r in rows] == [
        ("learner", "turn-1", CONCEPT_TEXT),
        *shown,
    ]


async def test_a_lead_text_is_never_saved_as_the_learner(tmp_path: Path) -> None:
    rows, log = await captioned_run(tmp_path, [GO_ON_TEXT, CONCEPT_TEXT])

    learner = [(r["turn_id"], r["text"]) for r in rows if r["who"] == "learner"]
    assert learner == [("turn-2", CONCEPT_TEXT)]
    assert [(r["turn_id"], r["text"]) for r in rows if r["who"] == "tutor"] == [
        (c["turn_id"], c["text"]) for c in sent(log, "caption")
    ]


async def test_speech_on_the_end_of_turn_frame_keeps_the_learner_words() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    source = ScriptedSource([EndOfTurn(text="one"), SpeechStarted(), EndOfTurn(text="two")])
    loop = TurnLoop(
        concept_cfg(),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert [without_seq(p) for p in sent(log, "transcript")] == [
        {"type": "transcript", "turn_id": "turn-1", "text": "one"},
        {"type": "transcript", "turn_id": "turn-2", "text": "two"},
    ]
    assert ("open_turn", "turn-1") not in log
    assert [p["turn_id"] for p in sent(log, "caption")] == ["turn-2"] * len(SPOKEN_CLAUSES)
    (prompt,) = reasoning.prompts
    assert Message(role="user", content="one") in prompt.history
    await loop.aclose()


async def test_the_second_turn_carries_the_first_in_its_history() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    source = SerialSource([CONCEPT_TEXT, "why clip"])
    loop = TurnLoop(
        concept_cfg(),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert reasoning.prompts[0].history == []
    assert reasoning.prompts[1].history == [
        Message(role="user", content=CONCEPT_TEXT),
        Message(role="assistant", content=" ".join(SPOKEN_CLAUSES)),
    ]
    await loop.aclose()


async def test_history_is_bounded_by_the_config() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    source = SerialSource([CONCEPT_TEXT, "two", "three"])
    loop = TurnLoop(
        concept_cfg().model_copy(update={"history_turns": 1}),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert reasoning.prompts[2].history == [
        Message(role="user", content="two"),
        Message(role="assistant", content=" ".join(SPOKEN_CLAUSES)),
    ]
    await loop.aclose()


async def test_a_cancelled_concept_turn_keeps_what_was_spoken_and_ends_listening() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    deltas = spoken_chunks(SPOKEN_DELTAS)
    reasoning = FakeReasoning(log, deltas, speaker.received, gate=gate, holds_at=3)
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [EndOfTurn(text=CONCEPT_TEXT), barge, SpeechStarted(), resume, EndOfTurn(text="two")]
    )
    loop = TurnLoop(
        concept_cfg(),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    drain = drain_task()
    assert speaker.utterances == [[SPOKEN_CLAUSES[0]]]
    turn = turn_task()

    log.append(("barge", None))
    await pull_past(source, barge)
    gate.set()
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)

    assert turn.cancelled()
    assert drain.cancelled()
    steps = [name for name, _ in log]
    assert (
        steps.index("barge")
        < steps.index("flush_playout")
        < steps.index("stream_closed")
        < steps.index("speak_cancelled")
        < log.index(("abandon", "turn-1"))
    )
    assert states(log) == ["thinking", "speaking", "listening"]
    assert ("open_turn", "turn-2") not in log

    resume.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert reasoning.prompts[1].history[1].content == SPOKEN_CLAUSES[0]
    assert speaker.utterances == [[SPOKEN_CLAUSES[0]], SPOKEN_CLAUSES]
    assert states(log) == ["thinking", "speaking", "listening"] * 2
    await loop.aclose()


async def test_only_the_barged_listening_state_is_marked_interrupted() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    deltas = spoken_chunks(SPOKEN_DELTAS)
    reasoning = FakeReasoning(log, deltas, speaker.received, gate=gate, holds_at=3)
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [EndOfTurn(text=CONCEPT_TEXT), barge, SpeechStarted(), resume, EndOfTurn(text="two")]
    )
    loop = TurnLoop(
        concept_cfg(),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    turn = turn_task()

    await pull_past(source, barge)
    gate.set()
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)

    assert turn.cancelled()
    assert [(p["state"], p["interrupted"]) for p in sent(log, "state")] == [
        ("thinking", False),
        ("speaking", False),
        ("listening", True),
    ]

    resume.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert [p["interrupted"] for p in sent(log, "state")] == [
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    await loop.aclose()


async def test_listening_waits_for_the_last_chunk_to_sound() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, timings=[(0, 2400), (300, 4000)])
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    clock = SetClock()
    loop = TurnLoop(
        concept_cfg(),
        SerialSource([CONCEPT_TEXT]),
        FakeSearch(log, found()),
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        clock,
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    clock.now += 1.5
    hold.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert [(p["state"], p["lead_ms"]) for p in sent(log, "state")] == [
        ("thinking", 0),
        ("speaking", 0),
        ("listening", 4300 - 1500),
    ]
    await loop.aclose()


async def test_thinking_waits_for_audio_still_to_play() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, timings=[(0, 2400), (300, 4000)])
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    clock = SetClock()
    loop = TurnLoop(
        concept_cfg(),
        SerialSource([CONCEPT_TEXT, "why clip"]),
        FakeSearch(log, found()),
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        clock,
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    clock.now += 1.5
    hold.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert [(p["state"], p["lead_ms"]) for p in sent(log, "state")][2:4] == [
        ("listening", 4300 - 1500),
        ("thinking", 4300 - 1500),
    ]
    await loop.aclose()


async def test_an_interrupted_listening_state_carries_no_lead() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, timings=[(0, 2400), (300, 4000)])
    gate = asyncio.Event()
    reasoning = FakeReasoning(
        log, spoken_chunks(SPOKEN_DELTAS), speaker.received, gate=gate, holds_at=3
    )
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=CONCEPT_TEXT), barge, SpeechStarted(), resume])
    loop = TurnLoop(
        concept_cfg(),
        source,
        FakeSearch(log, found()),
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        SetClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    turn = turn_task()
    await pull_past(source, barge)
    gate.set()
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)

    assert turn.cancelled()
    assert [(p["state"], p["interrupted"], p["lead_ms"]) for p in sent(log, "state")] == [
        ("thinking", False, 0),
        ("speaking", False, 0),
        ("listening", True, 0),
    ]
    resume.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await loop.aclose()


async def test_thinking_after_a_barge_in_carries_no_lead() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, timings=[(0, 2400), (300, 4000)])
    gate = asyncio.Event()
    reasoning = FakeReasoning(
        log, spoken_chunks(SPOKEN_DELTAS), speaker.received, gate=gate, holds_at=3
    )
    barge = asyncio.Event()
    answered = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [
            EndOfTurn(text=CONCEPT_TEXT),
            barge,
            SpeechStarted(),
            answered,
            EndOfTurn(text=SECOND_TEXT),
            resume,
        ]
    )
    loop = TurnLoop(
        concept_cfg(),
        source,
        FakeSearch(log, found()),
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        SetClock(),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    turn = turn_task()
    await pull_past(source, barge)
    gate.set()
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    await pull_past(source, answered)
    await asyncio.wait_for(asyncio.wait([turn_task("turn-2")]), HANG_GUARD_S)

    assert [(p["state"], p["interrupted"], p["lead_ms"]) for p in sent(log, "state")][2:4] == [
        ("listening", True, 0),
        ("thinking", False, 0),
    ]
    resume.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await loop.aclose()


async def test_a_failed_listening_push_on_a_cancelled_turn_keeps_the_cancellation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    deltas = spoken_chunks(SPOKEN_DELTAS)
    reasoning = FakeReasoning(log, deltas, speaker.received, gate=gate, holds_at=3)
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [EndOfTurn(text=CONCEPT_TEXT), barge, SpeechStarted(), resume, EndOfTurn(text="two")]
    )
    loop = TurnLoop(
        concept_cfg(),
        source,
        search,
        speaker,
        ClosedListeningTransport(log),
        reasoning,
        FakeRegistry(log),
    )
    with caplog.at_level(logging.WARNING, logger="tutor.session"):
        running = asyncio.create_task(loop.run())

        await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
        await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
        await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
        drain = drain_task()
        turn = turn_task()

        await pull_past(source, barge)
        gate.set()
        hold.set()
        await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)

        assert turn.cancelled()
        assert drain.cancelled()
        messages = session_messages(caplog)
        assert "turn.state_push_failed turn_id=turn-1 error=ChannelClosed" in messages
        assert not [message for message in messages if message.startswith("turn.failed")]
        assert ("abandon", "turn-1") in log

        resume.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
    await loop.aclose()


async def test_a_turn_without_a_folder_speaks_bare_numbers_and_withholds_paths(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(log, spoken_chunks(CONCEPT_DELTAS), speaker.received)
    source = SerialSource([CONCEPT_TEXT])
    loop = TurnLoop(
        concept_cfg(),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        TurnRegistry(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert speaker.utterances == [[CONCEPT_CLAUSES[0]]]
    withheld = [m for m in session_messages(caplog) if m.startswith("turn.chunk_withheld")]
    assert withheld == ["turn.chunk_withheld turn_id=turn-1 source=model ungrounded=1"]
    await loop.aclose()


async def test_a_turn_with_a_folder_still_withholds_a_bare_number(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(log, spoken_chunks(CONCEPT_DELTAS), speaker.received)
    source = SerialSource([CONCEPT_TEXT])
    loop = TurnLoop(
        config(tmp_path),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        TurnRegistry(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert speaker.utterances == [[]]
    withheld = [m for m in session_messages(caplog) if m.startswith("turn.chunk_withheld")]
    assert withheld == [
        "turn.chunk_withheld turn_id=turn-1 source=model ungrounded=2",
        "turn.chunk_withheld turn_id=turn-1 source=model ungrounded=1",
    ]
    await loop.aclose()


async def test_a_cancelled_turns_listening_push_yields_to_the_next_turn() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    close_gate = asyncio.Event()
    deltas = spoken_chunks(SPOKEN_DELTAS)
    reasoning = FakeReasoning(
        log, deltas, speaker.received, gate=gate, holds_at=3, close_gate=close_gate
    )
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [EndOfTurn(text=CONCEPT_TEXT), barge, SpeechStarted(), resume, EndOfTurn(text="two")]
    )
    loop = TurnLoop(
        concept_cfg(),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    turn = turn_task()

    await pull_past(source, barge)
    await asyncio.wait_for(reasoning.streams[0].closing.wait(), HANG_GUARD_S)
    assert not turn.done()
    assert states(log) == ["thinking", "speaking"]

    speaker.received.clear()
    resume.set()
    await asyncio.wait_for(speaker.received.wait(), HANG_GUARD_S)
    assert len(reasoning.streams) == 2
    assert ("open_turn", "turn-2") in log
    assert not turn.done()
    assert states(log) == ["thinking", "speaking", "listening", "thinking", "speaking"]

    close_gate.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    assert turn.cancelled()
    gate.set()
    hold.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert [(p["state"], p["interrupted"]) for p in sent(log, "state")] == [
        ("thinking", False),
        ("speaking", False),
        ("listening", True),
        ("thinking", False),
        ("speaking", False),
        ("listening", False),
    ]
    await loop.aclose()


async def test_a_transport_error_on_a_state_push_ends_the_turn_and_the_next_is_taken(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    source = SerialSource([CONCEPT_TEXT, "two"])
    loop = TurnLoop(
        concept_cfg(),
        source,
        search,
        speaker,
        ClosedTransport(log),
        reasoning,
        FakeRegistry(log),
    )

    with caplog.at_level(logging.ERROR, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    messages = session_messages(caplog)
    assert "turn.failed turn_id=turn-1 error=ChannelClosed" in messages
    assert "turn.failed turn_id=turn-2 error=ChannelClosed" in messages
    await loop.aclose()


async def test_a_partial_with_no_folder_starts_a_speculation_with_no_tools() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    search = FakeSearch(log, found())
    gate = asyncio.Event()
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received, gate=gate)
    endpoint = asyncio.Event()
    source = ScriptedSource(
        [
            PartialTranscript(text=CONCEPT_PARTIAL),
            endpoint,
            EndOfTurn(text=CONCEPT_TEXT),
            speaker.finished,
        ]
    )
    loop = TurnLoop(
        concept_cfg().model_copy(update={"speculative_reasoning": True}),
        source,
        search,
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    assert CONCEPT_TEXT.startswith(CONCEPT_PARTIAL)
    assert [
        task.get_name() for task in asyncio.all_tasks() if task.get_name() == SPECULATION_TASK
    ] == [SPECULATION_TASK]

    await pull_past(source, endpoint)
    gate.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert search.calls == []
    assert len(reasoning.prompts) == 1
    assert reasoning.tools == [None]
    assert reasoning.prompts[0].tool_context == []
    assert reasoning.prompts[0].user_text == CONCEPT_PARTIAL
    assert [entry for entry in log if entry[0] == "open_turn"] == [("open_turn", TURN_TASK)]
    assert speaker.utterances == [SPOKEN_CLAUSES]
    await loop.aclose()


FOUR_STEPS = DESCENT.replace(
    "step 2: arrive d then write m\nstep 3: descend d over clause",
    "step 2: arrive d\nstep 3: write m\nstep 4: descend d over clause",
)


def built_scene(scene_id: str, say: list[str] | None = None) -> BuiltScene:
    lines = say if say is not None else [f"say {n}" for n in range(1, 4)]
    return BuiltScene(scene_id=scene_id, version=1, say=lines, script=DESCENT, data=descent_data())


def adopt_built(loop: TurnLoop, plan: LessonPlan) -> None:
    loop._lesson.adopt(plan)
    loop._lesson.built = {scene.id: built_scene(scene.id) for scene in plan.scenes}


def four_step_scene(scene_id: str) -> BuiltScene:
    script = parse_script(FOUR_STEPS)
    assert isinstance(script, Script), script
    data, problems = compile_scene(script, CARDS, THEME)
    assert data is not None, problems
    say = [f"say {n}" for n in range(1, 5)]
    return BuiltScene(scene_id=scene_id, version=1, say=say, script=FOUR_STEPS, data=data)


FIVE_STEPS = DESCENT.replace(
    "step 1: draw ax; draw f\nstep 2: arrive d then write m\nstep 3: descend d over clause",
    "step 1: draw ax\nstep 2: draw f\nstep 3: arrive d\nstep 4: write m\nstep 5: descend d over clause",
)


def stepped_scene(scene_id: str, steps: int) -> BuiltScene:
    if steps == 3:
        return built_scene(scene_id)
    if steps == 4:
        return four_step_scene(scene_id)
    script = parse_script(FIVE_STEPS)
    assert isinstance(script, Script), script
    data, problems = compile_scene(script, CARDS, THEME)
    assert data is not None, problems
    say = [f"say {n}" for n in range(1, 6)]
    return BuiltScene(scene_id=scene_id, version=1, say=say, script=FIVE_STEPS, data=data)


class BuildCall(typing.NamedTuple):
    reasoning: object
    subject: str
    profile: str
    scene: Scene
    previous: BuiltScene | None
    error: str
    settings: BuilderSettings
    figures: list[Figure] | None = None
    check_figures: bool = True


class FakeBuild:
    def __init__(
        self,
        log: list[tuple[str, object]],
        results: dict[str, list[BuiltScene | str | BaseException]] | None = None,
        gates: Sequence[asyncio.Event] | None = None,
        answers: bool = True,
        per_step: bool = False,
        holds: dict[str, asyncio.Event] | None = None,
    ) -> None:
        self._log = log
        self._results = {key: deque(queued) for key, queued in (results or {}).items()}
        self._gates = deque(gates) if gates is not None else deque()
        self._holds = holds or {}
        self._answers = answers
        self._per_step = per_step
        self.calls: list[BuildCall] = []
        self.held: list[asyncio.Event] = []
        self.ended: list[bool] = []
        self.started = asyncio.Event()

    async def __call__(
        self,
        reasoning: object,
        subject: str,
        profile: str,
        scene: Scene,
        previous: BuiltScene | None,
        error: str = "",
        *,
        settings: BuilderSettings,
        figures: list[Figure] | None = None,
        check_figures: bool = True,
    ) -> BuiltScene | str:
        n = len(self.calls)
        self.calls.append(
            BuildCall(
                reasoning,
                subject,
                profile,
                scene,
                previous,
                error,
                settings,
                figures,
                check_figures,
            )
        )
        self.held.append(asyncio.Event())
        self.ended.append(False)
        self._log.append(("build", scene.id))
        self.started.set()
        gate = self._gates.popleft() if self._gates else None
        gate = self._holds.get(scene.id, gate)
        if not self._answers:
            gate = asyncio.Event()
        try:
            if gate is not None:
                self.held[n].set()
                await gate.wait()
        finally:
            self.ended[n] = True
        queued = self._results.get(scene.id)
        if queued:
            result = queued.popleft()
        elif self._per_step:
            result = stepped_scene(scene.id, len(scene.steps))
        else:
            result = built_scene(scene.id)
        if isinstance(result, BaseException):
            raise result
        return result


def pushed(log: list[tuple[str, object]]) -> list[str]:
    return [str(payload["scene_id"]) for payload in sent(log, "lesson.scene")]


def builds(build: FakeBuild, scene_id: str) -> list[BuildCall]:
    return [call for call in build.calls if call.scene.id == scene_id]


def concept_loop(
    log: list[tuple[str, object]],
    source: InputPath,
    speaker: FakeSpeaker,
    reasoning: FakeReasoning,
    cfg: TurnLoopConfig | None = None,
    transport: LoggingTransport | None = None,
    build: FakeBuild | None = None,
    pace: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> TurnLoop:
    return TurnLoop(
        cfg if cfg is not None else concept_cfg(),
        source,
        FakeSearch(log, found()),
        speaker,
        transport if transport is not None else LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        pace=pace,
        build=build if build is not None else FakeBuild(log),
    )


TYPED_TEXT = "why clip"
BAD_CLIENT_MESSAGES: list[dict[str, object]] = [
    {"type": "say", "text": ""},
    {"type": "say"},
    {"type": "shout", "text": "x"},
    {"type": "say", "text": "x" * 4001},
]


class ExclusiveSpeaker(FakeSpeaker):
    def __init__(self, log: list[tuple[str, object]], gate: asyncio.Event) -> None:
        super().__init__(log, gate=gate, hold_at=1)
        self.in_flight = False

    async def speak(
        self, chunks: AsyncIterator[Chunk], on_play: OnPlay, on_spoken: OnSpoken
    ) -> None:
        if self.in_flight:
            raise RuntimeError("an utterance is already in flight")
        self.in_flight = True
        try:
            await super().speak(chunks, on_play, on_spoken)
        finally:
            self.in_flight = False


async def test_a_typed_say_dispatches_a_turn_like_an_end_of_turn() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    transport = LoggingTransport(log)
    hold = asyncio.Event()
    source = ScriptedSource([hold])
    loop = concept_loop(log, source, speaker, reasoning, transport=transport)
    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(source.blocked.wait(), HANG_GUARD_S)

    transport.handlers[0]({"type": "say", "text": CONCEPT_TEXT})
    await asyncio.wait_for(speaker.finished.wait(), HANG_GUARD_S)
    hold.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert ("start_turn", CONCEPT_TEXT) in log
    assert speaker.utterances == [SPOKEN_CLAUSES]
    assert [without_seq(p) for p in sent(log, "transcript")] == [
        {"type": "transcript", "turn_id": "turn-1", "text": CONCEPT_TEXT}
    ]
    assert states(log) == ["thinking", "speaking", "listening"]
    await loop.aclose()


async def test_a_typed_say_while_speaking_interrupts_first() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    gate = asyncio.Event()
    reasoning = FakeReasoning(
        log, spoken_chunks(SPOKEN_DELTAS), speaker.received, gate=gate, holds_at=3
    )
    transport = LoggingTransport(log)
    end = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=CONCEPT_TEXT), end])
    loop = concept_loop(log, source, speaker, reasoning, transport=transport)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    turn = turn_task()
    assert speaker.utterances == [[SPOKEN_CLAUSES[0]]]

    transport.handlers[0]({"type": "say", "text": SECOND_TEXT})
    second = turn_task("turn-2")
    gate.set()
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn, second]), HANG_GUARD_S)

    assert turn.cancelled()
    assert log.index(("flush_playout", None)) < log.index(("abandon", "turn-1"))
    assert speaker.utterances == [[SPOKEN_CLAUSES[0]], SPOKEN_CLAUSES]
    assert [prompt.user_text for prompt in reasoning.prompts] == [CONCEPT_TEXT, SECOND_TEXT]
    end.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await loop.aclose()


async def test_a_typed_say_clears_the_page_first() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    gate = asyncio.Event()
    reasoning = FakeReasoning(
        log, spoken_chunks(SPOKEN_DELTAS), speaker.received, gate=gate, holds_at=3
    )
    transport = LoggingTransport(log)
    end = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=CONCEPT_TEXT), end])
    loop = concept_loop(log, source, speaker, reasoning, transport=transport)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    turn = turn_task()

    transport.handlers[0]({"type": "say", "text": SECOND_TEXT})
    second = turn_task("turn-2")
    gate.set()
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn, second]), HANG_GUARD_S)
    end.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    interrupted = [p for p in sent(log, "state") if p["interrupted"]]
    assert [(p["state"], p["interrupted"], p["lead_ms"]) for p in interrupted] == [
        ("listening", True, 0)
    ]
    (typed,) = [p for p in sent(log, "transcript") if p["turn_id"] == "turn-2"]
    cleared = log.index(("send_json", interrupted[0]))
    assert captioned(log, SPOKEN_CLAUSES[0]) < cleared < log.index(("send_json", typed))
    await loop.aclose()


async def test_an_end_of_turn_that_cancels_a_turn_clears_the_page_first() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    gate = asyncio.Event()
    reasoning = FakeReasoning(
        log, spoken_chunks(SPOKEN_DELTAS), speaker.received, gate=gate, holds_at=3
    )
    cut = asyncio.Event()
    end = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=CONCEPT_TEXT), cut, EndOfTurn(text=SECOND_TEXT), end])
    loop = concept_loop(log, source, speaker, reasoning)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    turn = turn_task()

    await pull_past(source, cut)
    second = turn_task("turn-2")
    gate.set()
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn, second]), HANG_GUARD_S)
    end.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert turn.cancelled()
    interrupted = [p for p in sent(log, "state") if p["interrupted"]]
    assert [(p["state"], p["interrupted"], p["lead_ms"]) for p in interrupted] == [
        ("listening", True, 0)
    ]
    (line,) = [p for p in sent(log, "transcript") if p["turn_id"] == "turn-2"]
    cleared = log.index(("send_json", interrupted[0]))
    assert captioned(log, SPOKEN_CLAUSES[0]) < cleared < log.index(("send_json", line))
    await loop.aclose()


async def test_a_typed_line_landing_while_a_cut_turn_stops_clears_the_page_first() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    gate = asyncio.Event()
    close_gate = asyncio.Event()
    reasoning = FakeReasoning(
        log,
        spoken_chunks(SPOKEN_DELTAS),
        speaker.received,
        gate=gate,
        holds_at=3,
        close_gate=close_gate,
    )
    transport = LoggingTransport(log)
    barge = asyncio.Event()
    end = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=CONCEPT_TEXT), barge, SpeechStarted(), end])
    loop = concept_loop(log, source, speaker, reasoning, transport=transport)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    turn = turn_task()
    await pull_past(source, barge)
    await asyncio.wait_for(reasoning.streams[0].closing.wait(), HANG_GUARD_S)
    assert not turn.done()

    transport.handlers[0]({"type": "say", "text": SECOND_TEXT})
    second = turn_task("turn-2")
    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)
    assert not turn.done()
    (typed,) = [p for p in sent(log, "transcript") if p["turn_id"] == "turn-2"]
    (cleared,) = [p for p in sent(log, "state") if p["interrupted"]]
    assert (cleared["state"], cleared["lead_ms"]) == ("listening", 0)
    assert log.index(("send_json", cleared)) < log.index(("send_json", typed))

    close_gate.set()
    gate.set()
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn, second]), HANG_GUARD_S)
    end.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert turn.cancelled()
    assert [p for p in sent(log, "state") if p["interrupted"]] == [cleared]
    await loop.aclose()


async def test_an_end_of_turn_landing_while_a_cut_turn_stops_clears_the_page_first() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    gate = asyncio.Event()
    close_gate = asyncio.Event()
    reasoning = FakeReasoning(
        log,
        spoken_chunks(SPOKEN_DELTAS),
        speaker.received,
        gate=gate,
        holds_at=3,
        close_gate=close_gate,
    )
    barge = asyncio.Event()
    answered = asyncio.Event()
    end = asyncio.Event()
    source = ScriptedSource(
        [
            EndOfTurn(text=CONCEPT_TEXT),
            barge,
            SpeechStarted(),
            answered,
            EndOfTurn(text=SECOND_TEXT),
            end,
        ]
    )
    loop = concept_loop(log, source, speaker, reasoning)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    turn = turn_task()
    await pull_past(source, barge)
    await asyncio.wait_for(reasoning.streams[0].closing.wait(), HANG_GUARD_S)
    assert not turn.done()

    await pull_past(source, answered)
    second = turn_task("turn-2")
    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)
    assert not turn.done()
    (line,) = [p for p in sent(log, "transcript") if p["turn_id"] == "turn-2"]
    (cleared,) = [p for p in sent(log, "state") if p["interrupted"]]
    assert (cleared["state"], cleared["lead_ms"]) == ("listening", 0)
    assert log.index(("send_json", cleared)) < log.index(("send_json", line))

    close_gate.set()
    gate.set()
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn, second]), HANG_GUARD_S)
    end.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert turn.cancelled()
    assert [p for p in sent(log, "state") if p["interrupted"]] == [cleared]
    await loop.aclose()


async def test_a_barge_in_on_a_turn_that_has_not_started_clears_the_page() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    end = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=CONCEPT_TEXT), SpeechStarted(), end])
    loop = concept_loop(log, source, speaker, reasoning)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(source.blocked.wait(), HANG_GUARD_S)
    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)

    assert speaker.utterances == []
    (cleared,) = sent(log, "state")
    assert (cleared["state"], cleared["interrupted"], cleared["lead_ms"]) == ("listening", True, 0)
    (line,) = sent(log, "transcript")
    assert log.index(("send_json", line)) < log.index(("send_json", cleared))
    end.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    assert sent(log, "state") == [cleared]
    await loop.aclose()


@pytest.mark.parametrize("typed", [False, True], ids=["spoken", "typed"])
async def test_a_barge_in_after_the_turn_ended_clears_the_page_while_its_audio_plays(
    typed: bool,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, timings=[(0, 2400), (300, 4000)])
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    transport = LoggingTransport(log)
    clock = SetClock()
    barge = asyncio.Event()
    answered = asyncio.Event()
    end = asyncio.Event()
    spoken = [barge, SpeechStarted(), answered, EndOfTurn(text=SECOND_TEXT)]
    source = ScriptedSource([EndOfTurn(text=CONCEPT_TEXT), *([] if typed else spoken), end])
    loop = TurnLoop(
        concept_cfg(),
        source,
        FakeSearch(log, found()),
        speaker,
        transport,
        reasoning,
        FakeRegistry(log),
        clock,
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    turn = turn_task()
    clock.now += 1.5
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    assert not turn.cancelled()
    heard = [(p["state"], p["interrupted"], p["lead_ms"]) for p in sent(log, "state")]
    assert heard == [("thinking", False, 0), ("speaking", False, 0), ("listening", False, 2800)]

    if typed:
        transport.handlers[0]({"type": "say", "text": SECOND_TEXT})
    else:
        await pull_past(source, barge)
    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)
    cut = [(p["state"], p["interrupted"], p["lead_ms"]) for p in sent(log, "state")]
    assert cut[3:4] == [("listening", True, 0)]

    if not typed:
        await pull_past(source, answered)
    await asyncio.wait_for(asyncio.wait([turn_task("turn-2")]), HANG_GUARD_S)
    end.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    interrupted = [p for p in sent(log, "state") if p["interrupted"]]
    assert [(p["state"], p["interrupted"], p["lead_ms"]) for p in interrupted] == [
        ("listening", True, 0)
    ]
    (line,) = [p for p in sent(log, "transcript") if p["turn_id"] == "turn-2"]
    assert log.index(("send_json", interrupted[0])) < log.index(("send_json", line))
    after = [(p["state"], p["interrupted"], p["lead_ms"]) for p in sent(log, "state")]
    assert after[4:5] == [("thinking", False, 0)]
    await loop.aclose()


async def test_a_barge_in_after_the_audio_ended_sends_no_interrupted_state() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, timings=[(0, 2400), (300, 4000)])
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    clock = SetClock()
    barge = asyncio.Event()
    answered = asyncio.Event()
    end = asyncio.Event()
    source = ScriptedSource(
        [
            EndOfTurn(text=CONCEPT_TEXT),
            barge,
            SpeechStarted(),
            answered,
            EndOfTurn(text=SECOND_TEXT),
            end,
        ]
    )
    loop = TurnLoop(
        concept_cfg(),
        source,
        FakeSearch(log, found()),
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        clock,
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    turn = turn_task()
    clock.now += 1.5
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    assert [(p["state"], p["lead_ms"]) for p in sent(log, "state")][2] == ("listening", 2800)

    clock.now += 3.0
    await pull_past(source, barge)
    await pull_past(source, answered)
    await asyncio.wait_for(asyncio.wait([turn_task("turn-2")]), HANG_GUARD_S)
    end.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert ("flush_playout", None) in log
    assert not [p for p in sent(log, "state") if p["interrupted"]]
    await loop.aclose()


async def test_a_say_between_speech_start_and_end_of_turn_never_overlaps_the_spoken_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = ExclusiveSpeaker(log, hold)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    transport = LoggingTransport(log)
    barge = asyncio.Event()
    typed = asyncio.Event()
    end = asyncio.Event()
    source = ScriptedSource(
        [
            EndOfTurn(text=CONCEPT_TEXT),
            barge,
            SpeechStarted(),
            typed,
            EndOfTurn(text=SECOND_TEXT),
            end,
        ]
    )
    loop = concept_loop(log, source, speaker, reasoning, transport=transport)
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
        first = turn_task()
        speaker.held.clear()
        await pull_past(source, barge)
        await asyncio.wait_for(asyncio.wait([first]), HANG_GUARD_S)
        assert first.cancelled()

        transport.handlers[0]({"type": "say", "text": TYPED_TEXT})
        second = turn_task("turn-2")
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
        speaker.held.clear()
        await pull_past(source, typed)
        third = turn_task("turn-3")
        await asyncio.wait_for(asyncio.wait([second]), HANG_GUARD_S)
        hold.set()
        await asyncio.wait_for(asyncio.wait([third]), HANG_GUARD_S)
        end.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert second.cancelled()
    assert ("abandon", "turn-2") in log
    assert speaker.utterances == [[SPOKEN_CLAUSES[0]], [SPOKEN_CLAUSES[0]], SPOKEN_CLAUSES]
    assert not [line for line in session_messages(caplog) if line.startswith("turn.failed")]
    assert [prompt.user_text for prompt in reasoning.prompts] == [
        CONCEPT_TEXT,
        TYPED_TEXT,
        SECOND_TEXT,
    ]
    await loop.aclose()


async def test_an_invalid_client_message_is_logged_and_ignored(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    transport = LoggingTransport(log)
    loop = concept_loop(log, ScriptedSource([]), speaker, reasoning, transport=transport)

    with caplog.at_level(logging.WARNING, logger="tutor.session"):
        for payload in BAD_CLIENT_MESSAGES:
            transport.handlers[0](payload)
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert session_messages(caplog) == [
        "client.message_rejected type=say",
        "client.message_rejected type=say",
        "client.message_rejected type=shout",
        "client.message_rejected type=say",
    ]
    assert reasoning.prompts == []
    assert sent(log, "transcript") == []
    assert ("flush_playout", None) not in log
    await loop.aclose()


async def test_a_typed_turn_and_a_spoken_turn_share_the_id_sequence() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    transport = LoggingTransport(log)
    typed = asyncio.Event()
    source = ScriptedSource([typed, EndOfTurn(text=SECOND_TEXT)])
    loop = concept_loop(log, source, speaker, reasoning, transport=transport)
    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(source.blocked.wait(), HANG_GUARD_S)

    transport.handlers[0]({"type": "say", "text": CONCEPT_TEXT})
    first = turn_task()
    await asyncio.wait_for(asyncio.wait([first]), HANG_GUARD_S)
    typed.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert [(p["turn_id"], p["text"]) for p in sent(log, "transcript")] == [
        ("turn-1", CONCEPT_TEXT),
        ("turn-2", SECOND_TEXT),
    ]
    assert speaker.utterances == [SPOKEN_CLAUSES, SPOKEN_CLAUSES]
    assert reasoning.prompts[1].history == [
        Message(role="user", content=CONCEPT_TEXT),
        Message(role="assistant", content=" ".join(SPOKEN_CLAUSES)),
    ]
    await loop.aclose()


PAGE_MESSAGES = [
    pytest.param(
        {
            "type": "lesson.ack",
            "epoch": 2,
            "barrier": 0,
            "cue_id": 9,
            "outcome": "fired",
            "reason": None,
            "scene_id": "ratio",
            "step": 2,
            "revision": 1,
        },
        "lesson.ack_ignored epoch=2 cue_id=9",
        id="ack-other-epoch",
    ),
    pytest.param(
        {
            "type": "lesson.synced",
            "epoch": 1,
            "barrier": 4,
            "scene_id": None,
            "step": 0,
            "revision": 0,
            "last_cue": 0,
        },
        "lesson.synced_ignored epoch=1 barrier=4",
        id="synced-no-barrier",
    ),
    pytest.param(
        {
            "type": "lesson.checkpoint",
            "epoch": 2,
            "scene_id": None,
            "version": 0,
            "step": 0,
            "revision": 0,
        },
        "lesson.checkpoint_ignored epoch=2",
        id="checkpoint-other-epoch",
    ),
]


@pytest.mark.parametrize(("message", "line"), PAGE_MESSAGES)
async def test_a_page_message_is_handled_apart_from_a_say(
    message: dict[str, object], line: str, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    transport = LoggingTransport(log)
    loop = concept_loop(log, SerialSource([CONCEPT_TEXT]), speaker, reasoning, transport=transport)
    (handler,) = transport.handlers

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        handler(message)
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert line in session_messages(caplog)
    assert ("flush_playout", None) not in log
    assert [prompt.user_text for prompt in reasoning.prompts] == [CONCEPT_TEXT]
    assert speaker.utterances == [SPOKEN_CLAUSES]


async def test_an_ack_of_this_epoch_reaches_the_lesson_state(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    transport = LoggingTransport(log)
    loop = concept_loop(log, SerialSource([CONCEPT_TEXT]), speaker, reasoning, transport=transport)
    (handler,) = transport.handlers
    ack = {
        "type": "lesson.ack",
        "epoch": 1,
        "barrier": 0,
        "cue_id": 9,
        "outcome": "fired",
        "reason": None,
        "scene_id": "ratio",
        "step": 2,
        "revision": 1,
    }

    with caplog.at_level(logging.INFO):
        handler(ack)
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    lesson = [record.getMessage() for record in caplog.records if record.name == "tutor.lesson"]
    assert "lesson.ack_unknown cue_id=9 outcome=fired" in lesson
    assert not any(line.startswith("lesson.ack_ignored") for line in session_messages(caplog))
    assert ("flush_playout", None) not in log
    assert [prompt.user_text for prompt in reasoning.prompts] == [CONCEPT_TEXT]
    assert speaker.utterances == [SPOKEN_CLAUSES]


async def test_a_checkpoint_from_the_attached_page_is_retained() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    transport = LoggingTransport(log)
    loop = concept_loop(log, ScriptedSource([]), speaker, reasoning, transport=transport)
    checkpoint = {
        "type": "lesson.checkpoint",
        "epoch": 1,
        "scene_id": None,
        "version": 0,
        "step": 0,
        "revision": 0,
    }

    transport.handlers[0](checkpoint)

    assert loop._lesson.checkpoint == LessonCheckpoint.model_validate(checkpoint)
    await loop.aclose()


LESSON = LessonPlan(
    profile="Knows policy gradients; new to clipping.",
    scenes=[
        Scene(
            id="ratio",
            title="The ratio",
            show="The probability ratio between the new and the old policy",
            steps=[
                Step(show="The old and the new policy over three actions"),
                Step(
                    show="Their ratio at one action",
                    ask="What is the ratio where they agree?",
                    kind="check",
                    expects=["the ratio is one where they agree"],
                ),
                Step(show="The ratio across all three actions"),
            ],
        ),
        Scene(
            id="clip",
            title="The clip",
            show="The clipped surrogate against the ratio, epsilon 0.2",
            steps=[
                Step(show="The ratio axis from 0.5 to 2.0"),
                Step(show="The clip band at 0.8 and 1.2"),
                Step(show="The flat regions outside the band"),
            ],
        ),
        Scene(
            id="epochs",
            title="Several epochs",
            show="Four epochs of updates on one batch",
            steps=[
                Step(show="One batch of samples"),
                Step(show="The ratio after each epoch"),
                Step(show="The ratio held inside the band"),
            ],
        ),
    ],
)
WATCHED = LessonPlan.model_validate(
    {
        **LESSON.model_dump(),
        "scenes": [
            {**scene.model_dump(), "steps": [{"show": step.show} for step in scene.steps]}
            for scene in LESSON.scenes
        ],
    }
)
SCRIPTS = {
    "ratio": [
        ScriptChunk(
            step=1,
            question=False,
            text="Here are the old and the new policy over three actions. Each bar is the "
            "chance one of them gives an action.",
        ),
        ScriptChunk(
            step=2,
            question=True,
            text="Divide the new chance by the old one at a single action. What is the ratio "
            "where they agree?",
        ),
        ScriptChunk(
            step=2,
            question=False,
            text="Where the two policies agree the ratio is exactly one. Above one the new "
            "policy favours that action more.",
        ),
        ScriptChunk(
            step=3,
            question=False,
            text="Now the ratio sits over all three actions. Two rise above one and one "
            "falls below it.",
        ),
    ],
    "clip": [
        ScriptChunk(
            step=1,
            question=False,
            text="This axis is the ratio, from one half to two. The objective is a function of it.",
        ),
        ScriptChunk(
            step=2,
            question=False,
            text="The band runs from 0.8 to 1.2. Inside it the objective follows the ratio.",
        ),
        ScriptChunk(
            step=3,
            question=False,
            text="Outside the band the objective goes flat. A flat region gives no gradient "
            "to push further.",
        ),
    ],
    "epochs": [
        ScriptChunk(
            step=1,
            question=False,
            text="This is one batch of samples. Every epoch reuses the same batch.",
        ),
        ScriptChunk(
            step=2,
            question=False,
            text="Each epoch moves the ratio a little. Left alone it would drift far from one.",
        ),
        ScriptChunk(
            step=3,
            question=False,
            text="The clip holds the ratio inside the band. The policy cannot run away from "
            "the batch.",
        ),
    ],
}
WATCHED_SCRIPTS = {
    scene_id: [chunk for chunk in chunks if not chunk.question]
    for scene_id, chunks in SCRIPTS.items()
}
RESTORE = {
    "type": "lesson.checkpoint",
    "epoch": 1,
    "scene_id": "ratio",
    "version": 0,
    "step": 1,
    "revision": 3,
}


class FakePage(LoggingTransport):
    def __init__(
        self,
        log: list[tuple[str, object]],
        fires: bool = False,
        syncs: bool = True,
    ) -> None:
        super().__init__(log)
        self.fires = fires
        self.syncs = syncs
        self.held: dict[int, dict[str, object]] = {}
        self.scene_id: str | None = None
        self.step = 0
        self.revision = 0
        self.last_cue = 0
        self.syncs_seen: list[dict[str, object]] = []
        self.arrived: dict[str, asyncio.Event] = {}
        self.drops = 0

    def send_json_nowait(self, payload: dict[str, object]) -> bool:
        self._log.append(("send_json", payload))
        self._receive(payload)
        return True

    async def send_json(self, payload: dict[str, object]) -> None:
        self._log.append(("send_json", payload))
        self._receive(payload)

    def arrival(self, kind: str) -> asyncio.Event:
        return self.arrived.setdefault(kind, asyncio.Event())

    async def state_where(self, match: Callable[[dict[str, object]], bool]) -> dict[str, object]:
        while True:
            for payload in sent(self._log, "lesson.state"):
                if match(payload):
                    return payload
            self.arrival("lesson.state").clear()
            await self.arrival("lesson.state").wait()

    async def seen(self, kind: str, count: int) -> None:
        while len(sent(self._log, kind)) < count:
            self.arrival(kind).clear()
            await self.arrival(kind).wait()

    def _receive(self, payload: dict[str, object]) -> None:
        kind = str(payload["type"])
        if kind == "lesson.cue":
            self.held[int(payload["cue_id"])] = payload
            if self.drops:
                self.drops -= 1
                asyncio.get_running_loop().call_soon(self.drop, int(payload["cue_id"]))
            elif self.fires:
                asyncio.get_running_loop().call_soon(self.fire, int(payload["cue_id"]))
        elif kind == "lesson.sync":
            self.syncs_seen.append(payload)
            if self.syncs:
                asyncio.get_running_loop().call_soon(self.answer_sync)
        self.arrival(kind).set()

    def fire(self, cue_id: int, acked: bool = True) -> None:
        cue = self.held.pop(cue_id)
        tag = typing.cast(dict[str, object], cue["tag"])
        if tag["kind"] == "scene":
            self.scene_id, self.step = str(tag["scene_id"]), 1
        else:
            self.step = int(typing.cast(int, tag["n"]))
        self.revision += 1
        self.last_cue = cue_id
        if acked:
            self._ack(cue, "fired", None)

    def fail(self, cue_id: int, reason: str) -> None:
        self._ack(self.held.pop(cue_id), "failed", reason)

    def drop(self, cue_id: int) -> None:
        self._ack(self.held.pop(cue_id), "dropped", "runtime")

    def reply(self, message: dict[str, object]) -> None:
        for handler in self.handlers:
            handler(message)

    def _ack(self, cue: dict[str, object], outcome: str, reason: str | None) -> None:
        self.reply(
            {
                "type": "lesson.ack",
                "epoch": cue["epoch"],
                "barrier": cue["barrier"],
                "cue_id": cue["cue_id"],
                "outcome": outcome,
                "reason": reason,
                "scene_id": self.scene_id,
                "step": self.step,
                "revision": self.revision,
            }
        )

    def answer_sync(self) -> None:
        sync = self.syncs_seen[-1]
        for cue_id in sorted(self.held):
            self._ack(self.held.pop(cue_id), "dropped", "barrier")
        self.reply(
            {
                "type": "lesson.synced",
                "epoch": sync["epoch"],
                "barrier": sync["barrier"],
                "scene_id": self.scene_id,
                "step": self.step,
                "revision": self.revision,
                "last_cue": self.last_cue,
            }
        )


def page_ack(
    cue_id: int,
    outcome: str,
    reason: str | None,
    scene_id: str | None,
    step: int,
    revision: int,
    barrier: int = 0,
) -> dict[str, object]:
    return {
        "type": "lesson.ack",
        "epoch": 1,
        "barrier": barrier,
        "cue_id": cue_id,
        "outcome": outcome,
        "reason": reason,
        "scene_id": scene_id,
        "step": step,
        "revision": revision,
    }


TAGGED_DELTAS = [
    "<sce",
    "ne 1>The ratio compares two policies. ",
    "<set lr 0.9><Step 3>They agree ",
    "at one. <step 2>",
]


def spoken_texts(speaker: FakeSpeaker) -> list[str]:
    return [text for utterance in speaker.utterances for text in utterance]


class TimedSpeaker(FakeSpeaker):
    async def speak(
        self, chunks: AsyncIterator[Chunk], on_play: OnPlay, on_spoken: OnSpoken
    ) -> None:
        async def timed_play(chunk: Chunk, lead_ms: int) -> None:
            await on_play(chunk, 300)

        async def timed(chunk: Chunk, lead_ms: int, audio_ms: int) -> None:
            await on_spoken(chunk, 300, 900)

        await super().speak(chunks, timed_play, timed)


class HeldCuePage(FakePage):
    def __init__(self, log: list[tuple[str, object]]) -> None:
        super().__init__(log, syncs=False)
        self.holding = asyncio.Event()
        self.release = asyncio.Event()

    async def send_json(self, payload: dict[str, object]) -> None:
        await super().send_json(payload)
        if payload["type"] == "lesson.cue":
            self.holding.set()
            await self.release.wait()


UNGROUNDED = "Look in setup.py for the flags."


def heard_texts(reasoning: FakeReasoning) -> list[str]:
    return [prompt.user_text.split("The learner now says: ")[-1] for prompt in reasoning.prompts]


def heard_at(log: list[tuple[str, object]], text: str) -> int | None:
    heard = f"The learner now says: {text}"
    calls = (n for n, (kind, body) in enumerate(log) if kind == "start_turn")
    return next((n for n in calls if str(log[n][1]).endswith(heard)), None)


async def test_the_page_is_attached_before_anything_else_is_sent() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    loop = concept_loop(
        log, SerialSource([CONCEPT_TEXT]), speaker, reasoning, transport=LoggingTransport(log)
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    first = next(payload for name, payload in log if name == "send_json")
    assert first == {"type": "lesson.attach", "epoch": 1, "seq": 1}
    assert sent(log, "lesson.attach") == [first]
    await loop.aclose()


async def test_a_barge_in_with_a_cue_unacknowledged_syncs_first_and_the_next_turn_waits(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    page = FakePage(log, syncs=False)
    gate = asyncio.Event()
    turns = [spoken_chunks(SPOKEN_DELTAS), spoken_chunks(["Back to the ratio then."])]
    reasoning = FakeReasoning(log, [], speaker.received, gate=gate, holds_at=3, turns=turns)
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [EndOfTurn(text=CONCEPT_TEXT), barge, SpeechStarted(), resume, EndOfTurn(text=SECOND_TEXT)]
    )
    pace = HeldPace(log)
    loop = TurnLoop(
        concept_cfg(),
        source,
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        FakeRegistry(log),
        FakeClock(),
        pace,
    )
    adopt_built(loop, LESSON)
    loop._lesson.scripts = dict(SCRIPTS)
    assert loop._lesson.scene_tag(1) is None
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    turn = turn_task()

    log.append(("barge", None))
    await pull_past(source, barge)
    gate.set()
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)

    assert turn.cancelled()
    (sync,) = sent(log, "lesson.sync")
    assert without_seq(sync) == {"type": "lesson.sync", "epoch": 1, "barrier": 1}
    steps = [name for name, _ in log]
    assert (
        steps.index("barge")
        < log.index(("send_json", sync))
        < steps.index("flush_playout")
        < steps.index("stream_closed")
        < steps.index("speak_cancelled")
    )
    await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)
    assert pace.waits == [LESSON_SYNC_TIMEOUT_S]

    page.arrival("transcript").clear()
    resume.set()
    await asyncio.wait_for(page.arrival("transcript").wait(), HANG_GUARD_S)
    assert heard_at(log, SECOND_TEXT) is None

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        page.answer_sync()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert heard_at(log, SECOND_TEXT) > log.index(("send_json", sync))
    assert speaker.utterances[1] == ["Back to the ratio then.", *PREPARED_OPENING]
    assert [entry.cue_id for entry in loop._lesson.sent] == [2]
    assert loop._lesson.acked == Cursor(scene=0, step=0)
    messages = session_messages(caplog)
    assert "lesson.synced epoch=1 barrier=1 scene_id=None step=0 revision=0 last_cue=0" in messages
    assert not any(message.startswith("lesson.sync_timeout") for message in messages)
    await loop.aclose()


async def test_a_page_that_never_syncs_releases_the_next_turn_at_the_bound(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    page = FakePage(log, syncs=False)
    turns = [spoken_chunks(SPOKEN_DELTAS), spoken_chunks(["Back to the ratio then."])]
    reasoning = FakeReasoning(log, [], speaker.received, turns=turns)
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [EndOfTurn(text=CONCEPT_TEXT), barge, SpeechStarted(), resume, EndOfTurn(text=SECOND_TEXT)]
    )
    pace = HeldPace(log)
    loop = TurnLoop(
        concept_cfg(),
        source,
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        FakeRegistry(log),
        FakeClock(),
        pace,
    )
    adopt_built(loop, LESSON)
    loop._lesson.scripts = dict(SCRIPTS)
    assert loop._lesson.scene_tag(1) is None
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    turn = turn_task()
    await pull_past(source, barge)
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)

    page.arrival("transcript").clear()
    resume.set()
    await asyncio.wait_for(page.arrival("transcript").wait(), HANG_GUARD_S)
    assert heard_at(log, SECOND_TEXT) is None

    with caplog.at_level(logging.WARNING, logger="tutor.session"):
        pace.release_once()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert "lesson.sync_timeout epoch=1 barrier=1" in session_messages(caplog)
    assert [entry.cue_id for entry in loop._lesson.sent] == [2]
    assert loop._lesson.acked == Cursor(scene=0, step=0)
    assert heard_at(log, SECOND_TEXT) is not None
    await loop.aclose()


async def test_a_barge_in_with_nothing_in_flight_syncs_the_page_and_waits_for_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    page = FakePage(log, syncs=False)
    turns = [spoken_chunks(SPOKEN_DELTAS), spoken_chunks(["Back to the ratio then."])]
    reasoning = FakeReasoning(log, [], speaker.received, turns=turns)
    barge = asyncio.Event()
    source = ScriptedSource(
        [EndOfTurn(text=CONCEPT_TEXT), barge, SpeechStarted(), EndOfTurn(text=SECOND_TEXT)]
    )
    pace = HeldPace(log)
    loop = TurnLoop(
        concept_cfg(),
        source,
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        FakeRegistry(log),
        FakeClock(),
        pace,
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
        turn = turn_task()
        barge.set()
        await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
        hold.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert turn.cancelled()
    (sync,) = sent(log, "lesson.sync")
    steps = [name for name, _ in log]
    assert log.index(("send_json", sync)) < steps.index("flush_playout")
    assert pace.waits == []
    assert log.index(("start_turn", SECOND_TEXT)) > log.index(("send_json", sync))
    assert page.syncs_seen == [sync]
    assert "lesson.sync epoch=1 barrier=1 waiting=False reason=barge_in" in session_messages(caplog)
    await loop.aclose()


async def test_a_second_barge_in_before_the_page_syncs_waits_for_the_newer_barrier(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    page = FakePage(log, syncs=False)
    turns = [spoken_chunks(SPOKEN_DELTAS), spoken_chunks(["Back to the ratio then."])]
    reasoning = FakeReasoning(log, [], speaker.received, turns=turns)
    barge = asyncio.Event()
    again = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [
            EndOfTurn(text=CONCEPT_TEXT),
            barge,
            SpeechStarted(),
            again,
            SpeechStarted(),
            resume,
            EndOfTurn(text=SECOND_TEXT),
        ]
    )
    loop = TurnLoop(
        concept_cfg(),
        source,
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        FakeRegistry(log),
        FakeClock(),
        HeldPace(log),
    )
    adopt_built(loop, LESSON)
    loop._lesson.scripts = dict(SCRIPTS)
    assert loop._lesson.scene_tag(1) is None
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    turn = turn_task()
    await pull_past(source, barge)
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    await pull_past(source, again)
    assert [without_seq(sync)["barrier"] for sync in sent(log, "lesson.sync")] == [1, 2]

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        page.reply(
            {
                "type": "lesson.synced",
                "epoch": 1,
                "barrier": 1,
                "scene_id": None,
                "step": 0,
                "revision": 0,
                "last_cue": 0,
            }
        )
        assert [entry.cue_id for entry in loop._lesson.sent] == [1]
        page.arrival("transcript").clear()
        resume.set()
        await asyncio.wait_for(page.arrival("transcript").wait(), HANG_GUARD_S)
        assert heard_at(log, SECOND_TEXT) is None
        page.answer_sync()
        await asyncio.wait_for(running, HANG_GUARD_S)

    messages = session_messages(caplog)
    assert "lesson.synced_ignored epoch=1 barrier=1" in messages
    assert "lesson.synced epoch=1 barrier=2 scene_id=None step=0 revision=0 last_cue=0" in messages
    assert heard_at(log, SECOND_TEXT) is not None
    assert [entry.cue_id for entry in loop._lesson.sent] == [2]
    await loop.aclose()


async def test_a_failed_ack_is_answered_with_a_sync_before_the_next_prompt(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, syncs=False)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    after = asyncio.Event()
    done = asyncio.Event()
    source = ScriptedSource([after, EndOfTurn(text=CONCEPT_TEXT), done])
    loop = concept_loop(log, source, speaker, reasoning, transport=page)
    adopt_built(loop, LESSON)
    loop._lesson.scripts = dict(SCRIPTS)
    assert loop._lesson.scene_tag(1) is None
    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(page.arrival("lesson.attach").wait(), HANG_GUARD_S)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        page.reply(page_ack(1, "failed", "runtime", None, 0, 0))
        (sync,) = sent(log, "lesson.sync")
        assert log[-1] == ("send_json", sync)
        assert without_seq(sync) == {"type": "lesson.sync", "epoch": 1, "barrier": 1}
        assert loop._lesson.resync and loop._lesson.sent == []

        page.arrival("transcript").clear()
        await pull_past(source, after)
        await asyncio.wait_for(page.arrival("transcript").wait(), HANG_GUARD_S)
        assert heard_at(log, CONCEPT_TEXT) is None
        page.answer_sync()
        await asyncio.wait_for(asyncio.wait([turn_task()]), HANG_GUARD_S)

    assert heard_at(log, CONCEPT_TEXT) is not None
    assert not loop._lesson.resync
    messages = session_messages(caplog)
    assert "lesson.ack cue_id=1 outcome=failed reason=runtime" in messages
    assert "lesson.sync epoch=1 barrier=1 waiting=True reason=failed" in messages
    done.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await loop.aclose()


async def test_a_restore_checkpoint_is_answered_with_one_sync_until_the_page_answers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, syncs=False)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    loop = concept_loop(log, ScriptedSource([]), speaker, reasoning, transport=page)
    adopt_built(loop, LESSON)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        page.reply(RESTORE)
        page.reply({**RESTORE, "revision": 4})

    (sync,) = sent(log, "lesson.sync")
    assert without_seq(sync) == {"type": "lesson.sync", "epoch": 1, "barrier": 1}
    assert loop._lesson.resync
    assert "lesson.sync epoch=1 barrier=1 waiting=True reason=restore" in session_messages(caplog)
    page.scene_id, page.step, page.revision = "ratio", 1, 4
    page.answer_sync()
    assert not loop._lesson.resync
    assert loop._lesson.acked == Cursor(scene=1, step=1) and loop._lesson.revision == 4
    await loop.aclose()


async def test_a_barge_in_while_a_sync_is_still_owed_waits_for_the_page(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, syncs=False)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    pace = HeldPace(log)
    loop = TurnLoop(
        concept_cfg(),
        ScriptedSource([]),
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        FakeRegistry(log),
        FakeClock(),
        pace,
    )
    adopt_built(loop, LESSON)
    page.reply(RESTORE)
    await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)
    (bound,) = [task for task in asyncio.all_tasks() if task.get_name() == "lesson-sync-bound"]
    pace.release_once()
    await asyncio.wait_for(asyncio.wait([bound]), HANG_GUARD_S)
    assert loop._lesson.resync

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        page.reply({"type": "say", "text": CONCEPT_TEXT})
        await asyncio.wait_for(page.arrival("transcript").wait(), HANG_GUARD_S)
        assert heard_at(log, CONCEPT_TEXT) is None
        page.scene_id, page.step, page.revision = "ratio", 1, 3
        page.answer_sync()
        await asyncio.wait_for(asyncio.wait([turn_task()]), HANG_GUARD_S)

    assert "lesson.sync epoch=1 barrier=2 waiting=True reason=barge_in" in session_messages(caplog)
    assert heard_at(log, CONCEPT_TEXT) is not None
    assert not loop._lesson.resync
    await loop.aclose()


async def test_a_speculation_waits_for_the_page_to_answer_an_owed_sync() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, syncs=False)
    gate = asyncio.Event()
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received, gate=gate)
    restored = asyncio.Event()
    endpoint = asyncio.Event()
    source = ScriptedSource(
        [
            restored,
            PartialTranscript(text=CONCEPT_PARTIAL),
            endpoint,
            EndOfTurn(text=CONCEPT_TEXT),
            speaker.finished,
        ]
    )
    loop = TurnLoop(
        concept_cfg().model_copy(update={"speculative_reasoning": True}),
        source,
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        FakeRegistry(log),
        FakeClock(),
        HeldPace(log),
    )
    adopt_built(loop, LESSON)
    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(page.arrival("lesson.attach").wait(), HANG_GUARD_S)
    page.reply({**RESTORE, "scene_id": "epochs", "step": 3})
    assert [without_seq(sync) for sync in sent(log, "lesson.sync")] == [
        {"type": "lesson.sync", "epoch": 1, "barrier": 1}
    ]

    await pull_past(source, restored)
    assert ("open_turn", TURN_TASK) not in log
    assert reasoning.prompts == []

    log.append(("synced", None))
    page.scene_id, page.step, page.revision = "epochs", 3, 3
    page.answer_sync()
    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    assert log.index(("open_turn", TURN_TASK)) > log.index(("synced", None))

    await pull_past(source, endpoint)
    gate.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert [entry for entry in log if entry[0] == "start_turn"] == [("start_turn", CONCEPT_PARTIAL)]
    assert [entry for entry in log if entry[0] == "open_turn"] == [("open_turn", TURN_TASK)]
    assert speaker.utterances == [SPOKEN_CLAUSES]
    assert not loop._lesson.resync
    await loop.aclose()


async def test_tags_never_reach_the_speaker_and_every_tag_drops_on_the_voice_path(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(log, spoken_chunks(TAGGED_DELTAS), speaker.received)
    loop = concept_loop(log, SerialSource([CONCEPT_TEXT]), speaker, reasoning, transport=page)
    caplog.set_level(logging.INFO, logger="tutor.lesson")

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    spoken = spoken_texts(speaker)
    assert spoken and not any("<" in text or ">" in text for text in spoken)
    assert "They agree at one." in " ".join(spoken)
    messages = session_messages(caplog)
    assert sent(log, "lesson.cue") == []
    assert loop._lesson.sent == []
    assert [message for message in messages if message.startswith("tag.dropped ")] == [
        "tag.dropped turn_id=turn-1 kind=scene reason=voice chars=7",
        "tag.dropped turn_id=turn-1 kind=set reason=voice chars=10",
        "tag.dropped turn_id=turn-1 kind=step reason=voice chars=6",
        "tag.dropped turn_id=turn-1 kind=step reason=voice chars=6",
    ]
    lesson = [record.getMessage() for record in caplog.records if record.name == "tutor.lesson"]
    assert not [message for message in lesson if message.startswith("scene.dropped ")]
    assert not [message for message in lesson if message.startswith("step.dropped ")]


@pytest.mark.parametrize("done", [False, True], ids=["no_plan", "lesson_done"])
async def test_a_well_formed_voice_tag_is_dropped_on_the_voice_path(
    caplog: pytest.LogCaptureFixture, done: bool
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    deltas = ["<scene 1>The ratio compares two policies. ", "<step 2>They agree at one."]
    reasoning = FakeReasoning(log, spoken_chunks(deltas), speaker.received)
    loop = concept_loop(log, SerialSource([CONCEPT_TEXT]), speaker, reasoning, transport=page)
    if done:
        adopt_built(loop, LESSON)
        loop._lesson.acked = Cursor(scene=3, step=3)
    caplog.set_level(logging.INFO, logger="tutor.lesson")

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances == [["The ratio compares two policies.", "They agree at one."]]
    assert sent(log, "lesson.cue") == [] and loop._lesson.sent == []
    assert [m for m in session_messages(caplog) if m.startswith("tag.dropped ")] == [
        "tag.dropped turn_id=turn-1 kind=scene reason=voice chars=7",
        "tag.dropped turn_id=turn-1 kind=step reason=voice chars=6",
    ]
    lesson = [record.getMessage() for record in caplog.records if record.name == "tutor.lesson"]
    assert not [m for m in lesson if m.startswith(("scene.dropped ", "step.dropped "))]


def watched_loop(
    log: list[tuple[str, object]],
    speaker: FakeSpeaker,
    page: FakePage,
    cfg: TurnLoopConfig | None = None,
    pace: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> TurnLoop:
    reasoning = FakeReasoning(log, [], speaker.received, turns=[spoken_chunks(["go_on"])])
    loop = concept_loop(log, SerialSource([CONCEPT_TEXT]), speaker, reasoning, cfg, page, pace=pace)
    adopt_built(loop, WATCHED)
    loop._lesson.scripts = dict(WATCHED_SCRIPTS)
    return loop


async def test_each_cue_goes_out_right_after_its_chunks_caption() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    loop = watched_loop(log, speaker, page)

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    cues = sent(log, "lesson.cue")
    assert [cue["tag"] for cue in cues] == [scene_cue(1, "ratio"), step_cue(2), step_cue(3)]
    assert [
        (c["cue_id"], c["scene_id"], c["revision"], c["barrier"], c["epoch"]) for c in cues
    ] == [
        (1, None, 0, 0, 1),
        (2, "ratio", 1, 0, 1),
        (3, "ratio", 2, 0, 1),
    ]
    captions = sent(log, "caption")
    for cue, step in zip(cues, (1, 2, 3)):
        (carrier,) = [c for c in captions if c["text"] == said("ratio", step)[0]]
        assert log.index(("send_json", cue)) == log.index(("send_json", carrier)) + 1
    assert cues[0]["chunk_id"] < cues[1]["chunk_id"] < cues[2]["chunk_id"]
    assert [entry.cue_id for entry in loop._lesson.sent] == [1, 2, 3]


async def test_a_fired_ack_moves_the_cursor_and_logs_the_position(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    loop = watched_loop(log, speaker, page)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert loop._lesson.acked == Cursor(scene=1, step=3)
    assert loop._lesson.sent == []
    messages = session_messages(caplog)
    assert "cursor.scene scene_id=ratio n=1 cue_id=1" in messages
    assert "cursor.step scene_id=ratio n=2 cue_id=2" in messages
    assert "cursor.step scene_id=ratio n=3 cue_id=3" in messages


async def test_a_fired_ack_the_state_refuses_moves_nothing_and_logs_no_cursor_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    loop = concept_loop(log, ScriptedSource([]), speaker, reasoning, transport=page)
    adopt_built(loop, WATCHED)
    assert loop._lesson.scene_tag(1) is None
    assert loop._lesson.step_tag(2) is None

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        page.reply(page_ack(2, "fired", None, "ratio", 2, 2))
        page.reply(page_ack(1, "fired", None, "gone", 1, 1))

    assert not any(message.startswith("cursor.") for message in session_messages(caplog))
    assert [entry.cue_id for entry in loop._lesson.sent] == [1, 2]
    assert loop._lesson.acked == Cursor()
    await loop.aclose()


async def test_a_trailing_cue_takes_the_last_chunks_timing_and_no_chunk_discards_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = TimedSpeaker(log)
    page = FakePage(log)
    turns = [spoken_chunks(["go_on"]), spoken_chunks(["go_on"])]
    reasoning = FakeReasoning(log, [], speaker.received, turns=turns)
    loop = TurnLoop(
        concept_cfg(),
        SerialSource([CONCEPT_TEXT, "go on"]),
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        TurnRegistry(),
        FakeClock(),
    )
    adopt_built(loop, WATCHED)
    unheard = [ScriptChunk(step=n, question=False, text=UNGROUNDED) for n in (1, 2, 3)]
    loop._lesson.scripts = {**with_chunk("ratio", 3, False, UNGROUNDED), "clip": unheard}

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    opening, step, trailing = sent(log, "lesson.cue")
    assert trailing["tag"] == step_cue(3)
    (last,) = [chunk for chunk in speaker.chunks if chunk.text == said("ratio", 2)[-1]]
    assert trailing["chunk_id"] == last.id
    assert (trailing["lead_ms"], trailing["audio_ms"]) == (950, 0)
    assert (step["lead_ms"], step["audio_ms"]) == (300, 900)
    assert (opening["lead_ms"], opening["audio_ms"]) == (300, 0)
    assert "tag.discarded turn_id=turn-2 count=3 reason=no_chunk" in session_messages(caplog)
    assert [entry.cue_id for entry in loop._lesson.sent] == [1, 2, 3]


class SplitTimedSpeaker(FakeSpeaker):
    async def speak(
        self, chunks: AsyncIterator[Chunk], on_play: OnPlay, on_spoken: OnSpoken
    ) -> None:
        async def starts(chunk: Chunk, lead_ms: int) -> None:
            await on_play(chunk, 120)

        async def ends(chunk: Chunk, lead_ms: int, audio_ms: int) -> None:
            await on_spoken(chunk, 300, 900)

        await super().speak(chunks, starts, ends)


async def test_a_clause_caption_goes_at_on_play_and_its_step_cue_at_on_spoken(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = SplitTimedSpeaker(log)
    page = FakePage(log)
    turns = [spoken_chunks(["go_on"]), spoken_chunks(["go_on"])]
    reasoning = FakeReasoning(log, [], speaker.received, turns=turns)
    loop = TurnLoop(
        concept_cfg(),
        SerialSource([CONCEPT_TEXT, "go on"]),
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        TurnRegistry(),
        FakeClock(),
    )
    adopt_built(loop, WATCHED)
    unheard = [ScriptChunk(step=n, question=False, text=UNGROUNDED) for n in (1, 2, 3)]
    loop._lesson.scripts = {**with_chunk("ratio", 3, False, UNGROUNDED), "clip": unheard}

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    _, step, trailing = sent(log, "lesson.cue")
    (carrier,) = [chunk for chunk in speaker.chunks if chunk.id == step["chunk_id"]]
    (caption,) = [c for c in sent(log, "caption") if c["text"] == carrier.text]
    assert caption["lead_ms"] == 120
    assert (step["lead_ms"], step["audio_ms"]) == (300, 900)
    assert (trailing["lead_ms"], trailing["audio_ms"]) == (950, 0)
    assert log.index(("send_json", caption)) < log.index(("send_json", step))
    messages = session_messages(caplog)
    started = [
        m for m in messages if m.startswith(f"chunk.started turn_id=turn-1 chunk_id={carrier.id} ")
    ]
    played = [
        m for m in messages if m.startswith(f"chunk.played turn_id=turn-1 chunk_id={carrier.id} ")
    ]
    assert started == [f"chunk.started turn_id=turn-1 chunk_id={carrier.id} lead_ms=120"]
    assert played == [f"chunk.played turn_id=turn-1 chunk_id={carrier.id} lead_ms=300 audio_ms=900"]


class HeldClauseSpeaker(SplitTimedSpeaker):
    def __init__(
        self,
        log: list[tuple[str, object]],
        clause: str,
        gate: asyncio.Event | None = None,
        hold_at: int = 2,
    ) -> None:
        super().__init__(log, gate=gate, hold_at=hold_at)
        self._clause = clause
        self.reached_play = asyncio.Event()
        self.play = asyncio.Event()
        self.played = asyncio.Event()
        self.finish = asyncio.Event()

    async def speak(
        self, chunks: AsyncIterator[Chunk], on_play: OnPlay, on_spoken: OnSpoken
    ) -> None:
        async def held(chunk: Chunk, lead_ms: int) -> None:
            if chunk.text != self._clause:
                await on_play(chunk, lead_ms)
                return
            self.reached_play.set()
            await self.play.wait()
            await on_play(chunk, lead_ms)
            self.played.set()
            await self.finish.wait()

        await super().speak(chunks, held, on_spoken)


def held_clause_loop(
    log: list[tuple[str, object]],
    speaker: FakeSpeaker,
    page: FakePage,
    scripts: dict[str, list[ScriptChunk]] = WATCHED_SCRIPTS,
    source: InputPath | None = None,
    replies: int = 1,
) -> TurnLoop:
    turns = [spoken_chunks(["go_on"]) for _ in range(replies)]
    loop = TurnLoop(
        concept_cfg(),
        source if source is not None else SerialSource([CONCEPT_TEXT, "go on"][:replies]),
        FakeSearch(log, found()),
        speaker,
        page,
        FakeReasoning(log, [], speaker.received, turns=turns),
        TurnRegistry(),
        FakeClock(),
        HeldPace(),
    )
    adopt_built(loop, WATCHED)
    loop._lesson.scripts = dict(scripts)
    return loop


def discard_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in session_messages(caplog) if m.startswith("tag.discarded ")]


async def test_scene_ones_cue_goes_out_with_its_clauses_first_audio(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    first = said("ratio", 1)[0]
    speaker = HeldClauseSpeaker(log, first)
    speaker.play.set()
    page = FakePage(log)
    loop = held_clause_loop(log, speaker, page)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(speaker.played.wait(), HANG_GUARD_S)

        (cue,) = sent(log, "lesson.cue")
        (caption,) = sent(log, "caption")
        assert caption["text"] == first
        assert log.index(("send_json", cue)) == log.index(("send_json", caption)) + 1
        assert cue["tag"] == scene_cue(1, "ratio")
        assert cue["chunk_id"] == speaker.chunks[0].id
        assert (cue["lead_ms"], cue["audio_ms"]) == (caption["lead_ms"], 0) == (120, 0)
        messages = session_messages(caplog)
        assert not [m for m in messages if m.startswith("chunk.played ")]
        line = f"lesson.cue turn_id=turn-1 cue_id=1 kind=scene n=1 chunk_id={cue['chunk_id']}"
        assert f"{line} lead_ms=120" in messages

        speaker.finish.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)


async def test_no_scene_cue_goes_out_ahead_of_its_clauses_first_audio() -> None:
    log: list[tuple[str, object]] = []
    speaker = HeldClauseSpeaker(log, said("ratio", 1)[0])
    speaker.finish.set()
    page = FakePage(log)
    loop = held_clause_loop(log, speaker, page)

    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(speaker.reached_play.wait(), HANG_GUARD_S)

    assert sent(log, "lesson.cue") == [] and loop._lesson.sent == []
    assert sent(log, "caption") == []

    speaker.play.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    assert sent(log, "lesson.cue")[0]["tag"] == scene_cue(1, "ratio")
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)


async def test_scene_ones_step_cue_in_the_same_clause_waits_for_on_spoken() -> None:
    log: list[tuple[str, object]] = []
    # the first step's words are withheld, so its scene cue rides with the next step's cue
    carrier = said("ratio", 2)[0]
    speaker = HeldClauseSpeaker(log, carrier)
    speaker.play.set()
    page = FakePage(log)
    scripts = with_chunk("ratio", 1, False, UNGROUNDED)
    loop = held_clause_loop(log, speaker, page, scripts)

    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(speaker.played.wait(), HANG_GUARD_S)

    (scene,) = sent(log, "lesson.cue")
    assert scene["tag"] == scene_cue(1, "ratio")
    assert (scene["lead_ms"], scene["audio_ms"]) == (120, 0)

    speaker.finish.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    first, step, *_ = sent(log, "lesson.cue")
    assert first == scene
    assert step["tag"] == step_cue(2)
    assert step["chunk_id"] == scene["chunk_id"]
    assert (step["lead_ms"], step["audio_ms"]) == (300, 900)
    assert log.index(("send_json", scene)) < log.index(("send_json", step))
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)


async def test_a_later_scenes_cue_waits_for_on_spoken() -> None:
    log: list[tuple[str, object]] = []
    speaker = HeldClauseSpeaker(log, said("clip", 1)[0])
    speaker.play.set()
    page = FakePage(log)
    loop = held_clause_loop(log, speaker, page, replies=2)

    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(speaker.played.wait(), HANG_GUARD_S)

    assert scene_cue(2, "clip") not in [cue["tag"] for cue in sent(log, "lesson.cue")]

    speaker.finish.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    (later,) = [cue for cue in sent(log, "lesson.cue") if cue["tag"] == scene_cue(2, "clip")]
    assert (later["lead_ms"], later["audio_ms"]) == (300, 900)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)


async def test_the_caption_that_opens_a_scene_names_it() -> None:
    log: list[tuple[str, object]] = []
    first = said("ratio", 1)[0]
    speaker = HeldClauseSpeaker(log, first)
    speaker.play.set()
    speaker.finish.set()
    loop = held_clause_loop(log, speaker, FakePage(log))

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    captions = sent(log, "caption")
    assert [c["scene_id"] for c in captions if c["text"] == first] == ["ratio"]
    assert {c["scene_id"] for c in captions if c["text"] != first} == {None}

    log = []
    second = said("clip", 1)[0]
    speaker = HeldClauseSpeaker(log, second)
    speaker.play.set()
    loop = held_clause_loop(log, speaker, FakePage(log), replies=2)

    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(speaker.played.wait(), HANG_GUARD_S)

    (caption,) = [c for c in sent(log, "caption") if c["text"] == second]
    assert caption["scene_id"] == "clip"
    assert scene_cue(2, "clip") not in [cue["tag"] for cue in sent(log, "lesson.cue")]

    speaker.finish.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)


async def test_a_marker_ahead_of_scene_ones_cue_keeps_the_whole_list_on_on_spoken() -> None:
    log: list[tuple[str, object]] = []
    page = FakePage(log)
    loop = TurnLoop(
        concept_cfg(),
        ScriptedSource([]),
        FakeSearch(log, found()),
        FakeSpeaker(log),
        page,
        FakeReasoning(log, [], asyncio.Event()),
        FakeRegistry(log),
        FakeClock(),
        HeldPace(),
    )
    adopt_built(loop, WATCHED)
    chunk = Chunk(7, "The ratio compares two policies.")
    markers = [Marker("step", 1), Marker("scene", 1), Marker("step", 2)]
    loop._barriers["turn-1"] = loop._barrier
    loop._due["turn-1"] = {chunk.id: list(markers)}
    loop._started["turn-1"] = []

    await loop._caption("turn-1")(chunk, 120)

    assert sent(log, "lesson.cue") == [] and loop._lesson.sent == []
    assert loop._due["turn-1"][chunk.id] == markers

    await loop._spoken("turn-1", True)(chunk, 300, 900)

    scene, step = sent(log, "lesson.cue")
    assert (scene["tag"], step["tag"]) == (scene_cue(1, "ratio"), step_cue(2))
    assert (
        (scene["lead_ms"], scene["audio_ms"]) == (step["lead_ms"], step["audio_ms"]) == (300, 900)
    )
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)


async def test_a_barrier_moved_before_the_first_audio_discards_scene_ones_cue_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = HeldClauseSpeaker(log, said("ratio", 1)[0], gate=hold, hold_at=1)
    page = FakePage(log)
    loop = held_clause_loop(log, speaker, page)
    discard = "tag.discarded turn_id=turn-1 count=1 reason=barrier"

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(speaker.reached_play.wait(), HANG_GUARD_S)
        loop._sync("barge_in")
        speaker.play.set()
        await asyncio.wait_for(speaker.played.wait(), HANG_GUARD_S)

        assert discard_lines(caplog) == [discard]
        assert sent(log, "lesson.cue") == [] and loop._lesson.sent == []

        speaker.finish.set()
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)

        assert discard_lines(caplog) == [discard]
        assert sent(log, "lesson.cue") == [] and loop._lesson.sent == []

        hold.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)


async def test_a_barge_in_before_the_first_audio_cancels_the_turn_with_no_scene_cue() -> None:
    log: list[tuple[str, object]] = []
    speaker = HeldClauseSpeaker(log, said("ratio", 1)[0])
    page = FakePage(log)
    barge = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=CONCEPT_TEXT), barge, SpeechStarted(), stop])
    loop = held_clause_loop(log, speaker, page, source=source)

    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(speaker.reached_play.wait(), HANG_GUARD_S)
    turn = turn_task()
    await pull_past(source, barge)
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert turn.cancelled()
    assert sent(log, "lesson.cue") == [] and loop._lesson.sent == []
    assert loop._lesson.scene_tag(1) is None
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)


async def test_a_barge_in_after_scene_ones_cue_drops_it_at_the_page_and_the_next_turn_reopens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = HeldClauseSpeaker(log, said("ratio", 1)[0])
    speaker.play.set()
    page = FakePage(log, syncs=False)
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [EndOfTurn(text=CONCEPT_TEXT), barge, SpeechStarted(), resume, EndOfTurn(text=SECOND_TEXT)]
    )
    loop = held_clause_loop(log, speaker, page, source=source, replies=2)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(speaker.played.wait(), HANG_GUARD_S)
        (opening,) = sent(log, "lesson.cue")
        turn = turn_task()
        await pull_past(source, barge)
        await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)

        assert turn.cancelled()
        assert sent(log, "lesson.cue") == [opening]
        assert not [m for m in session_messages(caplog) if m.startswith("chunk.played ")]

        speaker.finish.set()
        page.answer_sync()
        resume.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    again = next(cue for cue in sent(log, "lesson.cue") if cue != opening)
    assert opening["tag"] == again["tag"] == scene_cue(1, "ratio")
    assert again["barrier"] == opening["barrier"] + 1
    assert "lesson.ack cue_id=1 outcome=dropped reason=barrier" in session_messages(caplog)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)


async def test_scene_ones_cue_is_sent_once_and_not_again_from_on_spoken(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = SplitTimedSpeaker(log)
    page = FakePage(log)
    loop = held_clause_loop(log, speaker, page)
    caplog.set_level(logging.INFO, logger="tutor.lesson")

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    scene, *steps = sent(log, "lesson.cue")
    assert scene["tag"] == scene_cue(1, "ratio")
    assert (scene["lead_ms"], scene["audio_ms"]) == (120, 0)
    assert [cue["tag"] for cue in steps] == [step_cue(2), step_cue(3)]
    lesson = [record.getMessage() for record in caplog.records if record.name == "tutor.lesson"]
    assert not [m for m in lesson if m.startswith("scene.dropped ")]
    messages = session_messages(caplog)
    assert len([m for m in messages if m.startswith("lesson.cue ") and "kind=scene" in m]) == 1


async def test_the_played_end_comes_from_on_spoken(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    speaker = SplitTimedSpeaker(log)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    source = ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished])
    clock = SetClock()
    clock.now = 5.0
    loop = TurnLoop(
        config(tmp_path),
        source,
        FakeSearch(log, found()),
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        clock,
    )

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)
    await loop.aclose()

    assert speaker.utterances == [SPOKEN_CLAUSES]
    assert loop._played_end == pytest.approx(5.0 + (300 + 900) / 1000)


async def test_speech_onset_logs_its_lag(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log, timings=[(0, 1000)] * 4)
    reasoning = FakeReasoning(
        log, spoken_chunks(["Which way ", "does it drain?"]), speaker.received
    )
    clock = SetClock()
    clock.now = 9.0

    class Onsets(ScriptedSource):
        async def events(self) -> AsyncIterator[InputEvent]:
            yield SpeechStarted()
            yield EndOfTurn(text=USER_TEXT)
            await speaker.finished.wait()
            clock.now = 12.5
            yield SpeechStarted()
            yield SpeechStarted()

    loop = TurnLoop(
        config(tmp_path),
        Onsets([]),
        FakeSearch(log, found()),
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        clock,
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await loop.aclose()

    assert speaker.utterances == [["Which way does it drain?"]]
    assert [m for m in session_messages(caplog) if m.startswith("turn.onset ")] == [
        "turn.onset ms=none question=false",
        "turn.onset ms=2500 question=true",
        "turn.onset ms=2500 question=false",
    ]


CUE_WATCH = "lesson-cue-watch"
GRACE_S = 10.0


def graced_cfg() -> TurnLoopConfig:
    return concept_cfg().model_copy(update={"cue_ack_grace_s": GRACE_S})


def cue_watches(loop: TurnLoop) -> list[asyncio.Task[None]]:
    return [task for task in loop._background if task.get_name() == CUE_WATCH]


async def release_watches(loop: TurnLoop, pace: HeldPace) -> None:
    watches = cue_watches(loop)
    assert watches
    while pending := [watch for watch in watches if not watch.done()]:
        await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)
        pace.release_once()
        await asyncio.wait_for(
            asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED), HANG_GUARD_S
        )


def unacked_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in session_messages(caplog) if m.startswith("lesson.cue_unacked ")]


async def test_a_cue_left_unacked_past_its_grace_logs_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    pace = HeldPace(log)
    loop = watched_loop(log, FakeSpeaker(log), FakePage(log), graced_cfg(), pace)

    with caplog.at_level(logging.WARNING, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await release_watches(loop, pace)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert pace.waits == [GRACE_S] * 3
    unacked = unacked_lines(caplog)
    assert unacked.count("lesson.cue_unacked epoch=1 cue_id=1 kind=scene n=1 waited_ms=10000") == 1
    assert sorted(unacked) == [
        "lesson.cue_unacked epoch=1 cue_id=1 kind=scene n=1 waited_ms=10000",
        "lesson.cue_unacked epoch=1 cue_id=2 kind=step n=2 waited_ms=10000",
        "lesson.cue_unacked epoch=1 cue_id=3 kind=step n=3 waited_ms=10000",
    ]


async def test_a_fired_ack_before_the_grace_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    pace = HeldPace(log)
    loop = watched_loop(log, FakeSpeaker(log), FakePage(log, fires=True), graced_cfg(), pace)

    with caplog.at_level(logging.WARNING, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        assert loop._lesson.sent == []
        await release_watches(loop, pace)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert pace.waits == [GRACE_S] * 3
    assert unacked_lines(caplog) == []


async def test_a_cue_synced_away_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    log: list[tuple[str, object]] = []
    pace = HeldPace(log)
    page = FakePage(log, syncs=False)
    loop = watched_loop(log, FakeSpeaker(log), page, graced_cfg(), pace)

    with caplog.at_level(logging.WARNING, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        assert [entry.cue_id for entry in loop._lesson.sent] == [1, 2, 3]
        page.reply(RESTORE)
        (sync,) = sent(log, "lesson.sync")
        page.reply(
            {
                "type": "lesson.synced",
                "epoch": 1,
                "barrier": sync["barrier"],
                "scene_id": "ratio",
                "step": 1,
                "revision": 3,
                "last_cue": 0,
            }
        )
        assert loop._lesson.sent == []
        await release_watches(loop, pace)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert pace.waits == [GRACE_S] * 3
    assert unacked_lines(caplog) == []


async def test_a_cue_from_an_earlier_epoch_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    pace = HeldPace(log)
    loop = watched_loop(log, FakeSpeaker(log), FakePage(log), graced_cfg(), pace)

    with caplog.at_level(logging.WARNING, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        loop._epoch = 2
        await release_watches(loop, pace)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert pace.waits == [GRACE_S] * 3
    assert [entry.cue_id for entry in loop._lesson.sent] == [1, 2, 3]
    assert unacked_lines(caplog) == []


async def test_a_zero_grace_starts_no_watch() -> None:
    log: list[tuple[str, object]] = []
    pace = HeldPace(log)
    loop = watched_loop(log, FakeSpeaker(log), FakePage(log), concept_cfg(), pace)

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    assert len(sent(log, "lesson.cue")) == 3
    assert cue_watches(loop) == []
    assert pace.waits == []
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)


async def test_aclose_cancels_a_waiting_watch(caplog: pytest.LogCaptureFixture) -> None:
    log: list[tuple[str, object]] = []
    pace = HeldPace(log)
    loop = watched_loop(log, FakeSpeaker(log), FakePage(log), graced_cfg(), pace)

    with caplog.at_level(logging.WARNING, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        watches = cue_watches(loop)
        assert len(watches) == 3
        await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert all(watch.cancelled() for watch in watches)
    assert cue_watches(loop) == []
    assert unacked_lines(caplog) == []


async def test_a_tag_in_the_follow_up_round_is_stripped_and_dropped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        [SEARCH_CALL],
        speaker.received,
        follow_up=spoken_chunks(["<scene 1>Both call sites ", "drain it."]),
    )
    loop = TurnLoop(
        config(tmp_path),
        SerialSource([USER_TEXT]),
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        FakeRegistry(log),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert sent(log, "lesson.cue") == []
    assert "tag.dropped turn_id=turn-1 kind=scene reason=voice chars=7" in session_messages(caplog)
    assert not any("<" in text for text in spoken_texts(speaker))


async def test_a_cue_checked_after_a_failed_ack_in_the_same_reply_is_discarded(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    page = FakePage(log, syncs=False)
    loop = watched_loop(log, speaker, page)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
        (opening,) = sent(log, "lesson.cue")
        page.fail(1, "runtime")
        (sync,) = sent(log, "lesson.sync")
        assert log[-1] == ("send_json", sync)
        hold.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert sent(log, "lesson.cue") == [opening]
    assert loop._lesson.sent == [] and loop._lesson.resync
    assert "tag.discarded turn_id=turn-1 count=1 reason=barrier" in session_messages(caplog)
    await loop.aclose()


async def test_a_question_sounding_after_a_failed_ack_opens_no_card(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    page = FakePage(log, syncs=False)
    reasoning = FakeReasoning(log, [], speaker.received, turns=[spoken_chunks(["go_on"])])
    loop = concept_loop(
        log, SerialSource([CONCEPT_TEXT]), speaker, reasoning, transport=page, pace=HeldPace()
    )
    adopt_built(loop, LESSON)
    loop._lesson.scripts = dict(SCRIPTS)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
        page.fail(1, "runtime")
        hold.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert speaker.utterances == [PREPARED_OPENING]
    (sync,) = sent(log, "lesson.sync")
    (caption,) = [c for c in sent(log, "caption") if c["text"] == PREPARED_QUESTION[-1]]
    assert log.index(("send_json", sync)) < log.index(("send_json", caption))
    assert "tag.discarded turn_id=turn-1 count=1 reason=barrier" in session_messages(caplog)
    assert ("ratio", 2) not in loop._lesson.asked
    assert sent(log, "question.card") == []
    await loop.aclose()


async def test_a_barge_in_after_a_cue_went_out_drops_it_at_the_page_and_the_next_turn_waits(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    page = FakePage(log, syncs=False)
    turns = [spoken_chunks(["go_on"]), spoken_chunks(["Back to the ratio then."])]
    reasoning = FakeReasoning(log, [], speaker.received, turns=turns)
    barge = asyncio.Event()
    resume = asyncio.Event()
    source = ScriptedSource(
        [EndOfTurn(text=CONCEPT_TEXT), barge, SpeechStarted(), resume, EndOfTurn(text=SECOND_TEXT)]
    )
    pace = HeldPace(log)
    loop = TurnLoop(
        concept_cfg(),
        source,
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        FakeRegistry(log),
        FakeClock(),
        pace,
    )
    adopt_built(loop, LESSON)
    loop._lesson.scripts = dict(SCRIPTS)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    (opening,) = sent(log, "lesson.cue")
    turn = turn_task()
    await pull_past(source, barge)
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)

    assert turn.cancelled()
    assert sent(log, "lesson.cue") == [opening]
    await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)
    page.arrival("transcript").clear()
    resume.set()
    await asyncio.wait_for(page.arrival("transcript").wait(), HANG_GUARD_S)
    assert heard_at(log, SECOND_TEXT) is None

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        page.answer_sync()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert speaker.utterances[1] == ["Back to the ratio then.", *PREPARED_OPENING]
    assert [entry.cue_id for entry in loop._lesson.sent] == [2]
    assert loop._lesson.acked == Cursor(scene=0, step=0)
    assert "lesson.ack cue_id=1 outcome=dropped reason=barrier" in session_messages(caplog)
    await loop.aclose()


async def test_a_reply_cut_by_a_barge_in_never_sends_the_cue_of_its_later_chunk() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    page = FakePage(log, syncs=False)
    reasoning = FakeReasoning(log, [], speaker.received, turns=[spoken_chunks(["go_on"])])
    barge = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=CONCEPT_TEXT), barge, SpeechStarted(), stop])
    loop = TurnLoop(
        concept_cfg(),
        source,
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        FakeRegistry(log),
        FakeClock(),
        HeldPace(),
    )
    adopt_built(loop, WATCHED)
    loop._lesson.scripts = dict(WATCHED_SCRIPTS)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    (opening,) = sent(log, "lesson.cue")
    turn = turn_task()
    await pull_past(source, barge)
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert opening["tag"] == scene_cue(1, "ratio")
    assert sent(log, "lesson.cue") == [opening]
    await loop.aclose()


async def test_a_cue_before_a_withheld_clause_rides_the_next_admitted_clause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(log, [], speaker.received, turns=[spoken_chunks(["go_on"])])
    loop = TurnLoop(
        concept_cfg(),
        SerialSource([CONCEPT_TEXT]),
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        TurnRegistry(),
    )
    adopt_built(loop, LESSON)
    loop._lesson.scripts = with_chunk("ratio", 1, False, f"{UNGROUNDED} They agree at one.")

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances == [["They agree at one.", *said("ratio", 2, True)]]
    messages = session_messages(caplog)
    assert "turn.chunk_withheld turn_id=turn-1 source=model ungrounded=1" in messages
    (cue,) = sent(log, "lesson.cue")
    assert cue["tag"] == scene_cue(1, "ratio")
    (carrier,) = [chunk for chunk in speaker.chunks if chunk.text == "They agree at one."]
    assert cue["chunk_id"] == carrier.id
    (caption,) = [caption for caption in sent(log, "caption") if caption["text"] == carrier.text]
    assert log.index(("send_json", cue)) == log.index(("send_json", caption)) + 1


async def test_a_failed_ack_while_a_cue_push_waits_discards_the_next_marker_of_that_chunk(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = HeldCuePage(log)
    reasoning = FakeReasoning(log, [], speaker.received, turns=[spoken_chunks(["go_on"])])
    loop = TurnLoop(
        concept_cfg(),
        SerialSource([CONCEPT_TEXT]),
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        TurnRegistry(),
        FakeClock(),
        HeldPace(),
    )
    adopt_built(loop, WATCHED)
    loop._lesson.scripts = with_chunk("ratio", 1, False, UNGROUNDED)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(page.holding.wait(), HANG_GUARD_S)
        page.fail(1, "runtime")
        page.release.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    (cue,) = sent(log, "lesson.cue")
    assert cue["tag"] == scene_cue(1, "ratio")
    (carrier,) = [chunk for chunk in speaker.chunks if chunk.id == cue["chunk_id"]]
    assert carrier.text == said("ratio", 2)[0]
    assert [without_seq(sync) for sync in sent(log, "lesson.sync")] == [
        {"type": "lesson.sync", "epoch": 1, "barrier": 1}
    ]
    discards = [m for m in session_messages(caplog) if m.startswith("tag.discarded ")]
    assert discards == ["tag.discarded turn_id=turn-1 count=1 reason=barrier"] * 2
    assert loop._lesson.sent == []
    await loop.aclose()


async def test_the_voice_prompt_is_the_lesson_block_under_the_system_text() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    loop = concept_loop(log, SerialSource([CONCEPT_TEXT]), speaker, reasoning)

    await asyncio.wait_for(loop.run(), HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    (prompt,) = reasoning.prompts
    assert prompt.system.startswith(f"{SYSTEM}\n\nSubject: PPO\n\n")
    assert prompt.system.endswith(lesson_block(LessonState()))
    assert "<outcome>" not in prompt.system and "<visual>" not in prompt.system


def taught(plan: LessonPlan) -> LessonPlan:
    body = plan.model_dump()
    for scene in body["scenes"]:
        for step in scene["steps"]:
            step["teach"] = step["teach"] or "The idea this step carries, said about the subject."
    return LessonPlan.model_validate(body)


def lesson_cfg(plan: LessonPlan = LESSON) -> TurnLoopConfig:
    return TurnLoopConfig(**{**dict(concept_cfg()), "planned": True, "lesson": taught(plan)})


def test_a_fixed_lesson_is_checked_like_a_scene() -> None:
    bare = LESSON.model_copy(deep=True)
    bare.scenes[0].steps[1].expects = []
    kindless = LESSON.model_copy(deep=True)
    kindless.scenes[0].steps[1].kind = None

    for plan, sentence in [
        (bare, "step 2 asks without expects"),
        (kindless, "step 2 asks without a kind"),
    ]:
        with pytest.raises(ValidationError) as caught:
            lesson_cfg(plan)
        (error,) = caught.value.errors()
        assert str(error["ctx"]["error"]) == "scene ratio: planner: error: " + sentence
    assert lesson_cfg().lesson == taught(LESSON)


def opened() -> asyncio.Event:
    gate = asyncio.Event()
    gate.set()
    return gate


async def test_a_fixed_lesson_opens_without_a_planner() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(log, [], speaker.received)
    two = LessonPlan.model_validate(
        {**LESSON.model_dump(), "scenes": LESSON.model_dump()["scenes"][:2]}
    )
    stop = asyncio.Event()
    loop = TurnLoop(
        concept_cfg().model_copy(update={"planned": True, "lesson": two}),
        ScriptedSource([stop]),
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        FakeRegistry(log),
        build=FakeBuild(log),
    )
    loop._lesson.scripts = dict(SCRIPTS)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(speaker.finished.wait(), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert reasoning.prompts == []
    assert speaker.utterances == [PREPARED_OPENING]
    assert sent(log, "transcript") == []
    assert loop._transcript.history(before="none")[0] == Message(role="user", content=OPENING_TEXT)
    first_state = sent(log, "lesson.state")[0]
    assert without_seq(first_state) == {
        "type": "lesson.state",
        "scenes": [
            {"id": "ratio", "title": "The ratio", "status": "planned"},
            {"id": "clip", "title": "The clip", "status": "planned"},
        ],
        "current": None,
        "wait": None,
    }
    called = {name for name, _ in reasoning.every}
    assert not called & {MAP_CORE_TOOL, ROUTE_TOOL, SCENE_TOOL, "write_plan"}
    assert called <= {SCRIPT_TOOL}


async def test_a_planned_session_leads(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log, hold_at=1)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        spoken_chunks(LEAD_DELTAS),
        speaker.received,
        side={MAP_CORE_TOOL: [core_call()]},
    )
    answers = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([answers, EndOfTurn(text=GREETING_REPLY), stop])
    loop = TurnLoop(
        concept_cfg().model_copy(update={"planned": True, "state_dir": tmp_path}),
        source,
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        FakeRegistry(log),
        pace=RecordingPace(),
        build=FakeBuild(log, per_step=True),
    )
    lines = Lines()
    watched = logging.getLogger("tutor.session")
    level = watched.level
    watched.setLevel(logging.INFO)
    watched.addHandler(lines)
    running = asyncio.create_task(loop.run())
    try:
        await lines.until("turn.spoken turn_id=turn-1")
        held = [" ".join(utterance) for utterance in speaker.utterances]
        voiced = [prompt.system for prompt in reasoning.voiced]
        unmapped = (list(reasoning.side_prompts[MAP_CORE_TOOL]), loop._phase)
        await pull_past(source, answers)
        await lines.until("map.result")
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
    finally:
        running.cancel()
        await asyncio.wait_for(asyncio.wait([running]), HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)
        watched.removeHandler(lines)
        watched.setLevel(level)

    assert held == [OPENED]
    assert voiced == [HELLO_PROMPT, GREETING_PROMPT]
    assert unmapped == ([], "opening")
    assert sent(log, "lesson.state")[0]["wait"] == "map"
    assert lines.starting("map.result source=fresh")
    assert lines.starting("lead.greeting") == ["lead.greeting"]
    assert not [name for name, _ in reasoning.every if name in (ROUTE_TOOL, "write_plan")]


async def test_the_grounded_prompt_history_drops_the_lead_texts() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), speaker.received)
    opened = asyncio.Event()
    source = ScriptedSource([EndOfTurn(text=OPENING_TEXT), opened, EndOfTurn(text=SECOND_TEXT)])
    loop = concept_loop(log, source, speaker, reasoning)

    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(speaker.finished.wait(), HANG_GUARD_S)
    opened.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    opening, answer = reasoning.prompts
    assert opening.user_text == OPENING_TEXT
    assert answer.user_text == SECOND_TEXT
    assert answer.history == [Message(role="assistant", content=" ".join(SPOKEN_CLAUSES))]


async def test_a_fired_scene_cue_publishes_the_list_with_its_scene_current() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = FakeReasoning(log, [], speaker.received)
    stop = asyncio.Event()
    loop = concept_loop(
        log, ScriptedSource([stop]), speaker, reasoning, cfg=lesson_cfg(), transport=page
    )
    loop._lesson.scripts = dict(SCRIPTS)
    running = asyncio.create_task(loop.run())

    state = await asyncio.wait_for(
        page.state_where(lambda payload: payload["current"] == "ratio"), HANG_GUARD_S
    )
    (fired,) = sent(log, "lesson.cue")
    assert log.index(("send_json", fired)) < log.index(("send_json", state))
    assert [row["status"] for row in state["scenes"]][1:] == ["building", "planned"]
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)
    assert loop._lesson.acked == Cursor(scene=1, step=1)


SECOND_CONCEPT_TEXT = "and the ratio"


async def test_an_interrupted_opening_leaves_the_next_turn_to_open_the_lesson() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        spoken_chunks(SPOKEN_DELTAS),
        speaker.received,
    )
    barge = asyncio.Event()
    answered = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource(
        [
            barge,
            SpeechStarted(),
            EndOfTurn(text=CONCEPT_TEXT),
            answered,
            EndOfTurn(text=SECOND_CONCEPT_TEXT),
            stop,
        ]
    )
    loop = concept_loop(log, source, speaker, reasoning, cfg=lesson_cfg(), transport=page)
    loop._lesson.scripts = dict(SCRIPTS)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    opening = turn_task("turn-1")
    await pull_past(source, barge)
    hold.set()
    await asyncio.wait_for(asyncio.wait([opening, turn_task("turn-2")]), HANG_GUARD_S)
    assert opening.cancelled()
    await pull_past(source, answered)
    await asyncio.wait_for(asyncio.wait([turn_task("turn-3")]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert heard_texts(reasoning)[0] == CONCEPT_TEXT
    assert reasoning.prompts[0].system == LIVE_PROMPT
    assert speaker.utterances[1] == [*SPOKEN_CLAUSES, *PREPARED_OPENING]


class LineSeen(logging.Handler):
    def __init__(self, line: str) -> None:
        super().__init__()
        self._line = line
        self.seen = asyncio.Event()

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith(self._line):
            self.seen.set()


@contextlib.contextmanager
def line_seen(line: str, name: str = "tutor.session") -> Iterator[asyncio.Event]:
    handler = LineSeen(line)
    watched = logging.getLogger(name)
    level = watched.level
    watched.setLevel(logging.INFO)
    watched.addHandler(handler)
    try:
        yield handler.seen
    finally:
        watched.removeHandler(handler)
        watched.setLevel(level)


def builder_task() -> asyncio.Task[None]:
    (task,) = [task for task in asyncio.all_tasks() if task.get_name() == "lesson-builder"]
    return task


def waits_on(wait: str | None) -> Callable[[dict[str, object]], bool]:
    def match(payload: dict[str, object]) -> bool:
        return payload.get("wait") == wait

    return match


def holding_for(scene_id: str) -> Callable[[dict[str, object]], bool]:
    def match(payload: dict[str, object]) -> bool:
        return (
            waits_on("picture")(payload)
            and status_is(scene_id, "building")(payload)
            and status_is("ratio", "built")(payload)
        )

    return match


def status_is(scene_id: str, status: str) -> Callable[[dict[str, object]], bool]:
    def match(payload: dict[str, object]) -> bool:
        rows = typing.cast(list[dict[str, str]], payload["scenes"])
        return any(row["id"] == scene_id and row["status"] == status for row in rows)

    return match


def queue_reasoning(
    log: list[tuple[str, object]],
    speaker: FakeSpeaker,
    live: list[str],
    scripts: list[list[TurnChunk]] | None = None,
    script_gates: list[asyncio.Event] | None = None,
) -> FakeReasoning:
    return FakeReasoning(
        log,
        spoken_chunks(SPOKEN_DELTAS),
        speaker.received,
        turns=[spoken_chunks(live)],
        scripts=scripts,
        script_gates=script_gates,
    )


async def test_one_scene_builds_ahead_of_the_page() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = queue_reasoning(log, speaker, ["answered_right"])
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="one"), stop])
    loop = split_loop(log, source, speaker, reasoning, page, build=FakeBuild(log))
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(page.seen("lesson.scene", 1), HANG_GUARD_S)
    await opening_done(page)
    assert pushed(log) == ["ratio"]
    log.append(("fired", "ratio"))
    page.fire(1)
    await asyncio.wait_for(page.seen("lesson.scene", 2), HANG_GUARD_S)
    await turn_after(source, first, "turn-2")
    page.fire(2)
    page.fire(3)
    log.append(("fired", "clip"))
    page.fire(4)
    await asyncio.wait_for(page.seen("lesson.scene", 3), HANG_GUARD_S)

    second, third = sent(log, "lesson.scene")[1:]
    assert pushed(log) == ["ratio", "clip", "epochs"]
    assert log.index(("fired", "ratio")) < log.index(("send_json", second))
    assert log.index(("fired", "clip")) < log.index(("send_json", third))
    assert sent(log, "scene.show") == []
    assert loop._lesson.committed == {"ratio", "clip", "epochs"}
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)


async def test_scene_two_is_checked_only_after_scene_one_opens() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = queue_reasoning(log, speaker, [])
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, build=FakeBuild(log))

    with line_seen("scene.held scene_id=clip") as held:
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(page.seen("lesson.cue", 1), HANG_GUARD_S)
    assert pushed(log) == ["ratio"] and "ratio" in loop._lesson.built
    log.append(("fired", "ratio"))
    page.fire(1)
    await asyncio.wait_for(page.seen("lesson.scene", 2), HANG_GUARD_S)

    assert log.index(("fired", "ratio")) < log.index(("send_json", sent(log, "lesson.scene")[1]))
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)


class WatchedWaits(asyncio.Event):
    def __init__(self) -> None:
        super().__init__()
        self.waiting = asyncio.Event()

    async def wait(self) -> typing.Literal[True]:
        self.waiting.set()
        return await super().wait()


def holding(
    log: list[tuple[str, object]],
    source: InputPath,
    speaker: FakeSpeaker,
    reasoning: FakeReasoning,
    page: FakePage,
    build: FakeBuild,
) -> tuple[TurnLoop, WatchedWaits]:
    loop = split_loop(log, source, speaker, reasoning, page, build=build)
    watched = WatchedWaits()
    loop._build_waits = watched
    return loop, watched


def held_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [line for line in session_messages(caplog) if line.startswith("speech.held ")]


def cue_scene(cue: dict[str, object]) -> object:
    return typing.cast(dict[str, object], cue["tag"])["scene_id"]


def scene_cues(log: list[tuple[str, object]]) -> list[dict[str, object]]:
    return [
        cue
        for cue in sent(log, "lesson.cue")
        if typing.cast(dict[str, object], cue["tag"])["kind"] == "scene"
    ]


async def test_the_opening_holds_its_first_chunk_until_scene_one_is_built(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.session")
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    built = asyncio.Event()
    reasoning = queue_reasoning(log, speaker, [])
    stop = asyncio.Event()
    source = ScriptedSource([stop])
    loop, watched = holding(log, source, speaker, reasoning, page, FakeBuild(log, gates=[built]))
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(watched.waiting.wait(), HANG_GUARD_S)
    assert speaker.chunks == [] and "ratio" not in loop._lesson.built
    built.set()
    await opening_done(page)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances == [PREPARED_OPENING]
    (cue,) = scene_cues(log)
    assert log.index(("send_json", sent(log, "caption")[0])) < log.index(("send_json", cue))
    (line,) = held_lines(caplog)
    assert line.startswith("speech.held turn_id=turn-1 scene_id=ratio ms=")
    assert line.endswith(" outcome=built")
    messages = session_messages(caplog)
    assert messages.index("scene.built scene_id=ratio steps=3") < messages.index(line)


async def test_the_opening_holds_without_a_bound(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.session")
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    fourth = asyncio.Event()
    reasoning = queue_reasoning(log, speaker, [])
    four = four_step_scene("ratio")
    build = FakeBuild(
        log,
        results={"ratio": [four, four, four]},
        gates=[opened(), opened(), opened(), fourth],
    )
    stop = asyncio.Event()
    source = ScriptedSource([stop])
    loop, watched = holding(log, source, speaker, reasoning, page, build)

    with line_seen("scene.build scene_id=ratio attempt=4") as retried:
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(watched.waiting.wait(), HANG_GUARD_S)
        await asyncio.wait_for(retried.wait(), HANG_GUARD_S)
    assert speaker.chunks == [] and not turn_task("turn-1").done()
    assert "ratio" not in loop._lesson.built
    fourth.set()
    await opening_done(page)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances == [PREPARED_OPENING]
    (line,) = held_lines(caplog)
    assert line.endswith(" outcome=built")
    messages = session_messages(caplog)
    for attempt in (1, 2, 3):
        assert f"scene.attempt_failed scene_id=ratio attempt={attempt} reason=count" in messages
    assert len(builds(build, "ratio")) == 4


async def test_the_opening_waits_through_refusals_until_scene_one_is_built(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.session")
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    second = asyncio.Event()
    reasoning = queue_reasoning(log, speaker, [])
    four = four_step_scene("ratio")
    build = FakeBuild(log, results={"ratio": [four, four]}, gates=[opened(), second])
    stop = asyncio.Event()
    source = ScriptedSource([stop])
    loop, watched = holding(log, source, speaker, reasoning, page, build)

    with line_seen("scene.build scene_id=ratio attempt=2") as retried:
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(watched.waiting.wait(), HANG_GUARD_S)
        await asyncio.wait_for(retried.wait(), HANG_GUARD_S)
    assert speaker.chunks == [] and "ratio" not in loop._lesson.built
    second.set()
    await opening_done(page)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances == [PREPARED_OPENING]
    (line,) = held_lines(caplog)
    assert line.startswith("speech.held turn_id=turn-1 scene_id=ratio ms=")
    assert line.endswith(" outcome=built")
    messages = session_messages(caplog)
    assert "scene.attempt_failed scene_id=ratio attempt=2 reason=count" in messages
    assert messages.index("scene.built scene_id=ratio steps=3") < messages.index(line)
    assert len(builds(build, "ratio")) == 3


async def plan_lines(
    caplog: pytest.LogCaptureFixture, captions: CaptionLog | None
) -> tuple[list[str], TurnLoop, FakeBuild]:
    caplog.set_level(logging.INFO, logger="tutor.session")
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    four = four_step_scene("ratio")
    build = FakeBuild(log, results={"ratio": [four, four]})
    stop = asyncio.Event()
    source = ScriptedSource([stop])
    reasoning = queue_reasoning(log, speaker, [])
    loop = split_loop(log, source, speaker, reasoning, page, build=build, captions=captions)

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)
    if captions is not None:
        await captions.aclose()
    return session_messages(caplog), loop, build


async def test_a_scene_build_logs_its_plan(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    messages, loop, build = await plan_lines(caplog, CaptionLog(tmp_path / "captions.jsonl"))

    plans = [m.split(" ", 2) for m in messages if m.startswith("scene.plan ")]
    firsts = [
        m.split(" ")[1]
        for m in messages
        if m.startswith("scene.build ") and m.endswith(" attempt=1")
    ]
    assert len(builds(build, "ratio")) == 3
    assert "scene_id=ratio" in firsts
    assert [scene_id for _, scene_id, _ in plans] == firsts
    scenes = {scene.id: scene for scene in loop._lesson.plan.scenes}
    for _, scene_id, plan in plans:
        assert plan.startswith("plan={")
        assert (
            Scene.model_validate_json(plan.removeprefix("plan="))
            == scenes[scene_id.removeprefix("scene_id=")]
        )


async def test_without_saved_captions_no_cut_text_or_plan_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cuts = await cut_lines(tmp_path, caplog, None)
    caplog.clear()
    messages, _, build = await plan_lines(caplog, None)

    assert cuts == ["said.cut turn_id=turn-1 kind=filler"]
    assert len(builds(build, "ratio")) == 3
    assert "scene.build scene_id=ratio attempt=1" in messages
    assert not [m for m in messages if m.startswith("scene.plan")]


async def test_a_built_scene_one_opens_with_no_hold(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.session")
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    scripted = asyncio.Event()
    reasoning = queue_reasoning(
        log,
        speaker,
        [],
        scripts=[script_call("ratio")],
        script_gates=[scripted],
    )
    stop = asyncio.Event()
    unscripted = {key: chunks for key, chunks in SCRIPTS.items() if key != "ratio"}
    source = ScriptedSource([stop])
    loop = split_loop(
        log,
        source,
        speaker,
        reasoning,
        page,
        scripts=unscripted,
        cfg=default_cfg(),
        build=FakeBuild(log),
    )
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(page.state_where(status_is("ratio", "built")), HANG_GUARD_S)
    scripted.set()
    await opening_done(page)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances == [PREPARED_OPENING]
    assert held_lines(caplog) == []


async def test_a_barge_in_during_the_hold_clears_the_wait() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    built = asyncio.Event()
    reasoning = queue_reasoning(log, speaker, [])
    barge = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([barge, SpeechStarted(), stop])
    loop, watched = holding(log, source, speaker, reasoning, page, FakeBuild(log, gates=[built]))
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(watched.waiting.wait(), HANG_GUARD_S)
    await asyncio.wait_for(page.state_where(waits_on("picture")), HANG_GUARD_S)
    opening = turn_task("turn-1")
    await pull_past(source, barge)
    await asyncio.wait_for(asyncio.wait([opening]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert opening.cancelled()
    assert speaker.chunks == []
    assert scene_cues(log) == []
    assert sent(log, "lesson.state")[-1]["wait"] is None


async def test_a_close_during_the_opening_hold_speaks_nothing_and_ends_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.session")
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    built = asyncio.Event()
    reasoning = queue_reasoning(log, speaker, [])
    stop = asyncio.Event()
    source = ScriptedSource([stop])
    build = FakeBuild(log, gates=[built])
    loop = split_loop(log, source, speaker, reasoning, page, cfg=default_cfg(), build=build)
    watched = WatchedWaits()
    loop._build_waits = watched
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(watched.waiting.wait(), HANG_GUARD_S)
    opening = turn_task("turn-1")
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert opening.done() and not opening.cancelled()
    assert speaker.chunks == []
    assert sent(log, "lesson.cue") == []
    (line,) = held_lines(caplog)
    assert line.startswith("speech.held turn_id=turn-1 scene_id=ratio ms=")
    assert line.endswith(" outcome=closed")


async def test_a_later_scene_opening_holds_until_it_is_built(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.session")
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    clip_gate = asyncio.Event()
    reasoning = queue_reasoning(log, speaker, ["answered_right"])
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="one"), stop])
    build = FakeBuild(log, gates=[opened(), clip_gate])
    loop, watched = holding(log, source, speaker, reasoning, page, build)
    running = asyncio.create_task(loop.run())

    await opening_done(page)
    watched.waiting.clear()
    await pull_past(source, first)
    await asyncio.wait_for(watched.waiting.wait(), HANG_GUARD_S)
    clip_first = "This axis is the ratio, from one half to two."
    assert "clip" not in loop._lesson.built
    assert clip_first not in [chunk.text for chunk in speaker.chunks]
    assert [cue for cue in scene_cues(log) if cue_scene(cue) == "clip"] == []
    turn = turn_task("turn-2")
    clip_gate.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    (cue,) = [cue for cue in scene_cues(log) if cue_scene(cue) == "clip"]
    (scene,) = [payload for payload in sent(log, "lesson.scene") if payload["scene_id"] == "clip"]
    spoken = log.index(("speak", clip_first))
    assert log.index(("send_json", scene)) < spoken < log.index(("send_json", cue))
    assert [
        entry for entry in log[spoken + 1 : log.index(("send_json", cue))] if entry[0] == "speak"
    ] == []
    (line,) = [line for line in held_lines(caplog) if " scene_id=clip " in line]
    assert line.endswith(" outcome=built")


async def test_a_cue_pending_at_a_hold_goes_out_with_the_last_played_chunk() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    clip_gate = asyncio.Event()
    reasoning = queue_reasoning(log, speaker, ["answered_right"])
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="one"), stop])
    build = FakeBuild(log, gates=[opened(), clip_gate])
    scripts = with_chunk("ratio", 3, False, UNGROUNDED)
    loop = split_loop(log, source, speaker, reasoning, page, scripts, TurnRegistry(), build=build)
    running = asyncio.create_task(loop.run())

    await opening_done(page)
    await pull_past(source, first)
    await asyncio.wait_for(page.state_where(holding_for("clip")), HANG_GUARD_S)
    held = [cue for cue in sent(log, "lesson.cue") if cue["tag"] == step_cue(3)]
    turn = turn_task("turn-2")
    clip_gate.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    (cue,) = held
    (last,) = [chunk for chunk in speaker.chunks if chunk.text == said("ratio", 2)[-1]]
    assert (cue["chunk_id"], cue["audio_ms"]) == (last.id, 0)
    assert UNGROUNDED not in [chunk.text for chunk in speaker.chunks]
    assert [cue for cue in scene_cues(log) if cue_scene(cue) == "clip"] != []


async def test_lesson_state_waits_on_the_picture_while_held() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    built = asyncio.Event()
    reasoning = queue_reasoning(log, speaker, [])
    stop = asyncio.Event()
    source = ScriptedSource([stop])
    loop, watched = holding(log, source, speaker, reasoning, page, FakeBuild(log, gates=[built]))
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(watched.waiting.wait(), HANG_GUARD_S)
    await asyncio.wait_for(page.state_where(waits_on("picture")), HANG_GUARD_S)
    built.set()
    await opening_done(page)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    states = sent(log, "lesson.state")
    picture = next(n for n, state in enumerate(states) if state["wait"] == "picture")
    cleared = next(n for n in range(picture, len(states)) if states[n]["wait"] is None)
    assert all(state["wait"] is None for state in states[:picture])
    assert all(state["wait"] == "picture" for state in states[picture:cleared])
    assert all(state["wait"] is None for state in states[cleared:])
    (cue,) = scene_cues(log)
    assert log.index(("send_json", states[cleared])) < log.index(("send_json", cue))


class BackloggedHold(typing.NamedTuple):
    log: list[tuple[str, object]]
    page: FakePage
    loop: TurnLoop
    running: asyncio.Task[None]
    pace: HeldPace
    clip_gate: asyncio.Event
    source: ScriptedSource
    opened_states: int


async def backlogged_hold(after: list[InputEvent | asyncio.Event]) -> BackloggedHold:
    log: list[tuple[str, object]] = []
    speaker = BackloggedSpeaker(log)
    page = FakePage(log, fires=True)
    clip_gate = asyncio.Event()
    reasoning = queue_reasoning(log, speaker, ["answered_right"])
    first = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="one"), *after])
    pace = HeldPace()
    build = FakeBuild(log, gates=[opened(), clip_gate])
    loop = split_loop(
        log, source, speaker, reasoning, page, clock=SetClock(), build=build, pace=pace
    )
    watched = WatchedWaits()
    loop._build_waits = watched
    running = asyncio.create_task(loop.run())

    await opening_done(page)
    opened_states = len(sent(log, "lesson.state"))
    watched.waiting.clear()
    await pull_past(source, first)
    await asyncio.wait_for(watched.waiting.wait(), HANG_GUARD_S)
    return BackloggedHold(log, page, loop, running, pace, clip_gate, source, opened_states)


def pictures_since(hold: BackloggedHold) -> list[dict[str, object]]:
    states = sent(hold.log, "lesson.state")[hold.opened_states :]
    return [state for state in states if state["wait"] == "picture"]


async def test_the_wait_is_published_once_the_voice_before_the_hold_has_played() -> None:
    stop = asyncio.Event()
    hold = await backlogged_hold([stop])

    assert pictures_since(hold) == []
    await asyncio.wait_for(hold.pace.held.wait(), HANG_GUARD_S)
    assert hold.pace.waits == [12.0]
    assert pictures_since(hold) == []
    hold.pace.release_once()
    await asyncio.wait_for(hold.page.state_where(holding_for("clip")), HANG_GUARD_S)
    turn = turn_task("turn-2")
    hold.clip_gate.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(hold.running, HANG_GUARD_S)
    await asyncio.wait_for(hold.loop.aclose(), HANG_GUARD_S)

    (picture,) = pictures_since(hold)
    (cue,) = [cue for cue in scene_cues(hold.log) if cue_scene(cue) == "clip"]
    assert hold.log.index(("send_json", picture)) < hold.log.index(("send_json", cue))


async def test_a_build_that_lands_before_the_voice_falls_silent_publishes_no_wait() -> None:
    stop = asyncio.Event()
    hold = await backlogged_hold([stop])

    await asyncio.wait_for(hold.pace.held.wait(), HANG_GUARD_S)
    turn = turn_task("turn-2")
    hold.clip_gate.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    hold.pace.release_once()
    await asyncio.wait_for(asyncio.gather(*hold.loop._background), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(hold.running, HANG_GUARD_S)
    await asyncio.wait_for(hold.loop.aclose(), HANG_GUARD_S)

    assert [cue for cue in scene_cues(hold.log) if cue_scene(cue) == "clip"] != []
    assert pictures_since(hold) == []


async def test_a_held_picture_logs_its_wait(caplog: pytest.LogCaptureFixture) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    built = asyncio.Event()
    reasoning = queue_reasoning(log, speaker, [])
    stop = asyncio.Event()
    source = ScriptedSource([stop])
    loop, watched = holding(log, source, speaker, reasoning, page, FakeBuild(log, gates=[built]))

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(watched.waiting.wait(), HANG_GUARD_S)
        assert "lead.wait kind=picture" not in session_messages(caplog)
        await asyncio.wait_for(page.state_where(waits_on("picture")), HANG_GUARD_S)
        built.set()
        await opening_done(page)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)
    waits = [line for line in session_messages(caplog) if line.startswith("lead.wait")]
    caplog.clear()

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        landed = asyncio.Event()
        hold = await backlogged_hold([landed])
        await asyncio.wait_for(hold.pace.held.wait(), HANG_GUARD_S)
        turn = turn_task("turn-2")
        hold.clip_gate.set()
        await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
        hold.pace.release_once()
        await asyncio.wait_for(asyncio.gather(*hold.loop._background), HANG_GUARD_S)
        landed.set()
        await asyncio.wait_for(hold.running, HANG_GUARD_S)
        await asyncio.wait_for(hold.loop.aclose(), HANG_GUARD_S)

    assert waits == ["lead.wait kind=picture"]
    assert [cue for cue in scene_cues(hold.log) if cue_scene(cue) == "clip"] != []
    # the opening's own wait for scene one is logged or not by how that build lands
    lines = session_messages(caplog)
    opened = next(
        n for n, line in enumerate(lines) if line.startswith("scene.built scene_id=ratio")
    )
    assert not [line for line in lines[opened:] if line.startswith("lead.wait")]


async def test_a_barge_in_before_the_voice_falls_silent_publishes_no_wait() -> None:
    barge = asyncio.Event()
    stop = asyncio.Event()
    hold = await backlogged_hold([barge, SpeechStarted(), stop])

    await asyncio.wait_for(hold.pace.held.wait(), HANG_GUARD_S)
    turn = turn_task("turn-2")
    await pull_past(hold.source, barge)
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    assert turn.cancelled()
    hold.pace.release_once()
    await asyncio.wait_for(asyncio.gather(*hold.loop._background), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(hold.running, HANG_GUARD_S)
    await asyncio.wait_for(hold.loop.aclose(), HANG_GUARD_S)

    assert hold.pace.waits[0] == 12.0
    assert pictures_since(hold) == []


async def test_a_barge_in_during_a_hold_does_not_cancel_the_build(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    clip_gate = asyncio.Event()
    reasoning = queue_reasoning(log, speaker, ["answered_right"])
    first = asyncio.Event()
    barge = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="one"), barge, SpeechStarted(), stop])
    build = FakeBuild(log, gates=[opened(), clip_gate])
    loop = split_loop(log, source, speaker, reasoning, page, build=build)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        await asyncio.wait_for(page.state_where(status_is("clip", "building")), HANG_GUARD_S)
        builder = builder_task()
        await pull_past(source, first)
        await asyncio.wait_for(page.state_where(holding_for("clip")), HANG_GUARD_S)
        turn = turn_task("turn-2")
        await pull_past(source, barge)
        await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
        assert turn.cancelled() and not builder.cancelling()
        clip_gate.set()
        await asyncio.wait_for(page.state_where(status_is("clip", "built")), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert "scene.built scene_id=clip steps=3" in session_messages(caplog)
    assert [cue for cue in scene_cues(log) if cue_scene(cue) == "clip"] == []


async def test_a_hold_with_no_builder_publishes_no_wait() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    clip_gate = asyncio.Event()
    reasoning = queue_reasoning(log, speaker, [])
    stop = asyncio.Event()
    build = FakeBuild(log, gates=[opened(), clip_gate])
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, build=build)
    running = asyncio.create_task(loop.run())

    await opening_done(page)
    builder = builder_task()
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(asyncio.gather(*loop._background), HANG_GUARD_S)
    before = len(sent(log, "lesson.state"))
    closed = await loop._hold("turn-2", "clip", 2, asyncio.Queue())
    await asyncio.wait_for(asyncio.gather(*loop._background), HANG_GUARD_S)
    states = sent(log, "lesson.state")[before:]
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert builder.done() and "clip" not in loop._lesson.built
    assert closed
    assert [state for state in states if state["wait"] == "picture"] == []


async def test_eof_and_aclose_end_the_builder_and_the_scripter() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = queue_reasoning(log, speaker, ["answered_right"])
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="one"), stop])
    build = FakeBuild(log)
    loop = split_loop(log, source, speaker, reasoning, page, build=build)
    running = asyncio.create_task(loop.run())

    await opening_done(page)
    await asyncio.wait_for(page.state_where(status_is("clip", "building")), HANG_GUARD_S)
    builder = builder_task()
    await pull_past(source, first)
    await asyncio.wait_for(page.state_where(lambda p: p["current"] == "clip"), HANG_GUARD_S)
    (scripter,) = [task for task in asyncio.all_tasks() if task.get_name() == "lesson-scripter"]
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert builder.cancelled() and scripter.cancelled()
    assert not [
        task for task in asyncio.all_tasks() if task.get_name().startswith(("lesson-", "turn-"))
    ]


async def test_a_scene_ready_message_is_rejected_and_never_interrupts_the_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    page = FakePage(log)
    reasoning = queue_reasoning(log, speaker, [])
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, build=FakeBuild(log))

    with (
        caplog.at_level(logging.INFO, logger="tutor.session"),
        line_seen("scene.built scene_id=ratio") as built,
    ):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
        await asyncio.wait_for(built.wait(), HANG_GUARD_S)
        page.reply(
            {"type": "scene.ready", "scene_id": "ratio", "ok": True, "steps": 3, "error": ""}
        )
        hold.set()
        await asyncio.wait_for(speaker.finished.wait(), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert "client.message_rejected type=scene.ready" in session_messages(caplog)
    assert ("flush_playout", None) not in log
    assert reasoning.prompts == []
    assert sent(log, "transcript") == []
    assert speaker.utterances == [PREPARED_OPENING]


async def test_the_builder_uses_the_scene_model_and_the_voice_does_not() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = queue_reasoning(log, speaker, ["go_on"])
    drawing = BUILDER.model_copy(update={"model": "draw-1", "effort": "medium"})
    cfg = lesson_cfg().model_copy(update={"builder": drawing})
    build = FakeBuild(log)
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="go on"), stop])
    loop = split_loop(log, source, speaker, reasoning, page, cfg=cfg, build=build)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(page.state_where(status_is("ratio", "built")), HANG_GUARD_S)
    await opening_done(page)
    await turn_after(source, first, "turn-2")
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert build.calls and all(call.settings == cfg.builder for call in build.calls)
    assert cfg.builder.model == "draw-1" and cfg.builder.effort == "medium"
    assert all(call.reasoning is reasoning for call in build.calls)
    assert reasoning.models == [None] and reasoning.efforts == [None]


async def test_a_planned_scene_is_built_from_the_plan_alone(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    held = asyncio.Event()
    reasoning = FakeReasoning(
        log,
        [SEARCH_CALL],
        speaker.received,
        follow_up=spoken_chunks(FOLLOW_DELTAS),
    )
    build = FakeBuild(log, gates=[opened(), held])
    restored = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([restored, EndOfTurn(text=USER_TEXT), stop])
    loop = TurnLoop(
        config(tmp_path).model_copy(update={"planned": True, "lesson": taught(LESSON)}),
        source,
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        FakeRegistry(log),
        build=build,
    )
    loop._lesson.scripts = dict(SCRIPTS)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(build.started.wait(), HANG_GUARD_S)
    await opening_done(page)
    page.scene_id, page.step, page.revision = "epochs", 3, 3
    page.reply({**RESTORE, "scene_id": "epochs", "step": 3})
    await turn_after(source, restored, "turn-2")
    held.set()
    await asyncio.wait_for(page.state_where(status_is("epochs", "built")), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert ("search_done", MODEL_QUERY) in log
    searched = log.index(("search_done", MODEL_QUERY))
    assert any(kind == "build" for kind, _ in log[searched:])
    assert build.calls
    for call in build.calls:
        assert (call.subject, call.profile) == (SUBJECT, LESSON.profile)
        assert call.scene in taught(LESSON).scenes and call.error == ""


async def test_statuses_follow_the_queue() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = queue_reasoning(log, speaker, [])
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, build=FakeBuild(log))
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(page.state_where(status_is("clip", "built")), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    def history(scene_id: str) -> list[str]:
        statuses = [
            next(row["status"] for row in payload["scenes"] if row["id"] == scene_id)
            for payload in sent(log, "lesson.state")
        ]
        return [s for n, s in enumerate(statuses) if n == 0 or s != statuses[n - 1]]

    assert history("ratio") == ["planned", "building", "built"]
    assert history("clip") == ["planned", "building", "built"]


ROUNDS = "scene: error: no admitted submit in 6 rounds"
TRUNCATED = "scene: error: truncated at 128000 output tokens"
SPENT = "scene: error: spent the 128000 output tokens"
REJECTED = "scene: error: rejected twice: x"


async def test_a_built_scene_goes_to_the_page_as_lesson_scene_data() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = queue_reasoning(log, speaker, [])
    build = FakeBuild(log)
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, build=build)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(page.seen("lesson.scene", 1), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    expected = built_scene("ratio")
    (scene,) = sent(log, "lesson.scene")
    assert without_seq(scene) == {
        "type": "lesson.scene",
        "scene_id": "ratio",
        "version": 1,
        "data": expected.data.model_dump(mode="json"),
        "say": expected.say,
    }
    assert sent(log, "scene.push") == []
    assert loop._lesson.built["ratio"] == expected
    first = build.calls[0]
    assert (first.subject, first.profile, first.scene) == (
        "PPO",
        LESSON.profile,
        taught(LESSON).scenes[0],
    )
    assert (first.previous, first.error, first.settings) == (None, "", BUILDER)


async def test_say_lines_are_never_spoken_or_captioned() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = queue_reasoning(log, speaker, [])
    marked = built_scene("ratio", say=["SAYLINE one", "SAYLINE two", "SAYLINE three"])
    build = FakeBuild(log, results={"ratio": [marked]})
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, build=build)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(page.seen("lesson.scene", 1), HANG_GUARD_S)
    await opening_done(page)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    (scene,) = sent(log, "lesson.scene")
    assert scene["say"] == marked.say
    spoken = spoken_texts(speaker)
    assert said("ratio", 1)[0] in spoken
    assert not [text for text in spoken if "SAYLINE" in text]
    shown = sent(log, "caption") + sent(log, "transcript")
    assert shown
    assert not [payload for payload in shown if "SAYLINE" in json.dumps(payload)]
    others = [
        payload
        for name, payload in log
        if name == "send_json" and payload is not scene and "SAYLINE" in json.dumps(payload)
    ]
    assert others == []


async def test_the_next_build_receives_the_previous_planned_scene() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = queue_reasoning(log, speaker, [])
    build = FakeBuild(log)
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, build=build)
    running = asyncio.create_task(loop.run())

    await asyncio.wait_for(page.seen("lesson.scene", 2), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    (ratio,) = builds(build, "ratio")
    (clip,) = builds(build, "clip")
    assert ratio.previous is None
    assert clip.previous is loop._lesson.built["ratio"]
    assert clip.previous == built_scene("ratio")


KEPT_STATUSES = {"planned", "building", "built", "done"}


class RecordingPace:
    def __init__(self) -> None:
        self.waits: list[float] = []

    async def __call__(self, wait: float) -> None:
        self.waits.append(wait)


def shown_statuses(log: list[tuple[str, object]]) -> set[str]:
    return {
        row["status"]
        for payload in sent(log, "lesson.state")
        for row in typing.cast(list[dict[str, str]], payload["scenes"])
    }


def no_scene_failed(caplog: pytest.LogCaptureFixture) -> bool:
    return not [line for line in session_messages(caplog) if line.startswith("scene.failed ")]


async def test_a_scene_being_taught_retries_each_refusal_until_built(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    clip_gate = asyncio.Event()
    reasoning = queue_reasoning(log, speaker, ["answered_right"])
    build = FakeBuild(
        log,
        results={"ratio": [REJECTED], "clip": [REJECTED, ROUNDS]},
        gates=[opened(), opened(), clip_gate],
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="one"), stop])
    loop, _ = holding(log, source, speaker, reasoning, page, build)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        await asyncio.wait_for(page.state_where(status_is("clip", "building")), HANG_GUARD_S)
        await asyncio.wait_for(build.held[2].wait(), HANG_GUARD_S)
        await pull_past(source, first)
        await asyncio.wait_for(page.state_where(holding_for("clip")), HANG_GUARD_S)
        clip_gate.set()
        await asyncio.wait_for(page.state_where(status_is("clip", "built")), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert [call.error for call in builds(build, "ratio")] == ["", "rejected twice: x"]
    assert [call.error for call in builds(build, "clip")] == [
        "",
        "rejected twice: x",
        ROUNDS.removeprefix("scene: error: "),
    ]
    assert pushed(log)[:2] == ["ratio", "clip"]
    messages = session_messages(caplog)
    assert "scene.attempt_failed scene_id=clip attempt=1 reason=rejected_twice" in messages
    assert "scene.attempt_failed scene_id=clip attempt=2 reason=rounds" in messages
    assert no_scene_failed(caplog) and shown_statuses(log) <= KEPT_STATUSES


async def test_a_refused_build_ahead_is_retried_with_its_latest_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = queue_reasoning(log, speaker, [])
    build = FakeBuild(log, results={"clip": [ROUNDS, TRUNCATED]})
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, build=build)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(page.state_where(status_is("clip", "built")), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    clip = builds(build, "clip")
    assert [call.error for call in clip] == [
        "",
        ROUNDS.removeprefix("scene: error: "),
        TRUNCATED.removeprefix("scene: error: "),
    ]
    assert "scene.attempt_failed scene_id=clip attempt=2 reason=cap" in session_messages(caplog)
    assert pushed(log)[:2] == ["ratio", "clip"]
    assert no_scene_failed(caplog) and shown_statuses(log) <= KEPT_STATUSES


async def test_scene_one_is_retried_past_two_refusals_before_the_voice_opens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    written = asyncio.Event()
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        scripts=[script_call("ratio")],
        script_gates=[written],
    )
    stop = asyncio.Event()
    build = FakeBuild(log, results={"ratio": [TRUNCATED, SPENT]})
    loop = split_loop(
        log, ScriptedSource([stop]), speaker, reasoning, page, scripts={}, build=build
    )

    with (
        caplog.at_level(logging.INFO, logger="tutor.session"),
        line_seen("scene.built scene_id=ratio") as landed,
    ):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(landed.wait(), HANG_GUARD_S)
        assert sent(log, "lesson.cue") == []
        written.set()
        await asyncio.wait_for(page.seen("lesson.cue", 1), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    ratio = builds(build, "ratio")
    assert [call.error for call in ratio] == [
        "",
        TRUNCATED.removeprefix("scene: error: "),
        SPENT.removeprefix("scene: error: "),
    ]
    assert "scene.attempt_failed scene_id=ratio attempt=2 reason=budget" in session_messages(caplog)
    assert pushed(log)[0] == "ratio"
    (cue,) = sent(log, "lesson.cue")
    assert cue["tag"] == {"kind": "scene", "n": 1, "scene_id": "ratio"}
    assert no_scene_failed(caplog) and shown_statuses(log) <= KEPT_STATUSES


async def test_a_scene_being_taught_keeps_retrying(caplog: pytest.LogCaptureFixture) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    clip_gate = asyncio.Event()
    reasoning = queue_reasoning(
        log,
        speaker,
        ["answered_right"],
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="one"), stop])
    build = FakeBuild(log, results={"clip": [SPENT, SPENT]}, gates=[opened(), clip_gate])
    loop = split_loop(log, source, speaker, reasoning, page, build=build)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        await asyncio.wait_for(page.state_where(status_is("clip", "building")), HANG_GUARD_S)
        await asyncio.wait_for(build.held[1].wait(), HANG_GUARD_S)
        await pull_past(source, first)
        await asyncio.wait_for(page.state_where(holding_for("clip")), HANG_GUARD_S)
        clip_gate.set()
        await asyncio.wait_for(page.state_where(status_is("clip", "built")), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert len(builds(build, "clip")) == 3
    assert pushed(log)[:2] == ["ratio", "clip"]
    messages = session_messages(caplog)
    assert "scene.attempt_failed scene_id=clip attempt=2 reason=budget" in messages
    assert no_scene_failed(caplog) and shown_statuses(log) <= KEPT_STATUSES


async def figured_build(
    caplog: pytest.LogCaptureFixture, results: list[BuiltScene | str | Exception]
) -> FakeBuild:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = queue_reasoning(log, speaker, [])
    build = FakeBuild(log, results={"clip": results})
    stop = asyncio.Event()
    loop = split_loop(
        log,
        ScriptedSource([stop]),
        speaker,
        reasoning,
        page,
        build=build,
        pace=RecordingPace(),
    )
    loop._landed(core())

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(page.state_where(status_is("clip", "built")), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)
    return build


def waived(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in session_messages(caplog) if m.startswith("scene.figures_waived ")]


async def test_a_scene_refused_a_figure_twice_builds_with_no_figure_check(
    caplog: pytest.LogCaptureFixture,
) -> None:
    refused = f"{REJECTED}\n{FIGURE_REFUSED}"
    build = await figured_build(caplog, [refused] * 3)

    calls = builds(build, "clip")
    assert [call.figures for call in calls] == [core().figures] * 4
    assert [call.check_figures for call in calls] == [True, True, False, False]
    assert waived(caplog) == ["scene.figures_waived scene_id=clip"]


async def test_a_failed_build_with_no_figure_refused_never_waives(
    caplog: pytest.LogCaptureFixture,
) -> None:
    timed_out = "scene: error: timed out after 180s"
    build = await figured_build(caplog, [REJECTED, timed_out, f"{REJECTED}\n{FIGURE_REFUSED}"])

    assert [call.check_figures for call in builds(build, "clip")] == [True] * 4
    assert waived(caplog) == []


async def test_a_raised_build_never_counts_toward_the_waiver(
    caplog: pytest.LogCaptureFixture,
) -> None:
    build = await figured_build(caplog, [RuntimeError("down"), RuntimeError("down"), REJECTED])

    calls = builds(build, "clip")
    assert [call.figures for call in calls] == [core().figures] * 4
    assert [call.check_figures for call in calls] == [True] * 4
    assert waived(caplog) == []


async def test_a_map_with_no_figures_builds_with_none_and_waives_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = queue_reasoning(log, speaker, [])
    build = FakeBuild(log, results={"clip": [REJECTED] * 2})
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, build=build)
    loop._landed(core().model_copy(update={"figures": []}))

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(page.state_where(status_is("clip", "built")), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert [call.figures for call in builds(build, "clip")] == [None, None, None]
    assert waived(caplog) == []


async def test_a_refused_build_is_retried_until_it_is_built(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = queue_reasoning(log, speaker, [])
    build = FakeBuild(log, results={"clip": [REJECTED] * 3})
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, build=build)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(page.state_where(status_is("clip", "built")), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert [call.error for call in builds(build, "clip")] == ["", *["rejected twice: x"] * 3]
    assert pushed(log).count("clip") == 1
    assert no_scene_failed(caplog) and shown_statuses(log) <= KEPT_STATUSES


async def raising_build(
    caplog: pytest.LogCaptureFixture, results: list[BuiltScene | str | Exception]
) -> tuple[RecordingPace, FakeBuild, list[tuple[str, object]]]:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = queue_reasoning(log, speaker, [])
    build = FakeBuild(log, results={"clip": results})
    pace = RecordingPace()
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, build=build, pace=pace)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(page.state_where(status_is("clip", "built")), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)
    return pace, build, log


async def test_a_raising_build_is_retried_after_a_backoff(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pace, build, log = await raising_build(caplog, [RuntimeError("x"), RuntimeError("y")])

    assert pace.waits == [2.0, 4.0]
    assert len(builds(build, "clip")) == 3 and pushed(log)[:2] == ["ratio", "clip"]
    raised = [line for line in session_messages(caplog) if "reason=raised" in line]
    assert [line.partition(" at=")[0] for line in raised] == [
        "scene.attempt_failed scene_id=clip attempt=1 reason=raised error=RuntimeError",
        "scene.attempt_failed scene_id=clip attempt=2 reason=raised error=RuntimeError",
    ]
    assert no_scene_failed(caplog) and shown_statuses(log) <= KEPT_STATUSES


class EvaluatingBuild(FakeBuild):
    async def __call__(self, *args: typing.Any, **kwargs: typing.Any) -> BuiltScene | str:
        built = await super().__call__(*args, **kwargs)
        if len(self.calls) == 1:
            evaluate(parse_expr("drift"), {}, Budget(8))
        return built


async def test_a_raised_build_attempt_logs_where_it_was_raised(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(EvalError) as raised:
        evaluate(parse_expr("drift"), {}, Budget(8))
    [*_, frame] = traceback.extract_tb(raised.value.__traceback__)
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = queue_reasoning(log, speaker, [])
    build = EvaluatingBuild(log)
    stop = asyncio.Event()
    loop = split_loop(
        log, ScriptedSource([stop]), speaker, reasoning, page, build=build, pace=RecordingPace()
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(page.state_where(status_is("clip", "built")), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    at = f"at=tutor/motion/expr.py:{frame.lineno}"
    assert [line for line in session_messages(caplog) if "reason=raised" in line] == [
        f"scene.attempt_failed scene_id=ratio attempt=1 reason=raised error=EvalError {at}"
    ]


async def test_the_build_backoff_doubles_to_its_cap(caplog: pytest.LogCaptureFixture) -> None:
    pace, build, _ = await raising_build(caplog, [RuntimeError("x")] * 7)

    assert pace.waits == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]
    assert len(builds(build, "clip")) == 8


async def test_a_refusal_resets_the_build_backoff(caplog: pytest.LogCaptureFixture) -> None:
    results: list[BuiltScene | str | Exception] = [
        RuntimeError("x"),
        RuntimeError("x"),
        REJECTED,
        RuntimeError("x"),
    ]
    pace, build, _ = await raising_build(caplog, results)

    assert pace.waits == [2.0, 4.0, 2.0]
    assert [call.error for call in builds(build, "clip")] == [
        "",
        "",
        "",
        "rejected twice: x",
        "rejected twice: x",
    ]


async def test_a_close_during_the_build_backoff_ends_the_builder() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = queue_reasoning(log, speaker, [])
    build = FakeBuild(log, results={"clip": [RuntimeError("x")]})
    pace = HeldPace()
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, build=build, pace=pace)

    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(pace.held.wait(), HANG_GUARD_S)
    builder = builder_task()
    assert pace.waits == [2.0]
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert builder.cancelled()
    assert len(builds(build, "clip")) == 1


async def test_a_cancel_raised_inside_a_build_attempt_ends_the_builder(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = queue_reasoning(log, speaker, [])
    build = FakeBuild(log, results={"clip": [asyncio.CancelledError()]})
    pace = RecordingPace()
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, build=build, pace=pace)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(build.started.wait(), HANG_GUARD_S)
        builder = builder_task()
        await asyncio.wait([builder], timeout=HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert builder.cancelled()
    assert len(builds(build, "clip")) == 1
    assert not [line for line in session_messages(caplog) if "reason=raised" in line]


async def test_a_draft_with_the_wrong_count_is_a_refused_attempt_and_retried(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = queue_reasoning(log, speaker, SPOKEN_DELTAS)
    four = {scene_id: [four_step_scene(scene_id)] * 2 for scene_id in ("ratio", "clip")}
    build = FakeBuild(log, results=four)
    stop = asyncio.Event()
    loop = concept_loop(
        log,
        ScriptedSource([stop]),
        speaker,
        reasoning,
        cfg=lesson_cfg(),
        transport=page,
        build=build,
    )

    with (
        caplog.at_level(logging.INFO, logger="tutor.session"),
        line_seen("scene.build scene_id=clip attempt=3") as third,
    ):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(third.wait(), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert pushed(log)[0] == "ratio"
    assert "scene.attempt_failed scene_id=ratio attempt=2 reason=count" in session_messages(caplog)
    error = "write exactly 3 say lines, one per step; the draft had 4"
    assert [call.error for call in builds(build, "ratio")][1:] == [error, error]
    assert builds(build, "clip")[2].error == error
    assert no_scene_failed(caplog) and shown_statuses(log) <= KEPT_STATUSES


async def test_a_draft_that_names_a_source_path_is_a_refused_attempt_and_retried(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    named = built_scene("ratio", ["The ratio at one action", "see src/pool.py:12", "The band"])
    reasoning = queue_reasoning(log, speaker, SPOKEN_DELTAS)
    build = FakeBuild(log, results={"ratio": [named, named]})
    stop = asyncio.Event()
    loop = concept_loop(
        log,
        ScriptedSource([stop]),
        speaker,
        reasoning,
        cfg=lesson_cfg(),
        transport=page,
        build=build,
    )

    with (
        caplog.at_level(logging.INFO, logger="tutor.session"),
        line_seen("scene.built scene_id=ratio") as landed,
    ):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(landed.wait(), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert pushed(log)[0] == "ratio" and loop._lesson.built["ratio"] == built_scene("ratio")
    messages = session_messages(caplog)
    assert "scene.attempt_failed scene_id=ratio attempt=2 reason=position" in messages
    error = "write no file path, symbol or line number; the scene is concept content only"
    assert [call.error for call in builds(build, "ratio")][1:] == [error, error]
    assert no_scene_failed(caplog) and shown_statuses(log) <= KEPT_STATUSES


async def test_a_build_past_its_bound_is_a_refused_attempt_and_retried(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = queue_reasoning(log, speaker, SPOKEN_DELTAS)
    timed_out = "scene: error: timed out after 1.0s"
    build = FakeBuild(log, results={"ratio": [timed_out, timed_out]})
    stop = asyncio.Event()
    loop = concept_loop(
        log,
        ScriptedSource([stop]),
        speaker,
        reasoning,
        cfg=lesson_cfg(),
        transport=page,
        build=build,
    )

    with (
        caplog.at_level(logging.INFO, logger="tutor.session"),
        line_seen("scene.built scene_id=ratio") as landed,
    ):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(landed.wait(), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert pushed(log)[0] == "ratio"
    assert "scene.attempt_failed scene_id=ratio attempt=2 reason=timeout" in session_messages(
        caplog
    )
    assert [call.error for call in builds(build, "ratio")][1:] == ["timed out after 1.0s"] * 2
    assert no_scene_failed(caplog) and shown_statuses(log) <= KEPT_STATUSES


class RatioPushFails(FakePage):
    def __init__(self, log: list[tuple[str, object]], failures: int) -> None:
        super().__init__(log)
        self.failures = failures

    async def send_json(self, payload: dict[str, object]) -> None:
        if payload["type"] == "lesson.scene" and payload["scene_id"] == "ratio" and self.failures:
            self.failures -= 1
            raise ChannelClosed()
        await super().send_json(payload)


async def test_an_unexpected_build_error_is_retried_after_a_backoff(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = RatioPushFails(log, failures=2)
    reasoning = queue_reasoning(log, speaker, SPOKEN_DELTAS)
    pace = RecordingPace()
    build = FakeBuild(log)
    stop = asyncio.Event()
    loop = concept_loop(
        log,
        ScriptedSource([stop]),
        speaker,
        reasoning,
        cfg=lesson_cfg(),
        transport=page,
        build=build,
        pace=pace,
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(page.seen("lesson.scene", 1), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert pushed(log)[0] == "ratio" and pace.waits == [2.0, 4.0]
    assert [call.error for call in builds(build, "ratio")] == ["", "", ""]
    messages = session_messages(caplog)
    assert "scene.attempt_failed scene_id=ratio attempt=2 reason=raised error=ChannelClosed" in [
        message.partition(" at=")[0] for message in messages
    ]
    assert no_scene_failed(caplog) and shown_statuses(log) <= KEPT_STATUSES


PREPARED_OPENING = [
    "Here are the old and the new policy over three actions.",
    "Each bar is the chance one of them gives an action.",
    "Divide the new chance by the old one at a single action.",
    "What is the ratio where they agree?",
]
PREPARED_QUESTION = PREPARED_OPENING[2:]


def split_loop(
    log: list[tuple[str, object]],
    source: InputPath,
    speaker: FakeSpeaker,
    reasoning: FakeReasoning,
    page: FakePage,
    scripts: dict[str, list[ScriptChunk]] | None = None,
    registry: FakeRegistry | TurnRegistry | None = None,
    clock: Callable[[], float] | None = None,
    cfg: TurnLoopConfig | None = None,
    build: FakeBuild | None = None,
    pace: Callable[[float], Awaitable[None]] = asyncio.sleep,
    pump_pace: Callable[[float], Awaitable[None]] = asyncio.sleep,
    captions: CaptionLog | None = None,
) -> TurnLoop:
    loop = TurnLoop(
        cfg if cfg is not None else lesson_cfg(),
        source,
        FakeSearch(log, found()),
        speaker,
        page,
        reasoning,
        registry if registry is not None else FakeRegistry(log),
        clock if clock is not None else FakeClock(),
        pace=pace,
        build=build if build is not None else FakeBuild(log),
        pump_pace=pump_pace,
        captions=captions,
    )
    loop._lesson.scripts = dict(SCRIPTS if scripts is None else scripts)
    return loop


def with_chunk(scene_id: str, step: int, question: bool, text: str) -> dict[str, list[ScriptChunk]]:
    rewritten = [
        ScriptChunk(step=step, question=question, text=text)
        if (chunk.step, chunk.question) == (step, question)
        else chunk
        for chunk in SCRIPTS[scene_id]
    ]
    return {**SCRIPTS, scene_id: rewritten}


async def opening_done(page: FakePage) -> None:
    await asyncio.wait_for(page.seen("caption", 1), HANG_GUARD_S)
    # the opening can end while its caller waits on a slower background step
    turns = [task for task in asyncio.all_tasks() if task.get_name() == "turn-1"]
    if turns:
        await asyncio.wait_for(asyncio.wait(turns), HANG_GUARD_S)


class SetClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class BackloggedSpeaker(FakeSpeaker):
    async def speak(
        self, chunks: AsyncIterator[Chunk], on_play: OnPlay, on_spoken: OnSpoken
    ) -> None:
        async def late_play(chunk: Chunk, lead_ms: int) -> None:
            await on_play(chunk, 9000)

        async def late(chunk: Chunk, lead_ms: int, audio_ms: int) -> None:
            await on_spoken(chunk, 9000, 3000)

        await super().speak(chunks, late_play, late)


async def test_the_opening_plays_prepared_chunks_with_no_voice_call() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(log, [], speaker.received)
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page)

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances == [PREPARED_OPENING]
    (cue,) = sent(log, "lesson.cue")
    assert cue["tag"] == {"kind": "scene", "n": 1, "scene_id": "ratio"}
    assert cue["chunk_id"] == speaker.chunks[0].id
    (caption,) = [c for c in sent(log, "caption") if c["text"] == PREPARED_OPENING[0]]
    assert log.index(("send_json", cue)) == log.index(("send_json", caption)) + 1
    assert reasoning.streams == []
    assert ("ratio", 2) in loop._lesson.asked


async def test_go_on_ends_the_live_stream_at_its_label(caplog: pytest.LogCaptureFixture) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["go_on", "\nWell, then", " more."])],
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="go on"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        mark = len(log)
        await pull_past(source, first)
        await asyncio.wait_for(asyncio.wait([turn_task("turn-2")]), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    (stream,) = reasoning.streams
    assert (stream.yielded, stream.cancels) == (1, 1)
    after = log[mark:]
    assert after.index(("stream_closed", 1)) < after.index(("speak", PREPARED_QUESTION[0]))
    assert speaker.utterances[1] == PREPARED_QUESTION
    assert not any("Well" in text for text in spoken_texts(speaker))
    messages = session_messages(caplog)
    (label,) = [m for m in messages if m.startswith("reply.label")]
    assert re.fullmatch(r"reply\.label turn_id=turn-2 label=go_on ms=\d+", label)
    assert "reply.discarded turn_id=turn-2 chars=0" in messages
    (prompt,) = reasoning.prompts
    assert prompt.system == LIVE_PROMPT
    assert prompt.history == []
    assert "Pending question (check): What is the ratio where they agree?" in prompt.user_text
    assert prompt.user_text.endswith("The learner now says: go on")
    assert (reasoning.tools, reasoning.max_tokens, reasoning.efforts, reasoning.models) == (
        [None],
        [None],
        [None],
        [None],
    )


async def test_a_side_question_reaction_is_spoken_as_it_streams() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    gate = asyncio.Event()
    reaction = spoken_chunks(
        ["side_question\nIt is one number ", "per action. What is the ratio where they agree?"]
    )
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        gate=gate,
        holds_at=1,
        turns=[reaction],
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="is it one number per action?"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    asked = set(loop._lesson.asked)
    await pull_past(source, first)
    turn = turn_task("turn-2")
    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    assert spoken_texts(speaker) == PREPARED_OPENING
    gate.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances[1] == [
        "It is one number per action.",
        "What is the ratio where they agree?",
    ]
    assert len(sent(log, "lesson.cue")) == 1
    assert loop._lesson.asked == asked == {("ratio", 2)}


async def test_tags_in_a_reaction_are_neither_spoken_nor_cued(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["side_question\n<step 2>It is one. <scene 2>Fine."])],
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="is it one?"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        await pull_past(source, first)
        await asyncio.wait_for(asyncio.wait([turn_task("turn-2")]), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances[1] == ["It is one.", "Fine."]
    assert len(sent(log, "lesson.cue")) == 1
    dropped = [m for m in session_messages(caplog) if m.startswith("tag.dropped")]
    assert dropped == [
        "tag.dropped turn_id=turn-2 kind=step reason=reaction chars=6",
        "tag.dropped turn_id=turn-2 kind=scene reason=reaction chars=7",
    ]


async def test_a_barge_in_mid_chunk_drops_the_unheard_cue_and_go_on_resumes_from_the_page(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=3)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["go_on"])],
    )
    stop = asyncio.Event()
    loop = split_loop(
        log,
        ScriptedSource([stop]),
        speaker,
        reasoning,
        page,
        scripts=WATCHED_SCRIPTS,
        cfg=lesson_cfg(WATCHED),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
        scene, step = sent(log, "lesson.cue")
        page.fire(int(typing.cast(int, scene["cue_id"])))
        page.handlers[0]({"type": "say", "text": "go on"})
        turn = turn_task("turn-2")
        hold.set()
        await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances[0] == [
        "Here are the old and the new policy over three actions.",
        "Each bar is the chance one of them gives an action.",
        "Where the two policies agree the ratio is exactly one.",
    ]
    assert scene["tag"] == {"kind": "scene", "n": 1, "scene_id": "ratio"}
    assert step["tag"] == {"kind": "step", "n": 2}
    assert step["chunk_id"] == speaker.chunks[2].id
    messages = session_messages(caplog)
    assert f"lesson.ack cue_id={step['cue_id']} outcome=dropped reason=barrier" in messages
    assert any(
        m.startswith("lesson.synced epoch=1 barrier=1 scene_id=ratio step=1 ") for m in messages
    )
    (sync,) = sent(log, "lesson.sync")
    later = [
        cue
        for cue in sent(log, "lesson.cue")
        if log.index(("send_json", cue)) > log.index(("send_json", sync))
    ]
    assert later[0]["tag"] == {"kind": "step", "n": 2}
    assert later[0]["barrier"] == 1
    assert speaker.utterances[1][0] == "Where the two policies agree the ratio is exactly one."
    assert later[0]["chunk_id"] == speaker.chunks[3].id
    assert all(cue["barrier"] == 1 for cue in later)


async def test_a_question_cut_before_its_end_is_not_pending() -> None:
    log: list[tuple[str, object]] = []
    hold = asyncio.Event()
    speaker = FakeSpeaker(log, gate=hold, hold_at=1)
    page = FakePage(log, fires=True)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["answered_right"])],
    )
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page)

    with line_seen("cursor.scene scene_id=ratio") as fired:
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(fired.wait(), HANG_GUARD_S)
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    page.handlers[0]({"type": "say", "text": "one"})
    assert loop._lesson.asked == set()
    turn = turn_task("turn-2")
    hold.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances[0] == PREPARED_OPENING[:1]
    assert speaker.utterances[1] == PREPARED_QUESTION
    assert loop._lesson.asked == {("ratio", 2)}


async def asked_after_a_cut(cut_at: float) -> set[tuple[str, int]]:
    log: list[tuple[str, object]] = []
    clock = SetClock()
    speaker = BackloggedSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = FakeReasoning(log, spoken_chunks(["other"]), speaker.received)
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, clock=clock)

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    assert loop._lesson.asked == {("ratio", 2)}
    clock.now = cut_at
    page.handlers[0]({"type": "say", "text": "one"})
    asked = set(loop._lesson.asked)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)
    return asked


async def test_a_question_cut_while_its_audio_waits_to_play_is_not_pending() -> None:
    assert await asked_after_a_cut(1.0) == set()
    assert await asked_after_a_cut(13.0) == {("ratio", 2)}


async def test_an_answer_typed_once_the_page_shows_the_question_is_heard() -> None:
    log: list[tuple[str, object]] = []
    clock = SetClock()
    speaker = BackloggedSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["answered_right"])],
    )
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, clock=clock)

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    last = sent(log, "caption")[-1]
    assert (last["text"], last["lead_ms"]) == (PREPARED_QUESTION[-1], 9000)
    clock.now = 10.0
    page.handlers[0]({"type": "say", "text": "one"})
    asked = set(loop._lesson.asked)
    await asyncio.wait_for(asyncio.wait([turn_task("turn-2")]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances[1][0] == "Where the two policies agree the ratio is exactly one."
    assert asked == {("ratio", 2)}


async def test_a_withheld_question_is_never_pending(caplog: pytest.LogCaptureFixture) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(log, [], speaker.received)
    stop = asyncio.Event()
    scripts = with_chunk("ratio", 2, True, "Which flag in setup.py sets it?")
    loop = split_loop(
        log,
        ScriptedSource([stop]),
        speaker,
        reasoning,
        page,
        scripts=scripts,
        registry=TurnRegistry(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances == [PREPARED_OPENING[:2]]
    messages = session_messages(caplog)
    assert "turn.chunk_withheld turn_id=turn-1 source=model ungrounded=1" in messages
    assert "question.dropped turn_id=turn-1 scene_id=ratio n=2 reason=withheld" in messages
    assert loop._lesson.asked == set()


class SearchedRegistry(TurnRegistry):
    def open_turn(self, turn_id: str) -> None:
        super().open_turn(turn_id)
        self.record(turn_id, found())


async def carded_reply(
    line: str, registry: TurnRegistry, caplog: pytest.LogCaptureFixture
) -> tuple[list[dict[str, object]], list[str]]:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = FakeReasoning(
        log, [], speaker.received, turns=[spoken_chunks(["side_question\n", line])]
    )
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, registry=registry)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        page.handlers[0]({"type": "say", "text": "one"})
        await asyncio.wait_for(asyncio.wait([turn_task("turn-2")]), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    return sent(log, "question.card"), session_messages(caplog)


def card_payload(text: str, setup: str, turn_id: str) -> dict[str, object]:
    return {
        "type": "question.card",
        "label": QUESTION,
        "setup": setup,
        "text": text,
        "hint": False,
        "turn_id": turn_id,
        "lead_ms": 0,
    }


OPENING_CARD = card_payload(PREPARED_QUESTION[1], PREPARED_QUESTION[0], "turn-1")


async def test_a_card_naming_an_unsourced_path_is_never_pushed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pushed_cards, messages = await carded_reply(
        "It is a hunch. Which flag in setup.py sets it?", TurnRegistry(), caplog
    )

    assert [without_seq(card) for card in pushed_cards] == [OPENING_CARD]
    assert "turn.chunk_withheld turn_id=turn-2 source=model ungrounded=1" in messages
    assert "turn.chunk_withheld turn_id=turn-2 source=card ungrounded=1" in messages


TWO_CLAUSE_QUESTION = (
    "Thinking back over the flags in setup.py that we looked at a moment ago and the way each "
    "one of them changes the old policy and the new policy over those three actions as the "
    "chances move, which of them is the one that sets it?"
)
CLEAN_LAST_CLAUSE = "which of them is the one that sets it?"


async def test_a_card_whose_earlier_clause_names_a_path_is_never_pushed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(log, [], speaker.received)
    stop = asyncio.Event()
    scripts = with_chunk("ratio", 2, True, TWO_CLAUSE_QUESTION)
    loop = split_loop(
        log,
        ScriptedSource([stop]),
        speaker,
        reasoning,
        page,
        scripts=scripts,
        registry=TurnRegistry(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances == [[*PREPARED_OPENING[:2], CLEAN_LAST_CLAUSE]]
    assert sent(log, "question.card") == []
    messages = session_messages(caplog)
    assert "turn.chunk_withheld turn_id=turn-1 source=model ungrounded=1" in messages
    assert "turn.chunk_withheld turn_id=turn-1 source=card ungrounded=1" in messages

    caplog.clear()
    pushed_cards, messages = await carded_reply(TWO_CLAUSE_QUESTION, TurnRegistry(), caplog)

    assert [without_seq(card) for card in pushed_cards] == [OPENING_CARD]
    assert "turn.chunk_withheld turn_id=turn-2 source=card ungrounded=1" in messages


@pytest.mark.parametrize(
    ("line", "registry"),
    [
        ("Which flag sets it?", TurnRegistry),
        (f"Which flag in {GROUNDED_PATH} sets it?", SearchedRegistry),
    ],
)
async def test_a_grounded_card_still_opens(
    line: str, registry: type[TurnRegistry], caplog: pytest.LogCaptureFixture
) -> None:
    pushed_cards, messages = await carded_reply(line, registry(), caplog)

    assert [without_seq(card) for card in pushed_cards] == [
        OPENING_CARD,
        card_payload(line, "", "turn-2"),
    ]
    assert not [message for message in messages if message.startswith("turn.chunk_withheld")]


MARKED_PATH_QUESTION = (
    "Thinking back over the flags that we looked at a moment ago and the way each one of them "
    "changes the old policy and the new policy over those three actions as the chances move, "
    "which of them is the one that **{path}** sets?"
)


async def test_a_card_whose_later_clause_marks_up_an_unsourced_path_is_never_pushed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    line = MARKED_PATH_QUESTION.format(path="setup.py")

    pushed_cards, messages = await carded_reply(line, TurnRegistry(), caplog)

    assert [without_seq(card) for card in pushed_cards] == [OPENING_CARD]
    assert "turn.chunk_withheld turn_id=turn-2 source=model ungrounded=1" in messages
    assert "turn.chunk_withheld turn_id=turn-2 source=card_said ungrounded=1" in messages


async def test_a_card_whose_later_clause_marks_up_a_sourced_path_still_opens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    line = MARKED_PATH_QUESTION.format(path=GROUNDED_PATH)

    pushed_cards, messages = await carded_reply(line, SearchedRegistry(), caplog)

    assert [without_seq(card) for card in pushed_cards] == [
        OPENING_CARD,
        card_payload(line, "", "turn-2"),
    ]
    assert not [message for message in messages if message.startswith("turn.chunk_withheld")]


async def test_a_prepared_chunk_naming_a_path_is_withheld(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(log, [], speaker.received)
    stop = asyncio.Event()
    scripts = with_chunk("ratio", 1, False, "Look in setup.py for the flags.")
    loop = split_loop(
        log,
        ScriptedSource([stop]),
        speaker,
        reasoning,
        page,
        scripts=scripts,
        registry=TurnRegistry(),
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances == [PREPARED_QUESTION]
    messages = session_messages(caplog)
    assert "turn.chunk_withheld turn_id=turn-1 source=model ungrounded=1" in messages
    (cue,) = sent(log, "lesson.cue")
    assert cue["tag"] == {"kind": "scene", "n": 1, "scene_id": "ratio"}
    assert cue["chunk_id"] == speaker.chunks[0].id
    (caption,) = [c for c in sent(log, "caption") if c["text"] == PREPARED_QUESTION[0]]
    assert log.index(("send_json", cue)) == log.index(("send_json", caption)) + 1


async def test_no_speculation_starts_on_the_split_path() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(log, [], speaker.received)
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, PartialTranscript(text="go"), stop])
    cfg = lesson_cfg().model_copy(update={"speculative_reasoning": True})
    loop = split_loop(log, source, speaker, reasoning, page, cfg=cfg)

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    await pull_past(source, first)
    speculating = [
        task.get_name() for task in asyncio.all_tasks() if task.get_name().endswith("-speculation")
    ]
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speculating == []
    assert loop._speculations == {}


async def test_a_failed_live_call_ends_the_turn(caplog: pytest.LogCaptureFixture) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["side_question\nIt is one number. "])],
        stream_raises=RateLimited(RATE_LIMIT_DETAIL),
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="is it one number?"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        await pull_past(source, first)
        await asyncio.wait_for(asyncio.wait([turn_task("turn-2")]), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances[1] == ["It is one number."]
    messages = session_messages(caplog)
    assert "turn.reasoning_failed turn_id=turn-2 error=RateLimited" in messages
    assert any(m.startswith("turn.spoken turn_id=turn-2 ") for m in messages)
    assert states(log)[-1] == "listening"


def said(
    scene_id: str,
    step: int,
    question: bool = False,
    scripts: dict[str, list[ScriptChunk]] = SCRIPTS,
) -> list[str]:
    (text,) = [c.text for c in scripts[scene_id] if (c.step, c.question) == (step, question)]
    return re.split(r"(?<=[.?]) ", text)


def step_cue(n: int) -> dict[str, object]:
    return {"kind": "step", "n": n}


def scene_cue(n: int, scene_id: str) -> dict[str, object]:
    return {"kind": "scene", "n": n, "scene_id": scene_id}


def cued(log: list[tuple[str, object]], speaker: FakeSpeaker) -> list[tuple[object, str]]:
    texts = {chunk.id: chunk.text for chunk in speaker.chunks}
    return [
        (cue["tag"], texts[typing.cast(int, cue["chunk_id"])]) for cue in sent(log, "lesson.cue")
    ]


def ask_on(
    scene_id: str, step: int, ask: str, question: str
) -> tuple[LessonPlan, dict[str, list[ScriptChunk]]]:
    body = LESSON.model_dump()
    (scene,) = [each for each in body["scenes"] if each["id"] == scene_id]
    scene["steps"][step - 1] |= {"ask": ask, "kind": "check", "expects": ["e"]}
    chunk = ScriptChunk(step=step, question=True, text=question)
    return LessonPlan.model_validate(body), {**SCRIPTS, scene_id: [*SCRIPTS[scene_id], chunk]}


async def turn_after(source: ScriptedSource, gate: asyncio.Event, turn_id: str) -> None:
    await pull_past(source, gate)
    await asyncio.wait_for(asyncio.wait([turn_task(turn_id)]), HANG_GUARD_S)


async def test_a_right_answer_speaks_its_reaction_then_the_answer_step() -> None:
    plan, scripts = ask_on(
        "epochs",
        2,
        "Where does the ratio drift after several epochs?",
        "Now run several epochs on the same batch. Where does the ratio go if nothing holds it?",
    )
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    replies = ("answered_right\nYes, they agree at one.", "go_on", "answered_right")
    labels = [spoken_chunks([reply]) for reply in replies]
    reasoning = FakeReasoning(log, [], speaker.received, turns=labels)
    gates = [asyncio.Event() for _ in labels]
    stop = asyncio.Event()
    lines = ["one", "go on", "it drifts away"]
    source = ScriptedSource(
        [item for gate, line in zip(gates, lines) for item in (gate, EndOfTurn(text=line))] + [stop]
    )
    loop = split_loop(log, source, speaker, reasoning, page, scripts=scripts, cfg=lesson_cfg(plan))

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    marks = []
    for n, gate in enumerate(gates, start=2):
        marks.append(len(log))
        await turn_after(source, gate, f"turn-{n}")
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    answered = [*said("ratio", 2), *said("ratio", 3)]
    opened = [*said("clip", 1), *said("clip", 2), *said("clip", 3)]
    assert speaker.utterances[1] == ["Yes, they agree at one.", *answered, *opened]
    assert cued(log[marks[0] : marks[1]], speaker) == [
        (step_cue(2), said("ratio", 2)[0]),
        (step_cue(3), said("ratio", 3)[0]),
        (scene_cue(2, "clip"), said("clip", 1)[0]),
        (step_cue(2), said("clip", 2)[0]),
        (step_cue(3), said("clip", 3)[0]),
    ]
    assert speaker.utterances[2] == [*said("epochs", 1), *said("epochs", 2, True, scripts)]
    assert speaker.utterances[3] == [*said("epochs", 2), *said("epochs", 3)]


async def test_a_wrong_answer_gets_its_reaction_and_holds() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reaction = spoken_chunks(["answered_wrong\nNot quite", " right."])
    reasoning = FakeReasoning(log, [], speaker.received, turns=[reaction])
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="two"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    mark = len(log)
    await turn_after(source, first, "turn-2")
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances[1][0] == "Not quite right."
    assert sent(log[mark:], "lesson.cue") == []
    assert loop._lesson.pending() == 2


async def test_a_turn_crosses_a_scene_end() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = FakeReasoning(log, [], speaker.received, turns=[spoken_chunks(["answered_right"])])
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="one"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    mark = len(log)
    await turn_after(source, first, "turn-2")
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    answered = [*said("ratio", 2), *said("ratio", 3)]
    assert speaker.utterances[1] == [*answered, *CLIP_OPENED]
    assert cued(log[mark:], speaker) == [
        (step_cue(2), said("ratio", 2)[0]),
        (step_cue(3), said("ratio", 3)[0]),
        (scene_cue(2, "clip"), said("clip", 1)[0]),
        (step_cue(2), said("clip", 2)[0]),
        (step_cue(3), said("clip", 3)[0]),
    ]


async def test_tell_me_gets_a_clue_and_holds() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reaction = spoken_chunks(["tell_me\nThink of where the two bars match. Where is that?"])
    reasoning = FakeReasoning(log, [], speaker.received, turns=[reaction])
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="just tell me"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    mark = len(log)
    await turn_after(source, first, "turn-2")
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances[1] == ["Think of where the two bars match.", "Where is that?"]
    assert sent(log[mark:], "lesson.cue") == []
    assert loop._lesson.pending() == 2
    assert loop._asks[("ratio", 2)].ladder.rung == "hint"


async def test_unclear_holds() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reaction = spoken_chunks(["unclear\nDid you say the ratio is one?"])
    reasoning = FakeReasoning(log, [], speaker.received, turns=[reaction])
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="won"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    mark = len(log)
    await turn_after(source, first, "turn-2")
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances[1] == ["Did you say the ratio is one?"]
    assert sent(log[mark:], "lesson.cue") == []
    assert loop._lesson.pending() == 2


# a reveal states the answer, so it shares two words with one point a complete answer covers,
# or all of a one-word point such as "it grows"
REVEALED = "The ratio grows past its cap."
AGREED = "Where both policies agree, the ratio is one."


async def test_three_go_ons_at_a_question_reveal_and_hold(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    labels = [spoken_chunks([label]) for label in ("go_on", "go_on", f"go_on\n{AGREED}")]
    reasoning = FakeReasoning(log, [], speaker.received, turns=labels)
    gates = [asyncio.Event() for _ in labels]
    stop = asyncio.Event()
    source = ScriptedSource(
        [item for gate in gates for item in (gate, EndOfTurn(text="go on"))] + [stop]
    )
    loop = split_loop(log, source, speaker, reasoning, page)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        marks = []
        for n, gate in enumerate(gates, start=2):
            marks.append(len(log))
            await turn_after(source, gate, f"turn-{n}")
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    asked = said("ratio", 2, True)
    assert speaker.utterances[1:] == [asked, asked, [AGREED]]
    assert sent(log[marks[2] :], "lesson.cue") == []
    state = loop._asks[("ratio", 2)]
    assert (state.ladder.rung, state.kind) == ("reveal", "after_reveal")
    reveals = [m for m in session_messages(caplog) if m.startswith("reply.reveal_after_reasks")]
    assert reveals == ["reply.reveal_after_reasks turn_id=turn-4 key=ratio:2"]
    inputs = [prompt.user_text for name, prompt in reasoning.every if name == "voice"][-3:]
    go_on_line = "If the learner asks to go on: "
    assert [go_on_line in text for text in inputs] == [False, False, True]
    assert go_on_line + RUNG_TEXT["reveal"] in inputs[2].splitlines()


async def test_an_answered_question_asked_again_after_a_rewind_starts_its_count_over(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    labels = [spoken_chunks([label]) for label in ("go_on", "go_on", "answered_right", "go_on")]
    reasoning = FakeReasoning(log, [], speaker.received, turns=labels)
    gates = [asyncio.Event() for _ in labels]
    stop = asyncio.Event()
    source = ScriptedSource(
        [item for gate in gates for item in (gate, EndOfTurn(text="go on"))] + [stop]
    )
    loop = split_loop(log, source, speaker, reasoning, page)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        for n, gate in enumerate(gates[:3], start=2):
            await turn_after(source, gate, f"turn-{n}")
        page.scene_id, page.step = "ratio", 1
        with line_seen("lesson.synced ") as synced:
            page.reply({**RESTORE, "revision": page.revision})
            await asyncio.wait_for(synced.wait(), HANG_GUARD_S)
        await turn_after(source, gates[3], "turn-5")
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    asked = said("ratio", 2, True)
    assert speaker.utterances[1:3] == [asked, asked]
    assert said("ratio", 2)[0] in speaker.utterances[3]
    assert speaker.utterances[4] == asked
    reveals = [m for m in session_messages(caplog) if m.startswith("reply.reveal_after_reasks")]
    assert reveals == []


async def test_an_unlabelled_reply_is_spoken_whole_without_label_words(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["Hmm, go_on then. ", "The ratio is one."])],
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="hmm"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        mark = len(log)
        await turn_after(source, first, "turn-2")
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    spoken = [" ".join(text.split()) for text in speaker.utterances[1]]
    assert spoken == ["Hmm, then.", "The ratio is one."]
    messages = session_messages(caplog)
    assert any(re.fullmatch(r"reply\.unlabelled turn_id=turn-2 ms=\d+", m) for m in messages)
    assert not any(m.startswith("reply.label") for m in messages)
    assert sent(log[mark:], "lesson.cue") == []


async def test_text_after_a_bridge_label_is_discarded_and_counted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["go_on\nSure thing."])],
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="okay"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        await turn_after(source, first, "turn-2")
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances[1] == PREPARED_QUESTION
    assert not any("Sure thing" in text for text in spoken_texts(speaker))
    assert "reply.discarded turn_id=turn-2 chars=11" in session_messages(caplog)


async def test_a_learner_who_speaks_before_the_opening_hears_the_reaction_then_scene_one() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log, [], speaker.received, turns=[spoken_chunks(["side_question\nHello there."])]
    )
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page)

    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(page.arrival("lesson.state").wait(), HANG_GUARD_S)
    opening = turn_task("turn-1")
    page.handlers[0]({"type": "say", "text": "hello"})
    turn = turn_task("turn-2")
    await asyncio.wait_for(asyncio.wait([opening, turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert opening.cancelled()
    assert speaker.utterances[-1] == ["Hello there.", *PREPARED_OPENING]
    assert cued(log, speaker) == [(scene_cue(1, "ratio"), PREPARED_OPENING[0])]
    (prompt,) = reasoning.prompts
    assert prompt.user_text.endswith("The learner now says: hello")


async def test_the_turn_after_the_last_step_takes_the_voice_path(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    turns = [
        spoken_chunks(["answered_right"]),
        spoken_chunks(["go_on"]),
        spoken_chunks(["That is the whole lesson."]),
    ]
    reasoning = FakeReasoning(log, [], speaker.received, turns=turns)
    gates = [asyncio.Event() for _ in turns]
    stop = asyncio.Event()
    lines = ["one", "go on", "thanks"]
    source = ScriptedSource(
        [item for gate, line in zip(gates, lines) for item in (gate, EndOfTurn(text=line))] + [stop]
    )
    loop = split_loop(log, source, speaker, reasoning, page)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        for n, gate in enumerate(gates, start=2):
            await turn_after(source, gate, f"turn-{n}")
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    voice = reasoning.prompts[-1]
    assert (voice.user_text, speaker.utterances[3]) == ("thanks", ["That is the whole lesson."])
    assert LESSON_DONE in voice.system
    assert not any(m.startswith("reply.label turn_id=turn-4") for m in session_messages(caplog))


async def test_a_scene_that_asks_first_opens_on_a_right_answer() -> None:
    ask = "What does the new axis measure?"
    plan, scripts = ask_on("clip", 1, ask, "A new axis comes next. What do you think it measures?")
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    labels = [spoken_chunks(["answered_right"]), spoken_chunks(["answered_right"])]
    reasoning = FakeReasoning(log, [], speaker.received, turns=labels)
    first = asyncio.Event()
    second = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource(
        [first, EndOfTurn(text="one"), second, EndOfTurn(text="the ratio"), stop]
    )
    loop = split_loop(log, source, speaker, reasoning, page, scripts=scripts, cfg=lesson_cfg(plan))

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    mark = len(log)
    await turn_after(source, first, "turn-2")
    asked = set(loop._lesson.asked)
    later = len(log)
    await turn_after(source, second, "turn-3")
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    answered = [*said("ratio", 2), *said("ratio", 3)]
    assert speaker.utterances[1] == [*answered, *said("clip", 1, True, scripts)]
    assert cued(log[mark:later], speaker) == [
        (step_cue(2), said("ratio", 2)[0]),
        (step_cue(3), said("ratio", 3)[0]),
    ]
    assert ("clip", 1) in asked
    assert f"Pending question (check): {ask}" in reasoning.prompts[1].user_text
    clip = [*said("clip", 1), *said("clip", 2), *said("clip", 3)]
    epochs = [*said("epochs", 1), *said("epochs", 2), *said("epochs", 3)]
    assert speaker.utterances[2] == [*clip, *epochs]
    assert cued(log[later:], speaker) == [
        (scene_cue(2, "clip"), said("clip", 1)[0]),
        (step_cue(2), said("clip", 2)[0]),
        (step_cue(3), said("clip", 3)[0]),
        (scene_cue(3, "epochs"), said("epochs", 1)[0]),
        (step_cue(2), said("epochs", 2)[0]),
        (step_cue(3), said("epochs", 3)[0]),
    ]


NO_SCRIPT = spoken_chunks(["The script follows."])
RIGHT_ANSWER = [*said("ratio", 2), *said("ratio", 3)]


def script_call(scene_id: str) -> list[TurnChunk]:
    body = {"chunks": [chunk.model_dump() for chunk in SCRIPTS[scene_id]]}
    return [
        TurnChunk(
            kind="tool_call",
            text=json.dumps(body),
            tool_call_id=f"call-script-{scene_id}",
            tool_name=SCRIPT_TOOL,
        )
    ]


def scripted_titles(reasoning: FakeReasoning) -> list[str]:
    return [
        line.removeprefix("This scene: ")
        for prompt in reasoning.script_prompts
        for line in prompt.user_text.splitlines()
        if line.startswith("This scene: ")
    ]


def call_at(log: list[tuple[str, object]], kind: str, line: str) -> int:
    return next(n for n, (name, text) in enumerate(log) if name == kind and line in str(text))


def scripter_task() -> asyncio.Task[None]:
    (task,) = [task for task in asyncio.all_tasks() if task.get_name() == "lesson-scripter"]
    return task


async def test_the_scripter_writes_scene_one_then_scene_two_one_at_a_time() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    ratio = asyncio.Event()
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["answered_right"])],
        scripts=[script_call("ratio"), script_call("clip"), script_call("epochs")],
        script_gates=[ratio],
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="one"), stop])
    loop = split_loop(log, source, speaker, reasoning, page, scripts={})

    with line_seen("script.waiting turn_id=turn-1 scene_id=ratio") as waiting:
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(waiting.wait(), HANG_GUARD_S)
    assert scripted_titles(reasoning) == ["The ratio"]
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        ratio.set()
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await opening_done(page)
    page.fire(1)
    await turn_after(source, first, "turn-2")
    for cue_id in (2, 3):
        page.fire(cue_id)
    await asyncio.wait_for(page.state_where(lambda p: p["current"] == "ratio"), HANG_GUARD_S)
    assert scripted_titles(reasoning) == ["The ratio", "The clip"]
    log.append(("fired", "clip"))
    page.fire(4)
    await asyncio.wait_for(reasoning.scripted(3), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert scripted_titles(reasoning) == ["The ratio", "The clip", "Several epochs"]
    assert reasoning.scripts_open == [0, 0, 0]
    assert reasoning.script_models == [lesson_cfg().script_model] * 3
    assert log.index(("fired", "clip")) < call_at(log, "script", "\nThis scene: Several epochs\n")
    assert speaker.utterances[0] == PREPARED_OPENING


async def test_a_script_sees_the_last_six_learner_lines() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    reasoning = FakeReasoning(log, [], speaker.received, scripts=[script_call("ratio")])
    loop = split_loop(log, ScriptedSource([]), speaker, reasoning, FakePage(log), scripts={})
    heard = [f"the server keeps menu {n}" for n in range(8)]
    for n, text in enumerate([heard[0], GO_ON_TEXT, *heard[1:5], GO_ON_TEXT, *heard[5:]]):
        loop._transcript.learner(f"turn-{n + 1}", text)

    assert await loop._script_attempt(LESSON, 1)

    (prompt,) = reasoning.script_prompts
    lines = prompt.user_text.splitlines()
    start = lines.index("What the learner has said, oldest first:")
    assert lines[start + 1 : start + 8] == [
        *(f"- {text}" for text in heard[2:]),
        "Previous scene: none; this scene opens the lesson",
    ]
    assert not [line for line in lines if any(lead in line for lead in LEADS)]


def model_with_a_limit(needs: int, limits: list[int]) -> ReasoningClient:
    (call,) = script_call("ratio")
    tool = _tool_delta(0, call.text, call.tool_call_id, call.tool_name)
    written = _delta_frame(tool) + _delta_frame({}, "tool_calls") + USAGE_FRAME + DONE
    # the recorded cut ended on stop, with neither the call nor a usage report
    cut = _delta_frame({}, "stop") + DONE

    def answer(request: httpx2.Request) -> httpx2.Response:
        limit = json.loads(request.content)["max_tokens"]
        limits.append(limit)
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=cut if needs > limit else written,
        )

    transport = httpx2.MockTransport(answer)
    return ReasoningClient(_settings(), http_client=httpx2.AsyncClient(transport=transport))


async def test_a_script_past_the_old_limit_lands_on_its_first_attempt(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.script")
    caplog.set_level(logging.INFO, logger="tutor.reasoning")
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)

    limits: list[int] = []
    model = model_with_a_limit(27000, limits)
    old_limit = lesson_cfg().model_copy(update={"script_max_tokens": 22000})
    cut = split_loop(
        log, ScriptedSource([]), speaker, model, FakePage(log), scripts={}, cfg=old_limit
    )
    assert not await cut._script_attempt(LESSON, 1)
    assert limits == [22000, 22000]
    assert cut._lesson.scripts == {}
    assert [m for m in caplog.messages if m.startswith("script.rejected ")] == [
        "script.rejected scene_id=ratio attempt=1 reason=no_tool_call",
        "script.rejected scene_id=ratio attempt=2 reason=no_tool_call",
    ]
    cut_lines = [m for m in caplog.messages if m.startswith("script.call ")]
    assert len(cut_lines) == 2
    for line in cut_lines:
        assert re.fullmatch(
            r"script\.call name=ratio ms=\d+ finish=stop prompt_tokens=None "
            r"completion_tokens=None ran_out=True",
            line,
        )

    caplog.clear()
    limits.clear()
    loop = split_loop(log, ScriptedSource([]), speaker, model, FakePage(log), scripts={})
    assert await loop._script_attempt(LESSON, 1)
    await model.aclose()

    assert len(limits) == 1
    assert loop._lesson.scripts["ratio"] == SCRIPTS["ratio"]
    assert not [m for m in caplog.messages if m.startswith("script.rejected ")]
    assert [m for m in caplog.messages if m.startswith("script.written scene_id=ratio attempt=1 ")]
    (line,) = [m for m in caplog.messages if m.startswith("script.call ")]
    assert re.fullmatch(
        r"script\.call name=ratio ms=\d+ finish=tool_calls prompt_tokens=5 "
        r"completion_tokens=3 ran_out=False",
        line,
    )


async def test_a_script_retry_sees_details_told_after_the_attempt_began() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    unfit = [TurnChunk(kind="tool_call", text="{}", tool_call_id="c", tool_name=SCRIPT_TOOL)]
    gate = asyncio.Event()
    reasoning = FakeReasoning(
        log, [], speaker.received, scripts=[unfit, script_call("ratio")], script_gates=[gate]
    )
    loop = split_loop(log, ScriptedSource([]), speaker, reasoning, FakePage(log), scripts={})
    loop._landed(core())
    told = "Rover reaches the junction."

    attempt = asyncio.create_task(loop._script_attempt(LESSON, 1))
    await asyncio.wait_for(reasoning.scripted(1), HANG_GUARD_S)
    loop._tell("turn-1", told)
    gate.set()

    assert await asyncio.wait_for(attempt, HANG_GUARD_S)
    first, retry = (prompt.user_text.splitlines() for prompt in reasoning.script_prompts)
    assert "The lesson's figures, one per quantity:" in first
    assert "- gamma in the run: 0.5" in first
    assert "Already told this lesson: nothing yet." in first and f"- {told}" not in first
    start = retry.index("Already told this lesson:")
    assert retry[start + 1 : start + 4] == [
        f"- {told}",
        "Told details, never attached again: junction.",
        "The protagonist is Rover, the one name of the example that may be said again.",
    ]


async def test_a_scene_scripted_before_the_builder_reaches_it_is_still_built() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    held = asyncio.Event()
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        scripts=[script_call("ratio"), script_call("clip")],
    )
    build = FakeBuild(log, gates=[held])
    stop = asyncio.Event()
    loop = split_loop(
        log, ScriptedSource([stop]), speaker, reasoning, page, scripts={}, build=build
    )

    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await asyncio.wait_for(build.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(build.held[0].wait(), HANG_GUARD_S)
    assert set(loop._lesson.scripts) == {"ratio", "clip"}
    assert builds(build, "clip") == [] and "ratio" not in loop._lesson.built
    held.set()
    await asyncio.wait_for(page.seen("lesson.scene", 2), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert pushed(log)[:2] == ["ratio", "clip"] and "ratio" in loop._lesson.built
    assert len(builds(build, "clip")) == 1
    ratio_script = call_at(log, "script", "\nThis scene: The ratio\n")
    assert ratio_script < log.index(("build", "ratio"))


async def test_the_opening_waits_for_scene_ones_script() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    gate = asyncio.Event()
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        scripts=[script_call("ratio")],
        script_gates=[gate],
    )
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, scripts={})

    with line_seen("script.waiting turn_id=turn-1 scene_id=ratio") as waiting:
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(waiting.wait(), HANG_GUARD_S)
    assert spoken_texts(speaker) == []
    gate.set()
    await opening_done(page)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances == [PREPARED_OPENING]
    (cue,) = sent(log, "lesson.cue")
    assert cue["tag"] == scene_cue(1, "ratio")


async def test_an_answer_that_opens_the_next_scene_waits_after_its_answer_step() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    clip = asyncio.Event()
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["answered_right"])],
        scripts=[script_call("clip")],
        script_gates=[clip],
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="one"), stop])
    loop = split_loop(log, source, speaker, reasoning, page, scripts={"ratio": SCRIPTS["ratio"]})

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    mark = len(log)
    with line_seen("script.waiting turn_id=turn-2 scene_id=clip") as waiting:
        await pull_past(source, first)
        await asyncio.wait_for(waiting.wait(), HANG_GUARD_S)
    turn = turn_task("turn-2")
    await asyncio.wait_for(
        page.seen("caption", len(PREPARED_OPENING) + len(RIGHT_ANSWER)), HANG_GUARD_S
    )
    assert speaker.utterances[1] == RIGHT_ANSWER
    clip.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    opened = [*said("clip", 1), *said("clip", 2), *said("clip", 3)]
    assert speaker.utterances[1] == [*RIGHT_ANSWER, *opened]
    assert cued(log[mark:], speaker) == [
        (step_cue(2), said("ratio", 2)[0]),
        (step_cue(3), said("ratio", 3)[0]),
        (scene_cue(2, "clip"), said("clip", 1)[0]),
        (step_cue(2), said("clip", 2)[0]),
        (step_cue(3), said("clip", 3)[0]),
    ]


async def test_a_failed_script_is_written_again_without_a_learner_move(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    clip = asyncio.Event()
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["answered_right"])],
        scripts=[NO_SCRIPT, NO_SCRIPT, script_call("clip")],
        script_gates=[opened(), opened(), clip],
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="one"), stop])
    loop = split_loop(log, source, speaker, reasoning, page, scripts={"ratio": SCRIPTS["ratio"]})

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        with line_seen("script.waiting turn_id=turn-2 scene_id=clip") as waiting:
            await pull_past(source, first)
            await asyncio.wait_for(waiting.wait(), HANG_GUARD_S)
        turn = turn_task("turn-2")
        await asyncio.wait_for(reasoning.scripted(3), HANG_GUARD_S)
        clip.set()
        await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    opened_clip = [*said("clip", 1), *said("clip", 2), *said("clip", 3)]
    assert speaker.utterances == [PREPARED_OPENING, [*RIGHT_ANSWER, *opened_clip]]
    messages = session_messages(caplog)
    assert messages.count("script.attempt_failed scene_id=clip attempt=1 reason=refused") == 1
    assert scripted_titles(reasoning)[:3] == ["The clip"] * 3
    assert loop._lesson.scripts["clip"] == SCRIPTS["clip"]


async def test_the_voice_waits_for_a_missing_script_with_a_picture_wait() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    ratio = asyncio.Event()
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        scripts=[script_call("ratio")],
        script_gates=[ratio],
    )
    stop = asyncio.Event()
    loop = split_loop(
        log, ScriptedSource([stop]), speaker, reasoning, page, scripts={"clip": SCRIPTS["clip"]}
    )

    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(page.state_where(waits_on("picture")), HANG_GUARD_S)
    assert "ratio" not in loop._lesson.scripts and sent(log, "caption") == []
    ratio.set()
    await opening_done(page)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    states = sent(log, "lesson.state")
    picture = next(n for n, state in enumerate(states) if state["wait"] == "picture")
    cleared = next(n for n in range(picture, len(states)) if states[n]["wait"] is None)
    assert all(state["wait"] is None for state in states[:picture])
    assert all(state["wait"] == "picture" for state in states[picture:cleared])
    first_chunk = log.index(("send_json", sent(log, "caption")[0]))
    assert log.index(("send_json", states[cleared])) < first_chunk
    assert speaker.utterances == [PREPARED_OPENING]


async def test_a_fired_scene_cue_wakes_both_the_builder_and_the_scripter() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["answered_right"])],
        scripts=[script_call("ratio"), script_call("clip"), script_call("epochs")],
    )
    build = FakeBuild(log)
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="one"), stop])
    loop = split_loop(log, source, speaker, reasoning, page, scripts={}, build=build)

    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        page.fire(1)
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await asyncio.wait_for(page.state_where(status_is("clip", "built")), HANG_GUARD_S)
    await turn_after(source, first, "turn-2")
    page.fire(2)
    page.fire(3)
    assert scripted_titles(reasoning) == ["The ratio", "The clip"]
    assert builds(build, "epochs") == []
    log.append(("fired", "clip"))
    page.fire(4)
    await asyncio.wait_for(reasoning.scripted(3), HANG_GUARD_S)
    await asyncio.wait_for(page.seen("lesson.scene", 3), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    fired = log.index(("fired", "clip"))
    assert fired < call_at(log, "script", "\nThis scene: Several epochs\n")
    assert fired < log.index(("build", "epochs"))
    assert pushed(log) == ["ratio", "clip", "epochs"]


async def test_aclose_ends_the_scripter() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(log, [], speaker.received)
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, scripts={})

    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(reasoning.scripted(1), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.script_streams[0].held.wait(), HANG_GUARD_S)
    scripter = scripter_task()
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)
    assert scripter.cancelled()
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert reasoning.script_streams[0].closed
    assert not [
        task for task in asyncio.all_tasks() if task.get_name().startswith(("lesson-", "turn-"))
    ]


async def test_a_raising_script_is_retried_after_a_backoff(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        scripts=[spoken_chunks([""]), script_call("ratio")],
        script_raises=RuntimeError("the script call broke"),
    )
    pace = RecordingPace()
    stop = asyncio.Event()
    loop = split_loop(
        log,
        ScriptedSource([stop]),
        speaker,
        reasoning,
        page,
        scripts={"clip": SCRIPTS["clip"]},
        pace=pace,
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert pace.waits == [2.0]
    assert speaker.utterances == [PREPARED_OPENING]
    messages = session_messages(caplog)
    [failed] = [message for message in messages if message.startswith("script.attempt_failed")]
    assert failed.startswith(
        "script.attempt_failed scene_id=ratio attempt=1 reason=raised error=RuntimeError "
        "at=tutor/reasoning.py:"
    )
    assert not [message for message in messages if message.startswith("script.task_failed")]
    assert scripted_titles(reasoning) == ["The ratio"] * 2
    assert loop._lesson.scripts["ratio"] == SCRIPTS["ratio"]


async def test_a_cancel_raised_inside_a_script_call_ends_the_scripter(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        scripts=[spoken_chunks([""])],
        script_raises=asyncio.CancelledError(),
    )
    pace = RecordingPace()
    stop = asyncio.Event()
    loop = split_loop(
        log,
        ScriptedSource([stop]),
        speaker,
        reasoning,
        page,
        scripts={"clip": SCRIPTS["clip"]},
        pace=pace,
    )

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        with line_seen("script.waiting turn_id=turn-1 scene_id=ratio") as waiting:
            running = asyncio.create_task(loop.run())
            await asyncio.wait_for(waiting.wait(), HANG_GUARD_S)
        opening = turn_task("turn-1")
        await asyncio.wait_for(asyncio.wait([opening]), HANG_GUARD_S)
        assert loop._scripter is not None and loop._scripter.cancelled()
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert len(reasoning.script_prompts) == 1 and pace.waits == []
    assert sent(log, "caption") == []
    assert not [line for line in session_messages(caplog) if "attempt_failed" in line]
    assert sent(log, "lesson.state")[-1]["wait"] is None


async def test_a_scripter_that_fails_outside_the_script_call_ends_the_wait(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    broke = RuntimeError("the window broke")

    def window(state: LessonState) -> Scene | None:
        raise broke

    monkeypatch.setattr(LessonState, "next_to_script", window)
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(log, [], speaker.received)
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, scripts={})

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        with line_seen("script.waiting turn_id=turn-1 scene_id=ratio") as waiting:
            running = asyncio.create_task(loop.run())
            await asyncio.wait_for(waiting.wait(), HANG_GUARD_S)
        opening = turn_task("turn-1")
        await asyncio.wait_for(asyncio.wait([opening]), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert loop._scripter is not None and loop._scripter.exception() is broke
    assert reasoning.script_prompts == []
    assert sent(log, "caption") == []
    messages = session_messages(caplog)
    assert "script.task_failed error=RuntimeError" in messages
    assert not [message for message in messages if message.startswith("script.attempt_failed")]
    assert sent(log, "lesson.state")[-1]["wait"] is None


async def test_a_source_that_ends_during_the_opening_wait_ends_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    gate = asyncio.Event()
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        scripts=[script_call("ratio")],
        script_gates=[gate],
    )
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, scripts={})

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        with line_seen("script.waiting turn_id=turn-1 scene_id=ratio") as waiting:
            running = asyncio.create_task(loop.run())
            await asyncio.wait_for(waiting.wait(), HANG_GUARD_S)
        scripter = scripter_task()
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert scripter.cancelled() and not gate.is_set()
    assert "ratio" not in loop._lesson.scripts
    assert spoken_texts(speaker) == []
    messages = session_messages(caplog)
    assert not [message for message in messages if message.startswith("script.attempt_failed")]


async def test_aclose_during_the_opening_wait_speaks_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        scripts=[script_call("ratio")],
        script_gates=[asyncio.Event()],
    )
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, scripts={})

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        with line_seen("script.waiting turn_id=turn-1 scene_id=ratio") as waiting:
            running = asyncio.create_task(loop.run())
            await asyncio.wait_for(waiting.wait(), HANG_GUARD_S)
        opening = turn_task("turn-1")
        scripter = scripter_task()
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert scripter.cancelled() and opening.done()
    assert spoken_texts(speaker) == []
    messages = session_messages(caplog)
    assert not [message for message in messages if message.startswith("script.attempt_failed")]


async def test_a_barge_in_cancels_the_script_wait_and_not_the_scripter() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    gate = asyncio.Event()
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        scripts=[script_call("ratio")],
        script_gates=[gate],
    )
    barge = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([barge, SpeechStarted(), stop])
    loop = split_loop(log, source, speaker, reasoning, page, scripts={})

    with line_seen("script.waiting turn_id=turn-1 scene_id=ratio") as waiting:
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(waiting.wait(), HANG_GUARD_S)
    opening = turn_task("turn-1")
    scripter = scripter_task()
    await pull_past(source, barge)
    await asyncio.wait_for(asyncio.wait([opening]), HANG_GUARD_S)
    assert opening.cancelled()
    assert not scripter.done() and not scripter.cancelling()
    with line_seen("script.written scene_id=ratio", "tutor.script") as written:
        gate.set()
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert spoken_texts(speaker) == []
    assert loop._lesson.scripts["ratio"] == SCRIPTS["ratio"]


async def test_the_scripter_starts_in_every_planned_session_and_never_without_a_plan() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(log, [], speaker.received, scripts=[script_call("ratio")])
    stop = asyncio.Event()
    loop = split_loop(log, ScriptedSource([stop]), speaker, reasoning, page, scripts={})

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    scripters = [task for task in asyncio.all_tasks() if task.get_name() == "lesson-scripter"]
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert len(scripters) == 1
    assert scripted_titles(reasoning)[0] == "The ratio"
    assert speaker.utterances == [PREPARED_OPENING]

    unplanned_log: list[tuple[str, object]] = []
    unplanned_speaker = FakeSpeaker(unplanned_log)
    unplanned_reasoning = FakeReasoning(
        unplanned_log, spoken_chunks(SPOKEN_DELTAS), unplanned_speaker.received
    )
    unplanned = concept_loop(
        unplanned_log, SerialSource([CONCEPT_TEXT]), unplanned_speaker, unplanned_reasoning
    )
    await asyncio.wait_for(unplanned.run(), HANG_GUARD_S)
    await asyncio.wait_for(unplanned.aclose(), HANG_GUARD_S)

    assert unplanned._scripter is None
    assert unplanned_reasoning.script_prompts == []
    assert unplanned_speaker.utterances == [SPOKEN_CLAUSES]


CLIP_ASK = "What should the objective do with a ratio far above one?"
CLIP_QUESTION = (
    "Here is the ratio again, now as an axis. What should the objective do far above one?"
)
CLIP_OPENED = [*said("clip", 1), *said("clip", 2), *said("clip", 3)]
EPOCHS_OPENED = [*said("epochs", 1), *said("epochs", 2), *said("epochs", 3)]
CLIP_CUES = [
    (scene_cue(2, "clip"), said("clip", 1)[0]),
    (step_cue(2), said("clip", 2)[0]),
    (step_cue(3), said("clip", 3)[0]),
]
EPOCHS_CUES = [
    (scene_cue(3, "epochs"), said("epochs", 1)[0]),
    (step_cue(2), said("epochs", 2)[0]),
    (step_cue(3), said("epochs", 3)[0]),
]


def answering_into_clip(
    log: list[tuple[str, object]],
    page: FakePage,
    epochs: asyncio.Event,
    speaker: FakeSpeaker | None = None,
    pace: Callable[[float], Awaitable[None]] = asyncio.sleep,
    grace_s: float = 0,
    build: FakeBuild | None = None,
) -> tuple[TurnLoop, ScriptedSource, FakeSpeaker, list[asyncio.Event], asyncio.Event]:
    plan, scripts = ask_on("clip", 1, CLIP_ASK, CLIP_QUESTION)
    speaker = speaker if speaker is not None else FakeSpeaker(log)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["answered_right"]), spoken_chunks(["answered_right"])],
        scripts=[script_call("epochs")],
        script_gates=[epochs],
    )
    gates = [asyncio.Event(), asyncio.Event()]
    stop = asyncio.Event()
    source = ScriptedSource(
        [gates[0], EndOfTurn(text="one"), gates[1], EndOfTurn(text="it goes flat"), stop]
    )
    drawn = {"ratio": scripts["ratio"], "clip": scripts["clip"]}
    cfg = lesson_cfg(plan).model_copy(update={"cue_ack_grace_s": grace_s})
    return (
        split_loop(
            log, source, speaker, reasoning, page, scripts=drawn, cfg=cfg, build=build, pace=pace
        ),
        source,
        speaker,
        gates,
        stop,
    )


async def asked_on_clip(page: FakePage, source: ScriptedSource, gate: asyncio.Event) -> None:
    await opening_done(page)
    await turn_after(source, gate, "turn-2")
    await asyncio.wait_for(page.state_where(status_is("clip", "built")), HANG_GUARD_S)


def picture_since(last: dict[str, object]) -> Callable[[dict[str, object]], bool]:
    def match(payload: dict[str, object]) -> bool:
        seq = typing.cast(int, payload["seq"])
        return waits_on("picture")(payload) and seq > typing.cast(int, last["seq"])

    return match


async def parked_on_epochs(
    log: list[tuple[str, object]],
    page: FakePage,
    source: ScriptedSource,
    gates: list[asyncio.Event],
) -> asyncio.Task[None]:
    await asked_on_clip(page, source, gates[0])
    page.fires = False
    shown = picture_since(sent(log, "lesson.state")[-1])
    with line_seen("script.waiting turn_id=turn-3 scene_id=epochs") as waiting:
        await pull_past(source, gates[1])
        await asyncio.wait_for(waiting.wait(), HANG_GUARD_S)
    await asyncio.wait_for(page.state_where(shown), HANG_GUARD_S)
    return turn_task("turn-3")


async def test_a_dropped_scene_cue_wakes_the_waiting_voice() -> None:
    log: list[tuple[str, object]] = []
    page = FakePage(log, fires=True)
    loop, source, speaker, gates, stop = answering_into_clip(log, page, opened())

    running = asyncio.create_task(loop.run())
    turn = await parked_on_epochs(log, page, source, gates)
    scene_two, _, _ = sorted(page.held)
    page.fires = True
    page.drop(scene_two)
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert not turn.cancelled() and turn.exception() is None
    assert speaker.utterances[2][-len(EPOCHS_OPENED) :] == EPOCHS_OPENED
    assert sent(log, "lesson.state")[-1]["wait"] is None and loop._holds == 0


async def test_a_turn_out_of_step_cues_the_pages_scene_again() -> None:
    log: list[tuple[str, object]] = []
    page = FakePage(log, fires=True)
    loop, source, speaker, gates, stop = answering_into_clip(log, page, opened())

    running = asyncio.create_task(loop.run())
    await asked_on_clip(page, source, gates[0])
    page.drops = 1
    mark = len(log)
    await turn_after(source, gates[1], "turn-3")
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances[2] == [*CLIP_OPENED, *CLIP_OPENED, *EPOCHS_OPENED]
    assert cued(log[mark:], speaker) == [CLIP_CUES[0], *CLIP_CUES, *EPOCHS_CUES]
    assert loop._lesson.acked == Cursor(scene=3, step=3)


async def test_a_sync_behind_the_voice_starts_the_turn_from_the_page() -> None:
    log: list[tuple[str, object]] = []
    page = FakePage(log, fires=True)
    epochs = asyncio.Event()
    loop, source, speaker, gates, stop = answering_into_clip(log, page, epochs)

    running = asyncio.create_task(loop.run())
    turn = await parked_on_epochs(log, page, source, gates)
    scene_two, step_two, _ = sorted(page.held)
    page.fire(scene_two)
    page.scene_id, page.step = "ratio", 3
    page.fires = True
    synced = len(log)
    page.fail(step_two, "runtime")
    await asyncio.wait_for(page.seen("lesson.cue", len(sent(log, "lesson.cue")) + 1), HANG_GUARD_S)
    epochs.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    (sync,) = page.syncs_seen
    after = sent(log[synced:], "lesson.cue")
    assert after[0]["tag"] == scene_cue(2, "clip") and after[0]["barrier"] == sync["barrier"]
    assert cued(log[synced:], speaker) == [*CLIP_CUES, *EPOCHS_CUES]
    assert speaker.utterances[2] == [*CLIP_OPENED, *CLIP_OPENED, *EPOCHS_OPENED]
    assert sent(log, "lesson.state")[-1]["wait"] is None and loop._holds == 0


async def test_an_out_of_step_turn_redirects_at_most_once() -> None:
    log: list[tuple[str, object]] = []
    page = FakePage(log, fires=True)
    loop, source, speaker, gates, stop = answering_into_clip(log, page, opened())

    running = asyncio.create_task(loop.run())
    await asked_on_clip(page, source, gates[0])
    page.drops = 3
    mark = len(log)
    await turn_after(source, gates[1], "turn-3")
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert [cue["tag"] for cue in sent(log[mark:], "lesson.cue")] == [scene_cue(2, "clip")] * 2
    assert page.drops == 1
    assert speaker.utterances[2] == [*CLIP_OPENED, *CLIP_OPENED]
    assert [state for state in sent(log[mark:], "lesson.state") if state["wait"]] == []
    assert loop._holds == 0


async def test_a_barge_in_after_a_shown_script_wait_clears_it() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        scripts=[script_call("ratio")],
        script_gates=[asyncio.Event()],
    )
    barge = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([barge, SpeechStarted(), stop])
    loop = split_loop(log, source, speaker, reasoning, page, scripts={})

    running = asyncio.create_task(loop.run())
    await asyncio.wait_for(page.state_where(waits_on("picture")), HANG_GUARD_S)
    opening = turn_task("turn-1")
    await pull_past(source, barge)
    await asyncio.wait_for(asyncio.wait([opening]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert opening.cancelled() and speaker.chunks == []
    assert sent(log, "lesson.state")[-1]["wait"] is None and loop._holds == 0


class LongWaits:
    def __init__(self) -> None:
        self.held: list[tuple[float, asyncio.Future[None]]] = []
        self.arrived = asyncio.Event()

    async def __call__(self, wait: float) -> None:
        if wait < LESSON_SYNC_TIMEOUT_S:
            return
        future = asyncio.get_running_loop().create_future()
        self.held.append((wait, future))
        self.arrived.set()
        await future

    async def holding(self, match: Callable[[float], bool]) -> None:
        while not [wait for wait, future in self.held if match(wait) and not future.done()]:
            self.arrived.clear()
            await self.arrived.wait()

    def release(self, match: Callable[[float], bool]) -> int:
        due = [future for wait, future in self.held if match(wait) and not future.done()]
        for future in due:
            future.set_result(None)
        return len(due)


def graces(wait: float) -> bool:
    return wait >= GRACE_S


def bound(wait: float) -> bool:
    return wait == LESSON_SYNC_TIMEOUT_S


def sync_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [line for line in session_messages(caplog) if line.startswith("lesson.sync ")]


async def test_a_lost_ack_while_the_voice_waits_is_recovered_by_a_sync(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    page = FakePage(log, fires=True)
    epochs = asyncio.Event()
    pace = LongWaits()
    loop, source, speaker, gates, stop = answering_into_clip(
        log, page, epochs, pace=pace, grace_s=GRACE_S
    )

    running = asyncio.create_task(loop.run())
    turn = await parked_on_epochs(log, page, source, gates)
    page.fires = True
    synced = len(log)
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        assert pace.release(graces)
        await asyncio.wait_for(
            page.seen("lesson.cue", len(sent(log, "lesson.cue")) + 1), HANG_GUARD_S
        )
    epochs.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    (sync,) = page.syncs_seen
    assert sync_lines(caplog) == [
        f"lesson.sync epoch={sync['epoch']} barrier={sync['barrier']} waiting=True reason=unacked"
    ]
    after = sent(log[synced:], "lesson.cue")
    assert after[0]["tag"] == scene_cue(2, "clip") and after[0]["barrier"] == sync["barrier"]
    assert cued(log[synced:], speaker) == [*CLIP_CUES, *EPOCHS_CUES]
    assert speaker.utterances[2] == [*CLIP_OPENED, *CLIP_OPENED, *EPOCHS_OPENED]
    assert sent(log, "lesson.state")[-1]["wait"] is None and loop._holds == 0


async def test_a_sync_answered_at_the_voices_position_keeps_the_picture_following(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    page = FakePage(log, fires=True)
    epochs = asyncio.Event()
    pace = LongWaits()
    loop, source, speaker, gates, stop = answering_into_clip(
        log, page, epochs, pace=pace, grace_s=GRACE_S
    )

    running = asyncio.create_task(loop.run())
    turn = await parked_on_epochs(log, page, source, gates)
    for cue_id in sorted(page.held):
        page.fire(cue_id, acked=False)
    page.fires = True
    synced = len(log)
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        with line_seen("lesson.synced ") as answered:
            assert pace.release(graces)
            await asyncio.wait_for(answered.wait(), HANG_GUARD_S)
        epochs.set()
        await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    (sync,) = page.syncs_seen
    assert cued(log[synced:], speaker) == EPOCHS_CUES
    assert {cue["barrier"] for cue in sent(log[synced:], "lesson.cue")} == {sync["barrier"]}
    assert [line for line in session_messages(caplog) if line.startswith("tag.discarded ")] == []
    assert speaker.utterances[2] == [*CLIP_OPENED, *EPOCHS_OPENED]
    assert loop._lesson.acked == Cursor(scene=3, step=3)


async def test_a_script_that_lands_before_the_sync_is_answered_keeps_the_picture_following() -> (
    None
):
    log: list[tuple[str, object]] = []
    page = FakePage(log, fires=True, syncs=False)
    epochs = asyncio.Event()
    pace = LongWaits()
    loop, source, speaker, gates, stop = answering_into_clip(
        log, page, epochs, pace=pace, grace_s=GRACE_S
    )

    running = asyncio.create_task(loop.run())
    turn = await parked_on_epochs(log, page, source, gates)
    scene_two, *steps = sorted(page.held)
    page.fire(scene_two)
    for cue_id in steps:
        page.fire(cue_id, acked=False)
    page.fires = True
    synced = len(log)
    last = typing.cast(int, sent(log, "lesson.state")[-1]["seq"])

    def cleared(payload: dict[str, object]) -> bool:
        return payload["wait"] is None and typing.cast(int, payload["seq"]) > last

    assert pace.release(graces)
    await asyncio.wait_for(page.seen("lesson.sync", 1), HANG_GUARD_S)
    epochs.set()
    await asyncio.wait_for(page.state_where(cleared), HANG_GUARD_S)
    assert sent(log[synced:], "lesson.cue") == []
    page.answer_sync()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    (sync,) = page.syncs_seen
    assert cued(log[synced:], speaker) == EPOCHS_CUES
    assert {cue["barrier"] for cue in sent(log[synced:], "lesson.cue")} == {sync["barrier"]}
    assert speaker.utterances[2] == [*CLIP_OPENED, *EPOCHS_OPENED]
    assert loop._lesson.acked == Cursor(scene=3, step=3)


async def test_a_sync_the_page_never_answers_still_releases_the_wait() -> None:
    log: list[tuple[str, object]] = []
    page = FakePage(log, fires=True, syncs=False)
    epochs = asyncio.Event()
    pace = LongWaits()
    loop, source, speaker, gates, stop = answering_into_clip(
        log, page, epochs, pace=pace, grace_s=GRACE_S
    )

    running = asyncio.create_task(loop.run())
    turn = await parked_on_epochs(log, page, source, gates)
    page.fires = True
    assert pace.release(graces)
    await asyncio.wait_for(page.seen("lesson.sync", 1), HANG_GUARD_S)
    cues = len(sent(log, "lesson.cue"))
    await asyncio.wait_for(pace.holding(bound), HANG_GUARD_S)
    assert loop._holds == 1
    timed_out = len(log)
    assert pace.release(bound) == 1
    await asyncio.wait_for(page.seen("lesson.cue", cues + 1), HANG_GUARD_S)
    epochs.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    (sync,) = page.syncs_seen
    after = sent(log[timed_out:], "lesson.cue")
    assert after[0]["tag"] == scene_cue(2, "clip") and after[0]["barrier"] == sync["barrier"]
    assert cued(log[timed_out:], speaker) == [*CLIP_CUES, *EPOCHS_CUES]
    assert speaker.utterances[2] == [*CLIP_OPENED, *CLIP_OPENED, *EPOCHS_OPENED]
    assert sent(log, "lesson.state")[-1]["wait"] is None and loop._holds == 0


async def test_a_lost_ack_while_the_voice_speaks_sends_no_sync(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    page = FakePage(log, fires=True)
    pace = LongWaits()
    gate = asyncio.Event()
    gate.set()
    speaker = FakeSpeaker(log, gate)
    loop, source, _, gates, stop = answering_into_clip(
        log, page, opened(), speaker=speaker, pace=pace, grace_s=GRACE_S
    )

    running = asyncio.create_task(loop.run())
    await asked_on_clip(page, source, gates[0])
    page.fires = False
    gate.clear()
    speaker.held.clear()
    mark = len(log)
    await pull_past(source, gates[1])
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    (scene_two,) = sent(log[mark:], "lesson.cue")
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        assert pace.release(graces)
        await asyncio.wait_for(asyncio.wait(cue_watches(loop)), HANG_GUARD_S)
    page.fires = True
    page.fire(int(typing.cast(int, scene_two["cue_id"])))
    gate.set()
    await asyncio.wait_for(asyncio.wait([turn_task("turn-3")]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    unacked = f"lesson.cue_unacked epoch=1 cue_id={scene_two['cue_id']} kind=scene n=2"
    assert f"{unacked} waited_ms=10000" in unacked_lines(caplog)
    assert sync_lines(caplog) == [] and page.syncs_seen == []
    cues = sent(log[mark:], "lesson.cue")
    assert {cue["barrier"] for cue in cues} == {scene_two["barrier"]}
    assert cued(log[mark:], speaker) == [*CLIP_CUES, *EPOCHS_CUES]
    assert speaker.utterances[2] == [*CLIP_OPENED, *EPOCHS_OPENED]


async def test_a_sync_raised_mid_speech_lets_the_next_scene_cue_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[tuple[str, object]] = []
    page = FakePage(log, fires=True)
    gate = asyncio.Event()
    gate.set()
    speaker = FakeSpeaker(log, gate, hold_at=2 + len(said("clip", 1)) + len(said("clip", 2)))
    epochs = asyncio.Event()
    build = FakeBuild(log, gates=[opened(), opened(), epochs])
    loop, source, _, gates, stop = answering_into_clip(
        log, page, opened(), speaker=speaker, build=build
    )
    loop._lesson.scripts["epochs"] = SCRIPTS["epochs"]

    running = asyncio.create_task(loop.run())
    await asked_on_clip(page, source, gates[0])
    page.fires = False
    gate.clear()
    speaker.held.clear()
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await pull_past(source, gates[1])
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
        scene_two, step_two, step_three = sorted(page.held)
        page.fire(scene_two)
        page.fire(step_two)
        failed = len(log)
        with line_seen("lesson.synced ") as synced:
            page.fail(step_three, "runtime")
            await asyncio.wait_for(synced.wait(), HANG_GUARD_S)
        assert "epochs" not in loop._lesson.built
        with line_seen("speech.held turn_id=turn-3 scene_id=epochs") as held:
            epochs.set()
            await asyncio.wait_for(held.wait(), HANG_GUARD_S)
        page.fires = True
        gate.set()
        await asyncio.wait_for(asyncio.wait([turn_task("turn-3")]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    (sync,) = page.syncs_seen
    assert speaker.utterances[2] == [*CLIP_OPENED, *EPOCHS_OPENED]
    assert not [line for line in caplog.messages if line.startswith("speech.redirected")]
    assert cued(log[failed:], speaker) == EPOCHS_CUES
    assert {cue["barrier"] for cue in sent(log[failed:], "lesson.cue")} == {sync["barrier"]}
    assert loop._lesson.acked == Cursor(scene=3, step=3)


async def test_a_hold_the_page_falls_behind_logs_behind(caplog: pytest.LogCaptureFixture) -> None:
    log: list[tuple[str, object]] = []
    page = FakePage(log, fires=True)
    loop, source, speaker, gates, stop = answering_into_clip(log, page, opened())
    loop._lesson.scripts["epochs"] = SCRIPTS["epochs"]

    running = asyncio.create_task(loop.run())
    await asked_on_clip(page, source, gates[0])
    page.fires = False
    shown = picture_since(sent(log, "lesson.state")[-1])
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await pull_past(source, gates[1])
        await asyncio.wait_for(page.state_where(shown), HANG_GUARD_S)
        turn = turn_task("turn-3")
        scene_two, _, _ = sorted(page.held)
        page.scene_id, page.step = "ratio", 3
        page.fires = True
        with line_seen("speech.held turn_id=turn-3 scene_id=epochs") as held:
            page.fail(scene_two, "runtime")
            await asyncio.wait_for(held.wait(), HANG_GUARD_S)
        await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    held_lines = [line for line in caplog.messages if line.startswith("speech.held turn_id=turn-3")]
    assert [line.rsplit("outcome=", 1)[1] for line in held_lines] == ["behind", "built"]
    assert "speech.redirected turn_id=turn-3 scene=1 step=3" in caplog.messages
    assert not turn.cancelled() and turn.exception() is None
    assert speaker.utterances[2] == [*CLIP_OPENED, *CLIP_OPENED, *EPOCHS_OPENED]


UPSTREAM = APIError("upstream", httpx2.Request("POST", "https://reasoning.invalid"), body=None)
TRANSFER_TEXTS = [question.text for entry in small().transfer for question in entry.questions]
LEAD_DELTAS = ["other\n", "Good question. ", "The lesson will get there."]
LEAD_CLAUSES = ["Good question.", "The lesson will get there."]
HOLD_WORDS = "what is ppo anyway"
LATER_WORDS = "is it like reinforce"
GREETING_REPLY = "I want to train a walking robot and I have used gym"
READ_GOAL = "train a walking robot"
BARGE_WORDS = "sorry, I build robots"
MAP_KEY = map_key("PPO", map_prompt_text())
REFUSED_CORES = ["{}", '{"ideas": []}', '{"terms": []}']
REFUSED_RESTS = ["{}", '{"ideas": []}']


def lead_cfg(tmp_path: Path) -> TurnLoopConfig:
    return concept_cfg().model_copy(update={"planned": True, "state_dir": tmp_path})


def core_call(body: str | None = None) -> list[TurnChunk]:
    text = core().model_dump_json(by_alias=True) if body is None else body
    return [
        TurnChunk(kind="tool_call", text=text, tool_call_id="call-core", tool_name=MAP_CORE_TOOL)
    ]


def rest_call(body: str | None = None) -> list[TurnChunk]:
    return [TurnChunk(kind="spoken", text=strict(rest()) if body is None else body)]


def review_call(*categories: str) -> list[TurnChunk]:
    verdict = MapVerdict(faults=[wrong_fault(category) for category in categories])
    return [TurnChunk(kind="spoken", text=verdict.model_dump_json())]


def wrong_fault(category: str = "wrong_point") -> ReviewFault:
    return ReviewFault.model_validate(
        {
            "category": category,
            "idea": small().ideas[0].id,
            "field": "recall",
            "item": "Recall 1",
            "what": "The expected point is wrong.",
        }
    )


def background_call(
    reaches: str | None = "advantage", goal: str = READ_GOAL, built: bool = True
) -> list[TurnChunk]:
    text = Background(goal=goal, built=built, reaches=reaches).model_dump_json()
    return [
        TurnChunk(kind="tool_call", text=text, tool_call_id="call-bg", tool_name=BACKGROUND_TOOL)
    ]


async def core_fault(body: str) -> str:
    call = TurnChunk(kind="tool_call", text=body, tool_call_id="c", tool_name=MAP_CORE_TOOL)
    found = await write_map_core(
        FakeWriter([WriterStream([call])]),
        "PPO",
        False,
        None,
        answer="",
        model="m",
        effort="e",
        max_tokens=1,
        timeout_s=1.0,
    )
    assert isinstance(found, ToolFailure)
    return found.detail


async def rest_fault(body: str) -> str:
    stream = WriterStream([], finish_reason="stop", content=[body])
    found = await write_map_rest(
        FakeWriter([stream]),
        "PPO",
        False,
        core(),
        None,
        model="m",
        effort="e",
        max_tokens=1,
        timeout_s=1.0,
    )
    assert isinstance(found, ToolFailure)
    return found.detail


async def keep_small(
    state_dir: Path,
    example: str | None = None,
    protagonist: str = "Maya",
    details: list[str] | None = None,
) -> None:
    if example is None:
        kept = small()
    else:
        if details is None:
            details = example_terms(example)
        told = {"protagonist": protagonist, "details": details}
        kept = edited(lambda data: data.update(example=example, **told))
    await MapStore(state_dir / "maps").keep(MAP_KEY, "PPO", kept, MapVerdict(faults=[]))


class Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []
        self.changed = asyncio.Event()

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())
        self.changed.set()

    def starting(self, prefix: str) -> list[str]:
        return [line for line in self.lines if line.startswith(prefix)]

    async def until(self, prefix: str, count: int = 1) -> None:
        async def seen() -> None:
            while len(self.starting(prefix)) < count:
                self.changed.clear()
                await self.changed.wait()

        await asyncio.wait_for(seen(), HANG_GUARD_S)


def before_fault(lines: list[str]) -> list[str]:
    return [line.partition(" fault=")[0] for line in lines]


def logged_fault(line: str) -> str:
    return ast.literal_eval(line.partition(" fault=")[2])


class Lead(typing.NamedTuple):
    log: list[tuple[str, object]]
    speaker: FakeSpeaker
    page: FakePage
    reasoning: FakeReasoning
    loop: TurnLoop
    source: ScriptedSource
    pace: RecordingPace
    lines: Lines
    state_dir: Path

    def start(self) -> asyncio.Task[None]:
        return asyncio.create_task(self.loop.run())

    async def close(self, stop: asyncio.Event, running: asyncio.Task[None]) -> None:
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(self.loop.aclose(), HANG_GUARD_S)

    def said(self) -> list[str]:
        return [" ".join(utterance) for utterance in self.speaker.utterances]

    def voice(self) -> list[TurnPrompt]:
        return [
            prompt
            for name, prompt in self.reasoning.every
            if name == "voice" and prompt.system not in VOICED
        ]

    def kept(self) -> Path:
        return self.state_dir / "maps" / MAP_KEY


MakeLead = Callable[..., Lead]


@pytest.fixture
def lead(tmp_path: Path) -> Iterator[MakeLead]:
    made: list[FakeReasoning] = []
    handlers: list[Lines] = []
    watched = logging.getLogger("tutor.session")
    level = watched.level
    watched.setLevel(logging.INFO)

    def make(
        script: list[InputEvent | asyncio.Event],
        *,
        side: dict[str, Sequence[list[TurnChunk] | BaseException]] | None = None,
        gates: dict[str, Sequence[asyncio.Event | None]] | None = None,
        voice_gate: asyncio.Event | None = None,
        holds_at: int = 0,
        speaker_gate: asyncio.Event | None = None,
        replies: list[list[str]] | None = None,
        state_dir: Path | None = None,
        pace: Callable[[float], Awaitable[None]] | None = None,
        pump_pace: Callable[[float], Awaitable[None]] = unpumped,
        clock: Callable[[], float] | None = None,
        speaker_for: Callable[[list[tuple[str, object]]], FakeSpeaker] | None = None,
        scripts: Sequence[list[TurnChunk]] | None = None,
        script_gates: Sequence[asyncio.Event] | None = None,
        build_gates: Sequence[asyncio.Event] | None = None,
        build_holds: dict[str, asyncio.Event] | None = None,
        catch_up_gates: dict[str, asyncio.Event] | None = None,
        fires: bool = False,
        fallback: list[str] = LEAD_DELTAS,
        voice_holds: dict[int, asyncio.Event] | None = None,
        voiced: dict[str, Sequence[list[TurnChunk]]] | None = None,
        voiced_gates: dict[str, Sequence[asyncio.Event | None]] | None = None,
        verdicts: dict[str, Sequence[list[TurnChunk]]] | None = None,
        verdict_gates: dict[str, Sequence[asyncio.Event | None]] | None = None,
        label_holds: dict[int, asyncio.Event] | None = None,
        voiced_ran_out: dict[str, Sequence[bool]] | None = None,
        voiced_holds: dict[str, Sequence[int]] | None = None,
        registry_for: Callable[[list[tuple[str, object]]], FakeRegistry] | None = None,
        **update: object,
    ) -> Lead:
        log: list[tuple[str, object]] = []
        if speaker_for is None:
            speaker = FakeSpeaker(log, gate=speaker_gate, hold_at=1)
        else:
            speaker = speaker_for(log)
        page = FakePage(log, fires=fires)
        reasoning = FakeReasoning(
            log,
            spoken_chunks(fallback),
            speaker.received,
            gate=voice_gate,
            holds_at=holds_at,
            turns=None if replies is None else [spoken_chunks(reply) for reply in replies],
            scripts=scripts,
            script_gates=script_gates,
            side=side,
            side_gates=gates,
            catch_up_gates=catch_up_gates,
            voice_holds=voice_holds,
            voiced=voiced,
            voiced_gates=voiced_gates,
            verdicts=verdicts,
            verdict_gates=verdict_gates,
            label_holds=label_holds,
            voiced_ran_out=voiced_ran_out,
            voiced_holds=voiced_holds,
        )
        made.append(reasoning)
        lines = Lines()
        handlers.append(lines)
        watched.addHandler(lines)
        folder = tmp_path if state_dir is None else state_dir
        # a map kept in the folder before the lesson is made is there for the lesson to load
        seeded = (folder / "maps").exists()
        cfg = lead_cfg(folder).model_copy(update={"seeded_maps": seeded, **update})
        source = ScriptedSource(script)
        recording = RecordingPace()
        loop = TurnLoop(
            cfg,
            source,
            FakeSearch(log, found()),
            speaker,
            page,
            reasoning,
            FakeRegistry(log) if registry_for is None else registry_for(log),
            time.perf_counter if clock is None else clock,
            pace=recording if pace is None else pace,
            build=FakeBuild(log, gates=build_gates, per_step=True, holds=build_holds),
            pump_pace=pump_pace,
        )
        return Lead(log, speaker, page, reasoning, loop, source, recording, lines, folder)

    yield make
    for lines in handlers:
        watched.removeHandler(lines)
    watched.setLevel(level)
    leaked = [
        (name, text)
        for reasoning in made
        for name, prompt in reasoning.every
        if name != REVIEW_FORMAT
        for text in TRANSFER_TEXTS
        if text in prompt.system
        or text in prompt.user_text
        or any(text in message.content for message in prompt.history)
    ]
    assert leaked == []


NEW_TO_IT = "I'm new to it."
GREETING_LINE = (
    "Asked what brings them to PPO and whether they have built or used anything like it, "
    "the learner said: "
)
REFUSED_READING = [
    TurnChunk(kind="tool_call", text="{}", tool_call_id="call-bg", tool_name=BACKGROUND_TOOL)
]


class Greeted(typing.NamedTuple):
    s: Lead
    answers: asyncio.Event
    stop: asyncio.Event
    running: asyncio.Task[None]
    leaves: asyncio.Event | None

    async def answer(self) -> None:
        await pull_past(self.s.source, self.answers)

    async def close(self) -> None:
        if self.leaves is not None:
            await pull_past(self.s.source, self.leaves)
        await self.s.close(self.stop, self.running)


async def greeted(
    lead: MakeLead,
    answer: str = NEW_TO_IT,
    side: dict[str, Sequence[list[TurnChunk] | BaseException]] | None = None,
    unmapped: bool = False,
    **update: object,
) -> Greeted:
    answers, stop = asyncio.Event(), asyncio.Event()
    # a turn holding for a map that never lands is cut by the learner before the lesson closes
    leaves = asyncio.Event() if unmapped else None
    cut = [] if leaves is None else [leaves, SpeechStarted()]
    s = lead(
        [answers, EndOfTurn(text=answer), *cut, stop],
        side={MAP_CORE_TOOL: [core_call()], **(side or {})},
        **update,
    )
    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    return Greeted(s, answers, stop, running, leaves)


async def answered(lead: MakeLead, answer: str = NEW_TO_IT, **update: object) -> Greeted:
    g = await greeted(lead, answer, **update)
    await g.answer()
    return g


def calls(s: Lead, system: str) -> list[str]:
    return [prompt.user_text for _, prompt in s.reasoning.every if prompt.system == system]


async def test_the_greeting_does_not_wait_for_the_map(lead: MakeLead) -> None:
    stop = asyncio.Event()
    s = lead([stop], side={MAP_CORE_TOOL: [core_call()]})

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert s.said() == [OPENED]
    hello, greeting = s.reasoning.voiced
    assert (hello.system, greeting.system) == (HELLO_PROMPT, GREETING_PROMPT)
    assert "The running example" not in greeting.user_text
    assert s.reasoning.every[:2] == [("voice", hello), ("voice", greeting)]
    assert s.lines.starting("lead.greeting") == ["lead.greeting"]
    assert "lead.hold" not in s.lines.lines
    assert s.reasoning.side_prompts[MAP_CORE_TOOL] == []
    assert not s.lines.starting("map.result")
    assert s.loop._phase == "opening"


async def heard(s: Lead, clause: str) -> None:
    async def seen() -> None:
        while not s.speaker.utterances or clause not in s.speaker.utterances[-1]:
            s.speaker.received.clear()
            await s.speaker.received.wait()

    await asyncio.wait_for(seen(), HANG_GUARD_S)


async def reads(s: Lead, state: str) -> None:
    async def seen() -> None:
        while states(s.log)[-1] != state:
            s.page.arrival("state").clear()
            await s.page.arrival("state").wait()

    await asyncio.wait_for(seen(), HANG_GUARD_S)


async def voiced_as(s: Lead, system: str, count: int) -> FakeStream:
    async def seen() -> None:
        while [prompt.system for prompt in s.reasoning.voiced].count(system) < count:
            s.reasoning.voice_seen.clear()
            await s.reasoning.voice_seen.wait()

    await asyncio.wait_for(seen(), HANG_GUARD_S)
    calls = zip(s.reasoning.voiced, s.reasoning.voiced_streams, strict=True)
    return [stream for prompt, stream in calls if prompt.system == system][count - 1]


async def both_held(s: Lead) -> list[FakeStream]:
    await asyncio.wait_for(s.reasoning.voicing(2), HANG_GUARD_S)
    streams = list(s.reasoning.voiced_streams)
    await asyncio.wait_for(asyncio.gather(*(st.held.wait() for st in streams)), HANG_GUARD_S)
    return streams


async def test_the_hello_and_the_greeting_start_together(lead: MakeLead) -> None:
    hello_gate, greeting_gate = asyncio.Event(), asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [stop],
        voiced={HELLO_PROMPT: [spoken_chunks([HELLO])]},
        voiced_gates={HELLO_PROMPT: [hello_gate], GREETING_PROMPT: [greeting_gate]},
    )

    running = s.start()
    streams = await both_held(s)
    started = [prompt.system for prompt in s.reasoning.voiced]
    yielded = [stream.yielded for stream in streams]
    hello_gate.set()
    greeting_gate.set()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert sorted(started) == sorted([HELLO_PROMPT, GREETING_PROMPT])
    assert yielded == [0, 0]
    assert s.said() == [OPENED]
    (hello,) = [prompt for prompt in s.reasoning.voiced if prompt.system == HELLO_PROMPT]
    assert hello.user_text == hello_text("PPO", STARTING_FROM)
    assert s.lines.starting("lead.greeting") == ["lead.greeting"]


async def test_the_hello_plays_before_the_greeting(lead: MakeLead) -> None:
    hello_gate = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [stop],
        voiced={HELLO_PROMPT: [spoken_chunks(["Hello there, ", "today we look at PPO."])]},
        voiced_gates={HELLO_PROMPT: [hello_gate]},
    )

    running = s.start()
    greeting = await voiced_as(s, GREETING_PROMPT, 1)
    await asyncio.wait_for(greeting.ended.wait(), HANG_GUARD_S)
    early = list(s.speaker.chunks)
    hello_gate.set()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert early == []
    assert s.said() == [f"Hello there, today we look at PPO. {GREETING_SAID}"]
    assert s.lines.starting("question.asked turn_id=turn-1") == [
        "question.asked turn_id=turn-1 kind=greeting key=none"
    ]
    assert not s.lines.starting("reply.followed turn_id=turn-1")


async def test_a_hello_cut_as_a_question_is_retried_with_its_cut(lead: MakeLead) -> None:
    stop = asyncio.Event()
    asked = "Ready to dig into PPO?"
    s = lead([stop], voiced={HELLO_PROMPT: [spoken_chunks([asked]), spoken_chunks([HELLO])]})

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    first, second = [prompt for prompt in s.reasoning.voiced if prompt.system == HELLO_PROMPT]
    assert cut_line([("question", ())]) not in first.user_text
    assert second.user_text.endswith(cut_line([("question", ())]))
    assert s.said()[0] == OPENED
    assert all(asked not in said for said in s.said())


async def test_an_empty_hello_is_retried_before_the_greeting(lead: MakeLead) -> None:
    stop = asyncio.Event()
    s = lead([stop], voiced={HELLO_PROMPT: [spoken_chunks([""]), spoken_chunks([HELLO])]})

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert [prompt.system for prompt in s.reasoning.voiced].count(HELLO_PROMPT) == 2
    assert s.lines.starting("reply.retried turn_id=turn-1") == [
        "reply.retried turn_id=turn-1 n=1 why=empty"
    ]
    assert s.said()[0] == OPENED
    assert s.lines.starting("question.asked turn_id=turn-1") == [
        "question.asked turn_id=turn-1 kind=greeting key=none"
    ]


async def test_a_hello_naming_a_time_is_cut_and_retried(lead: MakeLead) -> None:
    stop = asyncio.Event()
    timed = "Hello, we start on PPO shortly."
    s = lead([stop], voiced={HELLO_PROMPT: [spoken_chunks([timed]), spoken_chunks([HELLO])]})

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    first, second = [prompt for prompt in s.reasoning.voiced if prompt.system == HELLO_PROMPT]
    assert cut_line([("timed", ())]) not in first.user_text
    assert second.user_text.endswith(cut_line([("timed", ())]))
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-1 kind=timed"]
    assert s.said()[0] == OPENED


async def test_a_teaching_line_keeps_its_time_phrase(lead: MakeLead) -> None:
    stop = asyncio.Event()
    kettle = "The kettle takes a minute to boil."
    s = lead([stop], voiced={GREETING_PROMPT: [spoken_chunks([f"{kettle} ", GREETED])]})

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert s.said()[0] == f"{HELLO} {kettle} {GREETED}"
    assert s.lines.starting("said.cut") == []
    assert [prompt.system for prompt in s.reasoning.voiced].count(GREETING_PROMPT) == 1


async def test_a_barge_in_during_the_hello_cancels_both_calls(lead: MakeLead) -> None:
    barged = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [barged, SpeechStarted(), stop],
        voiced={HELLO_PROMPT: [spoken_chunks([HELLO])]},
        voiced_gates={HELLO_PROMPT: [asyncio.Event()], GREETING_PROMPT: [asyncio.Event()]},
    )

    running = s.start()
    streams = await both_held(s)
    turn, drain = turn_task("turn-1"), turn_task(DRAIN_TASK)
    await pull_past(s.source, barged)
    await asyncio.wait_for(asyncio.wait([turn, drain]), HANG_GUARD_S)
    await s.close(stop, running)

    assert turn.cancelled() and drain.cancelled()
    assert [(stream.closed, stream.yielded) for stream in streams] == [(True, 0), (True, 0)]
    assert s.speaker.chunks == []
    assert not s.lines.starting("question.asked turn_id=turn-1")
    assert states(s.log)[-1] == "listening"


async def test_an_answer_before_the_map_waits_for_it(lead: MakeLead) -> None:
    released = asyncio.Event()
    greeted = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), stop],
        side={MAP_CORE_TOOL: [core_call()]},
        gates={MAP_CORE_TOOL: [released]},
        replies=[intro_reply("policy")],
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, greeted)
    await s.lines.until("lead.map_wait turn_id=turn-2")
    early = s.voice()
    held = [prompt.system for prompt in s.reasoning.voiced]
    released.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert early == []
    assert held == [HELLO_PROMPT, GREETING_PROMPT, HOLD_PROMPT]
    (intro,) = s.voice()
    assert intro.system == INTRO_PROMPT
    assert f"the learner said: {GREETING_REPLY}" in intro.user_text
    assert len(s.lines.starting("lead.intro")) == 1
    assert s.said() == [
        OPENED,
        " ".join([HELD, INTRO_CLAUSE, *clauses(asked_text("policy"))]),
    ]
    assert s.loop._phase == "probing"


async def test_a_hold_line_naming_a_time_is_cut_and_retried(lead: MakeLead) -> None:
    released = asyncio.Event()
    greeted = asyncio.Event()
    stop = asyncio.Event()
    timed = "We will start in just a moment."
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), stop],
        side={MAP_CORE_TOOL: [core_call()]},
        gates={MAP_CORE_TOOL: [released]},
        replies=[intro_reply("policy")],
        voiced={HOLD_PROMPT: [spoken_chunks([timed]), spoken_chunks([HELD])]},
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, greeted)
    await s.lines.until("lead.map_wait turn_id=turn-2")
    released.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    first, second = [prompt for prompt in s.reasoning.voiced if prompt.system == HOLD_PROMPT]
    assert cut_line([("timed", ())]) not in first.user_text
    assert second.user_text.endswith(cut_line([("timed", ())]))
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-2 kind=timed"]
    assert s.said()[1] == " ".join([HELD, INTRO_CLAUSE, *clauses(asked_text("policy"))])


async def test_the_hold_line_is_spoken_whole_while_the_map_is_written(lead: MakeLead) -> None:
    released = asyncio.Event()
    greeted = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), stop],
        side={MAP_CORE_TOOL: [core_call()]},
        gates={MAP_CORE_TOOL: [released]},
        replies=[intro_reply("policy")],
        voiced={HOLD_PROMPT: [spoken_chunks(HOLD_DELTAS)]},
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, greeted)
    await s.lines.until("lead.map_wait turn_id=turn-2")
    await heard(s, HOLD_CLAUSES[-1])
    early = list(s.speaker.utterances[-1])
    mapped = s.lines.starting("map.result")
    released.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert early == HOLD_CLAUSES
    assert mapped == []
    assert s.speaker.utterances[-1][:3] == [*HOLD_CLAUSES, INTRO_CLAUSE]


async def test_the_page_thinks_once_the_hold_line_has_played(lead: MakeLead) -> None:
    released = asyncio.Event()
    greeted = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), stop],
        side={MAP_CORE_TOOL: [core_call()]},
        gates={MAP_CORE_TOOL: [released]},
        replies=[intro_reply("policy")],
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    before = len(states(s.log))
    await pull_past(s.source, greeted)
    await s.lines.until("lead.map_wait turn_id=turn-2")
    await heard(s, HELD)
    await reads(s, "thinking")
    held = states(s.log)[before:]
    mapped = s.lines.starting("map.result")
    released.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert mapped == []
    assert held == ["thinking", "speaking", "thinking"]
    assert states_between(s.log, HELD, INTRO_CLAUSE) == ["thinking", "speaking"]
    assert states(s.log)[before:] == ["thinking", "speaking", "thinking", "speaking", "listening"]


async def test_a_cached_map_still_greets(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path)
    greeted = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), stop],
        side={BACKGROUND_TOOL: [[TurnChunk(kind="spoken", text="")]]},
        replies=[intro_reply("policy")],
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await turn_after(s.source, greeted, "turn-2")
    await s.close(stop, running)

    assert not [name for name, _ in s.reasoning.every if name == MAP_CORE_TOOL]
    assert [prompt.system for prompt in s.reasoning.voiced] == [HELLO_PROMPT, GREETING_PROMPT]
    assert "lead.hold" not in s.lines.lines
    (intro,) = s.voice()
    assert intro.system == INTRO_PROMPT
    assert s.said() == [OPENED, " ".join([INTRO_CLAUSE, *clauses(asked_text("policy"))])]
    assert s.loop._phase == "probing"


async def test_the_lead_path_runs_the_scripter_and_builder_without_the_planner(
    lead: MakeLead, tmp_path: Path
) -> None:
    await keep_small(tmp_path)
    greeted = asyncio.Event()
    stop = asyncio.Event()
    s = lead([greeted, EndOfTurn(text=GREETING_REPLY), stop])

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    names = {task.get_name() for task in asyncio.all_tasks()}
    await turn_after(s.source, greeted, "turn-2")
    await s.close(stop, running)

    assert {"lesson-scripter", "lesson-builder"} <= names
    assert "lesson-planner" not in names
    assert not [name for name, _ in s.reasoning.every if name == "write_plan"]


async def test_the_map_call_carries_the_map_limits(lead: MakeLead, tmp_path: Path) -> None:
    g = await answered(lead)
    s = g.s
    await s.lines.until("map.result")
    await g.close()

    cfg = s.loop._cfg
    assert s.reasoning.side_requests[MAP_CORE_TOOL] == [
        {"model": cfg.planner_model, "effort": cfg.planner_effort, "max_tokens": 42000}
    ]
    assert (cfg.planner_max_tokens, cfg.script_max_tokens) == (33000, 33000)
    assert (cfg.planner_timeout_s, cfg.map_timeout_s) == (360.0, 450.0)
    (result,) = s.lines.starting("map.result")
    assert re.fullmatch(r"map\.result source=fresh ms=\d+ attempts=1", result)

    timed = await answered(
        lead,
        unmapped=True,
        gates={MAP_CORE_TOOL: [asyncio.Event()]},
        state_dir=tmp_path / "timed",
        pace=HeldPace(),
        map_timeout_s=1e-6,
    )
    await timed.s.lines.until("map.attempt_failed call=core attempt=1 reason=timeout")
    await timed.close()


async def test_the_first_answer_is_read_at_its_own_effort(lead: MakeLead) -> None:
    g = await answered(
        lead,
        GREETING_REPLY,
        side={BACKGROUND_TOOL: [background_call(), background_call()]},
        replies=[intro_reply("advantage")],
        planner_effort="high",
        reading_effort="low",
    )
    s = g.s
    await s.lines.until("probe.placed")
    await s.lines.until("turn.spoken turn_id=turn-2")
    await g.close()

    cfg = s.loop._cfg
    assert [request["effort"] for request in s.reasoning.side_requests[MAP_CORE_TOOL]] == ["high"]
    read = {"model": cfg.planner_model, "effort": "low", "max_tokens": cfg.scorer_max_tokens}
    assert s.reasoning.side_requests[BACKGROUND_TOOL] == [read, read]


async def test_a_cached_map_greets_without_the_hold(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path)
    stop = asyncio.Event()
    s = lead([stop])

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert not [
        name for name, _ in s.reasoning.every if name in (MAP_CORE_TOOL, REST_FORMAT, REVIEW_FORMAT)
    ]
    (result,) = s.lines.starting("map.result")
    assert result.startswith("map.result source=cache ms=")
    assert s.said() == [OPENED]
    assert s.loop._transcript.history(before="none")[0] == Message(
        role="user", content=GREETING_TEXT
    )
    assert [prompt.system for prompt in s.reasoning.voiced] == [HELLO_PROMPT, GREETING_PROMPT]
    assert "lead.hold" not in s.lines.lines
    assert s.loop._map == small()
    assert s.loop._view == map_view(small())


async def test_the_core_waits_for_the_greeting_answer(lead: MakeLead) -> None:
    g = await greeted(lead)
    s = g.s
    before = calls(s, MAP_CORE_PROMPT)
    await g.answer()
    await s.lines.until("map.result")
    await g.close()

    assert before == []
    (sent,) = calls(s, MAP_CORE_PROMPT)
    assert sent.splitlines() == ["Subject: PPO", f"{GREETING_LINE}{NEW_TO_IT}"]
    lines = s.lines.lines
    assert s.lines.starting("greeting.answered") == ["greeting.answered turn_id=turn-2"]
    assert lines.index("greeting.answered turn_id=turn-2") < lines.index("map.started")
    assert lines.count("map.started") == 1


async def test_a_line_before_the_question_is_heard_is_not_the_answer(lead: MakeLead) -> None:
    barged, answers, stop = asyncio.Event(), asyncio.Event(), asyncio.Event()
    s = lead(
        [barged, SpeechStarted(), EndOfTurn(text="S."), answers, EndOfTurn(text="I'm new"), stop],
        side={MAP_CORE_TOOL: [core_call()]},
        voiced={ASK_PROMPT: [spoken_chunks([GREETED])]},
        speaker_for=lambda log: UnplayedSpeaker(log, HELLO),
    )
    speaker = typing.cast(UnplayedSpeaker, s.speaker)

    running = s.start()
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    await pull_past(s.source, barged)
    await s.lines.until("turn.spoken turn_id=turn-2")
    early = (calls(s, MAP_CORE_PROMPT), calls(s, BACKGROUND_PROMPT), s.loop._background_answer)
    await pull_past(s.source, answers)
    await s.lines.until("map.result")
    await s.close(stop, running)

    assert s.lines.starting("greeting.early") == ["greeting.early turn_id=turn-2"]
    assert early == ([], [], "")
    assert s.said()[:2] == [HELLO, f"{' '.join(LEAD_CLAUSES)} {GREETED}"]
    assert len(asked_kind(s, "greeting_again")) == 1
    assert "question.asked turn_id=turn-2 kind=greeting key=none" in s.lines.lines
    assert s.lines.starting("greeting.answered") == ["greeting.answered turn_id=turn-3"]
    (sent,) = calls(s, MAP_CORE_PROMPT)
    assert sent.splitlines()[1] == f"{GREETING_LINE}I'm new"


async def test_a_quiet_answer_starts_the_plan_as_nothing(lead: MakeLead) -> None:
    q = await quiet_core(lead)
    s = q.s
    before = calls(s, MAP_CORE_PROMPT)
    q.timeline.advance(q.due)
    await asyncio.wait_for(s.reasoning.sided(MAP_CORE_TOOL, 1), HANG_GUARD_S)
    q.released.set()
    await s.lines.until("map.result")
    await s.close(q.stop, q.running)

    assert before == []
    assert s.lines.starting("turn.pump") == ["turn.pump key=background kind=no_answer"]
    assert s.lines.starting("greeting.answered") == ["greeting.answered turn_id=turn-2"]
    (sent,) = calls(s, MAP_CORE_PROMPT)
    assert sent.endswith("the learner said: nothing")
    assert s.loop._background_answer == ""


@pytest.mark.parametrize(
    ("first", "path", "placed"),
    [
        (background_call(None, built=False), "new", None),
        (background_call(None), "check", "advantage"),
        (REFUSED_READING, "new", None),
    ],
    ids=["not_built", "built", "refused"],
)
async def test_the_reading_runs_with_no_chain_once_the_answer_is_taken(
    lead: MakeLead, first: list[TurnChunk], path: str, placed: str | None
) -> None:
    landed = asyncio.Event()
    g = await greeted(
        lead,
        GREETING_REPLY,
        side={BACKGROUND_TOOL: [first, background_call("advantage")]},
        gates={MAP_CORE_TOOL: [landed]},
    )
    s = g.s
    await g.answer()
    await asyncio.wait_for(s.reasoning.sided(BACKGROUND_TOOL, 1), HANG_GUARD_S)
    await asyncio.wait_for(s.reasoning.side_streams[BACKGROUND_TOOL][0].ended.wait(), HANG_GUARD_S)
    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)
    early = (len(calls(s, BACKGROUND_PROMPT)), s.lines.starting("map.result"))
    unplaced = s.lines.starting("learner.path")
    landed.set()
    await s.lines.until("learner.path")
    if path == "check":
        await s.lines.until("probe.placed")
    await g.close()

    chain = [f"- {idea}: {s.loop._core.idea(idea).title}" for idea in s.loop._probe.chain]
    empty, *second = calls(s, BACKGROUND_PROMPT)
    assert (early, unplaced) == ((1, []), [])
    assert f"Answer: {GREETING_REPLY}" in empty.splitlines()
    assert empty.splitlines()[-1] == "Main chain, simplest first:"
    assert s.lines.starting("learner.path") == [f"learner.path path={path}"]
    (result,) = s.lines.starting("map.result")
    assert s.lines.lines.index(result) < s.lines.lines.index(f"learner.path path={path}")
    assert [text.splitlines()[-len(chain) :] for text in second] == [chain] * (path == "check")
    assert s.loop._path == path
    assert s.loop._probe.placed == placed
    assert s.lines.starting("probe.placed") == ["probe.placed idea=advantage"] * (path == "check")


async def test_a_quiet_answer_is_new_whatever_the_reading_says(lead: MakeLead) -> None:
    q = await quiet_core(
        lead, side={BACKGROUND_TOOL: [background_call(None), background_call("advantage")]}
    )
    s = q.s
    q.timeline.advance(q.due)
    await asyncio.wait_for(s.reasoning.sided(BACKGROUND_TOOL, 1), HANG_GUARD_S)
    (reader,) = [task for task in s.loop._background if task.get_name() == "lead-background"]
    q.released.set()
    await asyncio.wait_for(reader, HANG_GUARD_S)
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(q.stop, q.running)

    assert s.lines.starting("turn.pump") == ["turn.pump key=background kind=no_answer"]
    (read,) = calls(s, BACKGROUND_PROMPT)
    assert "Answer: " in read.splitlines()
    assert s.lines.starting("learner.path") == ["learner.path path=new"]
    assert s.loop._path == "new"
    assert s.loop._probe.placed is None
    assert s.lines.starting("probe.placed") == []


@pytest.mark.parametrize(("seeded", "source", "cores"), [(False, "fresh", 1), (True, "cache", 0)])
async def test_a_lesson_with_a_learner_never_loads_a_saved_map(
    lead: MakeLead, tmp_path: Path, seeded: bool, source: str, cores: int
) -> None:
    await keep_small(tmp_path)
    g = await greeted(lead, replies=[intro_reply("policy")], seeded_maps=seeded)
    s = g.s
    loaded = s.lines.starting("map.result")
    await g.answer()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await g.close()

    assert len(loaded) == (1 if seeded else 0)
    (result,) = s.lines.starting("map.result")
    assert result.startswith(f"map.result source={source} ")
    assert len(calls(s, MAP_CORE_PROMPT)) == cores
    assert (s.loop._map == small()) is seeded
    assert s.lines.lines.count("map.started") == cores


@pytest.mark.parametrize(
    ("spoke_at", "taken"), [(0.5, "greeting.early"), (1.0, "greeting.answered")]
)
async def test_a_question_cut_before_its_end_has_not_been_put(
    lead: MakeLead, spoke_at: float, taken: str
) -> None:
    clock = SetClock()
    spoke, stop = asyncio.Event(), asyncio.Event()
    s = lead(
        [spoke, SpeechStarted(), EndOfTurn(text=NEW_TO_IT), stop],
        side={MAP_CORE_TOOL: [core_call()]},
        clock=clock,
        speaker_for=lambda log: FakeSpeaker(log, timings=[(0, 1000)] * 4),
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    ends = s.loop._greeting_put
    clock.now = spoke_at
    await pull_past(s.source, spoke)
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert ends == 1.0
    assert [line for line in s.lines.lines if line.startswith("greeting.")] == [
        f"{taken} turn_id=turn-2"
    ]
    assert len(calls(s, MAP_CORE_PROMPT)) == (1 if taken == "greeting.answered" else 0)


async def test_only_the_first_line_after_the_question_is_the_answer(lead: MakeLead) -> None:
    released = asyncio.Event()
    answers, more, stop = asyncio.Event(), asyncio.Event(), asyncio.Event()
    s = lead(
        [answers, EndOfTurn(text=GREETING_REPLY), more, SpeechStarted()]
        + [EndOfTurn(text=LATER_WORDS), stop],
        side={
            MAP_CORE_TOOL: [core_call()],
            BACKGROUND_TOOL: [background_call(None), background_call("advantage")],
        },
        gates={MAP_CORE_TOOL: [released]},
        replies=[intro_reply("policy")],
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, answers)
    await s.lines.until("lead.map_wait turn_id=turn-2")
    await pull_past(s.source, more)
    await s.lines.until("lead.map_wait turn_id=turn-3")
    released.set()
    await s.lines.until("probe.placed")
    await s.lines.until("turn.spoken turn_id=turn-3")
    await s.close(stop, running)

    assert s.lines.starting("greeting.answered") == ["greeting.answered turn_id=turn-2"]
    assert s.lines.lines.count("map.started") == 1
    (sent,) = calls(s, MAP_CORE_PROMPT)
    assert sent.splitlines()[1] == f"{GREETING_LINE}{GREETING_REPLY}"
    first, second = calls(s, BACKGROUND_PROMPT)
    assert f"Answer: {GREETING_REPLY}" in first.splitlines()
    assert f"Answer: {GREETING_REPLY} {LATER_WORDS}" in second.splitlines()
    assert s.loop._background_answer == f"{GREETING_REPLY} {LATER_WORDS}"
    assert s.loop._probe.placed == "advantage"


@pytest.mark.parametrize(
    ("built", "path", "placed"), [(True, "check", "advantage"), (False, "new", None)]
)
async def test_a_seeded_lesson_reads_the_answer_once_with_the_chain(
    lead: MakeLead, tmp_path: Path, built: bool, path: str, placed: str | None
) -> None:
    await keep_small(tmp_path)
    reading = [background_call("advantage", built=built)]
    g = await greeted(lead, GREETING_REPLY, side={BACKGROUND_TOOL: reading})
    s = g.s
    await g.answer()
    await asyncio.wait_for(s.reasoning.sided(BACKGROUND_TOOL, 1), HANG_GUARD_S)
    (reader,) = [task for task in s.loop._background if task.get_name() == "lead-background"]
    await asyncio.wait_for(reader, HANG_GUARD_S)
    await s.lines.until("turn.spoken turn_id=turn-2")
    await g.close()

    chain = [f"- {idea}: {s.loop._core.idea(idea).title}" for idea in s.loop._probe.chain]
    (read,) = calls(s, BACKGROUND_PROMPT)
    assert read.splitlines()[-len(chain) :] == chain
    assert s.lines.starting("learner.path") == [f"learner.path path={path}"]
    assert s.loop._path == path
    assert s.loop._probe.placed == placed
    assert s.lines.starting("probe.placed") == ["probe.placed idea=advantage"] * built
    assert calls(s, MAP_CORE_PROMPT) == []
    assert "map.started" not in s.lines.lines


async def test_the_reply_to_the_greeting_is_the_background_answer(
    lead: MakeLead, tmp_path: Path
) -> None:
    await keep_small(tmp_path)
    greeted = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), stop],
        side={BACKGROUND_TOOL: [[TurnChunk(kind="spoken", text="")]]},
        replies=[intro_reply("policy")],
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await turn_after(s.source, greeted, "turn-2")
    await s.close(stop, running)

    (read,) = s.reasoning.side_prompts[BACKGROUND_TOOL]
    assert f"Question: {OPENED}" in read.user_text
    assert f"Answer: {GREETING_REPLY}" in read.user_text
    assert f"Starting from: {STARTING_FROM}" in read.user_text
    chain = [line for line in read.user_text.splitlines() if line.startswith("- ")]
    assert chain == [f"- {idea}: {VIEW.idea(idea).title}" for idea in main_chain(VIEW)]
    (reply,) = s.voice()
    assert reply.system == INTRO_PROMPT
    assert f"The first question: {asked_text('policy')}" in reply.user_text.splitlines()
    assert f"the learner said: {GREETING_REPLY}" in reply.user_text
    assert s.speaker.utterances[1] == [INTRO_CLAUSE, *clauses(asked_text("policy"))]
    assert "question.asked turn_id=turn-2 kind=probe key=policy:explain" in s.lines.lines
    assert s.loop._phase == "probing"
    assert s.loop._reading is None
    assert "lead.phase from=opening to=probing" in s.lines.lines


async def test_a_barge_in_during_the_greeting_gets_its_question_again(
    lead: MakeLead, tmp_path: Path
) -> None:
    await keep_small(tmp_path)
    gate = asyncio.Event()
    stop = asyncio.Event()
    speaker_held = asyncio.Event()
    s = lead(
        [speaker_held, SpeechStarted(), EndOfTurn(text=BARGE_WORDS), stop],
        side={BACKGROUND_TOOL: [background_call()]},
        voiced={ASK_PROMPT: [spoken_chunks([GREETED])]},
        speaker_for=lambda log: FakeSpeaker(log, gate=gate, hold_at=2),
    )
    held = s.speaker.held

    async def relay() -> None:
        await held.wait()
        speaker_held.set()

    relaying = asyncio.create_task(relay())
    running = s.start()
    await s.lines.until("greeting.early")
    gate.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await relaying
    await s.close(stop, running)

    assert s.lines.starting("greeting.early") == ["greeting.early turn_id=turn-2"]
    assert s.reasoning.side_prompts[BACKGROUND_TOOL] == []
    assert s.loop._background_answer == ""
    assert len(s.speaker.utterances[0]) == 2
    assert OPENED.startswith(" ".join(s.speaker.utterances[0]))
    assert s.said()[1] == f"{' '.join(LEAD_CLAUSES)} {GREETED}"
    assert [prompt.system for prompt in s.voice()] == [LEAD_PROMPT]
    assert len(asked_kind(s, "greeting_again")) == 1
    assert s.lines.starting("greeting.answered") == []
    assert s.loop._phase == "opening"
    assert s.loop._reading is None


async def test_the_background_is_read_once(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path)
    greeted = asyncio.Event()
    barged = asyncio.Event()
    reading = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), barged, SpeechStarted()]
        + [EndOfTurn(text=LATER_WORDS), stop],
        side={BACKGROUND_TOOL: [background_call()]},
        gates={BACKGROUND_TOOL: [reading]},
        voice_holds={0: asyncio.Event()},
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, greeted)
    await asyncio.wait_for(s.reasoning.sided(BACKGROUND_TOOL, 1), HANG_GUARD_S)
    await pull_past(s.source, barged)
    reading.set()
    await s.lines.until("turn.spoken turn_id=turn-3")
    await s.close(stop, running)

    assert len(s.reasoning.side_prompts[BACKGROUND_TOOL]) == 1
    cut, intro = s.voice()
    assert cut.system == intro.system == INTRO_PROMPT
    assert f"the learner said: {GREETING_REPLY} {LATER_WORDS}" in intro.user_text
    assert s.speaker.utterances[-1] == intro_said("policy")
    assert len(s.lines.starting("lead.intro")) == 2
    assert s.loop._phase == "probing"


async def test_answers_before_the_map_join_one_introduction(lead: MakeLead) -> None:
    released = asyncio.Event()
    first = asyncio.Event()
    second = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [first, EndOfTurn(text=GREETING_REPLY), second, SpeechStarted()]
        + [EndOfTurn(text=LATER_WORDS), stop],
        side={MAP_CORE_TOOL: [core_call()]},
        gates={MAP_CORE_TOOL: [released]},
        replies=[intro_reply("policy")],
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, first)
    await s.lines.until("lead.map_wait turn_id=turn-2")
    await pull_past(s.source, second)
    await s.lines.until("lead.map_wait turn_id=turn-3")
    early = s.voice()
    released.set()
    await s.lines.until("turn.spoken turn_id=turn-3")
    await s.close(stop, running)

    assert early == []
    assert [prompt.system for prompt in s.reasoning.voiced] == [
        HELLO_PROMPT,
        GREETING_PROMPT,
        HOLD_PROMPT,
        HOLD_PROMPT,
    ]
    (intro,) = s.voice()
    assert f"the learner said: {GREETING_REPLY} {LATER_WORDS}" in intro.user_text
    assert s.speaker.utterances[-1] == [HELD, INTRO_CLAUSE, *clauses(asked_text("policy"))]
    assert s.lines.lines.count("lead.hold") == 1
    assert s.loop._phase == "probing"


async def test_the_map_landing_while_idle_says_nothing_more(lead: MakeLead) -> None:
    released = asyncio.Event()
    spoke = asyncio.Event()
    answers, stop = asyncio.Event(), asyncio.Event()
    s = lead(
        [answers, EndOfTurn(text=GREETING_REPLY), spoke, SpeechStarted(), stop],
        side={MAP_CORE_TOOL: [core_call()]},
        gates={MAP_CORE_TOOL: [released]},
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, answers)
    await s.lines.until("lead.map_wait turn_id=turn-2")
    await heard(s, HELD)
    holding = turn_task("turn-2")
    await pull_past(s.source, spoke)
    await asyncio.wait_for(asyncio.wait([holding]), HANG_GUARD_S)
    released.set()
    await s.lines.until("map.result")
    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)
    await s.close(stop, running)

    assert s.said() == [OPENED, HELD]
    assert s.loop._phase == "opening"
    assert s.voice() == []
    assert s.loop._dispatched == 2
    history = s.loop._transcript.history(before="none")
    assert [message.content for message in history if message.role == "user"] == [
        GREETING_TEXT,
        GREETING_REPLY,
    ]


async def test_the_map_landing_mid_hold_introduces_after_it(lead: MakeLead) -> None:
    released = asyncio.Event()
    hold_gate = asyncio.Event()
    greeted = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), stop],
        side={MAP_CORE_TOOL: [core_call()]},
        gates={MAP_CORE_TOOL: [released]},
        voiced_gates={HOLD_PROMPT: [hold_gate]},
        replies=[intro_reply("policy")],
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, greeted)
    await s.lines.until("lead.hold")
    released.set()
    await s.lines.until("map.result")
    early = s.voice()
    hold_gate.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert early == []
    (intro,) = s.voice()
    assert intro.system == INTRO_PROMPT
    assert s.said() == [
        OPENED,
        " ".join([HELD, INTRO_CLAUSE, *clauses(asked_text("policy"))]),
    ]


async def test_lead_texts_stay_off_the_page_and_out_of_history(lead: MakeLead) -> None:
    released = asyncio.Event()
    asked = asyncio.Event()
    greeted = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), asked, EndOfTurn(text=HOLD_WORDS), stop],
        side={MAP_CORE_TOOL: [core_call()]},
        gates={MAP_CORE_TOOL: [released]},
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, greeted)
    await s.lines.until("lead.map_wait turn_id=turn-2")
    released.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await turn_after(s.source, asked, "turn-3")
    await s.close(stop, running)

    assert [payload["text"] for payload in sent(s.log, "transcript")] == [
        GREETING_REPLY,
        HOLD_WORDS,
    ]
    for prompt in [*s.voice(), *s.reasoning.voiced]:
        assert not [text for text in LEADS if text in prompt.user_text]
    recent = [
        prompt.user_text
        for prompt in [*s.voice(), *s.reasoning.voiced]
        if f"Learner: {GREETING_REPLY}" in prompt.user_text
    ]
    assert recent and all(f"Tutor: {OPENED}" in text for text in recent)


async def test_the_page_hears_the_wait(lead: MakeLead) -> None:
    released = asyncio.Event()
    g = await greeted(lead, gates={MAP_CORE_TOOL: [released]})
    s = g.s
    await asyncio.wait_for(s.page.state_where(waits_on("map")), HANG_GUARD_S)
    assert not [payload for payload in sent(s.log, "lesson.state") if payload["wait"] == "start"]
    await g.answer()
    released.set()
    await asyncio.wait_for(s.page.state_where(waits_on("start")), HANG_GUARD_S)
    await g.close()

    waits = [payload["wait"] for payload in sent(s.log, "lesson.state")]
    assert waits[0] == "map"
    assert waits.index("start") > waits.index("map")


async def test_each_page_wait_is_logged(lead: MakeLead) -> None:
    released = asyncio.Event()
    g = await greeted(
        lead,
        side={ROUTE_TOOL: [route_reply()]},
        gates={MAP_CORE_TOOL: [released], ROUTE_TOOL: [asyncio.Event()]},
    )
    s = g.s
    await s.lines.until("lead.wait kind=map")
    assert not s.lines.starting("lead.wait kind=start")
    await g.answer()
    released.set()
    await s.lines.until("lead.wait kind=start")
    await g.close()

    assert s.lines.starting("lead.wait kind=") == ["lead.wait kind=map", "lead.wait kind=start"]


async def test_a_fresh_map_is_checked_and_kept(lead: MakeLead, tmp_path: Path) -> None:
    async def run_check(
        name: str, review: list[TurnChunk] | None, line: str, body: str | None = None
    ) -> tuple[Lead, asyncio.Event, asyncio.Task[None]]:
        side: dict[str, Sequence[list[TurnChunk] | BaseException]] = {
            REST_FORMAT: [rest_call(body)]
        }
        if review is not None:
            side[REVIEW_FORMAT] = [review]
        g = await answered(lead, side=side, state_dir=tmp_path / name)
        await asyncio.wait_for(g.s.reasoning.sided(REVIEW_FORMAT, 1), HANG_GUARD_S)
        if line:
            await g.s.lines.until(line)
        return g.s, g.stop, g.running

    passing, stop, running = await run_check("pass", review_call(), "map.checked")
    await passing.close(stop, running)
    assert len(passing.reasoning.side_prompts[REVIEW_FORMAT]) == 1
    verdict = json.loads((passing.kept() / "verdict.json").read_text())
    assert verdict["passed"] is True and verdict["faults"] == []
    assert (passing.kept() / "map.json").exists()
    assert passing.loop._map == small()
    assert re.fullmatch(
        r"map\.checked passed=True faults=0 ms=\d+", passing.lines.starting("map.checked")[0]
    )

    failing, stop, running = await run_check("wrong", review_call("wrong_point"), "map.checked")
    await failing.close(stop, running)
    verdict = json.loads((failing.kept() / "verdict.json").read_text())
    assert verdict["passed"] is False
    assert verdict["faults"] == [wrong_fault().model_dump()]
    assert (failing.kept() / "map.json").exists()
    assert failing.loop._map == small()
    assert failing.loop._view == map_view(small())

    grouped = rest().model_dump(by_alias=True)
    grouped["ideas"][0]["recall"][0]["text"] = "What does the group of cases share?"
    flagged, stop, running = await run_check(
        "stand-in", review_call(), "map.checked", json.dumps(grouped)
    )
    await flagged.close(stop, running)
    verdict = json.loads((flagged.kept() / "verdict.json").read_text())
    assert verdict["passed"] is False
    assert [fault["category"] for fault in verdict["faults"]] == ["unclear"]
    assert '"the group of cases"' in verdict["faults"][0]["what"]
    assert flagged.lines.starting("map.checked")[0].startswith("map.checked passed=False faults=1")

    broken, stop, running = await run_check(
        "broken", [TurnChunk(kind="spoken", text="{")], "map.check_failed"
    )
    await broken.close(stop, running)
    assert broken.lines.starting("map.check_failed") == [
        "map.check_failed reason=json fault='the reply is not valid JSON'"
    ]
    assert not broken.kept().exists()
    assert broken.loop._map == small()

    held, stop, running = await run_check("held", None, "")
    await held.close(stop, running)
    assert not held.kept().exists()
    assert held.lines.starting("map.checked") == []


async def test_a_refused_core_is_retried_until_valid(lead: MakeLead) -> None:
    g = await answered(
        lead, side={MAP_CORE_TOOL: [*(core_call(body) for body in REFUSED_CORES), core_call()]}
    )
    s = g.s
    await s.lines.until("map.result")
    await g.close()

    faults = [await core_fault(body) for body in REFUSED_CORES]
    assert len(set(faults)) == 3
    prompts = s.reasoning.side_prompts[MAP_CORE_TOOL]
    assert len(prompts) == 4
    assert "rejected" not in prompts[0].user_text
    for prompt, fault in zip(prompts[1:], faults, strict=True):
        assert prompt.user_text.endswith(
            f"Your previous call was rejected: {fault}. "
            "Call write_map_core again with the whole core."
        )
    assert all(f"{GREETING_LINE}{NEW_TO_IT}" in prompt.user_text for prompt in prompts)
    assert s.lines.starting("map.attempt_failed") == [
        f"map.attempt_failed call=core attempt={n} reason=refused fault={fault!r}"
        for n, fault in enumerate(faults, start=1)
    ]
    assert s.pace.waits == []
    (result,) = s.lines.starting("map.result")
    assert re.fullmatch(r"map\.result source=fresh ms=\d+ attempts=4", result)
    assert s.said()[0] == OPENED
    assert s.lines.lines.count("map.started") == 1


async def test_a_raised_core_backs_off(lead: MakeLead, tmp_path: Path) -> None:
    g = await answered(
        lead, side={MAP_CORE_TOOL: [UPSTREAM, RateLimited("slow down"), UPSTREAM, core_call()]}
    )
    s = g.s
    await s.lines.until("map.result")
    await g.close()

    assert s.pace.waits == [2.0, 4.0, 8.0]
    assert s.lines.starting("map.attempt_failed") == [
        "map.attempt_failed call=core attempt=1 reason=call fault='the call failed: APIError'",
        "map.attempt_failed call=core attempt=2 reason=RateLimited",
        "map.attempt_failed call=core attempt=3 reason=call fault='the call failed: APIError'",
    ]
    assert all("rejected" not in p.user_text for p in s.reasoning.side_prompts[MAP_CORE_TOOL])

    again = await answered(
        lead,
        side={
            MAP_CORE_TOOL: [UPSTREAM, UPSTREAM, core_call(REFUSED_CORES[0]), UPSTREAM, core_call()]
        },
        state_dir=tmp_path / "mixed",
    )
    mixed = again.s
    await mixed.lines.until("map.result")
    await again.close()

    assert mixed.pace.waits == [2.0, 4.0, 2.0]
    fault = await core_fault(REFUSED_CORES[0])
    line = f"Your previous call was rejected: {fault}."
    prompts = mixed.reasoning.side_prompts[MAP_CORE_TOOL]
    assert [line in prompt.user_text for prompt in prompts] == [False, False, False, True, True]


async def test_the_backoff_caps_at_a_minute(lead: MakeLead) -> None:
    g = await answered(lead, side={MAP_CORE_TOOL: [*([UPSTREAM] * 7), core_call()]})
    await g.s.lines.until("map.result")
    await g.close()

    assert g.s.pace.waits == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]


async def test_no_prompt_but_the_check_carries_a_transfer_question(lead: MakeLead) -> None:
    g = await greeted(
        lead,
        GREETING_REPLY,
        side={
            REST_FORMAT: [rest_call()],
            REVIEW_FORMAT: [review_call()],
            BACKGROUND_TOOL: [background_call(), background_call()],
        },
    )
    s = g.s
    await turn_after(s.source, g.answers, "turn-2")
    await s.lines.until("map.checked")
    await s.lines.until("probe.placed")
    await g.close()

    assert s.said()[-1] == " ".join([HELD, *intro_said("policy")])
    (review,) = s.reasoning.side_prompts[REVIEW_FORMAT]
    assert all(text in review.user_text for text in TRANSFER_TEXTS)
    assert len(s.reasoning.side_prompts[BACKGROUND_TOOL]) == 2


async def test_the_rest_starts_when_the_core_lands(lead: MakeLead) -> None:
    released = asyncio.Event()
    g = await answered(
        lead,
        side={REST_FORMAT: [rest_call()]},
        gates={MAP_CORE_TOOL: [released], REST_FORMAT: [asyncio.Event()]},
    )
    s = g.s
    released.set()
    await s.lines.until("map.result source=fresh")
    assert s.loop._core == core()
    assert s.loop._view is None
    await asyncio.wait_for(s.reasoning.sided(REST_FORMAT, 1), HANG_GUARD_S)
    await g.close()

    (prompt,) = s.reasoning.side_prompts[REST_FORMAT]
    assert core().model_dump_json(by_alias=True) in prompt.user_text
    assert GREETING_LINE not in prompt.user_text
    assert s.said()[0] == OPENED
    assert s.loop._view is None


async def test_the_check_and_cache_wait_for_the_join(lead: MakeLead) -> None:
    joined = asyncio.Event()
    g = await answered(
        lead,
        side={REST_FORMAT: [rest_call()], REVIEW_FORMAT: [review_call()]},
        gates={REST_FORMAT: [joined]},
    )
    s = g.s
    await asyncio.wait_for(s.reasoning.sided(REST_FORMAT, 1), HANG_GUARD_S)
    await s.lines.until("turn.spoken turn_id=turn-2")
    assert s.reasoning.side_prompts[REVIEW_FORMAT] == []
    assert not s.kept().exists()
    joined.set()
    await s.lines.until("map.checked")
    await g.close()

    (rested,) = s.lines.starting("map.rest")
    assert re.fullmatch(r"map\.rest ms=\d+ attempts=1", rested)
    assert s.loop._view == map_view(small())
    (review,) = s.reasoning.side_prompts[REVIEW_FORMAT]
    assert rest_text(small()) in review.user_text
    assert json.loads((s.kept() / "verdict.json").read_text())["passed"] is True


async def test_a_failed_core_logs_its_fault(lead: MakeLead) -> None:
    g = await answered(lead, side={MAP_CORE_TOOL: [core_call(REFUSED_CORES[0]), [], core_call()]})
    s = g.s
    await s.lines.until("map.result")
    await g.close()

    refused = await core_fault(REFUSED_CORES[0])
    assert s.lines.starting("map.attempt_failed") == [
        f"map.attempt_failed call=core attempt=1 reason=refused fault={refused!r}",
        (
            "map.attempt_failed call=core attempt=2 reason=no_tool_call "
            "fault='the reply holds no call to write_map_core'"
        ),
    ]


async def test_a_timed_out_core_warns_with_its_fault(
    lead: MakeLead, caplog: pytest.LogCaptureFixture
) -> None:
    g = await answered(
        lead,
        unmapped=True,
        gates={MAP_CORE_TOOL: [asyncio.Event()]},
        pace=HeldPace(),
        map_timeout_s=1e-6,
    )
    await g.s.lines.until("map.attempt_failed")
    await g.close()

    (record,) = [r for r in caplog.records if r.getMessage().startswith("map.attempt_failed")]
    assert record.levelno == logging.WARNING
    assert record.getMessage() == (
        "map.attempt_failed call=core attempt=1 reason=timeout fault='timed out after 1e-06 s'"
    )


async def test_a_raised_exception_logs_its_type_and_never_its_message(
    lead: MakeLead, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    g = await answered(
        lead, side={MAP_CORE_TOOL: [RateLimited("words a provider wrote"), core_call()]}
    )
    s = g.s
    await s.lines.until("map.result")
    await g.close()

    assert s.lines.starting("map.attempt_failed") == [
        "map.attempt_failed call=core attempt=1 reason=RateLimited"
    ]
    assert "words a provider wrote" not in caplog.text


async def test_a_long_fault_is_capped_on_one_line_and_whole_in_the_reask(lead: MakeLead) -> None:
    body = core().model_dump(by_alias=True)
    body["details"] = [f"forged {n}\nmap.result source=forged {'x' * 20}" for n in range(12)]
    refused = json.dumps(body)
    fault = await core_fault(refused)
    assert len(fault) > 300
    assert "\n" in fault[:300]
    g = await answered(lead, side={MAP_CORE_TOOL: [core_call(refused), core_call()]})
    s = g.s
    await s.lines.until("map.result")
    await g.close()

    (line,) = s.lines.starting("map.attempt_failed")
    assert before_fault([line]) == ["map.attempt_failed call=core attempt=1 reason=refused"]
    assert logged_fault(line) == fault[:300]
    assert "\n" not in line
    assert s.reasoning.side_prompts[MAP_CORE_TOOL][1].user_text.endswith(
        f"Your previous call was rejected: {fault}. Call write_map_core again with the whole core."
    )


@pytest.mark.parametrize(
    ("review", "line"),
    [
        (
            [TurnChunk(kind="spoken", text="{")],
            "map.check_failed reason=json fault='the reply is not valid JSON'",
        ),
        (UPSTREAM, "map.check_failed reason=call fault='the call failed: APIError'"),
        (
            [TurnChunk(kind="spoken", text="{}")],
            (
                "map.check_failed reason=refused "
                "fault='the review does not fit write_review: faults: Field required'"
            ),
        ),
    ],
    ids=["json", "call", "refused"],
)
async def test_a_failed_map_check_logs_its_fault(
    lead: MakeLead, review: list[TurnChunk] | BaseException, line: str
) -> None:
    g = await answered(lead, side={REST_FORMAT: [rest_call()], REVIEW_FORMAT: [review]})
    s = g.s
    await s.lines.until("map.check_failed")
    await g.close()

    assert s.lines.starting("map.check_failed") == [line]


async def test_a_long_map_check_fault_is_capped(lead: MakeLead) -> None:
    review = [TurnChunk(kind="spoken", text=json.dumps({"faults": [{}] * 60}))]
    g = await answered(lead, side={REST_FORMAT: [rest_call()], REVIEW_FORMAT: [review]})
    s = g.s
    await s.lines.until("map.check_failed")
    await g.close()

    (line,) = s.lines.starting("map.check_failed")
    assert before_fault([line]) == ["map.check_failed reason=refused"]
    assert len(logged_fault(line)) == 300


async def test_a_failed_map_attempt_never_logs_the_subject(
    lead: MakeLead, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    subject = "the tax law of the quince orchards of Zephyrine"
    g = await answered(
        lead,
        side={
            MAP_CORE_TOOL: [core_call(REFUSED_CORES[0]), core_call()],
            REST_FORMAT: [rest_call(REFUSED_RESTS[0]), rest_call()],
            REVIEW_FORMAT: [[TurnChunk(kind="spoken", text="{")]],
        },
        subject=subject,
    )
    s = g.s
    await s.lines.until("map.check_failed")
    await g.close()

    assert subject in s.reasoning.side_prompts[MAP_CORE_TOOL][1].user_text
    assert subject in s.reasoning.side_prompts[REST_FORMAT][1].user_text
    assert len(s.lines.starting("map.attempt_failed")) == 2
    assert subject not in caplog.text


def core_with_detail(phrase: str) -> str:
    body = core().model_dump(by_alias=True)
    body["details"].append(phrase)
    return json.dumps(body)


def core_with_group(phrase: str) -> str:
    body = core().model_dump(by_alias=True)
    body["example"] += f" Some {phrase} sell tarts."
    return json.dumps(body)


@pytest.mark.parametrize(
    ("refused", "phrase"),
    [(core_with_detail, "quince orchards of Zephyrine"), (core_with_group, "bakers like Rover")],
    ids=["detail", "grouped"],
)
async def test_a_core_refused_on_the_subject_logs_a_mark_and_reasks_it_whole(
    lead: MakeLead,
    caplog: pytest.LogCaptureFixture,
    refused: Callable[[str], str],
    phrase: str,
) -> None:
    caplog.set_level(logging.INFO)
    body = refused(phrase)
    fault = await core_fault(body)
    assert phrase in fault
    g = await answered(
        lead,
        side={MAP_CORE_TOOL: [core_call(body), core_call()]},
        subject=f"the tax law of {phrase}",
    )
    s = g.s
    await s.lines.until("map.result")
    await g.close()

    (line,) = s.lines.starting("map.attempt_failed")
    assert logged_fault(line) == fault.replace(phrase, "<learner>")[:300]
    assert phrase not in caplog.text
    assert s.reasoning.side_prompts[MAP_CORE_TOOL][1].user_text.endswith(
        f"Your previous call was rejected: {fault}. Call write_map_core again with the whole core."
    )


async def test_a_failed_call_logs_no_run_of_the_subject(lead: MakeLead) -> None:
    g = await answered(
        lead, side={MAP_CORE_TOOL: [UPSTREAM, core_call()]}, subject="why the call failed"
    )
    s = g.s
    await s.lines.until("map.result")
    await g.close()

    assert s.lines.starting("map.attempt_failed") == [
        "map.attempt_failed call=core attempt=1 reason=call fault='<learner>: APIError'"
    ]


async def test_a_failed_map_check_logs_no_run_of_the_subject(lead: MakeLead) -> None:
    g = await answered(
        lead,
        side={
            REST_FORMAT: [rest_call()],
            REVIEW_FORMAT: [[TurnChunk(kind="spoken", text="{}")]],
        },
        subject="why the review does not fit",
    )
    s = g.s
    await s.lines.until("map.check_failed")
    await g.close()

    assert s.lines.starting("map.check_failed") == [
        "map.check_failed reason=refused fault='<learner> write_review: faults: Field required'"
    ]


SAID_LINE = "my cousin Zephyrine bakes quince tarts for a living"


@pytest.mark.parametrize(
    ("fault", "learner", "logged"),
    [
        ("holds 9: 'cousin Zephyrine bakes'.", [SAID_LINE], "holds 9: '<learner>'."),
        ("holds 9: 'quince tarts'.", [SAID_LINE], "holds 9: 'quince tarts'."),
        ("'my cousin Zephyrine' or 'for a living'.", [SAID_LINE], "'<learner>' or '<learner>'."),
        ("holds 'cousin Zephyrine bakes quince tarts'.", [SAID_LINE], "holds '<learner>'."),
        ("COUSIN, zephyrine - Bakes!", [SAID_LINE], "<learner>!"),
        ("my cousin zephyrine", ["Well, my... cousin; Zephyrine!"], "<learner>"),
        ("quince-tart bakers", ["quince tart bakers"], "<learner>"),
        ("don\u2019t know why", ["don't know why"], "<learner>"),
        ("3.5 million", ["about 3.5 million people"], "3.5 million"),
        ("my cousin Zephyrine", ["my cousin", "Zephyrine bakes"], "my cousin Zephyrine"),
        ("one two three four", ["one two three", "two three four"], "<learner>"),
        ("a show line holds 77.", [SAID_LINE], "a show line holds 77."),
        ("my cousin Zephyrine", [], "my cousin Zephyrine"),
    ],
    ids=[
        "three words",
        "two words stay",
        "two runs",
        "long run",
        "case and punctuation in the fault",
        "punctuation in the line",
        "a hyphen parts words",
        "a curly apostrophe",
        "a written number is one word",
        "lines do not join",
        "overlapping runs",
        "nothing shared",
        "no learner texts",
    ],
)
def test_a_logged_fault_drops_the_runs_the_learner_said(
    fault: str, learner: list[str], logged: str
) -> None:
    assert _logged_fault(fault, learner) == logged


def test_a_logged_fault_finds_a_run_before_the_cap_cuts_it() -> None:
    before = "x" * 280 + " "
    fault = f"{before}cousin Zephyrine bakes quince tarts and more after it"
    assert "Zephyrin" in fault[:300]

    assert _logged_fault(fault, [SAID_LINE]) == f"{before}<learner> and more after it"[:300]


def test_a_logged_fault_is_capped_with_no_learner_texts() -> None:
    assert _logged_fault("x" * 400, []) == "x" * 300


async def test_a_refused_rest_is_retried_while_the_probe_runs(lead: MakeLead) -> None:
    third = asyncio.Event()
    g = await greeted(
        lead,
        GREETING_REPLY,
        side={REST_FORMAT: [*(rest_call(body) for body in REFUSED_RESTS), rest_call()]},
        gates={REST_FORMAT: [None, None, third]},
    )
    s = g.s
    await turn_after(s.source, g.answers, "turn-2")
    await asyncio.wait_for(s.reasoning.sided(REST_FORMAT, 3), HANG_GUARD_S)
    assert before_fault(s.lines.starting("map.attempt_failed")) == [
        "map.attempt_failed call=rest attempt=1 reason=refused",
        "map.attempt_failed call=rest attempt=2 reason=refused",
    ]
    for line in s.lines.starting("map.attempt_failed"):
        assert logged_fault(line).startswith("map: error: the rest does not fit write_map_rest: ")
    assert s.loop._phase == "probing"
    assert s.speaker.utterances[1] == [HELD, *intro_said("policy")]
    assert s.loop._core == core()
    assert s.loop._view is None
    third.set()
    await s.lines.until("map.rest")
    await g.close()

    fault = await rest_fault(REFUSED_RESTS[1])
    prompts = s.reasoning.side_prompts[REST_FORMAT]
    assert prompts[2].user_text.endswith(
        f"Your previous reply was rejected: {fault}. Write the whole rest again."
    )
    assert s.loop._core == core()
    assert s.loop._view == map_view(small())


@pytest.mark.parametrize(
    "deltas",
    [
        pytest.param(["disp", "utes", ":", "\nYou are right. ", "It is clipped."], id="disputes"),
        pytest.param(["Other", " \n", "You are right. ", "It is clipped."], id="other"),
        pytest.param(["You are right. ", "It is clipped."], id="none"),
    ],
)
async def test_the_lead_label_is_never_spoken(
    lead: MakeLead, tmp_path: Path, deltas: list[str]
) -> None:
    s = await settled_reply(lead, tmp_path, deltas)

    assert s.speaker.utterances[5] == ["You are right.", "It is clipped."]


VIEW = map_view(small())
CATCH_UPS = {scene.title: scene for scene in (catch_up_scene(VIEW, i.id) for i in VIEW.ideas)}
FIRST_ANSWER = "subtract the seven from the five"
SECOND_ANSWER = "you take the expected value away"
FOLLOW_UP = "What do you take away from the return?"
REACTION_CLAUSES = ["Advantage weighs a return against the usual.", "That tells me where to start."]


def asked_text(idea: str) -> str:
    return VIEW.idea(idea).explain.text


def clauses(text: str) -> list[str]:
    found, rest = split_clauses(text, 40)
    return [*found, rest.strip()] if rest.strip() else found


def probe_reply(label: str, question: str = "") -> list[str]:
    reaction = [
        "Advantage weighs a return ",
        "against the usual. ",
        "That tells me where to start.",
    ]
    return [f"{label}\n", *reaction, *([f" {question}"] if question else [])]


def intro_reply(idea: str) -> list[str]:
    return [f"{INTRO_CLAUSE} ", asked_text(idea)]


def intro_said(idea: str) -> list[str]:
    return [*clauses("".join(LEAD_DELTAS)), *clauses(asked_text(idea))]


def reply_clauses(question: str = "") -> list[str]:
    return [*REACTION_CLAUSES, *clauses(question)]


def score_call(*marks: str) -> list[TurnChunk]:
    text = json.dumps({"marks": list(marks)})
    return [TurnChunk(kind="tool_call", text=text, tool_call_id="call-score", tool_name=SCORE_TOOL)]


def scored_items(s: Lead) -> list[dict[str, object]]:
    return [json.loads(prompt.user_text) for prompt in s.reasoning.side_prompts[SCORE_TOOL]]


def told(text: str) -> list[InputEvent]:
    return [EndOfTurn(text=text)]


def quick(text: str) -> list[InputEvent]:
    return [SpeechStarted(), EndOfTurn(text=text)]


class HeldOnSpeaker(FakeSpeaker):
    def __init__(self, log: list[tuple[str, object]], text: str, nth: int = 1) -> None:
        super().__init__(log)
        self._text = text
        self._left = nth
        self.release = asyncio.Event()

    async def speak(
        self, chunks: AsyncIterator[Chunk], on_play: OnPlay, on_spoken: OnSpoken
    ) -> None:
        async def held(chunk: Chunk, lead_ms: int, audio_ms: int) -> None:
            await on_spoken(chunk, lead_ms, audio_ms)
            if chunk.text == self._text:
                self._left -= 1
            if chunk.text == self._text and self._left == 0:
                self.held.set()
                await self.release.wait()

        await super().speak(chunks, on_play, held)


class Probing(typing.NamedTuple):
    s: Lead
    gates: list[asyncio.Event]
    stop: asyncio.Event
    running: asyncio.Task[None]
    reading: asyncio.Event | None = None
    last: asyncio.Event | None = None

    async def turn(self, n: int) -> None:
        if n > 0 or self.reading is None:
            await turn_after(self.s.source, self.gates[n], f"turn-{n + 2}")
            return
        await pull_past(self.s.source, self.gates[0])
        await asyncio.wait_for(self.s.reasoning.sided(BACKGROUND_TOOL, 1), HANG_GUARD_S)
        (read,) = [task for task in self.s.loop._background if task.get_name() == "lead-background"]
        await asyncio.wait_for(read, HANG_GUARD_S)
        self.reading.set()
        await asyncio.wait_for(asyncio.wait([turn_task("turn-2")]), HANG_GUARD_S)

    async def close(self) -> None:
        await self.s.close(self.stop, self.running)


async def probing(
    lead: MakeLead,
    state_dir: Path,
    *turns: list[InputEvent],
    built: bool = False,
    reaches: str | None = "advantage",
    example: str | None = None,
    rest_gate: asyncio.Event | None = None,
    goal: str = READ_GOAL,
    **update: object,
) -> Probing:
    if rest_gate is None:
        await keep_small(state_dir, example)
    else:
        side = typing.cast(dict[str, object], update.get("side") or {})
        gated = typing.cast(dict[str, object], update.get("gates") or {})
        update["side"] = {**side, MAP_CORE_TOOL: [core_call()], REST_FORMAT: [rest_call()]}
        update["gates"] = {**gated, REST_FORMAT: [rest_gate]}
    events = [told(GREETING_REPLY), *turns]
    gates = [asyncio.Event() for _ in events]
    stop = asyncio.Event()
    script = [item for gate, each in zip(gates, events) for item in (gate, *each)]
    reading = asyncio.Event() if built else None
    if reading is not None:
        side = typing.cast(dict[str, object], update.get("side") or {})
        # a fresh core is read twice: with no chain at the answer, with the chain at its landing
        reads = 1 if rest_gate is None else 2
        update["side"] = {**side, BACKGROUND_TOOL: [background_call(reaches, goal)] * reads}
        update["voice_holds"] = {0: reading}
    s = lead([*script, stop], state_dir=state_dir, **update)
    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    return Probing(s, gates, stop, running, reading)


async def test_the_first_question_is_the_map_start(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path)
    voice_gate = asyncio.Event()
    greeted = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), stop],
        side={BACKGROUND_TOOL: [background_call()]},
        voice_gate=voice_gate,
        holds_at=1,
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, greeted)
    turn = turn_task("turn-2")
    await asyncio.wait_for(s.reasoning.sided(BACKGROUND_TOOL, 1), HANG_GUARD_S)
    (reading,) = [task for task in s.loop._background if task.get_name() == "lead-background"]
    await asyncio.wait_for(reading, HANG_GUARD_S)
    voice_gate.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    await s.close(stop, running)

    assert s.speaker.utterances[1] == intro_said("policy")
    assert "probe.placed idea=advantage" in s.lines.lines
    assert "probe.asked idea=policy kind=explain n=1" in s.lines.lines
    assert s.lines.starting("probe.chain") == [
        "probe.chain ideas=policy,returns,advantage,clip,ppo built=true"
    ]


async def test_the_introduction_does_not_wait_for_the_reading(
    lead: MakeLead, tmp_path: Path
) -> None:
    never = asyncio.Event()
    p = await probing(
        lead,
        tmp_path,
        side={BACKGROUND_TOOL: [background_call()]},
        gates={BACKGROUND_TOOL: [never]},
    )
    await turn_after(p.s.source, p.gates[0], "turn-2")
    (reader,) = [task for task in p.s.loop._background if task.get_name() == "lead-background"]
    pending = not reader.done()
    await p.close()

    s = p.s
    assert pending
    assert len(s.reasoning.side_prompts[BACKGROUND_TOOL]) == 1
    assert s.loop._reading is None
    (intro,) = s.voice()
    assert intro.system == INTRO_PROMPT
    assert f"The first question: {asked_text('policy')}" in intro.user_text.splitlines()
    assert s.speaker.utterances[1] == intro_said("policy")
    assert "probe.asked idea=policy kind=explain n=1" in s.lines.lines
    assert s.lines.starting("probe.placed") == []


async def test_the_route_waits_for_the_reading(lead: MakeLead, tmp_path: Path) -> None:
    reading = asyncio.Event()
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        told(SECOND_ANSWER),
        side={BACKGROUND_TOOL: [background_call()], ROUTE_TOOL: [route_reply()] * 2},
        gates={BACKGROUND_TOOL: [reading], ROUTE_TOOL: [asyncio.Event()] * 2},
        replies=[LEAD_DELTAS, probe_reply("answered_right"), probe_reply("answered_wrong")],
    )
    for n in range(3):
        await p.turn(n)
    await p.s.lines.until("commit.started start=returns why=label")
    unread = list(p.s.reasoning.side_prompts[ROUTE_TOOL])
    reading.set()
    await asyncio.wait_for(p.s.reasoning.sided(ROUTE_TOOL, 2), HANG_GUARD_S)
    await p.close()

    s = p.s
    assert unread == []
    assert s.lines.starting("commit.started") == [
        "commit.started start=returns why=label",
        "commit.started start=policy why=down",
    ]
    for prompt in s.reasoning.side_prompts[ROUTE_TOOL]:
        assert "Learner's goal: train a walking robot" in prompt.user_text.splitlines()


async def test_a_barge_in_never_cancels_the_reading(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path)
    greeted = asyncio.Event()
    barged = asyncio.Event()
    reading = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), barged, SpeechStarted(), stop],
        side={BACKGROUND_TOOL: [background_call()]},
        gates={BACKGROUND_TOOL: [reading]},
        voice_holds={0: asyncio.Event()},
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, greeted)
    await asyncio.wait_for(s.reasoning.sided(BACKGROUND_TOOL, 1), HANG_GUARD_S)
    (reader,) = [task for task in s.loop._background if task.get_name() == "lead-background"]
    intro = turn_task("turn-2")
    await pull_past(s.source, barged)
    await asyncio.wait_for(asyncio.wait([intro]), HANG_GUARD_S)
    barged_reader = reader.done()
    reading.set()
    await asyncio.wait_for(asyncio.wait([reader]), HANG_GUARD_S)
    await s.close(stop, running)

    assert intro.cancelled()
    assert not barged_reader
    assert not reader.cancelled()
    assert s.loop._reading is not None
    assert "probe.placed idea=advantage" in s.lines.lines


async def test_a_landed_reading_places_the_next_question(lead: MakeLead, tmp_path: Path) -> None:
    reading = asyncio.Event()
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        side={BACKGROUND_TOOL: [background_call("advantage")]},
        gates={BACKGROUND_TOOL: [reading]},
        replies=[intro_reply("policy"), probe_reply("answered_right")],
    )
    await turn_after(p.s.source, p.gates[0], "turn-2")
    unread = p.s.loop._reading is None and len(p.s.reasoning.side_prompts[BACKGROUND_TOOL]) == 1
    reading.set()
    await p.s.lines.until("probe.placed idea=advantage")
    await p.turn(1)
    await p.close()

    s = p.s
    assert unread
    intro, probe = s.voice()
    assert intro.system == INTRO_PROMPT
    assert f"The first question: {asked_text('policy')}" in intro.user_text.splitlines()
    assert "probe.asked idea=policy kind=explain n=1" in s.lines.lines
    assert probe.system == PROBE_PROMPT
    assert "probe.asked idea=advantage kind=explain n=2" in s.lines.lines
    assert s.speaker.utterances[2][-len(clauses(asked_text("advantage"))) :] == clauses(
        asked_text("advantage")
    )


@pytest.mark.parametrize("reaches", ["advantage", None])
async def test_the_first_question_is_the_map_start_whatever_the_reading(
    lead: MakeLead, tmp_path: Path, reaches: str | None
) -> None:
    p = await probing(lead, tmp_path, built=True, reaches=reaches)
    await p.turn(0)
    await p.close()

    (intro,) = [prompt for prompt in p.s.voice() if prompt.system == INTRO_PROMPT]
    assert f"The first question: {asked_text('policy')}" in intro.user_text.splitlines()
    assert "probe.asked idea=policy kind=explain n=1" in p.s.lines.lines
    assert f"probe.placed idea={reaches or 'none'}" in p.s.lines.lines


RETURNS_ASKED = "Do returns add up?"


async def test_the_probe_reply_carries_the_next_question(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("answered_right", RETURNS_ASKED)],
    )
    await p.turn(0)
    asks = len([prompt for prompt in p.s.reasoning.voiced if prompt.system == ASK_PROMPT])
    await p.turn(1)
    await p.close()

    s = p.s
    assert s.speaker.utterances[2] == reply_clauses(RETURNS_ASKED)
    assert asked_text("returns") not in " ".join(s.said())
    assert len([prompt for prompt in s.reasoning.voiced if prompt.system == ASK_PROMPT]) == asks
    assert s.lines.starting("question.asked turn_id=turn-3") == [
        "question.asked turn_id=turn-3 kind=probe key=returns:explain"
    ]
    assert "probe.asked idea=returns kind=explain n=2" in s.lines.lines
    assert s.loop._pending is not None and s.loop._pending.ask == Ask("returns", "explain")


PLAINER = "Picture the robot choosing a step: what is it choosing between?"


async def test_two_lost_answers_stop_the_probe(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(
        lead,
        tmp_path,
        told("I don't follow"),
        told("still lost, sorry"),
        replies=[LEAD_DELTAS, probe_reply("lost", PLAINER), probe_reply("lost")],
        side={ROUTE_TOOL: [route_reply()]},
        gates={ROUTE_TOOL: [asyncio.Event()]},
    )
    for n in range(3):
        await p.turn(n)
    s = p.s
    await asyncio.wait_for(s.reasoning.sided(ROUTE_TOOL, 1), HANG_GUARD_S)
    await p.close()

    first, second = [prompt for prompt in s.voice() if prompt.system == PROBE_PROMPT]
    assert LOST_ENDS_LINE not in first.user_text.splitlines()
    assert LOST_ENDS_LINE in second.user_text.splitlines()
    assert s.speaker.utterances[2] == reply_clauses(PLAINER)
    assert s.lines.starting("question.asked turn_id=turn-3") == [
        "question.asked turn_id=turn-3 kind=probe key=policy:explain"
    ]
    assert cards(s) == [("Question 1", asked_text("policy")), ("Question 1", PLAINER), CLOSED]
    (stopped,) = s.lines.starting("probe.stopped")
    assert stopped.startswith("probe.stopped reason=lost questions=1 s=")
    assert s.reasoning.side_prompts[SCORE_TOOL] == []
    assert "probe.start idea=policy" in s.lines.lines
    (route,) = routes_of(s, "policy")
    predict = VIEW.idea("policy").predict.text
    assert f"Prediction not yet asked on policy: {predict}" in route.user_text.splitlines()
    assert not s.lines.starting("question.asked turn_id=turn-4")
    assert predict not in " ".join(s.said())
    assert s.loop._phase == "waiting"
    assert s.loop._lesson.predicted == set()

    p = await probing(
        lead,
        tmp_path / "between",
        told("I don't follow"),
        told(FIRST_ANSWER),
        told("lost again"),
        replies=[
            LEAD_DELTAS,
            probe_reply("lost", PLAINER),
            probe_reply("answered_right", RETURNS_ASKED),
            probe_reply("lost"),
        ],
    )
    for n in range(4):
        await p.turn(n)
    await p.close()

    (stopped,) = p.s.lines.starting("probe.stopped")
    assert stopped.startswith("probe.stopped reason=lost questions=2 s=")
    assert LOST_ENDS_LINE in p.s.voice()[-1].user_text.splitlines()
    assert p.s.loop._pending is None


NOT_SURE = "I'm not sure, I'd only be guessing."


async def test_two_not_sure_probe_answers_start_teaching(lead: MakeLead, tmp_path: Path) -> None:
    order = ["policy", "returns", "advantage", "ratio", "baseline", "trust", "clip", "ppo"]
    weak = {"policy", "ratio"}
    route = [RouteEntry(idea=idea, depth="full" if idea in weak else "brief") for idea in order]
    early = lead_scene("policy", {1: "predict", 2: "check", 5: "explain_back"}, 5)
    scene = lead_scene("policy", {1: "check", 2: "predict", 5: "explain_back"}, 5)
    p = await probing(
        lead,
        tmp_path,
        told(NOT_SURE),
        told(NOT_SURE),
        replies=[LEAD_DELTAS, probe_reply("not_yet", RETURNS_ASKED), probe_reply("not_yet")],
        side={
            ROUTE_TOOL: [route_reply(route, early), route_reply(route, scene)],
            SCORE_TOOL: [MISSING] * 6,
        },
        scripts=[scene_script(scene)],
    )
    for n in range(3):
        await p.turn(n)
    s = p.s
    await s.lines.until("question.asked", 4)
    await p.close()

    first, second = [prompt for prompt in s.voice() if prompt.system == PROBE_PROMPT]
    ends = f"- not_yet, tell_me: {CHECK_ENDS}"
    assert ends not in first.user_text.splitlines()
    assert ends in second.user_text.splitlines()
    (stopped,) = s.lines.starting("probe.stopped")
    assert stopped.startswith("probe.stopped reason=lost questions=2 s=")
    assert stopped.endswith(" why=not_sure")
    assert "probe.start idea=policy" in s.lines.lines
    assert not s.lines.starting("question.asked turn_id=turn-4")
    predict = VIEW.idea("policy").predict.text
    *_, route_prompt = routes_of(s, "policy")
    assert f"Prediction not yet asked on policy: {predict}" in route_prompt.user_text.splitlines()
    assert s.lines.starting("commit.adopted start=policy")
    *_, opened = s.lines.starting("question.asked")
    assert opened.endswith(" kind=check key=policy:1")
    assert s.loop._lesson.predicted == set()


async def test_after_a_lost_stop_scene_one_opens_on_its_first_question(
    lead: MakeLead, tmp_path: Path
) -> None:
    order = ["policy", "returns", "advantage", "ratio", "baseline", "trust", "clip", "ppo"]
    route = [RouteEntry(idea=idea, depth="brief") for idea in order]
    scene = lead_scene("policy", {1: "check", 2: "predict", 3: "explain_back"}, 3)
    p = await probing(
        lead,
        tmp_path,
        told("I don't follow"),
        told("still lost, sorry"),
        replies=[LEAD_DELTAS, probe_reply("lost", PLAINER), probe_reply("lost")],
        side={ROUTE_TOOL: [route_reply(route, scene)]},
        scripts=[scene_script(scene)],
    )
    for n in range(3):
        await p.turn(n)
    s = p.s
    await s.lines.until("turn.spoken turn_id=turn-5")
    await p.close()

    assert "commit.adopted start=policy route_minutes=20.0 mode=worked" in s.lines.lines
    assert s.speaker.utterances[-1] == [ask_text("policy", 1)]
    assert "question.asked turn_id=turn-5 kind=check key=policy:1" in s.lines.lines
    assert s.loop._lesson.asking() == ("policy", 1)
    assert s.loop._lesson.predicted == set()


async def test_a_probe_answer_gets_a_reply_then_the_next_question(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("answered_right")],
        built=True,
    )
    await p.turn(0)
    await p.turn(1)
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    await p.close()

    s = p.s
    assert s.speaker.utterances[2] == reply_clauses(asked_text("advantage"))
    assert len(s.speaker.utterances) == 3
    assert [prompt.system for prompt in s.voice()] == [INTRO_PROMPT, PROBE_PROMPT]
    assert len(s.reasoning.side_prompts[SCORE_TOOL]) == 3
    assert "probe.label idea=policy label=answered_right fast=False" in s.lines.lines
    assert "probe.asked idea=advantage kind=explain n=2" in s.lines.lines
    assert s.loop._phase == "probing"


async def test_the_label_picks_the_asked_question(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        told(SECOND_ANSWER),
        replies=[
            LEAD_DELTAS,
            probe_reply("answered_wrong"),
            probe_reply("answered_right"),
        ],
        built=True,
    )
    for n in range(3):
        await p.turn(n)
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 6), HANG_GUARD_S)
    await p.close()

    assert "probe.asked idea=ratio kind=explain n=2" in p.s.lines.lines
    ratio = VIEW.idea("ratio").explain
    for item in scored_items(p.s)[3:]:
        assert item["question"] == ratio.text
        assert item["expects"] == ratio.expects
        assert item["answer"] == SECOND_ANSWER


async def test_a_partial_answer_takes_the_follow_up(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        told(SECOND_ANSWER),
        replies=[
            LEAD_DELTAS,
            probe_reply("answered_partly", FOLLOW_UP),
            probe_reply("answered_right"),
        ],
        built=True,
    )
    await p.turn(0)
    await p.turn(1)
    assert p.s.speaker.utterances[2] == reply_clauses(FOLLOW_UP)
    assert "probe.asked idea=policy kind=follow_up n=2" in p.s.lines.lines
    assert p.s.loop._probe is not None and p.s.loop._probe.questions == 2
    await p.turn(2)
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 6), HANG_GUARD_S)
    await p.close()

    for item in scored_items(p.s)[3:]:
        assert item["question"] == asked_text("policy")
        assert item["answer"] == f"First answer: {FIRST_ANSWER}\nFollow-up answer: {SECOND_ANSWER}"


async def test_unclear_holds_the_question(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        told(SECOND_ANSWER),
        replies=[
            LEAD_DELTAS,
            ["unclear\n", "Did you say the expected value?"],
            probe_reply("answered_right"),
        ],
        built=True,
    )
    await p.turn(0)
    await p.turn(1)
    assert p.s.speaker.utterances[2] == ["Did you say the expected value?"]
    assert p.s.loop._phase == "probing"
    assert p.s.loop._probe is not None and p.s.loop._probe.questions == 1
    await p.turn(2)
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    await p.close()

    items = scored_items(p.s)
    assert len(items) == 3
    assert all(item["answer"] == f"{FIRST_ANSWER}\nConfirmation: {SECOND_ANSWER}" for item in items)
    assert all(item["question"] == asked_text("policy") for item in items)


POLICY_REACTION = ["answered_right\n", "It maps states to actions."]
POLICY_FOLLOW_UP = "What does the agent do with those chances?"


async def test_code_speaks_the_next_map_question(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(lead, tmp_path, told(FIRST_ANSWER), replies=[LEAD_DELTAS, POLICY_REACTION])
    await p.turn(0)
    await p.turn(1)
    await p.close()

    s = p.s
    assert s.speaker.utterances[2] == [
        "It maps states to actions.",
        *clauses(asked_text("returns")),
    ]
    due = f"- answered_right: {asked_text('returns')}"
    assert [due in prompt.user_text.splitlines() for prompt in s.voice()] == [False, True]
    assert s.lines.starting("probe.asked") == [
        "probe.asked idea=policy kind=explain n=1",
        "probe.asked idea=returns kind=explain n=2",
    ]


async def test_a_follow_up_or_unclear_adds_nothing(lead: MakeLead, tmp_path: Path) -> None:
    partly = ["answered_partly\n", "Part of it is there. ", POLICY_FOLLOW_UP]
    p = await probing(lead, tmp_path, told(FIRST_ANSWER), replies=[LEAD_DELTAS, partly])
    await p.turn(0)
    await p.turn(1)
    await p.close()

    s = p.s
    assert FOLLOW_UP_LINE in s.voice()[1].user_text.splitlines()
    assert s.speaker.utterances[2] == ["Part of it is there.", *clauses(POLICY_FOLLOW_UP)]
    assert s.lines.starting("probe.asked") == [
        "probe.asked idea=policy kind=explain n=1",
        "probe.asked idea=policy kind=follow_up n=2",
    ]

    unclear = ["unclear\n", "Did you say policy?"]
    p = await probing(
        lead, tmp_path / "unclear", told(FIRST_ANSWER), replies=[LEAD_DELTAS, unclear]
    )
    await p.turn(0)
    pending = p.s.loop._pending
    await p.turn(1)
    await p.close()

    s = p.s
    assert s.speaker.utterances[2] == ["Did you say policy?"]
    assert s.lines.starting("probe.asked") == ["probe.asked idea=policy kind=explain n=1"]
    assert s.loop._pending == pending and s.loop._phase == "probing"


async def test_a_side_question_gets_the_pending_question_from_the_voice(
    lead: MakeLead, tmp_path: Path
) -> None:
    side = ["side_question\n", "It is a rule for acting."]
    p = await probing(lead, tmp_path, told("what is a state anyway"), replies=[LEAD_DELTAS, side])
    await p.turn(0)
    pending = p.s.loop._pending
    await p.turn(1)
    await p.close()

    s = p.s
    assert s.speaker.utterances[2] == ["It is a rule for acting.", *clauses(asked_text("policy"))]
    (asked,) = [prompt for prompt in s.reasoning.voiced if prompt.system == ASK_PROMPT][1:]
    assert ASK_KINDS["again"] in asked.user_text.splitlines()
    assert s.lines.starting("question.asked turn_id=turn-3") == [
        "question.asked turn_id=turn-3 kind=probe key=policy:explain"
    ]
    assert s.lines.starting("probe.asked") == ["probe.asked idea=policy kind=explain n=1"]
    assert s.loop._pending == pending and s.loop._phase == "probing"
    assert s.reasoning.side_prompts[SCORE_TOOL] == []

    partly = ["answered_partly\n", "Part of it is there. ", POLICY_FOLLOW_UP]
    p = await probing(
        lead,
        tmp_path / "follow-up",
        told(FIRST_ANSWER),
        told("what is a state anyway"),
        replies=[LEAD_DELTAS, partly, side],
    )
    await p.turn(0)
    await p.turn(1)
    pending = p.s.loop._pending
    await p.turn(2)
    await p.close()

    s = p.s
    assert "The pending question is a follow-up." in s.voice()[2].user_text.splitlines()
    assert pending is not None and pending.ask == Ask("policy", "follow_up")
    assert s.lines.starting("probe.reasks_as_tell_me") == [
        "probe.reasks_as_tell_me idea=policy n=2"
    ]
    assert "key=policy:follow_up" not in " ".join(s.lines.starting("question.asked turn_id=turn-4"))
    assert s.loop._pending != pending


M1_EXPLAIN = "Why does Maya start with such a low chance of illness before she is tested?"
M1_ANSWER = "Maybe it depends on how common the thing is to begin with?"
M1_FOLLOW_UP = "What does that low background mean for her chance right before the result arrives?"
LEFT_OUT = "How many adults her age out of every hundred have the condition?"


async def m1_probing(
    lead: MakeLead, state_dir: Path, *replies: list[str], asks: Sequence[str] = ()
) -> Lead:
    voiced = {ASK_PROMPT: [spoken_chunks([text]) for text in (M1_EXPLAIN, *asks)]}
    p = await probing(
        lead, state_dir, told(M1_ANSWER), replies=[LEAD_DELTAS, *replies], voiced=voiced
    )
    await p.turn(0)
    await p.turn(1)
    await p.close()
    return p.s


async def test_a_follow_up_that_puts_the_explain_question_again_is_cut(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await m1_probing(
        lead,
        tmp_path,
        ["answered_partly\n", M1_FOLLOW_UP],
        ["answered_partly\n", LEFT_OUT],
    )

    first, second = [prompt for prompt in s.voice() if prompt.system == PROBE_PROMPT]
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('put_again', ())])}"
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-3 kind=put_again"]
    assert s.speaker.utterances[2] == clauses(LEFT_OUT)
    assert s.lines.starting("question.asked turn_id=turn-3") == [
        "question.asked turn_id=turn-3 kind=probe key=policy:follow_up"
    ]
    assert "probe.asked idea=policy kind=follow_up n=2" in s.lines.lines


async def test_a_follow_up_asking_only_what_was_left_out_is_not_cut(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await m1_probing(
        lead, tmp_path, ["answered_partly\n", "Right, rarity sets her starting point. ", LEFT_OUT]
    )

    assert len([prompt for prompt in s.voice() if prompt.system == PROBE_PROMPT]) == 1
    assert s.lines.starting("said.cut") == []
    assert s.speaker.utterances[2] == ["Right, rarity sets her starting point.", *clauses(LEFT_OUT)]
    assert asked_kind(s, "follow_up") == []
    assert "probe.asked idea=policy kind=follow_up n=2" in s.lines.lines


async def test_a_follow_up_after_a_cut_question_never_puts_it_again(
    lead: MakeLead, tmp_path: Path
) -> None:
    reaction = "Right, rarity sets her starting point. "
    s = await m1_probing(
        lead, tmp_path, ["answered_partly\n", reaction, M1_FOLLOW_UP], asks=(M1_EXPLAIN, LEFT_OUT)
    )

    first, second = asked_kind(s, "follow_up")
    lines = first.user_text.splitlines()
    put = lines.index("Questions already put on this question:")
    assert M1_EXPLAIN in lines[put + 1]
    assert f"The learner's answer: {M1_ANSWER}" in lines
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('put_again', ())])}"
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-3 kind=put_again"] * 2
    assert s.speaker.utterances[2] == [reaction.strip(), *clauses(LEFT_OUT)]
    assert s.lines.starting("question.asked turn_id=turn-3") == [
        "question.asked turn_id=turn-3 kind=probe key=policy:follow_up"
    ]


async def test_a_re_ask_after_a_side_question_is_never_cut(lead: MakeLead, tmp_path: Path) -> None:
    side = ["side_question\n", "A screening checks people who show no signs. ", M1_FOLLOW_UP]
    s = await m1_probing(lead, tmp_path, side)

    assert s.lines.starting("said.cut") == []
    assert s.speaker.utterances[2] == [
        "A screening checks people who show no signs.",
        *clauses(M1_FOLLOW_UP),
    ]
    assert s.lines.starting("question.asked turn_id=turn-3") == [
        "question.asked turn_id=turn-3 kind=probe key=policy:explain"
    ]


async def test_the_first_answer_flag(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        told(SECOND_ANSWER),
        replies=[LEAD_DELTAS, POLICY_REACTION, probe_reply("answered_right")],
    )
    for n in range(3):
        await p.turn(n)
    await p.close()

    s = p.s
    first, second = s.voice()[1:3]
    assert [first.system, second.system] == [PROBE_PROMPT, PROBE_PROMPT]
    assert f"the learner said: {GREETING_REPLY}" in first.user_text
    assert not [p for p in (first, second) if "first answer in the check" in p.user_text]
    assert s.lines.starting("probe.chain") == [
        "probe.chain ideas=policy,returns,advantage,clip,ppo built=none"
    ]


async def test_the_phrase_is_not_asked_for_after_it_is_said(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        told(SECOND_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("other"), probe_reply("answered_wrong")],
    )
    for n in range(3):
        await p.turn(n)
    await p.close()

    first, second = p.s.voice()[1:3]
    assert [first.system, second.system] == [PROBE_PROMPT, PROBE_PROMPT]
    assert not [p for p in (first, second) if "first answer in the check" in p.user_text]


def test_the_matched_phrase_is_the_one_the_first_line_asks_for() -> None:
    session = sys.modules[TurnLoop.__module__]
    assert not hasattr(session, "FIRST_PHRASE")
    assert "where to start" not in PROBE_PROMPT


async def test_a_first_turn_that_skips_the_phrase_keeps_the_flag(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        told(SECOND_ANSWER),
        replies=[LEAD_DELTAS, ["other\n", "Say a little more."], probe_reply("answered_wrong")],
    )
    for n in range(3):
        await p.turn(n)
    await p.close()

    first, second = p.s.voice()[1:3]
    assert [first.system, second.system] == [PROBE_PROMPT, PROBE_PROMPT]
    assert not [p for p in (first, second) if "first answer in the check" in p.user_text]


def go_on_reply(reaction: str = "Sure. ", question: str = "") -> list[str]:
    return ["go_on\n", reaction, *([question] if question else [])]


def probe_lines(s: Lead) -> list[str]:
    kept = ("probe.asked", "probe.label", "probe.reasks_as_tell_me")
    return [line for line in s.lines.lines if line.startswith(kept)]


async def test_a_second_go_on_counts_as_tell_me(lead: MakeLead, tmp_path: Path) -> None:
    question = asked_text("policy")
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        told(SECOND_ANSWER),
        replies=[
            LEAD_DELTAS,
            go_on_reply("Fine. "),
            go_on_reply("Sure, one more then. "),
        ],
        built=True,
    )
    for n in range(3):
        await p.turn(n)
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    await p.close()

    s = p.s
    assert s.speaker.utterances[2] == ["Fine.", *clauses(question)]
    assert s.speaker.utterances[3] == ["Sure, one more then.", *clauses(asked_text("ratio"))]
    label = "probe.label idea=policy label=go_on fast=False"
    assert probe_lines(s) == [
        "probe.asked idea=policy kind=explain n=1",
        label,
        label,
        "probe.reasks_as_tell_me idea=policy n=2",
        "probe.asked idea=ratio kind=explain n=2",
    ]
    assert [item["answer"] for item in scored_items(s)] == [SECOND_ANSWER] * 3
    assert [stream.cancels for stream in s.reasoning.streams] == [0, 0, 0]


async def test_an_unclear_reply_neither_counts_nor_resets_go_on(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        told("what is a state value anyway"),
        told(SECOND_ANSWER),
        replies=[
            LEAD_DELTAS,
            go_on_reply(),
            ["unclear\n", "It is the usual return."],
            go_on_reply(),
        ],
        built=True,
    )
    for n in range(3):
        await p.turn(n)
    assert p.s.lines.starting("probe.reasks_as_tell_me") == []
    await p.turn(3)
    await p.close()

    assert [line.split(" fast=")[0] for line in probe_lines(p.s)] == [
        "probe.asked idea=policy kind=explain n=1",
        "probe.label idea=policy label=go_on",
        "probe.label idea=policy label=unclear",
        "probe.label idea=policy label=go_on",
        "probe.reasks_as_tell_me idea=policy n=2",
        "probe.asked idea=ratio kind=explain n=2",
    ]


async def test_go_on_alone_cannot_stall_the_probe(lead: MakeLead, tmp_path: Path) -> None:
    ideas = ("policy", "ratio")
    p = await probing(
        lead,
        tmp_path,
        *(told(f"go on {n}") for n in range(4)),
        replies=[
            LEAD_DELTAS,
            *(go_on_reply() for _ in ideas for _ in range(2)),
        ],
        built=True,
    )
    for n in range(5):
        await p.turn(n)
    phase = p.s.loop._phase
    await p.close()

    s = p.s
    assert s.lines.starting("probe.asked") == [
        f"probe.asked idea={idea} kind=explain n={n}" for n, idea in enumerate(ideas, 1)
    ]
    assert s.lines.starting("probe.reasks_as_tell_me") == [
        f"probe.reasks_as_tell_me idea={idea} n=2" for idea in ideas
    ]
    assert phase == "settling"
    assert s.loop._probe is not None and s.loop._probe.next_ask(0.0) is None
    runs = " ".join(
        "A" if line.startswith("probe.asked") else "L" if "label=go_on" in line else "R"
        for line in probe_lines(s)
    )
    assert runs == " ".join(["A L L R"] * 2)
    (stopped,) = s.lines.starting("probe.stopped")
    assert stopped.startswith("probe.stopped reason=lost questions=2 ")
    assert stopped.endswith(" why=not_sure")


def probe_asked_keys(s: Lead) -> list[str]:
    return [
        line.split(" key=")[1]
        for line in s.lines.starting("question.asked")
        if " kind=probe " in line
    ]


async def test_a_go_on_reask_is_put_once(lead: MakeLead, tmp_path: Path) -> None:
    policy = asked_text("policy")
    p = await probing(
        lead,
        tmp_path,
        told("go on"),
        told("go on again"),
        replies=[
            LEAD_DELTAS,
            go_on_reply("Fine. ", policy),
            go_on_reply("Sure. ", policy),
        ],
        built=True,
    )
    for n in range(3):
        await p.turn(n)
    await p.s.lines.until("probe.asked", 2)
    await p.close()

    s = p.s
    assert probe_asked_keys(s) == ["policy:explain", "policy:explain", "ratio:explain"]
    assert s.lines.starting("probe.reasks_as_tell_me") == [
        "probe.reasks_as_tell_me idea=policy n=2"
    ]
    assert s.lines.starting("probe.asked") == [
        "probe.asked idea=policy kind=explain n=1",
        "probe.asked idea=ratio kind=explain n=2",
    ]


async def test_a_side_question_reask_is_put_once(lead: MakeLead, tmp_path: Path) -> None:
    policy = asked_text("policy")
    p = await probing(
        lead,
        tmp_path,
        told("what is a state value anyway"),
        told("hmm, interesting"),
        replies=[
            LEAD_DELTAS,
            ["side_question\n", "It is the usual return. ", policy],
            ["other\n", "Sure. ", policy],
        ],
        built=True,
    )
    for n in range(3):
        await p.turn(n)
    await p.s.lines.until("probe.asked", 2)
    await p.close()

    s = p.s
    assert probe_asked_keys(s) == ["policy:explain", "policy:explain", "ratio:explain"]
    assert s.lines.starting("probe.reasks_as_tell_me") == [
        "probe.reasks_as_tell_me idea=policy n=2"
    ]
    assert s.lines.starting("probe.asked") == [
        "probe.asked idea=policy kind=explain n=1",
        "probe.asked idea=ratio kind=explain n=2",
    ]


async def at_the_bound(
    lead: MakeLead, state_dir: Path, *replies: list[str], clock: SetClock | None = None
) -> Probing:
    p = await probing(
        lead,
        state_dir,
        told("go on"),
        told(SECOND_ANSWER),
        replies=[LEAD_DELTAS, go_on_reply("Fine. "), *replies],
        built=True,
        **({} if clock is None else {"clock": clock}),
    )
    await p.turn(0)
    await p.turn(1)
    if clock is not None:
        clock.now = PROBE_CAP_S + 1
    await p.turn(2)
    await p.close()
    return p


async def test_a_side_question_at_the_bound_gets_a_short_answer(
    lead: MakeLead, tmp_path: Path
) -> None:
    ratio = asked_text("ratio")
    p = await at_the_bound(lead, tmp_path, ["side_question\n", "It is the usual return. ", ratio])

    s = p.s
    assert "not put again" in s.voice()[2].user_text
    assert "not put again" not in s.voice()[1].user_text
    assert s.speaker.utterances[3] == ["It is the usual return.", *clauses(ratio)]
    assert s.lines.starting("probe.reasks_as_tell_me") == [
        "probe.reasks_as_tell_me idea=policy n=2"
    ]
    assert s.lines.starting("reply.followed turn_id=turn-4") == []
    assert [stream.cancels for stream in s.reasoning.streams] == [0, 0, 0]
    assert probe_asked_keys(s) == ["policy:explain", "policy:explain", "ratio:explain"]


async def test_a_dispute_at_the_bound_gets_a_short_answer(lead: MakeLead, tmp_path: Path) -> None:
    ratio = asked_text("ratio")
    short = "You are right that it can go negative. "
    p = await at_the_bound(lead, tmp_path, ["disputes\n", short, ratio])

    s = p.s
    assert "not put again" in s.voice()[2].user_text
    assert s.speaker.utterances[3] == [short.strip(), *clauses(ratio)]
    assert s.lines.starting("probe.reasks_as_tell_me") == [
        "probe.reasks_as_tell_me idea=policy n=2"
    ]
    assert [stream.cancels for stream in s.reasoning.streams] == [0, 0, 0]
    assert probe_asked_keys(s) == ["policy:explain", "policy:explain", "ratio:explain"]


async def test_an_overruled_turn_at_the_bound_is_never_silent(
    lead: MakeLead, tmp_path: Path
) -> None:
    taught = "Advantage is how much better one move did than the usual for that state."
    p = await at_the_bound(lead, tmp_path, ["go_on\n", taught], clock=SetClock())

    s = p.s
    assert s.lines.starting("probe.reasks_as_tell_me") == [
        "probe.reasks_as_tell_me idea=policy n=2"
    ]
    assert s.speaker.utterances[3] == clauses(taught)
    assert [stream.cancels for stream in s.reasoning.streams] == [0, 0, 0]

    p = await at_the_bound(
        lead, tmp_path / "empty", ["go_on\n"], [], ["other\n", taught], clock=SetClock()
    )

    s = p.s
    assert s.lines.starting("probe.reasks_as_tell_me") == [
        "probe.reasks_as_tell_me idea=policy n=2"
    ]
    assert s.lines.starting("reply.retried turn_id=turn-4") == [
        "reply.retried turn_id=turn-4 n=1 why=empty",
        "reply.retried turn_id=turn-4 n=2 why=empty",
    ]
    assert s.speaker.utterances[3] == clauses(taught)


async def test_the_last_probe_answer_is_taught(lead: MakeLead, tmp_path: Path) -> None:
    taught = "Advantage is the return minus the usual return for that state."
    clock = SetClock()
    p = await probing(
        lead,
        tmp_path,
        told(SECOND_ANSWER),
        replies=[LEAD_DELTAS, ["answered_partly\n", taught]],
        built=True,
        clock=clock,
    )
    await p.turn(0)
    clock.now = PROBE_CAP_S + 1
    await p.turn(1)
    await p.close()

    s = p.s
    lines = s.voice()[1].user_text.splitlines()
    assert "- answered_partly: the check ends on this answer" in lines
    assert "- answered_right: the check ends on this answer" in lines
    assert not [line for line in lines if line.endswith("ask nothing")]
    assert s.speaker.utterances[2] == clauses(taught)
    assert s.lines.starting("reply.followed turn_id=turn-3") == []
    assert s.lines.starting("probe.stopped")[0].startswith("probe.stopped reason=cap")


async def test_a_follow_up_is_the_one_reask(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        told("go on"),
        replies=[
            LEAD_DELTAS,
            probe_reply("answered_partly", FOLLOW_UP),
            go_on_reply("Fine. ", FOLLOW_UP),
        ],
        built=True,
    )
    for n in range(3):
        await p.turn(n)
    await p.s.lines.until("probe.asked", 3)
    await p.close()

    assert probe_asked_keys(p.s) == [
        "policy:explain",
        "policy:follow_up",
        "ratio:explain",
    ]
    assert p.s.lines.starting("probe.reasks_as_tell_me") == [
        "probe.reasks_as_tell_me idea=policy n=2"
    ]

    ratio = asked_text("ratio")
    p = await probing(
        lead,
        tmp_path / "reasked",
        told("go on"),
        told(FIRST_ANSWER),
        replies=[
            LEAD_DELTAS,
            go_on_reply("Fine. ", asked_text("policy")),
            probe_reply("answered_partly", ratio),
        ],
        built=True,
    )
    for n in range(3):
        await p.turn(n)
    await p.s.lines.until("probe.asked", 2)
    await p.close()

    replied = [prompt for prompt in p.s.voice() if prompt.system == PROBE_PROMPT][-1]
    assert FOLLOW_UP_LINE not in replied.user_text
    assert f"- answered_partly: {ratio}" in replied.user_text.splitlines()
    assert p.s.lines.starting("probe.asked") == [
        "probe.asked idea=policy kind=explain n=1",
        "probe.asked idea=ratio kind=explain n=2",
    ]


async def test_a_lost_reply_at_the_bound_teaches_and_moves_on(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await probing(
        lead,
        tmp_path,
        told("go on"),
        told("I do not follow"),
        replies=[
            LEAD_DELTAS,
            go_on_reply("Fine. ", asked_text("policy")),
            ["lost\n", "Advantage weighs a return against the usual."],
        ],
        built=True,
    )
    for n in range(3):
        await p.turn(n)
    await p.s.lines.until("probe.asked", 2)
    await p.close()

    s = p.s
    replied = [prompt for prompt in s.voice() if prompt.system == PROBE_PROMPT][-1]
    assert LOST_ENDS_LINE in replied.user_text.splitlines()
    assert s.speaker.utterances[3][0] == "Advantage weighs a return against the usual."
    assert probe_asked_keys(s) == ["policy:explain", "policy:explain", "ratio:explain"]
    assert s.lines.starting("probe.asked") == [
        "probe.asked idea=policy kind=explain n=1",
        "probe.asked idea=ratio kind=explain n=2",
    ]
    assert s.lines.starting("probe.stopped") == []
    assert [stream.cancels for stream in s.reasoning.streams] == [0, 0, 0]


async def test_a_drift_reask_counts_toward_the_bound(lead: MakeLead, tmp_path: Path) -> None:
    policy = asked_text("policy")
    p = await probing(
        lead,
        tmp_path,
        told("go on"),
        told(FIRST_ANSWER),
        replies=[
            LEAD_DELTAS,
            go_on_reply("Fine. ", policy),
            probe_reply("answered_wrong", asked_text("ratio")),
        ],
        verdicts={policy: [verdict_call(True, True), verdict_call(False, True)]},
        built=True,
    )
    await p.turn(0)
    await p.turn(1)
    s = p.s
    await s.lines.until("question.drifted")
    await p.turn(2)
    await s.lines.until("probe.asked", 2)
    await asyncio.wait_for(s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    await p.close()

    assert s.lines.starting("answer.voided") == []
    assert probe_asked_keys(s) == ["policy:explain", "policy:explain", "ratio:explain"]
    assert s.lines.starting("probe.asked") == [
        "probe.asked idea=policy kind=explain n=1",
        "probe.asked idea=ratio kind=explain n=2",
    ]
    assert [item["answer"] for item in scored_items(s)] == [FIRST_ANSWER] * 3


async def test_a_probe_key_gets_one_hint(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        told("go on"),
        replies=[LEAD_DELTAS, go_on_reply("Fine. ", asked_text("policy"))],
        clock=timeline,
        pump_pace=timeline.pace,
    )
    await p.turn(0)
    s = p.s
    await fire_pump(s.loop, timeline, "turn-3")
    await turn_after(s.source, p.gates[1], "turn-4")
    timer = s.loop._pump_timer
    await p.close()

    assert timer is not None and timer.get_name() == "quiet-pump"
    assert len(asked_kind(s, "hint")) == 1
    assert s.lines.starting("question.asked turn_id=turn-4") == [
        "question.asked turn_id=turn-4 kind=probe key=policy:explain"
    ]


async def test_the_wait_line_is_never_voiced_mid_probe(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(lead, tmp_path, *TOP_ANSWERS, **to_the_top(scored=[], gates=[]))
    for n in range(4):
        await p.turn(n)
    s = p.s
    phase = s.loop._phase
    await p.close()

    assert phase == "settling"
    assert s.loop._probe is not None and s.loop._probe.next_ask(0.0) is None
    assert s.speaker.utterances[4] == REACTION_CLAUSES
    assert WAIT_PROMPT not in [prompt.system for prompt in s.reasoning.voiced]
    assert s.lines.starting("lead.wait_line") == []

    timeline = Timeline()
    p = await probing(lead, tmp_path / "hinted", clock=timeline, pump_pace=timeline.pace)
    await p.turn(0)
    await fire_pump(p.s.loop, timeline, "turn-3")
    timer = p.s.loop._pump_timer
    await p.close()

    assert timer is not None and timer.get_name() == "quiet-pump"
    assert p.s.lines.starting("lead.wait_line") == []


async def test_a_lead_reply_is_spoken_whole(lead: MakeLead, tmp_path: Path) -> None:
    s = await settled_reply(lead, tmp_path, [*LEAD_DELTAS, " Then we start."])

    assert s.speaker.utterances[5] == [*LEAD_CLAUSES, "Then we start."]
    assert s.lines.starting("reply.discarded") == []
    assert len(s.lines.starting("probe.label")) == len(TOP_ANSWERS)


async def test_a_go_on_lead_label_outside_the_wait_is_asked_again(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await settled_reply(lead, tmp_path, GO_ON_DELTAS, LEAD_DELTAS)

    first, second = [prompt for prompt in s.voice() if prompt.system == LEAD_PROMPT]
    assert first == second
    assert "holding: false" in first.user_text.splitlines()
    assert s.lines.starting("reply.refused") == ["reply.refused turn_id=turn-6 label=go_on"]
    assert s.speaker.utterances[5] == LEAD_CLAUSES


async def cut_after_the_reply(
    lead: MakeLead, state_dir: Path, cut_at: float, last: list[str]
) -> tuple[Lead, int, str]:
    clock = SetClock()
    p = await probing(
        lead,
        state_dir,
        told(FIRST_ANSWER),
        [SpeechStarted()],
        told(BARGE_WORDS),
        clock=clock,
        speaker_for=BackloggedSpeaker,
        replies=[LEAD_DELTAS, probe_reply("answered_right"), last],
        built=True,
    )
    await p.turn(0)
    await p.turn(1)
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    clock.now = cut_at
    await pull_past(p.s.source, p.gates[2])
    assert p.s.loop._probe is not None
    questions, phase = p.s.loop._probe.questions, p.s.loop._phase
    await turn_after(p.s.source, p.gates[3], "turn-4")
    await p.close()
    return p.s, questions, phase


async def test_a_barge_in_before_the_question_plays_leaves_the_ask_unrecorded(
    lead: MakeLead, tmp_path: Path
) -> None:
    early, questions, phase = await cut_after_the_reply(lead, tmp_path, 1.0, LEAD_DELTAS)

    assert questions == 1
    assert phase == "settling"
    assert [prompt.system for prompt in early.voice()] == [INTRO_PROMPT, PROBE_PROMPT, LEAD_PROMPT]
    assert len(early.reasoning.side_prompts[SCORE_TOOL]) == 3
    assert early.speaker.utterances[3] == [*LEAD_CLAUSES, *clauses(asked_text("advantage"))]

    late, questions, phase = await cut_after_the_reply(
        lead, tmp_path / "late", 13.0, probe_reply("answered_wrong")
    )

    assert questions == 2
    assert phase == "probing"
    await asyncio.wait_for(late.reasoning.sided(SCORE_TOOL, 6), HANG_GUARD_S)
    assert all(item["question"] == asked_text("advantage") for item in scored_items(late)[3:])


async def test_the_stop_time_counts_from_the_first_ask_heard(
    lead: MakeLead, tmp_path: Path
) -> None:
    clock = SetClock()
    p = await probing(
        lead,
        tmp_path,
        [SpeechStarted()],
        told(BARGE_WORDS),
        told(FIRST_ANSWER),
        clock=clock,
        speaker_for=BackloggedSpeaker,
        replies=[LEAD_DELTAS, LEAD_DELTAS, probe_reply("answered_right")],
        built=True,
    )
    await p.turn(0)
    clock.now = 1.0
    await pull_past(p.s.source, p.gates[1])
    clock.now = 100.0
    await turn_after(p.s.source, p.gates[2], "turn-3")
    clock.now = 400.0
    await turn_after(p.s.source, p.gates[3], "turn-4")
    await p.close()

    assert [line.split(" n=")[0] for line in p.s.lines.starting("probe.asked")] == [
        "probe.asked idea=policy kind=explain"
    ] * 2
    assert p.s.lines.starting("probe.stopped") == ["probe.stopped reason=cap questions=1 s=291"]


async def test_scores_never_hold_the_conversation(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("answered_right")],
        built=True,
    )
    await p.turn(0)
    await p.turn(1)
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    await p.close()

    assert p.s.speaker.utterances[2] == reply_clauses(asked_text("advantage"))
    assert p.s.lines.starting("probe.scored") == []


def to_the_top(
    *, scored: list[list[TurnChunk]], gates: list[asyncio.Event | None]
) -> dict[str, object]:
    return {
        "clock": SetClock(),
        "side": {SCORE_TOOL: scored},
        "gates": {SCORE_TOOL: gates},
        "replies": [
            LEAD_DELTAS,
            probe_reply("answered_right"),
            probe_reply("answered_right"),
            probe_reply("answered_right"),
            LEAD_DELTAS,
            LEAD_DELTAS,
        ],
        "built": True,
        "reaches": "clip",
    }


TOP_ANSWERS = [told(FIRST_ANSWER), told(SECOND_ANSWER), told("it caps the ratio")]


async def settled_reply(lead: MakeLead, state_dir: Path, *replies: list[str]) -> Lead:
    top = to_the_top(scored=[], gates=[])
    asked = typing.cast(list[list[str]], top["replies"])
    p = await probing(
        lead,
        state_dir,
        *TOP_ANSWERS,
        told(HOLD_WORDS),
        **{**top, "replies": [*asked[:4], *replies]},
    )
    for n in range(4):
        await p.turn(n)
    assert p.s.loop._phase == "settling"
    await p.turn(4)
    await p.close()
    return p.s


async def test_an_overturn_while_settling_asks_again(lead: MakeLead, tmp_path: Path) -> None:
    held = asyncio.Event()
    release = asyncio.Event()
    p = await probing(
        lead,
        tmp_path,
        *TOP_ANSWERS,
        **to_the_top(
            scored=[score_call("covered")] * 6 + [score_call("missing")] * 3,
            gates=[held] * 6 + [release] * 3,
        ),
    )
    for n in range(4):
        await p.turn(n)
    assert p.s.loop._phase == "settling"
    assert p.s.loop._probe is not None and p.s.loop._probe.next_ask(0.0) is None
    release.set()
    await p.s.lines.until("turn.spoken turn_id=turn-6")
    await p.close()

    history = p.s.loop._transcript.history(before="none")
    assert [m.content for m in history if m.role == "user"][-1] == GO_ON_TEXT
    assert p.s.speaker.utterances[-1] == clauses(asked_text("trust"))
    assert "probe.asked idea=trust kind=explain n=4" in p.s.lines.lines
    (scored,) = p.s.lines.starting("probe.scored idea=ppo")
    assert scored.startswith("probe.scored idea=ppo status=wrong agreed=True ms=")


async def test_the_sixth_question_is_never_asked(lead: MakeLead, tmp_path: Path) -> None:
    wrongs = [probe_reply("answered_wrong") for _ in range(4)]
    p = await probing(
        lead,
        tmp_path,
        *(told(f"answer {n}") for n in range(5)),
        replies=[LEAD_DELTAS, probe_reply("answered_right"), *wrongs],
        built=True,
    )
    for n in range(6):
        await p.turn(n)
    await p.close()

    voice = p.s.voice()
    assert [prompt.system for prompt in voice] == [INTRO_PROMPT, *[PROBE_PROMPT] * 5]
    assert WAIT_PROMPT not in [prompt.system for prompt in p.s.reasoning.voiced]
    assert [line.split(" n=")[0] for line in p.s.lines.starting("probe.asked")] == [
        f"probe.asked idea={idea} kind=explain"
        for idea in ("policy", "advantage", "returns", "ratio", "baseline")
    ]
    assert p.s.speaker.utterances[-1] == REACTION_CLAUSES
    (stopped,) = p.s.lines.starting("probe.stopped")
    assert stopped.startswith("probe.stopped reason=cap questions=5 s=")


async def test_scores_reach_the_record(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        side={SCORE_TOOL: [score_call("covered")] * 3},
        replies=[LEAD_DELTAS, probe_reply("answered_right")],
        built=True,
    )
    await p.turn(0)
    await p.turn(1)
    await p.s.lines.until("probe.scored idea=policy")
    await p.close()

    assert p.s.loop._record.ideas["policy"].status == "solid"
    (scored,) = p.s.lines.starting("probe.scored")
    assert re.fullmatch(r"probe\.scored idea=policy status=solid agreed=True ms=\d+", scored)


def disputes_in(state_dir: Path) -> list[dict[str, object]]:
    path = state_dir / "maps" / MAP_KEY / "disputes.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


async def test_disputes_are_logged(
    lead: MakeLead, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    objection = "that is not what advantage means"
    p = await probing(
        lead,
        tmp_path,
        told(objection),
        replies=[LEAD_DELTAS, ["disputes\n", "You may be right. "]],
        built=True,
    )
    await p.turn(0)
    await p.turn(1)
    await p.s.lines.until("dispute.logged")
    await p.close()

    (line,) = disputes_in(tmp_path)
    assert (line["idea"], line["text"]) == ("policy", objection)
    assert "dispute.logged idea=policy" in p.s.lines.lines
    assert not [entry for entry in p.s.lines.lines if objection in entry]
    assert p.s.reasoning.side_prompts[SCORE_TOOL] == []

    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["disputes\n", "You may be right. "])],
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text=objection), stop])
    teaching = tmp_path / "teaching"
    mapped = LESSON.model_copy(deep=True)
    mapped.scenes[0].steps[1].idea = "ratio"
    cfg = lesson_cfg(mapped).model_copy(update={"state_dir": teaching})
    loop = split_loop(log, source, speaker, reasoning, page, cfg=cfg)
    loop._landed(map_view(small()))
    loop._map_key, loop._phase = MAP_KEY, "teaching"

    with line_seen("dispute.logged idea=ratio") as logged:
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        await turn_after(source, first, "turn-2")
        await asyncio.wait_for(logged.wait(), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    (line,) = disputes_in(teaching)
    assert (line["idea"], line["text"]) == ("ratio", objection)
    assert speaker.utterances[1] == ["You may be right."]
    assert loop._lesson.asked == {("ratio", 2)}


async def test_the_settling_tail_ends_on_the_reaction(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(
        lead,
        tmp_path,
        *TOP_ANSWERS,
        told(LATER_WORDS),
        told(HOLD_WORDS),
        **to_the_top(scored=[], gates=[]),
    )
    for n in range(4):
        await p.turn(n)
    s = p.s
    assert [prompt.system for prompt in s.voice()] == [
        INTRO_PROMPT,
        PROBE_PROMPT,
        PROBE_PROMPT,
        PROBE_PROMPT,
    ]
    assert s.loop._phase == "settling"
    assert s.speaker.utterances[4] == REACTION_CLAUSES
    await p.turn(4)
    assert s.speaker.utterances[5] == LEAD_CLAUSES
    await p.turn(5)
    await p.close()

    assert s.speaker.utterances[6] == LEAD_CLAUSES
    assert [prompt.system for prompt in s.voice()][4:] == [LEAD_PROMPT, LEAD_PROMPT]
    assert s.lines.starting("lead.wait_line") == []


async def handed(s: Lead, n: int, expected: list[str]) -> None:
    while s.speaker.utterances[n : n + 1] != [expected]:
        s.speaker.received.clear()
        await asyncio.wait_for(s.speaker.received.wait(), HANG_GUARD_S)


async def test_a_landed_map_passes_its_terms(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path)
    stop = asyncio.Event()
    cached = lead([stop])
    running = cached.start()
    await cached.lines.until("turn.spoken turn_id=turn-1")
    await cached.close(stop, running)

    assert cached.source.keyterms == [list(map_view(small()).terms)]

    g = await answered(lead, state_dir=tmp_path / "fresh")
    await g.s.lines.until("map.result")
    await g.close()

    assert g.s.source.keyterms == [list(core().terms)]


async def test_landed_tells_a_question_word_detail_once_spoken(
    lead: MakeLead, tmp_path: Path
) -> None:
    def junction_asked(data: dict) -> None:
        (policy,) = [idea for idea in data["ideas"] if idea["id"] == "policy"]
        policy["explain"]["expects"] = ["It keeps trying both ways at the junction."]

    kept = edited(junction_asked)
    await MapStore(tmp_path / "maps").keep(MAP_KEY, "PPO", kept, MapVerdict(faults=[]))
    stop = asyncio.Event()
    s = lead([stop])
    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)
    s.loop._tell("turn-2", "Rover stands at the junction.")

    assert {"junction", "warehouse robot", "0.7"} <= set(s.loop._terms)
    assert s.loop._told.details == ["junction"]
    assert s.loop._uncut("turn-3", "It keeps trying both ways at the junction.") == (
        "",
        [("retold", ("junction",))],
    )


PREDICT = VIEW.idea("clip").predict.text
PROBE_ANSWERS = ["the policy", "the advantage", "the clip", "the ratio", "the baseline"]
PREDICTION_DELTAS = ["not_yet\n", "That is fine. ", "We will see."]
PREDICTION_CLAUSES = ["That is fine.", "We will see."]
RIGHT_DELTAS = ["answered_right\n", "Yes, exactly."]
EXPLAINED = "it grows by one notch each step"
PROFILE = "Knows the advantage; has the clipped objective backwards."
COVERED = score_call("covered")
MISSING = score_call("missing")
SCORES = [COVERED] * 6 + [MISSING] * 3 + [COVERED] * 6
LEAD_ROUTE = [
    RouteEntry(idea="clip", depth="full"),
    RouteEntry(idea="ratio", depth="brief"),
    RouteEntry(idea="baseline", depth="brief"),
    RouteEntry(idea="trust", depth="brief"),
    RouteEntry(idea="ppo", depth="full"),
    RouteEntry(idea="policy", depth="skip"),
    RouteEntry(idea="returns", depth="skip"),
    RouteEntry(idea="advantage", depth="skip"),
]


def depth_of(route: list[RouteEntry], idea: str, depth: str) -> list[RouteEntry]:
    return [
        RouteEntry.model_validate({"idea": idea, "depth": depth}) if e.idea == idea else e
        for e in route
    ]


def lead_scene(idea: str, asks: dict[int, AskKind], steps: int) -> Scene:
    rows = [
        Step(
            teach=f"The idea grows by one more notch at step {n}.",
            show=f"One more bar, {n} in all",
            ask="What happens next?" if n in asks else "",
            kind=asks.get(n),
            idea=idea if n in asks else "",
            expects=["it grows"] if n in asks else [],
        )
        for n in range(1, steps + 1)
    ]
    return Scene(id=idea, title=f"All about {idea}", show="Bars growing one by one", steps=rows)


SCENE_ONE = lead_scene("clip", {1: "predict", 5: "explain_back"}, 5)
RATIO_SCENE = lead_scene("ratio", {2: "predict", 3: "explain_back"}, 3)
BASELINE_SCENE = lead_scene("baseline", {1: "predict", 3: "explain_back"}, 3)
TRUST_SCENE = lead_scene("trust", {1: "predict", 2: "check", 3: "explain_back"}, 3)
PPO_SCENE = lead_scene("ppo", {1: "predict", 4: "explain_back"}, 4)
LONG_RATIO = lead_scene("ratio", {1: "predict", 4: "explain_back"}, 4)
LONG_RATIO_FAILED = (
    "later.attempt_failed idea=ratio attempt={} reason=refused "
    "fault='planner: error: a brief scene has 3 steps; this one has 4'"
)


def tool_reply(name: str, args: dict[str, object]) -> list[TurnChunk]:
    text = json.dumps(args)
    return [TurnChunk(kind="tool_call", text=text, tool_call_id=f"call-{name}", tool_name=name)]


def drafted(scene: Scene) -> dict[str, object]:
    return scene.model_dump(by_alias=True, exclude={"id"})


def route_reply(route: list[RouteEntry] = LEAD_ROUTE, scene: Scene = SCENE_ONE) -> list[TurnChunk]:
    entries = [entry.model_dump() for entry in route]
    return tool_reply(ROUTE_TOOL, {"profile": PROFILE, "route": entries, "scene": drafted(scene)})


def scene_reply(scene: Scene, route: list[RouteEntry] | None = None) -> list[TurnChunk]:
    args: dict[str, object] = {"scene": drafted(scene)}
    if route is not None:
        args["route"] = [entry.model_dump() for entry in route]
    return tool_reply(SCENE_TOOL, args)


def teach_text(scene_id: str, n: int) -> str:
    return f"The {scene_id} idea grows at step {n}."


def ask_text(scene_id: str, n: int) -> str:
    return f"What does {scene_id} do at step {n}?"


def scene_script(scene: Scene) -> list[TurnChunk]:
    chunks: list[dict[str, object]] = []
    for n, step in enumerate(scene.steps, start=1):
        if step.ask:
            chunks.append({"step": n, "question": True, "text": ask_text(scene.id, n)})
        chunks.append({"step": n, "question": False, "text": teach_text(scene.id, n)})
    return tool_reply(SCRIPT_TOOL, {"chunks": chunks})


def probe_replies() -> list[list[str]]:
    return [
        LEAD_DELTAS,
        probe_reply("answered_right"),
        probe_reply("answered_right"),
        probe_reply("answered_wrong"),
        probe_reply("answered_right"),
        probe_reply("answered_right"),
    ]


def routes_of(s: Lead, start: str) -> list[TurnPrompt]:
    return [
        prompt
        for prompt in s.reasoning.side_prompts[ROUTE_TOOL]
        if f"Start: {start}" in prompt.user_text.splitlines()
    ]


def pushes(s: Lead) -> list[dict[str, object]]:
    return sent(s.log, "lesson.state")


def rows(payload: dict[str, object]) -> list[tuple[str, str, str]]:
    scenes = typing.cast(list[dict[str, str]], payload["scenes"])
    return [(row["id"], row["title"], row["status"]) for row in scenes]


async def committing(
    lead: MakeLead,
    state_dir: Path,
    *later: list[InputEvent],
    scores: Sequence[list[TurnChunk]] = SCORES,
    score_gates: Sequence[asyncio.Event | None] = (),
    routes: Sequence[list[TurnChunk] | BaseException] = (),
    route_gates: Sequence[asyncio.Event | None] = (),
    scenes: Sequence[list[TurnChunk] | BaseException] = (),
    scene_gates: Sequence[asyncio.Event | None] = (),
    replies: Sequence[list[str]] = (),
    **update: object,
) -> Probing:
    last = asyncio.Event()
    p = await probing(
        lead,
        state_dir,
        *(told(answer) for answer in PROBE_ANSWERS),
        *later,
        side={SCORE_TOOL: list(scores), ROUTE_TOOL: list(routes), SCENE_TOOL: list(scenes)},
        gates={
            SCORE_TOOL: list(score_gates),
            ROUTE_TOOL: list(route_gates),
            SCENE_TOOL: list(scene_gates),
        },
        replies=[*probe_replies(), *replies],
        built=True,
        label_holds={5: last},
        **update,
    )
    for n in range(5):
        await p.turn(n)
    return p._replace(last=last)


async def trust_turn(p: Probing) -> None:
    await p.s.lines.until("probe.scored idea=clip")
    last = asyncio.create_task(p.turn(5))
    # the last answer's score lands while its reaction is still streaming, as a slow reply would
    await p.s.lines.until("probe.scored idea=baseline")
    p.last.set()
    await last


def gated_routes() -> dict[str, object]:
    return {"routes": [route_reply()] * 2, "route_gates": [asyncio.Event(), asyncio.Event()]}


async def test_the_label_bracket_starts_the_commit_calls(lead: MakeLead, tmp_path: Path) -> None:
    p = await committing(lead, tmp_path, **gated_routes())
    s = p.s
    await asyncio.wait_for(s.reasoning.sided(ROUTE_TOOL, 2), HANG_GUARD_S)
    await trust_turn(p)
    await p.close()

    assert s.lines.starting("commit.started") == [
        "commit.started start=clip why=label",
        "commit.started start=advantage why=down",
    ]
    started = s.lines.lines.index("commit.started start=clip why=label")
    asked = next(n for n, line in enumerate(s.lines.lines) if "probe.asked idea=ratio" in line)
    assert started < asked
    clip, advantage = s.reasoning.side_prompts[ROUTE_TOOL]
    assert "Start: clip" in clip.user_text.splitlines()
    assert "Mode: open" in clip.user_text.splitlines()
    assert "Start: advantage" in advantage.user_text.splitlines()
    assert "Mode: open" in advantage.user_text.splitlines()


async def test_the_route_is_written_before_the_map_rest_lands(
    lead: MakeLead, tmp_path: Path
) -> None:
    rest_gate = asyncio.Event()
    p = await committing(lead, tmp_path, rest_gate=rest_gate, **gated_routes())
    s = p.s
    await trust_turn(p)
    await s.lines.until("probe.start")
    await asyncio.wait_for(s.reasoning.sided(ROUTE_TOOL, 2), HANG_GUARD_S)
    early, view = list(s.lines.lines), s.loop._view
    rest_gate.set()
    await s.lines.until("map.rest")
    await p.close()

    assert view is None
    assert not [line for line in early if line.startswith("map.rest")]
    assert "probe.start idea=clip" in early
    assert [line for line in early if line.startswith("commit.started")] == [
        "commit.started start=clip why=label",
        "commit.started start=advantage why=down",
    ]
    for prompt in s.reasoning.side_prompts[ROUTE_TOOL]:
        (line,) = [text for text in prompt.user_text.splitlines() if text.startswith("Map: ")]
        assert line == f"Map: {core().model_dump_json(by_alias=True)}"
        assert '"pairs"' not in line


async def test_held_catch_ups_wait_for_the_map_rest(lead: MakeLead, tmp_path: Path) -> None:
    rest_gate = asyncio.Event()
    route_gate = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        scores=[*CLIP_WRONG, *[COVERED] * 3],
        routes=[route_reply()] * 2,
        route_gates=[route_gate, asyncio.Event()],
        rest_gate=rest_gate,
    )
    s = p.s
    await trust_turn(p)
    await s.lines.until("commit.kept start=clip")
    held, early = list(s.loop._report.held), s.lines.starting("catch_up.fired")
    rest_gate.set()
    await s.lines.until("catch_up.fired")
    route_gate.set()
    await s.lines.until("commit.adopted")
    await p.close()

    fired = "catch_up.fired idea=ratio why=held hold=True"
    (rested,) = s.lines.starting("map.rest")
    assert held == ["ratio"]
    assert early == []
    assert s.lines.starting("catch_up.fired") == [fired]
    assert s.lines.lines.index(rested) < s.lines.lines.index(fired)
    assert [due.idea for due in s.loop._catch_ups_due] == ["ratio"]


async def test_later_scenes_wait_for_the_map_rest(lead: MakeLead, tmp_path: Path) -> None:
    rest_gate = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
        rest_gate=rest_gate,
    )
    s = p.s
    await trust_turn(p)
    await s.lines.until("scene.built scene_id=clip")
    (adopted,) = s.lines.starting("commit.adopted")
    unwritten = (list(s.reasoning.side_prompts[SCENE_TOOL]), s.lines.starting("later.started"))
    rest_gate.set()
    await asyncio.wait_for(s.reasoning.sided(SCENE_TOOL, 1), HANG_GUARD_S)
    await p.close()

    (rested,) = s.lines.starting("map.rest")
    assert s.lines.lines.index(adopted) < s.lines.lines.index(rested)
    assert unwritten == ([], [])
    assert s.lines.starting("later.started") == ["later.started idea=ratio"]
    assert s.lines.lines.index(rested) < s.lines.lines.index("later.started idea=ratio")
    assert "Next idea: ratio" in s.reasoning.side_prompts[SCENE_TOOL][0].user_text


async def voice_fell_quiet(s: Lead, clause: str, since: int) -> None:
    spoken = s.log.index(("speak", clause), since)
    while "thinking" not in states(s.log[spoken:]):
        s.page.arrival("state").clear()
        await s.page.arrival("state").wait()


async def test_a_late_rest_at_a_boundary_holds_with_wait_lines(
    lead: MakeLead, tmp_path: Path
) -> None:
    rest_gate = asyncio.Event()
    p, _ = await retrieving(lead, tmp_path, *CLIP_ANSWERS, rest_gate=rest_gate)
    s = p.s
    await answer(p, 0)
    line = "lead.wait_line kind=picture"
    n, before = len(s.lines.starting(line)), len(s.log)
    await pull_past(s.source, p.gates[9])
    await s.lines.until(line, n + 1)
    await heard(s, WAITED)
    await asyncio.wait_for(voice_fell_quiet(s, WAITED, before), HANG_GUARD_S)
    held = (s.loop._view, s.lines.starting("scene.ended"), pushes(s)[-1]["wait"])
    rest_gate.set()
    await asyncio.wait_for(asyncio.wait([turn_task("turn-12")]), HANG_GUARD_S)
    await p.close()

    assert held == (None, [], "picture")
    assert states_between(s.log[before:], WAITED, ask_text("trust", 1)) == ["thinking", "speaking"]
    (rested,) = s.lines.starting("map.rest")
    assert s.lines.lines.index(rested) < s.lines.lines.index("scene.ended n=1 idea=clip")
    assert s.lines.starting(line)[n:] == [line]
    assert s.speaker.utterances[-1][-2:] == [WAITED, ask_text("trust", 1)]
    assert s.loop._holds == 0


async def test_the_confirmed_start_keeps_its_call(lead: MakeLead, tmp_path: Path) -> None:
    confirm = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        score_gates=[confirm] * 6,
        replies=[],
        **gated_routes(),
    )
    s = p.s
    p.last.set()
    await p.turn(5)
    assert not s.lines.starting("probe.start")
    confirm.set()
    await s.lines.until("turn.spoken turn_id=turn-8")
    closed = [stream.closed for stream in s.reasoning.side_streams[ROUTE_TOOL]]
    await p.close()

    assert "probe.start idea=clip" in s.lines.lines
    assert s.lines.starting("commit.kept") == ["commit.kept start=clip"]
    assert s.lines.starting("commit.dropped") == ["commit.dropped start=advantage"]
    assert closed == [False, True]
    assert len(s.reasoning.side_prompts[ROUTE_TOOL]) == 2
    assert s.speaker.utterances[-1] == clauses(PREDICT)


class StuckSpeaker(FakeSpeaker):
    def __init__(self, log: list[tuple[str, object]]) -> None:
        super().__init__(log)
        self.cut = asyncio.Event()
        self.let_go = asyncio.Event()

    async def speak(
        self, chunks: AsyncIterator[Chunk], on_play: OnPlay, on_spoken: OnSpoken
    ) -> None:
        async def stuck(chunk: Chunk, lead_ms: int, audio_ms: int) -> None:
            await on_spoken(chunk, lead_ms, audio_ms)
            if chunk.text.strip() == clauses(PREDICT)[0]:
                self.held.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    self.cut.set()
                    await self.let_go.wait()
                    raise

        await super().speak(chunks, on_play, stuck)


async def test_a_route_landing_at_close_starts_no_later_call(
    lead: MakeLead, tmp_path: Path
) -> None:
    landed = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        speaker_for=StuckSpeaker,
        routes=[route_reply()] * 2,
        route_gates=[landed, asyncio.Event()],
    )
    s = p.s
    speaker = typing.cast(StuckSpeaker, s.speaker)
    await s.lines.until("probe.scored idea=clip")
    p.last.set()
    await pull_past(s.source, p.gates[5])
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(s.lines.until("commit.kept start=clip"), HANG_GUARD_S)
    (choose,) = [task for task in s.loop._background if task.get_name() == "commit"]
    closing = asyncio.create_task(s.loop.aclose())
    await asyncio.wait_for(speaker.cut.wait(), HANG_GUARD_S)
    landed.set()
    await asyncio.wait_for(asyncio.wait([choose]), HANG_GUARD_S)
    speaker.let_go.set()
    await asyncio.wait_for(closing, HANG_GUARD_S)
    p.stop.set()
    await asyncio.wait_for(p.running, HANG_GUARD_S)

    assert s.lines.starting("commit.result start=clip")
    assert not s.lines.starting("later.started")
    assert not s.reasoning.side_streams[SCENE_TOOL]
    assert asyncio.all_tasks() == {asyncio.current_task()}


async def no_match(lead: MakeLead, state_dir: Path, **routes: object) -> Probing:
    confirm = asyncio.Event()
    p = await committing(
        lead,
        state_dir,
        scores=[MISSING] * 9 + [COVERED] * 6,
        score_gates=[confirm] * 6,
        replies=[],
        **routes,
    )
    p.last.set()
    await p.turn(5)
    confirm.set()
    await p.s.lines.until("commit.started start=policy why=fresh")
    return p


async def test_no_match_makes_a_fresh_call(lead: MakeLead, tmp_path: Path) -> None:
    p = await no_match(lead, tmp_path, **gated_routes())
    s = p.s
    await asyncio.wait_for(s.reasoning.sided(ROUTE_TOOL, 3), HANG_GUARD_S)
    closed = [stream.closed for stream in s.reasoning.side_streams[ROUTE_TOOL]]
    await p.close()

    assert "probe.start idea=policy" in s.lines.lines
    assert not s.lines.starting("commit.kept")
    assert sorted(s.lines.starting("commit.dropped")) == [
        "commit.dropped start=advantage",
        "commit.dropped start=clip",
    ]
    assert closed == [True, True, False]
    assert "Start: policy" in s.reasoning.side_prompts[ROUTE_TOOL][2].user_text.splitlines()
    assert s.loop._lesson.plan is None


async def test_a_kept_call_meets_the_commit_report(lead: MakeLead, tmp_path: Path) -> None:
    confirm = asyncio.Event()
    split = [COVERED] * 6 + [COVERED, MISSING, MISSING] + [COVERED] * 6
    p = await committing(
        lead,
        tmp_path,
        scores=split,
        score_gates=[confirm] * 6,
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
        replies=[],
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    p.last.set()
    await p.turn(5)
    confirm.set()
    await s.lines.until("commit.started start=clip why=mended")
    await p.close()

    assert "probe.start idea=clip" in s.lines.lines
    assert s.lines.starting("commit.kept") == ["commit.kept start=clip"]
    assert s.lines.starting("commit.started") == [
        "commit.started start=clip why=label",
        "commit.started start=advantage why=down",
        "commit.started start=clip why=mended",
    ]
    assert s.loop._lesson.plan is None
    assert not s.lines.starting("commit.adopted")


async def test_an_unfit_kept_route_logs_why(lead: MakeLead, tmp_path: Path) -> None:
    confirm = asyncio.Event()
    split = [COVERED] * 6 + [COVERED, MISSING, MISSING] + [COVERED] * 6
    p = await committing(
        lead,
        tmp_path,
        scores=split,
        score_gates=[confirm] * 6,
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
        replies=[],
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    p.last.set()
    await p.turn(5)
    confirm.set()
    await s.lines.until("commit.started start=clip why=mended")
    await p.close()

    assert s.lines.starting("route.unfit") == [
        (
            "route.unfit start=clip reason=brief "
            "fault='planner: error: clip is in the brief set, so the route must teach it brief, "
            "not full'"
        )
    ]


async def test_an_unfit_route_logs_no_run_the_learner_said(lead: MakeLead, tmp_path: Path) -> None:
    confirm = asyncio.Event()
    split = [COVERED] * 6 + [COVERED, MISSING, MISSING] + [COVERED] * 6
    p = await committing(
        lead,
        tmp_path,
        told("so the route must teach it brief"),
        scores=split,
        score_gates=[confirm] * 6,
        routes=[route_reply()] * 3,
        route_gates=[None, asyncio.Event(), None],
        replies=[],
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    p.last.set()
    await p.turn(5)
    await p.turn(6)
    confirm.set()
    await asyncio.wait_for(s.reasoning.sided(ROUTE_TOOL, 3), HANG_GUARD_S)
    await p.close()

    assert s.lines.starting("route.unfit") == [
        (
            "route.unfit start=clip reason=brief "
            "fault='planner: error: clip is in the brief set, <learner>, not full'"
        )
    ]
    assert routes_of(s, "clip")[-1].user_text.endswith(
        "Your previous call was rejected: planner: error: clip is in the brief set, so the route "
        f"must teach it brief, not full. Call {ROUTE_TOOL} again with the whole route and scene."
    )


async def test_an_unfit_kept_route_is_reasked_with_its_fault(
    lead: MakeLead, tmp_path: Path
) -> None:
    confirm = asyncio.Event()
    split = [COVERED] * 6 + [COVERED, MISSING, MISSING] + [COVERED] * 6
    p = await committing(
        lead,
        tmp_path,
        scores=split,
        score_gates=[confirm] * 6,
        routes=[route_reply(), route_reply(), route_reply(MENDED_ROUTE, BRIEF_CLIP)],
        route_gates=[None, asyncio.Event(), None],
        replies=[],
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    p.last.set()
    await p.turn(5)
    confirm.set()
    await s.lines.until("commit.adopted start=clip")
    await p.close()

    kept, mended = [prompt.user_text for prompt in routes_of(s, "clip")]
    (asked,) = [line for line in mended.splitlines() if "previous call was rejected" in line]
    assert "previous call was rejected" not in kept
    assert "clip is in the brief set, so the route must teach it brief, not full" in asked
    assert len(s.reasoning.side_prompts[ROUTE_TOOL]) == 3
    assert s.lines.starting("commit.started start=clip") == [
        "commit.started start=clip why=label",
        "commit.started start=clip why=mended",
    ]
    assert s.loop._lesson.route[0] == RouteEntry(idea="clip", depth="brief")


MENDED_ROUTE = depth_of(LEAD_ROUTE, "clip", "brief")
BRIEF_CLIP = lead_scene("clip", {1: "predict", 2: "check", 3: "explain_back"}, 3)
CLIP_WRONG = [COVERED] * 6 + [MISSING] * 6 + [COVERED] * 3
BASELINE_WRONG = [COVERED] * 6 + [MISSING] * 9


def queued(s: Lead) -> list[str]:
    return [scene.id for scene in s.loop._lesson.queued]


def script_heads(s: Lead) -> list[tuple[str, str]]:
    heads = []
    for prompt in s.reasoning.script_prompts:
        lines = prompt.user_text.splitlines()
        (previous,) = [line for line in lines if line.startswith("Previous scene: ")]
        (this,) = [line for line in lines if line.startswith("This scene: ")]
        heads.append((this.removeprefix("This scene: "), previous.removeprefix("Previous scene: ")))
    return heads


async def test_the_start_waits_for_a_probe_score_in_flight(lead: MakeLead, tmp_path: Path) -> None:
    baseline = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        scores=CLIP_WRONG,
        score_gates=[*[None] * 12, *[baseline] * 3],
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
    )
    s = p.s
    await s.lines.until("probe.scored idea=ratio")
    p.last.set()
    await p.turn(5)
    stopped = s.lines.starting("probe.stopped")
    started = s.lines.starting("probe.start")
    baseline.set()
    await s.lines.until("commit.adopted")
    await p.close()

    assert len(stopped) == 1
    assert started == []
    assert len(s.lines.starting("probe.scored idea=baseline status=solid")) == 1
    assert "probe.start idea=clip" in s.lines.lines
    assert s.loop._report.held == ["ratio"]
    assert "baseline" not in s.loop._report.unsettled
    assert s.loop._record.ideas["clip"].status == "partial"
    assert queued(s) == ["ratio-catch-up"]


async def test_scene_one_script_starts_before_a_catch_up_script(
    lead: MakeLead, tmp_path: Path
) -> None:
    route = asyncio.Event()
    catch_ups = {idea: catch_up_scene(VIEW, idea) for idea in ("ratio", "baseline")}
    p = await committing(
        lead,
        tmp_path,
        scores=BASELINE_WRONG,
        routes=[route_reply()] * 2,
        route_gates=[route, asyncio.Event()],
        scenes=[scene_reply(TRUST_SCENE), scene_reply(PPO_SCENE)],
        scripts=[scene_script(SCENE_ONE), scene_script(TRUST_SCENE)],
    )
    s = p.s
    await trust_turn(p)
    await s.lines.until("catch_up.queued idea=baseline")
    before = list(s.reasoning.script_prompts)
    route.set()
    await s.lines.until("later.result", 2)
    for scene_id in ("ratio-catch-up", "baseline-catch-up"):
        await scripted_scene(s, scene_id)
    await p.close()

    assert s.loop._report.held == ["ratio", "baseline"]
    assert before == []
    assert [scene.id for scene in s.loop._lesson.plan.scenes] == ["clip", "trust", "ppo"]
    heads = script_heads(s)
    assert heads[0] == (SCENE_ONE.title, "none; this scene opens the lesson")
    assert sorted(heads[1:]) == sorted(
        [
            (TRUST_SCENE.title, SCENE_ONE.title),
            *((catch_ups[idea].title, SCENE_ONE.title) for idea in catch_ups),
        ]
    )


async def test_scene_one_script_starts_at_the_route_with_nothing_ahead_of_it(
    lead: MakeLead, tmp_path: Path
) -> None:
    route = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        scores=BASELINE_WRONG,
        routes=[route_reply()] * 2,
        route_gates=[route, asyncio.Event()],
        scripts=[scene_script(SCENE_ONE)],
        script_gates=[asyncio.Event()],
    )
    s = p.s
    await trust_turn(p)
    await s.lines.until("catch_up.queued idea=baseline")
    before = list(s.reasoning.script_prompts)
    route.set()
    await s.lines.until("commit.adopted start=clip")
    await asyncio.wait_for(s.reasoning.scripted(1), HANG_GUARD_S)
    scripting = set(s.loop._lesson.scripting)
    await p.close()

    assert before == []
    assert queued(s) == ["ratio-catch-up", "baseline-catch-up"]
    assert script_heads(s) == [(SCENE_ONE.title, "none; this scene opens the lesson")]
    assert scripting == {"clip"}


async def test_no_scene_script_before_the_last_probe_answer(lead: MakeLead, tmp_path: Path) -> None:
    p = await committing(
        lead,
        tmp_path,
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
        scripts=[scene_script(SCENE_ONE)],
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    before = list(s.reasoning.script_prompts)
    p.last.set()
    await p.turn(5)
    await s.lines.until("commit.adopted start=clip")
    await asyncio.wait_for(s.reasoning.scripted(1), HANG_GUARD_S)
    await p.close()

    assert before == []
    assert not s.lines.starting("route.unfit")
    assert script_heads(s)[0] == (SCENE_ONE.title, "none; this scene opens the lesson")


async def test_route_and_catch_up_builds_receive_the_figures(
    lead: MakeLead, tmp_path: Path
) -> None:
    route = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        scores=CLIP_WRONG,
        routes=[route_reply()] * 2,
        route_gates=[route, asyncio.Event()],
        scene_gates=[asyncio.Event()],
    )
    s = p.s
    await s.lines.until("probe.scored idea=ratio")
    await trust_turn(p)
    await s.lines.until("catch_up.queued idea=ratio")
    route.set()
    await asyncio.wait_for(s.page.seen("lesson.scene", 2), HANG_GUARD_S)
    await p.close()

    calls = s.loop._build_scene.calls
    assert [call.scene.id for call in calls[:2]] == ["clip", "ratio-catch-up"]
    assert [call.figures for call in calls[:2]] == [core().figures, core().figures]
    assert core().figures


async def test_a_catch_up_builds_behind_the_window(lead: MakeLead, tmp_path: Path) -> None:
    route = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        scores=CLIP_WRONG,
        routes=[route_reply()] * 2,
        route_gates=[route, asyncio.Event()],
        scene_gates=[asyncio.Event()],
    )
    s = p.s
    await s.lines.until("probe.scored idea=ratio")
    await trust_turn(p)
    await s.lines.until("catch_up.queued idea=ratio")
    assert queued(s) == ["ratio-catch-up"]
    assert s.loop._lesson.committed == set()
    route.set()
    await asyncio.wait_for(s.page.seen("lesson.scene", 2), HANG_GUARD_S)
    await p.close()

    calls = s.loop._build_scene.calls
    assert [call.scene.id for call in calls[:2]] == ["clip", "ratio-catch-up"]
    assert calls[1].previous is None and calls[1].profile == PROFILE
    assert pushed(s.log)[:2] == ["clip", "ratio-catch-up"]
    assert s.loop._lesson.acked.scene == 0
    assert [scene.id for scene in s.loop._lesson.plan.scenes] == ["clip"]


async def test_the_commit_queues_only_held_catch_ups(lead: MakeLead, tmp_path: Path) -> None:
    p = await committing(lead, tmp_path, scores=CLIP_WRONG, **gated_routes())
    s = p.s
    await trust_turn(p)
    await s.lines.until("commit.kept start=clip")
    held = queued(s)
    await p.close()

    assert s.loop._record.ideas["clip"].status == "partial"
    assert not s.lines.starting("commit.adopted")
    assert held == ["ratio-catch-up"]


async def test_adoption_queues_no_catch_up_for_an_idea_the_route_teaches_in_full(
    lead: MakeLead, tmp_path: Path
) -> None:
    route = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        scores=CLIP_WRONG,
        routes=[route_reply()] * 2,
        route_gates=[route, asyncio.Event()],
    )
    s = p.s
    await trust_turn(p)
    await s.lines.until("commit.kept start=clip")
    route.set()
    await s.lines.until("commit.adopted")
    await p.close()

    assert s.loop._record.weak("clip")
    assert queued(s) == ["ratio-catch-up"]
    assert "catch_up.queued idea=clip" not in s.lines.lines


async def test_adoption_queues_weak_ideas_the_route_does_not_teach_in_full(
    lead: MakeLead, tmp_path: Path
) -> None:
    route = asyncio.Event()
    split = [COVERED] * 6 + [COVERED, MISSING, MISSING] + [MISSING] * 3 + [COVERED] * 3
    p = await committing(
        lead,
        tmp_path,
        scores=split,
        routes=[route_reply(), route_reply(), route_reply(MENDED_ROUTE, BRIEF_CLIP)],
        route_gates=[None, asyncio.Event(), route],
    )
    s = p.s
    await trust_turn(p)
    await s.lines.until("commit.started start=clip why=mended")
    kept = queued(s)
    route.set()
    await s.lines.until("commit.adopted")
    await p.close()

    assert s.lines.starting("commit.kept") == ["commit.kept start=clip"]
    assert s.loop._report.held == ["ratio"]
    assert s.loop._record.weak("clip")
    assert s.loop._lesson.route[0] == RouteEntry(idea="clip", depth="brief")
    assert kept == ["ratio-catch-up"]
    assert queued(s) == ["ratio-catch-up", "clip-catch-up"]


async def test_held_ideas_are_skipped_on_adoption(lead: MakeLead, tmp_path: Path) -> None:
    p = await committing(
        lead,
        tmp_path,
        scores=CLIP_WRONG,
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
    )
    s = p.s
    await s.lines.until("probe.scored idea=ratio")
    await trust_turn(p)
    await s.lines.until("commit.adopted")
    await p.close()

    assert s.loop._lesson.route == depth_of(LEAD_ROUTE, "ratio", "skip")
    assert s.loop._lesson.mode == "open"
    (adopted,) = s.lines.starting("commit.adopted")
    assert adopted == "commit.adopted start=clip route_minutes=13.0 mode=open"
    shown = [row[0] for row in rows(pushes(s)[-1])]
    assert shown == ["clip", "baseline", "trust", "ppo"]


async def test_a_start_among_the_first_two_ideas_logs_worked(
    lead: MakeLead, tmp_path: Path
) -> None:
    order = ["policy", "returns", "advantage", "ratio", "baseline", "trust", "clip", "ppo"]
    route = [RouteEntry(idea=idea, depth="full" if idea == "policy" else "brief") for idea in order]
    policy = route_reply(
        route, lead_scene("policy", {1: "predict", 2: "check", 5: "explain_back"}, 5)
    )
    p = await no_match(
        lead,
        tmp_path,
        routes=[route_reply(), route_reply(), policy],
        route_gates=[asyncio.Event(), asyncio.Event(), None],
    )
    s = p.s
    await s.lines.until("commit.adopted")
    await p.close()

    assert s.loop._probe.chain[:2] == ["policy", "returns"]
    assert s.loop._lesson.mode == "worked"
    (adopted,) = s.lines.starting("commit.adopted")
    assert adopted == "commit.adopted start=policy route_minutes=21.5 mode=worked"


async def test_the_prediction_is_voice_asked(lead: MakeLead, tmp_path: Path) -> None:
    p = await committing(lead, tmp_path, **gated_routes())
    s = p.s
    await trust_turn(p)
    await p.close()

    assert "probe.start idea=clip" in s.lines.lines
    (asked,) = [
        prompt
        for prompt in s.reasoning.voiced
        if prompt.system == ASK_PROMPT and ASK_KINDS["predict"] in prompt.user_text.splitlines()
    ]
    assert f"Pending question: {PREDICT}" in asked.user_text.splitlines()
    assert s.speaker.utterances[-1] == [*REACTION_CLAUSES, *clauses(PREDICT)]
    assert "question.asked turn_id=turn-7 kind=predict key=clip:1" in s.lines.lines
    assert ("clip", 1) in s.loop._lesson.asked
    assert cards(s)[-1] == (YOUR_PREDICTION, PREDICT)
    assert "Sure, or a guess?" not in " ".join(s.said())
    assert s.loop._phase == "predicting"


async def test_the_prediction_is_asked_at_commit(lead: MakeLead, tmp_path: Path) -> None:
    p = await committing(lead, tmp_path, **gated_routes())
    s = p.s
    await trust_turn(p)
    await p.close()

    assert "probe.start idea=clip" in s.lines.lines
    reaction = " ".join(REACTION_CLAUSES)
    assert " ".join(s.speaker.utterances[-1]) == f"{reaction} {PREDICT}"
    assert ("clip", 1) in s.loop._lesson.asked
    assert s.loop._phase == "predicting"
    assert [prompt.system for prompt in s.voice()] == [INTRO_PROMPT, *[PROBE_PROMPT] * 5]


async def test_a_prediction_cut_before_it_plays_is_asked_again(
    lead: MakeLead, tmp_path: Path
) -> None:
    clock = SetClock()
    p = await committing(
        lead,
        tmp_path,
        [SpeechStarted()],
        told(BARGE_WORDS),
        replies=[LEAD_DELTAS],
        clock=clock,
        speaker_for=BackloggedSpeaker,
        **gated_routes(),
    )
    s = p.s
    await trust_turn(p)
    assert ("clip", 1) in s.loop._lesson.asked
    await pull_past(s.source, p.gates[6])
    phase, cut = s.loop._phase, ("clip", 1) in s.loop._lesson.asked
    await turn_after(s.source, p.gates[7], "turn-8")
    await p.close()

    assert phase == "settling"
    assert not cut
    assert [prompt.system for prompt in s.voice()] == [
        INTRO_PROMPT,
        *[PROBE_PROMPT] * 5,
        LEAD_PROMPT,
    ]
    lead_words = " ".join(LEAD_CLAUSES)
    assert " ".join(s.speaker.utterances[-1]) == f"{lead_words} {PREDICT}"
    assert ("clip", 1) in s.loop._lesson.asked
    assert s.loop._phase == "predicting"
    assert not [text for text in s.said() if ask_text("clip", 1) in text]


async def waiting(
    lead: MakeLead,
    state_dir: Path,
    *later: list[InputEvent],
    replies: Sequence[list[str]] = (),
    scene: Scene = SCENE_ONE,
    **update: object,
) -> tuple[Probing, asyncio.Event]:
    route_gate = asyncio.Event()
    p = await committing(
        lead,
        state_dir,
        told(SECOND_ANSWER),
        told(LATER_WORDS),
        *later,
        routes=[route_reply(scene=scene)] * 2,
        route_gates=[route_gate, asyncio.Event()],
        replies=[PREDICTION_DELTAS, LEAD_DELTAS, *replies],
        **update,
    )
    await trust_turn(p)
    await p.turn(6)
    await p.turn(7)
    return p, route_gate


async def test_the_honest_wait_covers_scene_one(lead: MakeLead, tmp_path: Path) -> None:
    build = asyncio.Event()
    p, route_gate = await waiting(
        lead, tmp_path, scripts=[scene_script(SCENE_ONE)], build_gates=[build]
    )
    s = p.s
    assert s.speaker.utterances[7] == [*PREDICTION_CLAUSES, WAITED]
    assert s.speaker.utterances[8] == LEAD_CLAUSES
    assert [prompt.system for prompt in s.voice()][6:] == [LIVE_PROMPT, LEAD_PROMPT]
    assert s.lines.starting("lead.wait_line") == ["lead.wait_line kind=picture"]
    assert f"Pending question: {PREDICT}" in s.voice()[6].user_text
    assert s.loop._phase == "waiting"
    assert s.loop._lesson.predicted == {"clip"}
    before = len(pushes(s))
    assert pushes(s)[-1]["wait"] == "start"
    route_gate.set()
    await s.lines.until("lead.wait kind=picture", 2)
    assert not [text for text in s.said() if teach_text("clip", 1) in text]
    build.set()
    await s.lines.until("turn.spoken turn_id=turn-10")
    await p.close()

    after = [payload["wait"] for payload in pushes(s)[before:]]
    assert after[0] == "picture"
    assert after[-1] is None
    assert "start" not in after
    assert s.speaker.utterances[-1][:2] == [WAITED, teach_text("clip", 1)]
    assert s.lines.starting("step.live") == []
    assert STEP_PROMPT not in [prompt.system for prompt in s.reasoning.voiced]


async def test_scene_one_plays_once_built_ahead_of_a_held_catch_up(
    lead: MakeLead, tmp_path: Path
) -> None:
    build = asyncio.Event()
    p, route_gate = await waiting(
        lead,
        tmp_path,
        scores=[*CLIP_WRONG, *[COVERED] * 3],
        scripts=[scene_script(SCENE_ONE)],
        script_gates=[asyncio.Event()],
        build_gates=[build],
    )
    s = p.s
    route_gate.set()
    await s.lines.until("commit.adopted")
    held = [due.idea for due in s.loop._catch_ups_due]
    build.set()
    await s.lines.until("turn.spoken turn_id=turn-10")
    await p.close()

    assert held == ["ratio"]
    cues = [line for line in s.lines.lines if line.startswith(("lesson.cue", "catch_up.played"))]
    assert "kind=scene n=1" in cues[0]
    assert s.speaker.utterances[-1][0] == STEPPED


CHECKED_ONE = lead_scene("clip", {1: "predict", 2: "check", 5: "explain_back"}, 5)


async def test_a_built_scene_one_teaches_its_first_step_live_before_its_script(
    lead: MakeLead, tmp_path: Path
) -> None:
    p, route_gate = await waiting(
        lead,
        tmp_path,
        scene=CHECKED_ONE,
        scripts=[scene_script(CHECKED_ONE)],
        script_gates=[asyncio.Event()],
    )
    s = p.s
    route_gate.set()
    await s.lines.until("turn.spoken turn_id=turn-10")
    await p.close()

    built = s.lines.lines.index("scene.built scene_id=clip steps=5")
    after = [line for line in s.lines.lines[built:] if line.startswith(("lead.wait", "step."))]
    assert after == [
        "step.live turn_id=turn-10 scene_id=clip n=1 question=false",
        "step.live turn_id=turn-10 scene_id=clip n=2 question=true",
    ]
    assert not s.lines.starting("script.waiting")
    (taught,) = [prompt for prompt in s.reasoning.voiced if prompt.system == STEP_PROMPT]
    assert f"The step's teach line: {CHECKED_ONE.steps[0].teach}" in taught.user_text
    assert "- gamma in the run: 0.5" in taught.user_text.splitlines()
    assert s.speaker.utterances[-1] == [STEPPED, CHECKED_ONE.steps[1].ask]
    assert cued(s.log, s.speaker) == [(scene_cue(1, "clip"), STEPPED)]
    assert "question.asked turn_id=turn-10 kind=check key=clip:2" in s.lines.lines
    assert ("clip", 2) in s.loop._lesson.asked
    assert pushes(s)[-1]["wait"] is None


async def test_a_live_step_keeps_a_told_number_its_teach_line_carries(
    lead: MakeLead, tmp_path: Path
) -> None:
    carried = "Willing to pay four dollars a cup is what turns a passerby into demand."
    named = "The junction is where Rover turns."
    teach = "Paying four dollars a cup at the junction is what makes a passerby demand."
    steps = list(CHECKED_ONE.steps)
    steps[0] = steps[0].model_copy(update={"teach": teach})
    scene = CHECKED_ONE.model_copy(update={"steps": steps})
    p, route_gate = await waiting(
        lead,
        tmp_path,
        scene=scene,
        scripts=[scene_script(scene)],
        script_gates=[asyncio.Event()],
        voiced={STEP_PROMPT: [spoken_chunks([f"{carried} ", named])]},
    )
    s = p.s
    s.loop._told.details.extend(["four dollars", "junction"])
    route_gate.set()
    await s.lines.until("turn.spoken turn_id=turn-10")
    await p.close()

    assert s.speaker.utterances[-1][0] == carried
    assert not [text for text in s.said() if "junction" in text]
    assert s.lines.starting("said.cut turn_id=turn-10") == [
        "said.cut turn_id=turn-10 kind=retold terms=junction"
    ]


async def test_a_live_step_reads_the_scenes_earlier_lines_and_the_ideas_points(
    lead: MakeLead, tmp_path: Path
) -> None:
    script_gate, step_gate = asyncio.Event(), asyncio.Event()
    p, route_gate = await waiting(
        lead,
        tmp_path,
        scripts=[scene_script(SCENE_ONE)],
        script_gates=[script_gate],
        voiced_gates={STEP_PROMPT: [None, step_gate]},
    )
    s = p.s
    route_gate.set()
    await s.lines.until("step.live turn_id=turn-10 scene_id=clip n=2")
    await voiced_as(s, STEP_PROMPT, 2)
    first, second = [prompt for prompt in s.reasoning.voiced if prompt.system == STEP_PROMPT]
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        script_gate.set()
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    step_gate.set()
    await s.lines.until("turn.spoken turn_id=turn-10")
    await p.close()

    points = s.loop._core.idea("clip").expectations
    assert "earlier teach lines" not in first.user_text
    assert f"- {SCENE_ONE.steps[0].teach}" in second.user_text.splitlines()
    for prompt in (first, second):
        assert {f"- {point}" for point in points} <= set(prompt.user_text.splitlines())


async def test_a_step_taught_live_has_its_question_cut(lead: MakeLead, tmp_path: Path) -> None:
    asking = [f"{STEPPED} ", "What does it keep close to? ", "Each update stays small."]
    p, route_gate = await waiting(
        lead,
        tmp_path,
        scene=CHECKED_ONE,
        scripts=[scene_script(CHECKED_ONE)],
        script_gates=[asyncio.Event()],
        voiced={STEP_PROMPT: [spoken_chunks(asking)]},
    )
    s = p.s
    route_gate.set()
    await s.lines.until("turn.spoken turn_id=turn-10")
    await p.close()

    assert s.lines.starting("said.cut turn_id=turn-10") == [
        "said.cut turn_id=turn-10 kind=question"
    ]
    assert s.speaker.utterances[-1] == [
        STEPPED,
        "Each update stays small.",
        CHECKED_ONE.steps[1].ask,
    ]
    assert len([prompt for prompt in s.reasoning.voiced if prompt.system == STEP_PROMPT]) == 1


@pytest.mark.parametrize("live", [1, 2], ids=["after-step-one", "after-step-two"])
async def test_the_script_takes_the_steps_after_those_taught_live(
    lead: MakeLead, tmp_path: Path, live: int
) -> None:
    script_gate, step_gate = asyncio.Event(), asyncio.Event()
    p, route_gate = await waiting(
        lead,
        tmp_path,
        scripts=[scene_script(SCENE_ONE)],
        script_gates=[script_gate],
        voiced_gates={STEP_PROMPT: [*[None] * (live - 1), step_gate]},
    )
    s = p.s
    route_gate.set()
    await s.lines.until(f"step.live turn_id=turn-10 scene_id=clip n={live}")
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        script_gate.set()
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    step_gate.set()
    await s.lines.until("turn.spoken turn_id=turn-10")
    await p.close()

    scripted = [teach_text("clip", n) for n in range(live + 1, 5)] + [ask_text("clip", 5)]
    said = [STEPPED] * live + scripted
    assert s.speaker.utterances[-1] == said
    assert len(s.lines.starting("step.live")) == live
    assert not [text for text in s.said() if teach_text("clip", 1) in text]
    assert cued(s.log, s.speaker) == [
        (scene_cue(1, "clip"), said[0]),
        *((step_cue(n), said[n - 1]) for n in range(2, 5)),
    ]


async def test_a_hold_waiting_silently_after_its_wait_line_shows_thinking(
    lead: MakeLead, tmp_path: Path
) -> None:
    build = asyncio.Event()
    p, route_gate = await waiting(
        lead, tmp_path, scripts=[scene_script(SCENE_ONE)], build_gates=[build]
    )
    s = p.s
    before = len(states(s.log))
    route_gate.set()
    await s.lines.until("lead.wait_line kind=build")
    await asyncio.wait_for(s.page.seen("state", before + 3), HANG_GUARD_S)
    quiet = states(s.log)[before:]
    build.set()
    await s.lines.until("turn.spoken turn_id=turn-10")
    await p.close()

    assert quiet == ["thinking", "speaking", "thinking"]
    assert states(s.log)[before:] == ["thinking", "speaking", "thinking", "speaking", "listening"]
    assert s.speaker.utterances[-1][:2] == [WAITED, teach_text("clip", 1)]


async def test_speaking_is_sent_again_after_a_hush(lead: MakeLead, tmp_path: Path) -> None:
    build = asyncio.Event()
    timings: list[tuple[int, int]] = []
    p, route_gate = await waiting(
        lead,
        tmp_path,
        scripts=[scene_script(SCENE_ONE)],
        build_gates=[build],
        speaker_for=lambda log: FakeSpeaker(log, hold_at=1, timings=timings),
    )
    s = p.s
    before = len(states(s.log))
    route_gate.set()
    await s.lines.until("lead.wait_line kind=build")
    await asyncio.wait_for(s.page.seen("state", before + 3), HANG_GUARD_S)
    # the speaker times a clause by its place among all it has played, so only the next one leads
    timings.extend([*[(0, 0)] * len(s.speaker.chunks), (700, 0)])
    build.set()
    await s.lines.until("turn.spoken turn_id=turn-10")
    await p.close()

    sent_states = sent(s.log, "state")[before:]
    assert [(state["state"], state["lead_ms"]) for state in sent_states] == [
        ("thinking", 0),
        ("speaking", 0),
        ("thinking", 0),
        ("speaking", 700),
        ("listening", 0),
    ]
    again = s.log.index(("send_json", sent_states[3]))
    assert again < captioned(s.log, teach_text("clip", 1))


GO_ON_DELTAS = ["go_on"]
GO_ON_WORDS = "go on"


async def scripting_one(
    lead: MakeLead, state_dir: Path, *later: list[InputEvent], replies: Sequence[list[str]]
) -> tuple[Probing, asyncio.Event]:
    build_gate = asyncio.Event()
    p, route_gate = await waiting(
        lead,
        state_dir,
        *later,
        replies=replies,
        scripts=[scene_script(SCENE_ONE)],
        script_gates=[asyncio.Event()],
        build_gates=[build_gate],
    )
    s = p.s
    assert s.speaker.utterances[7] == [*PREDICTION_CLAUSES, WAITED]
    assert s.speaker.utterances[8] == LEAD_CLAUSES
    route_gate.set()
    await s.lines.until("scene.build scene_id=clip")
    return p, build_gate


async def test_a_go_on_while_scene_one_is_scripted_hears_one_more_holding_line(
    lead: MakeLead, tmp_path: Path
) -> None:
    p, build_gate = await scripting_one(lead, tmp_path, told(GO_ON_WORDS), replies=[GO_ON_DELTAS])
    s = p.s
    await p.turn(8)
    held = s.speaker.utterances[9]
    wait = pushes(s)[-1]["wait"]
    build_gate.set()
    await s.lines.until("turn.spoken turn_id=turn-11")
    await p.close()

    assert held == [WAITED]
    assert s.lines.starting("lead.wait_line") == ["lead.wait_line kind=picture"] * 2
    assert wait == "picture"
    assert s.speaker.utterances[-1][0] == STEPPED
    assert pushes(s)[-1]["wait"] is None


GO_ON_LINE = ["go_on\n", "The robot shifts its weight forward. ", "Its front foot lands first."]
GO_ON_CLAUSES = ["The robot shifts its weight forward.", "Its front foot lands first."]


async def test_a_go_on_while_holding_is_one_lead_call(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await waiting(lead, tmp_path, told(GO_ON_WORDS), replies=[GO_ON_LINE])
    s = p.s
    waits = [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT)
    await p.turn(8)
    await p.close()

    asked = [prompt for prompt in s.voice() if prompt.system == LEAD_PROMPT][-1]
    lines = asked.user_text.splitlines()
    titles = {idea.id: idea.title for idea in VIEW.ideas}
    head = "The lesson teaches these after it, in this order; never teach one now:"
    assert "holding: true" in lines
    assert f"The idea the lesson comes to next: {titles['clip']}" in lines
    assert lines[lines.index(head) + 1] == f"- {titles['ppo']}"
    assert f"- {WAITED}" in lines
    assert s.speaker.utterances[9] == GO_ON_CLAUSES
    assert [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT) == waits
    assert s.loop._wait_lines == [WAITED, " ".join(GO_ON_CLAUSES)]
    assert s.lines.starting("lead.wait_line") == ["lead.wait_line kind=picture"]


async def test_a_silent_go_on_still_gets_the_wait_line(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await waiting(lead, tmp_path, told(GO_ON_WORDS), replies=[GO_ON_DELTAS])
    s = p.s
    waits = [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT)
    await p.turn(8)
    await p.close()

    assert [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT) == waits + 1
    assert s.speaker.utterances[9] == [WAITED]
    assert s.loop._wait_lines == [WAITED, WAITED]
    assert s.lines.starting("lead.wait_line") == ["lead.wait_line kind=picture"] * 2


async def test_coming_falls_back_to_the_probe_chain(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await waiting(lead, tmp_path)
    s = p.s
    chain, route = list(s.loop._probe.chain), s.loop._lesson.route
    at_clip = s.loop._coming()
    s.loop._start = chain[1]
    at_second = s.loop._coming()
    await p.close()

    titles = {idea.id: idea.title for idea in VIEW.ideas}
    assert route is None
    assert chain == ["policy", "returns", "advantage", "clip", "ppo"]
    points = {idea.id: tuple(idea.expectations) for idea in VIEW.ideas}
    assert at_clip == Coming(titles["clip"], (titles["ppo"],), (), points["clip"])
    assert at_second == Coming(
        titles["returns"], tuple(titles[idea] for idea in chain[2:]), (), points["returns"]
    )


async def test_the_waited_lines_survive_the_route(lead: MakeLead, tmp_path: Path) -> None:
    p, build_gate = await scripting_one(lead, tmp_path, told(GO_ON_WORDS), replies=[GO_ON_DELTAS])
    s = p.s
    kept, voiced = list(s.loop._wait_lines), s.loop._wait_voiced()
    await p.turn(8)
    wait = [prompt for prompt in s.reasoning.voiced if prompt.system == WAIT_PROMPT][-1]
    build_gate.set()
    await s.lines.until("turn.spoken turn_id=turn-11")
    await p.close()

    published = [line for line in s.lines.lines if line.startswith("lead.wait kind=")]
    (adopted,) = s.lines.starting("commit.adopted")
    assert published[:2] == ["lead.wait kind=start", "lead.wait kind=picture"]
    assert s.lines.lines.index(adopted) < s.lines.lines.index("lead.wait kind=picture")
    assert kept == [WAITED]
    assert voiced == "picture"
    assert f"- {WAITED}" in wait.user_text.splitlines()
    assert s.loop._wait_voiced() is None
    assert s.loop._wait_lines == []


async def test_a_go_on_to_the_prediction_while_scene_one_is_scripted_names_the_first_picture(
    lead: MakeLead, tmp_path: Path
) -> None:
    confirm = asyncio.Event()
    build_gate = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        told(LATER_WORDS),
        told(GO_ON_WORDS),
        score_gates=[confirm] * 6,
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
        scripts=[scene_script(SCENE_ONE)],
        script_gates=[asyncio.Event()],
        build_gates=[build_gate],
        replies=[LEAD_DELTAS, GO_ON_DELTAS, LEAD_DELTAS],
    )
    s = p.s
    p.last.set()
    await p.turn(5)
    await p.turn(6)
    settled = s.loop._phase
    confirm.set()
    await s.lines.until("turn.spoken turn_id=turn-9")
    await s.lines.until("scene.build scene_id=clip")
    asked = s.loop._phase
    await turn_after(s.source, p.gates[7], "turn-10")
    silent = s.speaker.utterances[9]
    wait = pushes(s)[-1]["wait"]
    build_gate.set()
    await s.lines.until("turn.spoken turn_id=turn-11")
    await p.close()

    assert settled == "settling"
    assert s.speaker.utterances[6] == REACTION_CLAUSES
    assert s.speaker.utterances[7] == LEAD_CLAUSES
    assert s.speaker.utterances[8] == clauses(PREDICT)
    assert asked == "predicting"
    assert "lead.phase from=predicting to=waiting" in s.lines.lines
    assert silent == [*LEAD_CLAUSES, WAITED]
    assert s.lines.starting("lead.wait_line")[-1] == "lead.wait_line kind=picture"
    assert wait == "picture"
    assert s.speaker.utterances[-1][0] == STEPPED


async def test_a_silent_turn_in_the_wait_hears_no_wait_line(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await scripting_one(
        lead,
        tmp_path,
        told(LATER_WORDS),
        told(LATER_WORDS),
        replies=[["other\n"], ["other\n"]],
    )
    s = p.s
    await p.turn(8)
    await p.turn(9)
    await p.close()

    assert s.speaker.utterances[9:] == [[], []]
    assert s.lines.starting("lead.wait_line") == ["lead.wait_line kind=picture"]


async def test_a_turn_that_spoke_in_the_wait_adds_no_second_line(
    lead: MakeLead, tmp_path: Path
) -> None:
    p, _ = await scripting_one(
        lead,
        tmp_path,
        told(LATER_WORDS),
        told(LATER_WORDS),
        replies=[LEAD_DELTAS, LEAD_DELTAS],
    )
    s = p.s
    await p.turn(8)
    await p.turn(9)
    await p.close()

    assert s.speaker.utterances[9:] == [LEAD_CLAUSES, LEAD_CLAUSES]


async def test_the_start_wait_line_is_never_spoken_in_the_waiting_phase(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p, _ = await waiting(
        lead,
        tmp_path,
        told(GO_ON_WORDS),
        [SpeechStarted()],
        replies=[GO_ON_DELTAS],
        clock=timeline,
        pump_pace=timeline.pace,
    )
    s = p.s
    phase = s.loop._phase
    waits = [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT)
    await p.turn(8)
    silent = [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT)
    timeline.advance(await long_wait_due(timeline))
    await s.lines.until("turn.spoken turn_id=turn-11")
    await pull_past(s.source, p.gates[9])
    await p.close()

    assert phase == "waiting"
    assert silent == waits + 1
    assert s.speaker.utterances[-1] == [WAITED]
    assert "lead.wait_line kind=start" not in s.lines.lines
    assert s.lines.starting("lead.wait_line") == ["lead.wait_line kind=picture"] * 3


async def test_a_learner_line_in_the_waiting_phase_gets_a_reply_not_a_wait_line(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await committing(
        lead,
        tmp_path,
        told(SECOND_ANSWER),
        told(LATER_WORDS),
        routes=[route_reply()] * 2,
        route_gates=[asyncio.Event(), asyncio.Event()],
        replies=[GO_ON_DELTAS, LEAD_DELTAS, LEAD_DELTAS],
    )
    s = p.s
    await trust_turn(p)
    await p.turn(6)
    phase = s.loop._phase
    replied = s.voice()[-1]
    await p.turn(7)
    await p.close()

    assert phase == "waiting"
    assert replied.system == LEAD_PROMPT
    assert replied.user_text.endswith(f"The learner now says: {SECOND_ANSWER}")
    assert s.speaker.utterances[7][: len(LEAD_CLAUSES)] == LEAD_CLAUSES
    assert s.speaker.utterances[8] == LEAD_CLAUSES
    assert "lead.wait_line kind=start" not in s.lines.lines


async def test_entering_the_wait_after_scene_one_is_planned_pushes_the_first_picture(
    lead: MakeLead, tmp_path: Path
) -> None:
    build_gate = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        told(GO_ON_WORDS),
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
        scripts=[scene_script(SCENE_ONE)],
        script_gates=[asyncio.Event()],
        build_gates=[build_gate],
        replies=[GO_ON_DELTAS, LEAD_DELTAS],
    )
    s = p.s
    await trust_turn(p)
    await s.lines.until("commit.adopted")
    before = (await s.page.state_where(lambda payload: bool(payload["scenes"])))["wait"]
    await p.turn(6)
    entered = pushes(s)[-1]["wait"]
    build_gate.set()
    await s.lines.until("turn.spoken turn_id=turn-9")
    await p.close()

    assert before is None
    assert entered == "picture"
    assert s.speaker.utterances[7] == [*LEAD_CLAUSES, WAITED]
    assert s.speaker.utterances[-1][0] == STEPPED


async def test_a_silent_turn_after_scene_one_is_scripted_adds_nothing(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await committing(
        lead,
        tmp_path,
        told(GO_ON_WORDS),
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
        scripts=[scene_script(SCENE_ONE)],
        replies=[GO_ON_DELTAS],
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        await trust_turn(p)
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await p.turn(6)
    await s.lines.until("turn.spoken turn_id=turn-9")
    await p.close()

    assert "lead.phase from=predicting to=waiting" in s.lines.lines
    assert WAIT_PROMPT not in [prompt.system for prompt in s.reasoning.voiced]
    assert s.speaker.utterances[-1][0] == teach_text("clip", 1)
    assert s.loop._phase == "teaching"


async def test_an_empty_orientation_is_asked_once_more(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await waiting(lead, tmp_path, voiced={WAIT_PROMPT: [[], spoken_chunks([WAITED])]})
    await p.close()

    s = p.s
    assert [prompt.system for prompt in s.voice()][6:] == [LIVE_PROMPT, LEAD_PROMPT]
    first, second = [prompt for prompt in s.reasoning.voiced if prompt.system == WAIT_PROMPT]
    assert first == second
    assert s.lines.starting("reply.retried") == ["reply.retried turn_id=turn-8 n=1 why=empty"]
    retried = s.lines.lines.index("reply.retried turn_id=turn-8 n=1 why=empty")
    assert s.lines.lines.index("lead.wait_line kind=picture") < retried
    assert s.speaker.utterances[7] == [*PREDICTION_CLAUSES, WAITED]


async def test_an_orientation_empty_twice_ends_as_today(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await waiting(lead, tmp_path, voiced={WAIT_PROMPT: [[], [], spoken_chunks([WAITED])]})
    await p.close()

    s = p.s
    assert [prompt.system for prompt in s.voice()][6:] == [LIVE_PROMPT, LEAD_PROMPT]
    assert [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT) == 3
    assert s.lines.starting("reply.retried") == [
        "reply.retried turn_id=turn-8 n=1 why=empty",
        "reply.retried turn_id=turn-8 n=2 why=empty",
    ]
    assert s.speaker.utterances[7] == [*PREDICTION_CLAUSES, WAITED]
    assert s.speaker.utterances[8] == LEAD_CLAUSES


async def test_a_wait_line_about_the_screen_is_refused_before_speech(
    lead: MakeLead, tmp_path: Path
) -> None:
    screen = spoken_chunks(["Stay with me, the picture ", "is coming into view now."])
    p, _ = await waiting(lead, tmp_path, voiced={WAIT_PROMPT: [screen, spoken_chunks([WAITED])]})
    await p.close()

    s = p.s
    assert [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT) == 2
    assert s.lines.starting("said.screen") == ["said.screen turn_id=turn-8"]
    assert s.speaker.utterances[7] == [*PREDICTION_CLAUSES, WAITED]
    assert not [text for text in s.said() if "picture" in text]

    taught = "The robot leans its weight forward. "
    tail = spoken_chunks([taught, "Look at the ", "screen while it draws."])
    p, _ = await waiting(lead, tmp_path / "tail", voiced={WAIT_PROMPT: [tail]})
    await p.close()

    s = p.s
    assert [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT) == 1
    assert s.lines.starting("said.screen") == ["said.screen turn_id=turn-8"]
    assert " ".join(s.speaker.utterances[7]).endswith(taught.strip())


async def test_a_go_on_wait_line_is_screen_checked(lead: MakeLead, tmp_path: Path) -> None:
    looking = spoken_chunks(["You are looking at two piles of slips ", "sitting side by side."])
    p, _ = await waiting(
        lead,
        tmp_path,
        told(GO_ON_WORDS),
        replies=[GO_ON_DELTAS],
        voiced={WAIT_PROMPT: [spoken_chunks([WAITED]), looking, spoken_chunks([WAITED])]},
    )
    s = p.s
    await p.turn(8)
    await p.close()

    assert [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT) == 3
    assert s.lines.starting("said.screen") == ["said.screen turn_id=turn-10"]
    assert s.speaker.utterances[9] == [WAITED]
    assert not [text for text in s.said() if "looking" in text]

    screen = ["other\n", "You are looking at two piles ", "side by side. "]
    p, _ = await waiting(lead, tmp_path / "reply", told(LATER_WORDS), replies=[screen, LEAD_DELTAS])
    s = p.s
    await p.turn(8)
    await p.close()

    assert s.lines.starting("said.screen") == ["said.screen turn_id=turn-10"]
    assert s.speaker.utterances[9] == LEAD_CLAUSES
    assert not [text for text in s.said() if "looking" in text]


async def test_a_line_refused_for_the_screen_is_asked_again_with_the_screen_cut(
    lead: MakeLead, tmp_path: Path
) -> None:
    screen = spoken_chunks(["Stay with me, the picture ", "is coming into view now."])
    p, _ = await waiting(lead, tmp_path, voiced={WAIT_PROMPT: [screen, spoken_chunks([WAITED])]})
    await p.close()

    s = p.s
    first, second = [prompt for prompt in s.reasoning.voiced if prompt.system == WAIT_PROMPT]
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('screen', ())])}"
    assert s.speaker.utterances[7] == [*PREDICTION_CLAUSES, WAITED]

    looking = ["other\n", "You are looking at two piles ", "side by side. "]
    p, _ = await waiting(
        lead, tmp_path / "reply", told(LATER_WORDS), replies=[looking, LEAD_DELTAS]
    )
    s = p.s
    await p.turn(8)
    await p.close()

    first, second = [prompt for prompt in s.voice() if prompt.system == LEAD_PROMPT][-2:]
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('screen', ())])}"
    assert s.speaker.utterances[9] == LEAD_CLAUSES


async def test_reply_cut_counts_chars_after_tags_are_stripped(
    lead: MakeLead, tmp_path: Path
) -> None:
    screen = ["You are looking at two piles ", "on the screen, other: side by side. "]
    p, _ = await waiting(lead, tmp_path, told(LATER_WORDS), replies=[screen, LEAD_DELTAS])
    s = p.s
    await p.turn(8)
    await p.close()

    assert s.lines.starting("said.screen") == ["said.screen turn_id=turn-10"]
    assert s.lines.starting("reply.cut turn_id=turn-10") == [
        f"reply.cut turn_id=turn-10 chars={len(''.join(screen))}"
    ]
    assert s.speaker.utterances[9] == LEAD_CLAUSES


async def test_go_on_wait_lines_get_the_coming_scene_idea(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await scripting_one(
        lead, tmp_path, told(GO_ON_WORDS), told(GO_ON_WORDS), replies=[GO_ON_DELTAS] * 2
    )
    s = p.s
    await p.turn(8)
    await p.turn(9)
    await p.close()

    waits = [
        prompt.user_text.splitlines()
        for prompt in s.reasoning.voiced
        if prompt.system == WAIT_PROMPT
    ]
    later = ["The probability ratio", "A baseline cuts the noise", "Staying in a trust region"]
    head = "The lesson teaches these after it, in this order; never teach one now:"
    assert s.speaker.utterances[9:] == [[WAITED], [WAITED]]
    assert len(waits) == 3
    for lines in waits[1:]:
        assert "The idea the lesson comes to next: Clipping the ratio" in lines
        assert lines[lines.index(head) + 1 : lines.index(head) + 4] == [f"- {t}" for t in later]
    assert waits[1].count(f"- {WAITED}") == 1
    assert waits[2].count(f"- {WAITED}") == 2
    assert s.lines.starting("lead.wait_line") == ["lead.wait_line kind=picture"] * 3


async def test_a_mid_lesson_hold_names_the_scene_it_waits_for(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await checking(lead, tmp_path)
    s = p.s
    lesson = s.loop._lesson
    playing = (lesson.position().scene, lesson.current().id)
    ahead = s.loop._coming()
    lesson.insert("advantage", catch_up_scene(s.loop._view, "advantage"))
    caught = s.loop._coming()
    await p.close()

    titles = {idea.id: idea.title for idea in VIEW.ideas}
    assert playing == (1, "clip")
    assert ahead == Coming(
        titles["ratio"],
        tuple(titles[i] for i in ("baseline", "trust", "ppo")),
        tuple(step.teach for step in RATIO_SCENE.steps),
        tuple(VIEW.idea("ratio").expectations),
    )
    assert caught == Coming(
        titles["advantage"],
        tuple(titles[i] for i in ("ratio", "baseline", "trust", "ppo")),
        tuple(step.teach for step in catch_up_scene(VIEW, "advantage").steps),
        tuple(VIEW.idea("advantage").expectations),
    )


async def test_a_reply_before_an_orientation_is_spoken_while_it_runs(
    lead: MakeLead, tmp_path: Path
) -> None:
    gate = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        told(SECOND_ANSWER),
        told(LATER_WORDS),
        routes=[route_reply()] * 2,
        route_gates=[asyncio.Event(), asyncio.Event()],
        replies=[PREDICTION_DELTAS, LEAD_DELTAS],
        voiced_gates={WAIT_PROMPT: [gate]},
    )
    s = p.s
    await trust_turn(p)
    await pull_past(s.source, p.gates[6])
    turn = turn_task("turn-8")
    await s.lines.until("lead.wait_line kind=picture")
    await asyncio.wait_for(s.reasoning.voiced_streams[-1].held.wait(), HANG_GUARD_S)
    await handed(s, 7, PREDICTION_CLAUSES)
    gate.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    await p.turn(7)
    await p.close()

    assert s.speaker.utterances[7] == [*PREDICTION_CLAUSES, WAITED]


async def teaching_from(
    lead: MakeLead, state_dir: Path, *later: list[InputEvent], **update: object
) -> Probing:
    p = await committing(
        lead,
        state_dir,
        told(SECOND_ANSWER),
        *later,
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
        scripts=[scene_script(SCENE_ONE), scene_script(RATIO_SCENE)],
        replies=[PREDICTION_DELTAS, RIGHT_DELTAS],
        **update,
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        await trust_turn(p)
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await p.turn(6)
    await s.lines.until("turn.spoken turn_id=turn-9")
    return p


async def test_scene_one_opens_without_re_asking(lead: MakeLead, tmp_path: Path) -> None:
    p = await teaching_from(lead, tmp_path)
    s = p.s
    await p.close()

    history = s.loop._transcript.history(before="none")
    assert [m.content for m in history if m.role == "user"][-1] == OPENING_TEXT
    assert cued(s.log, s.speaker)[0] == (scene_cue(1, "clip"), teach_text("clip", 1))
    opening = s.speaker.utterances[-1]
    assert opening[0] == teach_text("clip", 1)
    assert opening[-1] == ask_text("clip", 5)
    assert not [text for text in s.said() if ask_text("clip", 1) in text]
    assert s.loop._phase == "teaching"


async def test_an_adopted_scene_one_waits_for_teaching(lead: MakeLead, tmp_path: Path) -> None:
    p = await teaching_from(lead, tmp_path)
    s = p.s
    await p.close()

    adopted = s.lines.lines.index("commit.adopted start=clip route_minutes=15.5 mode=open")
    assert adopted < s.lines.lines.index(next(iter(s.lines.starting("turn.spoken turn_id=turn-8"))))
    assert [prompt.system for prompt in s.voice()] == [
        INTRO_PROMPT,
        *[PROBE_PROMPT] * 5,
        LIVE_PROMPT,
    ]
    assert s.speaker.utterances[7] == PREDICTION_CLAUSES
    assert len(scene_cues(s.log)) == 1
    opening = set(s.speaker.utterances[-1])
    assert all(text in opening for _, text in cued(s.log, s.speaker))
    assert s.loop._lesson.predicted == {"clip"}


async def test_scene_two_starts_when_scene_one_is_written(lead: MakeLead, tmp_path: Path) -> None:
    route_gate = asyncio.Event()
    p = await committing(
        lead, tmp_path, routes=[route_reply()] * 2, route_gates=[route_gate, asyncio.Event()]
    )
    s = p.s
    await trust_turn(p)
    called = list(s.reasoning.side_prompts[SCENE_TOOL])
    route_gate.set()
    await asyncio.wait_for(s.reasoning.sided(SCENE_TOOL, 1), HANG_GUARD_S)
    await p.close()

    assert called == []
    (prompt,) = s.reasoning.side_prompts[SCENE_TOOL]
    assert "Next idea: ratio (depth brief; threshold no; unsettled no)" in prompt.user_text
    assert s.lines.starting("later.started") == ["later.started idea=ratio"]
    assert s.loop._lesson.predicted == set()


async def test_a_later_call_follows_each_written_scene(lead: MakeLead, tmp_path: Path) -> None:
    released = [asyncio.Event() for _ in range(4)]
    p = await committing(
        lead,
        tmp_path,
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
        scenes=[
            scene_reply(each) for each in (RATIO_SCENE, BASELINE_SCENE, TRUST_SCENE, PPO_SCENE)
        ],
        scene_gates=released,
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    await trust_turn(p)
    for n, gate in enumerate(released, start=1):
        await asyncio.wait_for(s.reasoning.sided(SCENE_TOOL, n), HANG_GUARD_S)
        gate.set()
    await s.lines.until("later.result idea=ppo")
    await p.close()

    assert s.lines.starting("later.started") == [
        f"later.started idea={idea}" for idea in ("ratio", "baseline", "trust", "ppo")
    ]
    assert [scene.id for scene in s.loop._lesson.plan.scenes] == [
        "clip",
        "ratio",
        "baseline",
        "trust",
        "ppo",
    ]
    assert len(s.reasoning.side_prompts[SCENE_TOOL]) == 4
    assert s.loop._lesson.next_idea() is None
    trust = s.reasoning.side_prompts[SCENE_TOOL][2].user_text
    assert "Next idea: trust (depth brief; threshold no; unsettled yes)" in trust
    assert s.loop._lesson.position().scene == 0
    for line in s.lines.starting("later.result"):
        assert re.fullmatch(r"later\.result idea=\w+ ms=\d+ attempts=1", line)


def pieced(built: BuiltScene, *pieces: tuple[str, str | None]) -> BuiltScene:
    first = built.data.objects[0]
    objects = [
        first.model_copy(update={"name": f"piece{n}", "kind": kind, "pattern": pattern})
        for n, (kind, pattern) in enumerate(pieces)
    ]
    return built.model_copy(update={"data": built.data.model_copy(update={"objects": objects})})


async def test_the_shown_pieces_come_from_reached_scenes(lead: MakeLead, tmp_path: Path) -> None:
    ratio = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
        scenes=[scene_reply(RATIO_SCENE), scene_reply(BASELINE_SCENE)],
        scene_gates=[ratio, asyncio.Event()],
    )
    s = p.s
    await trust_turn(p)
    await asyncio.wait_for(s.reasoning.sided(SCENE_TOOL, 1), HANG_GUARD_S)
    await s.lines.until("scene.built scene_id=clip")
    lesson = s.loop._lesson
    lesson.built["clip"] = pieced(
        lesson.built["clip"],
        ("table", None),
        ("bars", None),
        ("bars", None),
        ("prose", "curve_descent"),
    )
    lesson.built["ratio"] = pieced(built_scene("ratio"), ("timeline", None))
    lesson.acked = Cursor(scene=1, step=1)
    ratio.set()
    await asyncio.wait_for(s.reasoning.sided(SCENE_TOOL, 2), HANG_GUARD_S)
    await p.close()

    assert [scene.id for scene in lesson.plan.scenes] == ["clip", "ratio"]
    assert (
        "Pieces already shown this lesson: table, bars, prose, curve_descent" in scene_inputs(s)[1]
    )


async def test_a_retried_scene_sees_pieces_shown_since(lead: MakeLead, tmp_path: Path) -> None:
    refused = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
        scenes=[scene_reply(LONG_RATIO), scene_reply(RATIO_SCENE)],
        scene_gates=[refused, asyncio.Event()],
    )
    s = p.s
    await trust_turn(p)
    await asyncio.wait_for(s.reasoning.sided(SCENE_TOOL, 1), HANG_GUARD_S)
    await s.lines.until("scene.built scene_id=clip")
    lesson = s.loop._lesson
    lesson.built["clip"] = pieced(lesson.built["clip"], ("table", None), ("prose", "curve_descent"))
    lesson.acked = Cursor(scene=1, step=1)
    refused.set()
    await asyncio.wait_for(s.reasoning.sided(SCENE_TOOL, 2), HANG_GUARD_S)
    await p.close()

    first, retry = scene_inputs(s)
    assert s.lines.starting("later.attempt_failed") == [LONG_RATIO_FAILED.format(1)]
    assert "Pieces already shown this lesson: none" in first
    assert "Pieces already shown this lesson: table, prose, curve_descent" in retry


async def test_route_rows_fill_the_outline(lead: MakeLead, tmp_path: Path) -> None:
    revised = depth_of(LEAD_ROUTE, "baseline", "skip")
    gate = asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
        scenes=[scene_reply(RATIO_SCENE, revised)],
        scene_gates=[gate],
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    await trust_turn(p)
    first = await s.page.state_where(lambda payload: bool(payload["scenes"]))
    gate.set()
    later = await s.page.state_where(lambda payload: len(payload["scenes"]) == 4)
    await p.close()

    def title(idea: str) -> str:
        return VIEW.idea(idea).title

    assert [row[:2] for row in rows(first)] == [
        ("clip", "All about clip"),
        ("ratio", title("ratio")),
        ("baseline", title("baseline")),
        ("trust", title("trust")),
        ("ppo", title("ppo")),
    ]
    assert [row[2] for row in rows(first)[1:]] == ["planned"] * 4
    assert [row[:2] for row in rows(later)] == [
        ("clip", "All about clip"),
        ("ratio", title("ratio")),
        ("trust", title("trust")),
        ("ppo", title("ppo")),
    ]
    assert s.loop._lesson.route == revised


async def test_held_ideas_stay_skipped_in_a_revised_route(lead: MakeLead, tmp_path: Path) -> None:
    ratio_late = [LEAD_ROUTE[0], LEAD_ROUTE[2], LEAD_ROUTE[1], *LEAD_ROUTE[3:]]
    p = await committing(
        lead,
        tmp_path,
        scores=CLIP_WRONG,
        routes=[route_reply(ratio_late)] * 2,
        route_gates=[None, asyncio.Event()],
        scenes=[scene_reply(BASELINE_SCENE, ratio_late), scene_reply(TRUST_SCENE)],
        scene_gates=[None, asyncio.Event()],
    )
    s = p.s
    await s.lines.until("probe.scored idea=ratio")
    await trust_turn(p)
    await s.lines.until("later.result idea=baseline")
    await p.close()

    assert s.loop._lesson.route == depth_of(ratio_late, "ratio", "skip")
    assert s.lines.starting("later.started") == [
        "later.started idea=baseline",
        "later.started idea=trust",
    ]
    shown = [row[0] for row in rows(pushes(s)[-1])]
    assert shown == ["clip", "baseline", "trust", "ppo"]


async def test_a_refused_commit_is_retried_until_valid(lead: MakeLead, tmp_path: Path) -> None:
    opens_on_ratio = [LEAD_ROUTE[1], LEAD_ROUTE[0], *LEAD_ROUTE[2:]]
    lacks_advantage = LEAD_ROUTE[:-1]
    doubled = [*LEAD_ROUTE, LEAD_ROUTE[1]]
    first, third, fourth = asyncio.Event(), asyncio.Event(), asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        told(SECOND_ANSWER),
        routes=[
            route_reply(opens_on_ratio),
            route_reply(),
            route_reply(lacks_advantage),
            route_reply(doubled),
            route_reply(),
        ],
        route_gates=[first, asyncio.Event(), None, third, fourth],
        replies=[PREDICTION_DELTAS],
    )
    s = p.s
    first.set()
    await s.lines.until("commit.attempt_failed start=clip", 2)
    await trust_turn(p)
    await p.turn(6)
    third.set()
    await s.lines.until("commit.attempt_failed start=clip", 3)
    await asyncio.wait_for(s.reasoning.sided(ROUTE_TOOL, 5), HANG_GUARD_S)
    phase, plan = s.loop._phase, s.loop._lesson.plan
    fourth.set()
    await s.lines.until("commit.adopted")
    await p.close()

    assert phase == "waiting"
    assert plan is None
    faults = [
        route_fault(VIEW, r, "clip", [], None, None)
        for r in (opens_on_ratio, lacks_advantage, doubled)
    ]
    assert s.lines.starting("commit.attempt_failed") == [
        f"commit.attempt_failed start=clip attempt={n} reason=refused fault={fault!r}"
        for n, fault in enumerate(faults, start=1)
    ]
    clip = routes_of(s, "clip")
    assert len(clip) == 4
    assert not clip[0].user_text.endswith("whole route and scene.")
    for prompt, fault in zip(clip[1:], faults):
        assert prompt.user_text.endswith(
            f"Your previous call was rejected: {fault}. "
            f"Call {ROUTE_TOOL} again with the whole route and scene."
        )
    (result,) = s.lines.starting("commit.result")
    assert re.fullmatch(r"commit\.result start=clip ms=\d+ attempts=4", result)
    assert not [line for line in s.lines.lines if "why=fresh" in line]
    assert s.loop._phase == "waiting"

    raised = await no_match(
        lead,
        tmp_path / "raised",
        routes=[route_reply(), route_reply(), UPSTREAM],
        route_gates=[asyncio.Event(), asyncio.Event()],
    )
    await asyncio.wait_for(raised.s.reasoning.sided(ROUTE_TOOL, 4), HANG_GUARD_S)
    await raised.close()

    assert raised.s.lines.starting("commit.attempt_failed") == [
        "commit.attempt_failed start=policy attempt=1 reason=call fault='the call failed: APIError'"
    ]
    assert raised.s.pace.waits == [2.0]
    assert len(routes_of(raised.s, "policy")) == 2


async def test_a_failed_plan_attempt_never_logs_the_learner(
    lead: MakeLead, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    line = "my cousin Zephyrine bakes quince tarts for a living"
    p = await committing(
        lead,
        tmp_path,
        told(line),
        routes=[route_reply(LEAD_ROUTE[:-1]), route_reply(), route_reply()],
        route_gates=[None, asyncio.Event()],
        scenes=[scene_reply(LONG_RATIO), scene_reply(RATIO_SCENE)],
        scene_gates=[None, asyncio.Event()],
        replies=[PREDICTION_DELTAS],
        goal=line,
    )
    s = p.s
    await s.lines.until("commit.attempt_failed start=clip")
    await trust_turn(p)
    await p.turn(6)
    await s.lines.until("later.attempt_failed idea=ratio")
    await p.close()

    assert f"Learner's goal: {line}" in routes_of(s, "clip")[0].user_text.splitlines()
    assert logged_fault(s.lines.starting("commit.attempt_failed")[0])
    assert logged_fault(s.lines.starting("later.attempt_failed")[0])
    assert line not in caplog.text


def showing_the_goal(scene: Scene) -> Scene:
    return scene.model_copy(update={"show": f"Bars that {READ_GOAL}, 77 in all"})


async def test_a_plan_refused_on_a_show_line_logs_a_mark_and_reasks_it_whole(
    lead: MakeLead, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    assert READ_GOAL in GREETING_REPLY
    first, later = showing_the_goal(SCENE_ONE), showing_the_goal(RATIO_SCENE)
    p = await committing(
        lead,
        tmp_path,
        told(EXPLAINED),
        routes=[route_reply(scene=first), route_reply(), route_reply()],
        route_gates=[None, asyncio.Event()],
        scenes=[scene_reply(later), scene_reply(RATIO_SCENE)],
        scene_gates=[None, asyncio.Event()],
        replies=[PREDICTION_DELTAS],
    )
    s = p.s
    await s.lines.until("commit.attempt_failed start=clip")
    await trust_turn(p)
    await p.turn(6)
    await s.lines.until("later.attempt_failed idea=ratio")
    await asyncio.wait_for(s.reasoning.sided(SCENE_TOOL, 2), HANG_GUARD_S)
    await p.close()

    fault = scene_fault(first, VIEW, "full", [], True, False)
    assert fault is not None
    assert READ_GOAL in fault
    marked = fault.replace(READ_GOAL, "<learner>")[:300]
    (route_line,) = s.lines.starting("commit.attempt_failed")
    (scene_line,) = s.lines.starting("later.attempt_failed")
    assert logged_fault(route_line) == marked
    assert logged_fault(scene_line) == marked
    assert READ_GOAL not in caplog.text
    assert routes_of(s, "clip")[1].user_text.endswith(
        f"Your previous call was rejected: {fault}. "
        f"Call {ROUTE_TOOL} again with the whole route and scene."
    )
    assert s.reasoning.side_prompts[SCENE_TOOL][1].user_text.endswith(
        f"Your previous call was rejected: {fault}. Call {SCENE_TOOL} again with the whole scene."
    )


async def test_a_route_refused_on_the_starting_line_logs_a_mark_and_reasks_it_whole(
    lead: MakeLead, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    phrase = "read sutton and barto"
    scene = SCENE_ONE.model_copy(update={"show": f"Bars that {phrase}, 77 in all"})
    p = await committing(
        lead,
        tmp_path,
        routes=[route_reply(scene=scene), route_reply(), route_reply()],
        route_gates=[None, asyncio.Event()],
        starting_from=f"I {phrase} last year",
    )
    s = p.s
    await s.lines.until("commit.attempt_failed start=clip")
    await asyncio.wait_for(s.reasoning.sided(ROUTE_TOOL, 3), HANG_GUARD_S)
    await trust_turn(p)
    await p.close()

    fault = scene_fault(scene, VIEW, "full", [], True, False)
    assert fault is not None
    assert phrase in fault
    (line,) = s.lines.starting("commit.attempt_failed")
    assert logged_fault(line) == fault.replace(phrase, "<learner>")[:300]
    assert phrase not in caplog.text
    assert routes_of(s, "clip")[1].user_text.endswith(
        f"Your previous call was rejected: {fault}. "
        f"Call {ROUTE_TOOL} again with the whole route and scene."
    )


async def played_to_the_end(
    lead: MakeLead, state_dir: Path, **scenes: object
) -> tuple[Probing, asyncio.Task[None]]:
    p = await teaching_from(
        lead, state_dir, told(EXPLAINED), scores=[*SCORES, COVERED_BOTH], fires=True, **scenes
    )
    await pull_past(p.s.source, p.gates[7])
    turn = turn_task("turn-10")
    await p.s.page.state_where(lambda payload: payload["wait"] == "picture")
    return p, turn


async def test_the_voice_holds_for_an_unwritten_scene(lead: MakeLead, tmp_path: Path) -> None:
    release = asyncio.Event()
    p, turn = await played_to_the_end(
        lead,
        tmp_path,
        scenes=[scene_reply(LONG_RATIO), scene_reply(LONG_RATIO), scene_reply(RATIO_SCENE)],
        scene_gates=[None, None, release],
    )
    s = p.s
    held = list(s.speaker.utterances[-1])
    assert not turn.done()
    release.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    await p.close()

    assert held[-1] == teach_text("clip", 5)
    assert not [prompt for prompt in s.voice() if LESSON_DONE in prompt.system]
    assert s.lines.starting("later.attempt_failed") == [
        LONG_RATIO_FAILED.format(1),
        LONG_RATIO_FAILED.format(2),
    ]
    (waited,) = s.lines.starting("later.waited")
    assert re.fullmatch(r"later\.waited idea=ratio ms=\d+", waited)
    assert (scene_cue(2, "ratio"), teach_text("ratio", 1)) in cued(s.log, s.speaker)
    assert s.speaker.utterances[-1][-1] == ask_text("ratio", 2)
    assert not [name for name, _ in s.reasoning.every if name == "write_plan"]


async def test_a_turn_past_the_written_scenes_holds_not_closes(
    lead: MakeLead, tmp_path: Path
) -> None:
    p, turn = await played_to_the_end(lead, tmp_path)
    s = p.s
    done = turn.done()
    await p.close()

    assert not done
    assert s.loop._lesson.next_idea() == "ratio"
    assert s.voice()[-1].system == LIVE_PROMPT
    assert not [prompt for prompt in s.voice() if LESSON_DONE in prompt.system]
    assert [text for text in s.speaker.utterances[-1] if text != WAITED][-1] == teach_text(
        "clip", 5
    )


async def test_a_later_prediction_is_recorded_when_the_director_moves_past_it(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await committing(
        lead,
        tmp_path,
        told(SECOND_ANSWER),
        told(EXPLAINED),
        told(EXPLAINED),
        scores=[*SCORES, COVERED_BOTH],
        routes=[route_reply()] * 2,
        route_gates=[None, asyncio.Event()],
        scenes=[scene_reply(RATIO_SCENE), scene_reply(BASELINE_SCENE)],
        scene_gates=[None, asyncio.Event()],
        scripts=[scene_script(SCENE_ONE), scene_script(RATIO_SCENE)],
        replies=[PREDICTION_DELTAS, RIGHT_DELTAS, RIGHT_DELTAS],
        fires=True,
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        await trust_turn(p)
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await p.turn(6)
    await s.lines.until("turn.spoken turn_id=turn-9")
    await turn_after(s.source, p.gates[7], "turn-10")
    asked, before = ("ratio", 2) in s.loop._lesson.asked, set(s.loop._lesson.predicted)
    await turn_after(s.source, p.gates[8], "turn-11")
    await p.close()

    assert asked
    assert before == {"clip"}
    assert s.loop._lesson.predicted == {"clip", "ratio"}


async def test_the_lesson_ends_only_past_the_route(lead: MakeLead, tmp_path: Path) -> None:
    ppo = lead_scene("ppo", {1: "predict", 2: "check", 3: "explain_back"}, 3)
    ppo_only = [
        RouteEntry(idea="ppo", depth="brief"),
        *(RouteEntry(idea=e.idea, depth="skip") for e in LEAD_ROUTE if e.idea != "ppo"),
    ]
    p = await probing(
        lead,
        tmp_path,
        *(told(f"the {idea}") for idea in ("policy", "advantage", "clip", "ppo")),
        told(SECOND_ANSWER),
        told("it grows"),
        told(EXPLAINED),
        told(LATER_WORDS),
        side={
            SCORE_TOOL: [*[COVERED] * 12, COVERED_BOTH, *[COVERED] * 6],
            ROUTE_TOOL: [route_reply(ppo_only, ppo), route_reply()],
        },
        gates={ROUTE_TOOL: [None, asyncio.Event()]},
        scripts=[scene_script(ppo)],
        replies=[
            LEAD_DELTAS,
            *[probe_reply("answered_right")] * 4,
            PREDICTION_DELTAS,
            RIGHT_DELTAS,
            RIGHT_DELTAS,
        ],
        built=True,
        fires=True,
    )
    s = p.s
    for n in range(5):
        await p.turn(n)
    await s.lines.until("turn.spoken turn_id=turn-7")
    await turn_after(s.source, p.gates[5], "turn-8")
    await s.lines.until("turn.spoken turn_id=turn-9")
    await turn_after(s.source, p.gates[6], "turn-10")
    await turn_after(s.source, p.gates[7], "turn-11")
    ended = s.loop._lesson.done()
    systems = [prompt.system for prompt in s.voice()]
    await turn_after(s.source, p.gates[8], "turn-12")
    await p.close()

    assert s.lines.starting("probe.stopped")[0].startswith("probe.stopped reason=rule")
    assert ended
    assert s.loop._lesson.next_idea() is None
    assert s.reasoning.side_prompts[SCENE_TOOL] == []
    assert not [system for system in systems if LESSON_DONE in system]
    assert LESSON_DONE in s.voice()[-1].system
    assert s.speaker.utterances[-2][-1] == teach_text("ppo", 3)


CHECK_SCENE = lead_scene("clip", {1: "predict", 3: "check", 5: "explain_back"}, 5)
CHECK_ASK = ("clip", 3)
SURE_WORDS = "just a guess"
WRONG_PREDICTION = ["answered_wrong\n", "Interesting. ", "Sure, or a guess?"]
SURE_DELTAS = ["other\n", "Fair enough."]
NUDGE = ["It grows a little more.", "What grows?"]
COVERED_BOTH = score_call("covered", "covered")


def check_route() -> list[TurnChunk]:
    entries = [entry.model_dump() for entry in LEAD_ROUTE]
    scene = drafted(CHECK_SCENE)
    return tool_reply(ROUTE_TOOL, {"profile": PROFILE, "route": entries, "scene": scene})


def voiced(label: str | list[str]) -> list[str]:
    if isinstance(label, list):
        return label
    if not label:
        return []
    return [label] if label.startswith("go_on") else [f"{label}\n", " ".join(NUDGE)]


async def asked_sure(
    lead: MakeLead,
    state_dir: Path,
    *answers: tuple[str | list[InputEvent], str | list[str]],
    scores: Sequence[list[TurnChunk]] = (),
    score_gates: Sequence[asyncio.Event | None] = (),
    **update: object,
) -> Probing:
    p = await committing(
        lead,
        state_dir,
        told(SECOND_ANSWER),
        told(SURE_WORDS),
        *(told(text) if isinstance(text, str) else text for text, _ in answers),
        scores=[*SCORES, COVERED_BOTH, *scores],
        score_gates=[*[None] * (len(SCORES) + 1), *score_gates],
        routes=[check_route()] * 2,
        route_gates=[None, asyncio.Event()],
        scenes=[scene_reply(RATIO_SCENE)],
        scripts=[scene_script(CHECK_SCENE), scene_script(RATIO_SCENE)],
        replies=[
            WRONG_PREDICTION,
            SURE_DELTAS,
            *(voiced(label) if isinstance(label, str) else label for _, label in answers),
        ],
        fires=True,
        **update,
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        await trust_turn(p)
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await p.turn(6)
    return p


async def checking(
    lead: MakeLead,
    state_dir: Path,
    *answers: tuple[str | list[InputEvent], str | list[str]],
    scores: Sequence[list[TurnChunk]] = (),
    score_gates: Sequence[asyncio.Event | None] = (),
    **update: object,
) -> Probing:
    p = await asked_sure(
        lead, state_dir, *answers, scores=scores, score_gates=score_gates, **update
    )
    await sured(p)
    return p


async def sured(p: Probing) -> None:
    await p.turn(7)
    await p.s.lines.until("turn.spoken turn_id=turn-10")


async def answer(p: Probing, k: int) -> None:
    await turn_after(p.s.source, p.gates[8 + k], f"turn-{11 + k}")


async def scored_to(s: Lead, count: int) -> list[dict[str, object]]:
    await asyncio.wait_for(s.reasoning.sided(SCORE_TOOL, len(SCORES) + 1 + count), HANG_GUARD_S)
    return scored_items(s)[len(SCORES) + 1 :]


async def test_a_weak_check_holds_the_scene(lead: MakeLead, tmp_path: Path) -> None:
    labels = ["answered_wrong"] * 3 + ["answered_partly"]
    p = await checking(lead, tmp_path, *((f"try {n}", label) for n, label in enumerate(labels)))
    s = p.s
    state = s.loop._asks[CHECK_ASK]
    seen = []
    for k in range(4):
        await answer(p, k)
        seen.append((state.ladder.rung, state.kind, s.loop._lesson.asking()))
    await p.close()

    assert f"If the answer is wrong: {RUNG_TEXT['hint']}" in s.voice()[-4].user_text.splitlines()
    assert seen[:3] == [
        ("hint", "check", CHECK_ASK),
        ("prompt", "check", CHECK_ASK),
        ("reveal", "after_reveal", CHECK_ASK),
    ]
    assert s.speaker.utterances[-4:-1] == [NUDGE] * 3
    assert s.speaker.utterances[-1][:2] == [NUDGE[0], teach_text("clip", 3)]


async def test_a_landed_teaching_score_queues_a_full_idea(lead: MakeLead, tmp_path: Path) -> None:
    p = await checking(lead, tmp_path, ("it shrinks", "answered_wrong"), scores=[MISSING] * 3)
    s = p.s
    before = queued(s)
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check status=wrong")
    await p.close()

    assert s.loop._record.ideas["clip"].status == "partial"
    assert "clip-catch-up" not in before
    assert "clip-catch-up" in queued(s)
    assert s.lines.starting("catch_up.queued idea=clip") == ["catch_up.queued idea=clip"]


async def test_a_right_answer_after_a_pump_skips_the_reveal(lead: MakeLead, tmp_path: Path) -> None:
    p = await checking(
        lead, tmp_path, ("it grows", "answered_partly"), ("by one", "answered_right")
    )
    s = p.s
    await answer(p, 0)
    pumped = s.loop._asks[CHECK_ASK].ladder.rung
    await answer(p, 1)
    await p.close()

    assert pumped == "pump"
    assert s.loop._asks[CHECK_ASK].ladder.rung == "pump"
    assert s.speaker.utterances[-1][:3] == [*NUDGE, teach_text("clip", 3)]


WEAK_TRY = ("it grows a bit", "answered_partly")
HAD_IT = ["go_on\n", "You had it already."]


def live_inputs(s: Lead) -> list[str]:
    return [prompt.user_text for prompt in s.voice() if prompt.system == LIVE_PROMPT]


async def test_a_weak_reply_plays_before_the_score(lead: MakeLead, tmp_path: Path) -> None:
    held = asyncio.Event()
    p = await checking(lead, tmp_path, WEAK_TRY, scores=[COVERED] * 3, score_gates=[held] * 3)
    s = p.s
    await answer(p, 0)
    await s.lines.until("turn.spoken turn_id=turn-11")
    first = s.speaker.utterances[-1][:1]
    unscored = s.lines.starting("answer.scored idea=clip kind=check")
    held.set()
    await s.lines.until("answer.scored idea=clip kind=check")
    await p.close()

    assert first == NUDGE[:1]
    assert unscored == []


async def test_a_solid_score_overrules_a_weak_label(lead: MakeLead, tmp_path: Path) -> None:
    landed = asyncio.Event()
    p = await checking(
        lead,
        tmp_path,
        WEAK_TRY,
        ("ok", HAD_IT),
        ("it grows by one each step", "answered_right"),
        scores=[COVERED] * 3,
        score_gates=[landed] * 3,
    )
    s = p.s
    state = s.loop._asks[CHECK_ASK]
    await answer(p, 0)
    rung, open_before = state.ladder.rung, state.resolved
    landed.set()
    await s.lines.until("answer.overruled key=clip:3")
    resolved = state.resolved
    await answer(p, 1)
    asking = s.loop._lesson.asking()
    await answer(p, 2)
    live = live_inputs(s)
    await p.close()

    assert (rung, open_before, resolved) == ("pump", False, True)
    assert s.lines.starting("answer.overruled") == [
        "answer.overruled key=clip:3 label=answered_partly status=solid"
    ]
    after = live[-2].split("Recent conversation")[0].splitlines()
    assert SOLID_LINE in after and "Pending question: none." in after
    assert [text for text in live if SOLID_LINE in text] == [live[-2]]
    assert s.speaker.utterances[-2][:2] == ["You had it already.", teach_text("clip", 3)]
    assert asking == ("clip", 5)


async def test_a_solid_score_after_the_next_answer_still_resolves(
    lead: MakeLead, tmp_path: Path
) -> None:
    landed, streaming = asyncio.Event(), asyncio.Event()
    p = await checking(
        lead,
        tmp_path,
        WEAK_TRY,
        ("it grows some more", "answered_partly"),
        ("ok", HAD_IT),
        scores=[COVERED] * 3,
        score_gates=[landed] * 3,
    )
    s = p.s
    state = s.loop._asks[CHECK_ASK]
    await answer(p, 0)
    s.reasoning._voice_holds[len(s.reasoning.streams)] = streaming
    s.reasoning.started.clear()
    await pull_past(s.source, p.gates[9])
    await asyncio.wait_for(s.reasoning.started.wait(), HANG_GUARD_S)
    stream = s.reasoning.streams[-1]
    await asyncio.wait_for(stream.held.wait(), HANG_GUARD_S)
    landed.set()
    await s.lines.until("answer.overruled key=clip:3")
    mid_stream = not stream.closed
    streaming.set()
    await asyncio.wait_for(asyncio.wait([turn_task("turn-12")]), HANG_GUARD_S)
    await s.lines.until("turn.spoken turn_id=turn-12")
    second = s.speaker.utterances[-1]
    resolved = state.resolved
    await answer(p, 2)
    live = live_inputs(s)
    await p.close()

    assert mid_stream and resolved
    assert second == NUDGE
    assert "it grows some more" in live[-2] and SOLID_LINE not in live[-2]
    assert SOLID_LINE in live[-1].splitlines()
    assert s.lines.starting("answer.overruled") == [
        "answer.overruled key=clip:3 label=answered_partly status=solid"
    ]
    assert s.speaker.utterances[-1][:2] == ["You had it already.", teach_text("clip", 3)]


async def test_the_score_never_reopens_a_right_label(lead: MakeLead, tmp_path: Path) -> None:
    landed = asyncio.Event()
    p = await checking(
        lead,
        tmp_path,
        ("it grows", "answered_right"),
        ("it grows by one each step", "answered_right"),
        scores=[score_call("partial")] * 3,
        score_gates=[landed] * 3,
    )
    s = p.s
    state = s.loop._asks[CHECK_ASK]
    await answer(p, 0)
    landed.set()
    await s.lines.until("answer.scored idea=clip kind=check status=partial")
    await answer(p, 1)
    live = live_inputs(s)
    await p.close()

    assert state.resolved and s.loop._lesson.asking() != CHECK_ASK
    assert s.lines.starting("answer.overruled") == []
    assert [text for text in live if SOLID_LINE in text] == []


async def test_a_solid_probe_score_is_not_an_overrule(lead: MakeLead, tmp_path: Path) -> None:
    partly = probe_reply("answered_partly", FOLLOW_UP)
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        replies=[LEAD_DELTAS, partly],
        side={SCORE_TOOL: [COVERED] * 3},
    )
    await p.turn(0)
    await p.turn(1)
    await p.s.lines.until("probe.scored idea=policy status=solid")
    await p.close()

    assert p.s.lines.starting("answer.overruled") == []


async def test_a_solid_score_overrules_a_weak_aside(lead: MakeLead, tmp_path: Path) -> None:
    landed = asyncio.Event()
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        RECALLED_PARTLY,
        ("ok", "".join(HAD_IT)),
        scores=[*CLIP_TRUST_SCORES, *[COVERED] * 3],
        score_gates=[*[None] * len(CLIP_TRUST_SCORES), *[landed] * 3],
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    clock.now = 400.0
    await answer(p, 4)
    await answer(p, 5)
    aside = s.loop._aside
    open_before = aside is not None and not aside[1].resolved
    landed.set()
    await s.lines.until("answer.overruled key=clip:recall")
    resolved = aside is not None and aside[1].resolved
    await answer(p, 6)
    live = live_inputs(s)
    await p.close()

    assert open_before and resolved
    assert s.lines.starting("answer.overruled") == [
        "answer.overruled key=clip:recall label=answered_partly status=solid"
    ]
    after = live[-1].split("Recent conversation")[0].splitlines()
    assert SOLID_LINE in after and "Pending question: none." in after
    assert [text for text in live if SOLID_LINE in text] == [live[-1]]
    assert s.loop._aside is None
    assert s.speaker.utterances[-1] == ["You had it already.", ask_text("ppo", 1)]


async def test_not_yet_reveals_on_the_second_turn(lead: MakeLead, tmp_path: Path) -> None:
    p = await checking(lead, tmp_path, ("no idea", "not_yet"), ("it shrinks", "answered_wrong"))
    s = p.s
    rungs = []
    for k in range(2):
        await answer(p, k)
        rungs.append(s.loop._asks[CHECK_ASK].ladder.rung)
    await p.close()

    assert rungs == ["hint", "reveal"]


async def test_a_prediction_is_noted_and_a_reaction_ending_on_a_question_is_not_followed_up(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await checking(
        lead,
        tmp_path,
        ("it grows", "answered_right"),
        ("it grows by one each step", "answered_right"),
        ("it drops", "answered_wrong"),
        ("pretty sure", "other"),
    )
    s = p.s
    await answer(p, 0)
    await answer(p, 1)
    asked = s.loop._lesson.asking()
    await answer(p, 2)
    noted = (list(s.speaker.utterances[-1]), s.voice()[-1].user_text, set(s.loop._lesson.predicted))
    before = len(s.reasoning.side_prompts[SCORE_TOOL])
    await answer(p, 3)
    await asyncio.wait_for(s.reasoning.sided(SCORE_TOOL, before + 1), HANG_GUARD_S)
    await p.close()

    assert asked == ("ratio", 2)
    assert noted[0] == NUDGE
    assert s.lines.starting("reply.followed turn_id=turn-13") == []
    assert "question.asked turn_id=turn-13 kind=sure key=ratio:2" in s.lines.lines
    assert PREDICT_LINE in noted[1].splitlines()
    assert noted[2] == {"clip", "ratio"}
    assert s.speaker.utterances[-1][:3] == [*NUDGE, teach_text("ratio", 2)]
    added = scored_items(s)[before:]
    assert [(item["answer"], item["confidence_reply"]) for item in added] == [
        ("it drops", "pretty sure")
    ]


async def test_the_commit_prediction_asks_sure(lead: MakeLead, tmp_path: Path) -> None:
    p = await committing(
        lead,
        tmp_path,
        told(SECOND_ANSWER),
        told(SURE_WORDS),
        routes=[check_route()] * 2,
        route_gates=[None, asyncio.Event()],
        scripts=[scene_script(CHECK_SCENE)],
        replies=[WRONG_PREDICTION, SURE_DELTAS],
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        await trust_turn(p)
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await p.turn(6)
    phase, asked = s.loop._phase, s.voice()[-1].user_text
    await p.turn(7)
    await asyncio.wait_for(s.reasoning.sided(SCORE_TOOL, len(SCORES) + 1), HANG_GUARD_S)
    await p.close()

    assert phase == "predicting"
    assert PREDICT_LINE in asked.splitlines()
    assert SURE_PENDING_LINE in s.voice()[-1].user_text.splitlines()
    assert "lead.phase from=predicting to=waiting" in s.lines.lines
    items = scored_items(s)[len(SCORES) :]
    assert [(i["question"], i["answer"], i["confidence_reply"]) for i in items] == [
        (PREDICT, SECOND_ANSWER, SURE_WORDS)
    ]


PREDICT_ASK = ("ratio", 2)
TRIED = "Maybe it depends on how common the thing is to begin with?"


async def predicting(lead: MakeLead, state_dir: Path, reply: list[str]) -> Lead:
    p = await checking(
        lead,
        state_dir,
        ("it grows", "answered_right"),
        ("it grows by one each step", "answered_right"),
        (TRIED, reply),
    )
    await answer(p, 0)
    await answer(p, 1)
    await answer(p, 2)
    await p.close()
    return p.s


def sure_follow_ups(s: Lead) -> list[TurnPrompt]:
    return [
        prompt
        for prompt in s.reasoning.voiced
        if prompt.system == ASK_PROMPT
        and f"Pending question: {SURE_QUESTION.text}" in prompt.user_text.splitlines()
    ]


def followed_up_sure(s: Lead, turn_id: str, key: str) -> None:
    (asked,) = sure_follow_ups(s)
    assert ASK_KINDS["again"] in asked.user_text.splitlines()
    assert "- asks whether they are sure or guessing" in asked.user_text.splitlines()
    assert s.lines.starting(f"reply.followed turn_id={turn_id}") == [
        f"reply.followed turn_id={turn_id} n=1"
    ]
    assert f"question.asked turn_id={turn_id} kind=sure key={key}" in s.lines.lines


COMFORT = "Take your time, I am here with you. "
TAUGHT = "Bayes starts from how common Lyme is among clinic adults."
ECHO = "That instinct about how common it is to begin with is what Bayes builds on. "


def tutor_said(s: Lead, turn_id: str) -> list[str]:
    return s.loop._transcript._tutor.get(turn_id, [])


async def test_a_filler_sentence_never_reaches_speech(lead: MakeLead, tmp_path: Path) -> None:
    s = await predicting(lead, tmp_path, ["not_yet\n", COMFORT, TAUGHT])

    assert s.speaker.utterances[-1][0] == TAUGHT
    assert not [text for text in s.said() if "your time" in text]
    assert tutor_said(s, "turn-13")[0] == TAUGHT
    assert not [line for line in s.loop._told.sentences if "your time" in line]
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-13 kind=filler"]
    assert "reply.retried turn_id=turn-13 n=1 why=empty" not in s.lines.lines

    wait = spoken_chunks([COMFORT, WAITED])
    p, _ = await waiting(lead, tmp_path / "wait", voiced={WAIT_PROMPT: [wait]})
    await p.close()

    s = p.s
    assert [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT) == 1
    assert s.speaker.utterances[7] == [*PREDICTION_CLAUSES, WAITED]
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-8 kind=filler"]


async def test_a_wholly_cut_blank_reply_is_called_again(lead: MakeLead, tmp_path: Path) -> None:
    s = await predicting(lead, tmp_path, ["not_yet\n", "Can you fill in that blank?"])

    lives = [prompt for prompt in s.reasoning.prompts if prompt.system == LIVE_PROMPT]
    assert lives[-1].user_text == f"{lives[-2].user_text}\n\n{cut_line([('blank', ())])}"
    assert s.speaker.utterances[-1][:2] == LEAD_CLAUSES
    assert not [text for text in s.said() if "blank" in text]
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-13 kind=blank"]


async def test_a_sentence_grouping_the_protagonist_never_reaches_speech(
    lead: MakeLead, tmp_path: Path
) -> None:
    group = f"Ten sick people like {core().protagonist} walk in. "
    s = await predicting(lead, tmp_path, ["not_yet\n", group, TAUGHT])

    assert s.speaker.utterances[-1][0] == TAUGHT
    assert not [text for text in s.said() if "sick people" in text]
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-13 kind=grouped"]


async def test_the_protagonists_name_with_a_bare_s_is_spoken_as_a_possessive(
    lead: MakeLead, tmp_path: Path
) -> None:
    name = core().protagonist
    s = await predicting(lead, tmp_path, ["not_yet\n", f"Think from {name}s side. ", TAUGHT])

    assert s.speaker.utterances[-1][0] == f"Think from {name}'s side."
    assert not [text for text in s.said() if f"{name}s" in text]


async def test_a_say_back_sentence_never_reaches_speech(lead: MakeLead, tmp_path: Path) -> None:
    echo = "You take the expected value away from each return there. "
    p = await checking(
        lead, tmp_path, ("it grows by one each step", ["answered_right\n", echo, TAUGHT])
    )
    await answer(p, 0)
    await p.close()

    s = p.s
    assert not [text for text in s.said() if "expected value away" in text]
    assert tutor_said(s, "turn-11")[0] == TAUGHT
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-11 kind=say_back"]


async def test_a_scripted_say_back_is_dropped(lead: MakeLead, tmp_path: Path) -> None:
    p = await checking(lead, tmp_path, ("the clip idea grows", "answered_right"))
    await answer(p, 0)
    await p.close()

    s = p.s
    assert s.speaker.utterances[-1] == [*NUDGE, ask_text("clip", 5)]
    assert set(s.lines.starting("said.cut")) == {"said.cut turn_id=turn-11 kind=say_back"}
    assert s.lines.starting("said.say_back") == []


async def test_a_reply_that_is_only_a_say_back_gets_a_fresh_call(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await predicting(lead, tmp_path, ["not_yet\n", ECHO])

    lives = [prompt for prompt in s.reasoning.prompts if prompt.system == LIVE_PROMPT]
    assert lives[-1].user_text == f"{lives[-2].user_text}\n\n{cut_line([('say_back', ())])}"
    assert s.speaker.utterances[-1][:2] == LEAD_CLAUSES
    assert not [text for text in s.said() if "instinct" in text]
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-13 kind=say_back"]
    assert s.lines.starting("reply.retried turn_id=turn-13") == []
    assert "answer.labelled key=ratio:2 kind=predict label=not_yet fast=False" in s.lines.lines


async def test_a_cut_that_removes_the_due_question_gets_the_follow_up(
    lead: MakeLead, tmp_path: Path
) -> None:
    echo = "So it depends on how common the thing is to begin with, sure or a guess?"
    s = await predicting(lead, tmp_path, ["answered_wrong\n", "Interesting. ", echo])

    assert s.speaker.utterances[-1] == ["Interesting.", SURE_QUESTION.text]
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-13 kind=say_back"]
    followed_up_sure(s, "turn-13", "ratio:2")


async def test_the_confidence_turn_cuts_a_question_that_puts_the_prediction_again(
    lead: MakeLead, tmp_path: Path
) -> None:
    again = "So what does the objective do once the ratio grows past 1.2?"
    p = await committing(
        lead,
        tmp_path,
        told(TRIED),
        routes=[check_route()] * 2,
        route_gates=[None, asyncio.Event()],
        scripts=[scene_script(CHECK_SCENE)],
        replies=[["answered_wrong\n", "Interesting. ", again]],
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        await trust_turn(p)
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await p.turn(6)
    await p.close()

    assert s.lines.starting("said.cut turn_id=turn-8") == ["said.cut turn_id=turn-8 kind=put_again"]
    assert not [text for text in s.said() if again in text]
    assert s.speaker.utterances[-1] == ["Interesting.", SURE_QUESTION.text]
    assert s.loop._asks[("clip", 1)].kind == "sure"
    followed_up_sure(s, "turn-8", "clip:1")


async def test_a_tried_prediction_whose_reaction_skips_the_sure_question_is_followed_up(
    lead: MakeLead, tmp_path: Path
) -> None:
    reaction = "That is fine, you have not picked one yet."
    s = await predicting(lead, tmp_path, ["answered_wrong\n", reaction])

    assert s.speaker.utterances[-1] == [reaction, SURE_QUESTION.text]
    assert PREDICT_LINE in s.voice()[-1].user_text.splitlines()
    assert s.loop._asks[PREDICT_ASK].kind == "sure"
    followed_up_sure(s, "turn-13", "ratio:2")


async def test_a_prediction_whose_reaction_asks_the_sure_question_gets_no_second(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await predicting(lead, tmp_path, WRONG_PREDICTION)

    assert s.speaker.utterances[-1] == ["Interesting.", "Sure, or a guess?"]
    assert s.said()[-1].count("Sure, or a guess?") == 1
    assert s.loop._asks[PREDICT_ASK].kind == "sure"
    assert s.lines.starting("reply.followed turn_id=turn-13") == []
    assert sure_follow_ups(s) == []
    assert "question.asked turn_id=turn-13 kind=sure key=ratio:2" in s.lines.lines


async def test_a_prediction_with_no_reaction_gets_the_confidence_question_from_the_voice(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await predicting(lead, tmp_path, ["answered_right\n"])

    assert s.speaker.utterances[-1] == [SURE_QUESTION.text]
    assert PREDICT_LINE in s.voice()[-1].user_text.splitlines()
    assert s.loop._asks[PREDICT_ASK].kind == "sure"
    followed_up_sure(s, "turn-13", "ratio:2")


async def test_a_prediction_labelled_other_gets_no_sure_question(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await predicting(lead, tmp_path, ["other\n", "That is fine."])

    assert s.speaker.utterances[-1] == ["That is fine."]
    assert s.loop._asks[PREDICT_ASK].kind == "predict"
    assert s.loop._lesson.asking() == PREDICT_ASK
    assert "answer.labelled key=ratio:2 kind=predict label=other fast=False" in s.lines.lines
    assert s.lines.starting("reply.followed turn_id=turn-13") == []


async def test_a_commit_prediction_whose_reaction_skips_the_sure_question_is_followed_up(
    lead: MakeLead, tmp_path: Path
) -> None:
    reaction = "That is fine, we can set that thought aside for now."
    p = await committing(
        lead,
        tmp_path,
        told(TRIED),
        routes=[check_route()] * 2,
        route_gates=[None, asyncio.Event()],
        scripts=[scene_script(CHECK_SCENE)],
        replies=[["answered_wrong\n", reaction]],
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        await trust_turn(p)
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await p.turn(6)
    await p.close()

    assert PREDICT_LINE in s.voice()[-1].user_text.splitlines()
    assert s.speaker.utterances[-1] == [reaction, SURE_QUESTION.text]
    assert s.loop._phase == "predicting"
    assert s.loop._asks[("clip", 1)].kind == "sure"
    followed_up_sure(s, "turn-8", "clip:1")


def verdict_call(same: bool, in_example: bool) -> list[TurnChunk]:
    text = Verdict(same=same, in_example=in_example).model_dump_json()
    return [TurnChunk(kind="tool_call", text=text, tool_call_id="call-judge", tool_name=JUDGE_TOOL)]


def judged_line(s: Lead, key: str, same: str = "") -> str:
    (line,) = [line for line in s.lines.starting(f"question.judged key={key} ") if same in line]
    return line


async def test_a_drifted_probe_question_is_asked_again(lead: MakeLead, tmp_path: Path) -> None:
    policy = asked_text("policy")
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("answered_right")],
        verdicts={policy: [verdict_call(False, True)]},
    )
    await p.turn(0)
    s = p.s
    await s.lines.until("question.drifted")
    await p.turn(1)
    await s.lines.until("probe.asked idea=policy", 2)
    await s.lines.until("turn.spoken turn_id=turn-4")
    await p.close()

    assert re.fullmatch(
        r"question\.judged key=policy:explain same=false example=true ms=\d+ late=false",
        judged_line(s, "policy:explain", "same=false"),
    )
    assert s.lines.starting("question.drifted") == [
        "question.drifted key=policy:explain idea=policy"
    ]
    spoken = s.reasoning.side_prompts[JUDGE_TOOL][1].user_text.partition("Spoken question: ")[2]
    assert "The lesson will get there." in spoken and spoken.endswith(policy)
    assert s.speaker.utterances[2] == REACTION_CLAUSES
    (replied,) = [prompt for prompt in s.voice() if prompt.system == PROBE_PROMPT]
    for labels in ("answered_right", "answered_partly", "answered_wrong"):
        assert f"- {labels}: {DRIFTED_ENDS}" in replied.user_text.splitlines()
    assert "answer.voided key=policy:explain" in s.lines.lines
    assert s.reasoning.side_prompts[SCORE_TOOL] == []
    asked = [prompt for prompt in s.reasoning.voiced if prompt.system == ASK_PROMPT][-1]
    assert ASK_KINDS["probe"] in asked.user_text.splitlines()
    assert f"Pending question: {policy}" in asked.user_text.splitlines()
    assert "question.asked turn_id=turn-4 kind=probe key=policy:explain" in s.lines.lines
    assert s.speaker.utterances[3] == clauses(policy)
    assert s.lines.starting("probe.asked") == ["probe.asked idea=policy kind=explain n=1"] * 2
    assert s.loop._probe.questions == 1
    assert s.loop._pending is not None and s.loop._pending.ask == Ask("policy", "explain")


async def test_a_taught_drifted_question_is_not_asked_again(lead: MakeLead, tmp_path: Path) -> None:
    policy = asked_text("policy")
    p = await probing(
        lead,
        tmp_path,
        told(NOT_SURE),
        side={SCORE_TOOL: [score_call("missing")] * 3},
        replies=[LEAD_DELTAS, probe_reply("not_yet")],
        verdicts={policy: [verdict_call(False, True)]},
    )
    await p.turn(0)
    s = p.s
    await s.lines.until("question.drifted")
    await p.turn(1)
    await s.lines.until("probe.asked", 2)
    await asyncio.wait_for(s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    await p.close()

    (replied,) = [prompt for prompt in s.voice() if prompt.system == PROBE_PROMPT]
    (unsure,) = [line for line in replied.user_text.splitlines() if line.startswith("- not_yet")]
    assert unsure != "- not_yet, tell_me: ask nothing"
    assert policy not in unsure
    assert "- answered_wrong: ask nothing" not in replied.user_text.splitlines()
    assert s.lines.starting("answer.voided") == []
    assert probe_asked_keys(s).count("policy:explain") == 1
    assert [line.split()[1] for line in s.lines.starting("probe.asked")] == [
        "idea=policy",
        "idea=ratio",
    ]
    assert [r.idea for r in s.loop._probe.report().results] == ["policy"]
    assert [item["answer"] for item in scored_items(s)] == [NOT_SURE] * 3


async def late_verdict(lead: MakeLead, state_dir: Path, same: bool, score_first: bool) -> Lead:
    policy = asked_text("policy")
    judged, scored = asyncio.Event(), asyncio.Event()
    p = await probing(
        lead,
        state_dir,
        told(FIRST_ANSWER),
        side={SCORE_TOOL: [score_call("covered")] * 3},
        gates={SCORE_TOOL: [scored] * 3},
        replies=[LEAD_DELTAS, probe_reply("answered_right")],
        verdicts={policy: [verdict_call(same, True)]},
        verdict_gates={policy: [judged]},
        built=True,
    )
    await p.turn(0)
    await p.turn(1)
    s = p.s
    await asyncio.wait_for(s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    assert "probe.label idea=policy label=answered_right fast=False" in s.lines.lines
    if score_first:
        scored.set()
        await s.lines.until("answer.held key=policy:explain")
        assert s.lines.starting("probe.scored") == []
        assert "policy" not in s.loop._record.ideas
        judged.set()
    else:
        judged.set()
        await s.lines.until("question.judged key=policy:explain")
        scored.set()
    await s.lines.until("probe.scored" if same else "answer.voided")
    await p.close()
    return s


@pytest.mark.parametrize("score_first", [False, True])
async def test_a_late_verdict_voids_the_score(
    lead: MakeLead, tmp_path: Path, score_first: bool
) -> None:
    s = await late_verdict(lead, tmp_path, False, score_first)

    assert re.fullmatch(
        r"question\.judged key=policy:explain same=false example=true ms=\d+ late=true",
        judged_line(s, "policy:explain"),
    )
    assert "question.drifted key=policy:explain idea=policy" in s.lines.lines
    assert s.lines.starting("answer.voided") == ["answer.voided key=policy:explain"]
    assert s.lines.starting("probe.scored") == []
    assert "policy" not in s.loop._record.ideas
    assert s.loop._probe.report().results == []

    s = await late_verdict(lead, tmp_path / "pass", True, score_first)

    assert re.fullmatch(
        r"question\.judged key=policy:explain same=true example=true ms=\d+ late=true",
        judged_line(s, "policy:explain"),
    )
    assert s.lines.starting("question.drifted") == []
    assert s.lines.starting("answer.voided") == []
    assert len(s.lines.starting("probe.scored idea=policy")) == 1
    assert s.loop._record.ideas["policy"].status == "solid"
    assert [r.idea for r in s.loop._probe.report().results] == ["policy"]


async def test_the_judge_runs_off_the_audio_path(lead: MakeLead, tmp_path: Path) -> None:
    policy = asked_text("policy")
    judged = asyncio.Event()
    p = await probing(
        lead,
        tmp_path,
        quick(FIRST_ANSWER),
        speaker_for=lambda log: HeldOnSpeaker(log, clauses(policy)[-1]),
        verdicts={
            GREETING_QUESTION.text: [verdict_call(True, False)],
            policy: [verdict_call(True, True), verdict_call(False, False)],
        },
        verdict_gates={policy: [judged]},
    )
    s = p.s
    await pull_past(s.source, p.gates[0])
    speaker = typing.cast(HeldOnSpeaker, s.speaker)
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(s.reasoning.sided(JUDGE_TOOL, 2), HANG_GUARD_S)
    (judging,) = [
        task for task in s.loop._background if task.get_name() == "judge" and not task.done()
    ]
    assert s.speaker.utterances[1][-1] == clauses(policy)[-1]
    assert s.lines.starting("question.judged key=policy:explain") == []
    await turn_after(s.source, p.gates[1], "turn-3")
    assert s.speaker.utterances[2]
    assert judging in s.loop._background and not judging.done()
    judged.set()
    await asyncio.wait_for(asyncio.wait([judging]), HANG_GUARD_S)
    await p.close()

    assert not judging.cancelled() and judging.exception() is None
    assert re.fullmatch(
        r"question\.judged key=policy:explain same=true example=true ms=\d+ late=false",
        judged_line(s, "policy:explain", "same=true"),
    )


async def test_a_drifted_rung_voids_its_answer(lead: MakeLead, tmp_path: Path) -> None:
    step = CHECK_SCENE.steps[CHECK_ASK[1] - 1]
    p = await checking(
        lead,
        tmp_path,
        ("no idea yet", "not_yet"),
        ("it grows", "answered_right"),
        verdicts={step.ask: [verdict_call(True, False)]},
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("question.drifted")
    await answer(p, 1)
    await s.lines.until("answer.voided")
    await p.close()

    assert s.speaker.utterances[-2] == NUDGE
    assert "question.asked turn_id=turn-11 kind=rung key=clip:3" in s.lines.lines
    (judged,) = [
        prompt
        for prompt in s.reasoning.side_prompts[JUDGE_TOOL]
        if f"Planned question: {step.ask}" in prompt.user_text.splitlines()
    ]
    assert f"Spoken question: {' '.join(NUDGE)}" in judged.user_text.splitlines()
    assert re.fullmatch(
        r"question\.judged key=clip:3 same=true example=false ms=\d+ late=false",
        judged_line(s, "clip:3"),
    )
    assert s.lines.starting("question.drifted") == ["question.drifted key=clip:3 idea=clip"]
    assert "answer.labelled key=clip:3 kind=check label=answered_right fast=False" in (
        s.lines.lines
    )
    assert s.lines.starting("answer.voided") == ["answer.voided key=clip:3"]
    assert "it grows" not in [item["answer"] for item in scored_items(s)]
    assert s.lines.starting("question.asked turn_id=turn-12 kind=rung") == []


@pytest.mark.parametrize("same", [False, True])
async def test_a_lesson_score_waits_for_its_verdict(
    lead: MakeLead, tmp_path: Path, same: bool
) -> None:
    step = CHECK_SCENE.steps[CHECK_ASK[1] - 1]
    judged = asyncio.Event()
    p = await checking(
        lead,
        tmp_path,
        ("no idea yet", "not_yet"),
        ("it grows", "answered_right"),
        scores=[score_call("covered")] * 6,
        score_gates=[asyncio.Event()] * 3 + [None] * 3,
        verdicts={step.ask: [verdict_call(True, same)]},
        verdict_gates={step.ask: [judged]},
    )
    s = p.s
    await answer(p, 0)
    await answer(p, 1)
    await s.lines.until("answer.held key=clip:3")
    state = s.loop._asks[CHECK_ASK]
    asked = s.loop._record.ideas["clip"].last_asked
    assert s.lines.starting("answer.scored idea=clip kind=check") == []
    assert state.scores == {}
    judged.set()
    await s.lines.until("answer.scored idea=clip kind=check" if same else "answer.voided")
    await p.close()

    assert re.fullmatch(
        rf"question\.judged key=clip:3 same=true example={str(same).lower()} ms=\d+ late=true",
        judged_line(s, "clip:3"),
    )
    scored = s.lines.starting("answer.scored idea=clip kind=check")
    if same:
        assert len(scored) == 1 and s.lines.starting("answer.voided") == []
        assert list(state.scores) == [1]
        assert s.loop._record.ideas["clip"].last_asked != asked
    else:
        assert scored == [] and s.lines.starting("answer.voided") == ["answer.voided key=clip:3"]
        assert state.scores == {}
        assert s.loop._record.ideas["clip"].last_asked == asked


async def test_an_aside_rung_is_judged_on_its_reply(lead: MakeLead, tmp_path: Path) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        ("between zero and one", "answered_wrong"),
        scores=[*CLIP_TRUST_SCORES, *[MISSING] * 3],
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    clock.now = 400.0
    await answer(p, 4)
    await answer(p, 5)
    await s.lines.until("question.judged key=clip:recall", 2)
    await p.close()

    assert s.speaker.utterances[-1] == NUDGE
    assert s.lines.starting("question.asked turn_id=turn-16") == [
        "question.asked turn_id=turn-16 kind=rung key=clip:recall"
    ]
    _, rung = [
        prompt
        for prompt in s.reasoning.side_prompts[JUDGE_TOOL]
        if f"Planned question: {CLIP_RECALL.text}" in prompt.user_text.splitlines()
    ]
    assert f"Spoken question: {' '.join(NUDGE)}" in rung.user_text.splitlines()
    for expect in CLIP_RECALL.expects:
        assert f"- {expect}" in rung.user_text.splitlines()


async def test_no_pump_question_stacks_on_a_pending_question(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await committing(
        lead,
        tmp_path,
        told(SECOND_ANSWER),
        told(SECOND_ANSWER),
        routes=[check_route()] * 2,
        route_gates=[None, asyncio.Event()],
        scripts=[scene_script(CHECK_SCENE)],
        replies=[WRONG_PREDICTION, ["answered_right\n", "Fair. ", "Sure of that, or a guess?"]],
        verdicts={SURE_QUESTION.text: [verdict_call(False, False), verdict_call(True, False)]},
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        await trust_turn(p)
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await p.turn(6)
    await s.lines.until("question.judged key=clip:1 same=false")
    reopened = s.loop._asks[("clip", 1)].kind
    await p.turn(7)
    await p.close()

    assert "question.asked turn_id=turn-8 kind=sure key=clip:1" in s.lines.lines
    assert re.fullmatch(
        r"question\.judged key=clip:1 same=false example=false ms=\d+ late=false",
        judged_line(s, "clip:1", "same=false"),
    )
    assert reopened == "predict"
    assert "prediction.reopened key=clip:1" in s.lines.lines
    assert not s.lines.starting("turn.pump")
    assert sure_follow_ups(s) == []
    assert PREDICT_LINE in s.voice()[-1].user_text.splitlines()
    assert "answer.labelled key=clip:1 kind=predict label=answered_right fast=False" in (
        s.lines.lines
    )
    assert "question.asked turn_id=turn-9 kind=sure key=clip:1" in s.lines.lines
    assert [u for u in s.speaker.utterances if SURE_QUESTION.text in u] == []

    await keep_small(tmp_path / "greeting")
    stop = asyncio.Event()
    s = lead(
        [stop],
        state_dir=tmp_path / "greeting",
        verdicts={GREETING_QUESTION.text: [verdict_call(False, False)]},
    )
    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.lines.until("question.judged key=none")
    await s.close(stop, running)

    assert re.fullmatch(
        r"question\.judged key=none same=false example=false ms=\d+ late=false",
        judged_line(s, "none"),
    )
    assert [prompt for prompt in s.reasoning.voiced if prompt.system == ASK_PROMPT] == []
    assert not s.lines.starting("turn.pump")
    assert len(s.speaker.utterances) == 1


async def test_lesson_answers_are_scored_three_times(lead: MakeLead, tmp_path: Path) -> None:
    gate = asyncio.Event()
    p = await checking(
        lead,
        tmp_path,
        ("it grows", "answered_right"),
        scores=[score_call("covered")] * 3,
        score_gates=[gate] * 3,
    )
    s = p.s
    record = s.loop._record
    await s.lines.until("answer.scored idea=clip kind=sure")
    before = list(record.ideas["clip"].solid_scenes)
    await answer(p, 0)
    items = await scored_to(s, 3)
    unlanded = (record.answers[-1].status, list(record.ideas["clip"].solid_scenes))
    gate.set()
    await s.lines.until("answer.scored idea=clip kind=check")
    await p.close()

    assert [(i["question"], i["expects"], i["answer"]) for i in items] == [
        ("What happens next?", ["it grows"], "it grows")
    ] * 3
    assert unlanded == (None, before)
    assert record.answers[-1].status == "solid"
    assert record.ideas["clip"].solid_scenes == [*before, 0]


async def test_attempts_are_joined(lead: MakeLead, tmp_path: Path) -> None:
    p = await checking(
        lead, tmp_path, ("it shrinks", "answered_wrong"), ("it stays put", "answered_wrong")
    )
    s = p.s
    await answer(p, 0)
    await answer(p, 1)
    items = await scored_to(s, 6)
    await p.close()

    assert [item["answer"] for item in items] == [
        *["it shrinks"] * 3,
        *["Attempt 1: it shrinks\nAttempt 2: it stays put"] * 3,
    ]


async def test_an_after_reveal_answer_scores_once(lead: MakeLead, tmp_path: Path) -> None:
    labels = ["answered_wrong"] * 3 + ["answered_partly"]
    p = await checking(
        lead,
        tmp_path,
        *((f"try {n}", label) for n, label in enumerate(labels)),
        scores=[MISSING] * 9 + [score_call("covered")],
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    await s.lines.until("answer.scored idea=clip kind=after_reveal")
    items = await scored_to(s, 10)
    await p.close()

    assert len(items) == 10
    (line,) = s.lines.starting("answer.scored idea=clip kind=after_reveal")
    assert re.fullmatch(
        r"answer\.scored idea=clip kind=after_reveal status=solid agreed=True runs=1 ms=\d+", line
    )
    assert s.loop._record.ideas["clip"].status == "partial"


FILL_IN = "Her phone keeps only the full what?"
FILLED = [f"It grows as she keeps the latest copy. {FILL_IN}"]
NOT_YET_THEN_FILLED = (
    ("no idea", "not_yet"),
    ("it keeps some", ["answered_partly\n", *FILLED]),
    ("the full history", "answered_right"),
)


async def filled_in(lead: MakeLead, state_dir: Path, mode: str) -> tuple[Probing, list[object]]:
    p = await checking(lead, state_dir, *NOT_YET_THEN_FILLED)
    p.s.loop._lesson.mode = mode
    state = p.s.loop._asks[CHECK_ASK]
    blanks = []
    for k in range(3):
        await answer(p, k)
        blanks.append(state.blank)
    return p, blanks


WRONG_THEN_FILLED = (
    ("it shrinks", "answered_wrong"),
    ("it shrinks", ["answered_wrong\n", *FILLED]),
    ("the full history", "answered_right"),
)


async def prompted_in(lead: MakeLead, state_dir: Path) -> tuple[Probing, list[object]]:
    p = await checking(lead, state_dir, *WRONG_THEN_FILLED)
    state = p.s.loop._asks[CHECK_ASK]
    blanks = []
    for k in range(3):
        await answer(p, k)
        blanks.append((state.ladder.rung, state.blank))
    return p, blanks


async def test_a_fill_in_is_recorded_as_the_blank(lead: MakeLead, tmp_path: Path) -> None:
    p, blanks = await filled_in(lead, tmp_path / "worked", "worked")
    worked = [prompt.user_text for prompt in p.s.voice() if prompt.system == LIVE_PROMPT]
    rungs = p.s.lines.starting("ladder.rung key=clip:3")
    await p.close()
    p, open_blanks = await filled_in(lead, tmp_path / "open", "open")
    opened = [prompt.user_text for prompt in p.s.voice() if prompt.system == LIVE_PROMPT]
    await p.close()
    p, prompted = await prompted_in(lead, tmp_path / "prompt")
    inputs = [prompt.user_text for prompt in p.s.voice() if prompt.system == LIVE_PROMPT]
    await p.close()

    assert [line.split()[2] for line in rungs] == ["rung=hint", "rung=reveal"]
    assert blanks[:2] == [None, None] and open_blanks[:2] == [None, None]
    assert not [text for text in [*worked, *opened] if FILL_IN_LINE in text]
    assert prompted[:2] == [("hint", None), ("prompt", FILL_IN)]
    assert FILL_IN_LINE not in inputs[-2] and FILL_IN_LINE in inputs[-1].splitlines()
    assert FILL_IN in inputs[-1].split("Recent conversation")[0]


async def test_a_right_blank_counts_right(lead: MakeLead, tmp_path: Path) -> None:
    p, blanks = await prompted_in(lead, tmp_path)
    items = await scored_to(p.s, 7)
    state = p.s.loop._asks[CHECK_ASK]
    await p.close()

    assert [blank for _, blank in blanks] == [None, FILL_IN, None]
    assert state.resolved and state.kind == "check"
    answers = [str(item["answer"]) for item in items]
    final = [text for text in answers if text.endswith("Attempt 3: the full history")]
    assert final and {text.splitlines()[0] for text in final} == {f"{FILL_IN_ASKED}{FILL_IN}"}
    assert not [text for text in answers if text not in final and FILL_IN_ASKED in text]


async def test_an_unsure_after_a_reveal_is_not_reasked(lead: MakeLead, tmp_path: Path) -> None:
    unsure = (NOT_SURE, ["not_yet\n", "It keeps the latest copy because each save replaces it."])
    p = await checking(lead, tmp_path, *NOT_YET_THEN_FILLED[:2], unsure)
    p.s.loop._lesson.mode = "worked"
    state = p.s.loop._asks[CHECK_ASK]
    for k in range(2):
        await answer(p, k)
    revealed = (state.ladder.rung, state.kind, state.blank)
    mark = len(p.s.reasoning.voiced)
    await answer(p, 2)
    await p.close()

    live = [prompt for prompt in p.s.voice() if prompt.system == LIVE_PROMPT][-1].user_text
    assert revealed == ("reveal", "after_reveal", None)
    assert AFTER_REVEAL_LINE in live.splitlines()
    assert f"The question with the part missing: {FILL_IN}" not in live
    put = live.split("Questions already put on this question:\n")[1].split("Recent")[0]
    assert f"- {FILL_IN}" in put.splitlines()
    assert FILL_IN_LINE not in live
    assert not [
        prompt
        for prompt in p.s.reasoning.voiced[mark:]
        if prompt.system == ASK_PROMPT and FILL_IN in prompt.user_text.split("Recent")[0]
    ]
    assert state.resolved


async def test_unclear_waits_for_confirmation(lead: MakeLead, tmp_path: Path) -> None:
    p = await checking(lead, tmp_path, ("the clip", "unclear"), ("yes the clip", "answered_right"))
    s = p.s
    await answer(p, 0)
    await answer(p, 1)
    items = await scored_to(s, 3)
    await p.close()

    assert [item["answer"] for item in items] == ["the clip\nConfirmation: yes the clip"] * 3
    assert len(scored_items(s)) == len(SCORES) + 4
    assert s.speaker.utterances[-1][:3] == [*NUDGE, teach_text("clip", 3)]


async def test_go_on_reasks_without_moving_the_ladder(lead: MakeLead, tmp_path: Path) -> None:
    p = await checking(lead, tmp_path, ("go on", "go_on"))
    s = p.s
    await answer(p, 0)
    await p.close()

    assert s.speaker.utterances[-1] == [ask_text("clip", 3)]
    assert s.loop._asks[CHECK_ASK].ladder.rung is None


async def test_a_third_go_on_reveals(lead: MakeLead, tmp_path: Path) -> None:
    go_ons = [("go on", "go_on")] * 2
    p = await checking(lead, tmp_path, *go_ons, ("go on", f"go_on\n{REVEALED}"))
    s = p.s
    state = s.loop._asks[CHECK_ASK]
    seen = []
    for k in range(3):
        await answer(p, k)
        seen.append((state.ladder.rung, state.kind))
    await p.close()

    asked = [ask_text("clip", 3)]
    assert s.speaker.utterances[-3:] == [asked, asked, [REVEALED]]
    assert seen == [(None, "check"), (None, "check"), ("reveal", "after_reveal")]
    assert s.lines.starting("reply.reveal_after_reasks") == [
        "reply.reveal_after_reasks turn_id=turn-13 key=clip:3"
    ]
    inputs = [prompt.user_text for prompt in s.voice()[-3:]]
    go_on_line = "If the learner asks to go on: "
    assert [go_on_line in text for text in inputs] == [False, False, True]
    assert go_on_line + RUNG_TEXT["reveal"] in inputs[2].splitlines()

    between = [*go_ons, ("it shrinks", "answered_wrong")]
    p = await checking(lead, tmp_path / "between", *between, ("go on", "go_on"))
    s = p.s
    for k in range(4):
        await answer(p, k)
    await p.close()

    assert go_on_line not in s.voice()[-1].user_text
    assert s.speaker.utterances[-1] == asked
    assert s.loop._asks[CHECK_ASK].ladder.rung == "hint"
    assert s.lines.starting("reply.reveal_after_reasks") == []


async def test_a_settle_behind_the_cursor_keeps_answers_resolved(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await checking(lead, tmp_path, ("it grows", "answered_right"))
    s = p.s
    s.page.fires = False
    await answer(p, 0)
    acked, at = s.loop._lesson.acked, s.loop._lesson.position()
    settle = {**RESTORE, "scene_id": s.page.scene_id, "step": s.page.step}
    s.page.reply({**settle, "revision": s.page.revision})
    resolved = [s.loop._asks[key].resolved for key in (("clip", 1), CHECK_ASK)]
    s.page.reply({**settle, "step": 1, "revision": s.page.revision})
    restored = [s.loop._asks[key].resolved for key in (("clip", 1), CHECK_ASK)]
    await p.close()

    assert (acked.scene, acked.step) < (at.scene, at.step)
    assert resolved == [True, True]
    assert restored == [True, False]
    assert s.loop._asks[("clip", 1)].kind == "sure"


async def test_go_on_after_a_reveal_asks_for_a_say_back_then_moves_on(
    lead: MakeLead, tmp_path: Path
) -> None:
    turns = [*[("it shrinks", "answered_wrong")] * 3, *[("go on", "go_on")] * 2]
    p = await checking(lead, tmp_path, *turns, scores=[MISSING] * 9)
    s = p.s
    state = s.loop._asks[CHECK_ASK]
    for k in range(4):
        await answer(p, k)
    held = (state.kind, state.said_back, state.resolved, s.loop._lesson.asking())
    await scored_to(s, 9)
    await answer(p, 4)
    await p.close()

    lives = [prompt.user_text for prompt in s.voice() if prompt.system == LIVE_PROMPT]
    assert SAY_BACK_LINE in lives[-2].splitlines() and SAY_BACK_LINE not in lives[-1]
    (said_back,) = asked_kind(s, "say_back")
    assert f"Pending question: {state.question.text}" in said_back.user_text.splitlines()
    assert s.speaker.utterances[-2] == clauses(state.question.text)
    assert [ask_text("clip", 3)] not in s.speaker.utterances[-2:]
    assert held == ("after_reveal", True, False, CHECK_ASK)
    assert s.lines.starting("reply.reveal_after_reasks") == []
    assert state.resolved
    assert s.speaker.utterances[-1][0] == teach_text("clip", 3)
    assert len(scored_items(s)) == len(SCORES) + 1 + 9


async def test_go_on_after_a_reveal_directs_a_say_back(lead: MakeLead, tmp_path: Path) -> None:
    turns = [*[("it shrinks", "answered_wrong")] * 3, ("go on", ["go_on\n", "Put it your way."])]
    p = await checking(lead, tmp_path, *turns, scores=[MISSING] * 9)
    s = p.s
    for k in range(4):
        await answer(p, k)
    await p.close()

    live = [prompt for prompt in s.voice() if prompt.system == LIVE_PROMPT][-1]
    assert SAY_BACK_LINE in live.user_text.splitlines()
    assert len(asked_kind(s, "say_back")) == 1
    question = s.loop._asks[CHECK_ASK].question.text
    assert s.speaker.utterances[-1] == ["Put it your way.", *clauses(question)]
    assert s.lines.starting("reply.followed turn_id=turn-14") == [
        "reply.followed turn_id=turn-14 n=1"
    ]
    assert "question.asked turn_id=turn-14 kind=say_back key=clip:3" in s.lines.lines


async def test_a_say_back_answer_is_scored_as_an_explain_back(
    lead: MakeLead, tmp_path: Path
) -> None:
    turns = [*[("it shrinks", "answered_wrong")] * 3, ("go on", "go_on")]
    p = await checking(
        lead,
        tmp_path,
        *turns,
        ("it caps the ratio", "answered_partly"),
        scores=[MISSING] * 9 + [score_call("covered")],
    )
    s = p.s
    for k in range(5):
        await answer(p, k)
    await s.lines.until("answer.scored idea=clip kind=after_reveal")
    items = await scored_to(s, 10)
    await p.close()

    assert s.speaker.utterances[-2] == clauses(s.loop._asks[CHECK_ASK].question.text)
    assert s.loop._asks[CHECK_ASK].resolved
    assert items[-1]["answer"].endswith("Attempt 4: it caps the ratio")
    assert s.speaker.utterances[-1][:2] == [NUDGE[0], teach_text("clip", 3)]


async def test_the_history_takes_not_yet_at_once(lead: MakeLead, tmp_path: Path) -> None:
    p = await checking(lead, tmp_path, ("not sure yet", "not_yet"))
    s = p.s
    after_prediction = list(s.loop._record.answers)
    await answer(p, 0)
    await p.close()

    assert after_prediction == []
    (entry,) = s.loop._record.answers
    assert (entry.ideas, entry.kind, entry.not_yet, entry.status) == (["clip"], "check", True, None)


async def test_a_fixed_lesson_scores_nothing() -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    labels = [spoken_chunks(["answered_wrong\nNot quite."]) for _ in range(2)]
    reasoning = FakeReasoning(log, [], speaker.received, turns=labels)
    gates = [asyncio.Event() for _ in labels]
    stop = asyncio.Event()
    source = ScriptedSource(
        [item for gate in gates for item in (gate, EndOfTurn(text="two"))] + [stop]
    )
    loop = split_loop(log, source, speaker, reasoning, page)

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    state = loop._asks[("ratio", 2)]
    opened = (state.kind, state.question)
    rungs = []
    for n, gate in enumerate(gates, start=2):
        await turn_after(source, gate, f"turn-{n}")
        rungs.append(state.ladder.rung)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    step = LESSON.scenes[0].steps[1]
    assert opened == ("check", MapQuestion(text=step.ask, expects=step.expects))
    assert rungs == ["hint", "prompt"]
    assert [name for name, _ in reasoning.every if name == SCORE_TOOL] == []


class Timeline:
    def __init__(self) -> None:
        self.now = 0.0
        self.changed = asyncio.Event()
        self._sleepers: list[tuple[float, asyncio.Future[None]]] = []

    def __call__(self) -> float:
        return self.now

    async def pace(self, wait: float) -> None:
        woken = asyncio.get_running_loop().create_future()
        self._sleepers.append((self.now + wait, woken))
        self.changed.set()
        await woken

    def due(self) -> list[float]:
        return [due for due, woken in self._sleepers if not woken.done()]

    async def sleeping(self, due: float) -> None:
        async def seen() -> None:
            while due not in self.due():
                self.changed.clear()
                await self.changed.wait()

        await asyncio.wait_for(seen(), HANG_GUARD_S)

    def advance(self, to: float) -> None:
        self.now = to
        for due, woken in self._sleepers:
            if due <= to and not woken.done():
                woken.set_result(None)


def kind_at_ratio(kind: AskKind) -> LessonPlan:
    plan = LESSON.model_copy(deep=True)
    plan.scenes[0].steps[1].kind = kind
    return plan


def windowed(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        m.split(" ms=")[0] if m.startswith("turn.spoken") else m
        for m in session_messages(caplog)
        if m.startswith(("turn.window ", "turn.spoken "))
    ]


async def split_windows(
    caplog: pytest.LogCaptureFixture,
    plan: LessonPlan,
    mode: Mode | None = None,
    answers: Sequence[str] = (),
) -> tuple[list[int], list[str]]:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = FakeReasoning(
        log, [], speaker.received, turns=[spoken_chunks([answer]) for answer in answers]
    )
    gates = [asyncio.Event() for _ in answers]
    stop = asyncio.Event()
    source = ScriptedSource(
        [item for gate in gates for item in (gate, EndOfTurn(text="one"))] + [stop]
    )
    loop = split_loop(log, source, speaker, reasoning, page, cfg=lesson_cfg(plan))
    loop._lesson.mode = mode
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        for n, gate in enumerate(gates, start=2):
            await turn_after(source, gate, f"turn-{n}")
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)
    return source.windows, windowed(caplog)


async def probe_window(
    lead: MakeLead, state_dir: Path, used: Sequence[QuestionKind]
) -> tuple[list[int], list[str]]:
    p = await probing(lead, state_dir)
    assert p.s.loop._probe is not None
    for kind in used:
        p.s.loop._probe.asked(Ask("advantage", kind), 0.0)
    await p.turn(0)
    await p.close()
    lines = [line for line in p.s.lines.lines if line.startswith(("turn.window ", "probe.asked"))]
    return p.s.source.windows, lines


async def test_long_windows_follow_open_questions(
    caplog: pytest.LogCaptureFixture, lead: MakeLead, tmp_path: Path
) -> None:
    explained = await split_windows(
        caplog, kind_at_ratio("explain_back"), answers=["answered_right\nYes, they agree."]
    )
    opened = await split_windows(caplog, kind_at_ratio("predict"), mode="open")
    worked = await split_windows(caplog, kind_at_ratio("predict"), mode="worked")
    checked = await split_windows(caplog, LESSON)

    assert explained == (
        [LONG_WINDOW_MS, SILENCE_WINDOW_MS],
        [
            f"turn.window ms={LONG_WINDOW_MS}",
            "turn.spoken turn_id=turn-1",
            "turn.spoken turn_id=turn-2",
            f"turn.window ms={SILENCE_WINDOW_MS}",
        ],
    )
    assert opened == (
        [LONG_WINDOW_MS],
        [f"turn.window ms={LONG_WINDOW_MS}", "turn.spoken turn_id=turn-1"],
    )
    assert worked == ([], ["turn.spoken turn_id=turn-1"])
    assert checked == ([], ["turn.spoken turn_id=turn-1"])

    p = await committing(lead, tmp_path / "commit", **gated_routes())
    await trust_turn(p)
    await p.close()
    window = f"turn.window ms={LONG_WINDOW_MS}"
    assert p.s.source.windows == [LONG_WINDOW_MS]
    assert p.s.lines.lines.index(window) < p.s.lines.lines.index(
        next(line for line in p.s.lines.lines if line.startswith("turn.spoken turn_id=turn-7"))
    )
    assert p.s.loop._phase == "predicting"

    first = await probe_window(lead, tmp_path / "first", [])
    again = await probe_window(lead, tmp_path / "again", ["predict"])
    assert first == ([LONG_WINDOW_MS], ["probe.asked idea=policy kind=explain n=1", window])
    assert again == ([LONG_WINDOW_MS], ["probe.asked idea=policy kind=explain n=2", window])

    p = await probing(
        lead,
        tmp_path / "follow",
        told(FIRST_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("answered_partly", FOLLOW_UP)],
    )
    await p.turn(0)
    await p.turn(1)
    await p.close()
    assert "probe.asked idea=policy kind=follow_up n=2" in p.s.lines.lines
    assert p.s.source.windows == [LONG_WINDOW_MS, SILENCE_WINDOW_MS]


async def fire_pump(loop: TurnLoop, timeline: Timeline, turn_id: str) -> None:
    end = loop._played_end
    assert end is not None
    await timeline.sleeping(end)
    timeline.advance(end)
    await timeline.sleeping(end + HINT_AFTER_S)
    timer = loop._pump_timer
    assert timer is not None
    timeline.advance(end + HINT_AFTER_S)
    await asyncio.wait_for(timer, HANG_GUARD_S)
    await asyncio.wait_for(asyncio.wait([turn_task(turn_id)]), HANG_GUARD_S)


def asked_kind(s: Lead, kind: str) -> list[TurnPrompt]:
    return [
        prompt
        for prompt in s.reasoning.voiced
        if prompt.system == ASK_PROMPT and prompt.user_text.splitlines()[1] == ASK_KINDS[kind]
    ]


async def test_the_hint_comes_at_twenty_seconds(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await checking(
        lead, tmp_path, ("two", "answered_partly"), clock=timeline, pump_pace=timeline.pace
    )
    s = p.s
    await answer(p, 0)
    state = s.loop._asks[s.loop._lesson.asking()]
    end = s.loop._played_end
    assert end is not None
    await timeline.sleeping(end)
    timeline.advance(end)
    await timeline.sleeping(end + HINT_AFTER_S)
    made = list(asked_kind(s, "hint"))
    timer = s.loop._pump_timer
    assert timer is not None
    spoken = len(s.speaker.utterances)
    timeline.advance(end + HINT_AFTER_S - 0.1)
    await asyncio.wait([timer], timeout=0)
    early = (s.loop._dispatched, len(s.speaker.utterances), timer.done())
    timeline.advance(end + HINT_AFTER_S)
    await asyncio.wait_for(timer, HANG_GUARD_S)
    await asyncio.wait_for(asyncio.wait([turn_task("turn-12")]), HANG_GUARD_S)
    hinted = list(s.speaker.utterances[-1])
    quiet = s.loop._pump_timer
    later = (s.loop._dispatched, quiet and quiet.get_name(), len(asked_kind(s, "hint")))
    await p.close()

    (call,) = made
    lines = call.user_text.splitlines()
    assert f"Pending question: {state.question.text}" in lines
    assert "Help so far on this question: pump" in lines
    assert early == (11, spoken, False)
    assert hinted == HINT_CLAUSES
    assert later == (12, "quiet-pump", 1)

    timeline = Timeline()
    p = await probing(
        lead, tmp_path / "spoke", [SpeechStarted()], clock=timeline, pump_pace=timeline.pace
    )
    await p.turn(0)
    s = p.s
    end = s.loop._played_end
    assert end is not None
    await timeline.sleeping(end)
    timeline.advance(end)
    await timeline.sleeping(end + HINT_AFTER_S)
    timer = s.loop._pump_timer
    assert timer is not None
    timeline.advance(end + 19.0)
    await pull_past(s.source, p.gates[1])
    timeline.advance(end + HINT_AFTER_S)
    await asyncio.gather(timer, return_exceptions=True)
    spoke = (timer.cancelled(), s.loop._dispatched, len(s.speaker.utterances))
    await p.close()

    assert len(asked_kind(s, "hint")) == 1
    assert spoke == (True, 2, 2)
    assert [line for line in s.lines.starting("question.asked") if "kind=hint" in line] == []
    own = ("reply.followed", "reply.cut", "tag.dropped", "reply.retried")
    assert [
        line for line in s.lines.lines if line.startswith(own) and "turn_id=turn-3" in line.split()
    ] == []


async def test_a_released_hint_logs_its_question_under_its_turn(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await checking(
        lead, tmp_path, ("two", "answered_partly"), clock=timeline, pump_pace=timeline.pace
    )
    s = p.s
    await answer(p, 0)
    idea, n = s.loop._lesson.asking()
    await fire_pump(s.loop, timeline, "turn-12")
    await p.close()

    asked = f"question.asked turn_id=turn-12 kind=hint key={idea}:{n}"
    assert s.lines.lines.count(asked) == 1
    assert s.lines.lines.index(asked) > s.lines.lines.index(f"turn.pump key={idea}:{n}")


async def test_a_hint_followed_to_its_question_logs_under_its_call(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        clock=timeline,
        pump_pace=timeline.pace,
        voiced={
            ASK_PROMPT: [
                spoken_chunks([asked_text("policy")]),
                spoken_chunks([HINT_CLUE]),
                spoken_chunks(["What does it carry?"]),
            ]
        },
    )
    await p.turn(0)
    await fire_pump(p.s.loop, timeline, "turn-3")
    await p.close()

    assert p.s.lines.starting("reply.followed turn_id=hint-3") == [
        "reply.followed turn_id=hint-3 n=1"
    ]
    assert p.s.lines.starting("reply.followed turn_id=turn-3") == []
    assert p.s.lines.starting("question.asked turn_id=turn-3") == [
        "question.asked turn_id=turn-3 kind=hint key=policy:explain"
    ]


async def test_a_hinted_probe_answer_is_scored_with_the_hint(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("answered_right")],
        clock=timeline,
        pump_pace=timeline.pace,
    )
    await p.turn(0)
    await fire_pump(p.s.loop, timeline, "turn-3")
    await turn_after(p.s.source, p.gates[1], "turn-4")
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 1), HANG_GUARD_S)
    await p.close()

    scored = json.loads(p.s.reasoning.side_prompts[SCORE_TOOL][0].user_text)
    assert scored["answer"] == f"{HINT_GIVEN}{''.join(HINTED)}\n{FIRST_ANSWER}"


HINT_CLUE = "Think of the ferry."


async def test_an_answer_barging_in_mid_hint_is_scored_with_what_was_said(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        quick(FIRST_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("answered_right")],
        clock=timeline,
        pump_pace=timeline.pace,
        speaker_for=lambda log: HeldOnSpeaker(log, HINT_CLUE),
        voiced={
            ASK_PROMPT: [
                spoken_chunks([asked_text("policy")]),
                spoken_chunks([f"{HINT_CLUE} ", "What does the policy choose?"]),
            ]
        },
    )
    await p.turn(0)
    s = p.s
    end = s.loop._played_end
    assert end is not None
    await timeline.sleeping(end)
    timeline.advance(end)
    await timeline.sleeping(end + HINT_AFTER_S)
    timer = s.loop._pump_timer
    assert timer is not None
    timeline.advance(end + HINT_AFTER_S)
    await asyncio.wait_for(timer, HANG_GUARD_S)
    await asyncio.wait_for(s.speaker.held.wait(), HANG_GUARD_S)
    hinting = turn_task("turn-3")
    await turn_after(s.source, p.gates[1], "turn-4")
    await asyncio.wait_for(s.reasoning.sided(SCORE_TOOL, 1), HANG_GUARD_S)
    await p.close()

    assert s.speaker.utterances[2] == [HINT_CLUE]
    assert hinting.cancelled()
    scored = json.loads(s.reasoning.side_prompts[SCORE_TOOL][0].user_text)
    assert scored["answer"] == f"{HINT_GIVEN}{HINT_CLUE}\n{FIRST_ANSWER}"


async def test_a_hint_followed_by_a_question_reaches_the_score_spaced(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("answered_right")],
        clock=timeline,
        pump_pace=timeline.pace,
        voiced={
            ASK_PROMPT: [
                spoken_chunks([asked_text("policy")]),
                spoken_chunks([HINT_CLUE]),
                spoken_chunks(["What does it carry?"]),
            ]
        },
    )
    await p.turn(0)
    await fire_pump(p.s.loop, timeline, "turn-3")
    await turn_after(p.s.source, p.gates[1], "turn-4")
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 1), HANG_GUARD_S)
    await p.close()

    assert p.s.speaker.utterances[2] == [HINT_CLUE, "What does it carry?"]
    scored = json.loads(p.s.reasoning.side_prompts[SCORE_TOOL][0].user_text)
    assert scored["answer"] == f"{HINT_GIVEN}{HINT_CLUE} What does it carry?\n{FIRST_ANSWER}"


async def test_a_hint_reaches_only_the_answer_right_after_it(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        told("What is a policy anyway?"),
        told(FIRST_ANSWER),
        replies=[
            LEAD_DELTAS,
            probe_reply("side_question", "What does it choose?"),
            probe_reply("answered_right"),
        ],
        clock=timeline,
        pump_pace=timeline.pace,
    )
    await p.turn(0)
    await fire_pump(p.s.loop, timeline, "turn-3")
    hinted = p.s.loop._hint_given
    await turn_after(p.s.source, p.gates[1], "turn-4")
    await turn_after(p.s.source, p.gates[2], "turn-5")
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 1), HANG_GUARD_S)
    await p.close()

    assert hinted == ("policy:explain", "".join(HINTED))
    assert "probe.label idea=policy label=side_question fast=False" in p.s.lines.lines
    assert {item["answer"] for item in scored_items(p.s)} == {FIRST_ANSWER}


async def test_silence_after_the_background_question_re_invites(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await probing(lead, tmp_path, clock=timeline, pump_pace=timeline.pace)
    s = p.s
    await fire_pump(s.loop, timeline, "turn-2")
    re_invited = list(s.speaker.utterances[1])
    await turn_after(s.source, p.gates[0], "turn-3")
    await p.close()

    (call,) = asked_kind(s, "background_again")
    assert "The running example" not in call.user_text and VIEW.example not in call.user_text
    assert "Pending question" not in call.user_text
    assert re_invited == VOICED[ASK_PROMPT]
    assert "turn.pump key=background" in s.lines.lines
    assert s.lines.starting("question.asked turn_id=turn-2") == [
        "question.asked turn_id=turn-2 kind=hint key=background"
    ]
    assert asked_kind(s, "hint") == []


async def test_the_greeting_follow_up_carries_its_own_kind(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path)
    stop = asyncio.Event()
    s = lead([stop], voiced={GREETING_PROMPT: [spoken_chunks(["Hi, today is PPO."])]})

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    (call,) = [prompt for prompt in s.reasoning.voiced if prompt.system == ASK_PROMPT]
    lines = call.user_text.splitlines()
    assert lines[1] == ASK_KINDS["greeting_again"]
    assert "has been quiet" not in call.user_text
    assert "The running example" not in call.user_text
    assert s.speaker.utterances[0] == [HELLO, "Hi, today is PPO.", *VOICED[ASK_PROMPT]]
    assert "question.asked turn_id=turn-1 kind=greeting key=none" in s.lines.lines


async def test_the_hint_turn_moves_nothing_and_reaches_no_prompt(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await checking(
        lead,
        tmp_path,
        ("two", "answered_partly"),
        ("three", "answered_wrong"),
        clock=timeline,
        pump_pace=timeline.pace,
    )
    s = p.s
    await answer(p, 0)
    key = s.loop._lesson.asking()
    state = s.loop._asks[key]
    before = (s.loop._lesson.position(), key, state.kind, state.ladder.rung)
    mark = len(s.log)
    await fire_pump(s.loop, timeline, "turn-12")
    after = (s.loop._lesson.position(), s.loop._lesson.asking(), state.kind, state.ladder.rung)
    pumped = s.log[mark:]
    await turn_after(s.source, p.gates[9], "turn-13")
    await p.close()

    assert s.speaker.utterances[11] == HINT_CLAUSES
    assert sent(pumped, "lesson.cue") == []
    assert after == before
    assert f"turn.pump key={key[0]}:{key[1]}" in s.lines.lines
    assert not [
        prompt
        for _, prompt in s.reasoning.every
        if PUMP_TEXT in prompt.user_text or any(m.content == PUMP_TEXT for m in prompt.history)
    ]
    assert s.speaker.utterances[12] == NUDGE


def ask_kinds_after(s: Lead, mark: int) -> list[str]:
    return [
        prompt.user_text.splitlines()[1]
        for prompt in s.reasoning.voiced[mark:]
        if prompt.system == ASK_PROMPT
    ]


async def test_a_silence_hint_spends_the_rung(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await checking(
        lead, tmp_path, ("no idea", "not_yet"), clock=timeline, pump_pace=timeline.pace
    )
    s = p.s
    state = s.loop._asks[CHECK_ASK]
    await fire_pump(s.loop, timeline, "turn-11")
    hinted = (state.ladder.hinted, state.ladder.rung)
    await turn_after(s.source, p.gates[8], "turn-12")
    await p.close()

    assert len(asked_kind(s, "hint")) == 1
    assert hinted == (True, None)
    assert state.ladder.rung == "prompt"
    assert s.lines.starting("ladder.rung key=clip:3") == [
        "ladder.rung key=clip:3 rung=prompt attempts=1"
    ]
    live = [prompt for prompt in s.voice() if prompt.system == LIVE_PROMPT][-1]
    assert f"If the learner says not yet: {RUNG_TEXT['prompt']}" in live.user_text.splitlines()


async def test_a_hint_sees_the_clues_already_given(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await checking(
        lead, tmp_path, ("it grows", "answered_right"), clock=timeline, pump_pace=timeline.pace
    )
    s = p.s
    await fire_pump(s.loop, timeline, "turn-11")
    first = s.said()[-1]
    await turn_after(s.source, p.gates[8], "turn-12")
    asked = s.loop._lesson.asking()
    await fire_pump(s.loop, timeline, "turn-13")
    await p.close()

    early, late = asked_kind(s, "hint")
    assert asked == ("clip", 5)
    assert "Clues already given on this idea:" not in early.user_text
    lines = late.user_text.split("Recent conversation")[0].splitlines()
    at = lines.index("Clues already given on this idea:")
    assert lines[at + 1] == f"- {first}"
    assert "Never give again a clue listed under clues already given" in ASK_KINDS["hint"]


async def test_a_hint_rung_sees_the_clues_already_given(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await checking(
        lead,
        tmp_path,
        ("it grows", "answered_right"),
        ("no idea", "not_yet"),
        clock=timeline,
        pump_pace=timeline.pace,
    )
    s = p.s
    await fire_pump(s.loop, timeline, "turn-11")
    first = s.said()[-1]
    await turn_after(s.source, p.gates[8], "turn-12")
    asked = s.loop._lesson.asking()
    await turn_after(s.source, p.gates[9], "turn-13")
    await p.close()

    (live,) = [
        prompt
        for prompt in s.voice()
        if prompt.system == LIVE_PROMPT and prompt.user_text.endswith("says: no idea")
    ]
    lines = live.user_text.split("Recent conversation")[0].splitlines()
    assert asked == ("clip", 5)
    assert f"If the learner says not yet: {RUNG_TEXT['hint']}" in lines
    at = lines.index("Clues already given on this idea:")
    assert lines[at + 1] == f"- {first}"
    assert "never give again a clue listed under clues already given" in RUNG_TEXT["hint"]


async def test_a_hint_rung_arms_no_silence_hint(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await checking(
        lead, tmp_path, ("no idea", "not_yet"), clock=timeline, pump_pace=timeline.pace
    )
    s = p.s
    await answer(p, 0)
    rung = s.loop._asks[CHECK_ASK].ladder.rung
    armed = s.loop._pump_timer
    await p.close()

    assert rung == "hint"
    assert "clip:3" in s.loop._hinted
    assert armed is not None and armed.get_name() == "quiet-pump"
    assert asked_kind(s, "hint") == []
    assert not [line for line in s.lines.lines if line.startswith("turn.pump")]


async def test_a_reaction_after_a_reveal_asks_nothing_before_the_scene_goes_on(
    lead: MakeLead, tmp_path: Path
) -> None:
    labels = ["answered_wrong"] * 3 + ["not_yet"]
    p = await checking(lead, tmp_path, *((f"try {n}", label) for n, label in enumerate(labels)))
    s = p.s
    for k in range(4):
        await answer(p, k)
    await p.close()

    assert s.lines.starting("said.cut turn_id=turn-13") == []
    assert s.lines.starting("said.cut turn_id=turn-14") == [
        "said.cut turn_id=turn-14 kind=question"
    ]
    assert s.speaker.utterances[-2] == NUDGE
    assert s.speaker.utterances[-1][:2] == [NUDGE[0], teach_text("clip", 3)]
    assert s.loop._asks[CHECK_ASK].resolved


async def fire_quiet(loop: TurnLoop, timeline: Timeline, turn_id: str, past: float = 0.0) -> float:
    async def armed() -> None:
        while not timeline.due():
            timeline.changed.clear()
            await timeline.changed.wait()

    await asyncio.wait_for(armed(), HANG_GUARD_S)
    (due,) = timeline.due()
    timer = loop._pump_timer
    assert timer is not None and timer.get_name() == "quiet-pump"
    timeline.advance(max(due, past))
    await asyncio.wait_for(timer, HANG_GUARD_S)
    await asyncio.wait_for(asyncio.wait([turn_task(turn_id)]), HANG_GUARD_S)
    return due


def quiet_prompts(s: Lead) -> list[TurnPrompt]:
    return [
        prompt
        for prompt in s.voice()
        if prompt.system == LIVE_PROMPT and prompt.user_text.endswith(f"says: {QUIET_TEXT}")
    ]


async def release(p: Probing) -> None:
    for gate in p.gates:
        gate.set()
    await p.close()


async def test_a_second_silence_after_the_hint_plays_a_due_catch_up(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await checking(lead, tmp_path, clock=timeline, pump_pace=timeline.pace)
    s = p.s
    state = s.loop._asks[CHECK_ASK]
    await fire_pump(s.loop, timeline, "turn-11")
    scene_id = f"clip{CATCH_UP_SUFFIX}"
    s.loop._lesson.built[scene_id] = built_scene(scene_id)
    s.loop._lesson.scripts[scene_id] = [
        ScriptChunk(step=n, question=False, text=teach_text(scene_id, n)) for n in (1, 2, 3)
    ]
    s.loop._catch_ups_due.append(Due("clip", False, "drop_back"))
    scored = len(s.reasoning.side_prompts[SCORE_TOOL])
    await fire_quiet(s.loop, timeline, "turn-12")
    plan = [scene.id for scene in s.loop._lesson.plan.scenes]
    await release(p)

    assert "turn.pump key=clip:3 kind=catch_up" in s.lines.lines
    assert s.lines.starting("catch_up.played") == [
        "catch_up.played idea=clip built=True scripted=True why=drop_back"
    ]
    assert plan[:2] == ["clip", scene_id]
    assert state.resolved
    assert s.speaker.utterances[11][:3] == [teach_text(scene_id, n) for n in (1, 2, 3)]
    assert quiet_prompts(s) == []
    assert len(asked_kind(s, "hint")) == 1
    assert len(s.reasoning.side_prompts[SCORE_TOOL]) == scored


async def test_a_second_silence_after_the_hint_moves_the_ladder_on(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await checking(lead, tmp_path, ([], "not_yet"), clock=timeline, pump_pace=timeline.pace)
    s = p.s
    state = s.loop._asks[CHECK_ASK]
    await fire_pump(s.loop, timeline, "turn-11")
    hinted_at = timeline.now
    scored = len(s.reasoning.side_prompts[SCORE_TOOL])
    due = await fire_quiet(s.loop, timeline, "turn-12")
    await release(p)

    assert due - hinted_at >= HINT_AFTER_S
    assert "turn.pump key=clip:3 kind=not_yet" in s.lines.lines
    assert state.ladder.rung == "prompt"
    assert state.attempts == []
    assert s.lines.starting("ladder.rung key=clip:3") == [
        "ladder.rung key=clip:3 rung=prompt attempts=1"
    ]
    (live,) = quiet_prompts(s)
    lines = live.user_text.splitlines()
    assert f"If the learner says not yet: {RUNG_TEXT['prompt']}" in lines
    assert not [
        line for line in lines if line.startswith(("If the answer is", "If the learner asks"))
    ]
    assert s.speaker.utterances[11] == NUDGE
    assert len(asked_kind(s, "hint")) == 1
    assert len(s.reasoning.side_prompts[SCORE_TOOL]) == scored


async def test_a_silence_never_repeats_the_spent_hint(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await checking(
        lead,
        tmp_path,
        ([], "not_yet"),
        ([], "not_yet"),
        ([], "not_yet"),
        clock=timeline,
        pump_pace=timeline.pace,
    )
    s = p.s
    state = s.loop._asks[CHECK_ASK]
    await fire_pump(s.loop, timeline, "turn-11")
    mark = len(s.reasoning.voiced)
    rungs = []
    for n in (12, 13, 14):
        await fire_quiet(s.loop, timeline, f"turn-{n}")
        rungs.append((state.kind, state.ladder.rung, state.resolved))
    asking = s.loop._lesson.asking()
    armed = s.loop._pump_timer
    await release(p)

    assert rungs == [
        ("check", "prompt", False),
        ("after_reveal", "reveal", False),
        ("after_reveal", "reveal", True),
    ]
    assert s.lines.starting("turn.pump key=clip:3") == [
        "turn.pump key=clip:3",
        *["turn.pump key=clip:3 kind=not_yet"] * 3,
    ]
    assert s.lines.starting("question.asked turn_id=turn-11") == [
        "question.asked turn_id=turn-11 kind=hint key=clip:3"
    ]
    assert len(asked_kind(s, "hint")) == 1
    assert ask_kinds_after(s, mark) == []
    assert [RUNG_TEXT["hint"] in prompt.user_text for prompt in quiet_prompts(s)] == [False] * 3
    assert asking == ("clip", 5)
    assert s.lines.starting("lesson.lost") == ["lesson.lost on=True why=not_yet_streak"]
    assert armed is not None and armed.get_name() == "quiet-pump"


async def test_a_quiet_rung_that_puts_the_question_again_is_cut(
    lead: MakeLead, tmp_path: Path
) -> None:
    filled = ["not_yet\n", "It keeps growing. ", "It grows by what?"]
    timeline = Timeline()
    p = await checking(
        lead,
        tmp_path,
        ([], ["not_yet\n", ask_text("clip", 3)]),
        ([], filled),
        clock=timeline,
        pump_pace=timeline.pace,
    )
    s = p.s
    await fire_pump(s.loop, timeline, "turn-11")
    mark = len(s.voice())
    await fire_quiet(s.loop, timeline, "turn-12")
    await release(p)

    first, second = [prompt for prompt in s.voice()[mark:] if prompt.system == LIVE_PROMPT]
    assert first.user_text.endswith(f"says: {QUIET_TEXT}")
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('put_again', ())])}"
    assert s.lines.starting("said.cut turn_id=turn-12") == [
        "said.cut turn_id=turn-12 kind=put_again"
    ]
    assert s.speaker.utterances[11] == ["It keeps growing.", "It grows by what?"]
    assert s.loop._asks[CHECK_ASK].ladder.rung == "prompt"


async def test_a_silence_hint_that_puts_the_question_again_is_cut(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await checking(lead, tmp_path, clock=timeline, pump_pace=timeline.pace)
    s = p.s
    s.reasoning._voiced[ASK_PROMPT] = deque(
        [spoken_chunks([ask_text("clip", 3)]), spoken_chunks(HINTED)]
    )
    await fire_pump(s.loop, timeline, "turn-11")
    await release(p)

    first, second = asked_kind(s, "hint")
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('put_again', ())])}"
    put = first.user_text.split("Questions already put on this question:\n")[1]
    assert put.splitlines()[0] == f"- {ask_text('clip', 3)}"
    assert s.lines.starting("said.cut") == ["said.cut turn_id=hint-11 kind=put_again"]
    assert s.speaker.utterances[10] == HINT_CLAUSES


async def test_a_short_hint_question_is_listed_as_put_with_the_sentence_before_it(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await checking(lead, tmp_path, ([], "not_yet"), clock=timeline, pump_pace=timeline.pace)
    s = p.s
    await fire_pump(s.loop, timeline, "turn-11")
    await fire_quiet(s.loop, timeline, "turn-12")
    await release(p)

    (quiet,) = quiet_prompts(s)
    put = quiet.user_text.split("Questions already put on this question:\n")[1].splitlines()
    assert f"- {' '.join(HINT_CLAUSES)}" in put
    assert f"- {HINT_CLAUSES[1]}" not in put


async def test_a_quiet_reply_with_another_label_is_asked_again(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await checking(
        lead,
        tmp_path,
        ([], "other"),
        ([], "not_yet"),
        clock=timeline,
        pump_pace=timeline.pace,
    )
    s = p.s
    await fire_pump(s.loop, timeline, "turn-11")
    await fire_quiet(s.loop, timeline, "turn-12")
    await release(p)

    (first,) = quiet_prompts(s)
    (second,) = [prompt for prompt in s.voice() if prompt.user_text.startswith(first.user_text)][1:]
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('quiet', ())])}"
    assert s.lines.starting("reply.refused") == ["reply.refused turn_id=turn-12 label=other"]
    labels = [line.split(" ms=")[0] for line in s.lines.starting("reply.label turn_id=turn-12")]
    assert labels == [
        "reply.label turn_id=turn-12 label=other",
        "reply.label turn_id=turn-12 label=not_yet",
    ]
    assert s.speaker.utterances[11] == NUDGE
    assert s.loop._asks[CHECK_ASK].ladder.rung == "prompt"


async def test_a_reveal_that_only_asks_is_asked_again_until_it_answers(
    lead: MakeLead, tmp_path: Path
) -> None:
    answered = ["not_yet\n", "It grows by one more notch. ", "Why does it grow, in your words?"]
    timeline = Timeline()
    p = await checking(
        lead,
        tmp_path,
        ([], ["not_yet\n", "It keeps growing. ", "It grows by what?"]),
        ([], ["not_yet\n", "What happens at step three?"]),
        ([], answered),
        clock=timeline,
        pump_pace=timeline.pace,
    )
    s = p.s
    state = s.loop._asks[CHECK_ASK]
    await fire_pump(s.loop, timeline, "turn-11")
    await fire_quiet(s.loop, timeline, "turn-12")
    mark = len(s.voice())
    await fire_quiet(s.loop, timeline, "turn-13")
    await release(p)

    first, second = [prompt for prompt in s.voice()[mark:] if prompt.system == LIVE_PROMPT]
    assert f"If the learner says not yet: {REVEAL_WORKED}" in first.user_text.splitlines()
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('no_answer', ())])}"
    assert s.lines.starting("reply.unanswered") == ["reply.unanswered turn_id=turn-13"]
    assert s.speaker.utterances[12] == [
        "It grows by one more notch.",
        "Why does it grow, in your words?",
    ]
    assert (state.kind, state.ladder.rung) == ("after_reveal", "reveal")


async def test_a_reveal_is_held_until_a_sentence_gives_the_answer(
    lead: MakeLead, tmp_path: Path
) -> None:
    answered = ["not_yet\n", "It grows by one more notch. ", "Why does it grow, in your words?"]
    timeline = Timeline()
    p = await checking(
        lead,
        tmp_path,
        ([], ["not_yet\n", "It keeps growing. ", "It grows by what?"]),
        ([], ["not_yet\n", "Let us look again. ", "What happens at step three?"]),
        ([], answered),
        clock=timeline,
        pump_pace=timeline.pace,
    )
    s = p.s
    await fire_pump(s.loop, timeline, "turn-11")
    await fire_quiet(s.loop, timeline, "turn-12")
    await fire_quiet(s.loop, timeline, "turn-13")
    await release(p)

    assert s.lines.starting("reply.unanswered") == ["reply.unanswered turn_id=turn-13"]
    assert s.speaker.utterances[12] == [
        "It grows by one more notch.",
        "Why does it grow, in your words?",
    ]
    assert not [text for text in s.said() if "look again" in text]
    assert s.loop._put_on["clip:3"][-1] == "".join(answered[1:])


LOST_REVEAL = ["not_yet\n", "It grows by one more notch, since each step adds one."]
LOST_SCENE = lead_scene("policy", {1: "check", 2: "predict", 3: "explain_back"}, 3)


async def lost_at_check(
    lead: MakeLead, state_dir: Path, *later: list[InputEvent], replies: Sequence[list[str]] = ()
) -> tuple[Probing, Timeline]:
    order = ["policy", "returns", "advantage", "ratio", "baseline", "trust", "clip", "ppo"]
    route = [RouteEntry(idea=idea, depth="brief") for idea in order]
    timeline = Timeline()
    p = await probing(
        lead,
        state_dir,
        told("I don't follow"),
        told("still lost, sorry"),
        *later,
        replies=[LEAD_DELTAS, probe_reply("lost", PLAINER), probe_reply("lost"), *replies],
        side={ROUTE_TOOL: [route_reply(route, LOST_SCENE)]},
        scripts=[scene_script(LOST_SCENE)],
        clock=timeline,
        pump_pace=timeline.pace,
    )
    for n in range(3):
        await p.turn(n)
    await p.s.lines.until("turn.spoken turn_id=turn-5")
    return p, timeline


async def test_after_a_lost_stop_a_quiet_check_is_answered_and_the_lesson_goes_on(
    lead: MakeLead, tmp_path: Path
) -> None:
    p, timeline = await lost_at_check(lead, tmp_path, replies=[LOST_REVEAL])
    s = p.s
    armed = s.loop._pump_timer
    await fire_quiet(s.loop, timeline, "turn-6")
    asking = s.loop._lesson.asking()
    await p.close()

    state = s.loop._asks[("policy", 1)]
    assert armed is not None and armed.get_name() == "quiet-pump"
    assert asked_kind(s, "hint") == []
    assert s.lines.starting("lesson.lost") == ["lesson.lost on=True why=probe"]
    (live,) = quiet_prompts(s)
    assert [line for line in live.user_text.splitlines() if line.startswith("If the")] == [
        f"If the learner says not yet: {REVEAL_LOST}"
    ]
    assert s.lines.starting("ladder.rung key=policy:1") == [
        "ladder.rung key=policy:1 rung=reveal attempts=1"
    ]
    assert (state.kind, state.resolved) == ("check", True)
    assert asking == ("policy", 2)
    assert s.lines.starting("question.asked turn_id=turn-6") == [
        "question.asked turn_id=turn-6 kind=predict key=policy:2"
    ]
    assert s.speaker.utterances[-1][0] == LOST_REVEAL[1]
    assert s.speaker.utterances[-1][-1] == ask_text("policy", 2)


async def test_a_lost_reveal_that_ends_on_a_question_has_it_cut(
    lead: MakeLead, tmp_path: Path
) -> None:
    asking = [*LOST_REVEAL, " Can you say back why it grows?"]
    p, timeline = await lost_at_check(lead, tmp_path, replies=[asking])
    s = p.s
    await fire_quiet(s.loop, timeline, "turn-6")
    await p.close()

    assert s.lines.starting("said.cut turn_id=turn-6") == ["said.cut turn_id=turn-6 kind=question"]
    assert len(quiet_prompts(s)) == 1
    assert s.speaker.utterances[-1][0] == LOST_REVEAL[1]
    assert "Can you say back why it grows?" not in s.speaker.utterances[-1]
    assert s.speaker.utterances[-1][-1] == ask_text("policy", 2)
    assert s.loop._asks[("policy", 1)].resolved


async def test_go_on_while_lost_gets_the_lost_reveal_not_the_question_again(
    lead: MakeLead, tmp_path: Path
) -> None:
    revealed = ["go_on\n", LOST_REVEAL[1]]
    p, _ = await lost_at_check(lead, tmp_path, told("go on"), replies=[revealed])
    s = p.s
    await turn_after(s.source, p.gates[3], "turn-6")
    await p.close()

    state = s.loop._asks[("policy", 1)]
    live = [prompt for prompt in s.voice() if prompt.system == LIVE_PROMPT][-1]
    assert f"If the learner asks to go on: {REVEAL_LOST}" in live.user_text.splitlines()
    assert (state.reasks, state.ladder.rung, state.resolved) == (0, "reveal", True)
    assert s.lines.starting("reply.reveal_after_reasks") == []
    assert s.lines.starting("question.asked turn_id=turn-6") == [
        "question.asked turn_id=turn-6 kind=predict key=policy:2"
    ]
    assert s.speaker.utterances[-1][0] == LOST_REVEAL[1]
    assert s.speaker.utterances[-1][-1] == ask_text("policy", 2)


async def test_a_right_answer_ends_the_lost_stretch(lead: MakeLead, tmp_path: Path) -> None:
    p, timeline = await lost_at_check(
        lead,
        tmp_path,
        told("fewer would want it"),
        told(SURE_WORDS),
        told("it shrinks"),
        replies=[
            LOST_REVEAL,
            ["answered_right\n", "Interesting. ", "Sure, or a guess?"],
            SURE_DELTAS,
            voiced("answered_wrong"),
        ],
    )
    s = p.s
    await fire_quiet(s.loop, timeline, "turn-6")
    for n in (3, 4, 5):
        await turn_after(s.source, p.gates[n], f"turn-{n + 4}")
    await p.close()

    state = s.loop._asks[("policy", 3)]
    assert s.lines.starting("lesson.lost") == [
        "lesson.lost on=True why=probe",
        "lesson.lost on=False why=answered_right",
    ]
    assert (state.kind, state.ladder.rung, state.resolved) == ("explain_back", "hint", False)
    lines = s.voice()[-1].user_text.splitlines()
    assert f"If the answer is wrong: {RUNG_TEXT['hint']}" in lines
    assert not [line for line in lines if REVEAL_LOST in line]


async def test_three_not_yet_in_teaching_send_the_next_weak_answer_to_the_answer(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await checking(lead, tmp_path, NOT_YET, NOT_YET, NOT_YET, ("no idea", LOST_REVEAL))
    s = p.s
    for k in range(3):
        await answer(p, k)
    lost = s.lines.starting("lesson.lost")
    asking = s.loop._lesson.asking()
    await answer(p, 3)
    await p.close()

    explain = s.loop._asks[("clip", 5)]
    assert lost == ["lesson.lost on=True why=not_yet_streak"]
    assert asking == ("clip", 5)
    assert (explain.kind, explain.ladder.rung, explain.resolved) == ("explain_back", "reveal", True)
    *_, last = [
        prompt
        for prompt in s.voice()
        if prompt.system == LIVE_PROMPT and prompt.user_text.endswith("says: no idea")
    ]
    assert f"If the learner says not yet: {REVEAL_LOST}" in last.user_text.splitlines()
    assert s.lines.starting("lesson.lost") == lost


async def test_a_side_question_puts_the_pending_question_again_uncut(
    lead: MakeLead, tmp_path: Path
) -> None:
    reasked = ["side_question\n", "It keeps each step small. ", ask_text("clip", 3)]
    p = await checking(lead, tmp_path, ("why does it clip?", reasked))
    s = p.s
    await answer(p, 0)
    await p.close()

    assert s.lines.starting("said.cut") == []
    assert s.speaker.utterances[10] == ["It keeps each step small.", ask_text("clip", 3)]


# lesson b2: the check asked at turn-3, then the return aside that put it again at turn-26
RIPENING = MapQuestion(
    text="Why would Ruby stop ripening those tomatoes?",
    expects=["without light no sugar is made to ripen the fruit"],
)
RIPENING_AGAIN = (
    "Just as a little aside here, picture Ruby still getting her morning water but sitting with "
    "no bright light reaching her at all, and think what that leaves her without "
    "for making food, why would her fruit stop ripening?"
)


async def test_a_live_reask_that_puts_a_done_question_again_is_cut(
    lead: MakeLead, tmp_path: Path
) -> None:
    fresh = ["side_question\n", "It keeps each step small. ", ask_text("clip", 5)]
    p = await checking(
        lead,
        tmp_path,
        ("it grows", "answered_right"),
        ("why does it clip?", ["side_question\n", RIPENING_AGAIN]),
        ([], fresh),
    )
    s = p.s
    s.loop._asks[CHECK_ASK].question = RIPENING
    await answer(p, 0)
    mark = len(s.voice())
    await answer(p, 1)
    await release(p)

    assert RIPENING.text in s.loop._done_questions
    first, second = [prompt for prompt in s.voice()[mark:] if prompt.system == LIVE_PROMPT]
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('put_again', ())])}"
    assert s.lines.starting("said.cut turn_id=turn-12") == [
        "said.cut turn_id=turn-12 kind=put_again"
    ]
    assert s.speaker.utterances[-1] == ["It keeps each step small.", ask_text("clip", 5)]


async def test_a_lead_reply_that_puts_a_done_question_again_is_cut(
    lead: MakeLead, tmp_path: Path
) -> None:
    fresh = ["other\n", "The lesson will get there."]
    p, _ = await waiting(
        lead, tmp_path, told("why would it stop"), replies=[["other\n", RIPENING_AGAIN], fresh]
    )
    s = p.s
    s.loop._done_questions.append(RIPENING.text)
    mark = len(s.voice())
    await p.turn(8)
    await p.close()

    first, second = [prompt for prompt in s.voice()[mark:] if prompt.system == LEAD_PROMPT]
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('put_again', ())])}"
    assert s.lines.starting("said.cut turn_id=turn-10") == [
        "said.cut turn_id=turn-10 kind=put_again"
    ]
    assert s.speaker.utterances[9] == ["The lesson will get there."]


async def test_a_prediction_reply_that_puts_a_done_question_again_is_cut(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await committing(
        lead,
        tmp_path,
        told(SECOND_ANSWER),
        routes=[route_reply()] * 2,
        route_gates=[asyncio.Event(), asyncio.Event()],
        replies=[["not_yet\n", RIPENING_AGAIN], PREDICTION_DELTAS],
    )
    s = p.s
    await trust_turn(p)
    s.loop._done_questions.append(RIPENING.text)
    mark = len(s.voice())
    await p.turn(6)
    await p.close()

    first, second = [prompt for prompt in s.voice()[mark:] if prompt.system == LIVE_PROMPT]
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('put_again', ())])}"
    assert s.lines.starting("said.cut turn_id=turn-8") == ["said.cut turn_id=turn-8 kind=put_again"]
    assert s.speaker.utterances[7][:2] == PREDICTION_CLAUSES


async def test_a_scripted_question_already_done_with_is_dropped_and_its_step_asks_nothing(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await checking(lead, tmp_path, ("it grows", "answered_right"))
    s = p.s
    s.loop._asks[CHECK_ASK].question = RIPENING
    script = s.loop._lesson.scripts["clip"]
    s.loop._lesson.scripts["clip"] = [
        chunk.model_copy(update={"text": RIPENING_AGAIN})
        if (chunk.step, chunk.question) == (5, True)
        else chunk
        for chunk in script
    ]
    await answer(p, 0)
    await p.close()

    said = [text for utterance in s.speaker.utterances for text in utterance]
    assert s.lines.starting("question.dropped") == [
        "question.dropped turn_id=turn-11 key=clip:5 why=done"
    ]
    assert not [text for text in said if text in clauses(RIPENING_AGAIN)]
    taught = [teach_text("clip", n) for n in (3, 4, 5)]
    assert s.speaker.utterances[-1][:5] == [*NUDGE, *taught]
    assert ("clip", 5) not in s.loop._lesson.asked and ("clip", 5) not in s.loop._asks
    assert "scene.ended n=1 idea=clip" in s.lines.lines
    assert s.lines.starting("question.asked turn_id=turn-11") == [
        "question.asked turn_id=turn-11 kind=predict key=ratio:2"
    ]
    assert s.speaker.utterances[-1][-1] == ask_text("ratio", 2)


UNMARKED = MapQuestion(text=RIPENING.text.removesuffix("?"), expects=RIPENING.expects)


async def test_a_reput_of_a_done_question_without_a_question_mark_is_cut(
    lead: MakeLead, tmp_path: Path
) -> None:
    fresh = ["other\n", "The lesson will get there."]
    p, _ = await waiting(
        lead, tmp_path, told("why would it stop"), replies=[["other\n", RIPENING_AGAIN], fresh]
    )
    s = p.s
    s.loop._done_questions.append(UNMARKED.text)
    mark = len(s.voice())
    await p.turn(8)
    await p.close()

    assert not UNMARKED.text.endswith("?")
    first, second = [prompt for prompt in s.voice()[mark:] if prompt.system == LEAD_PROMPT]
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('put_again', ())])}"
    assert s.lines.starting("said.cut turn_id=turn-10") == [
        "said.cut turn_id=turn-10 kind=put_again"
    ]
    assert s.speaker.utterances[9] == ["The lesson will get there."]


async def test_a_scripted_question_done_without_a_question_mark_is_dropped(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await checking(lead, tmp_path, ("it grows", "answered_right"))
    s = p.s
    s.loop._asks[CHECK_ASK].question = UNMARKED
    script = s.loop._lesson.scripts["clip"]
    s.loop._lesson.scripts["clip"] = [
        chunk.model_copy(update={"text": RIPENING_AGAIN})
        if (chunk.step, chunk.question) == (5, True)
        else chunk
        for chunk in script
    ]
    await answer(p, 0)
    await p.close()

    said = [text for utterance in s.speaker.utterances for text in utterance]
    assert s.loop._done_questions == [UNMARKED.text]
    assert s.lines.starting("question.dropped") == [
        "question.dropped turn_id=turn-11 key=clip:5 why=done"
    ]
    assert not [text for text in said if text in clauses(RIPENING_AGAIN)]


async def test_a_background_hint_without_a_question_gets_a_question_alone(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        clock=timeline,
        pump_pace=timeline.pace,
        voiced={
            ASK_PROMPT: [
                spoken_chunks(["Some come to PPO for a class, some for a robot."]),
                spoken_chunks(["Which is closer for you?"]),
            ]
        },
    )
    s = p.s
    mark = len(s.reasoning.voiced)
    await fire_pump(s.loop, timeline, "turn-2")
    kinds = ask_kinds_after(s, mark)
    await release(p)

    assert kinds == [ASK_KINDS["background_again"], ASK_KINDS["hint_again"]]
    assert s.speaker.utterances[1] == [
        "Some come to PPO for a class, some for a robot.",
        "Which is closer for you?",
    ]
    assert s.lines.starting("reply.followed turn_id=hint-2") == [
        "reply.followed turn_id=hint-2 n=1"
    ]


async def test_a_silence_after_a_spent_probe_hint_moves_the_probe_on(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        told(NOT_SURE),
        replies=[LEAD_DELTAS, probe_reply("not_yet")],
        side={SCORE_TOOL: [MISSING] * 6},
        clock=timeline,
        pump_pace=timeline.pace,
    )
    s = p.s
    await p.turn(0)
    await fire_pump(s.loop, timeline, "turn-3")
    await fire_quiet(s.loop, timeline, "turn-4")
    moved = s.lines.starting("question.asked turn_id=turn-4")
    probes = [prompt for prompt in s.voice() if prompt.system == PROBE_PROMPT]
    await turn_after(s.source, p.gates[1], "turn-5")
    await asyncio.wait_for(s.reasoning.sided(SCORE_TOOL, 1), HANG_GUARD_S)
    await p.close()

    assert probes == []
    assert "turn.pump key=policy:explain kind=passed" in s.lines.lines
    assert moved == ["question.asked turn_id=turn-4 kind=probe key=ratio:explain"]
    assert s.speaker.utterances[3] == clauses(asked_text("ratio"))
    assert s.lines.starting("probe.label") == ["probe.label idea=ratio label=not_yet fast=False"]
    assert s.lines.starting("probe.stopped") == []
    assert s.lines.starting("question.asked turn_id=turn-5") == [
        "question.asked turn_id=turn-5 kind=probe key=baseline:explain"
    ]
    assert {item["answer"] for item in scored_items(s)} == {NOT_SURE}
    assert len(asked_kind(s, "hint")) == 1


QUIET_TAUGHT = "Advantage is the return minus the usual return for that state."


async def quiet_on_the_first_question(
    lead: MakeLead, state_dir: Path, *teaching: list[str]
) -> Lead:
    timeline = Timeline()
    p = await probing(
        lead,
        state_dir,
        replies=[LEAD_DELTAS, *teaching],
        clock=timeline,
        pump_pace=timeline.pace,
    )
    await p.turn(0)
    await fire_pump(p.s.loop, timeline, "turn-3")
    await fire_quiet(p.s.loop, timeline, "turn-4", past=PROBE_CAP_S + 1)
    await p.close()
    return p.s


async def test_a_silence_on_the_last_probe_question_teaches_its_answer(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await quiet_on_the_first_question(lead, tmp_path, ["not_yet\n", QUIET_TAUGHT])

    (probe,) = [prompt for prompt in s.voice() if prompt.system == PROBE_PROMPT]
    lines = probe.user_text.splitlines()
    assert "- not_yet, tell_me: the check ends on this answer" in lines
    assert lines[-1] == f"The learner now says: {QUIET_TEXT}"
    assert s.speaker.utterances[-1] == [
        *clauses(QUIET_TAUGHT),
        *clauses(VIEW.idea("policy").predict.text),
    ]
    assert s.lines.starting("probe.stopped")[0].startswith("probe.stopped reason=cap")
    assert s.lines.starting("question.asked turn_id=turn-4") == [
        "question.asked turn_id=turn-4 kind=predict key=policy:1"
    ]
    assert s.lines.starting("probe.label") == []
    assert scored_items(s) == []


async def test_a_silence_ending_the_probe_by_the_rule_teaches_before_the_prediction(
    lead: MakeLead, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        told(NOT_SURE),
        replies=[LEAD_DELTAS, probe_reply("not_yet"), ["not_yet\n", QUIET_TAUGHT]],
        side={SCORE_TOOL: [MISSING] * 6},
        clock=timeline,
        pump_pace=timeline.pace,
    )
    s = p.s
    at_call: list[list[str]] = []
    start_turn = s.reasoning.start_turn

    def noted(prompt: TurnPrompt, *args: typing.Any, **kwargs: typing.Any) -> FakeStream:
        if prompt.system == PROBE_PROMPT:
            at_call.append(list(s.lines.lines))
        return start_turn(prompt, *args, **kwargs)

    monkeypatch.setattr(s.reasoning, "start_turn", noted)
    await p.turn(0)
    await p.turn(1)
    await s.lines.until("turn.spoken turn_id=turn-3")
    await s.lines.until("probe.scored")
    for n in (4, 6, 8):
        await fire_pump(s.loop, timeline, f"turn-{n}")
        await fire_quiet(s.loop, timeline, f"turn-{n + 1}")
    await p.close()

    branches = ["ratio:explain", "baseline:explain", "trust:explain"]
    assert probe_asked_keys(s) == ["policy:explain", *branches]
    assert len(at_call) == 2
    before = at_call[1]
    passed = before.index("turn.pump key=trust:explain kind=passed")
    stopped = next(n for n, line in enumerate(before) if line.startswith("probe.stopped"))
    start = before.index("probe.start idea=policy")
    assert passed < stopped < start
    assert before[stopped].startswith("probe.stopped reason=rule")
    assert not [line for line in before if " kind=predict " in line]
    assert s.lines.starting("question.asked turn_id=turn-9") == [
        "question.asked turn_id=turn-9 kind=predict key=policy:1"
    ]
    assert s.speaker.utterances[-1] == [
        *clauses(QUIET_TAUGHT),
        *clauses(VIEW.idea("policy").predict.text),
    ]
    assert s.lines.starting("probe.label") == ["probe.label idea=policy label=not_yet fast=False"]
    assert {item["answer"] for item in scored_items(s)} == {NOT_SURE}


async def test_an_empty_quiet_teaching_reply_is_asked_again(lead: MakeLead, tmp_path: Path) -> None:
    s = await quiet_on_the_first_question(
        lead, tmp_path, ["not_yet\n"], [], ["not_yet\n", QUIET_TAUGHT]
    )

    assert s.lines.starting("reply.retried turn_id=turn-4") == [
        "reply.retried turn_id=turn-4 n=1 why=empty",
        "reply.retried turn_id=turn-4 n=2 why=empty",
    ]
    assert s.speaker.utterances[-1] == [
        *clauses(QUIET_TAUGHT),
        *clauses(VIEW.idea("policy").predict.text),
    ]
    assert " ".join(s.said()).count(QUIET_TAUGHT) == 1


async def test_a_quiet_teaching_reply_never_puts_the_question_again(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await quiet_on_the_first_question(
        lead, tmp_path, ["not_yet\n", asked_text("policy")], ["not_yet\n", QUIET_TAUGHT]
    )

    assert s.lines.starting("said.cut turn_id=turn-4") == ["said.cut turn_id=turn-4 kind=put_again"]
    assert s.speaker.utterances[-1][: len(clauses(QUIET_TAUGHT))] == clauses(QUIET_TAUGHT)


async def test_a_silence_after_the_spent_background_hint_starts_the_introduction(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        side={BACKGROUND_TOOL: [background_call()]},
        clock=timeline,
        pump_pace=timeline.pace,
    )
    s = p.s
    await fire_pump(s.loop, timeline, "turn-2")
    await fire_quiet(s.loop, timeline, "turn-3")
    phase = s.loop._phase
    await release(p)

    (intro,) = [prompt for prompt in s.voice() if prompt.system == INTRO_PROMPT]
    subject = s.loop._cfg.subject
    assert (
        f"Asked what brings them to {subject}, the learner said: {QUIET_TEXT}"
        in intro.user_text.splitlines()
    )
    assert "turn.pump key=background kind=no_answer" in s.lines.lines
    assert s.speaker.utterances[2] == intro_said("policy")
    assert "probe.asked idea=policy kind=explain n=1" in s.lines.lines
    assert phase == "probing"
    assert len(asked_kind(s, "background_again")) == 1


async def test_a_silence_in_the_opening_is_no_background_answer(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        side={BACKGROUND_TOOL: [background_call()]},
        clock=timeline,
        pump_pace=timeline.pace,
    )
    s = p.s
    await fire_pump(s.loop, timeline, "turn-2")
    await fire_quiet(s.loop, timeline, "turn-3")
    await asyncio.wait_for(s.reasoning.sided(BACKGROUND_TOOL, 1), HANG_GUARD_S)
    answer = s.loop._background_answer
    await release(p)

    assert answer == ""
    (read,) = s.reasoning.side_prompts[BACKGROUND_TOOL]
    assert "Answer: " in read.user_text.splitlines()
    assert QUIET_TEXT not in read.user_text
    (intro,) = [prompt for prompt in s.voice() if prompt.system == INTRO_PROMPT]
    assert QUIET_INTRO_LINE in intro.user_text.splitlines()


async def test_a_silence_then_an_answer_before_the_map_hold_once(lead: MakeLead) -> None:
    greeted = asyncio.Event()
    q = await quiet_core(lead, greeted, EndOfTurn(text=GREETING_REPLY))
    s = q.s
    q.timeline.advance(q.due)
    await s.lines.until("lead.map_wait turn_id=turn-2")
    await pull_past(s.source, greeted)
    await s.lines.until("lead.map_wait turn_id=turn-3")
    q.released.set()
    await s.lines.until("turn.spoken turn_id=turn-3")
    await s.close(q.stop, q.running)

    assert s.lines.starting("lead.hold_line turn_id=turn-2") == [
        "lead.hold_line turn_id=turn-2 n=1"
    ]
    assert s.lines.lines.count("lead.hold") == 1
    assert s.loop._background_answer == GREETING_REPLY
    (intro,) = [prompt for prompt in s.voice() if prompt.system == INTRO_PROMPT]
    assert f"the learner said: {GREETING_REPLY}" in intro.user_text
    assert QUIET_INTRO_LINE not in intro.user_text


def hold_lines(s: Lead) -> list[TurnPrompt]:
    return [prompt for prompt in s.reasoning.voiced if prompt.system == HOLD_PROMPT]


class HeldCore(typing.NamedTuple):
    s: Lead
    timeline: Timeline
    released: asyncio.Event
    stop: asyncio.Event
    running: asyncio.Task[None]

    async def next_line(self, n: int) -> None:
        due = await long_wait_due(self.timeline)
        self.timeline.advance(due)
        await self.s.lines.until("lead.hold_line", n)


async def core_held(
    lead: MakeLead,
    *script: InputEvent | asyncio.Event,
    raises: BaseException | None = None,
    **options: object,
) -> HeldCore:
    timeline = Timeline()
    released = asyncio.Event()
    greeted = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), *script, stop],
        side={MAP_CORE_TOOL: [core_call()]},
        gates={MAP_CORE_TOOL: [released]},
        replies=[intro_reply("policy")],
        clock=timeline,
        pump_pace=timeline.pace,
        **options,
    )
    if raises is not None:
        s.reasoning.voiced_raises[HOLD_PROMPT] = raises
    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, greeted)
    await s.lines.until("lead.hold_line", 1)
    return HeldCore(s, timeline, released, stop, running)


async def test_a_slow_core_gets_subject_lines_until_it_lands(lead: MakeLead) -> None:
    h = await core_held(lead)
    for n in range(2, 5):
        await h.next_line(n)
    due = await long_wait_due(h.timeline)
    h.released.set()
    await h.s.lines.until("turn.spoken turn_id=turn-2")
    h.timeline.advance(due + 3 * HOLD_GAP_S)
    await h.s.close(h.stop, h.running)

    assert len(hold_lines(h.s)) == 4
    assert h.s.lines.starting("lead.hold_line") == [
        f"lead.hold_line turn_id=turn-2 n={n}" for n in range(1, 5)
    ]
    assert h.s.lines.lines.count("lead.hold") == 1
    assert not h.s.lines.starting("lead.wait_line")
    assert len(h.s.lines.starting("lead.intro")) == 1
    (intro,) = h.s.voice()
    assert intro.system == INTRO_PROMPT


async def test_a_subject_line_waits_its_gap_after_the_last_one_played(lead: MakeLead) -> None:
    h = await core_held(lead)
    due = await long_wait_due(h.timeline)
    h.timeline.advance(due - 1.0)
    early = len(hold_lines(h.s))
    h.timeline.advance(due)
    await h.s.lines.until("lead.hold_line", 2)
    h.released.set()
    await h.s.lines.until("turn.spoken turn_id=turn-2")
    await h.s.close(h.stop, h.running)

    assert due == HOLD_GAP_S
    assert early == 1


async def test_a_core_landing_inside_the_gap_gets_no_second_line(lead: MakeLead) -> None:
    h = await core_held(lead)
    await long_wait_due(h.timeline)
    unmoved = h.timeline.now
    h.released.set()
    await h.s.lines.until("turn.spoken turn_id=turn-2")
    moved = h.timeline.now
    await h.s.close(h.stop, h.running)

    assert moved == unmoved
    assert len(hold_lines(h.s)) == 1
    (intro,) = h.s.voice()
    assert intro.system == INTRO_PROMPT
    assert h.s.said()[1] == " ".join([HELD, INTRO_CLAUSE, *clauses(asked_text("policy"))])


async def test_a_failed_subject_line_leaves_the_turn_waiting_for_the_core(lead: MakeLead) -> None:
    h = await core_held(
        lead, raises=TimeoutError(), voiced={HOLD_PROMPT: [[], spoken_chunks([HELD])]}
    )
    await h.s.lines.until("lead.hold_failed")
    due = await long_wait_due(h.timeline)
    early = len(hold_lines(h.s))
    h.timeline.advance(due)
    await h.s.lines.until("lead.hold_line", 2)
    await long_wait_due(h.timeline)
    h.released.set()
    await h.s.lines.until("turn.spoken turn_id=turn-2")
    await h.s.close(h.stop, h.running)

    assert (due, early) == (HOLD_GAP_S, 1)
    assert h.s.lines.starting("lead.hold_failed") == [
        "lead.hold_failed turn_id=turn-2 error=TimeoutError"
    ]
    assert h.s.lines.starting("turn.reasoning_failed") == []
    assert len(hold_lines(h.s)) == 2
    (intro,) = h.s.voice()
    assert intro.system == INTRO_PROMPT
    assert h.s.said()[1] == " ".join([HELD, INTRO_CLAUSE, *clauses(asked_text("policy"))])


async def test_a_core_landing_after_a_failed_subject_line_goes_to_the_intro(lead: MakeLead) -> None:
    h = await core_held(lead, raises=TimeoutError(), voiced={HOLD_PROMPT: [[]]})
    await h.s.lines.until("lead.hold_failed")
    await long_wait_due(h.timeline)
    h.released.set()
    await h.s.lines.until("turn.spoken turn_id=turn-2")
    await h.s.close(h.stop, h.running)

    assert h.s.lines.starting("turn.reasoning_failed") == []
    assert len(hold_lines(h.s)) == 1
    assert h.s.said()[1] == " ".join([INTRO_CLAUSE, *clauses(asked_text("policy"))])


class QuietCore(typing.NamedTuple):
    s: Lead
    timeline: Timeline
    due: float
    released: asyncio.Event
    stop: asyncio.Event
    running: asyncio.Task[None]


async def quiet_core(
    lead: MakeLead,
    *script: InputEvent | asyncio.Event,
    side: dict[str, Sequence[list[TurnChunk] | BaseException]] | None = None,
    **options: object,
) -> QuietCore:
    timeline = Timeline()
    released = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [*script, stop],
        side={MAP_CORE_TOOL: [core_call()], **(side or {})},
        gates={MAP_CORE_TOOL: [released]},
        replies=[intro_reply("policy")],
        clock=timeline,
        pump_pace=timeline.pace,
        **options,
    )
    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    end = s.loop._played_end
    assert end is not None
    await timeline.sleeping(end)
    timeline.advance(end)
    due = await long_wait_due(timeline)
    assert due == end + HOLD_GAP_S
    return QuietCore(s, timeline, due, released, stop, running)


async def test_a_quiet_map_wait_starts_no_second_question_and_holds_at_the_gap(
    lead: MakeLead,
) -> None:
    q = await quiet_core(lead)
    s = q.s
    q.timeline.advance(q.due - 0.1)
    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)
    early = (s.loop._dispatched, [prompt.system for prompt in s.reasoning.voiced])
    q.timeline.advance(q.due)
    await s.lines.until("lead.hold_line", 1)
    q.released.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(q.stop, q.running)

    assert early == (1, [HELLO_PROMPT, GREETING_PROMPT])
    assert [prompt.system for prompt in s.reasoning.voiced] == [
        HELLO_PROMPT,
        GREETING_PROMPT,
        HOLD_PROMPT,
    ]
    assert asked_kind(s, "background_again") == []
    assert [line for line in s.lines.starting("question.asked") if "key=background" in line] == []
    assert s.lines.starting("turn.pump") == ["turn.pump key=background kind=no_answer"]
    assert s.lines.starting("lead.hold_line") == ["lead.hold_line turn_id=turn-2 n=1"]
    (intro,) = s.voice()
    assert QUIET_INTRO_LINE in intro.user_text.splitlines()
    assert s.loop._background_answer == ""


async def test_a_silence_after_a_hold_question_gets_the_next_hold_line_at_the_gap(
    lead: MakeLead,
) -> None:
    asked = "Where did you first come across it?"
    line = "Work is where a lot of people first need it."
    q = await quiet_core(
        lead, voiced={HOLD_PROMPT: [spoken_chunks([asked]), spoken_chunks([line])]}
    )
    s = q.s
    q.timeline.advance(q.due)
    await s.lines.until("lead.hold_line", 1)
    due = await long_wait_due(q.timeline)
    q.timeline.advance(due - 0.1)
    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)
    early = len(hold_lines(s))
    q.timeline.advance(due)
    await s.lines.until("lead.hold_line", 2)
    await heard(s, line)
    held = list(s.speaker.utterances[-1])
    put = s.lines.starting("question.asked")
    q.released.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(q.stop, q.running)

    assert held == [asked, line]
    assert (early, due) == (1, q.due + HOLD_GAP_S)
    assert s.lines.starting("said.cut") == []
    assert put == ["question.asked turn_id=turn-1 kind=greeting key=none"]
    assert s.lines.starting("turn.pump") == ["turn.pump key=background kind=no_answer"]
    assert s.lines.starting("greeting.answered") == ["greeting.answered turn_id=turn-2"]
    assert f"- {asked}" in hold_lines(s)[1].user_text.splitlines()
    assert s.loop._background_answer == ""
    assert s.loop._hinted == set()
    assert s.loop._held_hint is None


async def test_a_quiet_map_wait_asks_the_greeting_question_once(lead: MakeLead) -> None:
    q = await quiet_core(lead)
    s = q.s
    q.timeline.advance(q.due)
    await s.lines.until("lead.hold_line", 1)
    await heard(s, HELD)
    asked = s.lines.starting("question.asked")
    said = s.said()
    q.released.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(q.stop, q.running)

    assert asked == ["question.asked turn_id=turn-1 kind=greeting key=none"]
    assert said == [OPENED, HELD]


async def landed_hint_due(s: Lead, timeline: Timeline) -> tuple[float, list[float], int]:
    end = s.loop._played_end
    assert end is not None
    await timeline.sleeping(end)
    timeline.advance(end)
    await timeline.sleeping(end + HINT_AFTER_S)
    timer = s.loop._pump_timer
    assert timer is not None
    timeline.advance(end + HINT_AFTER_S - 0.1)
    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)
    held = timeline.due()
    dispatched = s.loop._dispatched
    timeline.advance(end + HINT_AFTER_S)
    await asyncio.wait_for(timer, HANG_GUARD_S)
    await asyncio.wait_for(asyncio.wait([turn_task("turn-2")]), HANG_GUARD_S)
    return end + HINT_AFTER_S, held, dispatched


async def test_a_core_kept_before_the_greeting_keeps_the_hint_at_twenty_seconds(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await probing(lead, tmp_path, clock=timeline, pump_pace=timeline.pace)
    s = p.s
    due, held, dispatched = await landed_hint_due(s, timeline)
    await release(p)

    assert (held, dispatched) == ([due], 1)
    assert len(asked_kind(s, "background_again")) == 1
    assert hold_lines(s) == []
    assert "question.asked turn_id=turn-2 kind=hint key=background" in s.lines.lines


async def test_a_map_landed_before_the_greeting_keeps_the_hint(
    lead: MakeLead, tmp_path: Path
) -> None:
    await keep_small(tmp_path)
    timeline = Timeline()
    stop = asyncio.Event()
    s = lead([stop], replies=[intro_reply("policy")], clock=timeline, pump_pace=timeline.pace)
    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    due, held, dispatched = await landed_hint_due(s, timeline)
    await s.close(stop, running)

    assert (held, dispatched) == ([due], 1)
    assert len(asked_kind(s, "background_again")) == 1
    assert hold_lines(s) == []


async def test_a_learner_speaking_in_the_quiet_gap_stops_the_pump(lead: MakeLead) -> None:
    spoke = asyncio.Event()
    answered = asyncio.Event()
    q = await quiet_core(lead, spoke, SpeechStarted(), answered, EndOfTurn(text=GREETING_REPLY))
    s = q.s
    await pull_past(s.source, spoke)
    q.timeline.advance(q.due)
    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)
    early = (s.loop._dispatched, hold_lines(s), s.loop._pump_timer)
    await pull_past(s.source, answered)
    await s.lines.until("lead.map_wait turn_id=turn-2")
    answer = s.loop._background_answer
    q.released.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(q.stop, q.running)

    assert early == (1, [], None)
    assert answer == GREETING_REPLY
    assert s.lines.starting("turn.pump") == []
    assert asked_kind(s, "background_again") == []
    (intro,) = s.voice()
    assert f"the learner said: {GREETING_REPLY}" in intro.user_text


@pytest.mark.parametrize("flag", ["_hearing", "_closing"])
async def test_a_quiet_gap_ending_while_the_learner_is_heard_or_closing_stays_quiet(
    lead: MakeLead, flag: str
) -> None:
    q = await quiet_core(lead)
    s = q.s
    timer = s.loop._pump_timer
    assert timer is not None
    setattr(s.loop, flag, True)
    q.timeline.advance(q.due)
    await asyncio.wait_for(timer, HANG_GUARD_S)
    gone = s.loop._pump_timer
    dispatched = s.loop._dispatched
    q.released.set()
    await s.close(q.stop, q.running)

    assert (gone, dispatched) == (None, 1)
    assert hold_lines(s) == []
    assert s.lines.starting("turn.pump") == []


async def test_a_map_landed_before_the_answer_gets_no_hold_line(
    lead: MakeLead, tmp_path: Path
) -> None:
    await keep_small(tmp_path)
    greeted = asyncio.Event()
    stop = asyncio.Event()
    s = lead([greeted, EndOfTurn(text=GREETING_REPLY), stop], replies=[intro_reply("policy")])

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.lines.until("map.result")
    await turn_after(s.source, greeted, "turn-2")
    await s.close(stop, running)

    assert hold_lines(s) == []
    assert "lead.hold" not in s.lines.lines
    assert s.lines.starting("lead.hold_line") == []
    assert s.said()[1] == " ".join([INTRO_CLAUSE, *clauses(asked_text("policy"))])


async def test_each_subject_line_lists_the_earlier_lines(lead: MakeLead) -> None:
    h = await core_held(lead)
    await h.next_line(2)
    await long_wait_due(h.timeline)
    h.released.set()
    await h.s.lines.until("turn.spoken turn_id=turn-2")
    await h.s.close(h.stop, h.running)

    first, second = hold_lines(h.s)
    assert f"- {HELD}" not in first.user_text.splitlines()
    history = h.s.loop._transcript.history(before="turn-2")
    assert second.user_text == hold_text(
        "PPO", h.s.loop._cfg.starting_from, [GREETING_REPLY], history, waited=[HELD]
    )
    assert f"- {HELD}" in second.user_text.splitlines()
    assert "The running example" not in first.user_text + second.user_text


@pytest.mark.parametrize(
    ("line", "kind", "row"),
    [
        ("We start in a moment.", "timed", "said.cut turn_id=turn-2 kind=timed"),
        ("Look at the screen while it draws.", "screen", "said.screen turn_id=turn-2"),
    ],
)
async def test_a_subject_line_that_breaks_a_cut_is_retried(
    lead: MakeLead, line: str, kind: str, row: str
) -> None:
    h = await core_held(lead, voiced={HOLD_PROMPT: [spoken_chunks([line]), spoken_chunks([HELD])]})
    await long_wait_due(h.timeline)
    h.released.set()
    await h.s.lines.until("turn.spoken turn_id=turn-2")
    await h.s.close(h.stop, h.running)

    first, second = hold_lines(h.s)
    assert cut_line([(kind, ())]) not in first.user_text
    assert second.user_text.endswith(cut_line([(kind, ())]))
    assert row in h.s.lines.lines
    assert h.s.said()[1] == " ".join([HELD, INTRO_CLAUSE, *clauses(asked_text("policy"))])


async def test_a_learner_speaking_in_the_gap_gets_the_next_line_at_once(lead: MakeLead) -> None:
    second = asyncio.Event()
    h = await core_held(lead, second, EndOfTurn(text=LATER_WORDS))
    await long_wait_due(h.timeline)
    unmoved = h.timeline.now
    await pull_past(h.s.source, second)
    await voiced_as(h.s, HOLD_PROMPT, 2)
    moved = h.timeline.now
    await long_wait_due(h.timeline)
    h.released.set()
    await h.s.lines.until("turn.spoken turn_id=turn-3")
    await h.s.close(h.stop, h.running)

    assert moved == unmoved
    _, again = hold_lines(h.s)
    assert again.user_text.splitlines()[2:4] == [
        f"Asked what brings them to PPO, the learner said: {GREETING_REPLY}",
        f"After that the learner said: {LATER_WORDS}",
    ]
    assert f"- {HELD}" in again.user_text.splitlines()
    assert h.s.lines.lines.count("lead.hold") == 1
    assert h.s.lines.starting("lead.hold_line") == [
        "lead.hold_line turn_id=turn-2 n=1",
        "lead.hold_line turn_id=turn-3 n=2",
    ]
    (intro,) = h.s.voice()
    assert f"the learner said: {GREETING_REPLY} {LATER_WORDS}" in intro.user_text


async def test_a_hold_line_may_ask_about_the_learner(lead: MakeLead) -> None:
    asked = "Where did you first come across it?"
    released = asyncio.Event()
    g = await answered(
        lead,
        gates={MAP_CORE_TOOL: [released]},
        replies=[intro_reply("policy")],
        voiced={HOLD_PROMPT: [spoken_chunks([asked])]},
    )
    s = g.s
    await s.lines.until("lead.map_wait turn_id=turn-2")
    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)
    held = (s.lines.starting("map.result"), sent(s.log, "question.card"), staged(s)[-1])
    released.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await g.close()

    assert s.speaker.utterances[1][0] == asked
    assert len(hold_lines(s)) == 1
    assert s.lines.starting("said.cut") == []
    assert held == ([], [], ("about", 0))
    assert asked not in [text for _, text in cards(s)]


async def test_a_hold_line_ends_on_its_first_question(lead: MakeLead) -> None:
    asked, more = "Where did you first come across it?", " Was it at work?"
    h = await core_held(lead, voiced={HOLD_PROMPT: [spoken_chunks([asked, more])]})
    await long_wait_due(h.timeline)
    h.released.set()
    await h.s.lines.until("turn.spoken turn_id=turn-2")
    await h.s.close(h.stop, h.running)

    assert h.s.said()[1] == " ".join([asked, INTRO_CLAUSE, *clauses(asked_text("policy"))])
    assert len(hold_lines(h.s)) == 1
    assert h.s.lines.starting("said.cut") == []
    assert h.s.lines.starting("reply.cut") == [f"reply.cut turn_id=turn-2 chars={len(more)}"]


async def test_a_learner_line_in_the_hold_gets_the_next_hold_line(lead: MakeLead) -> None:
    line = "I want to use it at work."
    spoke = asyncio.Event()
    h = await core_held(lead, spoke, EndOfTurn(text=line))
    s = h.s
    await long_wait_due(h.timeline)
    await pull_past(s.source, spoke)
    await voiced_as(s, HOLD_PROMPT, 2)
    await asyncio.wait_for(HOPS.settled(), HANG_GUARD_S)
    history = s.loop._transcript.history(before="turn-3")
    held = (calls(s, MAP_CORE_PROMPT), calls(s, BACKGROUND_PROMPT))
    await long_wait_due(h.timeline)
    h.released.set()
    await s.lines.until("turn.spoken turn_id=turn-3")
    await s.close(h.stop, h.running)

    _, built_on = hold_lines(s)
    assert line in built_on.user_text
    assert built_on.user_text == hold_text(
        "PPO", s.loop._cfg.starting_from, [GREETING_REPLY, line], history, waited=[HELD]
    )
    assert [len(sent_to) for sent_to in held] == [1, 1]
    assert len(calls(s, MAP_CORE_PROMPT)) == 1
    assert s.lines.lines.count("map.started") == 1
    assert s.lines.starting("greeting.answered") == ["greeting.answered turn_id=turn-2"]


async def test_an_empty_line_in_the_hold_is_no_learner_line(lead: MakeLead) -> None:
    spoke = asyncio.Event()
    h = await core_held(lead, spoke, EndOfTurn(text=""))
    await long_wait_due(h.timeline)
    await pull_past(h.s.source, spoke)
    await voiced_as(h.s, HOLD_PROMPT, 2)
    await long_wait_due(h.timeline)
    h.released.set()
    await h.s.lines.until("turn.spoken turn_id=turn-3")
    await h.s.close(h.stop, h.running)

    _, again = hold_lines(h.s)
    assert [line for line in again.user_text.splitlines() if "the learner said:" in line] == [
        f"Asked what brings them to PPO, the learner said: {GREETING_REPLY}"
    ]
    assert h.s.loop._background_answer == GREETING_REPLY


async def test_barge_in_during_a_subject_line_stops_it(lead: MakeLead) -> None:
    gate = asyncio.Event()
    barged = asyncio.Event()
    answer = asyncio.Event()
    deltas = ["Nearly there. ", "Keep your last guess. ", "Then the next."]
    h = await core_held(
        lead,
        barged,
        SpeechStarted(),
        answer,
        EndOfTurn(text=LATER_WORDS),
        voiced={HOLD_PROMPT: [spoken_chunks([HELD]), spoken_chunks(deltas)]},
        voiced_gates={HOLD_PROMPT: [None, gate]},
        voiced_holds={HOLD_PROMPT: [0, 2]},
    )
    await h.next_line(2)
    stream = await voiced_as(h.s, HOLD_PROMPT, 2)
    await asyncio.wait_for(stream.held.wait(), HANG_GUARD_S)
    await heard(h.s, "Nearly there.")
    flushes = [step for step, _ in h.s.log].count("flush_playout")
    await pull_past(h.s.source, barged)
    await asyncio.wait_for(stream.ended.wait(), HANG_GUARD_S)
    cut_off = "Then the next." not in h.s.speaker.utterances[-1]
    await pull_past(h.s.source, answer)
    await voiced_as(h.s, HOLD_PROMPT, 3)
    await long_wait_due(h.timeline)
    h.released.set()
    await h.s.lines.until("turn.spoken turn_id=turn-3")
    await h.s.close(h.stop, h.running)

    assert cut_off
    assert stream.closed
    assert stream.yielded == 2
    assert [step for step, _ in h.s.log].count("flush_playout") > flushes
    third = hold_lines(h.s)[2]
    listed = [line for line in third.user_text.splitlines() if line.startswith("- ")]
    assert listed == [f"- {HELD}"]
    assert h.s.lines.lines.count("lead.hold") == 1


async def test_a_line_in_flight_at_landing_finishes_before_the_intro(lead: MakeLead) -> None:
    gate = asyncio.Event()
    h = await core_held(
        lead,
        voiced={HOLD_PROMPT: [spoken_chunks(HOLD_DELTAS)]},
        voiced_gates={HOLD_PROMPT: [gate]},
        voiced_holds={HOLD_PROMPT: [1]},
    )
    stream = await voiced_as(h.s, HOLD_PROMPT, 1)
    await asyncio.wait_for(stream.held.wait(), HANG_GUARD_S)
    h.released.set()
    await h.s.lines.until("map.result")
    early = h.s.voice()
    gate.set()
    await h.s.lines.until("turn.spoken turn_id=turn-2")
    await h.s.close(h.stop, h.running)

    assert early == []
    assert stream.yielded == len(HOLD_DELTAS)
    assert h.s.speaker.utterances[-1][:3] == [*HOLD_CLAUSES, INTRO_CLAUSE]
    assert len(hold_lines(h.s)) == 1


async def test_the_page_thinks_after_a_line_the_core_landed_during(lead: MakeLead) -> None:
    gate = asyncio.Event()
    intro_gate = asyncio.Event()
    h = await core_held(lead, voiced_gates={HOLD_PROMPT: [gate]}, voice_holds={0: intro_gate})
    before = len(states(h.s.log)) - 1
    h.released.set()
    await h.s.lines.until("map.result")
    gate.set()
    await heard(h.s, HELD)
    await reads(h.s, "thinking")
    between = states(h.s.log)[before:]
    intro_gate.set()
    await h.s.lines.until("turn.spoken turn_id=turn-2")
    await h.s.close(h.stop, h.running)

    assert between == ["thinking", "speaking", "thinking"]
    assert states(h.s.log)[before:] == ["thinking", "speaking", "thinking", "speaking", "listening"]


async def test_the_page_alternates_across_subject_lines(lead: MakeLead) -> None:
    h = await core_held(lead)
    await long_wait_due(h.timeline)
    await h.next_line(2)
    await long_wait_due(h.timeline)
    h.released.set()
    await h.s.lines.until("turn.spoken turn_id=turn-2")
    await h.s.close(h.stop, h.running)

    assert states(h.s.log)[-7:] == [
        "thinking",
        "speaking",
        "thinking",
        "speaking",
        "thinking",
        "speaking",
        "listening",
    ]
    assert states_between(h.s.log, HELD, INTRO_CLAUSE)[-2:] == ["thinking", "speaking"]


async def test_an_aside_hint_spends_its_ladder(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p, _ = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        ("no idea", "not_yet"),
        scores=[*CLIP_TRUST_SCORES, *[MISSING] * 3],
        timeline=timeline,
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    timeline.now = 400.0
    await answer(p, 4)
    assert s.loop._aside is not None
    aside, state = s.loop._aside
    await fire_pump(s.loop, timeline, "turn-16")
    hinted = state.ladder.hinted
    await turn_after(s.source, p.gates[8 + 5], "turn-17")
    await p.close()

    assert aside.kind == "recall" and hinted
    assert "turn.pump key=clip:recall" in s.lines.lines
    assert state.ladder.rung == "prompt"
    assert s.lines.starting("ladder.rung key=clip:recall") == [
        "ladder.rung key=clip:recall rung=prompt attempts=1"
    ]


SPENT_FILL_IN = "Her phone keeps the full what?"


async def test_a_spent_hint_gives_a_fill_in(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    filled = ["not_yet\n", f"She keeps the latest copy. {SPENT_FILL_IN}"]
    p = await checking(lead, tmp_path, ("no idea", filled), clock=timeline, pump_pace=timeline.pace)
    s = p.s
    s.loop._lesson.mode = "open"
    state = s.loop._asks[CHECK_ASK]
    await fire_pump(s.loop, timeline, "turn-11")
    await turn_after(s.source, p.gates[8], "turn-12")
    await p.close()

    assert (state.ladder.rung, state.blank) == ("prompt", SPENT_FILL_IN)


async def test_a_hint_rung_without_a_question_is_followed_by_a_clue_question(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await checking(lead, tmp_path, ("two", ["answered_wrong\n", "Think about Dallas."]))
    s = p.s
    mark = len(s.reasoning.voiced)
    await answer(p, 0)
    await p.close()

    state = s.loop._asks[CHECK_ASK]
    assert state.ladder.rung == "hint"
    assert ask_kinds_after(s, mark) == [ASK_KINDS["hint_again"]]
    assert s.speaker.utterances[-1] == ["Think about Dallas.", *HINT_CLAUSES]
    assert s.lines.starting("reply.followed turn_id=turn-11") == [
        "reply.followed turn_id=turn-11 n=1"
    ]
    assert "question.asked turn_id=turn-11 kind=rung key=clip:3" in s.lines.lines


async def test_a_hint_that_asks_nothing_is_followed_by_a_clue_question(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        clock=timeline,
        pump_pace=timeline.pace,
        voiced={
            ASK_PROMPT: [
                spoken_chunks([asked_text("policy")]),
                spoken_chunks(["Think about Dallas."]),
                spoken_chunks(["What does Dallas hold?"]),
            ]
        },
    )
    await p.turn(0)
    mark = len(p.s.reasoning.voiced)
    await fire_pump(p.s.loop, timeline, "turn-3")
    await p.close()

    assert ask_kinds_after(p.s, mark) == [ASK_KINDS["hint"], ASK_KINDS["hint_again"]]
    assert p.s.speaker.utterances[2] == ["Think about Dallas.", "What does Dallas hold?"]
    assert p.s.lines.starting("question.asked turn_id=turn-3") == [
        "question.asked turn_id=turn-3 kind=hint key=policy:explain"
    ]


FOLLOW_UP_SAID = "What would her phone have to store?"


async def test_a_follow_up_hint_works_on_the_follow_up(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("answered_partly", FOLLOW_UP_SAID)],
        clock=timeline,
        pump_pace=timeline.pace,
    )
    await p.turn(0)
    await p.turn(1)
    await fire_pump(p.s.loop, timeline, "turn-4")
    await p.close()

    assert "probe.asked idea=policy kind=follow_up n=2" in p.s.lines.lines
    (call,) = asked_kind(p.s, "hint")
    lines = call.user_text.splitlines()
    assert f"Pending question: {FOLLOW_UP_SAID}" in lines
    at = lines.index("What a full answer covers, to keep the same best answer:")
    expects = VIEW.idea("policy").explain.expects
    assert lines[at + 1 : at + 1 + len(expects)] == [f"- {expect}" for expect in expects]
    assert "turn.pump key=policy:follow_up" in p.s.lines.lines


async def test_a_hint_is_never_held_to_the_map_answer(lead: MakeLead, tmp_path: Path) -> None:
    policy = asked_text("policy")
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path / "hint",
        told(FIRST_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("answered_right")],
        verdicts={policy: [verdict_call(True, True), verdict_call(False, True)]},
        clock=timeline,
        pump_pace=timeline.pace,
    )
    await p.turn(0)
    s = p.s
    mark = len(s.reasoning.voiced)
    await fire_pump(s.loop, timeline, "turn-3")
    await s.lines.until("question.judged key=policy:explain", 2)
    await turn_after(s.source, p.gates[1], "turn-4")
    await asyncio.wait_for(s.reasoning.sided(SCORE_TOOL, 1), HANG_GUARD_S)
    await p.close()

    assert re.fullmatch(
        r"question\.judged key=policy:explain same=false example=true ms=\d+ late=false",
        judged_line(s, "policy:explain", "same=false"),
    )
    assert s.lines.starting("question.drifted") == []
    assert s.lines.starting("answer.voided") == []
    assert "probe.label idea=policy label=answered_right fast=False" in s.lines.lines
    assert [c for c in asked_kind(s, "probe") if f"Pending question: {policy}" in c.user_text] == []
    assert ASK_KINDS["probe"] not in ask_kinds_after(s, mark)

    step = CHECK_SCENE.steps[CHECK_ASK[1] - 1]
    p = await checking(
        lead,
        tmp_path / "rung",
        ("two", "answered_wrong"),
        ("three", "answered_wrong"),
        ("it grows", "answered_right"),
        verdicts={step.ask: [verdict_call(True, True), verdict_call(False, True)]},
    )
    s = p.s
    await answer(p, 0)
    await answer(p, 1)
    await s.lines.until("question.judged key=clip:3", 2)
    await answer(p, 2)
    await p.close()

    assert "ladder.rung key=clip:3 rung=prompt attempts=2" in s.lines.lines
    assert "question.asked turn_id=turn-12 kind=rung key=clip:3" in s.lines.lines
    assert re.fullmatch(
        r"question\.judged key=clip:3 same=false example=true ms=\d+ late=false",
        judged_line(s, "clip:3", "same=false"),
    )
    assert s.lines.starting("question.drifted") == []
    assert s.lines.starting("answer.voided") == []
    assert "answer.labelled key=clip:3 kind=check label=answered_right fast=False" in (
        s.lines.lines
    )

    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path / "again",
        told(FIRST_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("answered_right")],
        verdicts={policy: [verdict_call(True, True), verdict_call(True, False)]},
        clock=timeline,
        pump_pace=timeline.pace,
    )
    await p.turn(0)
    s = p.s
    await fire_pump(s.loop, timeline, "turn-3")
    await s.lines.until("question.drifted")
    await turn_after(s.source, p.gates[1], "turn-4")
    await s.lines.until("probe.asked idea=policy", 2)
    await s.lines.until("turn.spoken turn_id=turn-5")
    armed = s.loop._pump_timer
    await p.close()

    assert s.lines.starting("question.drifted") == [
        "question.drifted key=policy:explain idea=policy"
    ]
    assert "answer.voided key=policy:explain" in s.lines.lines
    assert "question.asked turn_id=turn-5 kind=probe key=policy:explain" in s.lines.lines
    assert "policy:explain" in s.loop._hinted
    assert armed is not None and armed.get_name() == "quiet-pump"
    assert len(asked_kind(s, "hint")) == 1


async def test_a_hint_never_clears_an_earlier_drift(lead: MakeLead, tmp_path: Path) -> None:
    policy = asked_text("policy")
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("answered_right")],
        verdicts={policy: [verdict_call(True, False), verdict_call(True, True)]},
        clock=timeline,
        pump_pace=timeline.pace,
    )
    await p.turn(0)
    s = p.s
    await s.lines.until("question.drifted")
    await fire_pump(s.loop, timeline, "turn-3")
    await s.lines.until("question.judged key=policy:explain", 2)
    await turn_after(s.source, p.gates[1], "turn-4")
    await s.lines.until("answer.voided")
    await p.close()

    assert "question.asked turn_id=turn-3 kind=hint key=policy:explain" in s.lines.lines
    assert re.fullmatch(
        r"question\.judged key=policy:explain same=true example=true ms=\d+ late=false",
        s.lines.starting("question.judged key=policy:explain")[1],
    )
    assert s.lines.starting("question.drifted") == [
        "question.drifted key=policy:explain idea=policy"
    ]
    assert "probe.label idea=policy label=answered_right fast=False" in s.lines.lines
    assert s.lines.starting("answer.voided") == ["answer.voided key=policy:explain"]
    assert s.lines.starting("probe.scored") == []
    assert s.reasoning.side_prompts[SCORE_TOOL] == []


async def test_a_pump_turn_logs_its_chunk(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await probing(lead, tmp_path, clock=timeline, pump_pace=timeline.pace)
    await p.turn(0)
    await fire_pump(p.s.loop, timeline, "turn-3")
    await p.close()

    s = p.s
    assert s.speaker.utterances[2] == HINT_CLAUSES
    pumped = s.speaker.chunks[-len(s.speaker.utterances[2]) :]
    assert s.lines.starting("chunk.played turn_id=turn-3 ") == [
        f"chunk.played turn_id=turn-3 chunk_id={chunk.id} lead_ms=0 audio_ms=0" for chunk in pumped
    ]


async def test_the_pump_holds_the_commit_prediction(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await committing(lead, tmp_path, clock=timeline, pump_pace=timeline.pace, **gated_routes())
    s = p.s
    await trust_turn(p)
    voiced = len(s.voice())
    await fire_pump(s.loop, timeline, "turn-8")
    await p.close()

    state = s.loop._asks[("clip", 1)]
    assert s.speaker.utterances[-1] == HINT_CLAUSES
    assert "turn.pump key=clip:1" in s.lines.lines
    assert s.loop._phase == "predicting"
    assert len(s.voice()) == voiced
    assert (state.kind, state.attempts, state.scores) == ("predict", [], {})
    assert not [prompt for _, prompt in s.reasoning.every if PUMP_TEXT in prompt.user_text]


async def test_a_pumped_answer_is_slow(lead: MakeLead, tmp_path: Path) -> None:
    probed = Timeline()
    p = await probing(
        lead,
        tmp_path,
        quick(FIRST_ANSWER),
        replies=[LEAD_DELTAS, probe_reply("answered_right")],
        clock=probed,
        pump_pace=probed.pace,
    )
    await p.turn(0)
    await fire_pump(p.s.loop, probed, "turn-3")
    probed.advance(probed.now + 3.0)
    await turn_after(p.s.source, p.gates[1], "turn-4")
    await p.close()

    assert p.s.speaker.utterances[2] == HINT_CLAUSES
    assert "probe.label idea=policy label=answered_right fast=False" in p.s.lines.lines

    checked = Timeline()
    p = await checking(
        lead,
        tmp_path / "check",
        ("two", "answered_partly"),
        (quick("three"), "answered_wrong"),
        clock=checked,
        pump_pace=checked.pace,
    )
    await answer(p, 0)
    await fire_pump(p.s.loop, checked, "turn-12")
    checked.advance(checked.now + 3.0)
    await turn_after(p.s.source, p.gates[9], "turn-13")
    await p.close()

    assert "turn.pump key=clip:3" in p.s.lines.lines
    assert p.s.lines.starting("answer.labelled key=clip:3")[-1] == (
        "answer.labelled key=clip:3 kind=check label=answered_wrong fast=False"
    )


async def test_speech_cancels_the_pump(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    gate = asyncio.Event()
    p = await probing(
        lead,
        tmp_path,
        [SpeechStarted()],
        clock=timeline,
        pump_pace=timeline.pace,
        voiced_gates={ASK_PROMPT: [None, gate]},
    )
    await p.turn(0)
    s = p.s
    end = s.loop._played_end
    assert end is not None
    await timeline.sleeping(end)
    timeline.advance(end)
    await timeline.sleeping(end + HINT_AFTER_S)
    timer = s.loop._pump_timer
    assert timer is not None
    held = s.reasoning.voiced_streams[-1]
    await asyncio.wait_for(held.held.wait(), HANG_GUARD_S)
    timeline.advance(end + 5.0)
    await pull_past(s.source, p.gates[1])
    timeline.advance(end + HINT_AFTER_S)
    await asyncio.gather(timer, return_exceptions=True)
    await p.close()

    assert timer.cancelled()
    assert held.closed and held.yielded == 0
    assert s.loop._dispatched == 2
    assert len(s.speaker.utterances) == 2


async def test_no_pump_without_a_question() -> None:
    timeline = Timeline()
    stop = asyncio.Event()
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(log, [], speaker.received)
    loop = split_loop(
        log,
        ScriptedSource([stop]),
        speaker,
        reasoning,
        page,
        scripts=WATCHED_SCRIPTS,
        clock=timeline,
        cfg=lesson_cfg(WATCHED),
        pump_pace=timeline.pace,
    )

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    armed = (loop._pump_timer, timeline.due())
    timeline.advance(HINT_AFTER_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert loop._lesson.asking() is None
    assert armed == (None, [])
    assert loop._dispatched == 1


async def test_the_pump_runs_in_the_probe(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await probing(lead, tmp_path, clock=timeline, pump_pace=timeline.pace)
    await p.turn(0)
    pending = p.s.loop._pending
    await fire_pump(p.s.loop, timeline, "turn-3")
    await p.close()

    (call,) = asked_kind(p.s, "hint")
    assert f"Pending question: {asked_text('policy')}" in call.user_text.splitlines()
    assert p.s.speaker.utterances[2] == HINT_CLAUSES
    assert "turn.pump key=policy:explain" in p.s.lines.lines
    assert p.s.loop._pending == pending and p.s.loop._phase == "probing"


async def test_a_silent_turn_arms_no_pump(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await checking(lead, tmp_path, ("hmm", ["other"]), clock=timeline, pump_pace=timeline.pace)
    s = p.s
    await answer(p, 0)
    armed = (s.loop._pump_timer, timeline.due())
    dispatched = s.loop._dispatched
    timeline.advance(timeline.now + HINT_AFTER_S)
    await p.close()

    assert s.speaker.utterances[-1] == []
    assert armed == (None, [])
    assert s.loop._dispatched == dispatched
    assert not [line for line in s.lines.lines if line.startswith("turn.pump")]


async def test_a_silent_turn_after_a_spoken_one_arms_none(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await checking(lead, tmp_path, ("hmm", ["other"]), clock=timeline, pump_pace=timeline.pace)
    s = p.s
    asked_end = s.loop._played_end
    assert asked_end is not None
    await timeline.sleeping(asked_end)
    timeline.advance(asked_end)
    await timeline.sleeping(asked_end + HINT_AFTER_S)
    timer = s.loop._pump_timer
    assert timer is not None
    timeline.advance(asked_end + HINT_AFTER_S - 1.0)
    await answer(p, 0)
    armed = (s.loop._pump_timer, timeline.due())
    dispatched = s.loop._dispatched
    timeline.advance(timeline.now + HINT_AFTER_S)
    await p.close()

    assert timer.cancelled()
    assert armed == (None, [])
    assert s.loop._dispatched == dispatched
    assert not [line for line in s.lines.lines if line.startswith("turn.pump")]
    assert len(asked_kind(s, "hint")) == 1


async def test_an_empty_live_reply_is_asked_again(lead: MakeLead, tmp_path: Path) -> None:
    p = await checking(lead, tmp_path, ("it shrinks", ""), fallback=voiced("answered_wrong"))
    s = p.s
    before = len(s.voice())
    await answer(p, 0)
    await p.close()

    first, second = s.voice()[before:]
    assert (first.system, first.user_text) == (second.system, second.user_text)
    assert s.lines.starting("reply.retried") == ["reply.retried turn_id=turn-11 n=1 why=empty"]
    retried = s.lines.lines.index("reply.retried turn_id=turn-11 n=1 why=empty")
    (labelled,) = s.lines.starting("reply.label turn_id=turn-11 ")
    assert retried < s.lines.lines.index(labelled)
    assert s.lines.starting("reply.unlabelled") == []
    assert "answer.labelled key=clip:3 kind=check label=answered_wrong fast=False" in s.lines.lines
    assert s.speaker.utterances[-1] == NUDGE


async def test_an_empty_probe_reply_is_asked_again(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        replies=[LEAD_DELTAS, [], probe_reply("answered_right")],
        built=True,
    )
    await p.turn(0)
    await p.turn(1)
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    await p.close()

    s = p.s
    assert s.speaker.utterances[2] == reply_clauses(asked_text("advantage"))
    lead_call, first, second = s.voice()
    assert [lead_call.system, first.system] == [INTRO_PROMPT, PROBE_PROMPT]
    assert (first.system, first.user_text) == (second.system, second.user_text)
    assert s.lines.starting("reply.retried") == ["reply.retried turn_id=turn-3 n=1 why=empty"]
    assert "probe.label idea=policy label=answered_right fast=False" in s.lines.lines
    assert "probe.asked idea=advantage kind=explain n=2" in s.lines.lines
    assert s.loop._phase == "probing"


class HeldSecondStream(FakeReasoning):
    def __init__(self, log: list[tuple[str, object]], received: asyncio.Event) -> None:
        super().__init__(log, [], received)
        self.hold = asyncio.Event()

    def start_turn(self, prompt: TurnPrompt, *args: object, **kwargs: object) -> FakeStream:
        stream = super().start_turn(prompt, *args, **kwargs)
        if len(self.streams) == 2:
            empty = [TurnChunk(kind="spoken", text="")]
            stream = FakeStream(empty, self._log, self._received, self.hold)
            self.streams[-1] = stream
        return stream


def retried(turn_id: str, count: int) -> list[str]:
    return [f"reply.retried turn_id={turn_id} n={n} why=empty" for n in range(1, count + 1)]


async def test_empty_replies_retry_until_one_arrives(
    lead: MakeLead, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    p = await probing(
        lead, tmp_path, told(FIRST_ANSWER), replies=[LEAD_DELTAS, [], [], [], POLICY_REACTION]
    )
    await p.turn(0)
    await p.turn(1)
    await p.close()

    s = p.s
    probes = s.voice()[1:]
    assert len(probes) == 4
    assert len({(prompt.system, prompt.user_text) for prompt in probes}) == 1
    assert s.speaker.utterances[2] == [
        "It maps states to actions.",
        *clauses(asked_text("returns")),
    ]
    assert s.lines.starting("reply.retried") == retried("turn-3", 3)

    p = await probing(
        lead, tmp_path / "once", told(FIRST_ANSWER), replies=[LEAD_DELTAS, [], POLICY_REACTION]
    )
    await p.turn(0)
    await p.turn(1)
    await p.close()

    s = p.s
    assert s.speaker.utterances[2] == [
        "It maps states to actions.",
        *clauses(asked_text("returns")),
    ]
    assert s.lines.starting("reply.retried") == retried("turn-3", 1)

    caplog.set_level(logging.INFO, logger="tutor.session")
    caplog.clear()
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reaction = spoken_chunks(["answered_wrong\nNot quite", " right."])
    reasoning = FakeReasoning(log, [], speaker.received, turns=[[], [], [], reaction])
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="two"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    await turn_after(source, first, "turn-2")
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances[1][0] == "Not quite right."
    assert [prompt.system for prompt in reasoning.prompts[-4:]] == [LIVE_PROMPT] * 4
    messages = session_messages(caplog)
    assert [m for m in messages if m.startswith("reply.retried")] == retried("turn-2", 3)

    caplog.clear()
    log = []
    speaker = FakeSpeaker(log)
    drained = spoken_chunks(SPOKEN_DELTAS)
    reasoning = FakeReasoning(log, [], speaker.received, turns=[[], [], [], drained])
    loop = TurnLoop(
        config(tmp_path).model_copy(update={"system": LESSON_PROMPT}),
        ScriptedSource([EndOfTurn(text=USER_TEXT), speaker.finished]),
        FakeSearch(log, found()),
        speaker,
        LoggingTransport(log),
        reasoning,
        FakeRegistry(log),
        FakeClock(),
    )
    await asyncio.wait_for(loop.run(), HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert len(reasoning.prompts) == 4
    assert all(prompt.system.startswith(LESSON_PROMPT) for prompt in reasoning.prompts)
    assert speaker.utterances == [SPOKEN_CLAUSES]
    messages = session_messages(caplog)
    assert [m for m in messages if m.startswith("reply.retried")] == retried("turn-1", 3)


async def test_a_cancel_stops_the_retries(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.session")
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log, fires=True)
    reasoning = HeldSecondStream(log, speaker.received)
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="two"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    running = asyncio.create_task(loop.run())
    await opening_done(page)
    await pull_past(source, first)
    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    while len(reasoning.streams) < 2:
        reasoning.started.clear()
        await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[1].held.wait(), HANG_GUARD_S)
    turn = turn_task("turn-2")
    turn.cancel()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert turn.cancelled()
    assert len(reasoning.streams) == 2
    messages = session_messages(caplog)
    assert [m for m in messages if m.startswith("reply.retried")] == retried("turn-2", 1)


async def test_an_empty_prediction_reply_is_asked_again(lead: MakeLead, tmp_path: Path) -> None:
    right = ["answered_right\n", "Interesting. ", "Sure, or a guess?"]
    p = await committing(
        lead,
        tmp_path,
        told(SECOND_ANSWER),
        told(SURE_WORDS),
        routes=[check_route()] * 2,
        route_gates=[None, asyncio.Event()],
        scripts=[scene_script(CHECK_SCENE)],
        replies=[[], right, SURE_DELTAS],
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        await trust_turn(p)
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    before = len(s.voice())
    await p.turn(6)
    asked = (len(s.voice()) - before, s.loop._phase, s.loop._asks[("clip", 1)].kind)
    await p.turn(7)
    await p.close()

    assert asked == (2, "predicting", "sure")
    assert s.lines.starting("reply.retried") == ["reply.retried turn_id=turn-8 n=1 why=empty"]
    assert "answer.labelled key=clip:1 kind=predict label=answered_right fast=False" in (
        s.lines.lines
    )
    assert SURE_PENDING_LINE in s.voice()[-1].user_text.splitlines()
    assert "lead.phase from=predicting to=waiting" in s.lines.lines


NOT_SURE = "I'm not sure, I'd only be guessing."


async def test_a_not_sure_prediction_is_not_reasked(lead: MakeLead, tmp_path: Path) -> None:
    p = await committing(
        lead,
        tmp_path,
        told(NOT_SURE),
        routes=[check_route()] * 2,
        route_gates=[None, asyncio.Event()],
        scripts=[scene_script(CHECK_SCENE)],
        replies=[["not_yet\n", "The ratio starts at one."]],
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        await trust_turn(p)
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await p.turn(6)
    await p.close()

    reacted = [
        prompt for prompt in s.voice() if f"The learner now says: {NOT_SURE}" in prompt.user_text
    ]
    (reaction,) = reacted
    flat = " ".join(PREDICT_LINE.split())
    assert PREDICT_LINE in reaction.user_text.splitlines()
    assert "never put the prediction question again" in flat
    assert "the lesson goes on and teaches" in flat
    later = s.voice()[s.voice().index(reaction) + 1 :]
    assert not [prompt for prompt in later if f"Pending question: {PREDICT}" in prompt.user_text]
    assert len([line for line in s.lines.lines if "kind=predict key=clip:1" in line]) == 1
    assert "answer.labelled key=clip:1 kind=predict label=not_yet fast=False" in s.lines.lines
    assert "lead.phase from=predicting to=waiting" in s.lines.lines
    assert s.loop._asks[("clip", 1)].resolved


async def test_a_reply_that_raises_is_not_asked_again(caplog: pytest.LogCaptureFixture) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log, [], speaker.received, turns=[[]], stream_raises=RateLimited(RATE_LIMIT_DETAIL)
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="is it one number?"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        await pull_past(source, first)
        await asyncio.wait_for(asyncio.wait([turn_task("turn-2")]), HANG_GUARD_S)
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert [name for name, _ in reasoning.every if name == "voice"] == ["voice"]
    messages = session_messages(caplog)
    assert not any(m.startswith("reply.retried") for m in messages)
    assert "turn.reasoning_failed turn_id=turn-2 error=RateLimited" in messages
    assert states(log)[-1] == "listening"


async def test_an_unlabelled_reply_is_not_asked_again(caplog: pytest.LogCaptureFixture) -> None:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reasoning = FakeReasoning(
        log, [], speaker.received, turns=[spoken_chunks(["The ratio ", "is one."])]
    )
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="hmm"), stop])
    loop = split_loop(log, source, speaker, reasoning, page)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        await turn_after(source, first, "turn-2")
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert [name for name, _ in reasoning.every if name == "voice"] == ["voice"]
    assert [" ".join(text.split()) for text in speaker.utterances[1]] == ["The ratio is one."]
    messages = session_messages(caplog)
    assert any(re.fullmatch(r"reply\.unlabelled turn_id=turn-2 ms=\d+", m) for m in messages)
    assert not any(m.startswith("reply.retried") for m in messages)


RETRIEVAL_ROUTE = [
    RouteEntry(idea="clip", depth="full"),
    RouteEntry(idea="trust", depth="brief"),
    RouteEntry(idea="ppo", depth="brief"),
    *(
        RouteEntry(idea=idea, depth="skip")
        for idea in ("ratio", "baseline", "policy", "returns", "advantage")
    ),
]
BRIEF_PPO = lead_scene("ppo", {1: "predict", 3: "explain_back"}, 3)
CLIP_RECALL = VIEW.idea("clip").recall[0]
CLIP_ASIDE = CLIP_RECALL.text
GUESSED = score_call("missing", "missing")
SURE_MISS = [
    TurnChunk(
        kind="tool_call",
        text=json.dumps({"marks": ["missing"], "confidence": "sure"}),
        tool_call_id="call-score",
        tool_name=SCORE_TOOL,
    )
]
CLIP_ANSWERS = [("it grows", "answered_right"), ("it grows by one each step", "answered_right")]
TRUST_ANSWERS = [
    ("no idea", "not_yet"),
    ("it grows", "answered_right"),
    ("it grows by one", "answered_right"),
]
CLIP_TRUST_SCORES = [MISSING] * 13
RECALLED = ("between point eight and one point two", "answered_right")


async def unpumped(wait: float) -> None:
    await asyncio.Event().wait()


def retrieval_route(
    scene: Scene = CHECK_SCENE, route: list[RouteEntry] = RETRIEVAL_ROUTE
) -> list[TurnChunk]:
    entries = [entry.model_dump() for entry in route]
    return tool_reply(ROUTE_TOOL, {"profile": PROFILE, "route": entries, "scene": drafted(scene)})


async def retrieving(
    lead: MakeLead,
    state_dir: Path,
    *answers: tuple[str, str] | list[InputEvent],
    probed: Sequence[list[TurnChunk]] = SCORES,
    scores: Sequence[list[TurnChunk]] = (),
    score_gates: Sequence[asyncio.Event | None] = (),
    speaker_for: Callable[[list[tuple[str, object]]], FakeSpeaker] | None = None,
    spent: Collection[str] = ("clip", "trust"),
    clip: Scene = CHECK_SCENE,
    trust: Scene = TRUST_SCENE,
    route: list[RouteEntry] = RETRIEVAL_ROUTE,
    following: Sequence[Scene] = (BRIEF_PPO,),
    scripted: Sequence[Scene] = (BRIEF_PPO,),
    scene_gates: Sequence[asyncio.Event | None] = (),
    heard: Callable[[str], list[InputEvent]] = told,
    trust_reply: list[TurnChunk] | None = None,
    timeline: Timeline | None = None,
    **update: object,
) -> tuple[Probing, SetClock | Timeline]:
    clock = SetClock() if timeline is None else timeline
    p = await committing(
        lead,
        state_dir,
        told(SECOND_ANSWER),
        told(SURE_WORDS),
        *(each if isinstance(each, list) else heard(each[0]) for each in answers),
        scores=[*probed, GUESSED, *scores],
        score_gates=[*[None] * (len(probed) + 1), *score_gates],
        routes=[retrieval_route(clip, route)] * 2,
        route_gates=[None, asyncio.Event()],
        scenes=[trust_reply or scene_reply(trust), *(scene_reply(scene) for scene in following)],
        scene_gates=scene_gates,
        scripts=[scene_script(clip), scene_script(trust), *map(scene_script, scripted)],
        replies=[
            WRONG_PREDICTION,
            SURE_DELTAS,
            *(voiced(each[1]) for each in answers if isinstance(each, tuple)),
        ],
        fires=True,
        clock=clock,
        pump_pace=unpumped if timeline is None else timeline.pace,
        speaker_for=speaker_for,
        **update,
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    # these tests are about the retrieval queue, so the catch-ups their weak ideas earn are spent
    s.loop._lesson.used.update(spent)
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        await trust_turn(p)
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await p.turn(6)
    await p.turn(7)
    await s.lines.until("turn.spoken turn_id=turn-10")
    return p, clock


def picked(s: Lead) -> list[str]:
    return s.lines.starting("retrieval.picked")


async def test_scene_ends_are_counted(lead: MakeLead, tmp_path: Path) -> None:
    p, clock = await retrieving(lead, tmp_path, *CLIP_ANSWERS)
    s = p.s
    clock.now = 50.0
    await answer(p, 0)
    before = s.loop._ended
    clock.now = 70.0
    await answer(p, 1)
    await p.close()

    clip = s.loop._record.ideas["clip"]
    assert (before, s.loop._ended) == (0, 1)
    assert (clip.taught_scene, clip.last_taught) == (1, 70.0)
    assert s.lines.starting("scene.ended") == ["scene.ended n=1 idea=clip"]


async def test_a_closing_answer_keeps_its_scene(lead: MakeLead, tmp_path: Path) -> None:
    gate = asyncio.Event()
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        scores=[COVERED] * 6,
        score_gates=[None] * 3 + [gate] * 3,
    )
    s = p.s
    clock.now = 10.0
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    clock.now = 20.0
    await answer(p, 1)
    passed = s.loop._ended
    clock.now = 30.0
    gate.set()
    await s.lines.until("answer.scored idea=clip kind=explain_back")
    await p.close()

    clip = s.loop._record.ideas["clip"]
    assert passed == 1
    assert (clip.solid_scenes, clip.status, clip.last_asked) == ([0, 0], "solid", 20.0)


async def test_nothing_is_due_at_the_first_boundary(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await retrieving(lead, tmp_path, *CLIP_ANSWERS)
    s = p.s
    await answer(p, 0)
    await answer(p, 1)
    await p.close()

    assert picked(s) == ["retrieval.picked ended=1 idea=none kind=none"]
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("clip", 5), ask_text("trust", 1)]


async def test_a_due_idea_is_asked_before_the_next_scene(lead: MakeLead, tmp_path: Path) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        RECALLED,
        scores=[*CLIP_TRUST_SCORES, *[COVERED] * 3],
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    clock.now = 400.0
    await answer(p, 4)
    boundary = list(s.speaker.utterances[-1])
    status = s.loop._record.ideas["clip"].status
    await answer(p, 5)
    items = await scored_to(s, 16)
    await p.close()

    assert status == "partial"
    assert picked(s)[-1] == "retrieval.picked ended=2 idea=clip kind=recall"
    assert boundary == [*NUDGE, teach_text("trust", 3), *clauses(CLIP_ASIDE)]
    assert [(i["question"], i["answer"]) for i in items[-3:]] == [
        (CLIP_RECALL.text, RECALLED[0])
    ] * 3
    assert s.speaker.utterances[-1] == [*NUDGE, ask_text("ppo", 1)]
    assert s.loop._aside is None


async def test_asides_are_voice_asked(lead: MakeLead, tmp_path: Path) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        RECALLED,
        scores=[*CLIP_TRUST_SCORES, *[COVERED] * 3],
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    asked = "Which part of the clip comes back to you first?"
    s.reasoning._voiced[ASK_PROMPT] = deque([spoken_chunks([asked])])
    clock.now = 400.0
    await answer(p, 4)
    boundary = list(s.speaker.utterances[-1])
    aside = s.loop._aside
    await answer(p, 5)
    await p.close()

    (call,) = asked_kind(s, "aside")
    assert f"Pending question: {CLIP_RECALL.text}" in call.user_text.splitlines()
    assert boundary == [*NUDGE, teach_text("trust", 3), asked]
    assert aside is not None and aside[0] == Aside("recall", "clip", CLIP_RECALL, None)
    assert "question.asked turn_id=turn-15 kind=recall key=clip:recall" in s.lines.lines


async def test_an_aside_runs_the_ladder(lead: MakeLead, tmp_path: Path) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        ("between zero and one", "answered_wrong"),
        scores=[*CLIP_TRUST_SCORES, *[MISSING] * 3],
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    clock.now = 400.0
    await answer(p, 4)
    await answer(p, 5)
    await p.close()

    assert s.loop._aside is not None
    state = s.loop._aside[1]
    assert (state.kind, state.ladder.rung) == ("recall", "hint")
    asked = s.voice()[-1].user_text.splitlines()
    assert f"Pending question (recall): {CLIP_RECALL.text}" in asked
    assert f"If the answer is wrong: {RUNG_TEXT['hint']}" in asked
    assert s.speaker.utterances[-1] == NUDGE
    assert not [text for text in s.said() if ask_text("ppo", 1) in text]


async def test_an_aside_after_its_reveal_asks_for_a_say_back(
    lead: MakeLead, tmp_path: Path
) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        *[("between zero and one", "answered_wrong")] * 2,
        ("between zero and one", ["answered_wrong\n", "It is held between 0.8 and 1.2. Why?"]),
        *[("go on", "go_on")] * 2,
        scores=[*CLIP_TRUST_SCORES, *[MISSING] * 9],
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    clock.now = 400.0
    for k in range(4, 9):
        await answer(p, k)
    state = s.loop._aside[1] if s.loop._aside is not None else None
    said_back = s.speaker.utterances[-1]
    await answer(p, 9)
    await p.close()

    assert state is not None
    assert (state.kind, state.ladder.rung, state.said_back) == ("after_reveal", "reveal", True)
    (asked_back,) = asked_kind(s, "say_back")
    assert f"Pending question: {CLIP_RECALL.text}" in asked_back.user_text.splitlines()
    assert said_back == clauses(CLIP_RECALL.text)
    assert len(asked_kind(s, "aside")) == 1
    assert s.loop._aside is None
    assert state.resolved
    assert s.speaker.utterances[-1] == [ask_text("ppo", 1)]


async def test_an_aside_cut_off_is_picked_again(lead: MakeLead, tmp_path: Path) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        [SpeechStarted()],
        ("go on", "go_on"),
        scores=CLIP_TRUST_SCORES,
        speaker_for=lambda log: HeldOnSpeaker(log, clauses(CLIP_ASIDE)[0]),
    )
    s = p.s
    speaker = typing.cast(HeldOnSpeaker, s.speaker)
    for k in range(4):
        await answer(p, k)
    clock.now = 400.0
    await pull_past(s.source, p.gates[12])
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    await pull_past(s.source, p.gates[13])
    cut = s.loop._aside
    speaker.release.set()
    await turn_after(s.source, p.gates[14], "turn-16")
    await p.close()

    assert cut is None
    assert picked(s)[1:] == ["retrieval.picked ended=2 idea=clip kind=recall"] * 2
    assert s.speaker.utterances[-1] == clauses(CLIP_ASIDE)
    assert s.loop._aside is not None
    assert s.loop._aside[0].question == CLIP_RECALL


async def test_an_unheard_aside_is_not_pending(lead: MakeLead, tmp_path: Path) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        [SpeechStarted()],
        ("go on", "go_on"),
        [SpeechStarted()],
        ("go on", "go_on"),
        scores=CLIP_TRUST_SCORES,
        speaker_for=BackloggedSpeaker,
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    clock.now = 400.0
    await answer(p, 4)
    boundary = s.loop._aside is not None
    clock.now = 401.0
    await pull_past(s.source, p.gates[13])
    early = (s.loop._aside, s.loop._retrieval.unused("clip"))
    await turn_after(s.source, p.gates[14], "turn-16")
    again = list(s.speaker.utterances[-1])
    clock.now = 413.0
    await pull_past(s.source, p.gates[15])
    kept = s.loop._aside is not None
    await turn_after(s.source, p.gates[16], "turn-17")
    await p.close()

    assert boundary
    assert early == (None, CLIP_RECALL)
    assert again == clauses(CLIP_ASIDE)
    assert kept
    assert s.speaker.utterances[-1] == clauses(CLIP_ASIDE)
    assert s.loop._aside is not None
    assert s.loop._aside[1].reasks == 1
    assert s.loop._retrieval.unused("clip") == VIEW.idea("clip").recall[1]


async def test_a_pair_after_ten_minutes(lead: MakeLead, tmp_path: Path) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        ("the clip, it flattens the objective", "answered_right"),
        scores=[*CLIP_TRUST_SCORES, *[COVERED_BOTH] * 3],
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    clock.now = 600.0
    await answer(p, 4)
    boundary = list(s.speaker.utterances[-1])
    await answer(p, 5)
    await s.lines.until("answer.scored idea=clip kind=pair")
    await p.close()

    pair = VIEW.pairs[1]
    assert picked(s)[-1] == "retrieval.picked ended=2 idea=clip kind=pair"
    assert boundary[2:] == [teach_text("trust", 3), *clauses(pair.question.text)]
    record = s.loop._record
    entry = record.answers[-1]
    assert (entry.ideas, entry.kind, entry.status) == (["clip", "trust"], "pair", "solid")
    clip, trust = (record.ideas[idea] for idea in pair.ideas)
    assert (clip.status, clip.solid_scenes, clip.last_asked) == ("solid", [2], 600.0)
    assert (trust.status, trust.solid_scenes, trust.last_asked) == ("solid", [2], 600.0)


async def test_a_confident_wrong_prediction_goes_first(lead: MakeLead, tmp_path: Path) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        ("it shrinks", "answered_wrong"),
        ("pretty sure", "other"),
        *TRUST_ANSWERS[1:],
        ("no idea", "not_yet"),
        ("it grows by one", "answered_right"),
        scores=[
            *[SURE_MISS] * 3,
            *[COVERED] * 3,
            SURE_MISS,
            *[MISSING] * 6,
            MISSING,
            *[MISSING] * 3,
        ],
    )
    s = p.s
    await answer(p, 0)
    await answer(p, 1)
    clock.now = 100.0
    for k in range(2, 7):
        await answer(p, k)
    clock.now = 400.0
    await answer(p, 7)
    await p.close()

    record = s.loop._record
    assert record.ideas["clip"].confident_errors == 1
    assert record.ideas["trust"].confident_errors == 1
    assert picked(s) == [
        "retrieval.picked ended=1 idea=none kind=none",
        "retrieval.picked ended=2 idea=none kind=none",
        "retrieval.picked ended=3 idea=trust kind=recall",
    ]
    trust = VIEW.idea("trust").recall[0].text
    assert s.speaker.utterances[-1][-len(clauses(trust)) :] == clauses(trust)


async def test_a_confident_wrong_commit_prediction_goes_first(
    lead: MakeLead, tmp_path: Path
) -> None:
    answers = [
        *CLIP_ANSWERS,
        ("it shrinks", "answered_wrong"),
        ("pretty sure", "other"),
        *TRUST_ANSWERS[1:],
        ("no idea", "not_yet"),
        ("it grows by one", "answered_right"),
    ]
    sure_guess = [
        TurnChunk(
            kind="tool_call",
            text=json.dumps({"marks": ["missing", "missing"], "confidence": "sure"}),
            tool_call_id="call-score",
            tool_name=SCORE_TOOL,
        )
    ]
    route_gate = asyncio.Event()
    clock = SetClock()
    p = await committing(
        lead,
        tmp_path,
        told(SECOND_ANSWER),
        told(SURE_WORDS),
        *(told(text) for text, _ in answers),
        scores=[*SCORES, sure_guess, *[MISSING] * 6, SURE_MISS, *[MISSING] * 10],
        routes=[retrieval_route()] * 2,
        route_gates=[route_gate, asyncio.Event()],
        scenes=[scene_reply(TRUST_SCENE), scene_reply(BRIEF_PPO)],
        scripts=[scene_script(CHECK_SCENE), scene_script(TRUST_SCENE), scene_script(BRIEF_PPO)],
        replies=[
            WRONG_PREDICTION,
            SURE_DELTAS,
            *(voiced(label) for _, label in answers),
        ],
        fires=True,
        clock=clock,
        pump_pace=unpumped,
    )
    s = p.s
    s.loop._lesson.used.update(("clip", "trust"))
    await trust_turn(p)
    await p.turn(6)
    await p.turn(7)
    await s.lines.until("answer.scored idea=clip kind=sure status=wrong")
    adopted_early = s.loop._retrieval is not None
    route_gate.set()
    await s.lines.until("turn.spoken turn_id=turn-10")
    await answer(p, 0)
    await answer(p, 1)
    clock.now = 100.0
    for k in range(2, 7):
        await answer(p, k)
    clock.now = 400.0
    await answer(p, 7)
    await p.close()

    assert not adopted_early
    assert s.loop._record.ideas["trust"].confident_errors == 1
    assert picked(s) == [
        "retrieval.picked ended=1 idea=none kind=none",
        "retrieval.picked ended=2 idea=none kind=none",
        "retrieval.picked ended=3 idea=clip kind=recall",
    ]


async def test_the_last_scene_runs_its_boundary(lead: MakeLead, tmp_path: Path) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        ("no idea", "not_yet"),
        ("it grows by one", "answered_right"),
        RECALLED,
        (LATER_WORDS, "other"),
        scores=[*CLIP_TRUST_SCORES, MISSING, *[MISSING] * 3, *[COVERED] * 3],
        spent=("clip", "trust", "ppo"),
    )
    s = p.s
    await answer(p, 0)
    await answer(p, 1)
    clock.now = 100.0
    for k in range(2, 6):
        await answer(p, k)
    clock.now = 400.0
    await answer(p, 6)
    ending = (s.loop._lesson.done(), s.loop._splitting(), list(s.speaker.utterances[-1]))
    await answer(p, 7)
    answered = (s.voice()[-1], list(s.speaker.utterances[-1]), s.loop._splitting())
    await answer(p, 8)
    await p.close()

    assert picked(s)[-1] == "retrieval.picked ended=3 idea=clip kind=recall"
    assert ending == (True, True, [*NUDGE, teach_text("ppo", 3), *clauses(CLIP_ASIDE)])
    assert answered[0].system == LIVE_PROMPT
    assert f"Pending question (recall): {CLIP_RECALL.text}" in answered[0].user_text
    assert answered[1:] == (NUDGE, False)
    assert LESSON_DONE in s.voice()[-1].system


async def test_a_barge_in_after_a_right_answer_plays_on(lead: MakeLead, tmp_path: Path) -> None:
    for label, words in (("go_on", "go on"), ("answered_wrong", "it shrinks")):
        p, _ = await retrieving(
            lead,
            tmp_path / label,
            ("it grows", "answered_right"),
            [SpeechStarted()],
            (words, label),
            scores=[COVERED] * 3,
            speaker_for=lambda log: HeldOnSpeaker(log, NUDGE[-1]),
        )
        s = p.s
        speaker = typing.cast(HeldOnSpeaker, s.speaker)
        await pull_past(s.source, p.gates[8])
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
        await pull_past(s.source, p.gates[9])
        cut = s.loop._lesson.position()
        speaker.release.set()
        await turn_after(s.source, p.gates[10], "turn-12")
        await p.close()

        played = s.speaker.utterances[-1]
        assert cut == Cursor(scene=1, step=2)
        assert "Pending question: none." in s.voice()[-1].user_text.splitlines()
        assert played[-3:] == [
            teach_text("clip", 3),
            teach_text("clip", 4),
            ask_text("clip", 5),
        ]
        assert ask_text("clip", 3) not in played


RETURNED = ("it reweights each sample", "answered_right")


async def catching_up(
    lead: MakeLead,
    state_dir: Path,
    *answers: tuple[str, str] | list[InputEvent],
    probed: Sequence[list[TurnChunk]] = CLIP_WRONG,
    scores: Sequence[list[TurnChunk]] = (),
    clip: Scene = SCENE_ONE,
    scripted: Sequence[Scene] = (),
    heard: Callable[[str], list[InputEvent]] = told,
    pump_pace: Callable[[float], Awaitable[None]] = unpumped,
    **update: object,
) -> Probing:
    p = await committing(
        lead,
        state_dir,
        told(SECOND_ANSWER),
        *(each if isinstance(each, list) else heard(each[0]) for each in answers),
        scores=[*probed, COVERED, *scores],
        routes=[route_reply(scene=clip)] * 2,
        route_gates=[None, asyncio.Event()],
        scripts=[scene_script(clip), *map(scene_script, scripted)],
        replies=[
            PREDICTION_DELTAS,
            *(voiced(each[1]) for each in answers if isinstance(each, tuple)),
        ],
        fires=True,
        pump_pace=pump_pace,
        **update,
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    await trust_turn(p)
    await s.lines.until("commit.adopted")
    await s.lines.until("scene.built scene_id=ratio-catch-up")
    await p.turn(6)
    return p


SCENE_ONE_OPENED = [teach_text("clip", n) for n in range(1, 5)] + [ask_text("clip", 5)]


async def test_scene_one_plays_before_a_held_catch_up(lead: MakeLead, tmp_path: Path) -> None:
    p = await catching_up(lead, tmp_path, RETURNED, scores=[COVERED] * 3)
    s = p.s
    await s.lines.until("turn.spoken turn_id=turn-9")
    opening = list(s.speaker.utterances[-1])
    cues = [cue["tag"] for cue in scene_cues(s.log)]
    early = s.lines.starting("catch_up.played")
    await scripted_scene(s, "ratio-catch-up")
    await turn_after(s.source, p.gates[7], "turn-10")
    await p.close()

    assert s.loop._report.held == ["ratio"]
    assert opening == SCENE_ONE_OPENED
    assert cues == [scene_cue(1, "clip")]
    assert early == []
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("clip", 5), *caught_up("ratio")]
    assert s.lines.starting("catch_up.played") == [
        "catch_up.played idea=ratio built=True scripted=True why=held"
    ]
    assert [cue["tag"] for cue in scene_cues(s.log)][1] == scene_cue(2, "ratio-catch-up")
    assert s.loop._lesson.used == {"ratio"}


async def held_return(lead: MakeLead, state_dir: Path, *probed: str) -> Lead:
    p = await catching_up(lead, state_dir, RETURNED, scores=[COVERED] * 3)
    s = p.s
    await s.lines.until("turn.spoken turn_id=turn-9")
    s.loop._put_on["ratio:explain"].extend(probed)
    await scripted_scene(s, "ratio-catch-up")
    await turn_after(s.source, p.gates[7], "turn-10")
    await p.close()
    return s


def pending_asides(s: Lead) -> list[str]:
    return [
        line.removeprefix("Pending question: ")
        for prompt in asked_kind(s, "aside")
        for line in prompt.user_text.splitlines()
        if line.startswith("Pending question: ")
    ]


async def test_a_return_aside_after_a_probed_explain_puts_a_recall_question(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await held_return(lead, tmp_path)

    recall = VIEW.idea("ratio").recall
    assert s.lines.starting("question.asked turn_id=turn-5") == [
        "question.asked turn_id=turn-5 kind=probe key=ratio:explain"
    ]
    assert pending_asides(s) == [recall[0].text]
    returned = [*caught_up("ratio", returned=False), *clauses(recall[0].text)]
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("clip", 5), *returned]
    assert "question.asked turn_id=turn-10 kind=return key=ratio:return" in s.lines.lines
    assert s.loop._retrieval.unused("ratio") == recall[1]


async def test_a_return_aside_skips_a_recall_that_puts_the_probe_again(
    lead: MakeLead, tmp_path: Path
) -> None:
    recall = VIEW.idea("ratio").recall
    s = await held_return(lead, tmp_path, f"Think of Rover again. {recall[0].text}")

    assert pending_asides(s) == [recall[1].text]
    assert s.speaker.utterances[-1][-len(clauses(recall[1].text)) :] == clauses(recall[1].text)
    assert s.loop._retrieval.unused("ratio") is None


async def test_a_return_aside_with_no_fresh_recall_keeps_the_explain_question(
    lead: MakeLead, tmp_path: Path
) -> None:
    recall = VIEW.idea("ratio").recall
    s = await held_return(lead, tmp_path, *(question.text for question in recall))

    explain = VIEW.idea("ratio").explain.text
    assert pending_asides(s) == [explain]
    returned = [*caught_up("ratio", returned=False), *clauses(explain)]
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("clip", 5), *returned]
    assert s.loop._retrieval.unused("ratio") == recall[0]


async def test_a_catch_up_return_question_never_holds_scene_one(
    lead: MakeLead, tmp_path: Path
) -> None:
    route, clip = asyncio.Event(), asyncio.Event()
    p = await committing(
        lead,
        tmp_path,
        told(SECOND_ANSWER),
        scores=[*CLIP_WRONG, *[COVERED] * 3, COVERED],
        routes=[route_reply()] * 2,
        route_gates=[route, asyncio.Event()],
        scripts=[scene_script(SCENE_ONE)],
        replies=[PREDICTION_DELTAS],
        build_holds={"clip": clip},
        fires=True,
    )
    s = p.s
    await trust_turn(p)
    await p.turn(6)
    await s.lines.until("lead.phase from=predicting to=waiting")
    route.set()
    await s.lines.until("lead.phase from=waiting to=teaching")
    clip.set()
    await s.lines.until("turn.spoken turn_id=turn-9")
    await p.close()

    assert s.loop._report.held == ["ratio"]
    assert [cue["tag"] for cue in sent(s.log, "lesson.cue")][:1] == [scene_cue(1, "clip")]
    assert s.lines.starting("catch_up.played") == []
    assert not [line for line in s.lines.starting("question.asked") if "kind=return" in line]
    assert s.speaker.utterances[-1][-len(SCENE_ONE_OPENED) :] == SCENE_ONE_OPENED


def scored_with(marks: int = 1, **fields: object) -> list[TurnChunk]:
    text = json.dumps({"marks": ["missing"] * marks, **fields})
    return [TurnChunk(kind="tool_call", text=text, tool_call_id="call-score", tool_name=SCORE_TOOL)]


MISCONCEIVED = scored_with(misconception=0)
PRIOR_ADVANTAGE = scored_with(prior={"idea": "advantage", "misconception": 0})
PARTIAL = score_call("covered", "missing")
CHECKED = [*[COVERED] * 3, *[COVERED] * 3]
TRUST_SOLID = [COVERED, *[COVERED] * 3, *[COVERED] * 3]
WRONG_TWICE = [("it shrinks", "answered_wrong"), ("it still shrinks", "answered_wrong")]
CHECK_MISCONCEIVED = [*WRONG_TWICE, ("it grows", "answered_right")]
MISCONCEIVED_SCORES = [*[MISCONCEIVED] * 3, *[MISSING] * 3, *[COVERED] * 3]
RETURN_ANSWER = ("it keeps each step close", "answered_right")
PPO_ANSWERS = [("no idea", "not_yet"), ("it grows by one", "answered_right")]


def explained_twice(scene: Scene) -> Scene:
    steps = [
        step.model_copy(update={"expects": ["it grows", "it keeps growing"]})
        if step.kind == "explain_back"
        else step
        for step in scene.steps
    ]
    return scene.model_copy(update={"steps": steps})


def explained_partly(idea: str) -> str:
    return f"answer.scored idea={idea} kind=explain_back status=partial agreed=True runs=3 "


# the probe these lessons open with puts these ideas' explain questions
PROBED = ("policy", "advantage", "clip", "ratio", "baseline")


def returned_on(idea: str) -> MapQuestion:
    return VIEW.idea(idea).recall[0] if idea in PROBED else VIEW.idea(idea).explain


def caught_up(idea: str, *, steps: bool = False, returned: bool = True) -> list[str]:
    chunks = [teach_text(f"{idea}{CATCH_UP_SUFFIX}", n) for n in (1, 2, 3)]
    spoken = [text for chunk in ([CAUGHT_UP] if steps else chunks) for text in clauses(chunk)]
    if not returned:
        return spoken
    return [*spoken, *clauses(returned_on(idea).text)]


async def scripted_scene(s: Lead, scene_id: str) -> None:
    async def seen() -> None:
        while scene_id not in s.loop._lesson.scripts:
            await s.loop._script_waits.wait()

    await asyncio.wait_for(seen(), HANG_GUARD_S)


async def test_a_built_catch_up_plays_its_picture(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await retrieving(lead, tmp_path, *CLIP_ANSWERS, spent=())
    s = p.s
    await answer(p, 0)
    await s.lines.until("scene.built scene_id=clip-catch-up")
    start, waited = len(s.log), len(s.lines.starting("lead.wait"))
    await answer(p, 1)
    await p.close()

    assert [state for state in sent(s.log[start:], "lesson.state") if state["wait"]] == []
    assert len(s.lines.starting("lead.wait")) == waited
    tags = [cue["tag"] for cue in sent(s.log, "lesson.cue")]
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("clip", 5), *caught_up("clip")]
    assert "clip-catch-up" in pushed(s.log)
    assert scene_cue(2, "clip-catch-up") in tags
    assert [scene.id for scene in s.loop._lesson.plan.scenes][:2] == ["clip", "clip-catch-up"]
    assert not [line for line in s.lines.starting("speech.held") if "catch-up" in line]
    assert s.lines.starting("catch_up.played") == [
        "catch_up.played idea=clip built=True scripted=True why=hold_back"
    ]
    assert s.loop._lesson.used == {"clip"}


async def misconceived(
    lead: MakeLead, state_dir: Path, *later: tuple[str, str], **update: object
) -> tuple[Probing, list[list[str]]]:
    p, _ = await retrieving(
        lead,
        state_dir,
        *CHECK_MISCONCEIVED,
        CLIP_ANSWERS[1],
        *later,
        spent=(),
        **update,
    )
    s = p.s
    mid = []
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    await answer(p, 1)
    await s.lines.until("catch_up.fired idea=clip why=misconception hold=False")
    mid.append(list(s.speaker.utterances[-1]))
    await answer(p, 2)
    await s.lines.until("answer.scored idea=clip kind=check", 3)
    mid.append(list(s.speaker.utterances[-1]))
    return p, mid


async def test_a_reask_still_wrong_plays_at_the_scene_end(lead: MakeLead, tmp_path: Path) -> None:
    p, mid = await misconceived(lead, tmp_path, scores=MISCONCEIVED_SCORES)
    s = p.s
    due = list(s.loop._catch_ups_due)
    await answer(p, 3)
    await p.close()

    assert due == [Due("clip", False, "misconception")]
    opened = teach_text(f"clip{CATCH_UP_SUFFIX}", 1)
    assert not [text for utterance in mid for text in utterance if text == opened]
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("clip", 5), *caught_up("clip")]
    assert s.lines.starting("catch_up.played") == [
        "catch_up.played idea=clip built=True scripted=True why=misconception"
    ]


async def test_a_missing_prerequisite_plays_its_catch_up(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await retrieving(
        lead,
        tmp_path,
        WRONG_TWICE[0],
        CLIP_ANSWERS[0],
        CLIP_ANSWERS[1],
        scores=[*[PRIOR_ADVANTAGE] * 2, MISSING, *[COVERED] * 3],
        spent=(),
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("catch_up.fired idea=advantage why=prerequisite hold=False")
    await answer(p, 1)
    await s.lines.until("answer.scored idea=clip kind=check", 2)
    await scripted_scene(s, "advantage-catch-up")
    await answer(p, 2)
    await p.close()

    # the probe found advantage solid, yet a recall question it never put still returns to it
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("clip", 5), *caught_up("advantage")]
    assert [line for line in s.lines.starting("question.asked") if "kind=return" in line] == [
        "question.asked turn_id=turn-13 kind=return key=advantage:return"
    ]
    (played,) = s.lines.starting("catch_up.played")
    assert played.startswith("catch_up.played idea=advantage ")
    assert played.endswith(" scripted=True why=prerequisite")


async def test_a_weak_threshold_plays_and_goes_first(lead: MakeLead, tmp_path: Path) -> None:
    clock = SetClock()
    p = await catching_up(
        lead,
        tmp_path,
        ("it grows by one notch", "answered_right"),
        RETURNED,
        scores=[*[PARTIAL] * 3, *[COVERED] * 3],
        clock=clock,
        clip=explained_twice(SCENE_ONE),
    )
    s = p.s
    await s.lines.until("turn.spoken turn_id=turn-9")
    await scripted_scene(s, "ratio-catch-up")
    await turn_after(s.source, p.gates[7], "turn-10")
    boundary = list(s.speaker.utterances[-1])
    await s.lines.until("answer.scored idea=clip kind=explain_back")
    await scripted_scene(s, "clip-catch-up")
    front = list(s.loop._retrieval._front)
    clock.now = 200.0
    await turn_after(s.source, p.gates[8], "turn-11")
    await p.close()

    assert boundary == [*NUDGE, teach_text("clip", 5), *caught_up("ratio")]
    assert len(s.lines.starting(explained_partly("clip"))) == 1
    assert front == ["clip"]
    # the probe left clip weak, so scene one's end held it back before the score landed
    assert s.lines.starting("catch_up.fired idea=clip") == [
        "catch_up.fired idea=clip why=hold_back hold=True"
    ]
    assert s.speaker.utterances[-1] == [*NUDGE, *caught_up("clip")]
    assert s.lines.starting("catch_up.played idea=clip") == [
        "catch_up.played idea=clip built=True scripted=True why=hold_back"
    ]
    assert s.lines.starting("catch_up.late") == []


async def test_a_verdict_landing_during_retrieval_plays_first(
    lead: MakeLead, tmp_path: Path
) -> None:
    gate = asyncio.Event()
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        RECALLED,
        RETURN_ANSWER,
        scores=[*CHECKED, COVERED, *[COVERED] * 3, *[PARTIAL] * 3, *[COVERED] * 3],
        score_gates=[*[None] * 10, gate, gate, gate],
        spent=(),
        trust=explained_twice(TRUST_SCENE),
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    for k in range(1, 4):
        await answer(p, k)
    await s.lines.until("answer.scored idea=trust kind=check")
    clock.now = 400.0
    await answer(p, 4)
    boundary = list(s.speaker.utterances[-1])
    gate.set()
    await s.lines.until("answer.scored idea=trust kind=explain_back")
    await scripted_scene(s, "trust-catch-up")
    await answer(p, 5)
    caught = list(s.speaker.utterances[-1])
    await answer(p, 6)
    await p.close()

    assert boundary == [*NUDGE, teach_text("trust", 3), *clauses(CLIP_ASIDE)]
    assert len(s.lines.starting(explained_partly("trust"))) == 1
    assert caught == [*NUDGE, *caught_up("trust")]
    assert s.speaker.utterances[-1] == [*NUDGE, ask_text("ppo", 1)]
    assert s.lines.starting("catch_up.played") == [
        "catch_up.played idea=trust built=True scripted=True why=hold_back"
    ]
    assert s.lines.starting("catch_up.late") == []


async def test_a_verdict_after_the_boundary_slips_a_boundary(
    lead: MakeLead, tmp_path: Path
) -> None:
    gate = asyncio.Event()
    p, _ = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        scores=[*[COVERED] * 3, *[PARTIAL] * 3, *TRUST_SOLID],
        score_gates=[*[None] * 3, gate, gate, gate],
        spent=(),
        clip=explained_twice(CHECK_SCENE),
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    await answer(p, 1)
    opened = list(s.speaker.utterances[-1])
    gate.set()
    await s.lines.until("catch_up.late")
    await scripted_scene(s, "clip-catch-up")
    for k in range(2, 5):
        await answer(p, k)
    await p.close()

    assert opened == [*NUDGE, teach_text("clip", 5), ask_text("trust", 1)]
    assert len(s.lines.starting(explained_partly("clip"))) == 1
    assert s.lines.starting("catch_up.late") == ["catch_up.late idea=clip why=threshold"]
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("trust", 3), *caught_up("clip")]
    assert [scene.id for scene in s.loop._lesson.plan.scenes][:3] == [
        "clip",
        "trust",
        "clip-catch-up",
    ]


async def test_a_late_weak_prerequisite_plays_at_the_following_boundary(
    lead: MakeLead, tmp_path: Path
) -> None:
    gate = asyncio.Event()
    p, _ = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        *PPO_ANSWERS,
        scores=[
            *CHECKED,
            COVERED,
            *[COVERED] * 3,
            *[PARTIAL] * 3,
            COVERED_BOTH,
            *[COVERED] * 3,
        ],
        score_gates=[*[None] * 10, gate, gate, gate],
        spent=(),
        trust=explained_twice(TRUST_SCENE),
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    for k in range(1, 4):
        await answer(p, k)
    await s.lines.until("answer.scored idea=trust kind=check")
    await answer(p, 4)
    opened = list(s.speaker.utterances[-1])
    gate.set()
    await s.lines.until("catch_up.late")
    await scripted_scene(s, "trust-catch-up")
    await answer(p, 5)
    await answer(p, 6)
    await p.close()

    assert opened == [*NUDGE, teach_text("trust", 3), ask_text("ppo", 1)]
    assert len(s.lines.starting(explained_partly("trust"))) == 1
    assert s.lines.starting("catch_up.late") == ["catch_up.late idea=trust why=hold_back"]
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("ppo", 3), *caught_up("trust")]


async def test_hold_back_before_the_next_scene(lead: MakeLead, tmp_path: Path) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        RECALLED,
        RETURN_ANSWER,
        scores=[
            *CHECKED,
            COVERED,
            *[MISSING] * 3,
            *[MISSING] * 3,
            *[COVERED] * 3,
            COVERED,
            MISSING,
            MISSING,
        ],
        spent=(),
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    for k in range(1, 4):
        await answer(p, k)
    await s.lines.until("answer.scored idea=trust kind=check")
    status = s.loop._record.ideas["trust"].status
    clock.now = 400.0
    await answer(p, 4)
    boundary = list(s.speaker.utterances[-1])
    await scripted_scene(s, "trust-catch-up")
    await answer(p, 5)
    caught = list(s.speaker.utterances[-1])
    await answer(p, 6)
    await s.lines.until("record.missing idea=trust")
    await p.close()

    assert status == "partial"
    assert boundary == [*NUDGE, teach_text("trust", 3), *clauses(CLIP_ASIDE)]
    assert caught == [*NUDGE, *caught_up("trust")]
    assert s.speaker.utterances[-1] == [*NUDGE, ask_text("ppo", 1)]
    retested = "answer.scored idea=trust kind=return status=partial agreed=False runs=3 "
    assert len(s.lines.starting(retested)) == 1
    assert s.loop._record.ideas["trust"].missing
    assert not s.loop._record.ideas["clip"].missing


async def test_one_catch_up_per_idea(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await misconceived(
        lead,
        tmp_path,
        WRONG_TWICE[0],
        (WRONG_TWICE[1][0], ["answered_wrong\n", "It is held between 0.8 and 1.2. What grows?"]),
        ("it flattens the objective", "answered_right"),
        *TRUST_ANSWERS,
        scores=[
            *MISCONCEIVED_SCORES,
            *[COVERED] * 3,
            *[MISCONCEIVED] * 3,
            *[MISSING] * 3,
            COVERED,
            *TRUST_SOLID,
        ],
    )
    s = p.s
    await answer(p, 3)
    await answer(p, 4)
    await s.lines.until("answer.scored idea=clip kind=return")
    await answer(p, 5)
    await s.lines.until("answer.scored idea=clip kind=return", 2)
    due = list(s.loop._catch_ups_due)
    await answer(p, 6)
    for k in range(7, 10):
        await answer(p, k)
    await p.close()

    assert due == []
    assert s.lines.starting("catch_up.fired idea=clip") == [
        "catch_up.fired idea=clip why=misconception hold=False"
    ]
    assert len(s.lines.starting("catch_up.played")) == 1
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("trust", 3), ask_text("ppo", 1)]


async def test_an_unscripted_catch_up_waits_a_boundary(lead: MakeLead, tmp_path: Path) -> None:
    gate = asyncio.Event()
    p, _ = await retrieving(
        lead,
        tmp_path,
        WRONG_TWICE[0],
        CLIP_ANSWERS[0],
        CLIP_ANSWERS[1],
        *TRUST_ANSWERS,
        scores=[*[PRIOR_ADVANTAGE] * 2, MISSING, *[COVERED] * 3, *[COVERED] * 3, *TRUST_SOLID],
        spent=(),
        catch_up_gates={"advantage-catch-up": gate},
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("catch_up.fired idea=advantage why=prerequisite hold=False")
    await answer(p, 1)
    await s.lines.until("answer.scored idea=clip kind=check", 2)
    await answer(p, 2)
    opened = list(s.speaker.utterances[-1])
    due = list(s.loop._catch_ups_due)
    gate.set()
    await scripted_scene(s, "advantage-catch-up")
    for k in range(3, 6):
        await answer(p, k)
    await p.close()

    assert opened == [*NUDGE, teach_text("clip", 5), ask_text("trust", 1)]
    assert due == [Due("advantage", False, "prerequisite")]
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("trust", 3), *caught_up("advantage")]
    (played,) = s.lines.starting("catch_up.played")
    assert played.endswith(" scripted=True why=prerequisite")


class HeldCatchUp(typing.NamedTuple):
    p: Probing
    caught: list[str]
    played: list[str]
    start: int
    held: list[tuple[str, object]]
    taught: list[TurnPrompt]


async def unscripted_catch_up(lead: MakeLead, tmp_path: Path, **update: object) -> HeldCatchUp:
    gate, build = asyncio.Event(), asyncio.Event()
    p, _ = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        RETURN_ANSWER,
        scores=[
            *CHECKED,
            COVERED,
            *[MISSING] * 3,
            *[COVERED] * 3,
            *[COVERED] * 3,
        ],
        spent=(),
        catch_up_gates={"trust-catch-up": gate},
        build_holds={"trust-catch-up": build},
        **update,
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    for k in range(1, 4):
        await answer(p, k)
    await s.lines.until("answer.scored idea=trust kind=check")
    start, waited = len(s.log), len(s.lines.starting("lead.wait_line kind=build"))
    await pull_past(s.source, p.gates[12])
    turn = turn_task("turn-15")
    await s.lines.until("lead.wait_line kind=build", waited + 1)
    held = list(s.log)
    taught = [prompt for prompt in s.reasoning.voiced if prompt.system == CATCH_UP_PROMPT]
    build.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    caught = list(s.speaker.utterances[-1])
    played = s.lines.starting("catch_up.played")
    gate.set()
    await answer(p, 5)
    await p.close()
    return HeldCatchUp(p, caught, played, start, held, taught)


async def test_an_unbuilt_catch_up_holds_its_cue_and_its_teaching_for_the_build(
    lead: MakeLead, tmp_path: Path
) -> None:
    held = await unscripted_catch_up(lead, tmp_path)
    s = held.p.s

    first = clauses(CAUGHT_UP)[0]
    assert [cue for cue in scene_cues(held.held) if cue_scene(cue) == "trust-catch-up"] == []
    assert held.taught == []
    assert ("speak", first) not in held.held
    (cue,) = [cue for cue in scene_cues(s.log) if cue_scene(cue) == "trust-catch-up"]
    (scene,) = [
        each for each in sent(s.log, "lesson.scene") if each["scene_id"] == "trust-catch-up"
    ]
    (opened,) = [chunk for chunk in s.speaker.chunks if chunk.text == first]
    cued = s.log.index(("send_json", cue))
    assert len(held.held) < s.log.index(("send_json", scene)) < cued
    assert (cue["chunk_id"], cue["audio_ms"]) == (opened.id, 0)
    waits = [state["wait"] for state in sent(s.log[held.start : cued], "lesson.state")]
    assert "picture" in waits
    assert held.caught[2:4] == [teach_text("trust", 3), WAITED]
    (line,) = [line for line in s.lines.starting("speech.held") if "trust-catch-up" in line]
    assert line.endswith(" outcome=built")
    titles = {idea.id: idea.title for idea in VIEW.ideas}
    wait = [prompt for prompt in s.reasoning.voiced if prompt.system == WAIT_PROMPT][-1]
    lines = wait.user_text.splitlines()
    assert f"The idea the lesson comes to next: {titles['trust']}" in lines
    assert f"- {titles['trust']}" not in lines


async def test_an_unscripted_catch_up_is_taught_by_a_call(lead: MakeLead, tmp_path: Path) -> None:
    held = await unscripted_catch_up(lead, tmp_path)
    s, caught = held.p.s, held.caught

    teach = [step.teach for step in catch_up_scene(VIEW, "trust").steps]
    (call,) = [prompt for prompt in s.reasoning.voiced if prompt.system == CATCH_UP_PROMPT]
    lines = call.user_text.splitlines()
    assert len(teach) == 3
    assert lines[-4:] == [
        "The catch-up's steps, in order:",
        *(f"{n}. {t}" for n, t in enumerate(teach, 1)),
    ]
    assert f"The running example: {VIEW.example}" in lines
    heard = [f"- {text}" for text in s.loop._transcript.learner_lines() if text not in LEADS]
    start = lines.index("What the learner has said, oldest first:")
    listed = lines[start + 1 : lines.index("The catch-up's steps, in order:")]
    at = heard.index(listed[-1]) + 1
    assert listed == heard[max(at - SCRIPT_ANSWERS, 0) : at] and len(listed) == SCRIPT_ANSWERS
    said = [text for utterance in s.speaker.utterances for text in utterance]
    assert not [text for text in said if any(text in clauses(step) for step in teach)]
    assert caught[4 : 4 + len(clauses(CAUGHT_UP))] == clauses(CAUGHT_UP)
    question = f"Pending question: {return_aside(VIEW, 'trust').question.text}"
    assert [p for p in asked_kind(s, "aside") if question in p.user_text.splitlines()] != []


async def test_an_unscripted_hold_true_catch_up_plays_from_its_steps(
    lead: MakeLead, tmp_path: Path
) -> None:
    held = await unscripted_catch_up(lead, tmp_path)
    s = held.p.s

    caught = [*NUDGE, teach_text("trust", 3), WAITED, *caught_up("trust", steps=True)]
    assert held.caught == caught
    assert held.played == ["catch_up.played idea=trust built=False scripted=False why=hold_back"]
    assert scene_cue(3, "trust-catch-up") in [cue["tag"] for cue in sent(s.log, "lesson.cue")]
    assert s.speaker.utterances[-1] == [*NUDGE, ask_text("ppo", 1)]


async def trust_answered_right(lead: MakeLead, state_dir: Path, question: MapQuestion) -> Lead:
    p, _ = await retrieving(
        lead,
        state_dir,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        scores=[*CHECKED, COVERED, *[MISSING] * 3, *[COVERED] * 3],
        spent=(),
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    for k in (1, 2):
        await answer(p, k)
    s.loop._asks[("trust", 2)].question = question
    await answer(p, 3)
    await s.lines.until("answer.scored idea=trust kind=check")
    await answer(p, 4)
    await p.close()
    return s


async def test_a_map_question_without_a_question_mark_is_done_once_put(
    lead: MakeLead, tmp_path: Path
) -> None:
    explain = VIEW.idea("trust").explain
    reworded = "So why would it be risky to trust one batch of samples for a big policy change"
    s = await trust_answered_right(
        lead, tmp_path, MapQuestion(text=reworded, expects=explain.expects)
    )

    assert reworded in s.loop._done_questions
    assert [line for line in s.lines.starting("question.asked") if "kind=return" in line] == []
    assert asked_kind(s, "aside") == []


async def test_an_unprobed_idea_aside_still_plans_its_explain_question(
    lead: MakeLead, tmp_path: Path
) -> None:
    held = await unscripted_catch_up(lead, tmp_path)
    s = held.p.s

    trust = VIEW.idea("trust")
    assert [key for key in s.loop._put_on if key.startswith("trust:") and key != "trust:return"]
    assert "trust:explain" not in s.loop._put_on
    assert pending_asides(s)[0] == trust.explain.text
    assert held.caught[-len(clauses(trust.explain.text)) :] == clauses(trust.explain.text)
    assert s.loop._retrieval.unused("trust") == trust.recall[0]


async def test_a_return_aside_on_a_question_answered_right_is_not_put(
    lead: MakeLead, tmp_path: Path
) -> None:
    explain = VIEW.idea("trust").explain
    s = await trust_answered_right(lead, tmp_path, explain)

    assert explain.text in s.loop._done_questions
    (played,) = s.lines.starting("catch_up.played idea=trust")
    assert played.endswith(" why=hold_back")
    assert [line for line in s.lines.starting("question.asked") if "kind=return" in line] == []
    assert asked_kind(s, "aside") == []
    assert not [text for text in s.speaker.utterances[-1] if text in clauses(explain.text)]


# lesson a turn-22: a voiced catch-up that put three questions and answered the last itself
STACKED_CATCH_UP = [
    "Let us come at Maya from a different side and think about where she stands. ",
    (
        "She walks in as one person among many others like her, and that crowd matters because "
        "the condition does not spread itself evenly. "
    ),
    (
        "What does belonging to that wider group tell you about how likely she is to have it at "
        "the start, before we know more. "
    ),
    "Many people want to treat being ill and being well as two sides of a coin. ",
    "Why would that split miss what we already heard about how this spreads in her group. ",
    "Think of a room full of a hundred people just like Maya. ",
    (
        "From what you were told about how common it is around her, how many in that room would "
        "you expect to carry it. "
    ),
    "It would be one in one hundred, and it stays small because so few around her carry it.",
]
STACKED_ASKS = (2, 4, 6)


async def test_a_catch_up_that_asks_and_answers_its_own_questions_has_them_cut(
    lead: MakeLead, tmp_path: Path
) -> None:
    held = await unscripted_catch_up(
        lead, tmp_path, voiced={CATCH_UP_PROMPT: [spoken_chunks(STACKED_CATCH_UP)]}
    )
    s = held.p.s

    kept = [
        clause
        for n, sentence in enumerate(STACKED_CATCH_UP)
        if n not in STACKED_ASKS
        for clause in clauses(sentence.strip())
    ]
    returned = clauses(VIEW.idea("trust").explain.text)
    assert held.caught == [*NUDGE, teach_text("trust", 3), WAITED, *kept, *returned]
    assert s.lines.starting("said.cut turn_id=turn-15") == [
        "said.cut turn_id=turn-15 kind=question"
    ] * len(STACKED_ASKS)
    assert len([p for p in s.reasoning.voiced if p.system == CATCH_UP_PROMPT]) == 1
    assert s.lines.starting("question.asked turn_id=turn-15") == [
        "question.asked turn_id=turn-15 kind=return key=trust:return"
    ]
    explain = VIEW.idea("trust").explain.text
    assert [card["text"] for card in shown_cards(s)].count(explain) == 1


BUILT_ROUTE = [
    RouteEntry(idea="clip", depth="full"),
    RouteEntry(idea="trust", depth="brief"),
    RouteEntry(idea="baseline", depth="brief"),
    *(
        RouteEntry(idea=idea, depth="skip")
        for idea in ("ppo", "ratio", "policy", "returns", "advantage")
    ),
]
CLIP_RETURN = ("it grows by one notch", "answered_right")
BASELINE_ANSWERS = [("no idea", "not_yet"), ("it grows by one", "answered_right")]


async def built_lesson(
    lead: MakeLead, state_dir: Path, *answers: tuple[str, str], **update: object
) -> Probing:
    p, _ = await retrieving(
        lead,
        state_dir,
        *answers,
        route=BUILT_ROUTE,
        following=(BASELINE_SCENE,),
        scripted=(BASELINE_SCENE,),
        spent=(),
        **update,
    )
    return p


async def built_and_scripted(s: Lead, scene_id: str) -> None:
    await s.lines.until(f"scene.built scene_id={scene_id}")
    await scripted_scene(s, scene_id)


async def test_a_built_catch_up_plays_once_its_idea_is_taught(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await built_lesson(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        scores=[*CHECKED, COVERED, *[MISSING] * 3],
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    for k in range(1, 4):
        await answer(p, k)
    await s.lines.until("answer.scored idea=trust kind=check")
    await built_and_scripted(s, "trust-catch-up")
    await answer(p, 4)
    await p.close()

    fired = "catch_up.fired idea=trust why=built hold=False"
    played = "catch_up.played idea=trust built=True scripted=True why=built"
    assert s.lines.starting("catch_up.fired") == [fired]
    assert s.lines.starting("catch_up.played") == [played]
    assert s.lines.lines.index(fired) < s.lines.lines.index(played)
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("trust", 3), *caught_up("trust")]
    assert [scene.id for scene in s.loop._lesson.plan.scenes][:3] == [
        "clip",
        "trust",
        "trust-catch-up",
    ]
    assert "trust" in s.loop._lesson.used


async def test_a_built_catch_up_waits_for_its_own_scene(lead: MakeLead, tmp_path: Path) -> None:
    p = await built_lesson(lead, tmp_path, *CLIP_ANSWERS, scores=CHECKED)
    s = p.s
    # the probe stops before it reaches trust, so its catch-up is queued as a weak answer would
    s.loop._catch_up("trust")
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    await built_and_scripted(s, "trust-catch-up")
    await answer(p, 1)
    await p.close()

    assert s.lines.starting("catch_up.fired") == []
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("clip", 5), ask_text("trust", 1)]
    assert "trust-catch-up" in queued(s)


RECALLED_PARTLY = ("between zero and one", "answered_partly")


async def due_then_built(
    lead: MakeLead, state_dir: Path, trust: list[list[TurnChunk]], baseline: list[TurnChunk]
) -> tuple[Probing, list[str], list[str]]:
    p, clock = await retrieving(
        lead,
        state_dir,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        RECALLED_PARTLY,
        RECALLED,
        CLIP_RETURN,
        *BASELINE_ANSWERS,
        scores=[
            *CHECKED,
            COVERED,
            *trust,
            *[MISSING] * 6,
            *[COVERED] * 3,
            baseline,
        ],
        route=BUILT_ROUTE,
        following=(BASELINE_SCENE,),
        scripted=(BASELINE_SCENE,),
        spent=(),
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    for k in range(1, 4):
        await answer(p, k)
    await s.lines.until("answer.scored idea=trust kind=check")
    await built_and_scripted(s, "trust-catch-up")
    clock.now = 400.0
    await answer(p, 4)
    await answer(p, 5)
    await s.lines.until("answer.scored idea=clip kind=recall")
    await built_and_scripted(s, "clip-catch-up")
    await answer(p, 6)
    boundary = list(s.speaker.utterances[-1])
    early = s.lines.starting("catch_up.fired idea=trust")
    await answer(p, 7)
    await answer(p, 8)
    await s.lines.until("answer.scored idea=baseline kind=predict")
    return p, boundary, early


async def test_a_due_catch_up_plays_before_a_built_one(lead: MakeLead, tmp_path: Path) -> None:
    p, boundary, early = await due_then_built(lead, tmp_path, [MISSING] * 6, COVERED)
    s = p.s
    await answer(p, 9)
    await p.close()

    assert picked(s)[-2:] == [
        "retrieval.picked ended=2 idea=clip kind=recall",
        "retrieval.picked ended=3 idea=none kind=none",
    ]
    assert s.lines.starting("catch_up.fired idea=clip") == [
        "catch_up.fired idea=clip why=hold_back hold=True"
    ]
    assert s.lines.starting("catch_up.late") == []
    # the recall aside spent clip's first recall question
    returned = clauses(VIEW.idea("clip").recall[1].text)
    assert boundary == [*NUDGE, *caught_up("clip", returned=False), *returned]
    assert early == []
    assert s.lines.starting("catch_up.fired idea=trust") == [
        "catch_up.fired idea=trust why=built hold=False"
    ]
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("baseline", 3), *caught_up("trust")]


async def test_an_unbuilt_catch_up_does_not_play(lead: MakeLead, tmp_path: Path) -> None:
    p = await built_lesson(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        scores=[*CHECKED, COVERED, *[MISSING] * 3],
        build_holds={"trust-catch-up": asyncio.Event()},
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    for k in range(1, 3):
        await answer(p, k)
    await s.lines.until("scene.built scene_id=baseline")
    await answer(p, 3)
    await s.lines.until("answer.scored idea=trust kind=check")
    await scripted_scene(s, "trust-catch-up")
    await answer(p, 4)
    await p.close()

    assert "trust-catch-up" not in s.loop._lesson.built
    assert "trust-catch-up" in queued(s)
    assert s.lines.starting("catch_up.fired") == []
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("trust", 3), ask_text("baseline", 1)]


async def test_a_built_catch_up_for_a_solid_idea_is_dropped(lead: MakeLead, tmp_path: Path) -> None:
    p, _, early = await due_then_built(lead, tmp_path, [MISSING] * 3 + [COVERED] * 3, MISSING)
    s = p.s
    await built_and_scripted(s, "baseline-catch-up")
    await answer(p, 9)
    await p.close()

    assert early == []
    assert s.loop._record.ideas["trust"].status == "solid"
    assert s.lines.starting("catch_up.dropped idea=trust") == [
        "catch_up.dropped idea=trust why=solid"
    ]
    assert s.lines.starting("catch_up.fired idea=trust") == []
    assert s.lines.starting("catch_up.played idea=trust") == []
    assert "trust-catch-up" not in queued(s)
    assert "trust" not in s.loop._lesson.used
    assert s.lines.starting("catch_up.fired idea=baseline") == [
        "catch_up.fired idea=baseline why=built hold=False"
    ]
    assert s.lines.starting("catch_up.played idea=baseline") == [
        "catch_up.played idea=baseline built=True scripted=True why=built"
    ]
    # the probe found baseline solid, yet a recall question it never put still returns to it
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("baseline", 3), *caught_up("baseline")]


async def test_no_built_catch_up_plays_before_scene_one(lead: MakeLead, tmp_path: Path) -> None:
    p = await catching_up(lead, tmp_path, RETURNED)
    s = p.s
    # the probe leaves trust unsettled, so no adopted route may skip it; skipped, only the
    # scene-one rule keeps its built catch-up from playing
    s.loop._lesson.route = depth_of(s.loop._lesson.route, "trust", "skip")
    s.loop._catch_up("trust")
    await s.lines.until("turn.spoken turn_id=turn-9")
    opening = list(s.speaker.utterances[-1])
    await built_and_scripted(s, "trust-catch-up")
    await scripted_scene(s, "ratio-catch-up")
    await turn_after(s.source, p.gates[7], "turn-10")
    await p.close()

    assert opening == SCENE_ONE_OPENED
    assert s.lines.starting("catch_up.fired")[0] == "catch_up.fired idea=ratio why=held hold=True"
    assert s.lines.starting("catch_up.dropped") == []
    assert "trust-catch-up" in queued(s)
    assert s.speaker.utterances[-1] == [*NUDGE, teach_text("clip", 5), *caught_up("ratio")]


DROP_ROUTE = [
    *(RouteEntry(idea=idea, depth="skip") for idea in ("policy", "advantage", "baseline")),
    RouteEntry(idea="clip", depth="full"),
    RouteEntry(idea="trust", depth="brief"),
    RouteEntry(idea="ppo", depth="full"),
    *(RouteEntry(idea=idea, depth="skip") for idea in ("returns", "ratio")),
]
NOT_YET = ("no idea", "not_yet")

WRONG = ("it shrinks", "answered_wrong")
RIGHT = ("it grows", "answered_right")
RATIO_CHECK = lead_scene("ratio", {1: "predict", 2: "check", 3: "explain_back"}, 3)
PPO_CHECK = lead_scene("ppo", {1: "predict", 2: "check", 3: "explain_back"}, 3)
RATIO_FIRST = [
    *DROP_ROUTE[:3],
    RouteEntry(idea="ratio", depth="full"),
    *(entry for entry in DROP_ROUTE[3:] if entry.idea != "ratio"),
]


def scene_inputs(s: Lead) -> list[list[str]]:
    return [prompt.user_text.splitlines() for prompt in s.reasoning.side_prompts[SCENE_TOOL]]


def scene_tags(s: Lead) -> list[dict[str, object]]:
    return [cue["tag"] for cue in sent(s.log, "lesson.cue") if cue["tag"]["kind"] == "scene"]


def plan_ids(s: Lead) -> list[str]:
    return [scene.id for scene in s.loop._lesson.plan.scenes]


async def weakened(
    lead: MakeLead, state_dir: Path, *later: tuple[str, str], **update: object
) -> tuple[Probing, asyncio.Event, str | None]:
    trust = asyncio.Event()
    p, _ = await retrieving(
        lead,
        state_dir,
        WRONG,
        NOT_YET,
        *later,
        scores=[*[MISSING] * 6, *[COVERED] * 3],
        scene_gates=[trust],
        **update,
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    before = s.loop._lesson.mode
    await answer(p, 1)
    return p, trust, before


async def test_two_weak_answers_make_the_next_call_worked(lead: MakeLead, tmp_path: Path) -> None:
    scored = asyncio.Event()
    p, trust, before = await weakened(lead, tmp_path, RIGHT, score_gates=[None] * 3 + [scored] * 3)
    s = p.s
    labelled = (s.loop._lesson.mode, len(s.lines.starting("answer.scored idea=clip kind=check")))
    trust.set()
    await asyncio.wait_for(s.reasoning.sided(SCENE_TOOL, 2), HANG_GUARD_S)
    await answer(p, 2)
    voices = [prompt.user_text.splitlines() for prompt in s.voice()[-2:]]
    scored.set()
    await s.lines.until("answer.scored idea=clip kind=check", 3)
    await p.close()

    started, held = scene_inputs(s)
    assert before == "open"
    assert labelled == ("worked", 1)
    assert s.loop._lesson.mode == "worked"
    assert s.lines.starting("table.mode") == ["table.mode from=open to=worked"]
    assert "Mode: open" in voices[0]
    assert "Mode: worked" in voices[1]
    assert "Mode: open" in started
    assert "Mode: worked" in held


async def test_a_returned_mode_is_adopted(lead: MakeLead, tmp_path: Path) -> None:
    returned = tool_reply(SCENE_TOOL, {"scene": drafted(TRUST_SCENE), "mode": "open"})
    p, trust, _ = await weakened(lead, tmp_path, trust_reply=returned)
    s = p.s
    await s.lines.until("answer.scored idea=clip kind=check", 2)
    worked = s.loop._lesson.mode
    trust.set()
    await asyncio.wait_for(s.reasoning.sided(SCENE_TOOL, 2), HANG_GUARD_S)
    await p.close()

    assert worked == "worked"
    assert s.loop._lesson.mode == "open"
    assert "Mode: open" in scene_inputs(s)[1]
    assert s.lines.starting("table.mode") == ["table.mode from=open to=worked"]


async def fast_solid(
    lead: MakeLead, state_dir: Path, *later: tuple[str, str], **update: object
) -> tuple[Probing, asyncio.Event, list[Mode | None]]:
    third = asyncio.Event()
    p = await catching_up(
        lead,
        state_dir,
        RIGHT,
        ("it grows by one", "answered_right"),
        RETURNED,
        *later,
        scores=[*[COVERED] * 9, GUESSED],
        score_gates=[*[None] * 22, third, third, third],
        clip=CHECK_SCENE,
        scripted=(BASELINE_SCENE,),
        heard=quick,
        **update,
    )
    s = p.s
    s.loop._lesson.used.add("clip")
    s.loop._lesson.mode = "worked"
    await s.lines.until("turn.spoken turn_id=turn-9")
    await scripted_scene(s, "ratio-catch-up")
    modes = []
    await turn_after(s.source, p.gates[7], "turn-10")
    await s.lines.until("answer.scored idea=clip kind=check")
    modes.append(s.loop._lesson.mode)
    await turn_after(s.source, p.gates[8], "turn-11")
    await s.lines.until("answer.scored idea=clip kind=explain_back")
    modes.append(s.loop._lesson.mode)
    await pull_past(s.source, p.gates[9])
    await s.lines.until("answer.labelled key=ratio:return")
    modes.append(s.loop._lesson.mode)
    return p, third, modes


async def test_three_fast_solid_answers_make_it_open(lead: MakeLead, tmp_path: Path) -> None:
    # a later scene that reaches the plan first is built ahead of the queued catch-up
    with line_seen("scene.built scene_id=ratio-catch-up") as caught:
        p, third, modes = await fast_solid(
            lead,
            tmp_path,
            NOT_YET,
            scenes=[scene_reply(BASELINE_SCENE), scene_reply(TRUST_SCENE), scene_reply(PPO_SCENE)],
            scene_gates=[caught],
        )
    s = p.s
    third.set()
    await s.lines.until("answer.scored idea=ratio kind=return")
    landed = s.loop._lesson.mode
    await asyncio.wait_for(asyncio.wait([turn_task("turn-12")]), HANG_GUARD_S)
    await turn_after(s.source, p.gates[10], "turn-13")
    await p.close()

    assert s.lines.starting("answer.labelled key=ratio:return")[0].endswith(" fast=True")
    assert modes == ["worked"] * 3
    assert landed == "open"
    assert s.lines.starting("table.mode") == ["table.mode from=worked to=open"]
    assert "Mode: open" in s.voice()[-1].user_text.splitlines()


async def test_the_scene_prompt_reads_the_pace_line(lead: MakeLead, tmp_path: Path) -> None:
    baseline = asyncio.Event()
    p, third, _ = await fast_solid(
        lead,
        tmp_path,
        scenes=[scene_reply(BASELINE_SCENE), scene_reply(TRUST_SCENE)],
        scene_gates=[baseline],
    )
    s = p.s
    third.set()
    await s.lines.until("answer.scored idea=ratio kind=return")
    baseline.set()
    await asyncio.wait_for(s.reasoning.sided(SCENE_TOOL, 2), HANG_GUARD_S)
    await asyncio.wait_for(asyncio.wait([turn_task("turn-12")]), HANG_GUARD_S)
    await p.close()

    assert "solid and fast" in SCENE_PROMPT
    assert "brief or skip" in SCENE_PROMPT
    held = scene_inputs(s)[1]
    assert "Last answers, oldest first: solid fast, solid fast, solid fast" in held
    assert "Mode: open" in held


async def dropping(
    lead: MakeLead, state_dir: Path, *answers: tuple[str, str], **update: object
) -> tuple[Probing, SetClock]:
    update = {"following": (PPO_SCENE, LONG_RATIO), "scripted": (LONG_RATIO, PPO_SCENE), **update}
    return await retrieving(lead, state_dir, *answers, route=DROP_ROUTE, **update)


def ratio_opened(s: Lead) -> bool:
    return s.speaker.utterances[-1][-2:] == [
        teach_text("clip", 5),
        ask_text("ratio", 1),
    ] and plan_ids(s)[:3] == ["clip", "ratio", "trust"]


async def not_yet_thrice(p: Probing, first: int = 0) -> None:
    for k in range(first, first + 3):
        await answer(p, k)


DROPPED = "table.drop_back idea=clip need=ratio action=full"
CLIP_DROP_SCORES = [*[MISSING] * 7, *[COVERED] * 3]


async def test_three_not_yet_drop_back_to_a_skipped_need(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await dropping(
        lead, tmp_path / "written", NOT_YET, NOT_YET, NOT_YET, RIGHT, scores=CLIP_DROP_SCORES
    )
    s = p.s
    await s.lines.until("later.result idea=ppo")
    await asyncio.wait_for(asyncio.wait([s.loop._later]), HANG_GUARD_S)
    await not_yet_thrice(p)
    await s.lines.until("later.result idea=ratio")
    route, stored, ids = list(s.loop._lesson.route), s.loop._drop_back, plan_ids(s)
    await answer(p, 3)
    await p.close()

    assert s.lines.starting("table.drop_back") == [DROPPED]
    assert route == RATIO_FIRST
    assert ids == ["clip", "trust", "ppo"]
    assert stored is not None and stored[0] == "ratio" and stored[1].id == "ratio"
    assert "Mode: worked" in scene_inputs(s)[2]
    assert s.lines.starting("later.started") == [
        "later.started idea=trust",
        "later.started idea=ppo",
        "later.started idea=ratio",
    ]
    assert ratio_opened(s)
    assert "ratio" not in s.loop._lesson.used
    assert s.loop._drop_back is None

    trust = asyncio.Event()
    p, _ = await dropping(
        lead,
        tmp_path / "writing",
        NOT_YET,
        NOT_YET,
        NOT_YET,
        RIGHT,
        scores=CLIP_DROP_SCORES,
        scene_gates=[trust],
        trust_reply=scene_reply(TRUST_SCENE, DROP_ROUTE),
        following=(LONG_RATIO, PPO_SCENE),
    )
    s = p.s
    await not_yet_thrice(p)
    fired = s.lines.starting("table.drop_back")
    trust.set()
    await s.lines.until("later.result idea=ratio")
    route = list(s.loop._lesson.route)
    await answer(p, 3)
    await p.close()

    assert fired == [DROPPED]
    assert route == RATIO_FIRST
    assert s.lines.starting("later.started")[:2] == [
        "later.started idea=trust",
        "later.started idea=ratio",
    ]
    assert ratio_opened(s)

    ratio = asyncio.Event()
    p, _ = await dropping(
        lead,
        tmp_path / "late",
        NOT_YET,
        NOT_YET,
        NOT_YET,
        RIGHT,
        NOT_YET,
        ("it reweights each sample", "answered_right"),
        scores=[*CLIP_DROP_SCORES, COVERED, *[COVERED] * 3],
        scene_gates=[None, None, ratio],
    )
    s = p.s
    await s.lines.until("later.result idea=ppo")
    await not_yet_thrice(p)
    await pull_past(s.source, p.gates[11])
    turn = turn_task("turn-14")
    await s.page.state_where(lambda payload: payload["wait"] == "picture")
    waiting, tags = turn.done(), scene_tags(s)
    ratio.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    placed = plan_ids(s)
    await answer(p, 4)
    await answer(p, 5)
    await p.close()

    assert not waiting
    assert not [tag for tag in tags if tag["scene_id"] != "clip"]
    assert placed == ["clip", "ratio", "trust", "ppo"]
    assert [tag["scene_id"] for tag in scene_tags(s)] == ["clip", "ratio"]
    assert s.speaker.utterances[-1][-1] == ask_text("trust", 1)
    assert [ask_text("trust", 1) in utterance for utterance in s.speaker.utterances].count(
        True
    ) == 1


async def test_a_drop_back_in_scene_one_cancels_the_held_catch_up(
    lead: MakeLead, tmp_path: Path
) -> None:
    p, _ = await dropping(lead, tmp_path, NOT_YET, NOT_YET, NOT_YET, scores=CLIP_DROP_SCORES)
    s = p.s
    await s.lines.until("later.result idea=ppo")
    await asyncio.wait_for(asyncio.wait([s.loop._later]), HANG_GUARD_S)
    s.loop._catch_ups_due.append(Due("ratio", True, "held"))
    s.loop._catch_ups_due.append(Due("trust", True, "threshold"))
    await not_yet_thrice(p)
    await p.close()

    assert s.loop._ended == 0
    assert s.lines.starting("table.drop_back") == [DROPPED]
    assert s.lines.starting("catch_up.cancelled") == [
        "catch_up.cancelled idea=ratio why=drop_back",
        "catch_up.cancelled idea=trust why=drop_back",
    ]
    assert s.loop._catch_ups_due == []
    assert s.lines.starting("catch_up.played idea=ratio") == []


async def test_a_drop_back_before_the_map_rest_cancels_the_held_catch_up(
    lead: MakeLead, tmp_path: Path
) -> None:
    rest_gate = asyncio.Event()
    p, _ = await dropping(
        lead,
        tmp_path,
        NOT_YET,
        NOT_YET,
        NOT_YET,
        probed=CLIP_WRONG,
        scores=CLIP_DROP_SCORES,
        rest_gate=rest_gate,
    )
    s = p.s
    held = list(s.loop._report.held)
    await not_yet_thrice(p)
    early = (
        s.loop._view,
        s.loop._retrieval,
        s.lines.starting("table.drop_back"),
        s.lines.starting("catch_up"),
    )
    rest_gate.set()
    await s.lines.until("later.started idea=ratio")
    await p.close()

    (rested,) = s.lines.starting("map.rest")
    catch_up = f"ratio{CATCH_UP_SUFFIX}"
    assert held == ["ratio"]
    assert early == (None, None, [DROPPED], ["catch_up.cancelled idea=ratio why=drop_back"])
    assert s.lines.starting("catch_up.fired idea=ratio") == []
    assert s.lines.starting("catch_up.queued idea=ratio") == []
    assert s.loop._catch_ups_due == []
    assert catch_up not in queued(s)
    assert catch_up not in s.loop._lesson.built
    assert catch_up not in [call.scene.id for call in s.loop._build_scene.calls]
    assert s.loop._retrieval is not None
    assert s.lines.lines.index(rested) < s.lines.lines.index("later.started idea=ratio")


class WriterDied(BaseException):
    pass


async def test_a_drop_back_whose_writer_dies_opens_the_next_scene(
    lead: MakeLead, tmp_path: Path
) -> None:
    p, _ = await dropping(
        lead,
        tmp_path,
        NOT_YET,
        NOT_YET,
        NOT_YET,
        RIGHT,
        scores=CLIP_DROP_SCORES,
        following=(PPO_SCENE,),
        scripted=(PPO_SCENE,),
    )
    s = p.s
    await s.lines.until("later.result idea=ppo")
    s.reasoning._side[SCENE_TOOL].append(WriterDied())
    await not_yet_thrice(p)
    await s.lines.until("later.task_failed")
    await answer(p, 3)
    await p.close()

    assert s.lines.starting(DROPPED) == [DROPPED]
    assert s.lines.starting("later.task_failed") == ["later.task_failed error=WriterDied"]
    assert s.loop._drop_back is None
    assert s.loop._holds == 0
    assert plan_ids(s) == ["clip", "trust", "ppo"]
    assert s.speaker.utterances[-1][-2:] == [teach_text("clip", 5), ask_text("trust", 1)]


async def test_six_not_yet_place_one_drop_back_and_go_on_into_it(
    lead: MakeLead, tmp_path: Path
) -> None:
    p, _ = await dropping(lead, tmp_path, *[NOT_YET] * 6, scores=[MISSING] * 14)
    s = p.s
    await not_yet_thrice(p)
    await s.lines.until("later.result idea=ratio")
    await not_yet_thrice(p, 3)
    await p.close()

    assert s.lines.starting("table.drop_back") == [DROPPED]
    assert s.lines.starting("later.started idea=ratio") == ["later.started idea=ratio"]
    assert s.lines.starting("scene.ended") == [
        "scene.ended n=1 idea=clip",
        "scene.ended n=2 idea=ratio",
    ]
    assert "question.asked turn_id=turn-14 kind=predict key=ratio:1" in s.lines.lines
    assert s.loop._asks[("clip", 5)].ladder.rung == "reveal"
    assert s.loop._asks[("ratio", 4)].resolved
    assert plan_ids(s) == ["clip", "ratio", f"ratio{CATCH_UP_SUFFIX}", "trust", "ppo"]


async def test_a_caught_up_need_drops_back_to_nothing(lead: MakeLead, tmp_path: Path) -> None:
    clip_partly = ("it grows a little", "answered_right")
    p, _ = await retrieving(
        lead,
        tmp_path,
        clip_partly,
        clip_partly,
        *TRUST_ANSWERS,
        NOT_YET,
        NOT_YET,
        NOT_YET,
        NOT_YET,
        scores=[*[PARTIAL] * 6, COVERED, *[COVERED] * 6, COVERED, *[MISSING] * 7],
        following=(PPO_CHECK,),
        scripted=(PPO_CHECK,),
    )
    s = p.s
    for k in range(5):
        await answer(p, k)
    await s.lines.until("answer.scored idea=trust kind=explain_back")
    used = set(s.loop._lesson.used)
    for k in range(5, 9):
        await answer(p, k)
    await p.close()

    assert "clip" in used
    assert s.lines.starting("table.drop_back") == ["table.drop_back idea=ppo need=clip action=none"]
    assert Due("clip", False, "drop_back") not in s.loop._catch_ups_due
    assert s.loop._drop_back is None


async def test_three_not_yet_drop_back_to_a_taught_need(lead: MakeLead, tmp_path: Path) -> None:
    clip_partly = ("it grows a little", "answered_right")
    p, _ = await retrieving(
        lead,
        tmp_path,
        clip_partly,
        clip_partly,
        *TRUST_ANSWERS,
        NOT_YET,
        NOT_YET,
        NOT_YET,
        NOT_YET,
        RIGHT,
        scores=[*[PARTIAL] * 6, COVERED, *[COVERED] * 6, COVERED, *[MISSING] * 7, *[COVERED] * 3],
        following=(PPO_CHECK,),
        scripted=(PPO_CHECK,),
    )
    s = p.s
    for k in range(5):
        await answer(p, k)
    await s.lines.until("answer.scored idea=trust kind=explain_back")
    clip = s.loop._record.ideas["clip"]
    taught = (clip.status, clip.taught_scene)
    s.loop._lesson.used.discard("clip")
    for k in range(5, 9):
        await answer(p, k)
    due = list(s.loop._catch_ups_due)
    await scripted_scene(s, "clip-catch-up")
    await answer(p, 9)
    await p.close()

    assert taught == ("partial", 1)
    assert s.lines.starting("table.drop_back") == [
        "table.drop_back idea=ppo need=clip action=catch_up"
    ]
    assert due == [Due("clip", False, "drop_back")]
    assert s.lines.starting("catch_up.fired")[0] == (
        "catch_up.fired idea=clip why=drop_back hold=False"
    )
    (played,) = s.lines.starting("catch_up.played")
    assert played.startswith("catch_up.played idea=clip ")
    assert s.loop._drop_back is None


def directions(prompt: TurnPrompt) -> dict[str, str]:
    lines = prompt.user_text.splitlines()
    return {
        label: line.removeprefix(opening)
        for label, opening in DIRECTIONS
        for line in lines
        if line.startswith(opening)
    }


async def refuted(
    lead: MakeLead, state_dir: Path, spent: Collection[str]
) -> tuple[Lead, dict[str, str], str]:
    p, _ = await retrieving(
        lead,
        state_dir,
        *WRONG_TWICE,
        scores=[*[MISCONCEIVED] * 3, *[MISSING] * 3],
        spent=spent,
    )
    s = p.s
    await answer(p, 0)
    await s.lines.until("answer.scored idea=clip kind=check")
    await answer(p, 1)
    lines = directions(s.voice()[-1])
    await s.lines.until("answer.scored idea=clip kind=check", 2)
    kind = s.loop._asks[CHECK_ASK].kind
    await p.close()
    return s, lines, kind


async def test_a_refuted_reask_reveals_when_its_catch_up_is_spent(
    lead: MakeLead, tmp_path: Path
) -> None:
    used, revealed, kind = await refuted(lead, tmp_path / "used", ("clip", "trust"))

    assert revealed == {label: RUNG_TEXT["reveal"] for label in WEAK}
    assert used.lines.starting("ladder.rung key=clip:3") == [
        "ladder.rung key=clip:3 rung=hint attempts=1",
        "ladder.rung key=clip:3 rung=reveal attempts=2",
    ]
    assert kind == "after_reveal"
    assert used.lines.starting("catch_up.fired") == []
    assert used.loop._catch_ups_due == []

    unused, prompted, kind = await refuted(lead, tmp_path / "unused", ())

    assert prompted["answered_wrong"] == RUNG_TEXT["prompt"]
    assert unused.lines.starting("ladder.rung key=clip:3")[-1] == (
        "ladder.rung key=clip:3 rung=prompt attempts=2"
    )
    assert kind == "check"
    assert unused.loop._catch_ups_due == [Due("clip", False, "misconception")]


async def test_a_misconception_reveal_logs_its_key(lead: MakeLead, tmp_path: Path) -> None:
    used, _, _ = await refuted(lead, tmp_path / "used", ("clip", "trust"))

    logged = used.lines.lines
    revealed = "ladder.revealed key=clip:3 why=misconception"
    assert used.lines.starting("ladder.revealed") == [revealed]
    assert logged.index(revealed) < logged.index("ladder.rung key=clip:3 rung=reveal attempts=2")

    unused, _, _ = await refuted(lead, tmp_path / "unused", ())

    assert unused.lines.starting("ladder.revealed") == []


async def test_a_partial_non_threshold_idea_is_repaired_and_retested(
    lead: MakeLead, tmp_path: Path
) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        NOT_YET,
        ("it scales the step", "answered_partly"),
        ("it reweights each sample", "answered_right"),
        ("it reweights each sample by the ratio", "answered_right"),
        NOT_YET,
        RIGHT,
        scores=[*CHECKED, COVERED, *[PARTIAL] * 9, COVERED, *[COVERED] * 3],
        route=LEAD_ROUTE,
        trust=RATIO_CHECK,
        following=(BASELINE_SCENE,),
        scripted=(BASELINE_SCENE,),
        build_holds={"ratio-catch-up": asyncio.Event()},
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    pumped = list(s.speaker.utterances[-1])
    await s.lines.until("answer.scored idea=ratio kind=check")
    queued_at = list(s.lines.starting("catch_up.queued idea=ratio"))
    await answer(p, 4)
    went_on = list(s.speaker.utterances[-1])
    await answer(p, 5)
    await answer(p, 6)
    clock.now = 400.0
    await answer(p, 7)
    await p.close()

    assert s.lines.starting("ladder.rung key=ratio:2") == [
        "ladder.rung key=ratio:2 rung=pump attempts=1"
    ]
    assert pumped == NUDGE
    assert went_on == [*NUDGE, teach_text("ratio", 2), ask_text("ratio", 3)]
    assert queued_at == ["catch_up.queued idea=ratio"]
    assert not VIEW.idea("ratio").threshold
    assert s.loop._record.ideas["ratio"].status == "partial"
    assert picked(s) == [
        "retrieval.picked ended=1 idea=none kind=none",
        "retrieval.picked ended=2 idea=none kind=none",
        "retrieval.picked ended=3 idea=ratio kind=recall",
    ]


CLOSED = ("", None)


def heard_late(log: list[tuple[str, object]]) -> FakeSpeaker:
    return FakeSpeaker(log, timings=[(1800, 0)] * 400)


def staged(s: Lead) -> list[tuple[object, object]]:
    return [(p["stage"], p["filled"]) for p in sent(s.log, "opening.stage")]


def cards(s: Lead) -> list[tuple[object, object]]:
    return [(p["label"], p["text"]) for p in sent(s.log, "question.card")]


def shown_cards(s: Lead) -> list[dict[str, object]]:
    return [p for p in sent(s.log, "question.card") if p["text"] is not None]


CHECKED_THROUGH = [("check", n) for n in range(1, 6)]


async def test_the_stage_follows_the_phase(lead: MakeLead, tmp_path: Path) -> None:
    stop = asyncio.Event()
    s = lead([stop], side={MAP_CORE_TOOL: [core_call()]}, gates={MAP_CORE_TOOL: [asyncio.Event()]})
    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert staged(s) == [(None, 0), ("about", 0)]

    p, _ = await waiting(lead, tmp_path / "waited")
    await p.close()

    assert staged(p.s) == [
        (None, 0),
        ("about", 0),
        ("check", 0),
        *CHECKED_THROUGH,
        ("predict", 5),
        ("picture", 5),
    ]
    assert p.s.loop._phase in ("waiting", "teaching")

    clock = SetClock()
    p = await committing(
        lead,
        tmp_path / "cut",
        [SpeechStarted()],
        told(BARGE_WORDS),
        replies=[LEAD_DELTAS],
        clock=clock,
        speaker_for=BackloggedSpeaker,
        **gated_routes(),
    )
    s = p.s
    await trust_turn(p)
    await pull_past(s.source, p.gates[6])
    phase = s.loop._phase
    await turn_after(s.source, p.gates[7], "turn-8")
    await p.close()

    assert phase == "settling"
    assert staged(s) == [(None, 0), ("about", 0), ("check", 0), *CHECKED_THROUGH, ("predict", 5)]


def cards_behind(s: Lead) -> list[dict[str, object]]:
    behind = []
    for card in shown_cards(s):
        said = [
            n
            for n, (name, payload) in enumerate(s.log)
            if name == "send_json"
            and payload["type"] == "caption"
            and (payload["turn_id"], payload["text"]) == (card["turn_id"], card["text"])
        ]
        if not said or said[0] < s.log.index(("send_json", card)):
            behind.append(card)
    return behind


async def three_probed(
    lead: MakeLead, state_dir: Path, speaker_for: Callable[[list[tuple[str, object]]], FakeSpeaker]
) -> Lead:
    p = await probing(
        lead,
        state_dir,
        told(FIRST_ANSWER),
        told(SECOND_ANSWER),
        replies=[
            LEAD_DELTAS,
            probe_reply("answered_partly", POLICY_FOLLOW_UP),
            probe_reply("answered_right"),
        ],
        speaker_for=speaker_for,
        clock=SetClock(),
    )
    for n in range(3):
        await p.turn(n)
    await p.close()
    return p.s


async def test_question_markers_open_their_cards(lead: MakeLead, tmp_path: Path) -> None:
    s = await three_probed(lead, tmp_path, heard_late)

    assert s.lines.starting("probe.asked")[:2] == [
        "probe.asked idea=policy kind=explain n=1",
        "probe.asked idea=policy kind=follow_up n=2",
    ]
    assert cards(s)[:4] == [
        ("Question 1", asked_text("policy")),
        CLOSED,
        ("Question 2", POLICY_FOLLOW_UP),
        CLOSED,
    ]
    assert cards(s)[4][0] == "Question 3"
    assert [card["hint"] for card in shown_cards(s)] == [True, True, True]
    assert {card["lead_ms"] for card in shown_cards(s)} == {1800}
    assert [card["turn_id"] for card in shown_cards(s)] == ["turn-2", "turn-3", "turn-4"]
    assert cards_behind(s) == []

    p, clock = await retrieving(
        lead,
        tmp_path / "lesson",
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        RECALLED,
        scores=[*CLIP_TRUST_SCORES, *[COVERED] * 3],
        speaker_for=heard_late,
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    clock.now = 400.0
    await answer(p, 4)
    await answer(p, 5)
    await p.close()

    lesson = [card for card in shown_cards(s) if card["label"] in (QUESTION, YOUR_PREDICTION)]
    assert [(card["label"], card["text"]) for card in lesson] == [
        (YOUR_PREDICTION, PREDICT),
        (YOUR_PREDICTION, WRONG_PREDICTION[-1]),
        (QUESTION, ask_text("clip", 3)),
        (QUESTION, ask_text("clip", 5)),
        (YOUR_PREDICTION, ask_text("trust", 1)),
        (QUESTION, ask_text("trust", 2)),
        (QUESTION, ask_text("trust", 3)),
        (QUESTION, CLIP_RECALL.text),
        (YOUR_PREDICTION, ask_text("ppo", 1)),
    ]
    assert {card["lead_ms"] for card in lesson} == {1800}
    assert not any(card["hint"] for card in lesson)
    assert cards_behind(s) == []


async def test_a_card_takes_the_lead_of_its_questions_clause(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await three_probed(
        lead, tmp_path, lambda log: FakeSpeaker(log, timings=[(400, 2500)] * 400)
    )

    assert [card["lead_ms"] for card in shown_cards(s)] == [400, 400, 400]


WIDE_SETUP = "Suppose the line doubles" + " again" * 46 + "."


async def test_a_card_carries_the_sentence_before_its_question(
    lead: MakeLead, tmp_path: Path
) -> None:
    assert len(WIDE_SETUP) == 301
    asked = asked_text("policy")
    for name, before, setup in (
        (
            "told",
            ["Maya waits in Austin. ", "Suppose the queue doubles. "],
            "Suppose the queue doubles.",
        ),
        ("alone", [], ""),
        ("wide", [f"{WIDE_SETUP} "], ""),
    ):
        p = await probing(lead, tmp_path / name, replies=[[*before, asked]])
        await p.turn(0)
        await p.close()

        s = p.s
        assert " ".join(s.speaker.utterances[1]) == "".join([*before, asked])
        card = shown_cards(s)[0]
        assert (card["setup"], card["text"]) == (setup, asked)
        assert s.lines.starting("card.refused") == []


async def test_a_setup_in_its_questions_own_clause_is_carried(
    lead: MakeLead, tmp_path: Path
) -> None:
    asked = asked_text("policy")
    listed = "It covers states, actions, etc."
    p = await probing(lead, tmp_path, replies=[["Maya waits in Austin. ", f"{listed} ", asked]])
    await p.turn(0)
    await p.close()

    s = p.s
    assert s.speaker.utterances[1] == ["Maya waits in Austin.", f"{listed} {asked}"]
    (card,) = shown_cards(s)
    assert (card["setup"], card["text"]) == (listed, asked)


@pytest.mark.parametrize(
    ("written", "voiced"),
    [
        ("a **probability** over", "a probability over"),
        ("a `probability` over", "a probability over"),
        ('a {"kind": "soft"} probability over', "a   probability over"),
    ],
)
async def test_a_question_the_speech_scrubs_keeps_its_card(
    lead: MakeLead, tmp_path: Path, written: str, voiced: str
) -> None:
    asked = asked_text("policy").replace("a probability over", written)
    heard = asked_text("policy").replace("a probability over", voiced)
    p = await probing(lead, tmp_path, replies=[["Maya waits in Austin. ", asked]])
    await p.turn(0)
    await p.close()

    s = p.s
    assert s.speaker.utterances[1] == ["Maya waits in Austin.", heard]
    (card,) = shown_cards(s)
    assert (card["setup"], card["text"]) == ("Maya waits in Austin.", asked)
    (caption,) = [c for c in sent(s.log, "caption") if c["text"] == heard]
    assert s.log.index(("send_json", card)) < s.log.index(("send_json", caption))


class SetupRefusingRegistry(FakeRegistry):
    def verify_chunk(self, turn_id: str, text: str, source: str = "model") -> GroundingVerdict:
        if source != "setup":
            return GroundingVerdict(ok=True)
        self._log.append(("refused", text))
        return GroundingVerdict(ok=False, ungrounded=[Position(path="quickbite.py", line=1)])


async def test_a_setup_the_registry_refuses_is_left_off(lead: MakeLead, tmp_path: Path) -> None:
    asked = asked_text("policy")
    p = await probing(
        lead,
        tmp_path,
        replies=[["Suppose the queue doubles. ", asked]],
        registry_for=SetupRefusingRegistry,
    )
    await p.turn(0)
    await p.close()

    s = p.s
    assert ("refused", "Suppose the queue doubles.") in s.log
    (card,) = shown_cards(s)
    assert (card["setup"], card["text"]) == ("", asked)
    assert s.lines.starting("card.refused") == []


async def test_a_question_cut_off_before_it_sounds_leaves_its_card_to_the_page(
    lead: MakeLead, tmp_path: Path
) -> None:
    asked = asked_text("policy")
    p = await probing(
        lead,
        tmp_path,
        [SpeechStarted()],
        replies=[LEAD_DELTAS],
        speaker_for=lambda log: UnplayedSpeaker(log, asked, timings=[(400, 2500)] * 400),
    )
    s = p.s
    await pull_past(s.source, p.gates[0])
    await asyncio.wait_for(s.speaker.held.wait(), HANG_GUARD_S)
    intro = turn_task("turn-2")
    await pull_past(s.source, p.gates[1])
    await asyncio.wait_for(asyncio.wait([intro]), HANG_GUARD_S)
    await p.close()

    assert intro.cancelled()
    (card,) = shown_cards(s)
    assert (card["text"], card["lead_ms"]) == (asked, 400)
    (caption,) = [c for c in sent(s.log, "caption") if c["text"] == asked]
    opened = s.log.index(("send_json", card))
    assert opened < s.log.index(("send_json", caption))
    states = [
        payload
        for name, payload in s.log[opened:]
        if name == "send_json" and payload["type"] == "state"
    ]
    assert states[0]["interrupted"]


async def test_cards_close_when_settled(lead: MakeLead, tmp_path: Path) -> None:
    side = ["side_question\n", "It is a rule for acting."]
    unclear = ["unclear\n", "Did you say policy?"]
    p = await probing(
        lead,
        tmp_path,
        told("what is a state anyway"),
        told(FIRST_ANSWER),
        told(SECOND_ANSWER),
        replies=[LEAD_DELTAS, side, unclear, probe_reply("answered_wrong")],
    )
    for n in range(4):
        await p.turn(n)
    await p.close()

    s = p.s
    asked = ("Question 1", asked_text("policy"))
    assert cards(s)[:3] == [asked, asked, CLOSED]
    assert cards(s)[3][0] == "Question 2" and len(cards(s)) == 4
    assert s.lines.starting("probe.label idea=policy") == [
        "probe.label idea=policy label=side_question fast=False",
        "probe.label idea=policy label=unclear fast=False",
        "probe.label idea=policy label=answered_wrong fast=False",
    ]

    p = await asked_sure(
        lead,
        tmp_path / "lesson",
        ("try", "answered_wrong"),
        ("what is it", ["side_question\n", "It is a rule for acting. Where does it stop?"]),
        ("mumble", "unclear"),
        ("it grows", "answered_right"),
    )
    s = p.s
    unsure = cards_in(s.log)
    held = len(s.log)
    await sured(p)
    marks = [len(s.log)]
    for k in range(4):
        await answer(p, k)
        marks.append(len(s.log))
    await p.close()

    step = (QUESTION, ask_text(*CHECK_ASK))
    hinted = (QUESTION, NUDGE[-1])
    reasked = (QUESTION, "Where does it stop?")
    later = (QUESTION, ask_text("clip", 5))
    probed = ["policy", "advantage", "clip", "ratio", "baseline"]
    assert cards(s) == [
        *(
            card
            for n, idea in enumerate(probed, 1)
            for card in ((f"Question {n}", asked_text(idea)), CLOSED)
        ),
        (YOUR_PREDICTION, PREDICT),
        (YOUR_PREDICTION, WRONG_PREDICTION[-1]),
        CLOSED,
        step,
        hinted,
        reasked,
        CLOSED,
        later,
    ]
    assert unsure[-2:] == [(YOUR_PREDICTION, PREDICT), (YOUR_PREDICTION, WRONG_PREDICTION[-1])]
    closes = [card for card in sent(s.log, "question.card") if card["text"] is None]
    assert {(card["setup"], card["turn_id"]) for card in closes} == {("", "")}
    assert cards_in(s.log[held : marks[0]]) == [CLOSED, step]
    assert [cards_in(s.log[a:b]) for a, b in itertools.pairwise(marks)] == [
        [hinted],
        [reasked],
        [],
        [CLOSED, later],
    ]
    assert s.speaker.utterances[0] == [HELLO, "Hi, today is PPO.", GREETED]
    assert not [line for line in REMOVED_LINES if line in " ".join(s.said())]


async def test_the_card_shows_the_question_as_spoken(lead: MakeLead, tmp_path: Path) -> None:
    long_ask = "Do " + "returns " * 36 + "add it up?"
    for name, asked, shown in (
        ("spoken", RETURNS_ASKED, RETURNS_ASKED),
        ("apostrophe", "What\u2019s the return?", "What's the return?"),
        ("double", "\u201cDo returns add up?\u201d", '"Do returns add up?"'),
        ("single", "Is \u2018the return\u2019 a sum?", "Is 'the return' a sum?"),
        ("long", long_ask, None),
        ("wide", "Do the caf\u00e9 returns add up?", None),
        ("dash", "Do returns \u2014 all of them \u2014 add up?", None),
    ):
        p = await probing(
            lead,
            tmp_path / name,
            told(FIRST_ANSWER),
            replies=[LEAD_DELTAS, probe_reply("answered_right", asked)],
        )
        await p.turn(0)
        await p.turn(1)
        await p.close()

        s = p.s
        assert cards(s)[:2] == [("Question 1", asked_text("policy")), CLOSED]
        refused = s.lines.starting("card.refused")
        if shown:
            assert cards(s)[2:] == [("Question 2", shown)]
            assert refused == []
        else:
            assert cards(s)[2:] == []
            assert refused == ["card.refused turn_id=turn-3"]
            assert "probe.asked idea=returns kind=explain n=2" in s.lines.lines


async def test_the_card_shows_the_spoken_question(lead: MakeLead, tmp_path: Path) -> None:
    p = await checking(lead, tmp_path)
    await p.close()

    s = p.s
    planned = s.loop._step(CHECK_ASK).ask
    assert planned == "What happens next?"
    assert cards(s)[-1] == (QUESTION, ask_text(*CHECK_ASK))
    assert planned not in [text for _, text in cards(s)]


async def test_a_hint_question_refreshes_the_card(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await checking(lead, tmp_path, clock=timeline, pump_pace=timeline.pace)
    s = p.s
    shown = cards(s)[-1]
    await fire_pump(s.loop, timeline, "turn-11")
    await p.close()

    assert shown == (QUESTION, ask_text(*CHECK_ASK))
    (hint,) = asked_kind(s, "hint")
    assert f"Pending question: {s.loop._step(CHECK_ASK).ask}" in hint.user_text.splitlines()
    assert cards(s)[-1] == (QUESTION, "Where does it stop?")
    assert not shown_cards(s)[-1]["hint"]


async def test_a_rung_question_without_its_mark_refreshes_the_card(
    lead: MakeLead, tmp_path: Path
) -> None:
    asked = "With that in mind, how would it change at the next step"
    for name, ending in (("bare", ""), ("stop", ".")):
        p = await checking(
            lead,
            tmp_path / name,
            *[("it shrinks", "answered_wrong")] * 2,
            ("it shrinks", ["answered_wrong\n", f"It grows a little more. {asked}{ending}"]),
            scores=[MISSING] * 9,
        )
        s = p.s
        for k in range(3):
            await answer(p, k)
        await p.close()

        assert cards(s)[-1] == (QUESTION, f"{asked}?")
        assert "question.asked turn_id=turn-13 kind=rung key=clip:3" in s.lines.lines
        assert s.lines.starting("reply.followed turn_id=turn-13") == []


async def test_a_prompt_rung_without_its_mark_keeps_its_blank(
    lead: MakeLead, tmp_path: Path
) -> None:
    blank = "It keeps growing, so what does it grow by"
    p = await checking(
        lead,
        tmp_path,
        ("it shrinks", "answered_wrong"),
        ("it shrinks", ["answered_wrong\n", blank]),
        scores=[MISSING] * 6,
    )
    s = p.s
    for k in range(2):
        await answer(p, k)
    await p.close()

    assert cards(s)[-1] == (QUESTION, f"{blank}?")
    assert s.loop._asks[CHECK_ASK].blank == blank


async def test_a_card_shows_the_protagonists_possessive(lead: MakeLead, tmp_path: Path) -> None:
    name = core().protagonist
    blank = f"So what does {name}s route end on?"
    p = await checking(
        lead,
        tmp_path,
        ("it shrinks", "answered_wrong"),
        ("it shrinks", ["answered_wrong\n", blank]),
        scores=[MISSING] * 6,
    )
    s = p.s
    for k in range(2):
        await answer(p, k)
    await p.close()

    assert cards(s)[-1] == (QUESTION, f"So what does {name}'s route end on?")


async def test_a_say_back_question_refreshes_the_card(lead: MakeLead, tmp_path: Path) -> None:
    for name, reply, followed in (
        ("asked", "Can you put it your way?", False),
        ("told", "Put it your way.", True),
    ):
        turns = [*[("it shrinks", "answered_wrong")] * 3, ("go on", ["go_on\n", reply])]
        p = await checking(lead, tmp_path / name, *turns, scores=[MISSING] * 9)
        s = p.s
        for k in range(4):
            await answer(p, k)
        await p.close()

        question = s.loop._asks[CHECK_ASK].question.text
        assert cards(s)[-1] == (QUESTION, question if followed else reply)


async def test_an_aside_say_back_refreshes_the_card(lead: MakeLead, tmp_path: Path) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        *[("between zero and one", "answered_wrong")] * 2,
        ("between zero and one", ["answered_wrong\n", "It is held between 0.8 and 1.2. Why?"]),
        ("go on", "go_on"),
        scores=[*CLIP_TRUST_SCORES, *[MISSING] * 9],
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    clock.now = 400.0
    for k in range(4, 9):
        await answer(p, k)
    await p.close()

    assert cards(s)[-1] == (QUESTION, CLIP_RECALL.text)


async def test_an_aside_side_question_refreshes_the_card(lead: MakeLead, tmp_path: Path) -> None:
    p, clock = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        *TRUST_ANSWERS,
        ("what is a ratio", ["side_question\n", "It compares two things. Where is it held?"]),
        scores=CLIP_TRUST_SCORES,
    )
    s = p.s
    for k in range(4):
        await answer(p, k)
    clock.now = 400.0
    for k in range(4, 6):
        await answer(p, k)
    await p.close()

    assert s.loop._aside is not None
    assert cards(s)[-1] == (QUESTION, "Where is it held?")


async def test_a_reveal_that_asks_nothing_clears_the_card(lead: MakeLead, tmp_path: Path) -> None:
    p = await checking(
        lead,
        tmp_path,
        *[("it shrinks", "answered_wrong")] * 2,
        ("it shrinks", ["answered_wrong\n", "It grows a little more."]),
        ("go on", ["go_on\n", "Can you put it your way?"]),
        scores=[MISSING] * 9,
    )
    s = p.s
    for k in range(3):
        await answer(p, k)
    revealed = cards(s)[-1]
    await answer(p, 3)
    await p.close()

    assert revealed == CLOSED
    assert cards(s)[-1] == (QUESTION, "Can you put it your way?")


async def test_a_prompt_that_asks_nothing_leaves_the_card(lead: MakeLead, tmp_path: Path) -> None:
    p = await checking(
        lead,
        tmp_path,
        ("it shrinks", "answered_wrong"),
        ("it shrinks", ["answered_wrong\n", "It grows a little more."]),
        scores=[MISSING] * 6,
    )
    s = p.s
    await answer(p, 0)
    shown = cards(s)
    await answer(p, 1)
    await p.close()

    assert cards(s) == shown
    assert s.lines.starting("question.asked turn_id=turn-12") == []


async def test_the_sure_question_takes_the_card(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await retrieving(
        lead,
        tmp_path,
        *CLIP_ANSWERS,
        ("it grows", ["answered_wrong\n", "Sure, or a guess?"]),
        ("what is a guess", ["side_question\n", "It is a hunch. Sure, or a guess?"]),
        scores=CLIP_TRUST_SCORES,
    )
    s = p.s
    for k in range(3):
        await answer(p, k)
    unsure = cards(s)
    await answer(p, 3)
    await p.close()

    sure = (YOUR_PREDICTION, "Sure, or a guess?")
    assert unsure[-2:] == [(YOUR_PREDICTION, ask_text("trust", 1)), sure]
    assert cards(s) == [*unsure, sure]
    assert shown_cards(s)[-1]["setup"] == "It is a hunch."


def cards_in(log: list[tuple[str, object]]) -> list[tuple[object, object]]:
    return [(p["label"], p["text"]) for p in sent(log, "question.card")]


REMOVED_LINES = (
    "Today we're learning",
    "Please hold tight while I prepare the lesson.",
    "Let's begin with a question.",
    "I'm still working out where to start.",
    "I'm still preparing the first picture.",
    "that tells me where to start",
    "Sorry, that's taking me longer than it should.",
)


async def test_a_second_question_is_cut(lead: MakeLead, tmp_path: Path) -> None:
    s = await settled_reply(lead, tmp_path, ["other\n", "Right. Is it A?", " And B?"])

    assert s.speaker.utterances[5] == ["Right.", "Is it A?"]
    assert "reply.cut turn_id=turn-6 chars=7" in s.lines.lines
    assert s.reasoning.streams[-1].cancels == 1


async def test_the_page_thinks_between_follow_passes(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path)
    greeted = asyncio.Event()
    second = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), stop],
        replies=[["Good point."]],
        voiced={ASK_PROMPT: [spoken_chunks(["Fine."]), spoken_chunks(["Which one?"])]},
        voiced_gates={ASK_PROMPT: [None, second]},
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, greeted)
    pending = await voiced_as(s, ASK_PROMPT, 2)
    await asyncio.wait_for(pending.held.wait(), HANG_GUARD_S)
    await heard(s, "Fine.")
    await reads(s, "thinking")
    unwritten = pending.yielded
    second.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert unwritten == 0
    assert s.speaker.utterances[1] == ["Good point.", "Fine.", "Which one?"]
    assert states_between(s.log, "Fine.", "Which one?") == ["thinking", "speaking"]
    assert states(s.log)[-1] == "listening"


async def test_the_page_thinks_while_a_cut_line_is_rewritten(
    lead: MakeLead, tmp_path: Path
) -> None:
    await keep_small(tmp_path)
    greeted = asyncio.Event()
    rewrite = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), stop],
        replies=[["Good point. ", COMFORT]],
        voiced={ASK_PROMPT: [spoken_chunks(["Which one?"])]},
        voiced_gates={ASK_PROMPT: [rewrite]},
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, greeted)
    pending = await voiced_as(s, ASK_PROMPT, 1)
    await asyncio.wait_for(pending.held.wait(), HANG_GUARD_S)
    await heard(s, "Good point.")
    await reads(s, "thinking")
    unwritten = pending.yielded
    rewrite.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert unwritten == 0
    assert "said.cut turn_id=turn-2 kind=filler" in s.lines.lines
    (again,) = [prompt for prompt in s.reasoning.voiced if prompt.system == ASK_PROMPT]
    assert again.user_text.endswith(cut_line([("filler", ())]))
    assert s.speaker.utterances[1] == ["Good point.", "Which one?"]
    assert states_between(s.log, "Good point.", "Which one?") == ["thinking", "speaking"]


async def test_a_due_turn_without_a_question_is_followed_up(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path)
    greeted = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), stop],
        replies=[["Good point."]],
        voiced={ASK_PROMPT: [spoken_chunks(["Fine."]), spoken_chunks(["Which one?"])]},
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await turn_after(s.source, greeted, "turn-2")
    await s.close(stop, running)

    again = [prompt for prompt in s.reasoning.voiced if prompt.system == ASK_PROMPT]
    assert len(again) == 2
    assert all("Kind: again." in prompt.user_text.split("\n")[1] for prompt in again)
    assert all(f"Pending question: {asked_text('policy')}" in p.user_text for p in again)
    assert [prompt.user_text.splitlines()[-1] for prompt in again] == [
        f"{SPOKEN_HEADING} Good point.",
        f"{SPOKEN_HEADING} Good point. Fine.",
    ]
    assert s.speaker.utterances[1] == ["Good point.", "Fine.", "Which one?"]
    followed = [
        line
        for line in s.lines.lines
        if line.startswith(("reply.followed", "question.asked")) and "turn_id=turn-2" in line
    ]
    assert followed == [
        "reply.followed turn_id=turn-2 n=1",
        "reply.followed turn_id=turn-2 n=2",
        "question.asked turn_id=turn-2 kind=probe key=policy:explain",
    ]

    barged = asyncio.Event()
    second = asyncio.Event()
    stop = asyncio.Event()
    state_dir = tmp_path / "barged"
    await keep_small(state_dir)
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), barged, SpeechStarted(), stop],
        state_dir=state_dir,
        replies=[["Good point."]],
        voiced={ASK_PROMPT: [spoken_chunks(["Fine."]), spoken_chunks(["Which one?"])]},
        voiced_gates={ASK_PROMPT: [None, second]},
    )
    greeted.clear()
    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await pull_past(s.source, greeted)
    held = await voiced_as(s, ASK_PROMPT, 2)
    await asyncio.wait_for(held.held.wait(), HANG_GUARD_S)
    turn = turn_task("turn-2")
    await pull_past(s.source, barged)
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    await s.close(stop, running)

    assert turn.cancelled()
    assert held.closed and held.yielded == 0
    assert not s.lines.starting("question.asked turn_id=turn-2")


async def test_empty_replies_queue_no_apology(lead: MakeLead, tmp_path: Path) -> None:
    s = await settled_reply(lead, tmp_path, [], [], LEAD_DELTAS)

    assert s.speaker.utterances[5] == LEAD_CLAUSES
    assert s.lines.starting("reply.retried") == [
        "reply.retried turn_id=turn-6 n=1 why=empty",
        "reply.retried turn_id=turn-6 n=2 why=empty",
    ]
    assert len(s.reasoning.streams) == 7


async def test_the_opening_is_voice_written(lead: MakeLead) -> None:
    released = asyncio.Event()
    greeted = asyncio.Event()
    reading = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [greeted, EndOfTurn(text=GREETING_REPLY), stop],
        side={MAP_CORE_TOOL: [core_call()], BACKGROUND_TOOL: [background_call()]},
        gates={MAP_CORE_TOOL: [released], BACKGROUND_TOOL: [reading]},
        replies=[intro_reply("policy")],
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    greeted_first = s.said() == [OPENED] and "map.started" not in s.lines.lines
    released.set()
    await pull_past(s.source, greeted)
    await s.lines.until("map.result")
    await asyncio.wait_for(s.reasoning.sided(BACKGROUND_TOOL, 1), HANG_GUARD_S)
    reading.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert greeted_first
    hello, greeting = s.reasoning.voiced[:2]
    assert s.reasoning.every[:2] == [("voice", hello), ("voice", greeting)]
    assert (hello.system, hello.user_text) == (HELLO_PROMPT, hello_text("PPO", STARTING_FROM))
    assert (greeting.system, greeting.user_text) == (
        GREETING_PROMPT,
        greeting_text("PPO", STARTING_FROM),
    )
    assert "The running example" not in greeting.user_text
    (intro,) = s.voice()
    question = core().idea("policy").explain
    assert intro.system == INTRO_PROMPT
    told = Told(terms=list(core().terms), figures=list(core().figures))
    assert intro.user_text == intro_text("PPO", core().example, GREETING_REPLY, question, told=told)
    assert s.speaker.utterances[1] == [HELD, INTRO_CLAUSE, *clauses(question.text)]
    assert "question.asked turn_id=turn-2 kind=probe key=policy:explain" in s.lines.lines
    queued = " ".join(s.said())
    assert not [line for line in REMOVED_LINES if line in queued]


async def long_wait_due(timeline: Timeline) -> float:
    while not timeline.due():
        timeline.changed.clear()
        await asyncio.wait_for(timeline.changed.wait(), HANG_GUARD_S)
    (due,) = timeline.due()
    return due


async def test_a_long_route_wait_teaches_on(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p, _ = await waiting(lead, tmp_path, [SpeechStarted()], clock=timeline, pump_pace=timeline.pace)
    s = p.s
    phase, coming = s.loop._phase, s.loop._coming().title
    waits = [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT)
    due = await long_wait_due(timeline)
    timeline.advance(WAIT_TEACH_S - 1.0)
    early = s.loop._dispatched
    timeline.advance(WAIT_TEACH_S)
    await s.lines.until("turn.spoken turn_id=turn-10")
    later = [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT)
    spoken = s.speaker.utterances[-1]
    again = await long_wait_due(timeline)
    timeline.advance(again - 1.0)
    await pull_past(s.source, p.gates[8])
    timeline.advance(again + LONG_WAIT_S)
    await p.close()

    assert phase == "waiting"
    assert coming is not None
    assert due == WAIT_TEACH_S
    assert early == 9
    assert spoken == [WAITED]
    assert later == waits + 1
    assert s.lines.starting("lead.wait_line") == ["lead.wait_line kind=picture"] * 2
    assert again == 2 * WAIT_TEACH_S
    assert s.loop._dispatched == 10
    assert [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT) == later


async def test_with_no_coming_idea_the_long_wait_stays(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p, _ = await waiting(lead, tmp_path, clock=timeline, pump_pace=timeline.pace)
    s = p.s
    first = await long_wait_due(timeline)
    s.loop._start = None
    timeline.advance(first)
    await s.lines.until("turn.spoken turn_id=turn-10")
    coming = s.loop._coming()
    again = await long_wait_due(timeline)
    timeline.advance(again - 1.0)
    early = s.loop._dispatched
    await p.close()

    assert first == WAIT_TEACH_S
    assert coming == Coming()
    assert again == first + LONG_WAIT_S
    assert early == 10
    assert s.lines.starting("lead.wait_line") == ["lead.wait_line kind=picture"] * 2


HELD_TWICE = (WAIT_TEACH_S, True, WAIT_TEACH_S)
WAIT_CALL_S = WAIT_TEACH_S + 1.0


def wait_calls(s: Lead) -> int:
    return [prompt.system for prompt in s.reasoning.voiced].count(WAIT_PROMPT)


async def slow_wait_call(s: Lead, timeline: Timeline, n: int, call: asyncio.Event) -> None:
    # the nth wait call outlasts the teaching gap, so a gap timed from its start is already spent
    async def seen() -> None:
        while wait_calls(s) < n:
            s.reasoning.voice_seen.clear()
            await s.reasoning.voice_seen.wait()

    await asyncio.wait_for(seen(), HANG_GUARD_S)
    streams = [
        stream
        for prompt, stream in zip(s.reasoning.voiced, s.reasoning.voiced_streams, strict=True)
        if prompt.system == WAIT_PROMPT
    ]
    await asyncio.wait_for(streams[n - 1].held.wait(), HANG_GUARD_S)
    timeline.advance(timeline.now + WAIT_CALL_S)
    call.set()


async def held_twice(
    s: Lead, timeline: Timeline, line: str, n: int, call: asyncio.Event, k: int
) -> tuple[float, bool, float]:
    await s.lines.until(line, n + 1)
    await slow_wait_call(s, timeline, k, call)
    start = timeline.now
    due = await long_wait_due(timeline)
    timeline.advance(due - 1.0)
    unwoken = timeline.due() == [due] and len(s.lines.starting(line)) == n + 1
    timeline.advance(due)
    await s.lines.until(line, n + 2)
    again = await long_wait_due(timeline)
    return due - start, unwoken, again - due


async def test_a_script_hold_teaches_on_a_gap_after_each_wait_line_plays(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    ratio = asyncio.Event()
    call = asyncio.Event()
    p = await teaching_from(
        lead,
        tmp_path,
        told(EXPLAINED),
        scores=[*SCORES, COVERED_BOTH],
        fires=True,
        scenes=[scene_reply(RATIO_SCENE)],
        script_gates=[opened(), ratio],
        clock=timeline,
        pump_pace=timeline.pace,
        voiced_gates={WAIT_PROMPT: [call]},
    )
    s = p.s
    line = "lead.wait_line kind=picture"
    n = len(s.lines.starting(line))
    await pull_past(s.source, p.gates[7])
    spaced = await held_twice(s, timeline, line, n, call, 1)
    ratio.set()
    await asyncio.wait_for(asyncio.wait([turn_task("turn-10")]), HANG_GUARD_S)
    await p.close()

    assert "script.waiting turn_id=turn-10 scene_id=ratio" in s.lines.lines
    assert spaced == HELD_TWICE
    played = s.speaker.utterances[-1]
    assert played[played.index(teach_text("clip", 5)) + 1 :][:3] == [
        WAITED,
        WAITED,
        teach_text("ratio", 1),
    ]


async def test_a_long_build_hold_teaches_on(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    build = asyncio.Event()
    call = asyncio.Event()
    p, route_gate = await waiting(
        lead,
        tmp_path,
        scripts=[scene_script(SCENE_ONE)],
        build_gates=[build],
        clock=timeline,
        pump_pace=timeline.pace,
        voiced_gates={WAIT_PROMPT: [None, call]},
    )
    s = p.s
    route_gate.set()
    spaced = await held_twice(s, timeline, "lead.wait_line kind=build", 0, call, 2)
    build.set()
    await s.lines.until("turn.spoken turn_id=turn-10")
    await p.close()

    assert spaced == HELD_TWICE
    first, second = [prompt for prompt in s.reasoning.voiced if prompt.system == WAIT_PROMPT][-2:]
    assert s.lines.starting("lead.wait_line")[-2:] == ["lead.wait_line kind=build"] * 2
    assert f"- {WAITED}" not in first.user_text
    assert f"- {WAITED}" in second.user_text
    assert s.speaker.utterances[-1][:3] == [WAITED, WAITED, teach_text("clip", 1)]

    timeline = Timeline()
    p, route_gate = await waiting(
        lead,
        tmp_path / "barged",
        [SpeechStarted()],
        scripts=[scene_script(SCENE_ONE)],
        build_gates=[asyncio.Event()],
        clock=timeline,
        pump_pace=timeline.pace,
    )
    s = p.s
    route_gate.set()
    await s.lines.until("lead.wait_line kind=build")
    due = await long_wait_due(timeline)
    timeline.advance(due - 1.0)
    turn = turn_task("turn-10")
    await pull_past(s.source, p.gates[8])
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    timeline.advance(due + WAIT_TEACH_S)
    lines = s.lines.starting("lead.wait_line kind=build")
    await p.close()

    assert due == WAIT_TEACH_S
    assert turn.cancelled()
    assert lines == ["lead.wait_line kind=build"]


async def test_a_build_hold_waits_for_the_line_to_play_before_teaching_on(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    call = asyncio.Event()
    p, route_gate = await waiting(
        lead,
        tmp_path,
        scripts=[scene_script(SCENE_ONE)],
        build_gates=[asyncio.Event()],
        clock=timeline,
        pump_pace=timeline.pace,
        speaker_for=lambda log: HeldOnSpeaker(log, HOLD_CLAUSES[-1]),
        voiced={WAIT_PROMPT: [spoken_chunks([WAITED]), spoken_chunks(HOLD_DELTAS)]},
        voiced_gates={WAIT_PROMPT: [None, call]},
    )
    s = p.s
    speaker = typing.cast(HeldOnSpeaker, s.speaker)
    route_gate.set()
    await slow_wait_call(s, timeline, 2, call)
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    timeline.advance(timeline.now + 2 * WAIT_TEACH_S)
    playing = (timeline.due(), wait_calls(s))
    played = timeline.now
    speaker.release.set()
    due = await long_wait_due(timeline)
    timeline.advance(due - 1.0)
    early = wait_calls(s)
    timeline.advance(due)
    await s.lines.until("lead.wait_line kind=build", 2)
    await p.close()

    assert playing == ([], 2)
    assert due == played + WAIT_TEACH_S
    assert early == 2
    assert wait_calls(s) == 3


async def test_a_build_hold_speaks_its_whole_wait_line_before_the_next_is_due(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    build = asyncio.Event()
    p, route_gate = await waiting(
        lead,
        tmp_path,
        scripts=[scene_script(SCENE_ONE)],
        build_gates=[build],
        clock=timeline,
        pump_pace=timeline.pace,
        voiced={WAIT_PROMPT: [spoken_chunks([WAITED]), spoken_chunks(HOLD_DELTAS)]},
    )
    s = p.s
    route_gate.set()
    await s.lines.until("lead.wait_line kind=build")
    due = await long_wait_due(timeline)
    await heard(s, HOLD_CLAUSES[-1])
    early = list(s.speaker.utterances[-1])
    pending, lines = timeline.due(), s.lines.starting("lead.wait_line kind=build")
    build.set()
    await s.lines.until("turn.spoken turn_id=turn-10")
    await p.close()

    assert early == HOLD_CLAUSES
    assert pending == [due]
    assert lines == ["lead.wait_line kind=build"]
    assert s.speaker.utterances[-1][:3] == [*HOLD_CLAUSES, teach_text("clip", 1)]


async def test_the_opening_takes_no_long_wait(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path)
    timeline = Timeline()
    spoke = asyncio.Event()
    stop = asyncio.Event()
    s = lead([stop], clock=timeline, pump_pace=timeline.pace, speaker_gate=spoke)

    running = s.start()
    await asyncio.wait_for(s.speaker.held.wait(), HANG_GUARD_S)
    turn = turn_task("turn-1")
    spoke.set()
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)
    phase, timer, due = s.loop._phase, s.loop._pump_timer, timeline.due()
    end = s.loop._played_end
    timeline.advance(2 * LONG_WAIT_S)
    await s.close(stop, running)

    assert phase == "opening"
    assert timer is not None and timer.get_name() == "silence-pump"
    assert due == [end]
    assert s.loop._dispatched == 1


async def test_the_greeting_opens_no_card(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path)
    stop = asyncio.Event()
    s = lead([stop])

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert s.speaker.utterances[0][-1] == GREETED
    assert cards(s) == []


async def test_a_voice_call_stops_at_its_first_question(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path)
    stop = asyncio.Event()
    s = lead([stop], voiced={GREETING_PROMPT: [spoken_chunks(["Hi. Is it A?", " And B?"])]})

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert s.speaker.utterances[0] == [HELLO, "Hi.", "Is it A?"]
    assert "reply.cut turn_id=turn-1 chars=7" in s.lines.lines
    (greeting,) = [
        stream
        for prompt, stream in zip(s.reasoning.voiced, s.reasoning.voiced_streams, strict=True)
        if prompt.system == GREETING_PROMPT
    ]
    assert greeting.cancels == 1


async def test_a_live_reply_stops_at_its_first_question(caplog: pytest.LogCaptureFixture) -> None:
    answer = asyncio.Event()
    stop = asyncio.Event()
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    page = FakePage(log)
    reply = spoken_chunks(["answered_wrong\n", "Not quite. Is it A?", " And B?"])
    reasoning = FakeReasoning(log, [], speaker.received, turns=[reply])
    source = ScriptedSource([answer, EndOfTurn(text="two"), stop])
    loop = split_loop(log, source, speaker, reasoning, page, pump_pace=unpumped)

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await opening_done(page)
        await turn_after(source, answer, "turn-2")
        stop.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert speaker.utterances[1][:2] == ["Not quite.", "Is it A?"]
    assert "And B?" not in " ".join(speaker.utterances[1])
    assert "reply.cut turn_id=turn-2 chars=7" in session_messages(caplog)
    assert reasoning.streams[0].cancels == 1


QUICK_BITE = (
    "Maya in Austin orders a twelve dollar turkey sandwich, order four eight two, from the "
    "QuickBite server in Dallas."
)
TOLD_INTRO = "Maya in Austin placed order four eight two."
TOLD_DALLAS = "The server sits in Dallas."


def telling(sentence: str) -> list[str]:
    return ["answered_wrong\n", f"{sentence} ", *probe_reply("answered_wrong")[1:]]


async def test_the_told_list_lasts_the_lesson(lead: MakeLead, tmp_path: Path) -> None:
    replies = [
        [f"{TOLD_INTRO} ", asked_text("advantage")],
        telling("Order four eight two came back in twelve minutes."),
        telling(TOLD_DALLAS),
        probe_reply("answered_wrong"),
        probe_reply("answered_wrong"),
        probe_reply("answered_right"),
    ]
    p = await probing(
        lead,
        tmp_path,
        *(told(f"answer {n}") for n in range(12)),
        replies=replies,
        example=QUICK_BITE,
    )
    for n in range(13):
        await p.turn(n)
    await p.close()

    voice = p.s.voice()
    assert len(voice) == 13
    assert "Already told this lesson: nothing yet." in voice[0].user_text.splitlines()
    for prompt in voice[1:]:
        assert prompt.user_text.splitlines().count(f"- {TOLD_INTRO}") == 1
    last = voice[12].user_text.splitlines()
    start = last.index("Already told this lesson:")
    assert last[start + 1 : start + 6] == [
        f"- {TOLD_INTRO}",
        f"- {TOLD_DALLAS}",
        "Told details, never attached again: Austin; Dallas.",
        "The protagonist is Maya, the one name of the example that may be said again.",
        f"Told numbers: four eight two. {TOLD_NUMBERS}",
    ]
    assert not [line for line in last if "came back" in line and line.startswith("- ")]
    assert p.s.lines.starting("example.told") == [
        "example.told turn_id=turn-2 n=1",
        "example.told turn_id=turn-2 n=2",
        "example.told turn_id=turn-4 n=3",
    ]
    assert p.s.lines.starting("example.retold") == ["example.retold turn_id=turn-3 n=1"]


async def test_a_probe_score_carries_the_told_details(lead: MakeLead, tmp_path: Path) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        replies=[[f"{TOLD_INTRO} ", asked_text("policy")], probe_reply("answered_right")],
        example=QUICK_BITE,
    )
    await p.turn(0)
    await p.turn(1)
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    await p.close()

    assert p.s.lines.starting("example.told") == [
        "example.told turn_id=turn-2 n=1",
        "example.told turn_id=turn-2 n=2",
    ]
    told_details = [item["told"] for item in scored_items(p.s)]
    assert told_details == [["Austin", "four eight two"]] * 3


async def test_probe_answer_passes_the_put_to_the_reply_and_the_scorer(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        replies=[intro_reply("policy"), probe_reply("answered_right")],
    )
    await p.turn(0)
    await p.turn(1)
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    await p.close()

    put = f"{INTRO_CLAUSE} {asked_text('policy')}"
    assert "question.asked turn_id=turn-2 kind=probe key=policy:explain" in p.s.lines.lines
    (probe,) = [prompt for prompt in p.s.voice() if prompt.system == PROBE_PROMPT]
    lines = probe.user_text.splitlines()
    at = lines.index(PUT_HEADING)
    assert lines[at - 1].endswith(asked_text("policy"))
    assert lines[at + 1 :][:2] == [f"- {put}", "What a full answer covers:"]
    assert [item["put"] for item in scored_items(p.s)] == [[put]] * 3


async def test_a_probe_hint_is_not_passed_as_a_put(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        told(FIRST_ANSWER),
        replies=[intro_reply("policy"), probe_reply("answered_right")],
        clock=timeline,
        pump_pace=timeline.pace,
    )
    await p.turn(0)
    await fire_pump(p.s.loop, timeline, "turn-3")
    await turn_after(p.s.source, p.gates[1], "turn-4")
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    await p.close()

    put = f"{INTRO_CLAUSE} {asked_text('policy')}"
    hint = "".join(HINTED)
    assert "question.asked turn_id=turn-3 kind=hint key=policy:explain" in p.s.lines.lines
    assert p.s.loop._put_on["policy:explain"] == [put, hint]
    (probe,) = [prompt for prompt in p.s.voice() if prompt.system == PROBE_PROMPT]
    lines = probe.user_text.splitlines()
    at = lines.index(PUT_HEADING)
    assert lines[at + 1 :][:2] == [f"- {put}", "What a full answer covers:"]
    assert [item["put"] for item in scored_items(p.s)] == [[put]] * 3
    assert all(item["answer"].startswith(f"{HINT_GIVEN}{hint}") for item in scored_items(p.s))


async def reasked_probing(lead: MakeLead, state_dir: Path, label: str) -> Lead:
    timeline = Timeline()
    p = await probing(
        lead,
        state_dir,
        told("I don't follow"),
        told(FIRST_ANSWER),
        replies=[intro_reply("policy"), probe_reply(label, PLAINER), probe_reply("answered_right")],
        voiced={ASK_PROMPT: [spoken_chunks([PLAINER]), spoken_chunks(HINTED)]},
        clock=timeline,
        pump_pace=timeline.pace,
    )
    await p.turn(0)
    await p.turn(1)
    await fire_pump(p.s.loop, timeline, "turn-4")
    await turn_after(p.s.source, p.gates[2], "turn-5")
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    await p.close()
    return p.s


def assert_only_the_put_is_asked(s: Lead, label: str) -> None:
    put = f"{INTRO_CLAUSE} {asked_text('policy')}"
    taught = "".join(probe_reply(label, PLAINER)[1:])
    hint = "".join(HINTED)
    assert f"probe.label idea=policy label={label} fast=False" in s.lines.lines
    assert s.loop._put_on["policy:explain"] == [put, taught, hint]
    first, second = asked_kind(s, "hint")
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('put_again', ())])}"
    assert s.lines.starting("said.cut") == ["said.cut turn_id=hint-4 kind=put_again"]
    _, answered = [prompt for prompt in s.voice() if prompt.system == PROBE_PROMPT]
    lines = answered.user_text.splitlines()
    at = lines.index(PUT_HEADING)
    assert lines[at + 1 :][:2] == [f"- {put}", "What a full answer covers:"]
    assert [item["put"] for item in scored_items(s)] == [[put]] * 3


async def test_a_probe_reput_card_gets_back_a_dropped_mark(lead: MakeLead, tmp_path: Path) -> None:
    timeline = Timeline()
    p = await probing(
        lead,
        tmp_path,
        told("I don't follow"),
        told(FIRST_ANSWER),
        replies=[
            intro_reply("policy"),
            probe_reply("lost", "What is the robot choosing between."),
            probe_reply("answered_right"),
        ],
        voiced={ASK_PROMPT: [spoken_chunks(HINTED)]},
        clock=timeline,
        pump_pace=timeline.pace,
    )
    await p.turn(0)
    await p.turn(1)
    reput = [text for _, text in cards(p.s) if text is not None]
    await fire_pump(p.s.loop, timeline, "turn-4")
    await turn_after(p.s.source, p.gates[2], "turn-5")
    await asyncio.wait_for(p.s.reasoning.sided(SCORE_TOOL, 3), HANG_GUARD_S)
    await p.close()

    assert reput[-1] == "What is the robot choosing between?"


async def test_a_lost_reply_is_not_a_put_for_the_answer(lead: MakeLead, tmp_path: Path) -> None:
    s = await reasked_probing(lead, tmp_path, "lost")

    assert_only_the_put_is_asked(s, "lost")


async def test_a_reask_reply_is_not_a_put_for_the_answer(lead: MakeLead, tmp_path: Path) -> None:
    s = await reasked_probing(lead, tmp_path, "side_question")

    assert_only_the_put_is_asked(s, "side_question")


async def test_a_retold_place_is_cut_before_it_is_spoken(lead: MakeLead, tmp_path: Path) -> None:
    replies = [
        ["Maya in Austin placed an order. ", asked_text("advantage")],
        ["answered_wrong\n", "The order leaves Austin."],
        probe_reply("answered_wrong"),
        probe_reply("answered_right"),
    ]
    p = await probing(
        lead,
        tmp_path,
        *(told(f"answer {n}") for n in range(2)),
        replies=replies,
        example=QUICK_BITE,
    )
    for n in range(3):
        await p.turn(n)
    await p.close()

    s = p.s
    first, second, _ = [prompt for prompt in s.voice() if prompt.system == PROBE_PROMPT]
    assert second.user_text == f"{first.user_text}\n\n{cut_line([('retold', ('Austin',))])}"
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-3 kind=retold terms=Austin"]
    assert not [text for text in s.said() if "leaves Austin" in text]
    assert s.speaker.utterances[2][:2] == REACTION_CLAUSES
    assert s.lines.starting("example.told") == ["example.told turn_id=turn-2 n=1"]
    assert s.lines.starting("example.retold") == []


RIGHT_TOLD = "Rover goes right with 0.3. "
RIGHT_STATED = "Going right 0.3 of the time keeps it exploring. "
RIGHT_ASKED = "With 0.3 to the right, why does the return count later rewards?"
RIGHT_CARRIED = ["It goes right with 0.3 so it keeps exploring."]


async def weighed(lead: MakeLead, state_dir: Path, answered: list[str], due: list[str]) -> Lead:
    p = await probing(
        lead,
        state_dir,
        told(FIRST_ANSWER),
        replies=[
            [RIGHT_TOLD, asked_text("policy")],
            ["answered_right\n", RIGHT_STATED, RIGHT_ASKED],
        ],
    )
    await p.turn(0)
    for idea in p.s.loop._probe.view.ideas:
        idea.explain.expects = answered if idea.id == "policy" else due
    await p.turn(1)
    await p.close()
    return p.s


async def test_a_probe_reply_weighs_its_statements_by_the_answer_and_its_question_by_the_next(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await weighed(lead, tmp_path, RIGHT_CARRIED, ["An action can pay off later."])

    assert "example.told turn_id=turn-2 n=1" in s.lines.lines
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-3 kind=retold terms=0.3"]
    assert s.speaker.utterances[2][0] == RIGHT_STATED.strip()
    assert not [text for text in s.said() if "With 0.3" in text]

    s = await weighed(lead, tmp_path / "next", ["It keeps exploring."], RIGHT_CARRIED)

    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-3 kind=retold terms=0.3"]
    assert s.speaker.utterances[2] == clauses(RIGHT_ASKED)


JUNCTION = "Rover stands at the junction. "
RETOLD_ASK = "At the junction, what does policy do at step 1?"
CHECKED_FIRST = lead_scene("policy", {1: "check", 2: "predict", 3: "explain_back"}, 3)


async def lost_with_a_script(
    lead: MakeLead,
    state_dir: Path,
    opening: str,
    *later: list[InputEvent],
    **update: object,
) -> Probing:
    order = ["policy", "returns", "advantage", "ratio", "baseline", "trust", "clip", "ppo"]
    route = [RouteEntry(idea=idea, depth="brief") for idea in order]
    chunks: list[dict[str, object]] = []
    for n in (1, 2, 3):
        ask = opening if n == 1 else ask_text("policy", n)
        chunks.append({"step": n, "question": True, "text": ask})
        chunks.append({"step": n, "question": False, "text": teach_text("policy", n)})
    return await probing(
        lead,
        state_dir,
        told("I don't follow"),
        told("still lost, sorry"),
        *later,
        replies=[LEAD_DELTAS, ["lost\n", JUNCTION, PLAINER], probe_reply("lost")],
        side={ROUTE_TOOL: [route_reply(route, CHECKED_FIRST)]},
        scripts=[tool_reply(SCRIPT_TOOL, {"chunks": chunks})],
        **update,
    )


async def scripted_after_lost(
    lead: MakeLead, state_dir: Path, opening: str, told_too: Sequence[str] = (), **update: object
) -> Lead:
    p = await lost_with_a_script(lead, state_dir, opening, **update)
    p.s.loop._told.details.extend(told_too)
    for n in range(3):
        await p.turn(n)
    await p.s.lines.until("turn.spoken turn_id=turn-5")
    await p.close()
    return p.s


def rewrites_of(reasoning: FakeReasoning) -> list[TurnPrompt]:
    return [prompt for prompt in reasoning.voiced if prompt.system == REWRITE_PROMPT]


class Rewritten(typing.NamedTuple):
    log: list[tuple[str, object]]
    reasoning: FakeReasoning
    messages: list[str]

    def captions(self) -> list[str]:
        return [str(caption["text"]) for caption in sent(self.log, "caption")]

    def said_cuts(self) -> list[str]:
        return [m for m in self.messages if m.startswith("said.cut")]

    def outcomes(self) -> list[str]:
        found = [REWRITE_LINE.fullmatch(message) for message in self.messages]
        return [match.group(1) for match in found if match is not None]


REWRITE_LINE = re.compile(r"said\.rewrite turn_id=turn-1 outcome=(rewritten|kept) ms=\d+")
JUNCTION_LINE = "The junction is where Rover turns."
DOLLARS_LINE = "Suppose each cup now pays less than four dollars a cup."


async def watched_rewrite(
    caplog: pytest.LogCaptureFixture,
    rewrite: list[TurnChunk],
    chunk: str = JUNCTION_LINE,
    term: str = "junction",
    told_line: str = "Rover stands at the junction.",
    ran_out: bool = False,
    raises: BaseException | None = None,
) -> Rewritten:
    log: list[tuple[str, object]] = []
    speaker = FakeSpeaker(log)
    loop = watched_loop(log, speaker, FakePage(log))
    reasoning = typing.cast(FakeReasoning, loop._reasoning)
    reasoning._voiced[REWRITE_PROMPT] = deque([rewrite])
    reasoning._voiced_ran_out[REWRITE_PROMPT] = deque([ran_out])
    if raises is not None:
        reasoning.voiced_raises[REWRITE_PROMPT] = raises
    loop._terms = [term]
    loop._tell("turn-0", told_line)
    ratio = list(WATCHED_SCRIPTS["ratio"])
    ratio[1] = ratio[1].model_copy(update={"text": chunk})
    loop._lesson.scripts = {**WATCHED_SCRIPTS, "ratio": ratio}

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        await asyncio.wait_for(loop.run(), HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)
    return Rewritten(log, reasoning, session_messages(caplog))


async def test_a_retold_sentence_in_a_scripted_chunk_is_rewritten_and_its_cue_kept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    run = await watched_rewrite(caplog, spoken_chunks([REWRITTEN]))

    assert run.said_cuts() == ["said.cut turn_id=turn-1 kind=retold terms=junction"]
    assert run.outcomes() == ["rewritten"]
    assert REWRITTEN in run.captions()
    assert not [caption for caption in run.captions() if "junction" in caption]
    cues = sent(run.log, "lesson.cue")
    assert [cue["tag"] for cue in cues] == [scene_cue(1, "ratio"), step_cue(2), step_cue(3)]
    (asked,) = rewrites_of(run.reasoning)
    lines = asked.user_text.splitlines()
    assert f"The chunk it sits in: {JUNCTION_LINE}" in lines
    assert lines[-1] == cut_line([("retold", ("junction",))])


async def test_a_rewrite_cut_again_keeps_the_original(caplog: pytest.LogCaptureFixture) -> None:
    run = await watched_rewrite(caplog, spoken_chunks(["The junction is the turning point."]))

    assert JUNCTION_LINE in run.captions()
    assert "The junction is the turning point." not in run.captions()
    assert len(rewrites_of(run.reasoning)) == 1
    assert run.outcomes() == ["kept"]


async def test_an_empty_rewrite_keeps_the_original(caplog: pytest.LogCaptureFixture) -> None:
    run = await watched_rewrite(caplog, [])

    assert JUNCTION_LINE in run.captions()
    assert len(rewrites_of(run.reasoning)) == 1
    assert run.outcomes() == ["kept"]


async def test_a_rewrite_that_ran_out_keeps_the_original(caplog: pytest.LogCaptureFixture) -> None:
    run = await watched_rewrite(caplog, spoken_chunks(["Rover turns there."]), ran_out=True)

    assert JUNCTION_LINE in run.captions()
    assert REWRITTEN not in run.captions()
    assert run.outcomes() == ["kept"]


async def test_an_upstream_error_on_a_rewrite_keeps_the_original(
    caplog: pytest.LogCaptureFixture,
) -> None:
    run = await watched_rewrite(caplog, spoken_chunks(["Rover turns"]), raises=UPSTREAM)

    assert JUNCTION_LINE in run.captions()
    assert not [caption for caption in run.captions() if caption == "Rover turns"]
    assert len(rewrites_of(run.reasoning)) == 1
    assert run.outcomes() == ["kept"]
    assert "said.rewrite_failed turn_id=turn-1 error=APIError" in run.messages


async def test_a_stand_in_rewrite_keeps_the_original(caplog: pytest.LogCaptureFixture) -> None:
    stand_in = "The first thing is where Rover turns."
    run = await watched_rewrite(caplog, spoken_chunks([stand_in]))

    assert stand_in not in run.captions()
    assert JUNCTION_LINE in run.captions()
    assert len(rewrites_of(run.reasoning)) == 1


async def test_a_rewrite_about_the_screen_keeps_the_original(
    caplog: pytest.LogCaptureFixture,
) -> None:
    screen = "Look at the turn Rover takes."
    run = await watched_rewrite(caplog, spoken_chunks([screen]))

    assert screen not in run.captions()
    assert JUNCTION_LINE in run.captions()


async def test_a_rewrite_that_adds_a_number_keeps_the_original(
    caplog: pytest.LogCaptureFixture,
) -> None:
    worse = "Suppose one cup pays five dollars, not four dollars."
    run = await watched_rewrite(
        caplog,
        spoken_chunks([worse]),
        chunk=DOLLARS_LINE,
        term="four dollars",
        told_line="Each cup pays Maya four dollars.",
    )

    assert retold(worse, ["four dollars"]) == []
    assert run.said_cuts() == ["said.cut turn_id=turn-1 kind=retold terms=four dollars"]
    assert DOLLARS_LINE in run.captions()
    assert worse not in run.captions()
    assert len(rewrites_of(run.reasoning)) == 1


async def test_a_statement_rewritten_as_a_question_keeps_the_original(
    caplog: pytest.LogCaptureFixture,
) -> None:
    run = await watched_rewrite(caplog, spoken_chunks(["Where does Rover turn?"]))

    assert "Where does Rover turn?" not in run.captions()
    assert JUNCTION_LINE in run.captions()


async def test_a_rewrite_keeps_the_gap_to_the_sentence_after_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    run = await watched_rewrite(
        caplog, spoken_chunks([REWRITTEN]), chunk=f"{JUNCTION_LINE} It speeds up after."
    )

    captions = run.captions()
    assert captions[captions.index(REWRITTEN) + 1] == "It speeds up after."


async def test_a_filler_sentence_in_a_scripted_chunk_is_dropped(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await scripted_after_lost(lead, tmp_path, f"Take your time here. {ask_text('policy', 1)}")

    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-5 kind=filler"]
    assert not [text for text in s.said() if "your time" in text]
    assert s.speaker.utterances[-1] == [ask_text("policy", 1)]
    assert rewrites_of(s.reasoning) == []


async def test_a_retold_scripted_question_is_rewritten_with_one_marker(
    lead: MakeLead, tmp_path: Path
) -> None:
    rewrite = ask_text("policy", 1)
    s = await scripted_after_lost(
        lead, tmp_path, RETOLD_ASK, voiced={REWRITE_PROMPT: [spoken_chunks([rewrite])]}
    )

    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-5 kind=retold terms=junction"]
    assert s.speaker.utterances[-1] == clauses(rewrite)
    (asked,) = rewrites_of(s.reasoning)
    lines = asked.user_text.splitlines()
    assert f"The sentence to write again: {RETOLD_ASK}" in lines
    assert lines[-1] == cut_line([("retold", ("junction",))])
    systems = [prompt.system for prompt in s.reasoning.voiced]
    assert ASK_PROMPT not in systems[systems.index(REWRITE_PROMPT) :]
    assert [text for _, text in cards(s) if text in (RETOLD_ASK, rewrite)] == [rewrite]
    assert s.lines.starting("question.asked turn_id=turn-5") == [
        "question.asked turn_id=turn-5 kind=check key=policy:1"
    ]
    assert s.loop._lesson.asking() == ("policy", 1)


async def test_a_question_rewritten_as_a_statement_keeps_the_question(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = await scripted_after_lost(
        lead, tmp_path, RETOLD_ASK, voiced={REWRITE_PROMPT: [spoken_chunks(["Rover turns there."])]}
    )

    assert s.speaker.utterances[-1] == clauses(RETOLD_ASK)
    assert len(rewrites_of(s.reasoning)) == 1
    systems = [prompt.system for prompt in s.reasoning.voiced]
    assert ASK_PROMPT not in systems[systems.index(REWRITE_PROMPT) :]
    assert s.lines.starting("question.asked turn_id=turn-5") == [
        "question.asked turn_id=turn-5 kind=check key=policy:1"
    ]


async def test_a_retold_premise_is_rewritten_ahead_of_its_kept_question(
    lead: MakeLead, tmp_path: Path
) -> None:
    question = "Would Maya still stock eighty cups, or stock fewer?"
    rewrite = "Suppose each cup now pays less than before."
    s = await scripted_after_lost(
        lead,
        tmp_path,
        f"{DOLLARS_LINE} {question}",
        told_too=["four dollars"],
        voiced={REWRITE_PROMPT: [spoken_chunks([rewrite])]},
    )

    assert s.lines.starting("said.cut") == [
        "said.cut turn_id=turn-5 kind=retold terms=four dollars"
    ]
    assert s.speaker.utterances[-1] == [rewrite, question]
    assert len(rewrites_of(s.reasoning)) == 1
    systems = [prompt.system for prompt in s.reasoning.voiced]
    assert ASK_PROMPT not in systems[systems.index(REWRITE_PROMPT) :]
    assert s.lines.starting("question.asked turn_id=turn-5") == [
        "question.asked turn_id=turn-5 kind=check key=policy:1"
    ]


async def test_a_filler_scripted_question_is_put_live_with_one_marker(
    lead: MakeLead, tmp_path: Path
) -> None:
    filler = "Take your time, what does policy do at step 1?"
    s = await scripted_after_lost(lead, tmp_path, filler)

    step = CHECKED_FIRST.steps[0].ask
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-5 kind=filler"]
    assert s.speaker.utterances[-1] == clauses(step)
    *_, asked = [prompt for prompt in s.reasoning.voiced if prompt.system == ASK_PROMPT]
    lines = asked.user_text.splitlines()
    assert ASK_KINDS["again"] in lines and f"Pending question: {step}" in lines
    assert lines[-1] == cut_line([("filler", ())])
    assert rewrites_of(s.reasoning) == []
    assert [text for _, text in cards(s) if text in (filler, step)] == [step]
    assert s.lines.starting("question.asked turn_id=turn-5") == [
        "question.asked turn_id=turn-5 kind=check key=policy:1"
    ]
    assert s.loop._lesson.asking() == ("policy", 1)


async def test_chunks_ahead_of_a_rewrite_play_while_it_is_held(
    caplog: pytest.LogCaptureFixture,
) -> None:
    earlier = said("ratio", 1)
    rewrite = "Where does the ratio sit?"
    log: list[tuple[str, object]] = []
    speaker = UnplayedSpeaker(log, earlier[-1])
    gate = asyncio.Event()
    reasoning = FakeReasoning(
        log,
        [],
        speaker.received,
        turns=[spoken_chunks(["go_on"])],
        voiced={REWRITE_PROMPT: [spoken_chunks([rewrite])]},
        voiced_gates={REWRITE_PROMPT: [gate]},
    )
    loop = concept_loop(log, SerialSource([CONCEPT_TEXT]), speaker, reasoning, None, FakePage(log))
    adopt_built(loop, LESSON)
    loop._terms = ["junction"]
    loop._tell("turn-0", "Rover stands at the junction.")
    ratio = [
        chunk.model_copy(update={"text": "At the junction, where does the ratio sit?"})
        if chunk.question
        else chunk
        for chunk in SCRIPTS["ratio"]
    ]
    loop._lesson.scripts = {**SCRIPTS, "ratio": ratio}

    with caplog.at_level(logging.INFO, logger="tutor.session"):
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
        await asyncio.wait_for(reasoning.voicing(1), HANG_GUARD_S)
        await asyncio.wait_for(reasoning.voiced_streams[0].held.wait(), HANG_GUARD_S)
        held = list(speaker.utterances[-1])
        asked_while_held = [m for m in session_messages(caplog) if m.startswith("question.asked")]
        speaker.release.set()
        gate.set()
        await asyncio.wait_for(running, HANG_GUARD_S)
        await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert held == earlier
    assert asked_while_held == []
    assert speaker.utterances[-1] == [*earlier, rewrite]
    assert len([m for m in session_messages(caplog) if m.startswith("question.asked")]) == 1


async def test_barge_in_during_a_rewrite_closes_its_stream_and_takes_the_next_turn(
    lead: MakeLead, tmp_path: Path
) -> None:
    gate = asyncio.Event()
    rewrite = ask_text("policy", 1)
    p = await lost_with_a_script(
        lead,
        tmp_path,
        RETOLD_ASK,
        quick(BARGE_WORDS),
        voiced={REWRITE_PROMPT: [spoken_chunks(["Held back."]), spoken_chunks([rewrite])]},
        voiced_gates={REWRITE_PROMPT: [gate, None]},
    )
    s = p.s
    for n in range(3):
        await p.turn(n)
    stream = await voiced_as(s, REWRITE_PROMPT, 1)
    await asyncio.wait_for(stream.held.wait(), HANG_GUARD_S)
    turn = turn_task("turn-5")

    await pull_past(s.source, p.gates[3])
    await asyncio.wait_for(asyncio.wait([turn]), HANG_GUARD_S)

    assert turn.cancelled()
    assert stream.closed
    assert stream.yielded == 0
    await s.lines.until("turn.spoken turn_id=turn-6")
    await p.close()
    assert s.lines.starting("said.rewrite turn_id=turn-5") == []
    assert s.lines.starting("question.asked turn_id=turn-5") == []
    assert s.speaker.utterances[-1][-1] == rewrite
    assert s.lines.starting("question.asked turn_id=turn-6") == [
        "question.asked turn_id=turn-6 kind=check key=policy:1"
    ]
    assert not [text for text in s.said() if "Held back." in text or RETOLD_ASK in text]


async def test_a_cut_clause_tells_nothing(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path, QUICK_BITE)
    stop = asyncio.Event()
    greeting = spoken_chunks(["Hi from Austin. Is it A?", " QuickBite is in Dallas."])
    s = lead([stop], voiced={GREETING_PROMPT: [greeting]})

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert s.speaker.utterances[0] == [HELLO, "Hi from Austin.", "Is it A?"]
    assert s.lines.starting("reply.cut turn_id=turn-1")
    assert s.loop._told.sentences == ["Hi from Austin."]
    assert s.lines.starting("example.told") == ["example.told turn_id=turn-1 n=1"]


TOLD_GREETING = "Hi from Austin."


class UnplayedSpeaker(FakeSpeaker):
    def __init__(
        self, log: list[tuple[str, object]], text: str, timings: Sequence[tuple[int, int]] = ()
    ) -> None:
        super().__init__(log, timings=timings)
        self._text = text
        self.release = asyncio.Event()

    async def speak(
        self, chunks: AsyncIterator[Chunk], on_play: OnPlay, on_spoken: OnSpoken
    ) -> None:
        async def unplayed(chunk: Chunk, lead_ms: int, audio_ms: int) -> None:
            if chunk.text == self._text:
                self.held.set()
                await self.release.wait()
            await on_spoken(chunk, lead_ms, audio_ms)

        await super().speak(chunks, on_play, unplayed)


async def test_a_term_is_told_only_once_its_clause_plays(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path, QUICK_BITE)
    stop = asyncio.Event()
    s = lead(
        [stop],
        voiced={GREETING_PROMPT: [spoken_chunks([f"{TOLD_GREETING} Is it A?"])]},
        speaker_for=lambda log: UnplayedSpeaker(log, TOLD_GREETING),
    )
    speaker = typing.cast(UnplayedSpeaker, s.speaker)

    running = s.start()
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    queued = (list(s.loop._told.details), s.lines.starting("example.told"))
    speaker.release.set()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert [chunk.text for chunk in speaker.chunks[:2]] == [HELLO, TOLD_GREETING]
    assert queued == ([], [])
    assert s.loop._told.details == ["Austin"]
    assert s.lines.starting("example.told") == ["example.told turn_id=turn-1 n=1"]
    (_, played, *_) = s.lines.starting("chunk.played turn_id=turn-1")
    assert s.lines.lines.index(played) < s.lines.lines.index("example.told turn_id=turn-1 n=1")


async def test_a_clause_cut_off_before_it_plays_tells_nothing(
    lead: MakeLead, tmp_path: Path
) -> None:
    await keep_small(tmp_path, QUICK_BITE)
    barged = asyncio.Event()
    stop = asyncio.Event()
    again = "Maya in Austin placed an order."
    s = lead(
        [barged, SpeechStarted(), EndOfTurn(text=BARGE_WORDS), stop],
        side={BACKGROUND_TOOL: [background_call()]},
        voiced={GREETING_PROMPT: [spoken_chunks([f"{TOLD_GREETING} Is it A?"])]},
        replies=[[f"{again} ", asked_text("policy")]],
        speaker_for=lambda log: UnplayedSpeaker(log, TOLD_GREETING),
    )
    speaker = typing.cast(UnplayedSpeaker, s.speaker)

    running = s.start()
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    barged.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert ("speak_cancelled", 2) in s.log
    (reply,) = s.voice()
    assert reply.system == LEAD_PROMPT
    assert "Already told this lesson: nothing yet." in reply.user_text.splitlines()
    assert s.lines.starting("said.cut") == []
    assert speaker.utterances[1][0] == again
    assert s.loop._told.sentences == [again]
    assert s.lines.starting("example.told") == ["example.told turn_id=turn-2 n=1"]


async def test_a_barge_in_before_a_clause_is_heard_untells_it(
    lead: MakeLead, tmp_path: Path
) -> None:
    await keep_small(tmp_path, QUICK_BITE)
    clock = SetClock()
    barged = asyncio.Event()
    stop = asyncio.Event()
    again = "Maya in Austin placed an order."
    s = lead(
        [barged, SpeechStarted(), EndOfTurn(text=BARGE_WORDS), stop],
        side={BACKGROUND_TOOL: [background_call()]},
        voiced={GREETING_PROMPT: [spoken_chunks([f"{TOLD_GREETING} Is it A?"])]},
        replies=[[f"{again} ", asked_text("policy")]],
        clock=clock,
        speaker_for=lambda log: FakeSpeaker(log, timings=[(0, 0), (200, 1500)]),
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    played = (list(s.loop._told.details), list(s.loop._told.sentences))
    clock.now = 1.0
    barged.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert played == (["Austin"], [TOLD_GREETING])
    (intro,) = s.voice()
    assert "Already told this lesson: nothing yet." in intro.user_text.splitlines()
    assert s.lines.starting("said.cut") == []
    assert s.speaker.utterances[1][0] == again
    assert s.loop._told.sentences == [again]
    assert s.loop._told.details == ["Austin"]
    assert s.lines.starting("example.told") == [
        "example.told turn_id=turn-1 n=1",
        "example.told turn_id=turn-2 n=1",
    ]


async def test_the_untold_line_names_its_turn(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path, QUICK_BITE)
    clock = SetClock()
    barged = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [barged, SpeechStarted(), EndOfTurn(text=BARGE_WORDS), stop],
        side={BACKGROUND_TOOL: [background_call()]},
        voiced={GREETING_PROMPT: [spoken_chunks([f"{TOLD_GREETING} Is it A?"])]},
        replies=[intro_reply("policy")],
        clock=clock,
        speaker_for=lambda log: FakeSpeaker(log, timings=[(0, 0), (200, 1500)]),
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    clock.now = 1.0
    barged.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert s.loop._told.details == []
    assert s.lines.starting("example.untold") == ["example.untold turn_id=turn-1 n=0"]


async def test_a_clause_heard_before_a_barge_in_stays_told(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path, QUICK_BITE)
    clock = SetClock()
    barged = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [barged, SpeechStarted(), EndOfTurn(text=BARGE_WORDS), stop],
        side={BACKGROUND_TOOL: [background_call()]},
        voiced={GREETING_PROMPT: [spoken_chunks([f"{TOLD_GREETING} Is it A?"])]},
        replies=[intro_reply("policy")],
        clock=clock,
        speaker_for=lambda log: FakeSpeaker(log, timings=[(0, 0), (200, 1500)]),
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    clock.now = 1.7
    barged.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    (intro,) = s.voice()
    assert f"- {TOLD_GREETING}" in intro.user_text.splitlines()
    assert s.loop._told.details == ["Austin"]
    assert s.lines.starting("example.told") == ["example.told turn_id=turn-1 n=1"]


def facts(s: Lead) -> list[dict[str, object]]:
    return sent(s.log, "example.facts")


def fact_lists(s: Lead) -> list[tuple[object, object]]:
    return [(message["facts"], message["lead_ms"]) for message in facts(s)]


async def test_a_told_detail_reaches_the_page_as_its_clause_ends(
    lead: MakeLead, tmp_path: Path
) -> None:
    await keep_small(tmp_path, QUICK_BITE)
    stop = asyncio.Event()
    s = lead(
        [stop],
        voiced={GREETING_PROMPT: [spoken_chunks([f"{TOLD_GREETING} Is it A?"])]},
        speaker_for=lambda log: FakeSpeaker(log, timings=[(0, 0), (200, 1500)]),
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert fact_lists(s) == [(["Austin"], 1700)]

    await keep_small(tmp_path / "held", QUICK_BITE)
    stop = asyncio.Event()
    s = lead(
        [stop],
        voiced={GREETING_PROMPT: [spoken_chunks([f"{TOLD_GREETING} Is it A?"])]},
        speaker_for=lambda log: UnplayedSpeaker(log, TOLD_GREETING),
        state_dir=tmp_path / "held",
    )
    speaker = typing.cast(UnplayedSpeaker, s.speaker)

    running = s.start()
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    held = fact_lists(s)
    speaker.release.set()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert held == []
    assert fact_lists(s) == [(["Austin"], 0)]


async def test_the_facts_list_holds_every_told_detail_in_order(
    lead: MakeLead, tmp_path: Path
) -> None:
    replies = [
        [f"{TOLD_INTRO} ", asked_text("advantage")],
        telling("Order four eight two came back in twelve minutes."),
        telling(TOLD_DALLAS),
        probe_reply("answered_wrong"),
        probe_reply("answered_wrong"),
        probe_reply("answered_right"),
    ]
    p = await probing(
        lead,
        tmp_path,
        *(told(f"answer {n}") for n in range(12)),
        replies=replies,
        example=QUICK_BITE,
    )
    details = []
    for n in range(13):
        await p.turn(n)
        details += p.s.loop._told.details
    await p.close()

    *earlier, last = [message["facts"] for message in facts(p.s)]
    assert last == ["Maya", "Austin", "four eight two", "Dallas"]
    assert earlier[0] == last[:3]
    assert earlier == [last[: len(each)] for each in earlier]
    assert "Dallas" in details and "Maya" not in details


async def test_the_protagonist_leaves_with_its_untold_clause(
    lead: MakeLead, tmp_path: Path
) -> None:
    await keep_small(tmp_path, QUICK_BITE)
    clock = SetClock()
    barged = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [barged, SpeechStarted(), EndOfTurn(text=BARGE_WORDS), stop],
        side={BACKGROUND_TOOL: [background_call()]},
        voiced={GREETING_PROMPT: [spoken_chunks([f"{TOLD_INTRO} Is it A?"])]},
        replies=[["Maya in Austin placed an order. ", asked_text("policy")]],
        clock=clock,
        speaker_for=lambda log: FakeSpeaker(log, timings=[(0, 0), (200, 1500)]),
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    clock.now = 1.0
    barged.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert fact_lists(s) == [
        (["Maya", "Austin", "four eight two"], 1700),
        ([], 0),
        (["Maya", "Austin"], 0),
    ]
    assert s.loop._told.details == ["Austin"]


async def test_a_protagonist_only_clause_is_untold(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path, QUICK_BITE)
    clock = SetClock()
    barged = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [barged, SpeechStarted(), EndOfTurn(text=BARGE_WORDS), stop],
        side={BACKGROUND_TOOL: [background_call()]},
        voiced={GREETING_PROMPT: [spoken_chunks(["Maya waits. Is it A?"])]},
        replies=[intro_reply("policy")],
        clock=clock,
        speaker_for=lambda log: FakeSpeaker(log, timings=[(0, 0), (200, 1500)]),
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    clock.now = 1.0
    barged.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert fact_lists(s) == [(["Maya"], 1700), ([], 0)]
    assert s.lines.starting("example.told") == []


@pytest.mark.parametrize(("barged_at", "left"), [(1.0, []), (1.7, ["Austin"])])
async def test_a_barge_in_sends_the_list_as_it_stands(
    lead: MakeLead, tmp_path: Path, barged_at: float, left: list[str]
) -> None:
    await keep_small(tmp_path, QUICK_BITE)
    clock = SetClock()
    barged = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [barged, SpeechStarted(), EndOfTurn(text=BARGE_WORDS), stop],
        side={BACKGROUND_TOOL: [background_call()]},
        voiced={GREETING_PROMPT: [spoken_chunks([f"{TOLD_GREETING} Is it A?"])]},
        replies=[intro_reply("policy")],
        clock=clock,
        speaker_for=lambda log: FakeSpeaker(log, timings=[(0, 0), (200, 1500)]),
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    clock.now = barged_at
    barged.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert fact_lists(s) == [(["Austin"], 1700), (left, 0)]


async def test_a_term_the_map_does_not_list_sends_no_fact(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path, QUICK_BITE, details=["Maya", "Austin"])
    stop = asyncio.Event()
    greeting = f"{TOLD_GREETING} {TOLD_DALLAS} Is it A?"
    s = lead([stop], voiced={GREETING_PROMPT: [spoken_chunks([greeting])]})

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert s.loop._told.details == ["Austin", "Dallas"]
    assert fact_lists(s) == [(["Austin"], 0)]


class FactRefusingRegistry(FakeRegistry):
    def __init__(self, log: list[tuple[str, object]]) -> None:
        super().__init__(log)
        self.asked: list[tuple[str, str]] = []

    def verify_chunk(self, turn_id: str, text: str, source: str = "model") -> GroundingVerdict:
        if source != "fact":
            return GroundingVerdict(ok=True)
        self.asked.append((turn_id, text))
        return GroundingVerdict(ok=False, ungrounded=[Position(path="quickbite.py", line=1)])


async def test_a_fact_the_registry_refuses_is_left_out(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path, QUICK_BITE)
    stop = asyncio.Event()
    s = lead(
        [stop],
        voiced={GREETING_PROMPT: [spoken_chunks([f"{TOLD_GREETING} Is it A?"])]},
        speaker_for=lambda log: FakeSpeaker(log, timings=[(0, 0), (200, 1500)]),
        registry_for=FactRefusingRegistry,
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)

    assert fact_lists(s) == []
    assert s.lines.starting("fact.refused") == ["fact.refused turn_id=turn-1"]
    assert s.loop._told.details == ["Austin"]


async def test_a_fact_is_put_to_the_registry_once(lead: MakeLead, tmp_path: Path) -> None:
    await keep_small(tmp_path, QUICK_BITE)
    clock = SetClock()
    barged = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [barged, SpeechStarted(), EndOfTurn(text=BARGE_WORDS), stop],
        side={BACKGROUND_TOOL: [background_call()]},
        voiced={GREETING_PROMPT: [spoken_chunks([f"{TOLD_INTRO} Is it A?"])]},
        replies=[["Maya waits for it. ", asked_text("policy")]],
        clock=clock,
        speaker_for=lambda log: FakeSpeaker(log, timings=[(0, 0), (200, 1500)]),
        registry_for=FactRefusingRegistry,
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    clock.now = 1.7
    barged.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    registry = typing.cast(FactRefusingRegistry, s.loop._registry)
    assert registry.asked == [
        ("turn-1", "Maya"),
        ("turn-1", "Austin"),
        ("turn-1", "four eight two"),
    ]
    assert s.lines.starting("fact.refused") == ["fact.refused turn_id=turn-1"] * 3
    assert fact_lists(s) == [([], 0)]
    assert s.speaker.utterances[1][0] == "Maya waits for it."


async def test_the_facts_list_stops_at_what_the_wire_holds(lead: MakeLead, tmp_path: Path) -> None:
    example = (
        "Maya rings Abe, Bea, Cal, Dee, Eli, Fay, Gil, Hal, Ida, Jon, Kai, Lea, Moe, Ned, Ola, "
        "Pia, Quin, Rex, Sal, Ted, Uma, Vic, Wyn, Xan, Yul, Zed, Ava, Ben, Cy, Dov."
    )
    _, *names = example_terms(example)
    await keep_small(tmp_path, example, details=names)
    barged = asyncio.Event()
    stop = asyncio.Event()
    s = lead(
        [barged, SpeechStarted(), EndOfTurn(text=BARGE_WORDS), stop],
        side={BACKGROUND_TOOL: [background_call()]},
        voiced={GREETING_PROMPT: [spoken_chunks([f"{example} Is it A?"])]},
        replies=[intro_reply("policy")],
    )

    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    barged.set()
    await s.lines.until("turn.spoken turn_id=turn-2")
    await s.close(stop, running)

    assert s.loop._told.details == names and len(names) == 30
    assert [message["facts"] for message in facts(s)[-2:]] == [["Maya", *names[:29]]] * 2


async def test_the_script_input_names_the_ideas_done_with(lead: MakeLead, tmp_path: Path) -> None:
    p = await committing(
        lead,
        tmp_path,
        routes=[check_route()] * 2,
        route_gates=[None, asyncio.Event()],
        scripts=[scene_script(CHECK_SCENE)],
    )
    s = p.s
    await s.lines.until("commit.result start=clip")
    with line_seen("script.written scene_id=clip", "tutor.script") as written:
        await trust_turn(p)
        await asyncio.wait_for(written.wait(), HANG_GUARD_S)
    await p.close()

    (prompt,) = s.reasoning.script_prompts
    lines = prompt.user_text.splitlines()
    (previous,) = [n for n, line in enumerate(lines) if line.startswith("Previous scene: ")]
    done = lines[lines.index(DONE_HEADING) + 1 : previous]
    solid = [r.idea for r in s.loop._probe.report().results if r.result == "solid"]
    assert solid and done == [
        f"- {idea.title}: {idea.explain.text}" for idea in VIEW.ideas if idea.id in solid
    ]


async def test_a_question_answered_in_the_lesson_is_done_for_later_scripts(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await checking(lead, tmp_path, ("it clips at the edge", "answered_right"))
    s = p.s
    question = s.loop._asks[CHECK_ASK].question.text
    before = s.loop._done()
    await answer(p, 0)
    right = s.loop._done()
    await p.close()

    assert question not in before
    assert right[-1] == question
    assert right.count(question) == 1

    wrong = [(f"try {n}", "answered_wrong") for n in range(3)]
    p = await checking(lead, tmp_path / "revealed", *wrong)
    s = p.s
    seen = []
    for k in range(3):
        await answer(p, k)
        seen.append((s.loop._asks[CHECK_ASK].ladder.rung, question in s.loop._done()))
    await p.close()

    assert seen == [("hint", False), ("prompt", False), ("reveal", True)]


RATE = "one in a hundred"
POSITIVE = "Mara got a positive. "
RATE_ASKED = "Why does her one in a hundred start keep it low?"
RATE_CUT = cut_line([("retold", (RATE,))])
HI = "Hi, today is PPO."


async def greeted_with(
    lead: MakeLead, state_dir: Path, greeting: list[str], *passes: list[str]
) -> Lead:
    await keep_small(state_dir)
    stop = asyncio.Event()
    s = lead(
        [stop],
        state_dir=state_dir,
        voiced={
            GREETING_PROMPT: [spoken_chunks(greeting)],
            ASK_PROMPT: [spoken_chunks(said) for said in passes],
        },
    )
    s.loop._told.details.append(RATE)
    running = s.start()
    await s.lines.until("turn.spoken turn_id=turn-1")
    await s.close(stop, running)
    return s


def follow_passes(s: Lead) -> list[TurnPrompt]:
    return [prompt for prompt in s.reasoning.voiced if prompt.system == ASK_PROMPT]


def last_part(prompt: TurnPrompt) -> str:
    return prompt.user_text.rsplit("\n\n", 1)[-1]


async def test_voice_returns_its_cuts(lead: MakeLead) -> None:
    s = lead([], voiced={ASK_PROMPT: [spoken_chunks([POSITIVE, RATE_ASKED])]})
    s.loop._told.details.append(RATE)
    prompt = TurnPrompt(system=ASK_PROMPT, user_text="Subject: PPO\nKind: again.")

    said, cut = await asyncio.wait_for(
        s.loop._voice("turn-1", prompt, asyncio.Queue()), HANG_GUARD_S
    )
    await asyncio.wait_for(s.loop.aclose(), HANG_GUARD_S)

    assert said == POSITIVE
    assert cut == [("retold", (RATE,))]
    assert s.lines.starting("said.cut") == [f"said.cut turn_id=turn-1 kind=retold terms={RATE}"]
    assert len(s.reasoning.voiced) == 1


ROMA_KEPT = "Roma drinks little on hot days. "
ROMA_FRAGMENT = "Picture Roma going without anything to drink when the day"
ROMA_FINISHED = 'Her mother tells her, "Drink before you go out."'
ROMA_ASKED = "What do you predict happens to Roma by evening?"
RAN_OUT_CUT = cut_line([("unfinished", ())])


async def voiced_alone(
    lead: MakeLead, said: list[str], ran_out: bool, captions: CaptionLog | None = None
) -> tuple[Lead, str, list[Cut], list[str]]:
    s = lead([], voiced={ASK_PROMPT: [spoken_chunks(said)]}, voiced_ran_out={ASK_PROMPT: [ran_out]})
    s.loop._captions = captions
    prompt = TurnPrompt(system=ASK_PROMPT, user_text="Subject: PPO\nKind: again.")
    queue: asyncio.Queue[object] = asyncio.Queue()

    line, cut = await asyncio.wait_for(s.loop._voice("turn-1", prompt, queue), HANG_GUARD_S)
    await asyncio.wait_for(s.loop.aclose(), HANG_GUARD_S)
    if captions is not None:
        await captions.aclose()
    queued = [queue.get_nowait() for _ in range(queue.qsize())]
    return s, line, cut, [item for item in queued if isinstance(item, str)]


async def test_a_run_out_line_never_speaks_its_unfinished_sentence(lead: MakeLead) -> None:
    s, said, cut, queued = await voiced_alone(lead, [ROMA_KEPT, ROMA_FRAGMENT], ran_out=True)

    assert said == ROMA_KEPT
    assert queued == [ROMA_KEPT]
    assert cut == [("unfinished", ())]
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-1 kind=unfinished"]
    assert len(s.reasoning.voiced) == 1


async def test_a_dropped_unfinished_sentence_is_logged_beside_saved_captions(
    lead: MakeLead, tmp_path: Path
) -> None:
    captions = CaptionLog(tmp_path / "captions.jsonl")
    s, said, _, _ = await voiced_alone(lead, [ROMA_KEPT, ROMA_FRAGMENT], True, captions)

    assert said == ROMA_KEPT
    assert s.lines.starting("said.cut") == [
        f"said.cut turn_id=turn-1 kind=unfinished text={ROMA_FRAGMENT!r}"
    ]


async def test_a_run_out_line_that_finished_its_sentence_is_spoken_whole(lead: MakeLead) -> None:
    s, said, cut, queued = await voiced_alone(lead, [ROMA_KEPT, ROMA_FINISHED], ran_out=True)

    assert said == f"{ROMA_KEPT}{ROMA_FINISHED}"
    assert queued == [ROMA_KEPT, ROMA_FINISHED]
    assert cut == []
    assert s.lines.starting("said.cut") == []


async def test_a_line_that_did_not_run_out_speaks_its_unfinished_tail(lead: MakeLead) -> None:
    s, said, cut, queued = await voiced_alone(lead, [ROMA_KEPT, ROMA_FRAGMENT], ran_out=False)

    assert said == f"{ROMA_KEPT}{ROMA_FRAGMENT}"
    assert queued == [ROMA_KEPT, ROMA_FRAGMENT]
    assert cut == []
    assert s.lines.starting("said.cut") == []


async def test_a_predict_ask_that_ran_out_mid_sentence_is_retried_with_its_cut(
    lead: MakeLead,
) -> None:
    s = lead(
        [],
        voiced={ASK_PROMPT: [spoken_chunks([ROMA_FRAGMENT]), spoken_chunks([ROMA_ASKED])]},
        voiced_ran_out={ASK_PROMPT: [True, False]},
    )
    queue: asyncio.Queue[object] = asyncio.Queue()

    told = await asyncio.wait_for(s.loop._ask_step("turn-1", SCENE_ONE, 1, "", queue), HANG_GUARD_S)
    await asyncio.wait_for(s.loop.aclose(), HANG_GUARD_S)
    queued = [queue.get_nowait() for _ in range(queue.qsize())]

    first, retry = s.reasoning.voiced
    assert ASK_KINDS["predict"] in first.user_text.splitlines()
    assert retry.user_text == f"{first.user_text}\n\n{RAN_OUT_CUT}"
    assert told == ROMA_ASKED
    assert [item for item in queued if isinstance(item, str)] == [ROMA_ASKED]
    assert s.lines.starting("said.cut") == ["said.cut turn_id=turn-1 kind=unfinished"]
    assert s.lines.starting("reply.followed turn_id=turn-1") == [
        "reply.followed turn_id=turn-1 n=1"
    ]


async def test_follow_pass_is_told_what_the_last_pass_cut(lead: MakeLead, tmp_path: Path) -> None:
    s = await greeted_with(lead, tmp_path, [HI], [POSITIVE, RATE_ASKED], VOICED[ASK_PROMPT])

    first, second = follow_passes(s)
    assert RATE not in first.user_text
    assert last_part(second) == RATE_CUT
    assert s.lines.starting("reply.followed turn_id=turn-1") == [
        "reply.followed turn_id=turn-1 n=1",
        "reply.followed turn_id=turn-1 n=2",
    ]
    assert s.speaker.utterances[0] == [HELLO, HI, POSITIVE.strip(), *VOICED[ASK_PROMPT]]
    assert "question.asked turn_id=turn-1 kind=greeting key=none" in s.lines.lines


async def test_follow_pass_sees_this_turns_spoken_lines(lead: MakeLead, tmp_path: Path) -> None:
    s = await greeted_with(lead, tmp_path, [HI], [POSITIVE], VOICED[ASK_PROMPT])

    first, second = follow_passes(s)
    assert first.user_text.splitlines()[-1] == f"{SPOKEN_HEADING} {HI}"
    assert second.user_text.splitlines()[-1] == f"{SPOKEN_HEADING} {HI} {POSITIVE.strip()}"
    assert POSITIVE.strip() not in first.user_text
    assert len(s.lines.starting("reply.followed turn_id=turn-1")) == 2


async def test_first_follow_pass_carries_the_callers_cuts(lead: MakeLead, tmp_path: Path) -> None:
    greeting = [f"{HI} ", "Is your one in a hundred start low?"]
    s = await greeted_with(lead, tmp_path, greeting, VOICED[ASK_PROMPT])

    (first,) = follow_passes(s)
    assert last_part(first) == RATE_CUT
    assert first.user_text.splitlines()[-3] == f"{SPOKEN_HEADING} {HI}"
    assert s.lines.starting("said.cut") == [f"said.cut turn_id=turn-1 kind=retold terms={RATE}"]
    assert s.speaker.utterances[0] == [HELLO, HI, *VOICED[ASK_PROMPT]]


async def test_follow_loop_ends_on_a_posed_question_without_a_mark(
    lead: MakeLead, tmp_path: Path
) -> None:
    posed = "So what do you think makes Roma grow."
    s = await greeted_with(lead, tmp_path, [f"{HI} ", posed])

    assert s.lines.starting("reply.followed") == []
    assert follow_passes(s) == []
    assert s.speaker.utterances[0] == [HELLO, HI, posed]
    assert "question.asked turn_id=turn-1 kind=greeting key=none" in s.lines.lines


async def test_follow_retries_stay_unbounded(lead: MakeLead, tmp_path: Path) -> None:
    cut = [[POSITIVE, RATE_ASKED]] * 5
    s = await greeted_with(lead, tmp_path, [HI], *cut, VOICED[ASK_PROMPT])

    passes = follow_passes(s)
    assert len(passes) == 6
    assert [last_part(prompt) == RATE_CUT for prompt in passes] == [False] + [True] * 5
    assert s.lines.starting("reply.followed turn_id=turn-1") == [
        f"reply.followed turn_id=turn-1 n={n}" for n in range(1, 7)
    ]
    assert s.speaker.utterances[0][-1] == VOICED[ASK_PROMPT][-1]
    assert len(s.lines.starting("said.cut turn_id=turn-1 kind=retold")) == 5


async def test_a_fully_cut_follow_pass_retries_with_one_cut_line(
    lead: MakeLead, tmp_path: Path
) -> None:
    greeting = [f"{HI} ", "Is your one in a hundred start low?"]
    s = await greeted_with(lead, tmp_path, greeting, ["Got it."], VOICED[ASK_PROMPT])

    first, retry = follow_passes(s)
    base = first.user_text.rsplit("\n\n", 1)[0]
    assert first.user_text == f"{base}\n\n{RATE_CUT}"
    both = cut_line([("retold", (RATE,)), ("filler", ())])
    assert retry.user_text == f"{base}\n\n{both}"
    assert retry.user_text.count("Your last try was cut") == 1
    assert s.lines.starting("said.cut") == [
        f"said.cut turn_id=turn-1 kind=retold terms={RATE}",
        "said.cut turn_id=turn-1 kind=filler",
    ]
    assert s.lines.starting("reply.followed turn_id=turn-1") == [
        "reply.followed turn_id=turn-1 n=1"
    ]
    assert s.speaker.utterances[0] == [HELLO, HI, *VOICED[ASK_PROMPT]]


async def test_all_cut_reply_retry_names_the_terms(lead: MakeLead, tmp_path: Path) -> None:
    replies = [
        [f"{TOLD_INTRO} ", asked_text("advantage")],
        ["answered_wrong\n", "Order four eight two is late."],
        probe_reply("answered_wrong"),
        probe_reply("answered_right"),
    ]
    p = await probing(
        lead,
        tmp_path,
        *(told(f"answer {n}") for n in range(2)),
        replies=replies,
        example=QUICK_BITE,
    )
    for n in range(3):
        await p.turn(n)
    await p.close()

    s = p.s
    first, second, _ = [prompt for prompt in s.voice() if prompt.system == PROBE_PROMPT]
    retry = cut_line([("retold", ("four eight two",))])
    assert second.user_text == f"{first.user_text}\n\n{retry}"
    assert "four eight two" in retry and "no label or made-up name" in retry
    assert s.lines.starting("said.cut") == [
        "said.cut turn_id=turn-3 kind=retold terms=four eight two"
    ]
    assert not [text for text in s.said() if "is late" in text]


LAST_AUDIO = 100.0
REPEAT = f"Her {RATE} start keeps it low. "
PLACE_TERM = "junction"
JUNCTION_REPEAT = "The junction sits ahead. "
SECOND_LINE = "Mara got a second test."
HEARD = "it starts from how common the illness is"
ECHOED = "It starts from how common the illness is. "
ASKS = "What does her chance become? "
NOTCH_POINT = "It grows by one more notch."
NOTCH_REPEAT = f"{NOTCH_POINT} "
ELSEWHERE = "Let us look again."
SEE_WHY = "Can you see why?"


async def spoke_earlier(s: Lead, timeline: Timeline, timed: bool = True) -> None:
    timeline.advance(LAST_AUDIO)
    await s.loop._spoken("turn-0", timed)(Chunk(0, "Earlier words."), 0, 0)


async def voiced_after(
    lead: MakeLead,
    replies: list[list[str]],
    gap: float,
    took: float,
    *,
    told: Sequence[str] = (RATE,),
    heard: str | None = None,
    played: bool = True,
    timed: bool = True,
    ask_nothing: bool = False,
) -> tuple[Lead, str, list[Cut], list[object]]:
    timeline = Timeline()
    gate = asyncio.Event()
    s = lead(
        [],
        clock=timeline,
        voiced={WAIT_PROMPT: [spoken_chunks(reply) for reply in replies]},
        voiced_gates={WAIT_PROMPT: [gate]},
    )
    s.loop._told.details.extend(told)
    if heard is not None:
        s.loop._transcript.learner("turn-0", heard)
    if played:
        await spoke_earlier(s, timeline, timed)
    timeline.advance(LAST_AUDIO + gap - took)
    prompt = TurnPrompt(system=WAIT_PROMPT, user_text="Subject: PPO")
    queue: asyncio.Queue[object] = asyncio.Queue()
    voicing = asyncio.create_task(
        s.loop._voice("turn-1", prompt, queue, screened=True, ask_nothing=ask_nothing)
    )
    await asyncio.wait_for(s.reasoning.voicing(1), HANG_GUARD_S)
    timeline.advance(LAST_AUDIO + gap)
    gate.set()
    said, cut = await asyncio.wait_for(voicing, HANG_GUARD_S)
    await asyncio.wait_for(s.loop.aclose(), HANG_GUARD_S)
    return s, said, cut, [queue.get_nowait() for _ in range(queue.qsize())]


def spoken_items(queued: list[object]) -> list[object]:
    return [item for item in queued if isinstance(item, str)]


async def test_a_wait_line_cut_as_retold_stays_when_one_more_try_would_pass_the_bar(
    lead: MakeLead,
) -> None:
    s, said, cut, queued = await voiced_after(lead, [[REPEAT]], gap=22.0, took=12.0)

    assert said == REPEAT
    assert spoken_items(queued) == [REPEAT]
    assert isinstance(queued[-1], Flush)
    assert cut == [("retold", (RATE,))]
    assert len(s.reasoning.voiced) == 1


async def test_a_retold_cut_below_the_bar_retries_and_never_plays(lead: MakeLead) -> None:
    s, said, cut, queued = await voiced_after(lead, [[REPEAT], [SECOND_LINE]], gap=12.0, took=10.0)

    assert said == SECOND_LINE
    assert spoken_items(queued) == [SECOND_LINE]
    assert cut == [("retold", (RATE,))]
    first, second = s.reasoning.voiced
    assert second.user_text == f"{first.user_text}\n\n{RATE_CUT}"
    assert s.lines.starting("said.cut") == [f"said.cut turn_id=turn-1 kind=retold terms={RATE}"]
    assert s.lines.starting("said.kept") == []


async def test_a_retold_cut_exactly_at_the_bar_retries(lead: MakeLead) -> None:
    s, said, _, queued = await voiced_after(lead, [[REPEAT], [SECOND_LINE]], gap=20.0, took=10.0)

    assert said == SECOND_LINE
    assert spoken_items(queued) == [SECOND_LINE]
    assert len(s.reasoning.voiced) == 2
    assert s.loop._audio_end == LAST_AUDIO


async def test_a_retold_cut_just_past_the_bar_stays(lead: MakeLead) -> None:
    s, said, _, _ = await voiced_after(lead, [[REPEAT]], gap=20.5, took=10.0)

    assert said == REPEAT
    assert len(s.reasoning.voiced) == 1


@pytest.mark.parametrize(
    ("first", "kind", "heard", "ask_nothing"),
    [
        (ECHOED, "say_back", HEARD, False),
        (ASKS, "question", None, True),
        ("Got it. ", "filler", None, False),
    ],
)
async def test_a_voice_cut_of_another_kind_past_the_bar_retries(
    lead: MakeLead, first: str, kind: str, heard: str | None, ask_nothing: bool
) -> None:
    s, said, cut, queued = await voiced_after(
        lead,
        [[first], [SECOND_LINE]],
        gap=60.0,
        took=20.0,
        heard=heard,
        ask_nothing=ask_nothing,
    )

    assert s.loop._audio_end == LAST_AUDIO
    assert said == SECOND_LINE
    assert spoken_items(queued) == [SECOND_LINE]
    assert cut == [(kind, ())]
    assert len(s.reasoning.voiced) == 2
    assert s.lines.starting("said.kept") == []


async def test_a_try_refused_for_screen_talk_keeps_nothing_past_the_bar(lead: MakeLead) -> None:
    s, said, _, queued = await voiced_after(
        lead, [[REPEAT, "Look at the screen. "], [SECOND_LINE]], gap=60.0, took=20.0
    )

    assert s.loop._audio_end == LAST_AUDIO
    assert said == SECOND_LINE
    assert spoken_items(queued) == [SECOND_LINE]
    assert s.lines.starting("said.kept") == []


async def test_no_repeat_stays_before_any_audio_has_played(lead: MakeLead) -> None:
    s, said, _, _ = await voiced_after(
        lead, [[REPEAT], [SECOND_LINE]], gap=60.0, took=20.0, played=False
    )

    assert s.loop._audio_end is None
    assert said == SECOND_LINE
    assert len(s.reasoning.voiced) == 2


async def test_a_mixed_try_keeps_its_retold_sentences_in_written_order(lead: MakeLead) -> None:
    s, said, cut, queued = await voiced_after(
        lead,
        [[JUNCTION_REPEAT, ECHOED, REPEAT]],
        gap=40.0,
        took=10.0,
        told=(RATE, PLACE_TERM),
        heard=HEARD,
    )

    assert said == f"{JUNCTION_REPEAT}{REPEAT}"
    assert "".join(spoken_items(queued)) == said
    assert cut == [("retold", (PLACE_TERM,)), ("say_back", ()), ("retold", (RATE,))]
    assert len(s.reasoning.voiced) == 1


async def test_a_kept_repeat_goes_through_the_tags_so_no_raw_tag_is_spoken(lead: MakeLead) -> None:
    s, said, _, queued = await voiced_after(lead, [[f"<look up>{REPEAT}"]], gap=40.0, took=10.0)

    assert said == REPEAT
    assert spoken_items(queued) == [REPEAT]
    assert s.lines.starting("tag.dropped") == [
        "tag.dropped turn_id=turn-1 kind=look reason=voice_call chars=7"
    ]


async def test_only_the_try_that_passes_the_bar_keeps_its_repeat(lead: MakeLead) -> None:
    timeline = Timeline()
    gates = [asyncio.Event(), asyncio.Event()]
    s = lead(
        [],
        clock=timeline,
        voiced={WAIT_PROMPT: [spoken_chunks([JUNCTION_REPEAT]), spoken_chunks([REPEAT])]},
        voiced_gates={WAIT_PROMPT: gates},
    )
    s.loop._told.details.extend([RATE, PLACE_TERM])
    await spoke_earlier(s, timeline)
    prompt = TurnPrompt(system=WAIT_PROMPT, user_text="Subject: PPO")
    voicing = asyncio.create_task(s.loop._voice("turn-1", prompt, asyncio.Queue(), screened=True))
    await asyncio.wait_for(s.reasoning.voicing(1), HANG_GUARD_S)
    timeline.advance(LAST_AUDIO + 10.0)
    gates[0].set()
    await asyncio.wait_for(s.reasoning.voicing(2), HANG_GUARD_S)
    timeline.advance(LAST_AUDIO + 25.0)
    gates[1].set()
    said, cut = await asyncio.wait_for(voicing, HANG_GUARD_S)
    await asyncio.wait_for(s.loop.aclose(), HANG_GUARD_S)

    assert said == REPEAT
    assert cut == [("retold", (PLACE_TERM,)), ("retold", (RATE,))]
    assert s.lines.starting("said.kept") == [f"said.kept turn_id=turn-1 terms={RATE} gap_ms=25000"]


async def test_a_retry_is_timed_on_its_own(lead: MakeLead) -> None:
    timeline = Timeline()
    gates = [asyncio.Event(), asyncio.Event()]
    replies = [[REPEAT], [REPEAT], [SECOND_LINE]]
    s = lead(
        [],
        clock=timeline,
        voiced={WAIT_PROMPT: [spoken_chunks(reply) for reply in replies]},
        voiced_gates={WAIT_PROMPT: gates},
    )
    s.loop._told.details.append(RATE)
    await spoke_earlier(s, timeline)
    prompt = TurnPrompt(system=WAIT_PROMPT, user_text="Subject: PPO")
    voicing = asyncio.create_task(s.loop._voice("turn-1", prompt, asyncio.Queue(), screened=True))
    await asyncio.wait_for(s.reasoning.voicing(1), HANG_GUARD_S)
    timeline.advance(LAST_AUDIO + 14.0)
    gates[0].set()
    await asyncio.wait_for(s.reasoning.voicing(2), HANG_GUARD_S)
    timeline.advance(LAST_AUDIO + 18.0)
    gates[1].set()
    said, _ = await asyncio.wait_for(voicing, HANG_GUARD_S)
    await asyncio.wait_for(s.loop.aclose(), HANG_GUARD_S)

    assert s.loop._audio_end == LAST_AUDIO
    assert said == SECOND_LINE
    assert s.lines.starting("said.kept") == []


async def test_a_pump_turns_audio_counts_as_the_last_audio_end(lead: MakeLead) -> None:
    s, said, _, _ = await voiced_after(lead, [[REPEAT]], gap=22.0, took=12.0, timed=False)

    assert s.loop._played_end is None
    assert s.loop._audio_end == LAST_AUDIO
    assert said == REPEAT
    assert len(s.reasoning.voiced) == 1


async def test_a_keep_logs_one_line_with_its_terms_and_gap(lead: MakeLead) -> None:
    both = f"Her {RATE} start stays at the junction. "
    s, _, _, _ = await voiced_after(
        lead,
        [["Got it. ", both, JUNCTION_REPEAT]],
        gap=22.0,
        took=12.0,
        told=(RATE, PLACE_TERM),
    )

    assert s.lines.starting("said.kept") == [
        f"said.kept turn_id=turn-1 terms={RATE}|{PLACE_TERM} gap_ms=22000"
    ]
    assert s.lines.starting("said.cut") == [
        "said.cut turn_id=turn-1 kind=filler",
        f"said.cut turn_id=turn-1 kind=retold terms={RATE}|{PLACE_TERM}",
        f"said.cut turn_id=turn-1 kind=retold terms={PLACE_TERM}",
    ]


async def test_a_retold_cut_logs_its_terms_before_the_saved_text(
    lead: MakeLead, tmp_path: Path
) -> None:
    s = lead([])
    captions = CaptionLog(tmp_path / "captions.jsonl")
    s.loop._captions = captions
    s.loop._told.details.append(RATE)

    s.loop._uncut("turn-1", REPEAT)
    await captions.aclose()
    await asyncio.wait_for(s.loop.aclose(), HANG_GUARD_S)

    assert s.lines.starting("said.cut") == [
        f"said.cut turn_id=turn-1 kind=retold terms={RATE} text={REPEAT!r}"
    ]


async def test_a_scripted_retold_cut_logs_its_terms(lead: MakeLead) -> None:
    s = lead([])
    s.loop._told.details.append(RATE)

    await asyncio.wait_for(
        s.loop._put_scripted("turn-1", REPEAT, (), asyncio.Queue(), False), HANG_GUARD_S
    )
    await asyncio.wait_for(s.loop.aclose(), HANG_GUARD_S)

    assert s.lines.starting("said.cut") == [f"said.cut turn_id=turn-1 kind=retold terms={RATE}"]


def asked_aside(kind: PendingKind, reveal: bool = False) -> tuple[Aside, AskState]:
    question = MapQuestion(text="What grows at step three?", expects=[NOTCH_POINT])
    ladder = Ladder()
    if reveal:
        ladder.reveal_next()
    state = AskState(kind, ["clip"], question, ladder, [], None, {})
    return Aside("recall", "clip", question, None), state


async def lived_after(
    lead: MakeLead,
    replies: list[list[str]],
    gap: float,
    took: float,
    *,
    told: Sequence[str] = (RATE,),
    heard: str | None = None,
    aside: tuple[Aside, AskState] | None = None,
    quiet: bool = False,
) -> tuple[Lead, str, str, list[object]]:
    timeline = Timeline()
    gate = asyncio.Event()
    s = lead([], clock=timeline, replies=replies, voice_holds={0: gate})
    s.loop._told.details.extend(told)
    if heard is not None:
        s.loop._transcript.learner("turn-0", heard)
    await spoke_earlier(s, timeline)
    timeline.advance(LAST_AUDIO + gap - took)
    queue: asyncio.Queue[object] = asyncio.Queue()
    living = asyncio.create_task(
        s.loop._live(
            "turn-1", "go on", Cursor(), None, aside, "open", queue, solid=False, quiet=quiet
        )
    )
    await asyncio.wait_for(s.reasoning.started.wait(), HANG_GUARD_S)
    timeline.advance(LAST_AUDIO + gap)
    gate.set()
    label, said = await asyncio.wait_for(living, HANG_GUARD_S)
    await asyncio.wait_for(s.loop.aclose(), HANG_GUARD_S)
    return s, label, said, [queue.get_nowait() for _ in range(queue.qsize())]


async def test_a_live_reply_cut_as_retold_stays_past_the_bar_and_keeps_its_label(
    lead: MakeLead,
) -> None:
    s, label, said, queued = await lived_after(
        lead, [["answered_partly\n", REPEAT]], gap=22.0, took=12.0
    )

    assert label == "answered_partly"
    assert said == REPEAT
    assert spoken_items(queued) == [REPEAT]
    assert len(s.reasoning.prompts) == 1
    assert s.lines.starting("said.kept") == [f"said.kept turn_id=turn-1 terms={RATE} gap_ms=22000"]


async def test_a_kept_live_repeat_goes_through_the_tags_so_no_raw_tag_is_spoken(
    lead: MakeLead,
) -> None:
    s, _, said, queued = await lived_after(
        lead, [["other\n", f"<look up>{REPEAT}"]], gap=40.0, took=10.0
    )

    assert said == REPEAT
    assert spoken_items(queued) == [REPEAT]
    assert s.lines.starting("tag.dropped") == [
        "tag.dropped turn_id=turn-1 kind=look reason=reaction chars=7"
    ]


async def test_a_live_retold_cut_below_the_bar_retries(lead: MakeLead) -> None:
    s, label, said, queued = await lived_after(
        lead,
        [["answered_partly\n", REPEAT], ["other\n", SECOND_LINE]],
        gap=20.0,
        took=10.0,
    )

    assert label == "answered_partly"
    assert said == SECOND_LINE
    assert spoken_items(queued) == [SECOND_LINE]
    assert len(s.reasoning.prompts) == 2
    assert s.loop._audio_end == LAST_AUDIO


@pytest.mark.parametrize(
    ("first", "heard", "aside"),
    [
        (ECHOED, HEARD, None),
        ("Got it. ", None, None),
        (ASKS, None, asked_aside("after_reveal")),
    ],
)
async def test_a_live_cut_of_another_kind_past_the_bar_retries(
    lead: MakeLead, first: str, heard: str | None, aside: tuple[Aside, AskState] | None
) -> None:
    s, label, said, queued = await lived_after(
        lead,
        [["answered_right\n", first], ["other\n", SECOND_LINE]],
        gap=60.0,
        took=20.0,
        heard=heard,
        aside=aside,
    )

    assert s.loop._audio_end == LAST_AUDIO
    assert label == "answered_right"
    assert said == SECOND_LINE
    assert spoken_items(queued) == [SECOND_LINE]
    assert len(s.reasoning.prompts) == 2
    assert s.lines.starting("said.kept") == []


async def test_a_quiet_refused_live_try_keeps_nothing_past_the_bar(lead: MakeLead) -> None:
    s, label, said, _ = await lived_after(
        lead,
        [["other\n", REPEAT], ["not_yet\n", SECOND_LINE]],
        gap=60.0,
        took=20.0,
        quiet=True,
    )

    assert s.loop._audio_end == LAST_AUDIO
    assert (label, said) == ("not_yet", SECOND_LINE)
    assert s.lines.starting("said.kept") == []


async def test_a_reveal_whose_repeat_states_the_answer_plays_it_past_the_bar(
    lead: MakeLead,
) -> None:
    s, label, said, queued = await lived_after(
        lead,
        [["not_yet\n", NOTCH_REPEAT, ELSEWHERE], ["other\n", "It adds one more each step."]],
        gap=22.0,
        took=12.0,
        told=("notch",),
        aside=asked_aside("check", reveal=True),
    )

    assert label == "not_yet"
    assert said == f"{NOTCH_REPEAT}{ELSEWHERE}"
    assert split_clauses(said, 40) == ([NOTCH_POINT], ELSEWHERE)
    assert "".join(spoken_items(queued)) == said
    assert len(s.reasoning.prompts) == 1
    assert s.lines.starting("reply.unanswered") == []
    assert s.lines.starting("said.kept") == ["said.kept turn_id=turn-1 terms=notch gap_ms=22000"]


async def test_a_kept_reveal_gives_its_answer_first_and_ends_on_its_question(
    lead: MakeLead,
) -> None:
    s, label, said, queued = await lived_after(
        lead,
        [["not_yet\n", f"{NOTCH_REPEAT}{SEE_WHY}"], ["other\n", "It adds one more each step."]],
        gap=22.0,
        took=12.0,
        told=("notch",),
        aside=asked_aside("check", reveal=True),
    )

    assert label == "not_yet"
    assert said == f"{NOTCH_REPEAT}{SEE_WHY}"
    assert "".join(spoken_items(queued)) == said
    assert len(s.reasoning.prompts) == 1
    assert s.lines.starting("reply.unanswered") == []


@pytest.mark.parametrize(
    ("reply", "plays"),
    [
        ([f"{ELSEWHERE} ", NOTCH_REPEAT, SEE_WHY], f"{ELSEWHERE} {NOTCH_REPEAT}{SEE_WHY}"),
        ([NOTCH_REPEAT, f"{ELSEWHERE} ", SEE_WHY], f"{NOTCH_REPEAT}{ELSEWHERE} {SEE_WHY}"),
        ([NOTCH_REPEAT, SEE_WHY, " It is the step."], f"{NOTCH_REPEAT}{SEE_WHY}"),
        ([NOTCH_REPEAT, "Got it. ", ELSEWHERE], f"{NOTCH_REPEAT}{ELSEWHERE}"),
    ],
)
async def test_a_kept_reveal_plays_what_survives_in_written_order(
    lead: MakeLead, reply: list[str], plays: str
) -> None:
    s, _, said, queued = await lived_after(
        lead,
        [["not_yet\n", *reply], ["other\n", "It adds one more each step."]],
        gap=22.0,
        took=12.0,
        told=("notch",),
        aside=asked_aside("check", reveal=True),
    )

    assert said == plays
    assert "".join(spoken_items(queued)) == said
    assert len(s.reasoning.prompts) == 1


async def test_a_kept_reveal_drops_a_held_tag_once_so_no_raw_tag_is_spoken(lead: MakeLead) -> None:
    s, _, said, queued = await lived_after(
        lead,
        [["not_yet\n", NOTCH_REPEAT, f"<look up>{ELSEWHERE}"], ["other\n", NOTCH_POINT]],
        gap=22.0,
        took=12.0,
        told=("notch",),
        aside=asked_aside("check", reveal=True),
    )

    assert said == f"{NOTCH_REPEAT}{ELSEWHERE}"
    assert "".join(spoken_items(queued)) == said
    assert s.lines.starting("tag.dropped") == [
        "tag.dropped turn_id=turn-1 kind=look reason=reaction chars=7"
    ]


async def test_a_reveal_whose_repeat_gives_no_answer_retries_past_the_bar(lead: MakeLead) -> None:
    s, label, said, queued = await lived_after(
        lead,
        [["not_yet\n", JUNCTION_REPEAT, ELSEWHERE], ["other\n", NOTCH_POINT]],
        gap=60.0,
        took=20.0,
        told=(PLACE_TERM,),
        aside=asked_aside("check", reveal=True),
    )

    assert s.loop._audio_end == LAST_AUDIO
    assert (label, said) == ("not_yet", NOTCH_POINT)
    assert spoken_items(queued) == [NOTCH_POINT]
    assert s.lines.starting("reply.unanswered") == ["reply.unanswered turn_id=turn-1"]
    assert s.lines.starting("said.kept") == []


async def test_a_reveal_repeat_that_states_the_answer_below_the_bar_retries(
    lead: MakeLead,
) -> None:
    answered = "It adds one more each step."
    s, label, said, queued = await lived_after(
        lead,
        [["not_yet\n", NOTCH_REPEAT, ELSEWHERE], ["other\n", answered]],
        gap=20.0,
        took=10.0,
        told=("notch",),
        aside=asked_aside("check", reveal=True),
    )

    assert s.loop._audio_end == LAST_AUDIO
    assert (label, said) == ("not_yet", answered)
    assert spoken_items(queued) == [answered]
    assert s.lines.starting("said.kept") == []


async def test_the_learners_turn_leaves_the_silence_measured_from_the_last_audio(
    lead: MakeLead, tmp_path: Path
) -> None:
    timeline = Timeline()
    p = await checking(
        lead, tmp_path, (quick("it is the rate"), ["answered_partly\n", REPEAT]), clock=timeline
    )
    s = p.s
    s.loop._told.details.append(RATE)
    end = s.loop._audio_end
    assert end is not None
    tries = len(s.reasoning.prompts)
    timeline.advance(end + 35.0)
    await answer(p, 0)
    await p.close()

    assert s.lines.starting("said.kept") == [f"said.kept turn_id=turn-11 terms={RATE} gap_ms=35000"]
    assert len(s.reasoning.prompts) == tries + 1
    assert REPEAT.strip() in s.said()[-1]


async def test_a_live_call_after_an_empty_one_is_timed_on_its_own(lead: MakeLead) -> None:
    timeline = Timeline()
    gates = {0: asyncio.Event(), 1: asyncio.Event()}
    s = lead(
        [],
        clock=timeline,
        replies=[["other\n", REPEAT], ["other\n", SECOND_LINE]],
        voice_holds=gates,
    )
    # a stream of reasoning alone is an empty reply, and it holds the clock like any other
    s.reasoning._turns.appendleft([TurnChunk(kind="reasoning", text="Thinking.")])
    s.loop._told.details.append(RATE)
    await spoke_earlier(s, timeline)
    queue: asyncio.Queue[object] = asyncio.Queue()
    living = asyncio.create_task(
        s.loop._live("turn-1", "go on", Cursor(), None, None, "open", queue, solid=False)
    )
    await asyncio.wait_for(s.reasoning.started.wait(), HANG_GUARD_S)
    timeline.advance(LAST_AUDIO + 14.0)
    gates[0].set()
    await s.lines.until("reply.retried turn_id=turn-1")
    timeline.advance(LAST_AUDIO + 18.0)
    gates[1].set()
    _, said = await asyncio.wait_for(living, HANG_GUARD_S)
    await asyncio.wait_for(s.loop.aclose(), HANG_GUARD_S)

    assert s.loop._audio_end == LAST_AUDIO
    assert said == SECOND_LINE
    assert s.lines.starting("said.kept") == []


async def test_a_live_retry_names_every_cut_so_far(lead: MakeLead) -> None:
    s, _, said, _ = await lived_after(
        lead,
        [
            ["other\n", REPEAT],
            ["other\n", ECHOED],
            ["other\n", REPEAT],
            ["other\n", SECOND_LINE],
        ],
        gap=12.0,
        took=10.0,
        heard=HEARD,
    )

    first, second, third, fourth = s.reasoning.prompts
    both = cut_line([("retold", (RATE,)), ("say_back", ())])
    assert said == SECOND_LINE
    assert second.user_text == f"{first.user_text}\n\n{RATE_CUT}"
    assert third.user_text == f"{first.user_text}\n\n{both}"
    assert fourth.user_text == third.user_text


CARRIED_NUMBER = "It moves 0.7 a step."


async def waiting_for_coming(lead: MakeLead, state_dir: Path) -> Probing:
    p, _ = await waiting(
        lead,
        state_dir,
        voiced={WAIT_PROMPT: [spoken_chunks([WAITED]), spoken_chunks([CARRIED_NUMBER])]},
    )
    p.s.loop._told.details.append("0.7")
    return p


async def waited_line(p: Probing) -> list[object]:
    queue: asyncio.Queue[object] = asyncio.Queue()
    await asyncio.wait_for(p.s.loop._say_wait("turn-20", queue, []), HANG_GUARD_S)
    await p.close()
    return spoken_items([queue.get_nowait() for _ in range(queue.qsize())])


async def test_a_wait_line_keeps_a_told_number_the_coming_idea_carries(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await waiting_for_coming(lead, tmp_path)
    loop = p.s.loop
    coming = next(idea for idea in loop._core.ideas if idea.title == loop._coming().title)
    coming.expectations[0] = "Each step moves it by 0.7."

    assert await waited_line(p) == [CARRIED_NUMBER]
    assert p.s.lines.starting("said.cut turn_id=turn-20") == []


async def test_a_wait_line_cuts_a_told_number_the_coming_idea_lacks(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await waiting_for_coming(lead, tmp_path)

    assert await waited_line(p) == [WAITED]
    assert p.s.lines.starting("said.cut turn_id=turn-20") == [
        "said.cut turn_id=turn-20 kind=retold terms=0.7"
    ]


async def test_a_wait_line_with_no_coming_idea_has_no_expects(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await waiting_for_coming(lead, tmp_path)
    loop = p.s.loop
    for idea in loop._core.ideas:
        idea.expectations[0] = "Each step moves it by 0.7."
    loop._start = "gone"
    assert loop._coming() == Coming()

    assert await waited_line(p) == [WAITED]
    assert p.s.lines.starting("said.cut turn_id=turn-20") == [
        "said.cut turn_id=turn-20 kind=retold terms=0.7"
    ]


CARRIES_NUMBER = "Each step moves it by 0.7."


def carried_by_coming(loop: TurnLoop) -> None:
    loop._told.details.append("0.7")
    coming = next(idea for idea in loop._core.ideas if idea.title == loop._coming().title)
    coming.expectations[0] = CARRIES_NUMBER


async def lead_line(p: Probing) -> str:
    queue: asyncio.Queue[object] = asyncio.Queue()
    _, said = await asyncio.wait_for(
        p.s.loop._lead_reply("turn-20", "keep going", queue), HANG_GUARD_S
    )
    await p.close()
    return said


async def test_a_lead_line_in_the_wait_keeps_a_told_number_the_coming_idea_carries(
    lead: MakeLead, tmp_path: Path
) -> None:
    p, _ = await waiting(lead, tmp_path, told("keep going"), replies=[["go_on\n", CARRIED_NUMBER]])
    s = p.s
    carried_by_coming(s.loop)
    await p.turn(8)
    await p.close()

    assert s.speaker.utterances[9] == [CARRIED_NUMBER]
    assert s.loop._wait_lines[-1] == CARRIED_NUMBER
    assert s.lines.starting("said.cut turn_id=turn-10") == []


async def test_the_same_lead_line_outside_the_wait_is_cut(lead: MakeLead, tmp_path: Path) -> None:
    p, _ = await waiting(lead, tmp_path, replies=[["other\n", CARRIED_NUMBER], ["other\n", WAITED]])
    carried_by_coming(p.s.loop)
    p.s.loop._enter("teaching")

    assert await lead_line(p) == WAITED
    assert p.s.lines.starting("said.cut turn_id=turn-20") == [
        "said.cut turn_id=turn-20 kind=retold terms=0.7"
    ]


async def test_a_lead_line_with_no_coming_idea_has_no_expects(
    lead: MakeLead, tmp_path: Path
) -> None:
    p, _ = await waiting(lead, tmp_path, replies=[["go_on\n", CARRIED_NUMBER], ["go_on\n", WAITED]])
    loop = p.s.loop
    loop._told.details.append("0.7")
    for idea in loop._core.ideas:
        idea.expectations[0] = CARRIES_NUMBER
    loop._start = "gone"
    assert loop._coming() == Coming()

    assert await lead_line(p) == WAITED
    assert p.s.lines.starting("said.cut turn_id=turn-20") == [
        "said.cut turn_id=turn-20 kind=retold terms=0.7"
    ]


TEACH_CARRIES = "Each step moves it by 0.7."
POINT_CARRIES = "The clip keeps the ratio within 0.2."
CARRIED_BY_BOTH = ["It moves 0.7 a step. ", "So the ratio stays within 0.2."]


async def scene_one_coming(
    lead: MakeLead, state_dir: Path, *later: list[InputEvent], **update: object
) -> Probing:
    p, route_gate = await waiting(
        lead,
        state_dir,
        *later,
        scripts=[scene_script(SCENE_ONE)],
        script_gates=[asyncio.Event()],
        build_gates=[asyncio.Event()],
        **update,
    )
    route_gate.set()
    await p.s.lines.until("scene.build scene_id=clip")
    loop = p.s.loop
    loop._told.details += ["0.7", "0.2"]
    loop._lesson.plan.scenes[0].steps[1].teach = TEACH_CARRIES
    loop._core.idea("clip").expectations[0] = POINT_CARRIES
    return p


def scene_one_lists() -> list[str]:
    teach = [step.teach for step in SCENE_ONE.steps]
    points = [POINT_CARRIES, *VIEW.idea("clip").expectations[1:]]
    return [
        "Its teach lines, in order:",
        *(f"- {line}" for line in (teach[0], TEACH_CARRIES, *teach[2:])),
        "Its points:",
        *(f"- {point}" for point in points),
    ]


def listed_after(text: str, coming: str) -> list[str]:
    lines = text.splitlines()
    at = lines.index(f"The idea the lesson comes to next: {coming}")
    return lines[at + 1 : lines.index("", at)]


async def test_a_wait_line_gets_the_coming_scenes_teach_lines_and_points(
    lead: MakeLead, tmp_path: Path
) -> None:
    voiced = {WAIT_PROMPT: [spoken_chunks([WAITED]), spoken_chunks(CARRIED_BY_BOTH)]}
    p = await scene_one_coming(lead, tmp_path, voiced=voiced)

    spoken = await waited_line(p)

    wait = [prompt for prompt in p.s.reasoning.voiced if prompt.system == WAIT_PROMPT][-1]
    listed = listed_after(wait.user_text, "Clipping the ratio")
    head = "The lesson teaches these after it, in this order; never teach one now:"
    assert listed[: len(scene_one_lists()) + 1] == [*scene_one_lists(), head]
    assert spoken == CARRIED_BY_BOTH
    assert p.s.lines.starting("said.cut turn_id=turn-20") == []


async def test_a_wait_line_ahead_of_any_written_scene_gets_the_points_alone(
    lead: MakeLead, tmp_path: Path
) -> None:
    p = await checking(lead, tmp_path, scene_gates=[asyncio.Event()])
    loop = p.s.loop
    written = [scene.id for scene in loop._lesson.plan.scenes]

    await waited_line(p)

    wait = [prompt for prompt in p.s.reasoning.voiced if prompt.system == WAIT_PROMPT][-1]
    ratio = VIEW.idea("ratio")
    listed = listed_after(wait.user_text, ratio.title)
    assert "ratio" not in written
    assert listed[: 1 + len(ratio.expectations)] == [
        "Its points:",
        *(f"- {point}" for point in ratio.expectations),
    ]
    assert "Its teach lines, in order:" not in wait.user_text.splitlines()


async def test_a_go_on_lead_line_gets_the_coming_scenes_teach_lines_and_points(
    lead: MakeLead, tmp_path: Path
) -> None:
    line = CARRIED_BY_BOTH[0].strip()
    p = await scene_one_coming(lead, tmp_path, told(GO_ON_WORDS), replies=[["go_on\n", line]])
    s = p.s
    await p.turn(8)
    await p.close()

    asked = [prompt for prompt in s.voice() if prompt.system == LEAD_PROMPT][-1]
    listed = listed_after(asked.user_text, "Clipping the ratio")
    assert "holding: true" in asked.user_text.splitlines()
    assert listed[: len(scene_one_lists())] == scene_one_lists()
    assert s.speaker.utterances[9] == [line]
    assert s.lines.starting("said.cut turn_id=turn-10") == []
