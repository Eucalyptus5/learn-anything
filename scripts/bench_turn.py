"""End to end turn latency through the real stack: scripted text in, timestamped 48 kHz frames
out of the playout track. Reports time to first sound, time to substance and the cost per turn.
Without ``--root`` the turns are a concept lesson on PPO; with it they walk the fixture repo, the
only tree searched. Text only on the wire. Each turn's reply length is appended to the capture
file (``--capture``, default ``scratch/bench/replies.jsonl``). ``--soak MINUTES`` runs the same
turns for a stated number of minutes while sampling power, thermal pressure, cluster frequency,
process RSS and swap. ``--plan`` hands the loop a fixed lesson and ``--stub-scenes`` answers
every scene build with a stub; ``--scenarios`` writes every scene's script once, seeds each case
at its target, runs it through the split reply and reads the tags of the reply rebuilt from the
captions and cues on the wire, writing it and the scripts to ``--out``; ``--connect`` times
connect to the first audio frame, the greeting on a fresh map, and to the map core landing, on
the real map call and voice. The page is simulated.
"""

import argparse
import asyncio
import contextlib
import copy
import hashlib
import json
import logging
import os
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, NamedTuple, Self

import numpy as np
from aiortc import RTCConfiguration, RTCPeerConnection
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.bench_llm import summarize
from tutor.app import Models, build_loop, load_models
from tutor.chunker import Scrubber
from tutor.config import Settings, settings
from tutor.constants import TTS_SAMPLE_RATE, WEBRTC_FRAME_SAMPLES, WEBRTC_SAMPLE_RATE
from tutor.cost import TurnUsage, UsageLedger, turn_cost_usd
from tutor.input_path import EndOfTurn, InputEvent
from tutor.lesson import (
    OPENING_TEXT,
    REPEAT,
    BuiltScene,
    Cursor,
    Figure,
    LessonPlan,
    LessonState,
    Scene,
    ScriptChunk,
)
from tutor.motion.builder import BUILDER_TOOLS, BuilderSettings, build_scene
from tutor.motion.catalogue import CATALOGUE
from tutor.motion.check import compile_scene
from tutor.motion.language import parse_script
from tutor.motion.schema import SceneData
from tutor.motion.theme import THEME
from tutor.planner import ROUTE_TOOL, SCENE_TOOL
from tutor.prompt import Told, TurnPrompt
from tutor.reasoning import ReasoningClient, TurnChunk, TurnStream
from tutor.scorer import BACKGROUND_TOOL, SCORE_TOOL
from tutor.script import SCRIPT_TOOL, write_script
from tutor.session import TurnLoop, TurnLoopConfig
from tutor.signaling import SessionRequest
from tutor.subject_map import MAP_CORE_TOOL
from tutor.tags import TAG_NAMES, TagSplitter, parse_marker, tag_name
from tutor.transport import Connection
from tutor.tts import PocketSynthesizer

WARMUP = 3
SAMPLES = 30
SUBJECT = "a small http client with a bounded connection pool"
PPO_SUBJECT = "PPO"
STARTING_FROM = "I know policy gradients and the advantage; I have not read the PPO paper"
IDLE_FRAMES = 5
SOAK_SAMPLE_S = 10
SOAK_EDGE_MIN = 5
POWERMETRICS_HEADER = "*** Sampled system activity"
POWERMETRICS_FIELDS = {
    "CPU Power": "cpu_power_mw",
    "Combined Power (CPU + GPU + ANE)": "combined_power_mw",
    "P-Cluster HW active frequency": "p_cluster_mhz",
    "E-Cluster HW active frequency": "e_cluster_mhz",
    "Current pressure level": "pressure",
}
OUTBOUND_RATIO = WEBRTC_SAMPLE_RATE // TTS_SAMPLE_RATE
SILENT_FRAME_SAMPLES = TTS_SAMPLE_RATE // 50
UTTERANCES = (
    "walk me through how the http client gets a connection",
    "what happens when the pool is exhausted",
    "quiz me on the release path",
    "why does acquire_or_wait call release with None",
    "how does with_connection make sure a connection goes back to the pool",
    "what is different between get and post in HttpClient",
)
PPO_UTTERANCES = (
    "teach me ppo",
    "why does it clip the ratio instead of using it directly",
    "what happens when the advantage is negative",
    "quiz me on the clipped objective",
    "the clip makes the gradient larger past epsilon",
    "just tell me",
)
CAPTURE_DIR = REPO / "scratch" / "bench"
LISTENING_OUTCOME = REPO / "scratch" / "experiments" / "12" / "listening" / "outcome.json"
SCRIPT_TIMEOUT_S = TurnLoopConfig.model_fields["script_timeout_s"].default
PLANNER_TOOLS = frozenset((MAP_CORE_TOOL, BACKGROUND_TOOL, SCORE_TOOL, ROUTE_TOOL, SCENE_TOOL))
BUILDER_TOOL = BUILDER_TOOLS[0]["function"]["name"]
SAY_LINE_CHARS = 120  # tutor.visuals.StepLine's limit; a plan's show line may run to 300
STUB_LINES = (
    "g = graph nodes [a, b, c, d] edges [(a, b), (b, c), (c, d)]",
    "step 1: draw g",
    "step 2: visit g, a",
    "step 3: visit g, b",
    "step 4: visit g, c",
    "step 5: visit g, d",
)
GROUPS = ("opening", "progress", "question", "answer", "boundary", "tangent")
FLOOR = 27


def utterances_for(root: Path | None) -> tuple[str, ...]:
    return PPO_UTTERANCES if root is None else UTTERANCES


def subject_for(root: Path | None, subject: str | None) -> str:
    if subject is not None:
        return subject
    return PPO_SUBJECT if root is None else SUBJECT


def substance_frame_index(lengths: Sequence[int], m: int) -> int:
    return OUTBOUND_RATIO * sum(lengths[:m]) // WEBRTC_FRAME_SAMPLES


def substance_frame_time(
    lengths: Sequence[int], m: int, real_times: Sequence[float]
) -> float | None:
    index = substance_frame_index(lengths, m)
    if index >= len(real_times):
        return None
    return real_times[index]


def model_text(streams: Sequence[Sequence[str]]) -> str:
    pieces: list[str] = []
    for n, deltas in enumerate(streams):
        if n:
            pieces.append("\n")
        tags = TagSplitter()
        for delta in deltas:
            pieces.extend(item for item in tags.feed(delta) if isinstance(item, str))
    scrubber = Scrubber()
    scrubbed = [text for text in (scrubber.feed(piece) for piece in pieces) if text]
    if flushed := scrubber.flush():
        scrubbed.append(flushed)
    return "".join(scrubbed)


def is_model(text: str | None, model: str) -> bool:
    return text is not None and text in model


def floored(pcm: np.ndarray) -> np.ndarray:
    return np.where(pcm == 0, 1, pcm).astype(np.int16)


class Capture:
    def __init__(self, path: Path, started: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="ascii")
        self._started = started

    def write(self, turn: int, utterance: int, sample: bool, reply_chars: int) -> None:
        line = {
            "started": self._started,
            "turn": turn,
            "utterance": utterance,
            "sample": sample,
            "reply_chars": reply_chars,
        }
        self._file.write(json.dumps(line, ensure_ascii=True) + "\n")
        self._file.flush()


class Sample(BaseModel):
    first_sound_ms: int | None
    substance_ms: int | None
    first_content_delta_ms: int | None
    stages: int
    silent: bool
    audio_ms: int
    voice_usd: float | None
    utterance: int
    scenario_id: str | None = None
    group: str | None = None
    tags: list[str] | None = None
    tags_valid: bool | None = None
    placement_errors: int | None = None
    dropped: dict[str, int] | None = None
    progress_ok: bool | None = None
    asked: bool | None = None
    scene_ok: bool | None = None
    leaked: int | None = None
    opening: bool | None = None
    scenario_pass: bool | None = None
    seen_pass: bool | None = None


class Enqueued(NamedTuple):
    at: float
    text: str | None
    clause: int
    samples: int


def stage_clauses(before: Sequence[Enqueued]) -> int:
    return max(len({entry.clause for entry in before if entry.text is not None}) - 1, 0)


def spoken_clauses(played: Sequence[Enqueued]) -> list[str]:
    spoken: dict[int, str] = {}
    for entry in played:
        if entry.text is not None:
            spoken.setdefault(entry.clause, entry.text)
    return list(spoken.values())


class PowerSample(BaseModel):
    cpu_power_mw: int
    combined_power_mw: int
    p_cluster_mhz: int
    e_cluster_mhz: int
    pressure: str


class SoakRecord(NamedTuple):
    at: float
    power: PowerSample
    rss_mb: int
    swap_used_mb: int


def frame_powermetrics(block: list[str], line: str) -> str | None:
    if line.startswith(POWERMETRICS_HEADER):
        block.clear()
    block.append(line)
    # pressure is the last line powermetrics prints per block for these samplers
    if line.startswith("Current pressure level"):
        return "".join(block)
    return None


def powermetrics_blocks(lines: Iterable[str]) -> Iterator[str]:
    block: list[str] = []
    for line in lines:
        if (done := frame_powermetrics(block, line)) is not None:
            yield done


def parse_powermetrics(block: str) -> PowerSample | None:
    found: dict[str, str] = {}
    for line in block.splitlines():
        key, _, value = line.partition(":")
        if key in POWERMETRICS_FIELDS and value.split():
            found[POWERMETRICS_FIELDS[key]] = value.split()[0]
    try:
        return PowerSample(**found)
    except ValidationError:
        return None


def parse_swap(text: str) -> int:
    used = text.split("used = ")[1].split("M")[0]
    return int(float(used))


def edge_buckets(
    offsets: Sequence[float], minutes: int, edge_min: int
) -> tuple[list[int], list[int]]:
    head = edge_min * 60
    tail = minutes * 60 - head
    first = [n for n, at in enumerate(offsets) if at < head]
    last = [n for n, at in enumerate(offsets) if at >= tail]
    return first, last


async def command_output(*argv: str) -> str:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    out, _ = await proc.communicate()
    return out.decode()


async def process_rss_mb() -> int:
    return int(await command_output("ps", "-o", "rss=", "-p", str(os.getpid()))) // 1024


async def machine_state() -> str:
    load, swap, rss = await asyncio.gather(
        command_output("sysctl", "-n", "vm.loadavg"),
        command_output("sysctl", "-n", "vm.swapusage"),
        process_rss_mb(),
    )
    return f"loadavg={load.strip()} swapusage={swap.strip()} rss_mb={rss}"


class Sampler:
    def __init__(
        self,
        proc: asyncio.subprocess.Process,
        pipe: asyncio.ReadTransport,
        stream: asyncio.StreamReader,
    ) -> None:
        self._proc = proc
        self._pipe = pipe
        self._stream = stream
        self._origin = time.perf_counter()
        self.records: list[SoakRecord] = []
        self.sampled = asyncio.Event()
        self._reader = asyncio.create_task(self._read(), name="soak-sampler")

    @classmethod
    async def start(cls) -> "Sampler":
        # stdout=PIPE hides the read transport; the PermissionError path in aclose needs it
        read_fd, write_fd = os.pipe()
        proc = await asyncio.create_subprocess_exec(
            "sudo",
            "powermetrics",
            "--samplers",
            "cpu_power,thermal",
            "-i",
            str(SOAK_SAMPLE_S * 1000),
            stdout=write_fd,
        )
        os.close(write_fd)
        stream = asyncio.StreamReader()
        pipe, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(stream), os.fdopen(read_fd, "rb", buffering=0)
        )
        return cls(proc, pipe, stream)

    async def _read(self) -> None:
        block: list[str] = []
        try:
            while True:
                raw = await self._stream.readline()
                if not raw:
                    return
                done = frame_powermetrics(block, raw.decode(errors="replace"))
                if done is None:
                    continue
                sample = parse_powermetrics(done)
                if sample is not None:
                    await self._record(sample)
        finally:
            self.sampled.set()

    async def _record(self, power: PowerSample) -> None:
        at = time.perf_counter() - self._origin
        rss, swap = await asyncio.gather(
            process_rss_mb(), command_output("sysctl", "-n", "vm.swapusage")
        )
        self.records.append(SoakRecord(at, power, rss, parse_swap(swap)))
        self.sampled.set()

    async def first_block(self) -> bool:
        while not self.records and not self._reader.done():
            self.sampled.clear()
            await self.sampled.wait()
        return bool(self.records)

    def rebase(self) -> None:
        self._origin = time.perf_counter()
        self.records = []

    async def aclose(self) -> None:
        try:
            if self._proc.returncode is None:
                try:
                    self._proc.terminate()
                except PermissionError:
                    print(
                        "powermetrics runs as root and refused SIGTERM; closing its stdout so it "
                        "exits on its next write",
                        file=sys.stderr,
                    )
                    self._pipe.close()
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(SOAK_SAMPLE_S * 2):
                    await self._proc.wait()
        finally:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader
            self._pipe.close()


class ScriptedSource:
    def __init__(self) -> None:
        self._queue: asyncio.Queue[InputEvent | None] = asyncio.Queue()
        self.keyterms: list[str] | None = None
        self.window: int | None = None

    def set_keyterms(self, terms: list[str]) -> None:
        self.keyterms = terms

    def set_end_window(self, ms: int) -> None:
        self.window = ms

    def inject(self, event: InputEvent) -> None:
        self._queue.put_nowait(event)

    def close(self) -> None:
        self._queue.put_nowait(None)

    async def events(self) -> AsyncIterator[InputEvent]:
        while True:
            event = await self._queue.get()
            if event is None:
                return
            yield event


class TurnRecord:
    def __init__(self) -> None:
        self.streams: list[list[str]] = []
        self.requested: float | None = None
        self.first_spoken_ms: int | None = None
        self.voice_usage: TurnUsage | None = None
        self.visual_usage: TurnUsage | None = None
        self.visual_first_chunk_ms: int | None = None
        self.planner_usage: TurnUsage | None = None
        self.planner_first_chunk_ms: int | None = None


def add_usage(total: TurnUsage | None, usage: TurnUsage) -> TurnUsage:
    if total is None:
        return usage
    return TurnUsage(
        prompt_tokens=total.prompt_tokens + usage.prompt_tokens,
        completion_tokens=total.completion_tokens + usage.completion_tokens,
        cached_tokens=total.cached_tokens + usage.cached_tokens,
        reasoning_chars=total.reasoning_chars + usage.reasoning_chars,
    )


class MeteredStream:
    def __init__(
        self,
        inner: TurnStream,
        record: TurnRecord,
        ledgers: Sequence[UsageLedger],
        kind: str,
        cancelled: Counter[str],
    ) -> None:
        self._inner = inner
        self._record = record
        self._ledgers = ledgers
        self._kind = kind
        self._cancelled = cancelled

    @property
    def finish_reason(self) -> str | None:
        return self._inner.finish_reason

    @property
    def first_chunk_ms(self) -> int | None:
        return self._inner.first_chunk_ms

    @property
    def usage(self) -> TurnUsage | None:
        return self._inner.usage

    @property
    def ran_out(self) -> bool:
        return self._inner.ran_out

    async def __aiter__(self) -> AsyncIterator[TurnChunk]:
        record = self._record
        voice = self._kind == "voice"
        deltas: list[str] = []
        if voice:
            record.streams.append(deltas)
        async for chunk in self._inner:
            if voice and chunk.kind == "spoken":
                if record.first_spoken_ms is None:
                    record.first_spoken_ms = int((time.perf_counter() - record.requested) * 1000)
                deltas.append(chunk.text)
            yield chunk
        if self._kind == "visual":
            record.visual_first_chunk_ms = self._inner.first_chunk_ms
        elif self._kind == "planner":
            record.planner_first_chunk_ms = self._inner.first_chunk_ms
        usage = self._inner.usage
        if usage is None:
            return
        for ledger in self._ledgers:
            ledger.add(usage)
        if voice:
            record.voice_usage = add_usage(record.voice_usage, usage)
        elif self._kind == "planner":
            record.planner_usage = add_usage(record.planner_usage, usage)
        elif self._kind == "visual":
            record.visual_usage = add_usage(record.visual_usage, usage)

    async def cancel(self) -> None:
        self._cancelled[self._kind] += 1
        await self._inner.cancel()


def stub_data(count: int) -> tuple[str, SceneData]:
    script = "\n".join(STUB_LINES[: count + 1])
    data, _ = compile_scene(parse_script(script), CATALOGUE.with_drafts(), THEME)
    return script, data


STUB_DATA = {count: stub_data(count) for count in range(3, 6)}


async def stub_build(
    reasoning: ReasoningClient | None,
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
) -> BuiltScene:
    script, data = STUB_DATA[len(scene.steps)]
    say = [step.show[:SAY_LINE_CHARS] or f"Step {n}" for n, step in enumerate(scene.steps, 1)]
    return BuiltScene(scene_id=scene.id, version=version, say=say, script=script, data=data)


class MeteredReasoning:
    def __init__(self, inner: ReasoningClient) -> None:
        self._inner = inner
        self.ledger = UsageLedger()
        self.ledgers = {kind: UsageLedger() for kind in ("voice", "visual", "planner", "script")}
        self.calls: Counter[str] = Counter()
        self.cancelled: Counter[str] = Counter()
        self.record = TurnRecord()

    def begin(self) -> TurnRecord:
        self.record = TurnRecord()
        return self.record

    def start_turn(
        self,
        prompt: TurnPrompt,
        tools: Sequence[dict] | None = None,
        effort: str | None = None,
        max_tokens: int | None = None,
        tool_choice: str | None = None,
        model: str | None = None,
        response_format: dict[str, object] | None = None,
    ) -> MeteredStream:
        name = tools[0]["function"]["name"] if tools else None
        if name in PLANNER_TOOLS or response_format is not None:
            kind = "planner"
        else:
            kind = {BUILDER_TOOL: "visual", SCRIPT_TOOL: "script"}.get(name, "voice")
        self.calls[kind] += 1
        record = self.record
        # A build or a planner call runs beside the turn; only a voice call starts its clock.
        if kind == "voice" and record.requested is None:
            record.requested = time.perf_counter()
        inner = self._inner.start_turn(
            prompt,
            tools=tools,
            effort=effort,
            max_tokens=max_tokens,
            tool_choice=tool_choice,
            model=model,
            response_format=response_format,
        )
        ledgers = (self.ledger, self.ledgers[kind])
        return MeteredStream(inner, record, ledgers, kind, self.cancelled)

    async def aclose(self) -> None:
        await self._inner.aclose()


class SilentSynth:
    def __init__(self) -> None:
        self.worker = ThreadPoolExecutor(max_workers=1)

    def stream(self, text: str, stop: threading.Event) -> Iterator[np.ndarray]:
        yield np.zeros(SILENT_FRAME_SAMPLES, dtype=np.int16)


class TaggedSynth:
    def __init__(self, inner: PocketSynthesizer | SilentSynth) -> None:
        self._inner = inner
        self.worker = inner.worker
        self.last: str | None = None
        self.clauses = 0

    def stream(self, text: str, stop: threading.Event) -> Iterator[np.ndarray]:
        self.last = text
        self.clauses += 1
        yield from self._inner.stream(text, stop)


class BenchTransport(Connection):
    def __init__(self, synth: TaggedSynth) -> None:
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        super().__init__(pc)
        self._track = pc.getSenders()[0].track
        self._synth = synth
        self.ledger: list[Enqueued] = []
        self.frames: list[tuple[float, bool]] = []
        self.first_sound: float | None = None
        self.emitted = asyncio.Event()
        self.checks: list[tuple[float, str]] = []
        self.simulated: Counter[str] = Counter()
        self.wire: list[dict[str, object]] = []
        self.seat: tuple[str, int] | None = None
        self._held: dict[int, tuple[dict[str, object], asyncio.TimerHandle]] = {}
        self._epoch = 0
        self._barrier = 0
        self._revision = 0
        self._scene_id: str | None = None
        self._step = 0
        self._last_cue = 0

    async def play(self, pcm: np.ndarray) -> None:
        at = time.perf_counter()
        self.ledger.append(Enqueued(at, self._synth.last, self._synth.clauses, len(pcm)))
        await super().play(floored(pcm))

    async def send_json(self, payload: dict[str, object]) -> None:
        kind = payload["type"]
        if kind in ("caption", "lesson.cue"):
            self.wire.append(payload)
        if kind == "lesson.scene":
            self.checks.append((time.perf_counter(), str(payload["scene_id"])))
        elif kind == "lesson.attach":
            self._drop("barrier")
            self._epoch = payload["epoch"]
            self._barrier = self._revision = self._step = self._last_cue = 0
            self._scene_id = None
            if self.seat is not None:
                self._scene_id, self._step = self.seat
        elif kind == "lesson.cue":
            cue_id = int(payload["cue_id"])
            lead_s = int(payload["lead_ms"]) / 1000
            timer = asyncio.get_running_loop().call_later(lead_s, self._due, cue_id)
            self._held[cue_id] = (payload, timer)
        elif kind == "lesson.sync":
            # The page answers over the network, after the session has armed its wait.
            asyncio.get_running_loop().call_soon(self._sync, payload)

    def _answer(self, message: dict[str, object], label: str) -> None:
        self.simulated[label] += 1
        for handler in self._handlers:
            handler(message)

    def _ack(self, cue: dict[str, object], outcome: str, reason: str | None) -> None:
        ack = {
            "type": "lesson.ack",
            "epoch": cue["epoch"],
            "barrier": cue["barrier"],
            "cue_id": cue["cue_id"],
            "outcome": outcome,
            "reason": reason,
            "scene_id": self._scene_id,
            "step": self._step,
            "revision": self._revision,
        }
        self._answer(ack, "_".join(part for part in ("ack", outcome, reason) if part))

    def _due(self, cue_id: int) -> None:
        for held in sorted(n for n in self._held if n <= cue_id):
            cue, timer = self._held.pop(held)
            timer.cancel()
            tag = cue["tag"]
            if cue["epoch"] != self._epoch:
                reason = "stale_epoch"
            elif cue["barrier"] != self._barrier:
                reason = "stale_barrier"
            elif cue["revision"] != self._revision or cue["scene_id"] != self._scene_id:
                reason = "stale_revision"
            elif tag["kind"] == "step" and tag["n"] <= self._step:
                reason = "range"
            else:
                reason = None
            if reason is not None:
                self._ack(cue, "dropped", reason)
                continue
            if tag["kind"] == "scene":
                self._scene_id, self._step = tag["scene_id"], 1
            else:
                self._step = tag["n"]
            self._revision += 1
            self._last_cue = cue["cue_id"]
            self._ack(cue, "fired", None)

    def _drop(self, reason: str) -> None:
        for held in sorted(self._held):
            cue, timer = self._held.pop(held)
            timer.cancel()
            self._ack(cue, "dropped", reason)

    def _sync(self, sync: dict[str, object]) -> None:
        if sync["epoch"] != self._epoch:
            return
        self._drop("barrier")
        self._barrier = sync["barrier"]
        synced = {
            "type": "lesson.synced",
            "epoch": self._epoch,
            "barrier": self._barrier,
            "scene_id": self._scene_id,
            "step": self._step,
            "revision": self._revision,
            "last_cue": self._last_cue,
        }
        self._answer(synced, "synced")

    async def drain(self) -> None:
        while True:
            frame = await self._track.recv()
            at = time.perf_counter()
            real = bool(frame.to_ndarray().any())
            self.frames.append((at, real))
            if real and self.first_sound is None:
                self.first_sound = at
            self.emitted.set()

    async def wait_frames(self, ready: Callable[[], bool]) -> None:
        while not ready():
            self.emitted.clear()
            await self.emitted.wait()

    def idle_since(self, since: int) -> bool:
        tail = self.frames[max(since, len(self.frames) - IDLE_FRAMES) :]
        return len(tail) == IDLE_FRAMES and not any(real for _, real in tail)

    def real_times_since(self, since: int) -> list[float]:
        return [t for t, real in self.frames[since:] if real]

    async def close(self) -> None:
        for _, timer in self._held.values():
            timer.cancel()
        self._held.clear()
        await super().close()


class OutcomeWatch(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self.seen: set[str] = set()
        self.map_at: float | None = None
        self.map_source: str | None = None
        self.labels: dict[str, str] = {}
        self.event = asyncio.Event()

    def filter(self, record: logging.LogRecord) -> bool:
        if record.msg.startswith(("turn.spoken ", "turn.failed ")):
            self.seen.add(str(record.args[0]))
            self.event.set()
        elif record.msg.startswith("map.result ") and self.map_at is None:
            self.map_at = time.perf_counter()
            self.map_source = record.msg.split()[1].removeprefix("source=")
        elif record.msg.startswith("reply.label "):
            self.labels[str(record.args[0])] = str(record.args[1])
        return True

    async def wait(self, turn_id: str) -> None:
        while turn_id not in self.seen:
            self.event.clear()
            await self.event.wait()


class Seed(NamedTuple):
    acked: Cursor
    asked: set[tuple[str, int]]
    history: list[tuple[str, str]]
    turns: int


class Measured(NamedTuple):
    sample: Sample
    reply: str
    spoken: list[str]
    label: str | None
    wire: list[dict[str, object]]


class Bench:
    def __init__(
        self,
        loop_task: asyncio.Task[None],
        drain_task: asyncio.Task[None],
        source: ScriptedSource,
        transport: BenchTransport,
        reasoning: MeteredReasoning,
        synth: TaggedSynth,
        watch: OutcomeWatch,
        loop: TurnLoop,
        started: float,
        capture: Capture | None,
    ) -> None:
        self._loop_task = loop_task
        self._drain_task = drain_task
        self._source = source
        self.transport = transport
        self.reasoning = reasoning
        self._synth = synth
        self.watch = watch
        self._loop = loop
        self.started = started
        self._capture = capture
        self._dispatched = loop._dispatched

    @classmethod
    def boot(
        cls,
        cfg: Settings,
        models: Models,
        inner: ReasoningClient,
        request: SessionRequest,
        planned: bool,
        plan: LessonPlan | None = None,
        stub_scenes: bool = False,
        capture: Capture | None = None,
        scripts: dict[str, list[ScriptChunk]] | None = None,
        seed: Seed | None = None,
    ) -> "Bench":
        reasoning = MeteredReasoning(inner)
        transport = BenchTransport(models.synth)
        source = ScriptedSource()
        build = stub_build if stub_scenes else build_scene
        loop = build_loop(
            cfg,
            models,
            reasoning,
            source,
            transport,
            request,
            planned=planned,
            build=build,
            lesson=plan,
        )
        lesson = loop._lesson
        if scripts is not None:
            lesson.scripts = dict(scripts)
        if seed is not None:
            lesson.acked, lesson.asked = seed.acked, set(seed.asked)
            # The loop dispatches the opening only while no turn has been dispatched.
            loop._dispatched = seed.turns
            n = 1
            loop._transcript.learner("turn-1", OPENING_TEXT)
            for role, text in seed.history:
                if role == "user":
                    n += 1
                    loop._transcript.learner(f"turn-{n}", text)
                else:
                    loop._transcript.tutor(f"turn-{n}", text)
            if seed.acked.scene:
                transport.seat = (plan.scenes[seed.acked.scene - 1].id, seed.acked.step)
        watch = OutcomeWatch()
        logging.getLogger("tutor.session").addFilter(watch)
        reasoning.begin()
        started = time.perf_counter()
        loop_task = asyncio.create_task(loop.run(), name="bench-loop")
        drain_task = asyncio.create_task(transport.drain(), name="bench-drain")
        return cls(
            loop_task,
            drain_task,
            source,
            transport,
            reasoning,
            models.synth,
            watch,
            loop,
            started,
            capture,
        )

    @property
    def lesson(self) -> LessonState:
        return self._loop._lesson

    async def turn(self, learner: str | None, utterance: int = 0, sample: bool = True) -> Measured:
        transport = self.transport
        if learner is None:
            since = ledger_since = wire_since = 0
            record, t0 = self.reasoning.record, self.started
        else:
            transport.flush_playout()
            since = len(transport.frames)
            await transport.wait_frames(lambda: transport.idle_since(since))
            ledger_since, wire_since = len(transport.ledger), len(transport.wire)
            record = self.reasoning.begin()
            self._synth.last = None
            t0 = time.perf_counter()
            self._source.inject(EndOfTurn(text=learner))
        self._dispatched += 1
        turn_id = f"turn-{self._dispatched}"
        await self.watch.wait(turn_id)
        spoken_at = len(transport.frames)

        played = transport.ledger[ledger_since:]
        model = model_text(record.streams)
        lengths = [entry.samples for entry in played]
        m = next((n for n, entry in enumerate(played) if is_model(entry.text, model)), None)
        needed = 1 if m is None else substance_frame_index(lengths, m) + 1
        await transport.wait_frames(
            lambda: (
                len(transport.real_times_since(since)) >= needed or transport.idle_since(spoken_at)
            )
        )

        reply = "\n".join("".join(deltas) for deltas in record.streams)
        if self._capture is not None:
            self._capture.write(self._dispatched, utterance, sample, len(reply))

        real_times = transport.real_times_since(since)
        first_sound = real_times[0] if real_times else None
        substance = substance_frame_time(lengths, m, real_times) if m is not None else None
        before = played[:m] if m is not None else played
        voice = record.voice_usage
        measured = Sample(
            first_sound_ms=None if first_sound is None else int((first_sound - t0) * 1000),
            substance_ms=None if substance is None else int((substance - t0) * 1000),
            first_content_delta_ms=record.first_spoken_ms,
            stages=stage_clauses(before),
            silent=m is None,
            audio_ms=sum(entry.samples for entry in played) * 1000 // TTS_SAMPLE_RATE,
            voice_usd=None if voice is None else turn_cost_usd(voice),
            utterance=utterance,
        )
        spoken = spoken_clauses(played)
        label = self.watch.labels.get(turn_id)
        return Measured(measured, reply, spoken, label, transport.wire[wire_since:])

    async def aclose(self) -> None:
        await self._loop.aclose()
        self._source.close()
        try:
            await self._loop_task
        finally:
            self._drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._drain_task
            logging.getLogger("tutor.session").removeFilter(self.watch)
            await self.transport.close()


class TagRead(NamedTuple):
    tags: list[str]
    valid: bool
    dropped: dict[str, int]
    placement_errors: int
    leaked: int
    cues: list[str]
    cue_placement_errors: int


def classify_tags(
    reply: str, spoken: list[str], state: LessonState, sentence_rule: bool
) -> TagRead:
    ends = ".?!" if sentence_rule else ".?!;:,"
    probe = copy.deepcopy(state)
    splitter = TagSplitter()
    items = [*splitter.feed(reply), *splitter.finish()]
    tags: list[str] = []
    cues: list[str] = []
    dropped: Counter[str] = Counter()
    valid = True
    misplaced = 0
    cue_misplaced = 0
    at = 0
    since_cue = ""
    for item in items:
        if isinstance(item, str):
            continue
        marker = parse_marker(item)
        kind = tag_name(item)
        cue = None
        if isinstance(marker, str):
            valid = False
            tags.append(kind)
            dropped[f"{kind}:{marker}"] += 1
        else:
            check = probe.step_tag if marker.kind == "step" else probe.scene_tag
            reason = check(marker.n)
            if reason is None:
                cue = f"{marker.kind} {marker.n}"
            if reason != REPEAT:
                tags.append(f"{marker.kind} {marker.n}")
            if reason not in (None, REPEAT):
                valid = False
                dropped[f"{marker.kind}:{reason}"] += 1
        start = reply.index(f"<{item.text}>", at)
        text = reply[at:start].rstrip()
        if text and text[-1] not in ends:
            misplaced += 1
        # A tag that became no cue is gone from what the page receives, so a cue is placed by
        # the speech since the previous cue, not by whatever tag was written just before it.
        since_cue += reply[at:start]
        if cue is not None:
            cues.append(cue)
            heard = since_cue.rstrip()
            if heard and heard[-1] not in ends:
                cue_misplaced += 1
            since_cue = ""
        at = start + len(item.text) + 2
    said = [text.lower() for text in spoken]
    leaked = sum(
        1 for text in said for name in TAG_NAMES if f"<{name}" in text or f"</{name}" in text
    )
    return TagRead(tags, valid, dict(dropped), misplaced, leaked, cues, cue_misplaced)


def qualified(passed: int, leaked: int, groups: dict[str, int]) -> bool:
    covered = all(groups.get(group, 0) == SAMPLES // len(GROUPS) for group in GROUPS)
    return passed >= FLOOR and leaked == 0 and covered


def scenario_verdict(passed: int, leaked: int, n: int, groups: dict[str, int]) -> str:
    if n < SAMPLES:
        return f"verdict: scenarios passed {passed}/{n}, not a qualification run"
    line = (
        f"verdict: scenarios passed {passed}/{n} against the floor of {FLOOR}, leaked {leaked}/{n}"
    )
    return line + ("" if qualified(passed, leaked, groups) else ", FAIL")


def seen_verdict(passed: int, leaked: int, n: int, groups: dict[str, int]) -> str:
    line = f"verdict as seen: scenarios passed {passed}/{n} on the cues the page receives"
    if n < SAMPLES:
        return f"{line}, not a qualification run"
    line += f", against the floor of {FLOOR}, leaked {leaked}/{n}"
    return line + ("" if qualified(passed, leaked, groups) else ", FAIL")


class SetupTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    learner: str | None
    reply: str


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    group: Literal["opening", "progress", "question", "answer", "boundary", "tangent"]
    setup: list[SetupTurn]
    target: Cursor
    asked: list[int]
    learner: str | None
    sequences: list[list[str]]
    question: bool
    terms: list[str]
    reveal_forbidden: list[str]
    requires_scene: int | None
    forbids_scene: bool


class ScenarioResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tags: list[str]
    tags_valid: bool
    placement_errors: int
    dropped: dict[str, int]
    progress_ok: bool
    scene_ok: bool
    reveal_ok: bool
    asked: bool | None
    leaked: int
    opening: bool
    passed: bool
    seen_tags: list[str]
    seen_passed: bool


def tag_checks(tags: list[str], scenario: Scenario) -> tuple[bool, bool, bool]:
    scenes = [tag for tag in tags if tag.startswith("scene ")]
    if scenario.requires_scene is not None:
        scene_ok = f"scene {scenario.requires_scene}" in scenes
    else:
        scene_ok = not (scenario.forbids_scene and scenes)
    return tags in scenario.sequences, scene_ok, not set(tags) & set(scenario.reveal_forbidden)


def evaluate_scenario(
    reply: str, spoken: list[str], state: LessonState, scenario: Scenario, sentence_rule: bool
) -> ScenarioResult:
    read = classify_tags(reply, spoken, state, sentence_rule)
    said = " ".join(spoken).strip()
    asked = None
    if scenario.question:
        asked = said.endswith("?") and all(term.lower() in said.lower() for term in scenario.terms)
    progress_ok, scene_ok, reveal_ok = tag_checks(read.tags, scenario)
    passed = (
        read.valid
        and progress_ok
        and scene_ok
        and reveal_ok
        and asked is not False
        and read.placement_errors == 0
        and read.leaked == 0
    )
    seen_passed = (
        all(tag_checks(read.cues, scenario))
        and asked is not False
        and read.cue_placement_errors == 0
        and read.leaked == 0
    )
    return ScenarioResult(
        tags=read.tags,
        tags_valid=read.valid,
        placement_errors=read.placement_errors,
        dropped=read.dropped,
        progress_ok=progress_ok,
        scene_ok=scene_ok,
        reveal_ok=reveal_ok,
        asked=asked,
        leaked=read.leaked,
        opening=scenario.learner is None,
        passed=passed,
        seen_tags=read.cues,
        seen_passed=seen_passed,
    )


class Fixture(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_digest: str
    cases: list[Scenario]

    @model_validator(mode="after")
    def _one_opening_first(self) -> Self:
        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("case ids repeat")
        for case in self.cases:
            learners = [turn.learner for turn in case.setup] + [case.learner]
            if learners[0] is not None or None in learners[1:]:
                raise ValueError(f"{case.id}: only a case's first turn is the spontaneous opening")
        return self


class ListeningOutcome(BaseModel):
    sentence_boundaries_only: bool


class HarnessError(Exception):
    pass


def replay(plan: LessonPlan, case: Scenario) -> Seed:
    state = LessonState()
    state.adopt(plan)
    history: list[tuple[str, str]] = []
    for turn in case.setup:
        splitter = TagSplitter()
        items = [*splitter.feed(turn.reply), *splitter.finish()]
        for item in items:
            if isinstance(item, str):
                continue
            marker = parse_marker(item)
            if isinstance(marker, str):
                raise HarnessError(f"{case.id}: setup tag <{item.text}> is {marker}")
            check = state.step_tag if marker.kind == "step" else state.scene_tag
            reason = check(marker.n)
            if reason not in (None, REPEAT):
                raise HarnessError(f"{case.id}: setup tag <{item.text}> refused: {reason}")
        state.acked, state.sent = state.position(), []
        if turn.learner is not None:
            history.append(("user", " ".join(turn.learner.split())))
        said = " ".join("".join(item for item in items if isinstance(item, str)).split())
        if said:
            history.append(("assistant", said))
    if state.acked != case.target:
        raise HarnessError(
            f"{case.id}: the setup reached scene {state.acked.scene} step {state.acked.step}, "
            f"not scene {case.target.scene} step {case.target.step}"
        )
    asked = {(plan.scenes[case.target.scene - 1].id, n) for n in case.asked}
    return Seed(state.acked, asked, history, len(case.setup))


def rebuilt_reply(wire: list[dict[str, object]]) -> str:
    # The session sends a chunk's cues right after its caption; each fires as that chunk starts.
    said: list[tuple[list[str], str]] = []
    for payload in wire:
        if payload["type"] == "caption":
            said.append(([], str(payload["text"])))
        else:
            tag = payload["tag"]
            said[-1][0].append(f"<{tag['kind']} {tag['n']}>")
    return " ".join(part for tags, text in said for part in (*tags, text))


async def write_scripts(
    reasoning: MeteredReasoning, plan: LessonPlan, subject: str, starting_from: str
) -> dict[str, list[ScriptChunk]]:
    fields = TurnLoopConfig.model_fields
    scripts: dict[str, list[ScriptChunk]] = {}
    for n, scene in enumerate(plan.scenes, start=1):
        calls = reasoning.calls["script"]
        start = time.perf_counter()
        script = await write_script(
            reasoning,
            subject,
            starting_from,
            # fixture plans carry no map, so no running example
            None,
            plan,
            n,
            model=fields["script_model"].default,
            effort=fields["script_effort"].default,
            max_tokens=fields["script_max_tokens"].default,
            timeout_s=SCRIPT_TIMEOUT_S,
            told=Told(),
            answers=[],
        )
        ms = int((time.perf_counter() - start) * 1000)
        attempts = reasoning.calls["script"] - calls
        if isinstance(script, str):
            raise HarnessError(
                f"the script for scene {n} ({scene.id}) failed after {attempts} attempts: {script}"
            )
        print(f"script scene={n} ms={ms} attempts={attempts}", file=sys.stderr)
        scripts[scene.id] = script
    return scripts


def run_order(cases: list[Scenario]) -> tuple[list[Scenario], list[Scenario]]:
    measured = sorted(cases, key=lambda case: GROUPS.index(case.group))
    warmups = [case for case in measured if case.group != "opening"][:WARMUP]
    return warmups, measured


def prepare_out(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"{path} already holds a run")


class Scored(NamedTuple):
    reply: str
    spoken: list[str]
    label: str | None
    first_sound_ms: int | None
    result: ScenarioResult


def write_case(out: Path, case_id: str, scored: Scored) -> None:
    body = {
        "reply": scored.reply,
        "spoken": scored.spoken,
        "label": scored.label,
        "first_sound_ms": scored.first_sound_ms,
        "result": scored.result.model_dump(mode="json"),
    }
    (out / f"{case_id}.json").write_text(json.dumps(body, indent=2, ensure_ascii=True) + "\n")


async def run_scenarios(
    cases: list[Scenario], out: Path, run_case: Callable[[Scenario], Awaitable[Scored]]
) -> list[ScenarioResult]:
    warmups, measured = run_order(cases)
    for case in warmups:
        await run_case(case)
    results: list[ScenarioResult] = []
    for case in measured:
        scored = await run_case(case)
        write_case(out, case.id, scored)
        results.append(scored.result)
    return results


class ConnectSample(BaseModel):
    first_audio_frame_ms: int | None
    map_ms: int | None
    map_source: str | None


def first_scene_checked(checks: Sequence[tuple[float, str]], plan: LessonPlan) -> float | None:
    first = plan.scenes[0].id
    return next((at for at, scene_id in checks if scene_id == first), None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--soak", type=int, default=None)
    parser.add_argument("--subject", default=None)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--starting-from", default=STARTING_FROM)
    parser.add_argument("--model", default=None)
    parser.add_argument("--capture", type=Path, default=None)
    parser.add_argument("--silent-synth", action="store_true", default=False)
    parser.add_argument("--plan", type=Path, default=None)
    parser.add_argument("--stub-scenes", action="store_true", default=False)
    parser.add_argument("--scenarios", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--connect", action="store_true", default=False)
    return parser


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    synthetic = [
        flag
        for flag, given in (
            ("--silent-synth", args.silent_synth),
            ("--stub-scenes", args.stub_scenes),
            ("--plan", args.plan is not None),
            ("--scenarios", args.scenarios is not None),
        )
        if given
    ]
    mixed = synthetic + [
        flag
        for flag, given in (("--out", args.out is not None), ("--connect", args.connect))
        if given
    ]
    if args.soak is not None and mixed:
        parser.error(
            f"--soak runs the unplanned loop on Pocket TTS and takes none of {', '.join(mixed)}"
        )
    if args.connect and synthetic:
        parser.error(f"--connect times the real path and takes none of {', '.join(synthetic)}")
    if args.scenarios is not None and (
        args.plan is None or not args.stub_scenes or args.out is None
    ):
        parser.error("--scenarios needs --plan, --stub-scenes and --out")
    if args.out is not None and args.scenarios is None:
        parser.error("--out holds the reply files of a --scenarios run")
    return args


def planned(args: argparse.Namespace) -> bool:
    return args.plan is not None or args.connect


def ledger_line(prefix: str, ledger: UsageLedger) -> str:
    return (
        f"{prefix}turns={ledger.turns} prompt_tokens={ledger.total.prompt_tokens} "
        f"completion_tokens={ledger.total.completion_tokens} "
        f"cost_usd={ledger.cost_usd():.6f} list_usd={ledger.cost_usd():.6f}"
    )


def pool(into: UsageLedger, ledger: UsageLedger) -> None:
    into.turns += ledger.turns
    into.total = add_usage(into.total, ledger.total)
    into.usd += ledger.usd


def report(
    cfg: Settings,
    args: argparse.Namespace,
    samples: list[Sample],
    reasoning: MeteredReasoning,
) -> None:
    print(
        "time to first sound: first 48 kHz frame carrying the first synthesized clause leaving "
        "the playout track after the scripted EndOfTurn is injected, or after the loop starts for "
        "the spontaneous opening; this is the first spoken word. Excludes endpointing, "
        "recognition and the browser."
    )
    print(
        "time to substance: frame carrying the first sample synthesized from a model-authored "
        "clause; the lead-in and stage sentences do not count. Frame granularity 20 ms."
    )
    print("first content delta: the model's first spoken delta after the turn's first voice call.")
    print(
        "map, route and scene calls, scene builds and script writes run beside the turns, not "
        "inside them: a turn's cost is its voice calls, and the planner, visual and script ledger "
        "lines carry the rest. With --plan the loop is handed the lesson in the file and makes no "
        "map or route call, and with --stub-scenes every build is a stub that never reaches the "
        "model. The page is simulated: it records each lesson.scene, fires each lesson.cue after "
        "its lead and answers each lesson.sync."
    )
    print(
        "a one-LSB floor is applied to every buffer before playout so an all-zero frame is exactly "
        "padding; it is inaudible and only serves attribution."
    )
    print(
        "cost is list price from the usage chunk that ends each stream; a stream cancelled or "
        "failed before that chunk has an unknown cost and is left out of the cost lines."
    )
    synth_field = "  synth=silent" if args.silent_synth else ""
    print(
        f"model={cfg.reasoning_model}{synth_field}  samples={len(samples)} "
        f"(plus {WARMUP} discarded warm-ups)  "
        f"subject={subject_for(args.root, args.subject)!r}  root={args.root}  "
        f"starting_from={args.starting_from!r}  planned={planned(args)}  plan={args.plan}  "
        f"stub_scenes={args.stub_scenes}  "
        f"planner_model={cfg.planner_model or cfg.reasoning_model}  "
        f"planner_effort={cfg.planner_effort}  builder=library  "
        f"scene_timeout_s={cfg.scene_timeout_s}  scene_max_tokens={cfg.scene_max_tokens}  "
        f"scene_rounds={cfg.scene_rounds}  scene_effort={cfg.scene_effort}  "
        f"scene_model={cfg.scene_model or cfg.reasoning_model}"
    )

    def measured(label: str, values: list[int]) -> None:
        if args.silent_synth:
            print(f"{label:34s} not measured")
        else:
            summarize(label, values)

    # Every planned run takes the split reply, whose voice deltas hold only the label and the
    # reaction, so no prepared chunk is ever read as substance.
    split = planned(args)
    measured(
        "time to first sound", [s.first_sound_ms for s in samples if s.first_sound_ms is not None]
    )
    if split:
        print(f"{'time to substance':34s} not measured on the split reply")
    else:
        measured(
            "time to substance", [s.substance_ms for s in samples if s.substance_ms is not None]
        )
    summarize(
        "first content delta (model, from first request)",
        [s.first_content_delta_ms for s in samples if s.first_content_delta_ms is not None],
    )
    measured("audio length per turn", [s.audio_ms for s in samples])
    priced = [s.voice_usd for s in samples if s.voice_usd is not None]
    summarize_usd("cost per turn (list)", priced)
    print(f"turns with unknown cost {len(samples) - len(priced)}/{len(samples)}")
    if split:
        print("stage sentences before substance not measured on the split reply")
        print("silent turns not measured on the split reply")
    else:
        stages = [s.stages for s in samples if not s.silent]
        if stages:
            print(f"stage sentences before substance median={int(statistics.median(stages))}")
        silent = sum(1 for s in samples if s.silent)
        print(f"silent turns {silent}/{len(samples)}")
    print(ledger_line("", reasoning.ledger))
    print(ledger_line("voice ", reasoning.ledgers["voice"]))
    print(ledger_line("visual ", reasoning.ledgers["visual"]))
    print(ledger_line("planner ", reasoning.ledgers["planner"]))
    print(ledger_line("script ", reasoning.ledgers["script"]))
    print(
        f"voice calls closed at the label: {reasoning.cancelled['voice']} of "
        f"{reasoning.calls['voice']}, no usage recorded"
    )


def report_page(simulated: Counter[str]) -> None:
    counts = " ".join(f"{label}={count}" for label, count in sorted(simulated.items()))
    print(f"simulated page answers, no browser: {counts or 'none'}")


def report_scenarios(samples: list[Sample], sentence_rule: bool) -> None:
    n = len(samples)
    print(
        "scenario checks read each tag where the reply wrote it: a tag is placed at the reply's "
        f"start, after another tag, or after one of {'.?!' if sentence_rule else '.?!;:,'}. "
        "Asked is a proxy, a final question mark and every required term, case-insensitive, "
        "not a semantic judge. Each case is seeded at its target, not replayed through the voice; "
        "the plan and the builds are scripted and each scene's script is written once per run. "
        "The reply scored is rebuilt from the captions and cues sent to the page."
    )
    placed = sum(1 for s in samples if s.tags_valid and s.placement_errors == 0)
    print(f"tags valid and placed {placed}/{n}")
    print(f"tags as scripted {sum(1 for s in samples if s.progress_ok)}/{n}")
    asking = [s for s in samples if s.asked is not None]
    print(f"asked, proxy {sum(1 for s in asking if s.asked)}/{len(asking)}")
    scenes = [s for s in samples if s.group in ("boundary", "tangent")]
    print(f"scene tags as required {sum(1 for s in scenes if s.scene_ok)}/{len(scenes)}")
    openings = [s for s in samples if s.opening]
    print(f"openings passed {sum(1 for s in openings if s.scenario_pass)}/{len(openings)}")
    dropped = sum((Counter(s.dropped) for s in samples), Counter())
    counts = " ".join(f"{key}={count}" for key, count in sorted(dropped.items()))
    print(f"tags dropped: {counts or 'none'}")
    groups = Counter(s.group for s in samples)
    for group in GROUPS:
        passed = sum(1 for s in samples if s.group == group and s.scenario_pass)
        print(f"{group} passed {passed}/{groups[group]}")
    leaked = sum(1 for s in samples if s.leaked)
    passed = sum(1 for s in samples if s.scenario_pass)
    print(seen_verdict(sum(1 for s in samples if s.seen_pass), leaked, n, dict(groups)))
    print(scenario_verdict(passed, leaked, n, dict(groups)))


def connect_series(label: str, values: list[int | None]) -> str:
    observed = sorted(value for value in values if value is not None)
    line = f"{label}: observed {len(observed)} missing {len(values) - len(observed)}"
    if observed:
        p95 = observed[max(0, int(len(observed) * 0.95) - 1)]
        line += f" median={int(statistics.median(observed))}ms p95={p95}ms max={observed[-1]}ms"
    return line


def report_connect(cfg: Settings, samples: list[ConnectSample], bound_s: float) -> None:
    print(
        "connect: each sample is a fresh loop on an empty map store, the real map call, the voice "
        "and Pocket TTS, with t0 taken immediately before the loop's task is created. First audio "
        "is the first non-silent frame leaving the outbound track, the greeting on a fresh map; "
        "map is the map.result line, the map core landing. Excluded: model loading before t0, "
        "browser output and the rest of the map, the probe and the lesson after it; a simulated "
        "page answers the lesson messages. A sample that reaches the bound is kept with its nulls."
    )
    print(
        f"planner_model={cfg.planner_model or cfg.reasoning_model}  "
        f"planner_effort={cfg.planner_effort}  map_max_tokens={cfg.map_max_tokens}  "
        f"map_timeout_s={cfg.map_timeout_s:g}  voice_model={cfg.reasoning_model}  "
        f"bound_s={bound_s:g}  samples={len(samples)} (plus {WARMUP} discarded warm-ups)"
    )
    print(
        connect_series(
            "connect to first outbound synthesized audio frame (the greeting on a fresh map)",
            [s.first_audio_frame_ms for s in samples],
        )
    )
    print(connect_series("connect to map.result", [s.map_ms for s in samples]))
    print(f"map fresh {sum(1 for s in samples if s.map_source == 'fresh')}/{len(samples)}")
    complete = sum(
        1 for s in samples if s.first_audio_frame_ms is not None and s.map_ms is not None
    )
    print(f"measurement complete {complete}/{len(samples)}")


def summarize_usd(label: str, values: list[float]) -> None:
    if not values:
        print(f"{label:34s} no samples")
        return
    ordered = sorted(values)
    p95 = ordered[max(0, int(len(ordered) * 0.95) - 1)]
    print(
        f"{label:34s} n={len(ordered):3d} median={statistics.median(ordered):.6f} "
        f"p95={p95:.6f} min={ordered[0]:.6f} max={ordered[-1]:.6f}"
    )


def summarize_series(label: str, values: list[int], unit: str) -> None:
    if not values:
        print(f"{label:34s} no samples")
        return
    ordered = sorted(values)
    print(
        f"{label:34s} n={len(ordered):3d} min={ordered[0]:6d}{unit} "
        f"median={int(statistics.median(ordered)):6d}{unit} max={ordered[-1]:6d}{unit}"
    )


def present(samples: Sequence[Sample], key: Callable[[Sample], int | None]) -> list[int]:
    return [value for value in map(key, samples) if value is not None]


def report_soak(
    cfg: Settings,
    args: argparse.Namespace,
    turns: list[tuple[float, Sample]],
    records: list[SoakRecord],
    ledger: UsageLedger,
) -> None:
    print(
        f"soak: {args.soak} min of scripted turns through the assembled loop with no plan, on "
        "Pocket TTS, every turn kept "
        f"with its offset from the first turn; powermetrics sampled every {SOAK_SAMPLE_S} s "
        "alongside this process's rss and system swap."
    )
    print(
        "throttling: powermetrics on this machine prints no throttling line; the thermal "
        "pressure level (Nominal, Moderate, Heavy, Trapping, Sleeping) and the P-cluster active "
        "frequency are the throttling signals."
    )
    print(
        f"model={cfg.reasoning_model}  subject={subject_for(args.root, args.subject)!r}  "
        f"root={args.root}  starting_from={args.starting_from!r}"
    )
    summarize_series("cpu power", [r.power.cpu_power_mw for r in records], "mW")
    summarize_series("combined power", [r.power.combined_power_mw for r in records], "mW")
    summarize_series("p-cluster frequency", [r.power.p_cluster_mhz for r in records], "MHz")
    summarize_series("e-cluster frequency", [r.power.e_cluster_mhz for r in records], "MHz")
    rss = [r.rss_mb for r in records]
    swap = [r.swap_used_mb for r in records]
    early, late = edge_buckets([r.at for r in records], args.soak, SOAK_EDGE_MIN)
    summarize_series("process rss", rss, "MB")
    summarize_series("swap used", swap, "MB")
    summarize_series(f"process rss, first {SOAK_EDGE_MIN} min", [rss[n] for n in early], "MB")
    summarize_series(f"process rss, last {SOAK_EDGE_MIN} min", [rss[n] for n in late], "MB")
    summarize_series(f"swap used, first {SOAK_EDGE_MIN} min", [swap[n] for n in early], "MB")
    summarize_series(f"swap used, last {SOAK_EDGE_MIN} min", [swap[n] for n in late], "MB")
    levels = Counter(r.power.pressure for r in records)
    counts = " ".join(f"{level}={count}" for level, count in sorted(levels.items()))
    print(f"{'pressure levels':34s} n={len(records):3d} {counts}")

    samples = [sample for _, sample in turns]
    first, last = edge_buckets([at for at, _ in turns], args.soak, SOAK_EDGE_MIN)
    head = [samples[n] for n in first]
    tail = [samples[n] for n in last]
    summarize("time to first sound", present(samples, lambda s: s.first_sound_ms))
    summarize("time to substance", present(samples, lambda s: s.substance_ms))
    summarize(f"first sound, first {SOAK_EDGE_MIN} min", present(head, lambda s: s.first_sound_ms))
    summarize(f"first sound, last {SOAK_EDGE_MIN} min", present(tail, lambda s: s.first_sound_ms))
    summarize(f"substance, first {SOAK_EDGE_MIN} min", present(head, lambda s: s.substance_ms))
    summarize(f"substance, last {SOAK_EDGE_MIN} min", present(tail, lambda s: s.substance_ms))
    summarize(
        "first content delta (model, from first request)",
        present(samples, lambda s: s.first_content_delta_ms),
    )
    print(f"turns={len(samples)}")
    silent = sum(1 for s in samples if s.silent)
    print(f"silent turns {silent}/{len(samples)}")
    print(ledger_line("", ledger))


def turn_line(sample: Sample) -> str:
    return (
        f"first_sound_ms={sample.first_sound_ms} substance_ms={sample.substance_ms} "
        f"stages={sample.stages} silent={sample.silent} audio_ms={sample.audio_ms}"
    )


async def soak(
    cfg: Settings,
    args: argparse.Namespace,
    models: Models,
    inner: ReasoningClient,
    request: SessionRequest,
) -> int:
    sampler = await Sampler.start()
    try:
        if not await sampler.first_block():
            print(
                "powermetrics needs root: run this from a terminal where sudo can prompt, "
                "never under sudo as a whole"
            )
            return 2
        utterances = utterances_for(request.folder)
        bench = Bench.boot(cfg, models, inner, request, False)
        turns: list[tuple[float, Sample]] = []
        try:
            print(f"soak start {await machine_state()}", flush=True)
            started = time.perf_counter()
            sampler.rebase()
            while (at := time.perf_counter() - started) < args.soak * 60:
                n = len(turns)
                heard = await bench.turn(utterances[n % len(utterances)], n % len(utterances))
                turns.append((at, heard.sample))
                print(f"turn={n + 1} t={int(at)}s {turn_line(heard.sample)}", file=sys.stderr)
            print(f"soak end {await machine_state()}", flush=True)
        finally:
            await bench.aclose()
    finally:
        await sampler.aclose()
    report_soak(cfg, args, turns, sampler.records, bench.reasoning.ledger)
    return 0


async def run_utterances(
    cfg: Settings,
    args: argparse.Namespace,
    models: Models,
    inner: ReasoningClient,
    request: SessionRequest,
    plan: LessonPlan | None,
) -> int:
    utterances = utterances_for(request.folder)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    capture = Capture(
        CAPTURE_DIR / "replies.jsonl" if args.capture is None else args.capture, started
    )
    total = WARMUP + args.samples
    bench = Bench.boot(
        cfg, models, inner, request, planned(args), plan, args.stub_scenes, capture=capture
    )
    samples: list[Sample] = []
    try:
        print(f"start {await machine_state()}", flush=True)
        if planned(args):
            await bench.turn(None, sample=False)
        for n in range(total):
            heard = await bench.turn(
                utterances[n % len(utterances)], n % len(utterances), n >= WARMUP
            )
            if n >= WARMUP:
                samples.append(heard.sample)
            print(f"turn={n + 1}/{total} {turn_line(heard.sample)}", file=sys.stderr)
    finally:
        await bench.aclose()
    report(cfg, args, samples, bench.reasoning)
    report_page(bench.transport.simulated)
    return 0


async def run_fixture(
    cfg: Settings,
    args: argparse.Namespace,
    models: Models,
    inner: ReasoningClient,
    request: SessionRequest,
    plan: LessonPlan,
    fixture: Fixture,
    sentence_rule: bool,
) -> int:
    seeds = {case.id: replay(plan, case) for case in fixture.cases if case.learner is not None}
    runs: list[tuple[Sample, MeteredReasoning, Counter[str]]] = []
    print(f"start {await machine_state()}", flush=True)
    scripter = MeteredReasoning(inner)
    scripts = await write_scripts(scripter, plan, request.subject, request.starting_from)
    written = {
        scene_id: [chunk.model_dump(mode="json") for chunk in chunks]
        for scene_id, chunks in scripts.items()
    }
    (args.out / "scripts.json").write_text(json.dumps(written, indent=2, ensure_ascii=True) + "\n")

    async def run_case(case: Scenario) -> Scored:
        seed = seeds.get(case.id)
        bench = Bench.boot(
            cfg,
            models,
            inner,
            request,
            planned(args),
            plan,
            args.stub_scenes,
            scripts=scripts,
            seed=seed,
        )
        state = LessonState()
        state.adopt(plan)
        if seed is not None:
            state.acked, state.asked = seed.acked, set(seed.asked)
        try:
            heard = await bench.turn(case.learner)
        finally:
            await bench.aclose()
        reply = rebuilt_reply(heard.wire)
        result = evaluate_scenario(reply, heard.spoken, state, case, sentence_rule)
        fields = result.model_dump(exclude={"reveal_ok", "passed", "seen_tags", "seen_passed"})
        sample = heard.sample.model_copy(
            update={
                **fields,
                "scenario_id": case.id,
                "group": case.group,
                "scenario_pass": result.passed,
                "seen_pass": result.seen_passed,
            }
        )
        runs.append((sample, bench.reasoning, bench.transport.simulated))
        print(
            f"case={case.id} {turn_line(sample)} label={heard.label} tags={result.tags} "
            f"passed={result.passed}",
            file=sys.stderr,
        )
        return Scored(reply, heard.spoken, heard.label, sample.first_sound_ms, result)

    results = await run_scenarios(fixture.cases, args.out, run_case)
    measured = runs[len(runs) - len(results) :]
    totals = MeteredReasoning(inner)
    for reasoning in (scripter, *(reasoning for _, reasoning, _ in measured)):
        pool(totals.ledger, reasoning.ledger)
        for kind, ledger in reasoning.ledgers.items():
            pool(totals.ledgers[kind], ledger)
        totals.calls += reasoning.calls
        totals.cancelled += reasoning.cancelled
    samples = [sample for sample, _, _ in measured]
    report(cfg, args, samples, totals)
    report_page(sum((simulated for _, _, simulated in measured), Counter()))
    report_scenarios(samples, sentence_rule)
    return 0


async def connect_sample(
    cfg: Settings,
    models: Models,
    inner: ReasoningClient,
    request: SessionRequest,
    bound_s: float,
) -> tuple[ConnectSample, Counter[str]]:
    with tempfile.TemporaryDirectory() as state:
        fresh = cfg.model_copy(update={"state_dir": Path(state)})
        bench = Bench.boot(fresh, models, inner, request, True)
        transport, watch = bench.transport, bench.watch

        def since_t0(at: float | None) -> int | None:
            return None if at is None else int((at - bench.started) * 1000)

        try:
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(bound_s):
                    await transport.wait_frames(
                        lambda: transport.first_sound is not None and watch.map_at is not None
                    )
            sample = ConnectSample(
                first_audio_frame_ms=since_t0(transport.first_sound),
                map_ms=since_t0(watch.map_at),
                map_source=watch.map_source,
            )
            return sample, transport.simulated
        finally:
            await bench.aclose()


async def run_connect(
    cfg: Settings,
    args: argparse.Namespace,
    models: Models,
    inner: ReasoningClient,
    request: SessionRequest,
) -> int:
    bound_s = 2 * cfg.map_timeout_s + 60
    total = WARMUP + args.samples
    samples: list[ConnectSample] = []
    simulated: Counter[str] = Counter()
    print(f"start {await machine_state()}", flush=True)
    for n in range(total):
        sample, page = await connect_sample(cfg, models, inner, request, bound_s)
        if n >= WARMUP:
            samples.append(sample)
            simulated += page
        fields = " ".join(f"{key}={value}" for key, value in sample.model_dump().items())
        print(f"connect={n + 1}/{total} {fields}", file=sys.stderr)
    report_page(simulated)
    report_connect(cfg, samples, bound_s)
    return 0


async def main() -> int:
    args = parse_args(sys.argv[1:])
    logging.basicConfig(level=logging.INFO)
    try:
        cfg = settings()
    except ValidationError:
        print("BLOCKED: REASONING_API_BASE or REASONING_API_KEY is empty in .env.")
        print("No turn latency can be reported. Populate .env and rerun.")
        return 2
    if args.model:
        cfg = cfg.model_copy(update={"reasoning_model": args.model})
    root = None if args.root is None else args.root.resolve()
    request = SessionRequest(
        subject=subject_for(root, args.subject), folder=root, starting_from=args.starting_from
    )
    plan = None if args.plan is None else LessonPlan.model_validate_json(args.plan.read_text())
    if args.scenarios is not None:
        fixture = Fixture.model_validate_json(args.scenarios.read_text())
        digest = hashlib.sha256(args.plan.read_bytes()).hexdigest()
        if fixture.plan_digest != digest:
            print(f"{args.scenarios} was written against another plan: {args.plan} is {digest}")
            return 2
        outcome = ListeningOutcome.model_validate_json(LISTENING_OUTCOME.read_text())
        prepare_out(args.out)
    loaded = await asyncio.to_thread(load_models)
    synth = TaggedSynth(SilentSynth() if args.silent_synth else loaded.synth)
    models = Models(recognizer=loaded.recognizer, synth=synth)
    inner = ReasoningClient(cfg)
    try:
        if args.soak is not None:
            return await soak(cfg, args, models, inner, request)
        if args.connect:
            return await run_connect(cfg, args, models, inner, request)
        if args.scenarios is None:
            return await run_utterances(cfg, args, models, inner, request, plan)
        try:
            return await run_fixture(
                cfg, args, models, inner, request, plan, fixture, outcome.sentence_boundaries_only
            )
        except HarnessError as error:
            print(f"harness error: {error}")
            return 1
    finally:
        await inner.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
