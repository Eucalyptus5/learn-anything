import asyncio
import fractions
import threading
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pytest
from aiortc import RTCConfiguration, RTCPeerConnection

from tutor.constants import FRAME_SAMPLES, SAMPLE_RATE
from tutor.cost import TurnUsage
from tutor.prompt import TurnPrompt
from tutor.reasoning import TurnChunk
from tutor.subject_map import MapCore, MapRest, SubjectMap
from tutor.tools.models import SearchMatch, SearchResult
from tutor.tools.provenance import TurnRegistry


class Spawned:
    def __init__(self) -> None:
        self.argv: list[str] = []
        self.kwargs: dict[str, object] = {}
        self.proc: asyncio.subprocess.Process | None = None
        self.calls = 0
        self.started = asyncio.Event()


def record_spawns(monkeypatch: pytest.MonkeyPatch, replacement: list[str] | None) -> Spawned:
    holder = Spawned()
    real = asyncio.create_subprocess_exec

    async def passthrough(*argv: str, **kwargs: object) -> asyncio.subprocess.Process:
        holder.argv = list(argv)
        holder.kwargs = dict(kwargs)
        holder.calls += 1
        proc = await real(*(replacement or argv), **kwargs)
        holder.proc = proc
        holder.started.set()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", passthrough)
    return holder


SPLIT_SEPARATORS = ["\x0b", "\x1c", "\x85", "\u2028"]


def forged_names_tree(root: Path) -> Path:
    (root / ".rgignore").write_text("/private_notes/\n")
    (root / "private_notes").mkdir()
    (root / "private_notes" / "secret.txt").write_text("CANARY placeholder row\n")
    (root / "visible.py").write_text("CANARY ordinary row\n")
    for separator in SPLIT_SEPARATORS:
        carrier = root / f"x{separator}." / "private_notes"
        carrier.mkdir(parents=True)
        (carrier / "secret.txt").write_text("CANARY decoy row\n")
    return root


def match_record(path: str, number: int, text: str, submatches: list[dict]) -> dict:
    return {
        "type": "match",
        "data": {
            "path": {"text": path},
            "lines": {"text": text},
            "line_number": number,
            "absolute_offset": 0,
            "submatches": submatches,
        },
    }


FAKE_CHUNK_SAMPLES = 240
FAKE_GAP_SAMPLES = 6000


def fake_chunk_lengths(text: str) -> list[int]:
    return [FAKE_CHUNK_SAMPLES] * len(text.split()) + [FAKE_GAP_SAMPLES]


class FakeSynthesizer:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.stops: list[threading.Event] = []
        self.threads: list[int] = []
        self.worker = ThreadPoolExecutor(max_workers=1)

    def stream(self, text: str, stop: threading.Event) -> Iterator[np.ndarray]:
        self.calls.append(text)
        self.stops.append(stop)
        for length in fake_chunk_lengths(text):
            self.threads.append(threading.get_ident())
            yield np.zeros(length, dtype=np.int16)


class FakeTransport:
    def __init__(self) -> None:
        self.played: list[np.ndarray] = []
        self.sent: list[dict[str, object]] = []
        self.handlers: list[Callable[[dict[str, object]], None]] = []
        self.flushes = 0
        self.backlog_s = 0.0

    async def play(self, pcm: np.ndarray) -> None:
        self.played.append(pcm)

    def flush_playout(self) -> None:
        self.flushes += 1

    def playout_backlog_s(self) -> float:
        return self.backlog_s

    async def send_json(self, payload: dict[str, object]) -> None:
        self.sent.append(payload)

    def send_json_nowait(self, payload: dict[str, object]) -> bool:
        self.sent.append(payload)
        return True

    def on_json(self, handler: Callable[[dict[str, object]], None]) -> None:
        self.handlers.append(handler)


def numbered_frame(value: int, pts: int) -> av.AudioFrame:
    samples = np.full(FRAME_SAMPLES, value, dtype=np.int16)
    frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
    frame.sample_rate = SAMPLE_RATE
    frame.pts = pts
    frame.time_base = fractions.Fraction(1, SAMPLE_RATE)
    return frame


def numbered_frames(count: int) -> list[av.AudioFrame]:
    return [numbered_frame(i + 1, i * FRAME_SAMPLES) for i in range(count)]


def local_peer() -> RTCPeerConnection:
    return RTCPeerConnection(RTCConfiguration(iceServers=[]))


class FakeConnection:
    def __init__(self) -> None:
        self.sent: list[dict[str, object]] = []
        self.raises: BaseException | None = None
        self.open = True

    async def send_json(self, payload: dict[str, object]) -> None:
        if self.raises is not None:
            raise self.raises
        self.sent.append(payload)

    def send_json_nowait(self, payload: dict[str, object]) -> bool:
        if self.open:
            self.sent.append(payload)
        return self.open


def search_result(path: str, lines: list[int]) -> SearchResult:
    return SearchResult(
        tool="search_code",
        query="q",
        globs=["**/*.py"],
        matches=[SearchMatch(path=path, line=line, text="x") for line in lines],
        truncated=False,
        oversized=False,
        byte_count=1,
    )


def grounded_registry(turn_id: str, path: str, lines: list[int]) -> TurnRegistry:
    registry = TurnRegistry()
    registry.open_turn(turn_id)
    registry.record(turn_id, search_result(path, lines))
    return registry


SMALL_MAP = Path(__file__).parent / "data" / "maps" / "small.json"


def small() -> SubjectMap:
    return SubjectMap.model_validate_json(SMALL_MAP.read_text())


def edited(fn: Callable[[dict], None]) -> SubjectMap:
    data = small().model_dump(by_alias=True)
    fn(data)
    return SubjectMap.model_validate(data)


class FakeStream:
    def __init__(
        self,
        chunks: list[TurnChunk],
        finish_reason: str | None = "tool_calls",
        raises: BaseException | None = None,
        hold: asyncio.Event | None = None,
        content: Sequence[str] = (),
        usage: TurnUsage | None = None,
    ) -> None:
        self._chunks = [*chunks, *(TurnChunk(kind="spoken", text=text) for text in content)]
        self._raises = raises
        self._hold = hold
        self.finish_reason = finish_reason
        self.usage = usage
        self.ran_out = False
        self.started = asyncio.Event()
        self.cancels = 0
        self.prompt: TurnPrompt | None = None
        self.request: dict[str, object] = {}

    async def _drain(self) -> AsyncIterator[TurnChunk]:
        self.started.set()
        for chunk in self._chunks:
            yield chunk
        if self._hold is not None:
            await self._hold.wait()
        if self._raises is not None:
            raise self._raises

    def __aiter__(self) -> AsyncIterator[TurnChunk]:
        return self._drain()

    async def cancel(self) -> None:
        self.cancels += 1


class FakeWriter:
    def __init__(self, streams: list[FakeStream]) -> None:
        self._streams = deque(streams)
        self.prompts: list[TurnPrompt] = []
        self.calls: list[dict[str, object]] = []

    def start_turn(self, prompt: TurnPrompt, **kwargs: object) -> FakeStream:
        self.prompts.append(prompt)
        self.calls.append(kwargs)
        stream = self._streams.popleft()
        stream.prompt = prompt
        stream.request = kwargs
        return stream


def core() -> MapCore:
    data = small().model_dump(by_alias=True)
    for idea in data["ideas"]:
        del idea["recall"], idea["catch_up"]
    keys = (
        "example",
        "protagonist",
        "details",
        "figures",
        "ideas",
        "terms",
        "opening",
        "breaks",
        "lines",
    )
    return MapCore.model_validate({key: data[key] for key in keys})


def rest() -> MapRest:
    data = small().model_dump(by_alias=True, include={"ideas", "pairs", "transfer"})
    data["ideas"] = [
        {key: idea[key] for key in ("id", "recall", "catch_up")} for idea in data["ideas"]
    ]
    return MapRest.model_validate(data)


def strict(rest: MapRest) -> str:
    return rest.model_dump_json(by_alias=True)
