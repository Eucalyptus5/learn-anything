import asyncio
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.direct_fakes import ScriptedReasoning
from tests.fakes import FakeSynthesizer, FakeTransport, fake_chunk_lengths
from tests.test_direct_lesson import FIRST
from tests.test_input_path import CANONICAL, FakeRecognizer, FakeVad, scripted_frames
from tests.test_session import (
    SPOKEN_DELTAS,
    STARTING_FROM,
    FakeReasoning,
    spoken_chunks,
)
from tutor import app
from tutor.app import Models, Sessions, build_loop
from tutor.captions import StageLog
from tutor.config import Settings
from tutor.direct.live import DirectLoop
from tutor.input_path import EndOfTurn, InputEvent, InputPath
from tutor.motion.builder import build_scene, builder_settings
from tutor.prompt import LESSON_PROMPT
from tutor.session import TurnLoop
from tutor.signaling import SessionRequest

HANG_GUARD_S = 20.0
FAKE_BASE = "https://reasoning.invalid/v1"
FAKE_KEY = "sk-test-not-a-real-key"
FIXTURE_REPO = Path(__file__).resolve().parent / "data" / "fixture_repo"
SUBJECT = "a small http client with a bounded connection pool"
REQUEST = SessionRequest(subject=SUBJECT, folder=FIXTURE_REPO)
USER_TEXT = "walk me through src/pool.py"
READY_PREFIX = "tutor_ready "
READY_LINE = re.compile(r"^tutor_ready host=127\.0\.0\.1 port=\d+$")


class ClosingRecognizer(FakeRecognizer):
    def close(self) -> None:
        self.record("close")


class RecordingVad(FakeVad):
    def __init__(self, probabilities: list[float]) -> None:
        super().__init__(probabilities)
        self.frames: list[np.ndarray] = []

    def __call__(self, frame: np.ndarray) -> float:
        self.frames.append(frame)
        return super().__call__(frame)


class FakeConnection(FakeTransport):
    def __init__(
        self, audio: list[np.ndarray], hold: asyncio.Event | None = None, dropped_frames: int = 0
    ) -> None:
        super().__init__()
        self._audio = audio
        self._hold = hold
        self.closed = False
        self.dropped_frames = dropped_frames

    async def frames(self) -> AsyncIterator[np.ndarray]:
        try:
            for frame in self._audio:
                yield frame
            if self._hold is not None:
                await self._hold.wait()
        finally:
            self.closed = True


class EndOfTurnSource:
    def __init__(self, texts: list[str]) -> None:
        self._texts = texts

    async def events(self) -> AsyncIterator[InputEvent]:
        for text in self._texts:
            yield EndOfTurn(text=text)


class FakeReasoningClient:
    def __init__(self, cfg: Settings, events: list[tuple[str, int]] | None = None) -> None:
        self.cfg = cfg
        self.closed = False
        self.events = [] if events is None else events

    def warm(self) -> None:
        self.events.append(("warm", threading.get_ident()))

    async def aclose(self) -> None:
        self.closed = True


class ReadyFilter(logging.Filter):
    def __init__(self, ready: threading.Event, events: list[tuple[str, int]]) -> None:
        super().__init__()
        self._ready = ready
        self._events = events

    def filter(self, record: logging.LogRecord) -> bool:
        if record.getMessage().startswith(READY_PREFIX):
            self._events.append(("ready", threading.get_ident()))
            self._ready.set()
        return True


class Interrupter(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.ready = threading.Event()
        self.armed = True

    def run(self) -> None:
        self.ready.wait()
        if self.armed:
            os.kill(os.getpid(), signal.SIGINT)

    def disarm(self) -> None:
        self.armed = False
        self.ready.set()


@pytest.fixture
def closes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    order: list[str] = []

    class RecordingInputPath(InputPath):
        async def aclose(self) -> None:
            order.append("input_path")
            await super().aclose()

    class RecordingTurnLoop(TurnLoop):
        async def aclose(self) -> None:
            order.append("loop")
            await super().aclose()

    monkeypatch.setattr(app, "InputPath", RecordingInputPath)
    monkeypatch.setattr(app, "TurnLoop", RecordingTurnLoop)
    return order


@pytest.fixture
def vads(monkeypatch: pytest.MonkeyPatch) -> list[RecordingVad]:
    handed: list[RecordingVad] = []

    def fake_vad(path: Path) -> RecordingVad:
        handed.append(RecordingVad(CANONICAL))
        return handed[-1]

    monkeypatch.setattr(app, "SileroVad", fake_vad)
    return handed


def settings_for(tmp_path: Path, **extra: str) -> Settings:
    lines = [f"REASONING_API_BASE={FAKE_BASE}", f"REASONING_API_KEY={FAKE_KEY}"]
    lines.extend(f"{key}={value}" for key, value in extra.items())
    path = tmp_path / "app.env"
    path.write_text("\n".join(lines) + "\n")
    return Settings(_env_file=path)


def chunk_lengths(calls: list[str]) -> list[int]:
    return [n for text in calls for n in fake_chunk_lengths(text)]


def fake_models() -> Models:
    return Models(recognizer=ClosingRecognizer(USER_TEXT), synth=FakeSynthesizer())


def serve_until_sigint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    models: Models | None = None,
) -> tuple[Settings, list[FakeReasoningClient]]:
    caplog.set_level(logging.INFO, logger="tutor.app")
    cfg = settings_for(tmp_path, SIGNALING_PORT="0", LOG_LEVEL="DEBUG")
    clients: list[FakeReasoningClient] = []
    events: list[tuple[str, int]] = []

    def recording_client(cfg: Settings) -> FakeReasoningClient:
        clients.append(FakeReasoningClient(cfg, events))
        return clients[-1]

    monkeypatch.setattr(app, "load_models", fake_models if models is None else lambda: models)
    monkeypatch.setattr(app, "ReasoningClient", recording_client)
    interrupter = Interrupter()
    ready = ReadyFilter(interrupter.ready, events)
    logging.getLogger("tutor.app").addFilter(ready)
    interrupter.start()
    try:
        app.main(cfg)
    finally:
        interrupter.disarm()
        logging.getLogger("tutor.app").removeFilter(ready)
        interrupter.join(HANG_GUARD_S)
    return cfg, clients


def test_main_boots_from_injected_settings_and_shuts_down_on_sigint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    cfg, clients = serve_until_sigint(tmp_path, monkeypatch, caplog)

    (client,) = clients
    assert client.cfg is cfg
    assert client.closed
    assert FAKE_KEY not in caplog.text
    (ready_line,) = [m for m in caplog.messages if m.startswith(READY_PREFIX)]
    assert READY_LINE.match(ready_line)
    assert not ready_line.endswith("port=0")


def test_the_reasoning_client_is_warmed_off_the_loop_before_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _, clients = serve_until_sigint(tmp_path, monkeypatch, caplog)

    (client,) = clients
    assert [name for name, _ in client.events] == ["warm", "ready"]
    (_, warm_thread), (_, loop_thread) = client.events
    assert warm_thread != loop_thread


FIRST_CALL_CHILD = f"""import asyncio
import json
import logging
import os
import signal
import sys
import threading

import httpx2

from tests.test_app import fake_models
from tutor import app
from tutor.config import Settings
from tutor.prompt import TurnPrompt
from tutor.reasoning import ReasoningClient

FRAME = {{
    "id": "c",
    "object": "chat.completion.chunk",
    "created": 0,
    "model": "m",
    "choices": [{{"index": 0, "delta": {{"content": "the pool"}}, "finish_reason": "stop"}}],
}}
BODY = "data: " + json.dumps(FRAME) + "\\n\\ndata: [DONE]\\n\\n"
PROMPT = TurnPrompt(system="tutor", history=[], tool_context=[], user_text="go on")
ready = threading.Event()
at_ready = set()
imported = None


class Snapshot(logging.Filter):
    def filter(self, record):
        if record.getMessage().startswith({READY_PREFIX!r}):
            at_ready.update(sys.modules)
            ready.set()
        return True


def call_then_interrupt():
    global imported
    ready.wait()
    try:
        asyncio.run(first_call(cfg))
        imported = sorted(set(sys.modules) - at_ready)
    finally:
        os.kill(os.getpid(), signal.SIGINT)


def handle(request):
    return httpx2.Response(200, headers={{"content-type": "text/event-stream"}}, content=BODY)


async def first_call(cfg):
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    client = ReasoningClient(cfg, http_client=http)
    chunks = [chunk async for chunk in client.start_turn(PROMPT)]
    await client.aclose()
    assert [chunk.text for chunk in chunks] == ["the pool"]


cfg = Settings(
    _env_file=None,
    reasoning_api_base={FAKE_BASE!r},
    reasoning_api_key={FAKE_KEY!r},
    signaling_port=0,
)
app.load_models = fake_models
logging.getLogger("tutor.app").addFilter(Snapshot())
threading.Thread(target=call_then_interrupt, daemon=True).start()
app.main(cfg)
print(json.dumps(imported))
"""


def test_the_first_model_call_imports_nothing_after_ready() -> None:
    run = subprocess.run(
        [sys.executable, "-c", FIRST_CALL_CHILD],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout.splitlines()[-1]) == []


def test_shutdown_logs_the_peak_rss_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(
        app.resource, "getrusage", lambda who: SimpleNamespace(ru_maxrss=3 * 2**20 + 1)
    )

    serve_until_sigint(tmp_path, monkeypatch, caplog)

    assert [m for m in caplog.messages if m.startswith("tutor.peak_rss ")] == [
        "tutor.peak_rss mb=3"
    ]


def test_shutdown_cancels_the_lag_monitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    watched: list[str] = []

    async def watch() -> None:
        watched.append("started")
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            watched.append("cancelled")
            raise

    monkeypatch.setattr(app, "watch_loop_lag", watch)

    serve_until_sigint(tmp_path, monkeypatch, caplog)

    assert watched == ["started", "cancelled"]


def test_shutdown_closes_the_recognizer_on_its_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    models = fake_models()
    recognizer = models.recognizer
    worker = recognizer.worker_thread()

    serve_until_sigint(tmp_path, monkeypatch, caplog, models)

    assert recognizer.calls == [("close", worker)]
    with pytest.raises(RuntimeError):
        recognizer.worker.submit(threading.get_ident)


async def test_build_loop_runs_a_concept_turn_from_the_session_request(tmp_path: Path) -> None:
    cfg = settings_for(tmp_path)
    log: list[tuple[str, object]] = []
    transport = FakeTransport()
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), asyncio.Event())
    request = SessionRequest(subject="PPO", starting_from=STARTING_FROM)

    models = fake_models()
    loop = build_loop(
        cfg, models, reasoning, EndOfTurnSource([USER_TEXT]), transport, request, planned=False
    )
    assert models.synth.calls == []
    assert transport.played == []
    await asyncio.wait_for(loop.run(), HANG_GUARD_S)

    (prompt,) = reasoning.prompts
    assert prompt.system.startswith(LESSON_PROMPT)
    assert "Subject: PPO" in prompt.system
    assert prompt.tool_context == []
    assert prompt.user_text == USER_TEXT
    assert len(models.synth.calls) > 0
    assert [len(pcm) for pcm in transport.played] == chunk_lengths(models.synth.calls)
    assert transport.sent[0] == {"type": "lesson.attach", "epoch": 1, "seq": 1}
    assert transport.sent[1] == {
        "type": "transcript",
        "turn_id": "turn-1",
        "text": USER_TEXT,
        "seq": 2,
    }


async def test_session_ends_on_its_own_when_the_frames_end(
    tmp_path: Path, closes: list[str], vads: list[RecordingVad]
) -> None:
    cfg = settings_for(tmp_path)
    log: list[tuple[str, object]] = []
    connection = FakeConnection(scripted_frames(len(CANONICAL)))
    models = fake_models()
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), asyncio.Event())
    sessions = Sessions(cfg, models, reasoning, planned=False)

    task = sessions.start(connection, REQUEST)
    await asyncio.wait_for(task, HANG_GUARD_S)

    assert task.result() is None
    assert connection.closed
    assert [len(pcm) for pcm in connection.played] == chunk_lengths(models.synth.calls)
    assert len(connection.played) > 0
    assert ("stream_closed", len(SPOKEN_DELTAS)) in log
    (vad,) = vads
    assert vad.resets == 1
    assert sessions.live == 0
    assert closes == ["loop", "input_path"]


async def test_a_session_logs_its_dropped_frames_when_it_ends(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, vads: list[RecordingVad]
) -> None:
    caplog.set_level(logging.INFO)
    cfg = settings_for(tmp_path)
    log: list[tuple[str, object]] = []
    connection = FakeConnection(scripted_frames(len(CANONICAL)), dropped_frames=3)
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), asyncio.Event())
    sessions = Sessions(cfg, fake_models(), reasoning, planned=False)

    task = sessions.start(connection, REQUEST)
    await asyncio.wait_for(task, HANG_GUARD_S)

    assert [m for m in caplog.messages if m.startswith("session.audio ")] == [
        "session.audio dropped_frames=3"
    ]


async def test_concurrent_sessions_each_get_their_own_vad(
    tmp_path: Path, vads: list[RecordingVad]
) -> None:
    cfg = settings_for(tmp_path)
    log: list[tuple[str, object]] = []
    positive = scripted_frames(len(CANONICAL))
    negative = [-frame for frame in positive]
    models = fake_models()
    reasoning = FakeReasoning(log, spoken_chunks(SPOKEN_DELTAS), asyncio.Event())
    sessions = Sessions(cfg, models, reasoning, planned=False)

    first = sessions.start(FakeConnection(positive), REQUEST)
    second = sessions.start(FakeConnection(negative), REQUEST)
    assert sessions.live == 2
    await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), HANG_GUARD_S)

    assert len(vads) == 2
    assert [first.result(), second.result()] == [None, None]
    assert vads[0] is not vads[1]
    assert len(vads[0].frames) == len(CANONICAL)
    assert len(vads[1].frames) == len(CANONICAL)
    assert all(frame[0] > 0 for frame in vads[0].frames)
    assert all(frame[0] < 0 for frame in vads[1].frames)
    assert [vad.resets for vad in vads] == [1, 1]
    assert sessions.live == 0


async def test_shutdown_cancels_a_live_session_and_closes_its_collaborators(
    tmp_path: Path, closes: list[str], vads: list[RecordingVad]
) -> None:
    cfg = settings_for(tmp_path)
    log: list[tuple[str, object]] = []
    connection = FakeConnection(scripted_frames(len(CANONICAL)), hold=asyncio.Event())
    models = fake_models()
    reasoning = FakeReasoning(
        log, spoken_chunks(SPOKEN_DELTAS), asyncio.Event(), gate=asyncio.Event()
    )
    sessions = Sessions(cfg, models, reasoning, planned=False)

    task = sessions.start(connection, REQUEST)
    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    assert sessions.live == 1
    await asyncio.wait_for(sessions.aclose(), HANG_GUARD_S)

    assert task.cancelled()
    assert connection.closed
    assert ("stream_closed", 0) in log
    (vad,) = vads
    assert vad.resets == 1
    assert sessions.live == 0
    assert closes == ["loop", "input_path"]


def saved_captions(state: Path) -> list[dict[str, object]]:
    (path,) = (state / "captions").glob("*.jsonl")
    assert re.fullmatch(r"\d{8}-\d{6}\.jsonl", path.name)
    return [json.loads(line) for line in path.read_text().splitlines()]


def saved_log(state: Path) -> list[str]:
    (path,) = (state / "captions").glob("*.log")
    assert (state / "captions" / f"{path.stem}.jsonl").exists()
    return path.read_text().splitlines()


def log_listeners() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.endswith("(_monitor)")]


async def test_a_session_saves_its_captions_when_asked(
    tmp_path: Path, vads: list[RecordingVad]
) -> None:
    state = tmp_path / "state"
    cfg = settings_for(tmp_path, SAVE_CAPTIONS="1", STATE_DIR=str(state))
    connection = FakeConnection(scripted_frames(len(CANONICAL)))
    reasoning = FakeReasoning([], spoken_chunks(SPOKEN_DELTAS), asyncio.Event())
    sessions = Sessions(cfg, fake_models(), reasoning, planned=False)

    await asyncio.wait_for(sessions.start(connection, REQUEST), HANG_GUARD_S)

    rows = saved_captions(state)
    assert rows[0]["who"] == "learner" and rows[0]["text"] == USER_TEXT
    assert [row["text"] for row in rows[1:]] == [
        c["text"] for c in connection.sent if c["type"] == "caption"
    ]


async def test_a_session_saves_nothing_by_default(tmp_path: Path, vads: list[RecordingVad]) -> None:
    state = tmp_path / "state"
    cfg = settings_for(tmp_path, STATE_DIR=str(state))
    connection = FakeConnection(scripted_frames(len(CANONICAL)))
    reasoning = FakeReasoning([], spoken_chunks(SPOKEN_DELTAS), asyncio.Event())
    sessions = Sessions(cfg, fake_models(), reasoning, planned=False)

    await asyncio.wait_for(sessions.start(connection, REQUEST), HANG_GUARD_S)

    assert len(connection.played) > 0
    assert not (state / "captions").exists()


async def test_a_session_cancelled_by_shutdown_still_closes_its_captions(
    tmp_path: Path, vads: list[RecordingVad]
) -> None:
    state = tmp_path / "state"
    cfg = settings_for(tmp_path, SAVE_CAPTIONS="1", STATE_DIR=str(state))
    log: list[tuple[str, object]] = []
    connection = FakeConnection(scripted_frames(len(CANONICAL)), hold=asyncio.Event())
    reasoning = FakeReasoning(
        log, spoken_chunks(SPOKEN_DELTAS), asyncio.Event(), gate=asyncio.Event()
    )
    sessions = Sessions(cfg, fake_models(), reasoning, planned=False)

    task = sessions.start(connection, REQUEST)
    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    await asyncio.wait_for(sessions.aclose(), HANG_GUARD_S)

    assert task.cancelled()
    rows = saved_captions(state)
    assert [(row["who"], row["turn_id"], row["text"]) for row in rows] == [
        ("learner", "turn-1", USER_TEXT)
    ]


async def test_a_session_saves_its_log_beside_its_captions(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, vads: list[RecordingVad]
) -> None:
    caplog.set_level(logging.INFO)
    handlers = list(logging.getLogger().handlers)
    state = tmp_path / "state"
    cfg = settings_for(tmp_path, SAVE_CAPTIONS="1", STATE_DIR=str(state))
    connection = FakeConnection(scripted_frames(len(CANONICAL)))
    reasoning = FakeReasoning([], spoken_chunks(SPOKEN_DELTAS), asyncio.Event())
    sessions = Sessions(cfg, fake_models(), reasoning, planned=False)

    await asyncio.wait_for(sessions.start(connection, REQUEST), HANG_GUARD_S)

    lines = saved_log(state)
    assert any(
        re.fullmatch(r"\S+ \S+ INFO tutor\.app session\.started name=session-1 live=1", line)
        for line in lines
    )
    assert any(" tutor.session turn.onset ms=" in line for line in lines)
    assert logging.getLogger().handlers == handlers
    assert log_listeners() == []


async def test_a_cancelled_session_still_closes_its_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, vads: list[RecordingVad]
) -> None:
    caplog.set_level(logging.INFO)
    handlers = list(logging.getLogger().handlers)
    state = tmp_path / "state"
    cfg = settings_for(tmp_path, SAVE_CAPTIONS="1", STATE_DIR=str(state))
    connection = FakeConnection(scripted_frames(len(CANONICAL)), hold=asyncio.Event())
    reasoning = FakeReasoning(
        [], spoken_chunks(SPOKEN_DELTAS), asyncio.Event(), gate=asyncio.Event()
    )
    sessions = Sessions(cfg, fake_models(), reasoning, planned=False)

    task = sessions.start(connection, REQUEST)
    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.streams[0].held.wait(), HANG_GUARD_S)
    assert len(logging.getLogger().handlers) == len(handlers) + 1
    await asyncio.wait_for(sessions.aclose(), HANG_GUARD_S)

    assert task.cancelled()
    assert logging.getLogger().handlers == handlers
    assert log_listeners() == []
    assert any(" tutor.app session.audio dropped_frames=0" in line for line in saved_log(state))


async def test_no_log_file_without_save_captions(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, vads: list[RecordingVad]
) -> None:
    caplog.set_level(logging.INFO)
    handlers = list(logging.getLogger().handlers)
    state = tmp_path / "state"
    cfg = settings_for(tmp_path, STATE_DIR=str(state))
    connection = FakeConnection(scripted_frames(len(CANONICAL)))
    reasoning = FakeReasoning([], spoken_chunks(SPOKEN_DELTAS), asyncio.Event())
    sessions = Sessions(cfg, fake_models(), reasoning, planned=False)

    await asyncio.wait_for(sessions.start(connection, REQUEST), HANG_GUARD_S)

    assert not (state / "captions").exists()
    assert logging.getLogger().handlers == handlers


async def test_a_failing_session_is_logged_by_type_only(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, vads: list[RecordingVad]
) -> None:
    caplog.set_level(logging.DEBUG)
    cfg = settings_for(tmp_path)
    connection = FakeConnection(scripted_frames(len(CANONICAL)))
    models = fake_models()

    class Exploding(FakeRecognizer):
        def final(self) -> str:
            raise RuntimeError(FAKE_KEY)

    models.recognizer = Exploding()
    sessions = Sessions(cfg, models, FakeReasoningClient(cfg), planned=False)

    task = sessions.start(connection, REQUEST)
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), HANG_GUARD_S)

    assert isinstance(task.exception(), RuntimeError)
    assert "session.failed error=RuntimeError" in caplog.messages
    assert FAKE_KEY not in caplog.text
    assert sessions.live == 0


async def test_the_app_wires_the_settings(tmp_path: Path) -> None:
    cfg = settings_for(
        tmp_path,
        PLANNER_MODEL="plan-1",
        PLANNER_EFFORT="medium",
        READING_EFFORT="low",
        PLANNER_MAX_TOKENS="9000",
        PLANNER_TIMEOUT_S="90",
        STATE_DIR=str(tmp_path / "kept"),
        MAP_MAX_TOKENS="31000",
        MAP_TIMEOUT_S="240",
        SCORER_MAX_TOKENS="4000",
        SCORER_TIMEOUT_S="45",
    )
    request = SessionRequest(subject="PPO")
    reasoning = FakeReasoning([], [], asyncio.Event())

    loop = build_loop(cfg, fake_models(), reasoning, EndOfTurnSource([]), FakeTransport(), request)
    quiet = build_loop(
        cfg, fake_models(), reasoning, EndOfTurnSource([]), FakeTransport(), request, planned=False
    )

    assert loop._cfg.planned is True and quiet._cfg.planned is False
    assert loop._cfg.lesson is None
    assert (
        loop._cfg.planner_model,
        loop._cfg.planner_effort,
        loop._cfg.planner_max_tokens,
        loop._cfg.planner_timeout_s,
    ) == ("plan-1", "medium", 9000, 90.0)
    assert loop._cfg.reading_effort == "low"
    assert loop._cfg.state_dir == tmp_path / "kept"
    assert (
        loop._cfg.map_max_tokens,
        loop._cfg.map_timeout_s,
        loop._cfg.scorer_max_tokens,
        loop._cfg.scorer_timeout_s,
    ) == (31000, 240.0, 4000, 45.0)


async def test_the_app_hands_seeded_maps_to_the_session(tmp_path: Path) -> None:
    request = SessionRequest(subject="PPO")
    reasoning = FakeReasoning([], [], asyncio.Event())

    def built(cfg: Settings) -> TurnLoop:
        return build_loop(
            cfg, fake_models(), reasoning, EndOfTurnSource([]), FakeTransport(), request
        )

    plain = built(settings_for(tmp_path))
    seeded = built(settings_for(tmp_path, SEEDED_MAPS="1"))

    assert (plain._cfg.seeded_maps, seeded._cfg.seeded_maps) == (False, True)


async def test_build_loop_hands_the_scene_model_to_the_builder_only(tmp_path: Path) -> None:
    voice = settings_for(tmp_path).reasoning_model
    cfg = settings_for(tmp_path, SCENE_MODEL="draw-1")
    reasoning = FakeReasoning([], [], asyncio.Event())
    request = SessionRequest(subject="PPO", starting_from=STARTING_FROM)

    loop = build_loop(cfg, fake_models(), reasoning, EndOfTurnSource([]), FakeTransport(), request)

    assert loop._cfg.builder == builder_settings(cfg)
    assert loop._cfg.builder.model == "draw-1"
    assert cfg.reasoning_model == voice != "draw-1"
    assert "draw-1" not in loop._cfg.model_dump(exclude={"builder"}).values()


async def test_build_loop_builds_through_the_library_unless_handed_a_build(tmp_path: Path) -> None:
    cfg = settings_for(tmp_path)
    reasoning = FakeReasoning([], [], asyncio.Event())
    request = SessionRequest(subject="PPO")

    async def stub(*_: object, **__: object) -> str:
        return "scene: error: stub"

    real = build_loop(cfg, fake_models(), reasoning, EndOfTurnSource([]), FakeTransport(), request)
    stubbed = build_loop(
        cfg, fake_models(), reasoning, EndOfTurnSource([]), FakeTransport(), request, build=stub
    )

    assert real._build_scene is build_scene
    assert stubbed._build_scene is stub


async def test_app_builds_the_named_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vads: list[RecordingVad]
) -> None:
    built: list[type] = []
    build = app.build_loop

    def recording(*args: object, **kwargs: object) -> TurnLoop | DirectLoop:
        loop = build(*args, **kwargs)
        built.append(type(loop))
        return loop

    monkeypatch.setattr(app, "build_loop", recording)
    voice = ScriptedReasoning([FIRST, "Right. Why is no pair missed?"])
    direct = Sessions(settings_for(tmp_path, LESSON_PATH="direct"), fake_models(), voice)
    planner = FakeReasoning([], spoken_chunks(SPOKEN_DELTAS), asyncio.Event())
    planned = Sessions(settings_for(tmp_path), fake_models(), planner, planned=False)

    for sessions in (direct, planned):
        task = sessions.start(FakeConnection(scripted_frames(len(CANONICAL))), REQUEST)
        await asyncio.wait_for(task, HANG_GUARD_S)

    assert built == [DirectLoop, TurnLoop]
    assert voice.messages[0][-1] == {"role": "user", "content": SUBJECT}
    heard = voice.messages[1][-1]
    assert (heard["role"], heard["content"].split("\n")[0]) == ("user", USER_TEXT)
    assert len(planner.prompts) == 1


async def test_app_opens_the_stage_log_beside_the_captions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vads: list[RecordingVad]
) -> None:
    handed: list[object] = []
    build = app.build_loop

    def recording(*args: object, **kwargs: object) -> TurnLoop | DirectLoop:
        handed.append(kwargs["stage_log"])
        return build(*args, **kwargs)

    monkeypatch.setattr(app, "build_loop", recording)
    saving, plain = tmp_path / "saving", tmp_path / "plain"
    for state, extra in ((saving, {"SAVE_CAPTIONS": "1"}), (plain, {})):
        cfg = settings_for(tmp_path, LESSON_PATH="direct", STATE_DIR=str(state), **extra)
        voice = ScriptedReasoning([FIRST, "Right. Why is no pair missed?"])
        sessions = Sessions(cfg, fake_models(), voice)
        task = sessions.start(FakeConnection(scripted_frames(len(CANONICAL))), REQUEST)
        await asyncio.wait_for(task, HANG_GUARD_S)

    opened, unopened = handed
    assert isinstance(opened, StageLog) and unopened is None
    assert not (plain / "captions").exists()
    (stage,) = (saving / "captions").glob("*.stage.jsonl")
    (captions,) = set((saving / "captions").iterdir()) - {stage}
    assert re.fullmatch(r"\d{8}-\d{6}\.jsonl", captions.name)
    assert stage.name == f"{captions.stem}.stage.jsonl"
    said = [json.loads(line) for line in captions.read_text().splitlines()]
    assert (said[0]["who"], said[0]["turn_id"], said[0]["text"]) == ("learner", "request", SUBJECT)
    drawn = [json.loads(line) for line in stage.read_text().splitlines()]
    assert sorted(row["text"] for row in drawn) == sorted(FIRST.split("\n")[::2])
    assert {(row["turn_id"], row["kind"], row["drawn"]) for row in drawn} == {
        ("turn-1", "line", True)
    }
