import asyncio
import logging
import os
import re
import signal
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest

from tests.fakes import FakeSynthesizer, FakeTransport
from tests.test_input_path import CANONICAL, FakeVad, scripted_frames
from tests.test_session import (
    LESSON,
    SPOKEN_DELTAS,
    STARTING_FROM,
    FakeReasoning,
    ScriptedSource,
    draft_call,
    line_seen,
    planned_call,
    script_call,
    spoken_chunks,
)
from tutor import app
from tutor.app import Models, Sessions, build_loop
from tutor.config import Settings
from tutor.input_path import EndOfTurn, InputEvent, InputPath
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


class FakeTranscriber:
    def transcribe(self, audio: np.ndarray) -> str:
        return USER_TEXT


class RecordingVad(FakeVad):
    def __init__(self, probabilities: list[float]) -> None:
        super().__init__(probabilities)
        self.frames: list[np.ndarray] = []

    def __call__(self, frame: np.ndarray) -> float:
        self.frames.append(frame)
        return super().__call__(frame)


class FakeConnection(FakeTransport):
    def __init__(self, audio: list[np.ndarray], hold: asyncio.Event | None = None) -> None:
        super().__init__()
        self._audio = audio
        self._hold = hold
        self.closed = False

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
    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class ReadyFilter(logging.Filter):
    def __init__(self, ready: threading.Event) -> None:
        super().__init__()
        self._ready = ready

    def filter(self, record: logging.LogRecord) -> bool:
        if record.getMessage().startswith(READY_PREFIX):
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


def fake_models() -> Models:
    return Models(
        partial=FakeTranscriber(),
        final=FakeTranscriber(),
        synth=FakeSynthesizer(),
    )


def test_main_boots_from_injected_settings_and_shuts_down_on_sigint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    cfg = settings_for(tmp_path, SIGNALING_PORT="0", LOG_LEVEL="DEBUG")
    clients: list[FakeReasoningClient] = []

    def recording_client(cfg: Settings) -> FakeReasoningClient:
        clients.append(FakeReasoningClient(cfg))
        return clients[-1]

    monkeypatch.setattr(app, "load_models", fake_models)
    monkeypatch.setattr(app, "ReasoningClient", recording_client)
    interrupter = Interrupter()
    ready = ReadyFilter(interrupter.ready)
    logging.getLogger("tutor.app").addFilter(ready)
    interrupter.start()
    try:
        app.main(cfg)
    finally:
        interrupter.disarm()
        logging.getLogger("tutor.app").removeFilter(ready)
        interrupter.join(HANG_GUARD_S)

    (client,) = clients
    assert client.cfg is cfg
    assert client.closed
    assert FAKE_KEY not in caplog.text
    (ready_line,) = [m for m in caplog.messages if m.startswith(READY_PREFIX)]
    assert READY_LINE.match(ready_line)
    assert not ready_line.endswith("port=0")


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
    assert len(transport.played) == len(models.synth.calls) > 0
    assert [len(pcm) for pcm in transport.played] == [len(text) for text in models.synth.calls]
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
    assert [len(pcm) for pcm in connection.played] == [len(text) for text in models.synth.calls]
    assert len(connection.played) > 0
    assert ("stream_closed", len(SPOKEN_DELTAS)) in log
    (vad,) = vads
    assert vad.resets == 1
    assert sessions.live == 0
    assert closes == ["loop", "input_path"]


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


async def test_a_failing_session_is_logged_by_type_only(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, vads: list[RecordingVad]
) -> None:
    caplog.set_level(logging.DEBUG)
    cfg = settings_for(tmp_path)
    connection = FakeConnection(scripted_frames(len(CANONICAL)))
    models = fake_models()

    class Exploding:
        def transcribe(self, audio: np.ndarray) -> str:
            raise RuntimeError(FAKE_KEY)

    models.final = Exploding()
    sessions = Sessions(cfg, models, FakeReasoningClient(cfg), planned=False)

    task = sessions.start(connection, REQUEST)
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), HANG_GUARD_S)

    assert isinstance(task.exception(), RuntimeError)
    assert "session.failed error=RuntimeError" in caplog.messages
    assert FAKE_KEY not in caplog.text
    assert sessions.live == 0


async def test_build_loop_plans_by_default_with_the_planner_settings(tmp_path: Path) -> None:
    cfg = settings_for(
        tmp_path,
        PLANNER_MODEL="plan-1",
        PLANNER_EFFORT="medium",
        PLANNER_MAX_TOKENS="9000",
        PLANNER_TIMEOUT_S="90",
    )
    request = SessionRequest(subject="PPO")
    reasoning = FakeReasoning([], [], asyncio.Event())

    loop = build_loop(cfg, fake_models(), reasoning, EndOfTurnSource([]), FakeTransport(), request)
    quiet = build_loop(
        cfg, fake_models(), reasoning, EndOfTurnSource([]), FakeTransport(), request, planned=False
    )

    assert loop._cfg.planned is True and quiet._cfg.planned is False
    assert (
        loop._cfg.planner_model,
        loop._cfg.planner_effort,
        loop._cfg.planner_max_tokens,
        loop._cfg.planner_timeout_s,
    ) == ("plan-1", "medium", 9000, 90.0)


async def test_build_loop_hands_the_scene_model_to_the_builder_only(tmp_path: Path) -> None:
    cfg = settings_for(tmp_path, SCENE_MODEL="draw-1")
    log: list[tuple[str, object]] = []
    reasoning = FakeReasoning(
        log,
        [],
        asyncio.Event(),
        turns=[spoken_chunks(["go_on"])],
        plans=[planned_call(LESSON)],
        visual=[draft_call(3)],
        visual_finish="tool_calls",
        scripts=[script_call("ratio")],
    )
    request = SessionRequest(subject="PPO", starting_from=STARTING_FROM)
    first = asyncio.Event()
    stop = asyncio.Event()
    source = ScriptedSource([first, EndOfTurn(text="go on"), stop])
    loop = build_loop(cfg, fake_models(), reasoning, source, FakeTransport(), request)

    with line_seen("turn.spoken turn_id=turn-1") as opened:
        running = asyncio.create_task(loop.run())
        await asyncio.wait_for(opened.wait(), HANG_GUARD_S)
    first.set()
    await asyncio.wait_for(reasoning.visual_started.wait(), HANG_GUARD_S)
    await asyncio.wait_for(reasoning.started.wait(), HANG_GUARD_S)
    stop.set()
    await asyncio.wait_for(running, HANG_GUARD_S)
    await asyncio.wait_for(loop.aclose(), HANG_GUARD_S)

    assert set(reasoning.build_models) == {"draw-1"}
    assert reasoning.models == [None]
    assert set(reasoning.script_models) == {"muse-spark-1.3-contributor"}
