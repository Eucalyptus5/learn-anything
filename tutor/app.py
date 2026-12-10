import asyncio
import logging
import queue
import resource
import signal
from dataclasses import dataclass
from datetime import UTC, datetime
from logging.handlers import QueueHandler, QueueListener
from pathlib import Path

from aiohttp import web

from tutor import signaling
from tutor.captions import CaptionLog, StageLog
from tutor.config import Settings, settings
from tutor.direct.live import DirectLoop, request_from
from tutor.input_path import InputPath
from tutor.lesson import LessonPlan
from tutor.loop_lag import watch_loop_lag
from tutor.motion.builder import build_scene, builder_settings
from tutor.prompt import LESSON_PROMPT
from tutor.reasoning import ReasoningClient
from tutor.session import BuildFn, TurnLoop, TurnLoopConfig
from tutor.signaling import SessionRequest
from tutor.speech import Speaker
from tutor.stt import Recognizer
from tutor.tools.provenance import TurnRegistry
from tutor.tools.search import search
from tutor.transport import Connection
from tutor.tts import PocketSynthesizer
from tutor.vad import SileroVad

logger = logging.getLogger(__name__)

MODELS_ROOT = Path(__file__).resolve().parent.parent / "models"
VAD_MODEL = MODELS_ROOT / "silero" / "silero_vad.onnx"
POCKET_DIR = MODELS_ROOT / "pocket"
MOONSHINE_DIR = MODELS_ROOT / "moonshine"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


@dataclass
class Models:
    recognizer: Recognizer
    synth: PocketSynthesizer


def load_models() -> Models:
    return Models(
        recognizer=Recognizer(MOONSHINE_DIR),
        synth=PocketSynthesizer(POCKET_DIR),
    )


def build_loop(
    cfg: Settings,
    models: Models,
    reasoning: ReasoningClient,
    source: InputPath,
    transport: Connection,
    request: SessionRequest,
    planned: bool = True,
    build: BuildFn = build_scene,
    lesson: LessonPlan | None = None,
    *,
    captions: CaptionLog | None = None,
    stage_log: StageLog | None = None,
) -> TurnLoop | DirectLoop:
    speaker = Speaker(models.synth, transport)
    if cfg.lesson_path == "direct":
        asked = request_from(request.subject, request.starting_from)
        return DirectLoop(
            cfg,
            asked,
            source,
            speaker,
            transport,
            reasoning,
            captions=captions,
            stage_log=stage_log,
        )
    loop_cfg = TurnLoopConfig(
        system=LESSON_PROMPT,
        subject=request.subject,
        starting_from=request.starting_from,
        root=request.folder,
        history_turns=cfg.history_turns,
        builder=builder_settings(cfg),
        planned=planned,
        planner_model=cfg.planner_model,
        planner_effort=cfg.planner_effort,
        reading_effort=cfg.reading_effort,
        planner_max_tokens=cfg.planner_max_tokens,
        planner_timeout_s=cfg.planner_timeout_s,
        lesson=lesson,
        state_dir=cfg.state_dir,
        seeded_maps=cfg.seeded_maps,
        map_max_tokens=cfg.map_max_tokens,
        map_timeout_s=cfg.map_timeout_s,
        scorer_max_tokens=cfg.scorer_max_tokens,
        scorer_timeout_s=cfg.scorer_timeout_s,
    )
    return TurnLoop(
        loop_cfg,
        source,
        search,
        speaker,
        transport,
        reasoning,
        TurnRegistry(),
        build=build,
        captions=captions,
    )


class Sessions:
    def __init__(
        self, cfg: Settings, models: Models, reasoning: ReasoningClient, planned: bool = True
    ) -> None:
        self._cfg = cfg
        self._models = models
        self._reasoning = reasoning
        self._planned = planned
        self._tasks: set[asyncio.Task[None]] = set()
        self._started = 0

    @property
    def live(self) -> int:
        return len(self._tasks)

    def start(self, connection: Connection, request: SessionRequest) -> asyncio.Task[None]:
        self._started += 1
        name = f"session-{self._started}"
        task = asyncio.create_task(self._session(connection, request), name=name)
        self._tasks.add(task)
        task.add_done_callback(self._done)
        return task

    def _done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        logger.info("session.ended name=%s live=%d", task.get_name(), len(self._tasks))
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error("session.failed error=%s", type(error).__name__)

    async def _session(self, connection: Connection, request: SessionRequest) -> None:
        captions = stage_log = None
        file_log = listener = forward = None
        if self._cfg.save_captions:
            stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
            folder = self._cfg.state_dir / "captions"
            await asyncio.to_thread(folder.mkdir, parents=True, exist_ok=True)
            captions = CaptionLog(folder / f"{stamp}.jsonl")
            if self._cfg.lesson_path == "direct":
                stage_log = StageLog(folder / f"{stamp}.stage.jsonl")
            file_log = logging.FileHandler(folder / f"{stamp}.log", encoding="utf-8", delay=True)
            file_log.setFormatter(logging.Formatter(LOG_FORMAT))
            records: queue.SimpleQueue[logging.LogRecord] = queue.SimpleQueue()
            listener = QueueListener(records, file_log)
            forward = QueueHandler(records)
            listener.start()
            logging.getLogger().addHandler(forward)
        name = asyncio.current_task().get_name()
        logger.info("session.started name=%s live=%d", name, len(self._tasks))
        try:
            vad = await asyncio.to_thread(SileroVad, VAD_MODEL)
            source = InputPath(connection, vad, self._models.recognizer)
            try:
                loop = build_loop(
                    self._cfg,
                    self._models,
                    self._reasoning,
                    source,
                    connection,
                    request,
                    planned=self._planned,
                    captions=captions,
                    stage_log=stage_log,
                )
                try:
                    await loop.run()
                finally:
                    await loop.aclose()
            finally:
                await source.aclose()
                logger.info("session.audio dropped_frames=%d", connection.dropped_frames)
        finally:
            if captions is not None:
                await captions.aclose()
            if stage_log is not None:
                await stage_log.aclose()
            if listener is not None:
                logging.getLogger().removeHandler(forward)
                await asyncio.to_thread(listener.stop)
                await asyncio.to_thread(file_log.close)

    async def aclose(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _serve(cfg: Settings) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, stop.set)
    loop.add_signal_handler(signal.SIGTERM, stop.set)
    reasoning = ReasoningClient(cfg)
    models, _ = await asyncio.gather(
        asyncio.to_thread(load_models), asyncio.to_thread(reasoning.warm)
    )
    sessions = Sessions(cfg, models, reasoning)
    runner = web.AppRunner(signaling.create_app(on_connection=sessions.start))
    lag = asyncio.create_task(watch_loop_lag(), name="loop-lag")
    try:
        await runner.setup()
        await web.TCPSite(runner, signaling.HOST, cfg.signaling_port).start()
        logger.info("tutor_ready host=%s port=%d", signaling.HOST, runner.addresses[0][1])
        await stop.wait()
    finally:
        lag.cancel()
        await sessions.aclose()
        await runner.cleanup()
        await reasoning.aclose()
        await asyncio.gather(lag, return_exceptions=True)
        recognizer = models.recognizer
        await loop.run_in_executor(recognizer.worker, recognizer.close)
        recognizer.worker.shutdown(wait=False)
        # ru_maxrss is in bytes on macOS
        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        logger.info("tutor.peak_rss mb=%d", peak_mb)


def main(cfg: Settings | None = None) -> None:
    if cfg is None:
        cfg = settings()
    logging.basicConfig(level=cfg.log_level, format=LOG_FORMAT)
    asyncio.run(_serve(cfg))
