import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from math import inf
from typing import Literal, NamedTuple

import httpx2
from openai import AuthenticationError, PermissionDeniedError
from pydantic import ValidationError

from tutor.captions import CaptionLog, StageLog
from tutor.chunker import Scrubber, clause_chunks, spoken_text
from tutor.config import Settings
from tutor.direct.heard import Heard
from tutor.direct.lesson import DONE, MINUTES, NO_WORDS, Draft, Lesson, Shown
from tutor.direct.reply import Data, Speech, written
from tutor.direct.scene import SceneFault, StageScene, compiled, sends
from tutor.input_path import EndOfTurn, InputPath, SpeechStarted
from tutor.motion.schema import SceneData
from tutor.reasoning import CALL_ERRORS, ReasoningClient, TurnStream
from tutor.speech import Chunk, Speaker
from tutor.transport import Connection
from tutor.visuals import (
    DIRECT_CLIENT_MESSAGE,
    Caption,
    ChannelPayload,
    ComposingMessage,
    DirectDrawn,
    DirectNotice,
    DirectOutline,
    DirectPicture,
    DirectScene,
    LearnerText,
    SayMessage,
    ThemeMessage,
    TurnState,
    VisualChannel,
)

logger = logging.getLogger(__name__)

HINT_AFTER_S = 20.0
LISTENING_AFTER_S = 30.0
MINUTES_AFTER_S = 2100.0
FIRST_TEXT_TIMEOUT_S = 30.0
NOTICE_AFTER_S = 10.0
RETRIES_AT_ONCE = 2
RETRY_FIRST_S = 2.0
RETRY_CAP_S = 60.0

OUTLINE_LINES = ("OUTLINE", "HERE", "PASSED", "ADD")
CLOSE_LINES = ("CLOSE", "END")

Line = tuple[int, Shown]
Draws = list[tuple[SceneData, int | None]]
State = Literal["listening", "thinking", "speaking"]
Owed = Literal["reply", "retry"]
Fault = Literal["raised", "stalled", "empty", "capped", "refused"]
Notice = Literal["waiting", "listening", "stopped"]

CALL_FAULTS = (*CALL_ERRORS, httpx2.TimeoutException)
KEY_FAULTS = (AuthenticationError, PermissionDeniedError)


class _CutShort(Exception):
    def __init__(self, kind: Fault) -> None:
        super().__init__(kind)
        self.kind: Fault = kind


def request_from(subject: str, starting_from: str) -> str:
    return f"{subject}\n{starting_from}" if starting_from else subject


def _ms(start: float, end: float) -> int:
    return int((end - start) * 1000)


class _Said(NamedTuple):
    text: str
    at: float
    typed: bool


@dataclass
class _Reply:
    turn_id: str
    stream: TurnStream
    draft: Draft
    fed: float
    text: str = ""
    heard: Heard = field(default_factory=Heard)
    clauses: asyncio.Queue[Chunk | None] = field(default_factory=asyncio.Queue)
    riding: dict[int, list[Line]] = field(default_factory=dict)
    trailing: list[Line] = field(default_factory=list)
    starts: dict[int, float] = field(default_factory=dict)
    faults: list[tuple[float, Shown]] = field(default_factory=list)
    outlined: int = -1
    sent: bool = False
    fault: Fault | None = None
    error: str = "none"
    cut: float | None = None


class DirectLoop:
    def __init__(
        self,
        cfg: Settings,
        request: str,
        source: InputPath,
        speaker: Speaker,
        transport: Connection,
        reasoning: ReasoningClient,
        clock: Callable[[], float] = time.perf_counter,
        pace: Callable[[float], Awaitable[None]] = asyncio.sleep,
        *,
        captions: CaptionLog | None = None,
        stage_log: StageLog | None = None,
        compile_scene: Callable[[StageScene], SceneData] = compiled,
    ) -> None:
        self._cfg = cfg
        self._lesson = Lesson(request)
        self._source = source
        self._speaker = speaker
        self._transport = transport
        self._reasoning = reasoning
        self._clock = clock
        self._pace = pace
        self._captions = captions
        self._stage_log = stage_log
        self._compile_scene = compile_scene
        self._visuals = VisualChannel(transport)
        self._inbox: asyncio.Queue[_Said | asyncio.Task[None] | None] = asyncio.Queue()
        self._pushed = 0
        self._pictures: dict[int, float] = {}
        self._version = 0
        self._compiling: dict[int, asyncio.Task[Draws | SceneFault]] = {}
        self._chip: State | None = None
        self._turns = 0
        self._since: float | None = None
        self._began: float | None = None
        self._minuted = False
        self._live: _Reply | None = None
        self._owed: Owed | None = None
        # the learner's while they speak, then until the teaching task takes the line that ended it
        self._floor: _Said | Literal["speaking"] | None = None
        self._withdrawable = False
        self._stopped_reply: Literal["heard", "unheard"] | None = None
        self._hinted = False
        self._armed = False
        self._composing = False
        self._noticed: Notice | None = None
        self._failures = 0
        self._pause = 0.0
        self._ended = False
        self._over = False
        self._closed = False
        self._listening: asyncio.Task[None] | None = None
        self._teaching: asyncio.Task[None] | None = None
        self._reading: asyncio.Task[None] | None = None
        self._speaking: asyncio.Task[None] | None = None
        self._watching: asyncio.Task[None] | None = None
        self._hinting: asyncio.Task[None] | None = None
        self._pausing: asyncio.Task[None] | None = None
        self._sounding: asyncio.Task[None] | None = None
        transport.on_json(self._on_json)
        if captions is not None:
            captions.add("learner", "request", request)

    async def run(self) -> None:
        self._listening = asyncio.create_task(self._listen(), name="direct-listen")
        self._teaching = asyncio.create_task(self._teach(), name="direct-teach")
        try:
            done, _ = await asyncio.wait(
                {self._listening, self._teaching}, return_when=asyncio.FIRST_EXCEPTION
            )
            for task in done:
                if not task.cancelled():
                    task.result()
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        self._closed = True
        held = (
            self._listening,
            self._teaching,
            self._reading,
            self._speaking,
            self._watching,
            self._hinting,
            self._pausing,
            self._sounding,
            *self._compiling.values(),
        )
        tasks = [task for task in held if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _on_json(self, payload: dict[str, object]) -> None:
        try:
            message = DIRECT_CLIENT_MESSAGE.validate_python(payload)
        except ValidationError:
            kind = payload.get("type")
            logger.warning(
                "client.message_rejected type=%s", kind if isinstance(kind, str) else "unknown"
            )
            return
        if isinstance(message, SayMessage):
            if self._closed:
                return
            self._composing = False
            self._interrupt()
            self._quiet()
            self._floor = _Said(message.text, self._clock(), True)
            self._inbox.put_nowait(self._floor)
        elif isinstance(message, ComposingMessage):
            if self._closed or message.on == self._composing:
                return
            self._composing = message.on
            if self._armed:
                self._arm()
        elif isinstance(message, DirectDrawn):
            self._drawn(message)
        elif not isinstance(message, ThemeMessage):
            logger.warning("client.message_rejected type=%s", message.type)

    def _drawn(self, report: DirectDrawn) -> None:
        pushed = self._pictures.pop(report.seq, None)
        if pushed is None:
            logger.warning("client.message_rejected type=%s", report.type)
            return
        logger.log(
            logging.INFO if report.ok else logging.WARNING,
            "direct.drawn seq=%d ok=%s ms=%d",
            report.seq,
            "true" if report.ok else "false",
            _ms(pushed, self._clock()),
        )

    def _interrupt(self) -> None:
        self._disarm()
        reply = self._live
        if reply is None or reply.cut is not None:
            return
        reply.cut = self._clock()
        self._speaking.cancel()
        self._transport.flush_playout()
        self._reading.cancel()
        self._watching.cancel()

    def _arm(self) -> None:
        self._disarm()
        self._armed = not (self._hinted or self._ended or self._floor is not None)
        if self._armed and not self._composing:
            self._hinting = asyncio.create_task(self._after(HINT_AFTER_S), name="direct-hint")

    def _disarm(self) -> None:
        self._armed = False
        if self._hinting is not None:
            self._hinting.cancel()
            self._hinting = None

    def _quiet(self) -> None:
        if self._sounding is not None:
            self._sounding.cancel()
            self._sounding = None

    def _unpause(self) -> None:
        if self._pausing is not None:
            self._pausing.cancel()
            self._pausing = None

    async def _after(self, wait: float) -> None:
        await self._pace(wait)
        # the timer is its own token: one that was dropped while its token waited no longer matches
        self._inbox.put_nowait(asyncio.current_task())

    async def _listen(self) -> None:
        async for event in self._source.events():
            if isinstance(event, SpeechStarted):
                self._interrupt()
                self._floor = "speaking"
                self._quiet()
                self._sounding = asyncio.create_task(
                    self._after(LISTENING_AFTER_S), name="direct-sound"
                )
            elif isinstance(event, EndOfTurn):
                self._quiet()
                said = _Said(event.text, self._clock(), False)
                if self._floor == "speaking":
                    self._floor = said
                self._inbox.put_nowait(said)
        self._ended = True
        if self._floor == "speaking":
            self._floor = None
        self._disarm()
        self._unpause()
        self._quiet()
        self._inbox.put_nowait(None)

    async def _teach(self) -> None:
        await self._push(DirectOutline(parts=[]))
        await self._push(DirectPicture(picture=None, settle=True))
        self._turn(self._clock())
        self._owed = "reply"
        while await self._attend():
            while self._owed is not None and self._floor is None:
                if self._owed == "retry":
                    pause_ms = int(self._pause * 1000)
                    logger.warning("direct.retry attempt=%d pause_ms=%d", self._failures, pause_ms)
                self._owed = await self._reply()

    def _turn(self, since: float) -> None:
        self._turns += 1
        self._since = since

    async def _attend(self) -> bool:
        while self._owed is None or self._floor is not None:
            item = await self._inbox.get()
            if item is self._floor:
                self._floor = None
            if isinstance(item, _Said) and self._noticed == "listening":
                await self._notice(None)
            if item is None:
                if self._owed != "reply":
                    return False
                self._inbox.put_nowait(None)
            elif self._over:
                continue
            elif isinstance(item, asyncio.Task):
                if item is self._hinting:
                    self._hinting = None
                    self._armed = False
                    self._lesson.silent()
                    self._withdrawable = self._hinted = True
                    logger.info("direct.hint")
                    self._turn(self._clock())
                    self._owed = "reply"
                elif item is self._pausing:
                    self._pausing = None
                    self._owed = "retry"
                elif item is self._sounding:
                    self._sounding = None
                    await self._notice("listening")
            elif item.typed or any(char.isalnum() for char in item.text):
                await self._hear(item)
                self._owed = "reply"
            else:
                logger.info("direct.noise")
                if self._pausing is not None or self._owed is not None:
                    continue
                if self._stopped_reply is None:
                    self._arm()
                    continue
                if self._stopped_reply == "heard":
                    self._lesson.note(NO_WORDS)
                    self._turn(item.at)
                self._stopped_reply = None
                self._owed = "reply"
        if self._chip != "thinking":
            await self._state("thinking")
        return True

    async def _hear(self, line: _Said) -> None:
        self._disarm()
        self._unpause()
        if self._withdrawable:
            self._lesson.withdraw()
        self._withdrawable = self._hinted = False
        self._stopped_reply = None
        self._failures = 0
        self._turn(line.at)
        self._lesson.hear(line.text)
        began = self._began
        if began is not None and not self._minuted and self._clock() - began >= MINUTES_AFTER_S:
            self._minuted = True
            self._lesson.note(MINUTES)
            logger.info("direct.minutes")
        turn_id = f"turn-{self._turns}"
        if self._captions is not None:
            self._captions.add("learner", turn_id, line.text)
        await self._push(LearnerText(turn_id=turn_id, text=line.text))

    async def _reply(self) -> Owed | None:
        stream = self._reasoning.start_turn(
            self._lesson,
            effort=self._cfg.direct_effort,
            max_tokens=self._cfg.direct_max_tokens,
            model=self._cfg.direct_model,
            retries=0,
        )
        logger.info("direct.call")
        reply = _Reply(f"turn-{self._turns}", stream, self._lesson.draft(), self._clock())
        self._live = reply
        self._compiling = {}
        self._reading = asyncio.create_task(self._read(reply), name="direct-read")
        self._speaking = asyncio.create_task(self._speak(reply), name="direct-speak")
        self._watching = asyncio.create_task(self._watch(reply), name="direct-watch")
        tasks = {self._reading, self._speaking, self._watching}
        await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        if not self._reading.done():
            self._reading.cancel()
        self._watching.cancel()
        await asyncio.wait(tasks)
        self._live = None
        if reply.cut is not None or reply.fault is not None:
            for compiling in self._compiling.values():
                compiling.cancel()
        if reply.cut is not None or self._reading.cancelled() or reply.draft.undrawn_opening:
            await stream.cancel()
        if not self._watching.cancelled():
            self._watching.result()
        for task in (self._speaking, self._reading):
            if not task.cancelled():
                task.result()
            elif reply.cut is None and reply.fault is None:
                raise RuntimeError("a reply task was cancelled from outside the loop")
        if self._since is not None and reply.starts:
            start = next(iter(reply.starts.values()))
            if reply.cut is None or start <= reply.cut:
                ms = _ms(self._since, start)
                logger.info("direct.first_sound turn_id=%s ms=%d", reply.turn_id, ms)
                self._since = None
        if reply.cut is not None:
            return await self._interrupted(reply)
        if reply.fault is not None:
            return await self._faulted(reply)
        if reply.draft.undrawn_opening:
            self._lesson.unspoken()
            logger.info("direct.recall turn_id=%s", reply.turn_id)
            return "reply"
        return await self._taken(reply)

    async def _interrupted(self, reply: _Reply) -> None:
        heard = reply.heard.text(reply.cut)
        if heard:
            self._lesson.cut(heard, "learner")
            self._tell(reply, reply.cut)
            logger.info("direct.cut by=learner")
            self._withdrawable = False
        if heard or reply.sent:
            board = self._lesson.board
            await self._push(DirectOutline(parts=board.parts, settle=True))
            scene = board.scene
            if scene is None:
                await self._push(DirectPicture(picture=board.picture, settle=True))
            elif isinstance(draws := await self._compiled(scene, settle=True), SceneFault):
                self._log_fault(reply, scene, draws)
                sounded = (chunk for chunk, at in reply.starts.items() if at <= reply.cut)
                for key, shown in (line for chunk in sounded for line in reply.riding[chunk]):
                    # an outline or refused line carries the scene too: only a change to it compiled
                    if key in self._compiling and shown.scene.scene_id == scene.scene_id:
                        self._lesson.faulted(shown.data, scene.scene_id)
                        self._row(reply, "fault", shown.data, reason=str(draws))
                await self._push(DirectPicture(picture=None, settle=True))
            else:
                await self._stage(scene, draws, settle=True)
        await self._state("listening", interrupted=True)
        self._stopped_reply = "heard" if heard else "unheard"

    async def _faulted(self, reply: _Reply) -> Owed | None:
        logger.warning("direct.fault kind=%s error=%s", reply.fault, reply.error)
        now = self._clock()
        heard = reply.heard.text(now)
        if heard:
            self._lesson.cut(heard, "fault")
            self._tell(reply, now)
            logger.info("direct.cut by=fault")
            self._withdrawable = False
            self._turn(self._clock())
        if reply.fault == "refused":
            self._over = True
            await self._notice("stopped")
            return None
        await self._notice("waiting")
        if self._ended:
            return None
        self._failures += 1
        paced = self._failures > RETRIES_AT_ONCE
        self._pause = min(max(self._pause * 2, RETRY_FIRST_S), RETRY_CAP_S) if paced else 0.0
        if self._chip != "thinking":
            await self._state("thinking")
        if paced:
            self._pausing = asyncio.create_task(self._after(self._pause), name="direct-pause")
            return None
        return "retry"

    async def _taken(self, reply: _Reply) -> Owed | None:
        now = self._clock()
        for key, shown in reply.trailing:
            if shown.data.keyword not in OUTLINE_LINES:
                reply.heard.lands(key, now)
                await self._show(reply, key, shown, 0, now)
        turn = self._lesson.take(reply.text)
        if turn.followup == "close_refused":
            self._row(reply, "line", DONE, drawn=False, reason=turn.followup)
        self._tell(reply)
        if reply.stream.usage is not None:
            self._lesson.sized(reply.stream.usage.prompt_tokens)
        logger.info(
            "direct.turn turn_id=%s followup=%s refusals=%d over=%s",
            reply.turn_id,
            turn.followup or "none",
            len(turn.refusals),
            "true" if turn.over else "false",
        )
        self._failures = 0
        self._withdrawable = turn.followup is not None
        if self._withdrawable:
            return "reply"
        if turn.over:
            self._over = True
            await self._push(DirectNotice(kind="over"))
        else:
            await self._state("listening")
            self._arm()
        return None

    async def _watch(self, reply: _Reply) -> None:
        await self._pace(NOTICE_AFTER_S)
        if not reply.text.strip():
            await self._notice("waiting")
        while (left := reply.fed + FIRST_TEXT_TIMEOUT_S - self._clock()) > 0:
            await self._pace(left)
        reply.fault = "stalled"
        self._reading.cancel()

    async def _pieces(self, reply: _Reply) -> AsyncIterator[str | Shown]:
        silent = True
        async for chunk in reply.stream:
            if chunk.kind != "spoken":
                continue
            now = self._clock()
            if silent:
                silent = False
                logger.info("direct.first_text ms=%d", _ms(reply.fed, now))
            reply.fed = now
            reply.text += chunk.text
            if reply.text.strip():
                await self._notice(None)
            for piece in reply.draft.feed(chunk.text):
                yield piece.text if isinstance(piece, Speech) else piece
            if reply.draft.undrawn_opening:
                return
        if reply.stream.ran_out or not reply.text.strip():
            # raised before the draft closes: a reply cut short may end on half a line
            raise _CutShort("capped" if reply.stream.ran_out else "empty")
        for piece in reply.draft.close():
            yield piece.text if isinstance(piece, Speech) else piece

    async def _read(self, reply: _Reply) -> None:
        waiting: list[Line] = []
        staged = self._lesson.board.scene
        try:
            pieces = spoken_text(self._pieces(reply), Scrubber())
            async for item in clause_chunks(pieces):
                if isinstance(item, str):
                    chunk = Chunk(len(reply.riding) + 1, item)
                    reply.heard.clause(chunk.id, item)
                    reply.riding[chunk.id] = waiting
                    waiting = []
                    reply.clauses.put_nowait(chunk)
                else:
                    key = reply.heard.line(item.data)
                    # the board replaces its scene on each line it takes: the same one is no change
                    if item.scene is not None and item.scene is not staged:
                        self._compiling[key] = asyncio.create_task(
                            self._compiled(item.scene), name="direct-compile"
                        )
                    staged = item.scene
                    waiting.append((key, item))
            if reply.draft.undrawn_opening:
                return
            reply.trailing = waiting
            now = self._clock()
            for key, shown in waiting:
                if shown.data.keyword in OUTLINE_LINES:
                    reply.heard.lands(key, now)
                    await self._show(reply, key, shown, 0, now)
        except _CutShort as short:
            reply.fault = short.kind
        except KEY_FAULTS as error:
            reply.fault, reply.error = "refused", type(error).__name__
        except CALL_FAULTS as error:
            reply.fault, reply.error = "raised", type(error).__name__
        finally:
            self._watching.cancel()
            reply.clauses.put_nowait(None)

    async def _speak(self, reply: _Reply) -> None:
        async def clauses() -> AsyncIterator[Chunk]:
            while (chunk := await reply.clauses.get()) is not None:
                yield chunk

        async def on_play(chunk: Chunk, lead_ms: int) -> None:
            at = self._clock() + lead_ms / 1000
            lines = reply.riding[chunk.id]
            reply.starts[chunk.id] = at
            reply.heard.sounds(chunk.id, at)
            for key, _ in lines:
                reply.heard.lands(key, at)
            if self._began is None:
                self._began = at
            if self._captions is not None:
                self._captions.add("tutor", reply.turn_id, chunk.text)
            if self._chip != "speaking":
                await self._state("speaking", lead_ms=lead_ms)
            for key, shown in lines:
                await self._show(reply, key, shown, lead_ms, at)
            await self._push(Caption(turn_id=reply.turn_id, text=chunk.text, lead_ms=lead_ms))

        async def on_spoken(chunk: Chunk, lead_ms: int, audio_ms: int) -> None:
            until = self._clock() + (lead_ms + audio_ms) / 1000
            reply.heard.sounds(chunk.id, reply.starts[chunk.id], until)

        await self._speaker.speak(clauses(), on_play, on_spoken)
        end = reply.heard.end()
        now = self._clock()
        if end is not None and end > now:
            await self._pace(end - now)

    async def _show(self, reply: _Reply, key: int, shown: Shown, lead_ms: int, at: float) -> None:
        keyword = shown.data.keyword
        if keyword in OUTLINE_LINES:
            # a line at the reply's end lands first; an older outline sent after it would undo it
            if key > reply.outlined:
                reply.outlined = key
                reply.sent = True
                await self._push(DirectOutline(parts=shown.parts, lead_ms=lead_ms))
        elif keyword in CLOSE_LINES:
            if shown.refused is None:
                return
        elif shown.scene is None:
            reply.sent = True
            await self._push(DirectPicture(picture=shown.picture, lead_ms=lead_ms))
        elif key in self._compiling:
            reply.sent = True
            draws = await self._compiling[key]
            scene_id = shown.scene.scene_id
            if any(lost.scene.scene_id == scene_id for _, lost in reply.faults):
                # the lesson drops a faulted scene once the reply is recorded: no change to it stays
                draws = SceneFault("dropped")
            if isinstance(draws, SceneFault):
                reply.faults.append((at, shown))
                self._log_fault(reply, shown.scene, draws)
                await self._push(DirectPicture(picture=None, lead_ms=lead_ms))
                self._row(reply, "fault", shown.data, reason=str(draws))
                return
            await self._stage(shown.scene, draws, lead_ms=lead_ms)
        self._row(reply, "line", shown.data, drawn=shown.refused is None, reason=shown.refused)

    def _draws(self, scene: StageScene, settle: bool = False) -> Draws:
        return [(self._compile_scene(send.scene), send.play) for send in sends(scene, settle)]

    async def _compiled(self, scene: StageScene, settle: bool = False) -> Draws | SceneFault:
        try:
            return await asyncio.to_thread(self._draws, scene, settle)
        except SceneFault as fault:
            # returned, not raised: a reply cut before this line plays never awaits the task
            return fault

    async def _stage(
        self, scene: StageScene, draws: Draws, *, lead_ms: int = 0, settle: bool = False
    ) -> None:
        for data, play in draws:
            self._version += 1
            await self._push(
                DirectScene(
                    scene_id=scene.scene_id,
                    version=self._version,
                    data=data,
                    play=play,
                    lead_ms=lead_ms,
                    settle=settle,
                )
            )

    def _tell(self, reply: _Reply, heard_by: float = inf) -> None:
        for at, shown in reply.faults:
            if at <= heard_by:
                self._lesson.faulted(shown.data, shown.scene.scene_id)

    def _log_fault(self, reply: _Reply, scene: StageScene, fault: SceneFault) -> None:
        logger.warning(
            "direct.scene_fault turn_id=%s scene_id=%s code=%s",
            reply.turn_id,
            scene.scene_id,
            fault,
        )

    def _row(
        self,
        reply: _Reply,
        kind: Literal["line", "fault"],
        data: Data,
        *,
        drawn: bool | None = None,
        reason: str | None = None,
    ) -> None:
        if self._stage_log is not None:
            line = written(data.keyword, data.body)
            self._stage_log.add(reply.turn_id, kind, line, drawn, reason)

    async def _notice(self, kind: Notice | None) -> None:
        if kind != self._noticed:
            self._noticed = kind
            await self._push(DirectNotice(kind=kind))

    async def _state(self, state: State, *, interrupted: bool = False, lead_ms: int = 0) -> None:
        self._chip = state
        await self._push(TurnState(state=state, interrupted=interrupted, lead_ms=lead_ms))

    async def _push(self, payload: ChannelPayload) -> None:
        self._pushed += 1
        if isinstance(payload, DirectPicture | DirectScene):
            self._pictures[self._pushed] = self._clock()
        await self._visuals.push(payload)
