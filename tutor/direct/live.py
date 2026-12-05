import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field

from pydantic import ValidationError

from tutor.captions import CaptionLog
from tutor.chunker import Scrubber, clause_chunks, spoken_text
from tutor.config import Settings
from tutor.direct.heard import Heard
from tutor.direct.lesson import Draft, Lesson, Shown, Turn
from tutor.direct.reply import Speech
from tutor.input_path import EndOfTurn, InputPath
from tutor.reasoning import ReasoningClient, TurnStream
from tutor.speech import Chunk, Speaker
from tutor.transport import Connection
from tutor.visuals import (
    CLIENT_MESSAGE,
    Caption,
    ChannelPayload,
    DirectDrawn,
    DirectNotice,
    DirectOutline,
    DirectPicture,
    LearnerText,
    SayMessage,
    ThemeMessage,
    TurnState,
    VisualChannel,
)

logger = logging.getLogger(__name__)

OUTLINE_LINES = ("OUTLINE", "HERE", "PASSED", "ADD")
CLOSE_LINES = ("CLOSE", "END")

Line = tuple[int, Shown]


def request_from(subject: str, starting_from: str) -> str:
    return f"{subject}\n{starting_from}" if starting_from else subject


def _ms(start: float, end: float) -> int:
    return int((end - start) * 1000)


@dataclass
class _Reply:
    turn_id: str
    stream: TurnStream
    draft: Draft
    text: str = ""
    heard: Heard = field(default_factory=Heard)
    clauses: asyncio.Queue[Chunk | None] = field(default_factory=asyncio.Queue)
    riding: dict[int, list[Line]] = field(default_factory=dict)
    trailing: list[Line] = field(default_factory=list)
    starts: dict[int, float] = field(default_factory=dict)
    outlined: int = -1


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
    ) -> None:
        self._cfg = cfg
        self._lesson = Lesson(request)
        self._source = source
        self._speaker = speaker
        self._reasoning = reasoning
        self._clock = clock
        self._pace = pace
        self._captions = captions
        self._visuals = VisualChannel(transport)
        self._lines: asyncio.Queue[tuple[str, float] | None] = asyncio.Queue()
        self._pushed = 0
        self._pictures: dict[int, float] = {}
        self._since: float | None = None
        self._listening: asyncio.Task[None] | None = None
        self._teaching: asyncio.Task[None] | None = None
        self._reading: asyncio.Task[None] | None = None
        self._speaking: asyncio.Task[None] | None = None
        transport.on_json(self._on_json)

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
        held = (self._listening, self._teaching, self._reading, self._speaking)
        tasks = [task for task in held if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _on_json(self, payload: dict[str, object]) -> None:
        try:
            message = CLIENT_MESSAGE.validate_python(payload)
        except ValidationError:
            kind = payload.get("type")
            logger.warning(
                "client.message_rejected type=%s", kind if isinstance(kind, str) else "unknown"
            )
            return
        if isinstance(message, SayMessage):
            self._hear(message.text)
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

    def _hear(self, text: str) -> None:
        self._lines.put_nowait((text, self._clock()))

    async def _listen(self) -> None:
        async for event in self._source.events():
            if isinstance(event, EndOfTurn):
                self._hear(event.text)
        self._lines.put_nowait(None)

    async def _teach(self) -> None:
        await self._push(DirectOutline(parts=[]))
        await self._push(DirectPicture(picture=None, settle=True))
        await self._push(TurnState(state="thinking"))
        turns = 1
        self._since = self._clock()
        over = await self._answer("turn-1")
        while (line := await self._lines.get()) is not None:
            if over:
                continue
            text, self._since = line
            turns += 1
            turn_id = f"turn-{turns}"
            self._lesson.hear(text)
            if self._captions is not None:
                self._captions.add("learner", turn_id, text)
            await self._push(LearnerText(turn_id=turn_id, text=text))
            await self._push(TurnState(state="thinking"))
            over = await self._answer(turn_id)

    async def _answer(self, turn_id: str) -> bool:
        turn = await self._reply(turn_id)
        while turn.followup is not None:
            turn = await self._reply(turn_id)
        if turn.over:
            await self._push(DirectNotice(kind="over"))
        else:
            await self._push(TurnState(state="listening"))
        return turn.over

    async def _reply(self, turn_id: str) -> Turn:
        start = self._clock()
        stream = self._reasoning.start_turn(
            self._lesson,
            effort=self._cfg.direct_effort,
            max_tokens=self._cfg.direct_max_tokens,
            model=self._cfg.direct_model,
            retries=0,
        )
        logger.info("direct.call")
        reply = _Reply(turn_id, stream, self._lesson.draft())
        self._reading = asyncio.create_task(self._read(reply, start), name="direct-read")
        self._speaking = asyncio.create_task(self._speak(reply), name="direct-speak")
        await asyncio.wait({self._reading, self._speaking}, return_when=asyncio.FIRST_EXCEPTION)
        if not self._reading.done():
            self._reading.cancel()
            await asyncio.wait({self._reading})
            self._speaking.result()
        await asyncio.wait({self._speaking})
        self._reading.result()
        self._speaking.result()
        end = reply.heard.end()
        now = self._clock()
        if end is not None and end > now:
            await self._pace(end - now)
        now = self._clock()
        for key, shown in reply.trailing:
            if shown.data.keyword not in OUTLINE_LINES:
                reply.heard.lands(key, now)
                await self._show(reply, key, shown, 0)
        turn = self._lesson.take(reply.text)
        if stream.usage is not None:
            self._lesson.sized(stream.usage.prompt_tokens)
        logger.info(
            "direct.turn turn_id=%s followup=%s refusals=%d over=%s",
            turn_id,
            turn.followup or "none",
            len(turn.refusals),
            "true" if turn.over else "false",
        )
        return turn

    async def _pieces(self, reply: _Reply, start: float) -> AsyncIterator[str | Shown]:
        silent = True
        async for chunk in reply.stream:
            if chunk.kind != "spoken":
                continue
            if silent:
                silent = False
                logger.info("direct.first_text ms=%d", _ms(start, self._clock()))
            reply.text += chunk.text
            for piece in reply.draft.feed(chunk.text):
                yield piece.text if isinstance(piece, Speech) else piece
        for piece in reply.draft.close():
            yield piece.text if isinstance(piece, Speech) else piece

    async def _read(self, reply: _Reply, start: float) -> None:
        waiting: list[Line] = []
        try:
            pieces = spoken_text(self._pieces(reply, start), Scrubber())
            async for item in clause_chunks(pieces):
                if isinstance(item, str):
                    chunk = Chunk(len(reply.riding) + 1, item)
                    reply.heard.clause(chunk.id, item)
                    reply.riding[chunk.id] = waiting
                    waiting = []
                    reply.clauses.put_nowait(chunk)
                else:
                    waiting.append((reply.heard.line(item.data), item))
            reply.trailing = waiting
            now = self._clock()
            for key, shown in waiting:
                if shown.data.keyword in OUTLINE_LINES:
                    reply.heard.lands(key, now)
                    await self._show(reply, key, shown, 0)
        finally:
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
            if self._captions is not None:
                self._captions.add("tutor", reply.turn_id, chunk.text)
            if self._since is not None:
                ms = _ms(self._since, at)
                logger.info("direct.first_sound turn_id=%s ms=%d", reply.turn_id, ms)
                self._since = None
                await self._push(TurnState(state="speaking", lead_ms=lead_ms))
            for key, shown in lines:
                await self._show(reply, key, shown, lead_ms)
            await self._push(Caption(turn_id=reply.turn_id, text=chunk.text, lead_ms=lead_ms))

        async def on_spoken(chunk: Chunk, lead_ms: int, audio_ms: int) -> None:
            until = self._clock() + (lead_ms + audio_ms) / 1000
            reply.heard.sounds(chunk.id, reply.starts[chunk.id], until)

        await self._speaker.speak(clauses(), on_play, on_spoken)

    async def _show(self, reply: _Reply, key: int, shown: Shown, lead_ms: int) -> None:
        keyword = shown.data.keyword
        if keyword in OUTLINE_LINES:
            # a line at the reply's end lands first; an older outline sent after it would undo it
            if key > reply.outlined:
                reply.outlined = key
                await self._push(DirectOutline(parts=shown.parts, lead_ms=lead_ms))
        elif keyword not in CLOSE_LINES:
            await self._push(DirectPicture(picture=shown.picture, lead_ms=lead_ms))

    async def _push(self, payload: ChannelPayload) -> None:
        self._pushed += 1
        if isinstance(payload, DirectPicture):
            self._pictures[self._pushed] = self._clock()
        await self._visuals.push(payload)
