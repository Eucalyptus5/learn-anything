import asyncio
import json
import logging
import os
import re
import threading
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx2
import openai
import pytest
from pydantic import TypeAdapter

from tests.direct_fakes import (
    HANG_GUARD_S,
    GatedStream,
    Hold,
    Page,
    SceneCompiler,
    ScriptedReasoning,
    ScriptedSource,
    TimedSpeaker,
    Timeline,
    reply_stream,
)
from tests.fakes import FakeStream
from tests.test_direct_board import ROW, SEVEN, SIX_CELLS, TABLE
from tests.test_direct_lesson import (
    ASKED,
    CUT_BY_FAULT,
    CUT_BY_LEARNER,
    FIRST,
    LONG,
    MINUTES,
    NO_OUTLINE,
    NO_PICTURE,
    NO_QUESTION,
    NO_WORDS,
    SILENT,
    STALE,
    STOPPED,
    tutor,
    user,
)
from tutor.captions import CaptionLog, StageLog
from tutor.config import Settings
from tutor.cost import TurnUsage
from tutor.direct.lesson import NOT_DRAWN, STILL_OPEN
from tutor.direct.live import (
    FIRST_TEXT_TIMEOUT_S,
    HINT_AFTER_S,
    LISTENING_AFTER_S,
    MINUTES_AFTER_S,
    NOTICE_AFTER_S,
    RETRY_CAP_S,
    DirectLoop,
    request_from,
)
from tutor.direct.prompt import DIRECT_PROMPT
from tutor.direct.scene import StageScene
from tutor.input_path import EndOfTurn, InputEvent, PartialTranscript, SpeechStarted
from tutor.motion.schema import SceneData
from tutor.reasoning import CALL_ERRORS, Conversation, TurnChunk
from tutor.speech import Chunk
from tutor.visuals import ChannelPayload

SUBJECT = "the two-pointer technique"
SYSTEM = {"role": "system", "content": DIRECT_PROMPT}
SORTED, WHICH = re.split(r"(?<=\.) ", ASKED)
LEFT = "the left one"
WHY = "Right. Why is no pair missed?"
WHY_SAID = ["Right.", "Why is no pair missed?"]
RIGHT = "or the right one"
HINT = "Look at which end holds the small numbers."
THINKING = {"type": "state", "state": "thinking", "interrupted": False, "lead_ms": 0}
LISTENING = {"type": "state", "state": "listening", "interrupted": False, "lead_ms": 0}
INTERRUPTED = {"type": "state", "state": "listening", "interrupted": True, "lead_ms": 0}
WAITING = {"type": "direct.notice", "kind": "waiting"}
CAME = {"type": "direct.notice", "kind": None}
STILL_LISTENING = {"type": "direct.notice", "kind": "listening"}
TYPING = {"type": "composing", "on": True}
IDLE = {"type": "composing", "on": False}

ROW_IS, TARGET, EACH, MOVES = (
    "The row is sorted.",
    "The target is twelve.",
    "Each step is a row.",
    "Which arrow moves first?",
)
TWO_HEARD = f"{SEVEN}\n{SIX_CELLS}\n{ROW_IS} {TARGET}"
CELLS_ASKED = f"{SIX_CELLS}\n{ASKED}"
FOUR = f"{TWO_HEARD}\n{TABLE}\n{EACH} {MOVES}"
TWO_SOUND = [(0, 1000), (1000, 2000)]
SIX_SHOWN = {
    "kind": "array",
    "cells": ["1", "3", "4", "6", "8", "11"],
    "arrows": [{"label": "left", "cell": 1}, {"label": "right", "cell": 6}],
    "mark": None,
}


@dataclass
class Room:
    loop: DirectLoop
    source: ScriptedSource
    speaker: TimedSpeaker
    timeline: Timeline
    reasoning: ScriptedReasoning
    page: Page
    log: list[object]
    compiler: SceneCompiler


ROOMS: list[tuple[str, Room]] = []


def loop(
    replies: Sequence[str | FakeStream],
    events: Sequence[InputEvent] = (),
    *,
    timings: Sequence[tuple[int, int]] = (),
    hold_before: int | None = None,
    fail_before: int | None = None,
    closed: bool = False,
    request: str = SUBJECT,
    captions: CaptionLog | None = None,
    stage_log: StageLog | None = None,
    compiler: SceneCompiler | None = None,
    real_compile: bool = False,
) -> Room:
    cfg = Settings(_env_file=None, reasoning_api_base="http://x", reasoning_api_key="k")
    log: list[object] = []
    source = ScriptedSource(events)
    speaker = TimedSpeaker(timings, hold_before, fail_before, log)
    timeline = Timeline()
    reasoning = ScriptedReasoning(replies, timeline, log)
    page = Page(closed, log)
    compiler = compiler or SceneCompiler()
    faked = {} if real_compile else {"compile_scene": compiler}
    made = DirectLoop(
        cfg,
        request,
        source,
        speaker,
        page,
        reasoning,
        timeline,
        timeline.pace,
        captions=captions,
        stage_log=stage_log,
        **faked,
    )
    room = Room(made, source, speaker, timeline, reasoning, page, log, compiler)
    ROOMS.append((os.environ["PYTEST_CURRENT_TEST"].split("::")[-1].split()[0], room))
    return room


def sent(room: Room, kind: str | None = None) -> list[dict[str, object]]:
    return [dict(payload) for payload in room.page.sent if kind in (None, payload["type"])]


def without_seq(payload: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in payload.items() if key != "seq"}


def states(room: Room) -> list[object]:
    return [payload["state"] for payload in sent(room, "state")]


def texts(room: Room, kind: str) -> list[object]:
    return [payload["text"] for payload in sent(room, kind)]


def last_user(room: Room, call: int) -> dict[str, object]:
    return room.reasoning.messages[call][-1]


async def finished(room: Room, running: asyncio.Task[None] | None = None) -> None:
    room.source.end()
    await asyncio.wait_for(running or room.loop.run(), HANG_GUARD_S)


def logged(caplog: pytest.LogCaptureFixture, name: str) -> list[str]:
    return [line for line in caplog.messages if line.split()[0] == name]


def hint_timers() -> list[asyncio.Task[object]]:
    return [task for task in asyncio.all_tasks() if task.get_name() == "direct-hint"]


def pause_timers() -> list[asyncio.Task[object]]:
    return [task for task in asyncio.all_tasks() if task.get_name() == "direct-pause"]


def notices(room: Room) -> list[dict[str, object]]:
    return [without_seq(notice) for notice in sent(room, "direct.notice")]


async def test_first_payload_enters_direct_mode() -> None:
    gate = asyncio.Event()
    held = GatedStream(gate, FIRST)
    room = loop([held])

    running = asyncio.create_task(room.loop.run())
    await asyncio.wait_for(held.started.wait(), HANG_GUARD_S)
    before = sent(room)
    gate.set()
    await finished(room, running)

    outline = {"type": "direct.outline", "seq": 1, "parts": [], "lead_ms": 0, "settle": False}
    assert before[0] == outline
    assert before[-1] == {**THINKING, "seq": len(before)}
    assert [payload["type"] for payload in before] == ["direct.outline", "direct.picture", "state"]
    assert len(sent(room)) > len(before)


async def test_the_stage_is_cleared_at_the_start() -> None:
    room = loop([FIRST])

    await finished(room)

    cleared = {"type": "direct.picture", "seq": 2, "picture": None, "lead_ms": 0, "settle": True}
    assert sent(room)[1] == cleared
    assert sent(room)[2] == {**THINKING, "seq": 3}


async def test_the_request_is_the_first_user_turn() -> None:
    plain = loop([FIRST])
    placed = loop([FIRST], request=request_from(SUBJECT, "I know loops."))

    await finished(plain)
    await finished(placed)

    assert request_from(SUBJECT, "") == SUBJECT
    assert plain.reasoning.messages == [[SYSTEM, user(SUBJECT)]]
    assert placed.reasoning.messages == [[SYSTEM, user(f"{SUBJECT}\nI know loops.")]]


async def test_calls_use_the_direct_setting() -> None:
    room = loop([FIRST, WHY], [EndOfTurn(text=LEFT)])

    await finished(room)

    setting = {"model": "muse-ember-1.0", "effort": "medium", "max_tokens": 12000, "retries": 0}
    assert room.reasoning.calls == [setting, setting]


async def test_speech_is_captioned_and_data_is_never_spoken(tmp_path: Path) -> None:
    path = tmp_path / "captions.jsonl"
    captions = CaptionLog(path)
    room = loop([FIRST], timings=[(0, 0), (1500, 0)], captions=captions)

    running = asyncio.create_task(room.loop.run())
    room.timeline.advance(await room.timeline.parked())
    await finished(room, running)
    await captions.aclose()

    assert room.speaker.spoken == [SORTED, WHICH]
    assert not any(word in said for said in room.speaker.spoken for word in ("OUTLINE", "ARRAY"))
    assert [without_seq(caption) for caption in sent(room, "caption")] == [
        {"type": "caption", "turn_id": "turn-1", "text": SORTED, "lead_ms": 0, "scene_id": None},
        {"type": "caption", "turn_id": "turn-1", "text": WHICH, "lead_ms": 1500, "scene_id": None},
    ]
    rows = [json.loads(row) for row in path.read_text().splitlines()]
    assert [(row["who"], row["turn_id"], row["text"]) for row in rows] == [
        ("learner", "request", SUBJECT),
        ("tutor", "turn-1", SORTED),
        ("tutor", "turn-1", WHICH),
    ]


async def test_the_outline_lands_when_the_stream_ends() -> None:
    room = loop([FIRST], hold_before=2)

    running = asyncio.create_task(room.loop.run())
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    landed = sent(room, "direct.outline")[-1]
    captioned = texts(room, "caption")
    room.speaker.release()
    await finished(room, running)

    assert len(landed["parts"]) == 7
    assert (landed["lead_ms"], landed["settle"]) == (0, False)
    assert captioned == [SORTED]
    assert texts(room, "caption") == [SORTED, WHICH]


def cells(room: Room) -> list[object]:
    pictures = [payload["picture"] for payload in sent(room, "direct.picture")]
    return [picture and picture["cells"] for picture in pictures]


async def test_a_picture_rides_the_clause_after_it() -> None:
    reply = "One.\nARRAY: 2, 7\nWhich moves?"
    timings = [(0, 0), (0, 0), (0, 400), (640, 900)]
    room = loop([FIRST, reply], [EndOfTurn(text=LEFT)], timings=timings, hold_before=4)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    drawn, captioned = cells(room), texts(room, "caption")
    room.speaker.release()
    room.timeline.advance(await room.timeline.parked())
    await finished(room, running)

    assert ["2", "7"] not in drawn
    assert captioned == [SORTED, WHICH, "One."]
    kinds = [(payload["type"], payload.get("text")) for payload in sent(room)]
    at = kinds.index(("caption", "Which moves?"))
    picture = {"kind": "array", "cells": ["2", "7"], "arrows": [], "mark": None}
    assert without_seq(sent(room)[at - 1]) == {
        "type": "direct.picture",
        "picture": picture,
        "lead_ms": 640,
        "settle": False,
    }
    assert cells(room).count(["2", "7"]) == 1


async def test_an_outline_line_before_a_clause_rides_it() -> None:
    reply = "HERE: 2\nNow the window. What does it hold?"
    timings = [(0, 0), (0, 0), (320, 0)]
    room = loop([FIRST, reply], [EndOfTurn(text=LEFT)], timings=timings)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    room.timeline.advance(await room.timeline.parked())
    await finished(room, running)

    kinds = [(payload["type"], payload.get("text")) for payload in sent(room)]
    outline = sent(room)[kinds.index(("caption", "Now the window.")) - 1]
    assert (outline["type"], outline["lead_ms"]) == ("direct.outline", 320)
    assert [part["state"] for part in outline["parts"]][:3] == ["left", "here", "left"]
    assert len(sent(room, "direct.outline")) == 3


async def test_a_trailing_outline_line_is_not_undone_by_an_earlier_one() -> None:
    reply = "HERE: 2\nNow the window. What does it hold?\nPASSED: 1"
    room = loop([FIRST, reply], [EndOfTurn(text=LEFT)])

    await finished(room)

    shown = sent(room, "direct.outline")[-1]
    assert [part["state"] for part in shown["parts"]][:3] == ["passed", "here", "left"]


def rows(room: Room) -> list[object]:
    return [
        payload["picture"]["rows"]
        for payload in sent(room, "direct.picture")
        if payload["picture"] and payload["picture"]["kind"] == "table"
    ]


async def test_a_trailing_picture_waits_for_the_last_clause() -> None:
    reply = f"{TABLE}\nWhich row comes first?\n{ROW}"
    timings = [(0, 0), (0, 0), (640, 2000)]
    room = loop([FIRST, reply], [EndOfTurn(text=LEFT)], timings=timings)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    due = await room.timeline.parked()
    early = rows(room)
    room.timeline.advance(due)
    await finished(room, running)

    assert due == pytest.approx((640 + 2000) / 1000)
    assert early == [[]]
    assert rows(room) == [[], [["1", "1", "11", "12"]]]
    last = sent(room, "direct.picture")[-1]
    assert (last["lead_ms"], last["settle"]) == (0, False)
    assert last["seq"] > sent(room, "caption")[-1]["seq"]


async def test_an_uncut_reply_is_taken_whole() -> None:
    room = loop([FIRST, WHY], [EndOfTurn(text=LEFT)], timings=[(0, 0), (0, 2000)])

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await room.timeline.parked()
    calls = len(room.reasoning.calls)
    room.timeline.advance(2.0)
    await finished(room, running)

    assert calls == 1
    assert room.reasoning.messages[1] == [SYSTEM, user(SUBJECT), tutor(FIRST), user(LEFT)]


async def test_a_followup_joins_the_turn() -> None:
    stated = f"{SIX_CELLS}\n{SORTED}\n{SEVEN}"
    room = loop([stated, WHICH])

    await finished(room)

    assert last_user(room, 1) == user(NO_QUESTION)
    assert room.reasoning.messages[1][-2] == tutor(stated)
    assert [caption["turn_id"] for caption in sent(room, "caption")] == ["turn-1", "turn-1"]
    assert states(room) == ["thinking", "speaking", "listening"]
    assert len(room.reasoning.calls) == 2


async def test_a_refused_close_is_not_spoken_past_its_mark() -> None:
    one_open = "PASSED: 1 2 4 5 6 7\nMARK: 2\nAnd the variants?"
    early = "Good.\nCLOSE: done\nOne last case."
    asked = "What changes with three arrows?"
    lines = [EndOfTurn(text=LEFT), EndOfTurn(text="no idea")]
    room = loop([FIRST, one_open, early, asked], lines)

    await finished(room)

    assert room.speaker.spoken == [SORTED, WHICH, "And the variants?", "Good.", asked]
    assert last_user(room, 3) == user(f"[room: {STILL_OPEN.format(parts='3 variants')}]")
    assert room.reasoning.messages[3][-2] == tutor("Good.")


async def test_a_refused_line_is_told_to_the_voice() -> None:
    reply = f"{ROW}\nWhich moves next?"
    lines = [EndOfTurn(text=LEFT), EndOfTurn(text="the right one")]
    room = loop([FIRST, reply, WHY], lines)

    await finished(room)

    first, *later = [picture for picture in cells(room) if picture is not None]
    assert rows(room) == []
    assert all(picture == first for picture in later)
    note = NOT_DRAWN.format(line=ROW, reason="no_target")
    assert last_user(room, 2) == user(f"the right one\n[room: {note}]")


async def test_the_end_closes_the_lesson() -> None:
    lines = [EndOfTurn(text="stop here"), EndOfTurn(text="one more thing")]
    room = loop([FIRST, STOPPED], lines, timings=[(0, 0), (0, 0), (0, 2000)])

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    due = await room.timeline.parked()
    early = sent(room, "direct.notice")
    room.timeline.advance(due)
    await room.page.saw(type="direct.notice")
    await finished(room, running)

    assert early == []
    assert [without_seq(notice) for notice in sent(room, "direct.notice")] == [
        {"type": "direct.notice", "kind": "over"}
    ]
    assert len(room.reasoning.calls) == 2
    assert states(room) == ["thinking", "speaking", "listening", "thinking", "speaking"]
    assert texts(room, "transcript") == ["stop here"]


async def test_listening_follows_the_last_clause() -> None:
    room = loop([FIRST], timings=[(0, 1500), (640, 2000)])

    running = asyncio.create_task(room.loop.run())
    due = await room.timeline.parked()
    early = states(room)
    room.timeline.advance(due)
    await finished(room, running)

    assert due == pytest.approx((640 + 2000) / 1000)
    assert early == ["thinking", "speaking"]
    assert without_seq(sent(room, "state")[-1]) == LISTENING
    assert states(room) == ["thinking", "speaking", "listening"]


async def test_a_typed_line_is_a_learner_line() -> None:
    room = loop([FIRST, WHY])

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**LISTENING)
    room.page.handlers[0]({"type": "say", "text": LEFT})
    await finished(room, running)

    assert [without_seq(line) for line in sent(room, "transcript")] == [
        {"type": "transcript", "turn_id": "turn-2", "text": LEFT}
    ]
    assert last_user(room, 1) == user(LEFT)
    assert states(room)[2:] == ["listening", "thinking", "speaking", "listening"]


async def test_usage_sizes_the_lesson() -> None:
    usage = TurnUsage(prompt_tokens=150_000, completion_tokens=40)
    room = loop([reply_stream(FIRST, usage), WHY], [EndOfTurn(text=LEFT)])

    await finished(room)

    assert last_user(room, 1) == user(f"{LEFT}\n{LONG}")


async def test_drawn_reports_are_logged_not_fatal(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([FIRST, WHY], [EndOfTurn(text=LEFT)])

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**LISTENING)
    seq = sent(room, "direct.picture")[-1]["seq"]
    room.page.handlers[0]({"type": "direct.drawn", "seq": seq, "ok": False})
    room.page.handlers[0]({"type": "direct.drawn", "seq": seq + 100, "ok": True})
    room.page.handlers[0]({"type": "direct.drawn", "seq": "next", "ok": True})
    await finished(room, running)

    (drawn,) = [line for line in caplog.messages if line.startswith("direct.drawn ")]
    assert re.fullmatch(rf"direct\.drawn seq={seq} ok=false ms=\d+", drawn)
    rejected = [line for line in caplog.messages if line.startswith("client.")]
    assert rejected == ["client.message_rejected type=direct.drawn"] * 2
    assert len(room.reasoning.calls) == 2


async def test_a_turn_is_logged_by_name(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    stated = f"{SIX_CELLS}\n{SORTED}\n{SEVEN}"
    room = loop([stated, WHICH, STOPPED], [EndOfTurn(text="stop here")])

    await finished(room)

    logged = [line for line in caplog.messages if line.startswith("direct.")]
    assert [re.sub(r"ms=\d+", "ms=", line) for line in logged] == [
        "direct.call",
        "direct.first_text ms=",
        "direct.first_sound turn_id=turn-1 ms=",
        "direct.turn turn_id=turn-1 followup=no_question refusals=0 over=false",
        "direct.call",
        "direct.first_text ms=",
        "direct.turn turn_id=turn-1 followup=none refusals=0 over=false",
        "direct.call",
        "direct.first_text ms=",
        "direct.first_sound turn_id=turn-2 ms=",
        "direct.turn turn_id=turn-2 followup=none refusals=0 over=true",
    ]


async def test_a_cancelled_run_stops_the_reply() -> None:
    room = loop([FIRST], hold_before=2)

    running = asyncio.create_task(room.loop.run())
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert room.speaker.cancelled == [2]
    assert asyncio.all_tasks() == {asyncio.current_task()}


async def test_a_failed_speaker_stops_the_reply() -> None:
    gate = Hold()
    stalled = FakeStream([], finish_reason="stop", hold=gate, content=[FIRST])
    room = loop([stalled], fail_before=1)

    with pytest.raises(RuntimeError, match="synthesis failed"):
        await asyncio.wait_for(room.loop.run(), HANG_GUARD_S)

    assert room.speaker.spoken == [SORTED]
    assert (gate.is_set(), gate.dropped, stalled.cancels) == (False, 1, 1)
    assert sent(room, "direct.notice") == []
    assert asyncio.all_tasks() == {asyncio.current_task()}


async def test_a_stream_error_that_is_no_call_fault_ends_the_session() -> None:
    broken = GatedStream(f"{CELLS_ASKED}\n", RuntimeError("stream broke"))
    room = loop([broken, FIRST], timings=TWO_SOUND)

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(3.0)
    room.timeline.advance(3.0)
    with pytest.raises(RuntimeError, match="stream broke"):
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert texts(room, "caption") == [SORTED, WHICH]
    assert len(room.reasoning.calls) == 1
    assert sent(room, "direct.notice") == []
    assert asyncio.all_tasks() == {asyncio.current_task()}


async def test_a_speak_call_cancelled_from_outside_is_an_error() -> None:
    room = loop([FIRST])

    async def dropped(*_: object) -> None:
        raise asyncio.CancelledError

    room.speaker.speak = dropped
    with pytest.raises(RuntimeError, match="cancelled from outside"):
        await asyncio.wait_for(room.loop.run(), HANG_GUARD_S)

    assert asyncio.all_tasks() == {asyncio.current_task()}


async def test_closing_a_running_loop_ends_run_without_a_cancel() -> None:
    room = loop([FIRST], hold_before=2)

    running = asyncio.create_task(room.loop.run())
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    await room.loop.aclose()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert not running.cancelled()
    assert room.speaker.cancelled == [2]
    assert asyncio.all_tasks() == {asyncio.current_task()}


async def test_input_is_read_before_the_channel_opens() -> None:
    room = loop([FIRST, WHY], [EndOfTurn(text=LEFT)], closed=True)

    running = asyncio.create_task(room.loop.run())
    room.source.end()
    await asyncio.wait_for(room.source.drained.wait(), HANG_GUARD_S)
    parked = (sent(room), len(room.reasoning.calls))
    room.page.open()
    await asyncio.wait_for(running, HANG_GUARD_S)

    outline = {"type": "direct.outline", "seq": 1, "parts": [], "lead_ms": 0, "settle": False}
    cleared = {"type": "direct.picture", "seq": 2, "picture": None, "lead_ms": 0, "settle": True}
    assert parked == ([], 0)
    assert sent(room)[:3] == [outline, cleared, {**THINKING, "seq": 3}]
    assert texts(room, "transcript") == [LEFT]
    assert last_user(room, 1) == user(LEFT)


async def test_the_timed_speaker_refuses_a_second_utterance() -> None:
    speaker = TimedSpeaker(hold_before=1)
    calls: list[str] = []

    async def clauses() -> AsyncIterator[Chunk]:
        yield Chunk(1, SORTED)

    async def on_play(chunk: Chunk, lead_ms: int) -> None:
        calls.append("play")

    async def on_spoken(chunk: Chunk, lead_ms: int, audio_ms: int) -> None:
        calls.append("spoken")

    first = asyncio.create_task(speaker.speak(clauses(), on_play, on_spoken))
    await asyncio.wait_for(speaker.held.wait(), HANG_GUARD_S)
    first.cancel()
    with pytest.raises(RuntimeError, match="an utterance is already in flight"):
        await speaker.speak(clauses(), on_play, on_spoken)
    with pytest.raises(asyncio.CancelledError):
        await first
    await speaker.speak(clauses(), on_play, on_spoken)

    assert speaker.cancelled == [1]
    assert calls == ["play", "spoken"]


async def test_speaking_carries_its_clause_lead() -> None:
    room = loop([FIRST], timings=[(250, 0)])

    running = asyncio.create_task(room.loop.run())
    room.timeline.advance(await room.timeline.parked())
    await finished(room, running)

    speaking = {"type": "state", "state": "speaking", "interrupted": False, "lead_ms": 250}
    assert [without_seq(state) for state in sent(room, "state")] == [THINKING, speaking, LISTENING]


async def test_the_opening_first_sound_runs_from_its_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([FIRST], timings=[(250, 0)], hold_before=1)

    room.timeline.advance(1.0)
    running = asyncio.create_task(room.loop.run())
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    room.timeline.advance(2.5)
    room.speaker.release()
    room.timeline.advance(await room.timeline.parked())
    await finished(room, running)

    assert "direct.first_sound turn_id=turn-1 ms=1750" in caplog.messages


async def test_a_drawn_report_is_timed_from_its_push(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([FIRST], hold_before=1)

    running = asyncio.create_task(room.loop.run())
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    room.timeline.advance(1.0)
    room.speaker.release()
    await room.page.saw(**LISTENING)
    room.timeline.advance(1.75)
    seq = sent(room, "direct.picture")[-1]["seq"]
    room.page.handlers[0]({"type": "direct.drawn", "seq": seq, "ok": True})
    await finished(room, running)

    assert f"direct.drawn seq={seq} ok=true ms=750" in caplog.messages


async def sounding(
    replies: Sequence[str | FakeStream], events: Sequence[InputEvent] = ()
) -> tuple[Room, asyncio.Task[None]]:
    room = loop([FOUR, *replies], events, timings=TWO_SOUND, hold_before=3)
    running = asyncio.create_task(room.loop.run())
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    room.timeline.advance(2.0)
    return room, running


def marks(room: Room) -> list[object]:
    names: list[object] = []
    for entry in room.log:
        if isinstance(entry, str):
            names.append(entry)
        elif entry.get("settle"):
            names.append(f"{entry['type']} settled")
        elif entry.get("interrupted"):
            names.append(f"{entry['state']} interrupted")
    return names


async def test_barge_in_stops_the_reply_in_order(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room, running = await sounding([WHY], [SpeechStarted(), EndOfTurn(text=LEFT)])
    before = len(marks(room))

    room.source.release()
    await room.page.saw(**INTERRUPTED)
    order = marks(room)[before:]
    outline, picture = sent(room, "direct.outline")[-1], sent(room, "direct.picture")[-1]
    await finished(room, running)

    assert order[0] == "flush"
    assert order.index("flush") < order.index("stream cancelled")
    assert order.index("speak cancelled") < order.index("direct.outline settled")
    assert order[-3:] == [
        "direct.outline settled",
        "direct.picture settled",
        "listening interrupted",
    ]
    assert sorted(order[:3]) == ["flush", "speak cancelled", "stream cancelled"]
    assert (room.page.flushes, room.speaker.cancelled) == (1, [3])
    assert (len(outline["parts"]), outline["lead_ms"]) == (7, 0)
    assert (picture["picture"], picture["lead_ms"]) == (SIX_SHOWN, 0)
    assert logged(caplog, "direct.cut") == ["direct.cut by=learner"]
    assert texts(room, "transcript") == [LEFT]
    assert room.speaker.spoken[-2:] == WHY_SAID
    assert texts(room, "caption")[-2:] == WHY_SAID
    assert without_seq(sent(room, "state")[-1]) == LISTENING
    assert states(room) == [
        "thinking",
        "speaking",
        "listening",
        "thinking",
        "speaking",
        "listening",
    ]


async def test_a_cut_reply_is_recorded_as_heard() -> None:
    room, running = await sounding([WHY], [SpeechStarted(), EndOfTurn(text=LEFT)])

    room.source.release()
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)

    assert room.reasoning.messages[1] == [
        SYSTEM,
        user(SUBJECT),
        tutor(TWO_HEARD),
        user(f"{LEFT}\n{CUT_BY_LEARNER}"),
    ]
    assert len(room.reasoning.calls) == 2


async def test_pictures_after_the_cut_are_not_drawn() -> None:
    room, running = await sounding([WHY], [SpeechStarted(), EndOfTurn(text=LEFT)])

    room.source.release()
    await room.page.saw(**INTERRUPTED)
    settled = sent(room, "direct.picture")[-1]
    await finished(room, running)

    assert rows(room) == []
    assert without_seq(settled) == {
        "type": "direct.picture",
        "picture": SIX_SHOWN,
        "lead_ms": 0,
        "settle": True,
    }
    assert sent(room, "direct.picture")[-1] == settled


async def test_a_sent_picture_cut_before_its_clause_sounds() -> None:
    timings = [*TWO_SOUND, (900, 1000), (1900, 1000)]
    events = [SpeechStarted(), EndOfTurn(text=LEFT)]
    room = loop([FOUR, WHY], events, timings=timings, hold_before=3)

    running = asyncio.create_task(room.loop.run())
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    room.timeline.advance(2.0)
    room.speaker.release()
    await room.page.saw(type="direct.picture", lead_ms=900)
    drawn = sent(room, "direct.picture")[-1]
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    settled = sent(room, "direct.picture")[-1]
    await finished(room, running)

    assert drawn["picture"]["kind"] == "table"
    assert (settled["picture"], settled["settle"]) == (SIX_SHOWN, True)
    assert settled["seq"] > drawn["seq"]
    assert room.reasoning.messages[1][-2:] == [
        tutor(TWO_HEARD),
        user(f"{LEFT}\n{CUT_BY_LEARNER}"),
    ]


async def test_a_sent_picture_cut_before_anything_sounds() -> None:
    reply = "ARRAY: 2, 7\nWhich moves?"
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    room = loop([FIRST, reply, WHY], events, timings=[(0, 0), (0, 0), (900, 1000)])

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await room.page.saw(type="direct.picture", lead_ms=900)
    before = len(sent(room))
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    after = [without_seq(payload) for payload in sent(room)[before:]]
    await finished(room, running)

    outline, picture, state = after
    assert (outline["type"], outline["settle"], len(outline["parts"])) == (
        "direct.outline",
        True,
        7,
    )
    assert picture == {
        "type": "direct.picture",
        "picture": SIX_SHOWN,
        "lead_ms": 0,
        "settle": True,
    }
    assert state == INTERRUPTED
    assert room.reasoning.messages[2] == [
        SYSTEM,
        user(SUBJECT),
        tutor(FIRST),
        user(f"{LEFT}\n{RIGHT}"),
    ]
    assert room.page.flushes == 1


async def test_speech_during_a_followup_drops_its_note() -> None:
    bare = f"{SIX_CELLS}\n{ASKED}"
    held = GatedStream(Hold())
    room = loop([bare, held, WHY, SEVEN], [SpeechStarted(), EndOfTurn(text=LEFT)])

    running = asyncio.create_task(room.loop.run())
    await asyncio.wait_for(held.started.wait(), HANG_GUARD_S)
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    after = sent(room)[-2:]
    await finished(room, running)

    assert [payload["type"] for payload in after] == ["caption", "state"]
    assert last_user(room, 1) == user(NO_OUTLINE)
    assert room.reasoning.messages[2] == [SYSTEM, user(SUBJECT), tutor(bare), user(LEFT)]
    assert last_user(room, 3) == user(NO_OUTLINE)
    assert (held.cancels, len(room.reasoning.calls)) == (1, 4)

    hint = GatedStream(Hold())
    room = loop([FIRST, hint, WHY], [SpeechStarted(), EndOfTurn(text=LEFT)])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(HINT_AFTER_S)
    room.timeline.advance(HINT_AFTER_S)
    await asyncio.wait_for(hint.started.wait(), HANG_GUARD_S)
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)

    assert last_user(room, 1) == user(SILENT)
    assert room.reasoning.messages[2] == [SYSTEM, user(SUBJECT), tutor(FIRST), user(LEFT)]
    assert (hint.cancels, len(room.reasoning.calls)) == (1, 3)


async def test_answering_as_the_question_ends_is_an_answer() -> None:
    room = loop([FIRST, WHY], [SpeechStarted(), EndOfTurn(text=LEFT)], timings=TWO_SOUND)

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(3.0)
    room.timeline.advance(2.9)
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)

    assert room.reasoning.messages == [
        [SYSTEM, user(SUBJECT)],
        [SYSTEM, user(SUBJECT), tutor(FIRST), user(f"{LEFT}\n{CUT_BY_LEARNER}")],
    ]
    assert room.speaker.spoken == [SORTED, WHICH, *WHY_SAID]


async def test_a_cut_close_does_not_end_the_lesson() -> None:
    events = [EndOfTurn(text="stop here"), SpeechStarted(), EndOfTurn(text="wait, one more")]
    room = loop([FIRST, STOPPED, WHY], events, timings=[(0, 0), (0, 0), (0, 2000)])

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await room.timeline.holds(2.0)
    room.timeline.advance(1.0)
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)

    heard = "CLOSE: stopped\nYou have parts one and two."
    assert sent(room, "direct.notice") == []
    assert room.reasoning.messages[2][-2:] == [
        tutor(heard),
        user(f"wait, one more\n{CUT_BY_LEARNER}"),
    ]
    assert room.speaker.spoken[-2:] == WHY_SAID
    assert without_seq(sent(room, "state")[-1]) == LISTENING


async def test_speaking_during_thinking_cancels_the_call() -> None:
    gate = Hold()
    held = GatedStream(gate)
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    room = loop([FIRST, held, WHY], events)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await asyncio.wait_for(held.started.wait(), HANG_GUARD_S)
    before = len(sent(room))
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    after = sent(room)[before:]
    await finished(room, running)

    assert (held.cancels, gate.dropped) == (1, 1)
    assert [without_seq(payload) for payload in after] == [INTERRUPTED]
    assert room.reasoning.messages[2] == [
        SYSTEM,
        user(SUBJECT),
        tutor(FIRST),
        user(f"{LEFT}\n{RIGHT}"),
    ]
    assert [caption["turn_id"] for caption in sent(room, "caption")][-1] == "turn-3"


async def test_a_typed_line_interrupts_like_speech() -> None:
    room, running = await sounding([WHY])

    room.page.handlers[0]({"type": "say", "text": LEFT})
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)

    assert (room.page.flushes, room.speaker.cancelled) == (1, [3])
    assert room.reasoning.messages[1][-2:] == [
        tutor(TWO_HEARD),
        user(f"{LEFT}\n{CUT_BY_LEARNER}"),
    ]
    assert texts(room, "transcript") == [LEFT]
    assert room.speaker.spoken[-2:] == WHY_SAID


async def test_noise_is_not_an_answer(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([FIRST], [EndOfTurn(text=""), EndOfTurn(text="...")])

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert len(room.reasoning.calls) == 1
    assert sent(room, "transcript") == []
    assert states(room) == ["thinking", "speaking", "listening"]
    assert logged(caplog, "direct.noise") == ["direct.noise"] * 2


async def test_a_typed_line_is_never_noise() -> None:
    room = loop([FIRST, WHY])

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**LISTENING)
    room.page.handlers[0]({"type": "say", "text": "..."})
    await finished(room, running)

    assert texts(room, "transcript") == ["..."]
    assert last_user(room, 1) == user("...")


async def test_noise_that_cut_a_reply_asks_again() -> None:
    room, running = await sounding([WHY], [SpeechStarted(), EndOfTurn(text="")])

    room.source.release()
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)

    assert len(room.reasoning.calls) == 2
    assert room.reasoning.messages[1][-2:] == [
        tutor(TWO_HEARD),
        user(f"{CUT_BY_LEARNER}\n{NO_WORDS}"),
    ]
    assert sent(room, "transcript") == []
    assert sent(room, "caption")[-1]["turn_id"] == "turn-2"
    assert states(room)[-3:] == ["thinking", "speaking", "listening"]


async def test_noise_that_cancelled_a_call_repeats_the_request() -> None:
    held = GatedStream(Hold())
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text="...")]
    room = loop([FIRST, held, WHY], events)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await asyncio.wait_for(held.started.wait(), HANG_GUARD_S)
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)

    assert room.reasoning.messages[2] == room.reasoning.messages[1]
    assert sent(room, "caption")[-1]["turn_id"] == "turn-2"
    assert texts(room, "transcript") == [LEFT]


async def test_silence_gets_one_hint(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([FIRST, HINT], timings=TWO_SOUND)

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(3.0)
    room.timeline.advance(3.0)
    await room.timeline.parked()
    due = room.timeline.due()
    room.timeline.advance(23.0)
    await room.reasoning.made(2)
    await room.page.saw(2, **LISTENING)
    armed = hint_timers()
    room.timeline.advance(83.0)
    await finished(room, running)

    assert due == [pytest.approx(3.0 + HINT_AFTER_S)]
    assert room.reasoning.times == [0.0, 23.0]
    assert last_user(room, 1) == user(SILENT)
    assert room.reasoning.messages[1][-2] == tutor(FIRST)
    assert logged(caplog, "direct.hint") == ["direct.hint"]
    assert armed == []
    assert len(room.reasoning.calls) == 2
    assert sent(room, "caption")[-1]["turn_id"] == "turn-2"
    assert states(room) == ["thinking", "speaking", "listening"] * 2


async def test_speech_start_cancels_the_hint() -> None:
    answered = loop([FIRST, WHY], [SpeechStarted(), EndOfTurn(text=LEFT)])

    running = asyncio.create_task(answered.loop.run())
    await answered.timeline.holds(HINT_AFTER_S)
    answered.timeline.advance(15.0)
    answered.source.release()
    await answered.timeline.holds(15.0 + LISTENING_AFTER_S)
    answered.timeline.advance(25.0)
    await finished(answered, running)

    assert len(answered.reasoning.calls) == 2
    assert last_user(answered, 1) == user(LEFT)

    noisy = loop([FIRST, HINT], [SpeechStarted(), EndOfTurn(text="...")])

    running = asyncio.create_task(noisy.loop.run())
    await noisy.timeline.holds(HINT_AFTER_S)
    noisy.timeline.advance(15.0)
    noisy.source.release()
    await noisy.timeline.holds(15.0 + LISTENING_AFTER_S)
    noisy.timeline.advance(17.0)
    noisy.source.release()
    await noisy.timeline.holds(17.0 + HINT_AFTER_S)
    noisy.timeline.advance(36.9)
    early = (len(noisy.reasoning.calls), noisy.timeline.due())
    noisy.timeline.advance(37.0)
    await noisy.reasoning.made(2)
    await finished(noisy, running)

    assert early == (1, [pytest.approx(37.0)])
    assert noisy.reasoning.times == [0.0, 37.0]
    assert last_user(noisy, 1) == user(SILENT)


async def test_the_hint_timer_returns_after_an_answer() -> None:
    again = "Start from the smallest pair."
    room = loop([FIRST, HINT, WHY, again], [EndOfTurn(text=LEFT)])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(HINT_AFTER_S)
    room.timeline.advance(HINT_AFTER_S)
    await room.page.saw(type="caption", text=HINT)
    room.timeline.advance(50.0)
    room.source.release()
    await room.timeline.holds(50.0 + HINT_AFTER_S)
    room.timeline.advance(50.0 + HINT_AFTER_S)
    await room.reasoning.made(4)
    await finished(room, running)

    assert room.reasoning.times == [0.0, 20.0, 50.0, 70.0]
    assert [last_user(room, call) for call in (1, 2, 3)] == [
        user(SILENT),
        user(LEFT),
        user(SILENT),
    ]
    assert room.speaker.spoken[-1] == again


async def test_minutes_are_told_once(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    lines = [LEFT, RIGHT, "why that one"]
    events = [event for line in lines for event in (SpeechStarted(), EndOfTurn(text=line))]
    room = loop([FIRST, WHY, WHY, WHY], events, timings=[(250, 0), (250, 0)])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(0.25)
    room.timeline.advance(0.25)
    for heard, at in enumerate((0.25 + MINUTES_AFTER_S - 0.1, 0.25 + MINUTES_AFTER_S), 2):
        await room.timeline.holds(room.timeline.now + HINT_AFTER_S)
        room.source.release()
        await room.timeline.holds(room.timeline.now + LISTENING_AFTER_S)
        room.timeline.advance(at)
        room.source.release()
        await room.page.saw(heard, **LISTENING)
    await finished(room, running)

    assert [last_user(room, call) for call in (1, 2, 3)] == [
        user(LEFT),
        user(f"{RIGHT}\n{MINUTES}"),
        user(f"why that one\n{STALE}"),
    ]
    assert logged(caplog, "direct.minutes") == ["direct.minutes"]


def call_errors() -> list[Exception]:
    return [TimeoutError(), httpx2.ReadError("cut"), httpx2.RemoteProtocolError("cut")]


def failing(count: int) -> list[GatedStream]:
    return [GatedStream(call_errors()[at % 3]) for at in range(count)]


async def test_a_failed_call_is_tried_twice_at_once_then_paced(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([*failing(5), FIRST])

    running = asyncio.create_task(room.loop.run())
    for due in (2.0, 6.0, 14.0):
        await room.timeline.holds(due)
        room.timeline.advance(due)
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert room.reasoning.times == [0.0, 0.0, 0.0, 2.0, 6.0, 14.0]
    assert all(messages == [SYSTEM, user(SUBJECT)] for messages in room.reasoning.messages)
    assert logged(caplog, "direct.retry") == [
        "direct.retry attempt=1 pause_ms=0",
        "direct.retry attempt=2 pause_ms=0",
        "direct.retry attempt=3 pause_ms=2000",
        "direct.retry attempt=4 pause_ms=4000",
        "direct.retry attempt=5 pause_ms=8000",
    ]
    assert room.speaker.spoken == [SORTED, WHICH]
    assert states(room) == ["thinking", "speaking", "listening"]

    capped = loop([*failing(8), FIRST])

    running = asyncio.create_task(capped.loop.run())
    for due in (2.0, 6.0, 14.0, 30.0, 62.0, 62.0 + RETRY_CAP_S):
        await capped.timeline.holds(due)
        capped.timeline.advance(due)
    await capped.page.saw(**LISTENING)
    await finished(capped, running)

    assert capped.reasoning.times == [0.0, 0.0, 0.0, 2.0, 6.0, 14.0, 30.0, 62.0, 122.0]


async def test_a_good_call_starts_the_attempts_again() -> None:
    bare = f"{SIX_CELLS}\n{ASKED}"
    room = loop([*failing(3), bare, *failing(3), SEVEN])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(2.0)
    room.timeline.advance(2.0)
    await room.timeline.holds(4.0)
    room.timeline.advance(4.0)
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert room.reasoning.times == [0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 4.0]
    assert [last_user(room, call) for call in (4, 5, 6, 7)] == [user(NO_OUTLINE)] * 4
    assert len(sent(room, "direct.outline")[-1]["parts"]) == 7


async def test_the_notice_goes_up_and_comes_down() -> None:
    once = loop([*failing(1), FIRST])
    send = once.page.send_json
    made_before: list[int] = []

    async def counting(payload: dict[str, object]) -> None:
        if payload.get("kind") == "waiting":
            made_before.append(len(once.reasoning.calls))
        await send(payload)

    once.page.send_json = counting
    running = asyncio.create_task(once.loop.run())
    await once.page.saw(**LISTENING)
    await finished(once, running)

    assert [without_seq(notice) for notice in sent(once, "direct.notice")] == [WAITING, CAME]
    assert made_before == [1]

    failed = loop([*failing(2), FIRST])

    running = asyncio.create_task(failed.loop.run())
    await failed.page.saw(**LISTENING)
    await finished(failed, running)

    notices = [without_seq(notice) for notice in sent(failed, "direct.notice")]
    assert notices == [WAITING, CAME]
    kinds = [payload["type"] for payload in sent(failed)]
    assert [kind for kind in kinds if kind in ("direct.notice", "caption")] == [
        "direct.notice",
        "direct.notice",
        "caption",
        "caption",
    ]

    gate = Hold()
    slow = loop([GatedStream(gate, FIRST)])

    running = asyncio.create_task(slow.loop.run())
    await slow.timeline.parked()
    early = (slow.timeline.due(), sent(slow, "direct.notice"))
    slow.timeline.advance(NOTICE_AFTER_S)
    await slow.page.saw(**WAITING)
    gate.set()
    await slow.page.saw(**LISTENING)
    await finished(slow, running)

    assert early == ([pytest.approx(NOTICE_AFTER_S)], [])
    assert [without_seq(notice) for notice in sent(slow, "direct.notice")] == [WAITING, CAME]
    assert len(slow.reasoning.calls) == 1


async def test_no_text_for_thirty_seconds_is_a_failure() -> None:
    thought = TurnChunk(kind="reasoning", text="weighing the first question")
    more, never = Hold(), Hold()
    quiet = GatedStream(thought, more, thought, never)
    room = loop([quiet, FIRST])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(NOTICE_AFTER_S)
    room.timeline.advance(NOTICE_AFTER_S)
    await room.timeline.parked()
    due = room.timeline.due()
    room.timeline.advance(20.0)
    more.set()
    await asyncio.wait_for(never.reached.wait(), HANG_GUARD_S)
    room.timeline.advance(FIRST_TEXT_TIMEOUT_S)
    await room.reasoning.made(2)
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert due == [pytest.approx(FIRST_TEXT_TIMEOUT_S)]
    assert (quiet.cancels, never.dropped) == (1, 1)
    assert room.reasoning.times == [0.0, 30.0]
    assert room.reasoning.messages[1] == room.reasoning.messages[0]
    assert [without_seq(notice) for notice in sent(room, "direct.notice")] == [WAITING, CAME]


async def test_a_stall_after_a_clause_is_a_fault(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    thought = TurnChunk(kind="reasoning", text="weighing the next line")
    first, more, never = Hold(), Hold(), Hold()
    stalled = GatedStream(first, f"{SIX_CELLS}\n{SORTED} Which", more, thought, never)
    room = loop([stalled, FIRST], timings=[(0, 2000)])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(NOTICE_AFTER_S)
    room.timeline.advance(5.0)
    first.set()
    await asyncio.wait_for(more.reached.wait(), HANG_GUARD_S)
    room.timeline.advance(NOTICE_AFTER_S)
    await room.timeline.parked()
    due = room.timeline.due()
    more.set()
    await asyncio.wait_for(never.reached.wait(), HANG_GUARD_S)
    room.timeline.advance(35.0)
    await room.reasoning.made(2)
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert due == [pytest.approx(5.0 + FIRST_TEXT_TIMEOUT_S)]
    assert stalled.cancels == 1
    assert room.speaker.spoken[0] == SORTED
    assert texts(room, "caption")[0] == SORTED
    assert room.reasoning.times == [0.0, 35.0]
    heard = tutor(f"{SIX_CELLS}\n{SORTED}")
    assert room.reasoning.messages[1] == [SYSTEM, user(SUBJECT), heard, user(CUT_BY_FAULT)]
    assert logged(caplog, "direct.cut") == ["direct.cut by=fault"]
    assert [caption["turn_id"] for caption in sent(room, "caption")] == ["turn-1"] + ["turn-2"] * 2
    assert states(room) == ["thinking", "speaking", "thinking", "speaking", "listening"]


async def test_a_read_timeout_is_a_failure() -> None:
    room = loop([GatedStream(httpx2.ReadTimeout("slow")), FIRST])

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert not issubclass(httpx2.ReadTimeout, CALL_ERRORS)
    assert room.reasoning.messages == [[SYSTEM, user(SUBJECT)]] * 2
    assert room.speaker.spoken == [SORTED, WHICH]


async def test_an_empty_reply_is_a_failure() -> None:
    room = loop(["", " \n", FIRST])

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert room.reasoning.messages == [[SYSTEM, user(SUBJECT)]] * 3
    assert [without_seq(notice) for notice in sent(room, "direct.notice")] == [WAITING, CAME]


async def faulted(broken: GatedStream) -> Room:
    room = loop([broken, FIRST], timings=TWO_SOUND)

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(3.0)
    early = (len(room.reasoning.calls), texts(room, "caption"))
    room.timeline.advance(3.0)
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert early == (1, [SORTED, WHICH])
    assert room.reasoning.times == [0.0, 3.0]
    heard = tutor(CELLS_ASKED)
    assert room.reasoning.messages[1] == [SYSTEM, user(SUBJECT), heard, user(CUT_BY_FAULT)]
    assert all(messages[-1]["role"] == "user" for messages in room.reasoning.messages)
    assert room.speaker.spoken == [SORTED, WHICH, SORTED, WHICH]
    assert room.speaker.cancelled == []
    assert [payload["settle"] for payload in sent(room, "direct.picture")] == [True, False, False]
    assert cells(room) == [None, SIX_SHOWN["cells"], SIX_SHOWN["cells"]]
    assert [len(payload["parts"]) for payload in sent(room, "direct.outline")] == [0, 7]
    return room


async def test_a_fault_mid_reply_keeps_what_was_spoken() -> None:
    room = await faulted(GatedStream(f"{CELLS_ASKED}\n{TABLE}\n", httpx2.ReadError("cut")))

    assert rows(room) == []
    assert room.page.flushes == 0


async def test_a_reply_cut_by_its_cap_is_a_fault() -> None:
    capped = reply_stream(f"{CELLS_ASKED} And then the\n{SEVEN}")
    capped.ran_out = True

    await faulted(capped)

    assert capped.cancels == 0


async def test_a_fault_before_the_first_clause_sounds() -> None:
    broken = GatedStream(f"{SIX_CELLS}\n{SORTED}\n", httpx2.RemoteProtocolError("cut"))
    room = loop([broken, FIRST], timings=[(900, 1000)])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(1.9)
    early = len(room.reasoning.calls)
    room.timeline.advance(1.9)
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert early == 1
    assert room.reasoning.times == [0.0, 1.9]
    heard = tutor(f"{SIX_CELLS}\n{SORTED}")
    assert room.reasoning.messages[1] == [SYSTEM, user(SUBJECT), heard, user(CUT_BY_FAULT)]
    assert room.speaker.spoken == [SORTED, SORTED, WHICH]

    silent = loop([GatedStream(httpx2.RemoteProtocolError("cut")), FIRST])

    running = asyncio.create_task(silent.loop.run())
    await silent.page.saw(**LISTENING)
    await finished(silent, running)

    assert silent.reasoning.messages == [[SYSTEM, user(SUBJECT)]] * 2
    assert [caption["turn_id"] for caption in sent(silent, "caption")] == ["turn-1"] * 2


async def test_a_line_during_a_pause_restarts_at_once(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([*failing(6), FIRST])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(2.0)
    room.timeline.advance(2.0)
    await room.timeline.holds(6.0)
    room.timeline.advance(3.0)
    room.page.handlers[0]({"type": "say", "text": LEFT})
    await room.timeline.holds(3.0 + HINT_AFTER_S)
    await finished(room, running)

    assert room.reasoning.times == [0.0, 0.0, 0.0, 2.0, 3.0, 3.0, 3.0]
    assert last_user(room, 4) == user(f"{SUBJECT}\n{LEFT}")
    assert logged(caplog, "direct.retry") == [
        "direct.retry attempt=1 pause_ms=0",
        "direct.retry attempt=2 pause_ms=0",
        "direct.retry attempt=3 pause_ms=2000",
        "direct.retry attempt=1 pause_ms=0",
        "direct.retry attempt=2 pause_ms=0",
    ]
    assert room.page.flushes == 0


async def test_a_line_during_a_pause_withdraws_a_followup_never_heard() -> None:
    bare = f"{SIX_CELLS}\n{ASKED}"
    room = loop([bare, *failing(3), WHY, SEVEN])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(2.0)
    room.timeline.advance(1.0)
    room.page.handlers[0]({"type": "say", "text": LEFT})
    await room.reasoning.made(6)
    await finished(room, running)

    assert [last_user(room, call) for call in (1, 2, 3)] == [user(NO_OUTLINE)] * 3
    assert room.reasoning.messages[4] == [SYSTEM, user(SUBJECT), tutor(bare), user(LEFT)]
    assert last_user(room, 5) == user(NO_OUTLINE)
    assert room.reasoning.times == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]


async def test_noise_during_a_pause_changes_nothing(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([*failing(3), FIRST], [EndOfTurn(text="..."), PartialTranscript(text="the le")])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(2.0)
    room.timeline.advance(1.0)
    room.source.release()
    await room.source.took(1)
    room.source.release()
    await room.source.took(2)
    paused = (logged(caplog, "direct.noise"), len(room.reasoning.calls), room.timeline.due())
    room.timeline.advance(2.0)
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert paused == (["direct.noise"], 3, [pytest.approx(2.0)])
    assert room.reasoning.times == [0.0, 0.0, 0.0, 2.0]
    assert room.reasoning.messages[3] == [SYSTEM, user(SUBJECT)]
    assert logged(caplog, "direct.noise") == ["direct.noise"]


async def test_a_failed_call_is_not_made_again_after_the_source_ends() -> None:
    at_once = loop(failing(1))
    await finished(at_once)

    paused = loop(failing(3))
    running = asyncio.create_task(paused.loop.run())
    await paused.timeline.holds(2.0)
    await finished(paused, running)

    due = loop(failing(3))
    running = asyncio.create_task(due.loop.run())
    await due.timeline.holds(2.0)
    due.timeline.advance(2.0)
    await finished(due, running)

    assert [len(room.reasoning.calls) for room in (at_once, paused, due)] == [1, 3, 3]
    assert paused.timeline.due() == []
    assert asyncio.all_tasks() == {asyncio.current_task()}


async def test_a_hint_due_as_the_source_ends_is_not_called() -> None:
    room = loop([FIRST])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(HINT_AFTER_S)
    room.timeline.advance(HINT_AFTER_S)
    await finished(room, running)

    assert len(room.reasoning.calls) == 1
    assert states(room) == ["thinking", "speaking", "listening"]


async def test_closing_with_a_timer_parked_leaves_no_task() -> None:
    listening = loop([FIRST])
    running = asyncio.create_task(listening.loop.run())
    await listening.timeline.holds(HINT_AFTER_S)
    await listening.loop.aclose()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert without_seq(sent(listening, "state")[-1]) == LISTENING
    assert asyncio.all_tasks() == {asyncio.current_task()}

    paused = loop(failing(3))
    running = asyncio.create_task(paused.loop.run())
    await paused.timeline.holds(2.0)
    await paused.loop.aclose()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert asyncio.all_tasks() == {asyncio.current_task()}

    cancelled = loop(failing(3))
    running = asyncio.create_task(cancelled.loop.run())
    await cancelled.timeline.holds(2.0)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert asyncio.all_tasks() == {asyncio.current_task()}

    typing = loop([FIRST])
    running = asyncio.create_task(typing.loop.run())
    await typing.timeline.holds(HINT_AFTER_S)
    typing.page.handlers[0](TYPING)
    await typing.timeline.holds()
    await typing.loop.aclose()
    await asyncio.wait_for(running, HANG_GUARD_S)
    typing.page.handlers[0](IDLE)

    assert asyncio.all_tasks() == {asyncio.current_task()}

    sounding = loop([FIRST], [SpeechStarted()])
    running = asyncio.create_task(sounding.loop.run())
    await sounding.timeline.holds(HINT_AFTER_S)
    sounding.source.release()
    await sounding.timeline.holds(LISTENING_AFTER_S)
    await sounding.loop.aclose()
    await asyncio.wait_for(running, HANG_GUARD_S)

    assert asyncio.all_tasks() == {asyncio.current_task()}


async def test_speech_while_a_failed_reply_plays_out_is_the_learners_cut() -> None:
    broken = GatedStream(f"{CELLS_ASKED}\n", httpx2.ReadError("cut"))
    events = [SpeechStarted(), EndOfTurn(text=LEFT)]
    room = loop([broken, FIRST], events, timings=TWO_SOUND)

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(3.0)
    room.timeline.advance(2.0)
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)

    assert room.reasoning.messages[1] == [
        SYSTEM,
        user(SUBJECT),
        tutor(CELLS_ASKED),
        user(f"{LEFT}\n{CUT_BY_LEARNER}"),
    ]
    assert (room.page.flushes, room.reasoning.times) == (1, [0.0, 2.0])
    assert sent(room, "direct.notice") == []


async def test_speech_as_a_line_is_taken_holds_the_call() -> None:
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    room = loop([FIRST, WHY, WHY], events)

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**LISTENING)
    room.source.release(2)
    await room.page.saw(type="transcript", text=LEFT)
    held = (len(room.reasoning.calls), states(room), room.page.flushes)
    room.source.release()
    await room.page.saw(2, **LISTENING)
    await finished(room, running)

    assert held == (1, ["thinking", "speaking", "listening"], 0)
    assert len(room.reasoning.calls) == 2
    assert last_user(room, 1) == user(f"{LEFT}\n{RIGHT}")
    assert room.speaker.spoken[-2:] == WHY_SAID
    assert states(room)[3:] == ["thinking", "speaking", "listening"]
    assert without_seq(sent(room, "state")[-1]) == LISTENING
    assert room.page.flushes == 0


async def test_noise_after_a_held_call_makes_it() -> None:
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text="...")]
    room = loop([FIRST, WHY, HINT], events)

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**LISTENING)
    room.source.release(2)
    await room.page.saw(type="transcript", text=LEFT)
    held = len(room.reasoning.calls)
    room.timeline.advance(4.0)
    room.source.release()
    await room.page.saw(2, **LISTENING)
    await finished(room, running)

    assert held == 1
    assert room.reasoning.times == [0.0, 4.0]
    assert room.reasoning.messages[1] == [SYSTEM, user(SUBJECT), tutor(FIRST), user(LEFT)]
    assert texts(room, "transcript") == [LEFT]


async def paused_under_speech(line: str) -> tuple[Room, int]:
    events = [SpeechStarted(), PartialTranscript(text="the le"), EndOfTurn(text=line)]
    room = loop([*failing(3), FIRST, WHY], events)

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(2.0)
    room.timeline.advance(1.0)
    room.source.release()
    await room.source.took(1)
    room.timeline.advance(2.5)
    room.source.release()
    await room.source.took(2)
    held = len(room.reasoning.calls)
    room.timeline.advance(3.0)
    room.source.release()
    await room.page.saw(**LISTENING)
    await finished(room, running)
    return room, held


async def test_speech_during_a_pause_holds_the_retry(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    at_once = ["direct.retry attempt=1 pause_ms=0", "direct.retry attempt=2 pause_ms=0"]

    answered, held = await paused_under_speech(LEFT)

    assert held == 3
    assert answered.reasoning.times == [0.0, 0.0, 0.0, 3.0]
    assert last_user(answered, 3) == user(f"{SUBJECT}\n{LEFT}")
    assert logged(caplog, "direct.retry") == at_once

    caplog.clear()
    noisy, held = await paused_under_speech("...")

    assert held == 3
    assert noisy.reasoning.times == [0.0, 0.0, 0.0, 3.0]
    assert noisy.reasoning.messages[3] == [SYSTEM, user(SUBJECT)]
    assert logged(caplog, "direct.retry") == [*at_once, "direct.retry attempt=3 pause_ms=2000"]
    assert logged(caplog, "direct.noise") == ["direct.noise"]
    assert sent(noisy, "transcript") == []


async def test_a_typed_line_takes_the_floor_back() -> None:
    room = loop([FIRST, WHY], [SpeechStarted()])

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**LISTENING)
    room.source.release()
    await room.source.took(1)
    room.page.handlers[0]({"type": "say", "text": LEFT})
    await room.reasoning.made(2)
    await room.page.saw(2, **LISTENING)
    await finished(room, running)

    assert last_user(room, 1) == user(LEFT)
    assert (len(room.reasoning.calls), room.page.flushes) == (2, 0)


async def test_a_typed_line_behind_a_due_retry_is_answered_first(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([*failing(3), FIRST, WHY])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(2.0)
    room.timeline.advance(2.0)
    await room.timeline.woke(1)
    queued = (pause_timers(), len(room.reasoning.calls))
    room.page.handlers[0]({"type": "say", "text": LEFT})
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert queued == ([], 3)
    assert len(room.reasoning.calls) == 4
    assert last_user(room, 3) == user(f"{SUBJECT}\n{LEFT}")
    assert logged(caplog, "direct.retry") == [
        "direct.retry attempt=1 pause_ms=0",
        "direct.retry attempt=2 pause_ms=0",
    ]
    assert room.page.flushes == 0


async def test_a_line_ending_as_a_pause_ends_is_answered_first(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([*failing(3), FIRST, WHY], [SpeechStarted(), EndOfTurn(text=LEFT)])
    events = room.source.events
    pausing: list[int] = []

    async def watched() -> AsyncIterator[InputEvent]:
        async for event in events():
            pausing.append(len(pause_timers()))
            yield event

    room.source.events = watched
    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(2.0)
    room.timeline.advance(1.0)
    room.source.release()
    await room.source.took(1)
    room.timeline.advance(2.0)
    room.source.release()
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert pausing == [1, 0]
    assert room.reasoning.times == [0.0, 0.0, 0.0, 2.0]
    assert last_user(room, 3) == user(f"{SUBJECT}\n{LEFT}")
    assert logged(caplog, "direct.retry") == [
        "direct.retry attempt=1 pause_ms=0",
        "direct.retry attempt=2 pause_ms=0",
    ]


async def test_noise_under_a_held_floor_arms_no_hint(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    partial = PartialTranscript(text="the le")
    events = [EndOfTurn(text="..."), SpeechStarted(), partial, EndOfTurn(text=LEFT)]
    room = loop([FIRST, WHY, WHY], events)

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(HINT_AFTER_S)
    room.source.release(2)
    await room.source.took(2)
    room.source.release()
    await room.source.took(3)
    parked = room.timeline.due()
    room.timeline.advance(HINT_AFTER_S + 5.0)
    room.source.release()
    await room.page.saw(2, **LISTENING)
    await finished(room, running)

    assert parked == [pytest.approx(LISTENING_AFTER_S)]
    assert logged(caplog, "direct.noise") == ["direct.noise"]
    assert logged(caplog, "direct.hint") == []
    assert room.reasoning.times == [0.0, HINT_AFTER_S + 5.0]
    assert last_user(room, 1) == user(LEFT)


async def test_the_source_ending_gives_the_floor_back() -> None:
    room = loop([FIRST, WHY], [EndOfTurn(text=LEFT), SpeechStarted()])

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**LISTENING)
    room.source.release(2)
    await room.page.saw(type="transcript", text=LEFT)
    held = len(room.reasoning.calls)
    room.timeline.advance(4.0)
    await finished(room, running)

    assert held == 1
    assert room.reasoning.times == [0.0, 4.0]
    assert last_user(room, 1) == user(LEFT)
    assert room.speaker.spoken[-2:] == WHY_SAID


async def test_a_failed_call_logs_its_kind(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    refused = "the key was refused"
    capped = reply_stream(f"{CELLS_ASKED} And then the\n{SEVEN}")
    capped.ran_out = True
    for broken in (GatedStream(httpx2.ReadError(refused)), "", capped):
        room = loop([broken, FIRST])
        running = asyncio.create_task(room.loop.run())
        await room.page.saw(**LISTENING)
        await finished(room, running)

    stalled = loop([GatedStream(Hold()), FIRST])
    running = asyncio.create_task(stalled.loop.run())
    await stalled.timeline.holds(NOTICE_AFTER_S)
    stalled.timeline.advance(NOTICE_AFTER_S)
    await stalled.timeline.holds(FIRST_TEXT_TIMEOUT_S)
    stalled.timeline.advance(FIRST_TEXT_TIMEOUT_S)
    await stalled.page.saw(**LISTENING)
    await finished(stalled, running)

    broken = GatedStream(f"{CELLS_ASKED}\n", httpx2.ReadError(refused))
    cut = loop([broken, FIRST], [SpeechStarted(), EndOfTurn(text=LEFT)], timings=TWO_SOUND)
    running = asyncio.create_task(cut.loop.run())
    await cut.timeline.holds(3.0)
    cut.timeline.advance(2.0)
    cut.source.release()
    await cut.page.saw(**INTERRUPTED)
    await finished(cut, running)

    faults = [record for record in caplog.records if record.message.split()[0] == "direct.fault"]
    assert [record.message for record in faults] == [
        "direct.fault kind=raised error=ReadError",
        "direct.fault kind=empty error=none",
        "direct.fault kind=capped error=none",
        "direct.fault kind=stalled error=none",
    ]
    assert {record.levelno for record in faults} == {logging.WARNING}
    told = (refused, SUBJECT, SORTED, WHICH, "And then the", LEFT)
    assert [line for line in caplog.messages if any(text in line for text in told)] == []


async def test_first_sound_is_logged_for_a_sound_that_was_heard(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text="...")]
    room = loop([FIRST, "Which moves?", WHY], events, timings=[(0, 0), (0, 0), (900, 1000)])

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**LISTENING)
    room.timeline.advance(1.0)
    room.source.release()
    await room.page.saw(type="caption", lead_ms=900)
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    cut = logged(caplog, "direct.first_sound")
    room.timeline.advance(5.0)
    room.source.release()
    await room.page.saw(2, **LISTENING)
    await finished(room, running)

    assert cut == ["direct.first_sound turn_id=turn-1 ms=0"]
    assert logged(caplog, "direct.first_sound") == [
        "direct.first_sound turn_id=turn-1 ms=0",
        "direct.first_sound turn_id=turn-2 ms=4000",
    ]
    assert [caption["turn_id"] for caption in sent(room, "caption")][-3:] == ["turn-2"] * 3


async def test_a_failed_watch_ends_the_session() -> None:
    gate = Hold()
    held = GatedStream(gate, FIRST)
    room = loop([held])
    send = room.page.send_json

    async def refusing(payload: dict[str, object]) -> None:
        if payload.get("kind") == "waiting":
            raise RuntimeError("the channel closed")
        await send(payload)

    room.page.send_json = refusing
    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(NOTICE_AFTER_S)
    room.timeline.advance(NOTICE_AFTER_S)
    with pytest.raises(RuntimeError, match="the channel closed"):
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert (gate.is_set(), gate.dropped, held.cancels) == (False, 1, 1)
    assert asyncio.all_tasks() == {asyncio.current_task()}


async def test_a_line_after_the_close_does_nothing() -> None:
    room = loop([FIRST], hold_before=2)

    running = asyncio.create_task(room.loop.run())
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    await room.loop.aclose()
    await asyncio.wait_for(running, HANG_GUARD_S)
    before = (room.page.flushes, room.speaker.cancelled)
    room.page.handlers[0]({"type": "say", "text": LEFT})

    assert before == (0, [2])
    assert room.page.flushes == 0
    assert asyncio.all_tasks() == {asyncio.current_task()}


async def test_a_typed_line_as_a_call_starts_cuts_it_at_once() -> None:
    cut = reply_stream(HINT)
    room = loop([FIRST, cut, WHY])

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**LISTENING)
    room.timeline.advance(5.0)
    room.page.handlers[0]({"type": "say", "text": LEFT})
    await room.reasoning.made(2)
    room.page.handlers[0]({"type": "say", "text": RIGHT})
    await room.timeline.holds(5.0 + HINT_AFTER_S)
    await finished(room, running)

    assert room.reasoning.times == [0.0, 5.0, 5.0]
    assert [without_seq(state) for state in sent(room, "state")][3:6] == [
        THINKING,
        INTERRUPTED,
        THINKING,
    ]
    assert sent(room, "direct.notice") == []
    assert last_user(room, 2) == user(f"{LEFT}\n{RIGHT}")
    assert (room.page.flushes, cut.started.is_set(), cut.cancels) == (1, False, 1)


async def test_speech_as_a_hint_call_starts_cuts_it_at_once() -> None:
    hint = reply_stream(HINT)
    room = loop([FIRST, hint, WHY], [SpeechStarted(), EndOfTurn(text=LEFT)])
    start = room.reasoning.start_turn

    def spoken_over(prompt: Conversation, **kwargs: object) -> FakeStream:
        stream = start(prompt, **kwargs)
        if stream is hint:
            room.source.release()
        return stream

    room.reasoning.start_turn = spoken_over
    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(HINT_AFTER_S)
    room.timeline.advance(HINT_AFTER_S)
    await room.page.saw(**INTERRUPTED)
    room.timeline.advance(23.0)
    room.source.release()
    await room.page.saw(2, **LISTENING)
    await finished(room, running)

    assert room.reasoning.times == [0.0, HINT_AFTER_S, 23.0]
    assert last_user(room, 1) == user(SILENT)
    assert room.reasoning.messages[2] == [SYSTEM, user(SUBJECT), tutor(FIRST), user(LEFT)]
    assert sent(room, "direct.notice") == []
    assert (room.page.flushes, hint.started.is_set(), hint.cancels) == (1, False, 1)


async def test_words_after_a_held_followup_withdraw_it(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    events = [SpeechStarted(), PartialTranscript(text="the le"), EndOfTurn(text=LEFT)]
    room = loop([TWO_HEARD, *failing(3), EACH, WHY], events)

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(2.0)
    room.timeline.advance(1.0)
    room.source.release()
    await room.source.took(1)
    room.timeline.advance(2.5)
    await room.timeline.woke(1)
    room.source.release()
    await room.source.took(2)
    held = len(room.reasoning.calls)
    room.timeline.advance(3.0)
    room.source.release()
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert held == 4
    assert room.reasoning.times == [0.0, 0.0, 0.0, 0.0, 3.0, 3.0]
    assert [last_user(room, call) for call in (1, 2, 3)] == [user(NO_QUESTION)] * 3
    assert room.reasoning.messages[4] == [SYSTEM, user(SUBJECT), tutor(TWO_HEARD), user(LEFT)]
    assert last_user(room, 5) == user(NO_QUESTION)
    assert logged(caplog, "direct.retry") == [
        "direct.retry attempt=1 pause_ms=0",
        "direct.retry attempt=2 pause_ms=0",
    ]


AB = "GRAPH: A-B"
TWO_NODES = "Two nodes."
FIRST_NODE = "Which node comes first?"
DRAWN = f"{AB}\n{FIRST_NODE}"
CLEARED = {"type": "direct.picture", "picture": None, "lead_ms": 0, "settle": False}
XY = "STACK: X, Y"
ON_TOP = "Which item is on top?"
TWICE = f"{AB}\n{TWO_NODES}\n{XY}\nA stack sits below.\nGRAPH: A-C\nTwo more.\n{XY}\n{ON_TOP}"
THREE_DRAWN = [("direct-1", 1, 1, False), ("direct-1", 2, 2, False), ("direct-2", 3, 1, False)]


def staged(room: Room) -> list[tuple[object, ...]]:
    return [
        (scene["scene_id"], scene["version"], scene["play"], scene["settle"])
        for scene in sent(room, "direct.scene")
    ]


def stage(room: Room) -> list[dict[str, object]]:
    return [
        payload for payload in sent(room) if payload["type"] in ("direct.scene", "direct.picture")
    ]


def before_caption(room: Room, text: str) -> dict[str, object]:
    kinds = [(payload["type"], payload.get("text")) for payload in sent(room)]
    return without_seq(sent(room)[kinds.index(("caption", text)) - 1])


def not_drawn(*lines: str) -> str:
    return "\n".join(f"[room: {NOT_DRAWN.format(line=line, reason='fault')}]" for line in lines)


def second_with_a_row(scene: StageScene) -> bool:
    return scene.scene_id == "direct-2" and scene.row is not None


async def test_a_scene_line_rides_its_clause() -> None:
    timings = [(0, 0), (0, 0), (640, 900)]
    replies = [FIRST, f"{AB}\n{TWO_NODES}", WHICH]
    room = loop(replies, [EndOfTurn(text=LEFT)], timings=timings, hold_before=3)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    early = stage(room)
    room.speaker.release()
    room.timeline.advance(await room.timeline.parked())
    await finished(room, running)

    assert [payload["type"] for payload in early] == ["direct.picture", "direct.picture"]
    assert before_caption(room, TWO_NODES) == {
        "type": "direct.scene",
        "scene_id": "direct-1",
        "version": 1,
        "data": room.compiler.data.model_dump(mode="json"),
        "play": 1,
        "lead_ms": 640,
        "settle": False,
    }
    assert staged(room) == [("direct-1", 1, 1, False)]
    assert stage(room)[2:] == sent(room, "direct.scene")


async def test_a_change_plays_its_step() -> None:
    lines = [EndOfTurn(text=LEFT), EndOfTurn(text="A")]
    room = loop([FIRST, DRAWN, "VISIT: A\nWhat is next to A?"], lines)

    await finished(room)

    assert staged(room) == [("direct-1", 1, 1, False), ("direct-1", 2, 2, False)]
    drawn, visited = room.compiler.scenes
    assert (drawn.steps, [change.item for change in visited.steps]) == ([], ["A"])


async def test_a_trailing_scene_line_waits_for_the_last_clause() -> None:
    timings = [(0, 0), (0, 0), (640, 2000)]
    room = loop([FIRST, f"{DRAWN}\nVISIT: A"], [EndOfTurn(text=LEFT)], timings=timings)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    due = await room.timeline.parked()
    early = staged(room)
    room.timeline.advance(due)
    await finished(room, running)

    assert due == pytest.approx((640 + 2000) / 1000)
    assert early == [("direct-1", 1, 1, False)]
    assert staged(room) == [*early, ("direct-1", 2, 2, False)]
    last = sent(room, "direct.scene")[-1]
    assert last["lead_ms"] == 0
    assert last["seq"] > sent(room, "caption")[-1]["seq"]


async def test_a_fold_sends_the_shorter_scene_first() -> None:
    counts = ("one", "two", "three", "four")
    visits = "\n".join(f"VISIT: {node}\nThat makes {n}." for node, n in zip("ABCD", counts))
    reply = f"GRAPH: A-B, B-C, C-D, D-E\nFive nodes.\n{visits}\nVISIT: E\nWhich node is left?"
    room = loop([FIRST, reply], [EndOfTurn(text=LEFT)])

    await finished(room)

    scenes = sent(room, "direct.scene")
    assert [(scene["version"], scene["play"]) for scene in scenes] == [
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
        (5, 5),
        (6, None),
        (7, 2),
    ]
    assert {scene["scene_id"] for scene in scenes} == {"direct-1"}
    short, full = scenes[-2:]
    assert full["seq"] == short["seq"] + 1
    assert before_caption(room, "Which node is left?") == without_seq(full)
    compiled = sorted((len(scene.visited), len(scene.steps)) for scene in room.compiler.scenes)
    assert compiled == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (4, 0), (4, 1)]


async def test_a_cut_settles_the_scene_as_heard() -> None:
    reply = f"{AB}\n{TWO_NODES}\nVISIT: A\nWe start at A."
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    timings = [(0, 0), (0, 0), (0, 1000), (1000, 2000)]
    room = loop([FIRST, reply, WHY], events, timings=timings, hold_before=4)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    order = marks(room)[-3:]
    unvisited = [scene.steps for scene in room.compiler.scenes].count([])
    await finished(room, running)

    drawn, settled = sent(room, "direct.scene")
    assert (drawn["version"], drawn["play"], drawn["settle"]) == (1, 1, False)
    assert without_seq(settled) == {
        "type": "direct.scene",
        "scene_id": "direct-1",
        "version": 2,
        "data": room.compiler.data.model_dump(mode="json"),
        "play": None,
        "lead_ms": 0,
        "settle": True,
    }
    assert unvisited == 2
    assert order == ["direct.outline settled", "direct.scene settled", "listening interrupted"]
    assert room.reasoning.messages[2][-2:] == [
        tutor(f"{AB}\n{TWO_NODES}"),
        user(f"{RIGHT}\n{CUT_BY_LEARNER}"),
    ]


async def test_versions_rise_across_scenes() -> None:
    reply = f"{AB}\n{TWO_NODES}\nGRAPH: C-D\nTwo more."
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    timings = [(0, 0), (0, 0), (0, 1000), (900, 1000)]
    room = loop([FIRST, reply, WHY], events, timings=timings)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await room.page.saw(type="direct.scene", scene_id="direct-2")
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)

    assert staged(room) == [
        ("direct-1", 1, 1, False),
        ("direct-2", 2, 1, False),
        ("direct-1", 3, None, True),
    ]
    assert [scene["lead_ms"] for scene in sent(room, "direct.scene")] == [0, 900, 0]
    assert room.reasoning.messages[2][-2:] == [
        tutor(f"{AB}\n{TWO_NODES}"),
        user(f"{RIGHT}\n{CUT_BY_LEARNER}"),
    ]


async def test_compile_runs_off_the_loop() -> None:
    room = loop([FIRST, DRAWN], [EndOfTurn(text=LEFT)])

    await finished(room)

    assert len(room.compiler.threads) == 1
    assert threading.get_ident() not in room.compiler.threads


async def test_compile_happens_when_the_line_is_read() -> None:
    room = loop([FIRST, DRAWN], [EndOfTurn(text=LEFT)], hold_before=3)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    called = await room.compiler.called()
    early = (len(room.compiler.scenes), staged(room), texts(room, "caption"))
    room.speaker.release()
    await finished(room, running)

    assert called
    assert early == (1, [], [SORTED, WHICH])
    assert staged(room) == [("direct-1", 1, 1, False)]


async def test_a_cut_drops_a_compile_still_running() -> None:
    gate = threading.Event()
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    timings = [(0, 0), (0, 0), (900, 1000)]
    room = loop([FIRST, DRAWN, WHY], events, timings=timings, compiler=SceneCompiler(gate=gate))

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await room.page.saw(type="state", state="speaking", lead_ms=900)
    called = await room.compiler.called()
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    compiling = [task for task in asyncio.all_tasks() if task.get_name() == "direct-compile"]
    gate.set()
    await finished(room, running)

    assert called and compiling == []
    assert sent(room, "direct.scene") == []
    assert room.speaker.cancelled == [1]
    assert room.reasoning.messages[2] == [
        SYSTEM,
        user(SUBJECT),
        tutor(FIRST),
        user(f"{LEFT}\n{RIGHT}"),
    ]


async def test_closing_with_a_compile_running_leaves_no_task() -> None:
    gate = threading.Event()
    room = loop([FIRST, DRAWN], [EndOfTurn(text=LEFT)], compiler=SceneCompiler(gate=gate))

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await room.page.saw(2, type="state", state="speaking")
    called = await room.compiler.called()
    await room.loop.aclose()
    await asyncio.wait_for(running, HANG_GUARD_S)
    left = asyncio.all_tasks()
    gate.set()

    assert called and left == {asyncio.current_task()}
    assert sent(room, "direct.scene") == []


async def test_a_scene_fault_clears_the_stage_and_tells_the_voice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    lines = [EndOfTurn(text=LEFT), EndOfTurn(text="A"), EndOfTurn(text=RIGHT)]
    replies = [FIRST, DRAWN, "VISIT: A\nWhat is next to A?", WHY]
    room = loop(replies, lines, compiler=SceneCompiler(faulty={"direct-1"}))

    await finished(room)

    assert sent(room, "direct.scene") == []
    assert before_caption(room, FIRST_NODE) == CLEARED
    assert logged(caplog, "direct.scene_fault") == [
        "direct.scene_fault turn_id=turn-2 scene_id=direct-1 code=overlap"
    ]
    assert last_user(room, 2) == user(f"A\n{not_drawn(AB)}")
    gone = NOT_DRAWN.format(line="VISIT: A", reason="no_target")
    assert last_user(room, 3) == user(f"{RIGHT}\n[room: {gone}]")
    assert len(room.compiler.scenes) == 1


async def test_a_change_to_a_faulted_scene_is_not_drawn(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    reply = f"{AB}\n{TWO_NODES}\nVISIT: A\nWhat is next to A?"
    lines = [EndOfTurn(text=LEFT), EndOfTurn(text=RIGHT)]
    room = loop([FIRST, reply, WHY], lines, compiler=SceneCompiler(faulty={"direct-1"}))

    await finished(room)

    assert sent(room, "direct.scene") == []
    assert [without_seq(payload) for payload in stage(room)[2:]] == [CLEARED, CLEARED]
    assert logged(caplog, "direct.scene_fault") == [
        "direct.scene_fault turn_id=turn-2 scene_id=direct-1 code=overlap",
        "direct.scene_fault turn_id=turn-2 scene_id=direct-1 code=dropped",
    ]
    assert last_user(room, 2) == user(f"{RIGHT}\n{not_drawn(AB, 'VISIT: A')}")


async def test_a_fault_drops_only_its_own_scene() -> None:
    reply = f"{AB}\n{TWO_NODES}\nVISIT: A\nWe start at A.\nGRAPH: C-D\nWhich pair is joined?"
    lines = [EndOfTurn(text=LEFT), EndOfTurn(text="C"), EndOfTurn(text=RIGHT)]
    replies = [FIRST, reply, "VISIT: C\nWhat is next to C?", WHY]
    room = loop(replies, lines, compiler=SceneCompiler(faulty={"direct-1"}))

    await finished(room)

    assert staged(room) == [("direct-2", 1, 1, False), ("direct-2", 2, 2, False)]
    assert [without_seq(payload) for payload in stage(room)[2:4]] == [CLEARED, CLEARED]
    assert stage(room)[4:] == sent(room, "direct.scene")
    assert last_user(room, 2) == user(f"C\n{not_drawn(AB, 'VISIT: A')}")
    assert last_user(room, 3) == user(RIGHT)


async def test_a_later_equal_line_that_faults_drops_its_own_scene() -> None:
    lines = [EndOfTurn(text=LEFT), EndOfTurn(text="Y"), EndOfTurn(text=RIGHT)]
    replies = [FIRST, TWICE, "PUSH: Z\nWhat is on top now?", WHY]
    faulty = SceneCompiler(faulty={"direct-2"}, only=second_with_a_row)
    room = loop(replies, lines, compiler=faulty)

    await finished(room)

    assert staged(room) == THREE_DRAWN
    assert before_caption(room, ON_TOP) == CLEARED
    assert last_user(room, 2) == user(f"Y\n{not_drawn(XY)}")
    gone = NOT_DRAWN.format(line="PUSH: Z", reason="no_target")
    assert last_user(room, 3) == user(f"{RIGHT}\n[room: {gone}]")


async def test_a_fault_heard_before_a_cut_is_told() -> None:
    reply = f"{AB}\n{TWO_NODES}\n{FIRST_NODE}"
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    timings = [(0, 0), (0, 0), (0, 1000), (1000, 2000)]
    faulty = SceneCompiler(faulty={"direct-1"})
    room = loop([FIRST, reply, WHY], events, timings=timings, hold_before=4, compiler=faulty)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)

    assert [without_seq(payload) for payload in stage(room)[2:]] == [
        CLEARED,
        {**CLEARED, "settle": True},
    ]
    assert room.reasoning.messages[2][-2:] == [
        tutor(f"{AB}\n{TWO_NODES}"),
        user(f"{RIGHT}\n{CUT_BY_LEARNER}\n{not_drawn(AB)}"),
    ]


async def test_a_fault_cut_before_its_clause_sounds_is_not_told() -> None:
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    timings = [(0, 0), (0, 0), (900, 1000)]
    faulty = SceneCompiler(faulty={"direct-1"})
    room = loop([FIRST, DRAWN, WHY], events, timings=timings, compiler=faulty)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await room.page.saw(type="direct.picture", picture=None, lead_ms=900)
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)

    settled = sent(room, "direct.picture")[-1]
    assert (settled["picture"], settled["settle"]) == (SIX_SHOWN, True)
    assert room.reasoning.messages[2] == [
        SYSTEM,
        user(SUBJECT),
        tutor(FIRST),
        user(f"{LEFT}\n{RIGHT}"),
    ]


async def test_a_fault_on_the_settle_clears_the_stage_and_tells_the_voice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    gate = threading.Event()
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    faulty = SceneCompiler(faulty={"direct-1"}, gate=gate)
    room = loop([FIRST, DRAWN, WHY], events, compiler=faulty)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await room.page.saw(2, type="state", state="speaking")
    called = await room.compiler.called()
    room.source.release()
    await room.source.took(2)
    gate.set()
    await finished(room, running)

    assert called
    assert sent(room, "direct.scene") == []
    assert [without_seq(payload) for payload in stage(room)[2:]] == [{**CLEARED, "settle": True}]
    assert marks(room)[-3:] == [
        "direct.outline settled",
        "direct.picture settled",
        "listening interrupted",
    ]
    assert logged(caplog, "direct.scene_fault") == [
        "direct.scene_fault turn_id=turn-2 scene_id=direct-1 code=overlap"
    ]
    assert room.reasoning.messages[2][-2:] == [
        tutor(DRAWN),
        user(f"{RIGHT}\n{CUT_BY_LEARNER}\n{not_drawn(AB)}"),
    ]
    assert texts(room, "caption")[-2:] == WHY_SAID


async def test_a_cut_on_a_later_equal_line_that_faults_goes_on() -> None:
    gate = threading.Event()
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    faulty = SceneCompiler(faulty={"direct-2"}, gate=gate, only=second_with_a_row)
    room = loop([FIRST, TWICE, WHY], events, hold_before=6, compiler=faulty)
    # released ahead, the hold never waits: held marks the last clause playing, its compile gated
    room.speaker.release()

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    room.source.release()
    await room.source.took(2)
    gate.set()
    await finished(room, running)

    assert staged(room) == THREE_DRAWN
    assert without_seq(sent(room, "direct.picture")[-1]) == {**CLEARED, "settle": True}
    assert room.reasoning.messages[2][-2:] == [
        tutor(TWICE),
        user(f"{RIGHT}\n{CUT_BY_LEARNER}\n{not_drawn('GRAPH: A-C', XY)}"),
    ]
    assert texts(room, "caption")[-2:] == WHY_SAID


async def test_a_settle_fault_tells_every_heard_line_of_the_scene() -> None:
    gate = threading.Event()
    reply = f"{AB}\nHERE: 2\nQUEUE: A\n{FIRST_NODE}"
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    faulty = SceneCompiler(faulty={"direct-1"}, gate=gate)
    room = loop([FIRST, reply, WHY], events, compiler=faulty)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await room.page.saw(2, type="state", state="speaking")
    room.source.release()
    await room.source.took(2)
    gate.set()
    await finished(room, running)

    assert sent(room, "direct.scene") == []
    assert room.reasoning.messages[2][-2:] == [
        tutor(reply),
        user(f"{RIGHT}\n{CUT_BY_LEARNER}\n{not_drawn(AB, 'QUEUE: A')}"),
    ]


async def test_the_settle_compile_runs_off_the_loop() -> None:
    reply = f"{AB}\n{TWO_NODES}\n{FIRST_NODE}"
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    timings = [(0, 0), (0, 0), (0, 1000), (1000, 2000)]
    room = loop([FIRST, reply, WHY], events, timings=timings, hold_before=4)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    drawn = len(room.compiler.threads)
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)

    assert staged(room)[-1] == ("direct-1", 2, None, True)
    assert (drawn, len(room.compiler.threads)) == (1, 2)
    assert room.compiler.threads[-1] != threading.get_ident()


async def test_a_scene_fault_in_a_failed_reply_is_told() -> None:
    broken = GatedStream(f"{AB}\n{ASKED}\n", httpx2.ReadError("cut"))
    room = loop([broken, FIRST], timings=TWO_SOUND, compiler=SceneCompiler(faulty={"direct-1"}))

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(3.0)
    room.timeline.advance(3.0)
    await room.page.saw(**LISTENING)
    await finished(room, running)

    assert room.reasoning.messages[1] == [
        SYSTEM,
        user(SUBJECT),
        tutor(f"{AB}\n{ASKED}"),
        user(f"{CUT_BY_FAULT}\n{not_drawn(AB)}"),
    ]


async def test_a_refused_line_leaves_the_scene_as_drawn() -> None:
    lines = [EndOfTurn(text=LEFT), EndOfTurn(text="Z"), EndOfTurn(text=RIGHT)]
    refused = "VISIT: Z\nThere is no such node.\nMARK: 1\nWhich node is next?"
    room = loop([FIRST, DRAWN, refused, WHY], lines)

    await finished(room)

    assert staged(room) == [("direct-1", 1, 1, False)]
    assert stage(room)[-1]["type"] == "direct.scene"
    assert len(room.compiler.scenes) == 1
    notes = [NOT_DRAWN.format(line=line, reason="no_target") for line in ("VISIT: Z", "MARK: 1")]
    assert last_user(room, 3) == user("\n".join([RIGHT, *(f"[room: {note}]" for note in notes)]))


async def test_a_flat_picture_after_a_scene_is_pushed_as_a_picture() -> None:
    reply = f"{AB}\n{TWO_NODES}\nARRAY: 2, 7\nWhich moves?"
    room = loop([FIRST, reply], [EndOfTurn(text=LEFT)])

    await finished(room)

    scene, picture = stage(room)[2:]
    assert (scene["type"], scene["scene_id"]) == ("direct.scene", "direct-1")
    assert before_caption(room, "Which moves?") == {
        "type": "direct.picture",
        "picture": {"kind": "array", "cells": ["2", "7"], "arrows": [], "mark": None},
        "lead_ms": 0,
        "settle": False,
    }
    assert picture["seq"] > scene["seq"]


async def test_clear_after_a_scene_pushes_an_empty_picture() -> None:
    reply = f"{AB}\n{TWO_NODES}\nCLEAR\nWhat did it show?"
    room = loop([FIRST, reply], [EndOfTurn(text=LEFT)])

    await finished(room)

    scene, picture = stage(room)[2:]
    assert (scene["type"], scene["scene_id"]) == ("direct.scene", "direct-1")
    assert before_caption(room, "What did it show?") == CLEARED
    assert without_seq(picture) == CLEARED


async def test_the_drawn_ack_times_a_scene(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([FIRST, DRAWN], [EndOfTurn(text=LEFT)])

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await room.page.saw(2, **LISTENING)
    room.timeline.advance(0.75)
    seq = sent(room, "direct.scene")[-1]["seq"]
    room.page.handlers[0]({"type": "direct.drawn", "seq": seq, "ok": True})
    await finished(room, running)

    assert f"direct.drawn seq={seq} ok=true ms=750" in caplog.messages
    assert not [line for line in caplog.messages if line.startswith("client.")]


async def test_a_real_compile_reaches_the_page() -> None:
    room = loop([FIRST, DRAWN], [EndOfTurn(text=LEFT)], real_compile=True)

    await finished(room)

    (scene,) = sent(room, "direct.scene")
    assert len(SceneData.model_validate(scene["data"]).steps) == 1
    pushed = TypeAdapter(ChannelPayload).validate_python(without_seq(scene))
    assert (pushed.type, pushed.scene_id, pushed.play) == ("direct.scene", "direct-1", 1)
    assert room.compiler.scenes == []


SPOKEN_FIRST = f"{ASKED}\n{SEVEN}"
RECALLED = user(f"{SUBJECT}\n{NO_PICTURE}")


async def test_an_undrawn_opening_is_not_spoken(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    undrawn = GatedStream(f"{SEVEN}\n", f"{ROW_IS}\n", asyncio.Event(), SIX_CELLS)
    room = loop([undrawn, FIRST])

    await finished(room)

    assert room.speaker.spoken == [SORTED, WHICH]
    assert texts(room, "caption") == [SORTED, WHICH]
    assert [len(outline["parts"]) for outline in sent(room, "direct.outline")] == [0, 7]
    assert (undrawn.cancels, room.log.count("stream cancelled")) == (1, 1)
    assert room.reasoning.messages == [[SYSTEM, user(SUBJECT)], [SYSTEM, RECALLED]]
    assert states(room) == ["thinking", "speaking", "listening"]
    assert logged(caplog, "direct.recall") == ["direct.recall turn_id=turn-1"]
    assert [line.split()[1] for line in logged(caplog, "direct.turn")] == ["turn_id=turn-1"]


async def test_an_opening_is_called_again_once(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([SPOKEN_FIRST, SPOKEN_FIRST])

    await finished(room)

    assert len(room.reasoning.calls) == 2
    assert room.speaker.spoken == [SORTED, WHICH]
    assert last_user(room, 1) == RECALLED
    assert len(logged(caplog, "direct.recall")) == 1
    assert without_seq(sent(room, "state")[-1]) == LISTENING


async def test_a_recalled_opening_keeps_its_followup() -> None:
    drawn = f"{SIX_CELLS}\n{ASKED}"
    room = loop([SPOKEN_FIRST, drawn, SEVEN])

    await finished(room)

    assert room.reasoning.messages[2] == [SYSTEM, RECALLED, tutor(drawn), user(NO_OUTLINE)]
    assert room.speaker.spoken == [SORTED, WHICH]
    assert len(sent(room, "direct.outline")[-1]["parts"]) == 7


async def test_a_learner_line_during_the_recall_is_heard() -> None:
    undrawn = GatedStream(f"{ROW_IS}\n", asyncio.Event())
    room = loop([undrawn, FIRST])
    close = undrawn.cancel

    async def typed_over() -> None:
        await close()
        room.page.handlers[0]({"type": "say", "text": LEFT})

    undrawn.cancel = typed_over
    await finished(room)

    assert room.reasoning.messages[1] == [SYSTEM, user(f"{SUBJECT}\n{LEFT}\n{NO_PICTURE}")]
    assert texts(room, "transcript") == [LEFT]
    assert room.speaker.spoken == [SORTED, WHICH]
    assert (len(room.reasoning.calls), room.page.flushes) == (2, 0)


async def test_composing_holds_the_hint(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([FIRST])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(HINT_AFTER_S)
    room.timeline.advance(5.0)
    room.page.handlers[0](TYPING)
    await room.timeline.holds()
    room.timeline.advance(60.0)
    await finished(room, running)

    assert logged(caplog, "direct.hint") == []
    assert logged(caplog, "client.message_rejected") == []
    assert len(room.reasoning.calls) == 1
    assert room.timeline.woken == 0
    assert (states(room), room.page.flushes) == (["thinking", "speaking", "listening"], 0)


async def test_composing_off_starts_the_wait_again(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([FIRST, HINT])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(HINT_AFTER_S)
    room.timeline.advance(5.0)
    room.page.handlers[0](TYPING)
    await room.timeline.holds()
    room.timeline.advance(30.0)
    room.page.handlers[0](IDLE)
    await room.timeline.holds(30.0 + HINT_AFTER_S)
    room.timeline.advance(49.9)
    room.page.handlers[0](IDLE)
    early = (len(room.reasoning.calls), room.timeline.due())
    room.timeline.advance(50.0)
    await room.reasoning.made(2)
    await finished(room, running)

    assert early == (1, [pytest.approx(50.0)])
    assert room.reasoning.times == [0.0, 50.0]
    assert last_user(room, 1) == user(SILENT)
    assert logged(caplog, "direct.hint") == ["direct.hint"]


async def test_composing_stops_a_wait_already_running(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([FIRST])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(HINT_AFTER_S)
    room.timeline.advance(19.0)
    armed = len(hint_timers())
    room.page.handlers[0](TYPING)
    await room.timeline.holds()
    room.timeline.advance(HINT_AFTER_S)
    await finished(room, running)

    assert (armed, hint_timers()) == (1, [])
    assert logged(caplog, "direct.hint") == []
    assert len(room.reasoning.calls) == 1


async def test_a_typed_line_ends_composing() -> None:
    room = loop([FIRST, WHY, HINT])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(HINT_AFTER_S)
    room.timeline.advance(5.0)
    room.page.handlers[0](TYPING)
    await room.timeline.holds()
    room.page.handlers[0]({"type": "say", "text": LEFT})
    await room.timeline.holds(5.0 + HINT_AFTER_S)
    room.timeline.advance(5.0 + HINT_AFTER_S)
    await room.reasoning.made(3)
    await finished(room, running)

    assert room.reasoning.times == [0.0, 5.0, 25.0]
    assert [last_user(room, call) for call in (1, 2)] == [user(LEFT), user(SILENT)]


async def test_composing_holds_no_call() -> None:
    room = loop([FIRST, WHY], [EndOfTurn(text=LEFT)])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(HINT_AFTER_S)
    room.timeline.advance(5.0)
    room.page.handlers[0](TYPING)
    await room.timeline.holds()
    room.source.release()
    await room.page.saw(2, **LISTENING)
    parked = room.timeline.due()
    await finished(room, running)

    assert room.reasoning.times == [0.0, 5.0]
    assert last_user(room, 1) == user(LEFT)
    assert room.speaker.spoken[-2:] == WHY_SAID
    assert parked == []
    assert room.page.flushes == 0


async def test_sound_without_an_end_shows_the_listening_notice() -> None:
    room = loop([FIRST], [SpeechStarted()])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(HINT_AFTER_S)
    room.timeline.advance(4.0)
    room.source.release()
    await room.timeline.holds(4.0 + LISTENING_AFTER_S)
    room.timeline.advance(33.9)
    early = (notices(room), room.timeline.due())
    room.timeline.advance(34.0)
    await room.page.saw(**STILL_LISTENING)
    room.timeline.advance(600.0)
    parked = room.timeline.due()
    await finished(room, running)

    assert LISTENING_AFTER_S == 30.0
    assert early == ([], [pytest.approx(34.0)])
    assert parked == []
    assert notices(room) == [STILL_LISTENING]
    assert states(room) == ["thinking", "speaking", "listening"]


async def test_an_end_of_turn_clears_the_listening_notice() -> None:
    for line, calls in ((LEFT, 2), ("...", 1)):
        room = loop([FIRST, WHY], [SpeechStarted(), EndOfTurn(text=line)])

        running = asyncio.create_task(room.loop.run())
        await room.timeline.holds(HINT_AFTER_S)
        room.source.release()
        await room.timeline.holds(LISTENING_AFTER_S)
        room.timeline.advance(LISTENING_AFTER_S)
        await room.page.saw(**STILL_LISTENING)
        room.timeline.advance(41.0)
        room.source.release()
        await room.page.saw(**CAME)
        await room.timeline.holds(41.0 + HINT_AFTER_S)
        await finished(room, running)

        assert notices(room) == [STILL_LISTENING, CAME]
        assert room.reasoning.times == [0.0, 41.0][:calls]
        kinds = [payload["type"] for payload in sent(room)]
        assert kinds[kinds.index("direct.notice") :][:2] == ["direct.notice"] * 2

    early = loop([FIRST, WHY], [SpeechStarted(), EndOfTurn(text=LEFT)])

    running = asyncio.create_task(early.loop.run())
    await early.timeline.holds(HINT_AFTER_S)
    early.source.release()
    await early.timeline.holds(LISTENING_AFTER_S)
    early.timeline.advance(29.0)
    early.source.release()
    await early.timeline.holds(29.0 + HINT_AFTER_S)
    await finished(early, running)

    assert notices(early) == []
    assert early.reasoning.times == [0.0, 29.0]


async def test_a_typed_line_clears_it() -> None:
    room = loop([FIRST, WHY], [SpeechStarted()])

    running = asyncio.create_task(room.loop.run())
    await room.timeline.holds(HINT_AFTER_S)
    room.source.release()
    await room.timeline.holds(LISTENING_AFTER_S)
    room.timeline.advance(LISTENING_AFTER_S)
    await room.page.saw(**STILL_LISTENING)
    room.page.handlers[0]({"type": "say", "text": LEFT})
    await room.timeline.holds(LISTENING_AFTER_S + HINT_AFTER_S)
    await finished(room, running)

    assert notices(room) == [STILL_LISTENING, CAME]
    assert last_user(room, 1) == user(LEFT)
    assert room.reasoning.times == [0.0, LISTENING_AFTER_S]

    early = loop([FIRST, WHY], [SpeechStarted()])

    running = asyncio.create_task(early.loop.run())
    await early.timeline.holds(HINT_AFTER_S)
    early.timeline.advance(4.0)
    early.source.release()
    await early.timeline.holds(4.0 + LISTENING_AFTER_S)
    early.timeline.advance(10.0)
    early.page.handlers[0]({"type": "say", "text": LEFT})
    await early.timeline.holds(10.0 + HINT_AFTER_S)
    await finished(early, running)

    assert notices(early) == []
    assert early.reasoning.times == [0.0, 10.0]


async def test_the_floor_stays_with_the_learner() -> None:
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    room = loop([FIRST, WHY], events)

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**LISTENING)
    room.source.release(2)
    await room.page.saw(type="transcript", text=LEFT)
    await room.timeline.holds(LISTENING_AFTER_S)
    room.timeline.advance(LISTENING_AFTER_S)
    await room.page.saw(**STILL_LISTENING)
    room.timeline.advance(90.0)
    held = (len(room.reasoning.calls), states(room), room.page.flushes)
    room.source.release()
    await room.page.saw(2, **LISTENING)
    await finished(room, running)

    assert held == (1, ["thinking", "speaking", "listening"], 0)
    assert room.reasoning.times == [0.0, 90.0]
    assert last_user(room, 1) == user(f"{LEFT}\n{RIGHT}")
    assert notices(room) == [STILL_LISTENING, CAME]
    assert room.page.flushes == 0


KEY_REFUSED = {"type": "direct.notice", "kind": "stopped"}
REFUSAL = "the service turned the request away"


def refusal(kind: type[openai.APIStatusError], status: int) -> GatedStream:
    request = httpx2.Request("POST", "http://x/chat/completions")
    return GatedStream(kind(REFUSAL, response=httpx2.Response(status, request=request), body=None))


async def test_a_refused_key_is_not_retried(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    room = loop([refusal(openai.AuthenticationError, 401), FIRST])

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**KEY_REFUSED)
    parked = room.timeline.due()
    room.timeline.advance(120.0)
    await finished(room, running)

    assert parked == []
    assert len(room.reasoning.calls) == 1
    assert logged(caplog, "direct.fault") == ["direct.fault kind=refused error=AuthenticationError"]
    assert logged(caplog, "direct.retry") == []
    assert notices(room) == [KEY_REFUSED]
    assert (room.speaker.spoken, states(room)) == ([], ["thinking"])
    assert REFUSAL not in caplog.text
    assert not any(REFUSAL in json.dumps(payload) for payload in sent(room))


async def test_a_permission_error_is_refused_too(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tutor.direct.live")
    denied = refusal(openai.PermissionDeniedError, 403)
    room = loop([FIRST, denied, WHY], [EndOfTurn(text=LEFT)])

    await finished(room)

    assert len(room.reasoning.calls) == 2
    assert logged(caplog, "direct.fault") == [
        "direct.fault kind=refused error=PermissionDeniedError"
    ]
    assert notices(room) == [KEY_REFUSED]
    assert room.speaker.spoken == [SORTED, WHICH]
    assert room.timeline.due() == []
    assert REFUSAL not in caplog.text


async def test_a_typed_line_after_stopped_makes_no_call() -> None:
    events = [SpeechStarted(), EndOfTurn(text=RIGHT)]
    room = loop([refusal(openai.AuthenticationError, 401), FIRST], events)

    running = asyncio.create_task(room.loop.run())
    await room.page.saw(**KEY_REFUSED)
    stopped = len(sent(room))
    room.page.handlers[0]({"type": "say", "text": LEFT})
    await finished(room, running)

    assert len(room.reasoning.calls) == 1
    assert sent(room)[stopped:] == []
    assert texts(room, "transcript") == []
    assert room.speaker.spoken == []


async def test_the_request_is_the_first_caption_row(tmp_path: Path) -> None:
    path = tmp_path / "captions.jsonl"
    captions = CaptionLog(path)
    asked = request_from(SUBJECT, "I know loops.")
    room = loop([FIRST, WHY], [EndOfTurn(text=LEFT)], request=asked, captions=captions)

    await finished(room)
    await captions.aclose()

    rows = [json.loads(row) for row in path.read_text().splitlines()]
    assert [(row["who"], row["turn_id"], row["text"]) for row in rows] == [
        ("learner", "request", asked),
        ("tutor", "turn-1", SORTED),
        ("tutor", "turn-1", WHICH),
        ("learner", "turn-2", LEFT),
        *(("tutor", "turn-2", clause) for clause in WHY_SAID),
    ]


def stage_rows(path: Path) -> list[tuple[object, ...]]:
    rows = [json.loads(row) for row in path.read_text().splitlines()]
    return [(row["turn_id"], row["kind"], row["text"], row["drawn"], row["reason"]) for row in rows]


async def test_every_data_line_is_recorded(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    path = tmp_path / "lesson.stage.jsonl"
    stage_log = StageLog(path)
    opening = f"{SEVEN}\n{SIX_CELLS}\n{ASKED}"
    reply = "ARRAY: 2, 7\nOne.\nROW: 1, 2\nWhich moves?"
    room = loop([opening, reply], [EndOfTurn(text=LEFT)], stage_log=stage_log)

    await finished(room)
    await stage_log.aclose()

    assert stage_rows(path) == [
        ("turn-1", "line", SEVEN, True, None),
        ("turn-1", "line", SIX_CELLS, True, None),
        ("turn-2", "line", "ARRAY: 2, 7", True, None),
        ("turn-2", "line", "ROW: 1, 2", False, "no_target"),
    ]
    assert not any(line in caplog.text for line in ("ARRAY", "ROW: 1, 2", "which moves"))


async def test_a_stage_row_is_written_when_its_line_is_shown(tmp_path: Path) -> None:
    path = tmp_path / "lesson.stage.jsonl"
    moment = [0.0]
    stage_log = StageLog(path, clock=lambda: moment[0])
    reply = f"{TABLE}\nWhich row comes first?\n{ROW}\nHERE: 2"
    room = loop([FIRST, reply], [EndOfTurn(text=LEFT)], hold_before=3, stage_log=stage_log)

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    await room.page.saw(3, type="direct.outline")
    moment[0] = 5.0
    room.speaker.release()
    await finished(room, running)
    await stage_log.aclose()

    written = [json.loads(row) for row in path.read_text().splitlines()]
    assert [(row["text"], row["t"]) for row in written if row["turn_id"] == "turn-2"] == [
        ("HERE: 2", 0.0),
        (TABLE, 5.0),
        (ROW, 5.0),
    ]


async def test_a_refused_end_is_recorded_and_a_taken_close_is_not(tmp_path: Path) -> None:
    path = tmp_path / "lesson.stage.jsonl"
    stage_log = StageLog(path)
    asked = "What changes with three arrows?\nEND"
    lines = [EndOfTurn(text=LEFT), EndOfTurn(text="stop here")]
    room = loop([FIRST, asked, STOPPED], lines, stage_log=stage_log)

    await finished(room)
    await stage_log.aclose()

    assert notices(room) == [{"type": "direct.notice", "kind": "over"}]
    assert stage_rows(path)[2:] == [("turn-2", "line", "END", False, "no_target")]


async def test_a_close_refused_for_open_parts_is_recorded(tmp_path: Path) -> None:
    path = tmp_path / "lesson.stage.jsonl"
    stage_log = StageLog(path)
    early = "Good.\nMARK: 2\nCLOSE: done\nOne last case."
    asked = "What changes with three arrows?"
    room = loop([FIRST, early, asked], [EndOfTurn(text=LEFT)], stage_log=stage_log)

    await finished(room)
    await stage_log.aclose()

    assert stage_rows(path)[2:] == [
        ("turn-2", "line", "MARK: 2", True, None),
        ("turn-2", "line", "CLOSE: done", False, "close_refused"),
    ]
    assert room.speaker.spoken == [SORTED, WHICH, "Good.", asked]
    assert room.reasoning.messages[2][-2] == tutor("Good.\nMARK: 2")
    assert last_user(room, 2)["content"].startswith("[room: these parts are still open: 1 ")
    assert notices(room) == []


async def test_a_scene_fault_is_recorded(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    path = tmp_path / "lesson.stage.jsonl"
    stage_log = StageLog(path)
    reply = f"{AB}\n{TWO_NODES}\nVISIT: A\nWhat is next to A?"
    faulty = SceneCompiler(faulty={"direct-1"})
    room = loop([FIRST, reply], [EndOfTurn(text=LEFT)], compiler=faulty, stage_log=stage_log)

    await finished(room)
    await stage_log.aclose()

    assert stage_rows(path)[2:] == [
        ("turn-2", "fault", AB, None, "overlap"),
        ("turn-2", "fault", "VISIT: A", None, "dropped"),
    ]
    assert AB not in caplog.text and "VISIT" not in caplog.text


async def test_a_fault_on_the_settle_is_recorded(tmp_path: Path) -> None:
    path = tmp_path / "lesson.stage.jsonl"
    stage_log = StageLog(path)
    reply = f"{AB}\n{TWO_NODES}\n{FIRST_NODE}"
    events = [EndOfTurn(text=LEFT), SpeechStarted(), EndOfTurn(text=RIGHT)]
    timings = [(0, 0), (0, 0), (0, 1000), (1000, 2000)]
    settling = iter((False, True))
    faulty = SceneCompiler(faulty={"direct-1"}, only=lambda _: next(settling))
    room = loop(
        [FIRST, reply, WHY],
        events,
        timings=timings,
        hold_before=4,
        compiler=faulty,
        stage_log=stage_log,
    )

    running = asyncio.create_task(room.loop.run())
    room.source.release()
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)
    await stage_log.aclose()

    assert stage_rows(path)[2:] == [
        ("turn-2", "line", AB, True, None),
        ("turn-2", "fault", AB, None, "overlap"),
    ]


async def test_lines_after_a_cut_are_not_recorded(tmp_path: Path) -> None:
    path = tmp_path / "lesson.stage.jsonl"
    stage_log = StageLog(path)
    events = [SpeechStarted(), EndOfTurn(text=LEFT)]
    room = loop([FOUR, WHY], events, timings=TWO_SOUND, hold_before=3, stage_log=stage_log)

    running = asyncio.create_task(room.loop.run())
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    room.timeline.advance(2.0)
    room.source.release()
    await room.page.saw(**INTERRUPTED)
    await finished(room, running)
    await stage_log.aclose()

    assert rows(room) == []
    assert TABLE in room.reasoning.scripts[0]
    assert stage_rows(path) == [
        ("turn-1", "line", SEVEN, True, None),
        ("turn-1", "line", SIX_CELLS, True, None),
    ]


def test_code_never_speaks(request: pytest.FixtureRequest) -> None:
    here = [item.name for item in request.session.items if item.path == request.node.path]
    earlier = set(here[: here.index(request.node.name)])
    roomless = {"test_the_timed_speaker_refuses_a_second_utterance"}

    assert {name for name, _ in ROOMS} >= earlier - roomless
    for name, room in ROOMS:
        scripts = [" ".join(script.split()) for script in room.reasoning.scripts]
        for said in room.speaker.spoken:
            assert any(" ".join(said.split()) in script for script in scripts), (name, said)
