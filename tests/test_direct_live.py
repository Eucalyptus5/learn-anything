import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.direct_fakes import (
    HANG_GUARD_S,
    Hold,
    Page,
    ScriptedReasoning,
    ScriptedSource,
    TimedSpeaker,
    Timeline,
    reply_stream,
)
from tests.fakes import FakeStream
from tests.test_direct_board import ROW, SEVEN, SIX_CELLS, TABLE
from tests.test_direct_lesson import ASKED, FIRST, LONG, NO_QUESTION, STOPPED, tutor, user
from tutor.captions import CaptionLog
from tutor.config import Settings
from tutor.cost import TurnUsage
from tutor.direct.lesson import NOT_DRAWN, STILL_OPEN
from tutor.direct.live import DirectLoop, request_from
from tutor.direct.prompt import DIRECT_PROMPT
from tutor.input_path import EndOfTurn, InputEvent
from tutor.speech import Chunk

SUBJECT = "the two-pointer technique"
SYSTEM = {"role": "system", "content": DIRECT_PROMPT}
SORTED, WHICH = re.split(r"(?<=\.) ", ASKED)
LEFT = "the left one"
WHY = "Right. Why is no pair missed?"
THINKING = {"type": "state", "state": "thinking", "interrupted": False, "lead_ms": 0}
LISTENING = {"type": "state", "state": "listening", "interrupted": False, "lead_ms": 0}


@dataclass
class Room:
    loop: DirectLoop
    source: ScriptedSource
    speaker: TimedSpeaker
    timeline: Timeline
    reasoning: ScriptedReasoning
    page: Page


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
) -> Room:
    cfg = Settings(_env_file=None, reasoning_api_base="http://x", reasoning_api_key="k")
    source = ScriptedSource(events)
    speaker = TimedSpeaker(timings, hold_before, fail_before)
    timeline = Timeline()
    reasoning = ScriptedReasoning(replies)
    page = Page(closed)
    made = DirectLoop(
        cfg, request, source, speaker, page, reasoning, timeline, timeline.pace, captions=captions
    )
    return Room(made, source, speaker, timeline, reasoning, page)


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


async def test_first_payload_enters_direct_mode() -> None:
    gate = asyncio.Event()
    silent = FakeStream([], finish_reason="stop", hold=gate)
    room = loop([silent, FIRST])

    running = asyncio.create_task(room.loop.run())
    await asyncio.wait_for(silent.started.wait(), HANG_GUARD_S)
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
    one_open = "PASSED: 1 2 4 5 6 7\nAnd the variants?"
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
    assert (gate.is_set(), gate.dropped) == (False, 1)
    assert asyncio.all_tasks() == {asyncio.current_task()}


async def test_a_failed_stream_lets_its_clauses_play() -> None:
    broken = FakeStream([], raises=RuntimeError("stream broke"), content=[f"{ASKED}\n"])
    room = loop([broken], hold_before=2)

    running = asyncio.create_task(room.loop.run())
    await asyncio.wait_for(room.speaker.held.wait(), HANG_GUARD_S)
    early = texts(room, "caption")
    room.speaker.release()
    with pytest.raises(RuntimeError, match="stream broke"):
        await asyncio.wait_for(running, HANG_GUARD_S)

    assert early == [SORTED]
    assert texts(room, "caption") == [SORTED, WHICH]
    assert room.speaker.cancelled == []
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
