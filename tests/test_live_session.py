import argparse
import base64
import importlib.util
import inspect
import json
import re
import subprocess
import types
import wave
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from tutor.probe import PROBE_CAP_QUESTIONS

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "live_session.py"
_spec = importlib.util.spec_from_file_location("live_session", SCRIPT)
live_session = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(live_session)


def test_the_silent_wav_is_mono_sixteen_bit_and_silent(tmp_path: Path) -> None:
    path = tmp_path / "silent.wav"
    live_session.silent_wav(path, 0.5)
    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 48000
        assert wav.getnframes() == 24000
        frames = wav.readframes(wav.getnframes())
    assert len(frames) == 48000
    assert frames == bytes(48000)


def test_the_parser_takes_the_session_arguments() -> None:
    parser = live_session.build_parser()
    args = parser.parse_args(
        ["--subject", "s", "--starting", "t", "--out", "o", "--seconds", "90", "--turns", "2"]
        + ["--expect-ack"]
    )
    assert args.subject == "s"
    assert args.starting == "t"
    assert args.out == Path("o")
    assert args.seconds == 90
    assert args.turns == 2
    assert args.expect_ack is True
    defaults = parser.parse_args(["--subject", "s", "--starting", "t", "--out", "o"])
    assert defaults.turns == 0
    assert defaults.seconds == 600
    assert defaults.expect_ack is False


def test_the_parser_takes_the_viewport_and_the_scheme() -> None:
    parser = live_session.build_parser()
    session = ["--subject", "s", "--starting", "t", "--out", "o"]
    args = parser.parse_args([*session, "--window", "1270x636", "--scale", "2", "--scheme", "dark"])
    assert args.window == (1270, 636)
    assert args.scale == 2.0
    assert args.scheme == "dark"
    defaults = parser.parse_args(session)
    assert defaults.window == (1440, 900)
    assert defaults.scale == 1.0
    assert defaults.scheme is None
    for wrong in (["--window", "1270"], ["--scheme", "blue"]):
        with pytest.raises(SystemExit) as exit_:
            parser.parse_args([*session, *wrong])
        assert exit_.value.code == 2


def test_emulation_fixes_the_viewport_and_the_scheme() -> None:
    metrics = (
        "Emulation.setDeviceMetricsOverride",
        {"width": 1270, "height": 636, "deviceScaleFactor": 2.0, "mobile": False},
    )
    media = (
        "Emulation.setEmulatedMedia",
        {"features": [{"name": "prefers-color-scheme", "value": "dark"}]},
    )
    assert live_session.emulation((1270, 636), 2.0, "dark") == [metrics, media]
    assert live_session.emulation((1270, 636), 2.0, None) == [metrics]


def test_chrome_gets_the_marker(tmp_path: Path) -> None:
    assert live_session.MARKER == "--learn-anything-live-session"
    args = live_session._chrome_args(
        "chrome", tmp_path / "profile", tmp_path / "silent.wav", scale=1.0
    )
    assert args[0] == "chrome"
    assert live_session.MARKER in args
    assert f"--use-file-for-fake-audio-capture={tmp_path / 'silent.wav'}" in args
    assert f"--user-data-dir={tmp_path / 'profile'}" in args
    assert "--headless=new" in args
    assert "--remote-debugging-port=0" in args


def test_chrome_is_muted_unless_sound_is_asked(tmp_path: Path) -> None:
    profile, wav = tmp_path / "profile", tmp_path / "silent.wav"
    muted = live_session._chrome_args("chrome", profile, wav, scale=1.0)
    loud = live_session._chrome_args("chrome", profile, wav, scale=1.0, muted=False)
    assert "--mute-audio" in muted
    assert "--mute-audio" not in loud
    assert [arg for arg in muted if arg != "--mute-audio"] == loud


def test_chrome_args_carry_the_scale(tmp_path: Path) -> None:
    profile, wav = tmp_path / "profile", tmp_path / "silent.wav"
    double = live_session._chrome_args("chrome", profile, wav, scale=2.0)
    single = live_session._chrome_args("chrome", profile, wav, scale=1.0)
    assert double.count("--force-device-scale-factor=2") == 1
    assert "--force-device-scale-factor=1" in single


def test_the_parser_takes_a_port_and_sound() -> None:
    parser = live_session.build_parser()
    session = ["--subject", "s", "--starting", "t", "--out", "o"]
    args = parser.parse_args([*session, "--port", "8082", "--sound"])
    assert args.port == 8082
    assert args.sound is True
    defaults = parser.parse_args(session)
    assert defaults.port is None
    assert defaults.sound is False


def test_the_tutor_gets_the_lessons_port() -> None:
    base = {"PATH": "/bin", "SIGNALING_PORT": "8080"}
    env = live_session._tutor_env(8082, base)
    assert env == {"PATH": "/bin", "SIGNALING_PORT": "8082"}
    assert base == {"PATH": "/bin", "SIGNALING_PORT": "8080"}


LV1_R1 = [
    "2026-10-16 " + line
    for line in [
        "14:39:55,988 INFO tutor.app session.started name=session-1 live=1",
        "14:41:37,263 INFO tutor.session lesson.planned scenes=8",
        "14:41:37,266 INFO tutor.script script.started scene_id=ratio-reuse attempt=1",
        "14:41:37,270 INFO tutor.session scene.build scene_id=ratio-reuse attempt=1",
        (
            "14:41:59,426 INFO tutor.script script.written scene_id=ratio-reuse attempt=1 ms=22160"
            " chunks=5"
        ),
        "14:42:11,874 INFO tutor.session scene.built scene_id=ratio-reuse steps=5",
        (
            "14:42:11,879 INFO tutor.session speech.held turn_id=turn-1 scene_id=ratio-reuse"
            " ms=12446 outcome=built"
        ),
        "14:42:15,432 INFO tutor.speech tts.first_audio words=14 ms=38162",
    ]
]

LV1_R3 = [
    "2026-10-16 14:55:51,407 INFO tutor.app session.started name=session-1 live=1",
    "2026-10-16 14:59:00,715 INFO tutor.session lesson.planned scenes=9",
    "2026-10-16 14:59:00,718 INFO tutor.script script.started scene_id=find-lowest-loss attempt=1",
    "2026-10-16 14:59:00,727 INFO tutor.session scene.build scene_id=find-lowest-loss attempt=1",
    "2026-10-16 14:59:37,963 INFO tutor.session scene.built scene_id=find-lowest-loss steps=4",
    "2026-10-16 14:59:37,969 INFO tutor.session scene.build scene_id=downhill-direction attempt=1",
    (
        "2026-10-16 14:59:58,894 INFO tutor.script script.written scene_id=find-lowest-loss attempt=1"
        " ms=58173 chunks=4"
    ),
    (
        "2026-10-16 14:59:58,894 INFO tutor.script script.started scene_id=downhill-direction"
        " attempt=1"
    ),
    "2026-10-16 15:00:01,066 INFO tutor.speech tts.first_audio words=9 ms=60343",
    "2026-10-16 15:00:01,106 INFO tutor.session lesson.ack cue_id=1 outcome=fired reason=None",
]

NO_LEAD = {
    "greeting_s": None,
    "map_s": None,
    "map_source": None,
    "probe_questions": None,
    "probe_stop": None,
    "start_s": None,
    "commit_wait_s": None,
}

R1_TIMELINE = {
    "script_one_s": 22.2,
    "build_one_s": 34.6,
    "held_s": 12.4,
    "held_outcome": "built",
    "first_sound_s": 139.4,
    "cue_one_acked": None,
    "scene_one_s": None,
    **NO_LEAD,
}


def test_the_timeline_of_lv1_run_one() -> None:
    assert live_session.timeline(LV1_R1) == live_session.Timeline(**R1_TIMELINE)


def test_a_later_scenes_lines_do_not_count_as_scene_one() -> None:
    lines = [
        *LV1_R1[:5],
        (
            "2026-10-16 14:41:50,000 INFO tutor.script script.written scene_id=unclipped-surrogate"
            " attempt=1 ms=28542 chunks=4"
        ),
        *LV1_R1[5:],
        "2026-10-16 14:43:46,843 INFO tutor.speech tts.first_audio words=14 ms=3822",
    ]
    assert live_session.timeline(lines) == live_session.Timeline(**R1_TIMELINE)


def test_an_acked_cue_one_and_a_missing_hold() -> None:
    assert live_session.timeline(LV1_R3) == live_session.Timeline(
        script_one_s=58.2,
        build_one_s=37.2,
        held_s=None,
        held_outcome=None,
        first_sound_s=249.7,
        cue_one_acked="fired",
        scene_one_s=249.7,
        **NO_LEAD,
    )


def test_lv1_logs_give_f9() -> None:
    lv1 = SCRIPT.parent.parent / "scratch" / "live" / "lv1-2026-10-16"
    if not lv1.is_dir():
        pytest.skip("the lv1 session logs are not on this machine")
    expected = {
        "r1": (139.4, 12.4, 22.2, 34.6),
        "r2": (167.2, None, 21.2, 19.8),
        "r3": (249.7, None, 58.2, 37.2),
    }
    for run, values in expected.items():
        with (lv1 / run / "server.log").open(errors="replace") as log:
            got = live_session.timeline(log)
        assert (
            got.first_sound_s,
            got.held_s,
            got.script_one_s,
            got.build_one_s,
        ) == values, run


def _log(rows: list[str]) -> list[str]:
    return [f"2026-10-24 {row}" for row in rows]


LEAD = _log(
    [
        "10:00:00,000 INFO tutor.app session.started name=session-1 live=1",
        "10:00:00,010 INFO tutor.session lead.greeting",
        "10:00:00,020 INFO tutor.session lead.wait kind=map",
        "10:00:02,100 INFO tutor.speech tts.first_audio words=9 ms=2050",
        "10:00:20,000 INFO tutor.session lead.hold",
        (
            "10:01:34,900 INFO tutor.reasoning strict.call name=map_core ms=94800 finish=stop"
            " prompt_tokens=900 completion_tokens=4000"
        ),
        "10:01:35,000 INFO tutor.session map.result source=fresh ms=95000 attempts=1",
        "10:01:36,000 INFO tutor.speech tts.first_audio words=20 ms=600",
        "10:01:39,900 INFO tutor.session probe.chain ideas=clip,ratio,trust,bias built=none",
        "10:01:40,000 INFO tutor.session probe.asked idea=clip kind=recall n=1",
        "10:02:20,000 INFO tutor.session probe.asked idea=ratio kind=apply n=2",
        "10:03:00,000 INFO tutor.session probe.asked idea=trust kind=recall n=3",
        "10:03:40,000 INFO tutor.session probe.asked idea=bias kind=apply n=4",
        "10:04:20,000 INFO tutor.session probe.asked idea=clip kind=explain n=5",
        "10:05:00,000 INFO tutor.session probe.stopped reason=rule questions=5 s=200",
        "10:05:00,500 INFO tutor.session probe.start idea=clip",
        "10:05:00,600 INFO tutor.session lead.wait kind=start",
        "10:05:01,000 INFO tutor.session commit.started start=clip why=rule",
        "10:05:10,000 INFO tutor.session lead.wait_line kind=start",
        (
            "10:05:30,400 INFO tutor.reasoning tool.call name=commit ms=29400 finish=tool_calls"
            " prompt_tokens=2000 completion_tokens=3000"
        ),
        "10:05:30,450 INFO tutor.session commit.result start=clip ms=29450 attempts=1",
        "10:05:30,500 INFO tutor.session commit.adopted start=clip route_minutes=12.0",
        "10:05:30,500 INFO tutor.session lesson.planned scenes=1",
        "10:05:30,510 INFO tutor.script script.started scene_id=clip-one attempt=1",
        "10:05:30,520 INFO tutor.session scene.build scene_id=clip-one attempt=1",
        "10:05:38,510 INFO tutor.script script.written scene_id=clip-one attempt=1 ms=8000 chunks=3",
        "10:05:50,520 INFO tutor.session scene.built scene_id=clip-one steps=3",
        (
            "10:05:50,600 INFO tutor.session speech.held turn_id=turn-7 scene_id=clip-one"
            " ms=12000 outcome=built"
        ),
        "10:05:51,000 INFO tutor.session lesson.ack cue_id=1 outcome=fired reason=None",
    ]
)


def _at(lines: list[str], text: str) -> int:
    return next(i for i, line in enumerate(lines) if text in line)


def _without(lines: list[str], text: str) -> list[str]:
    i = _at(lines, text)
    return [*lines[:i], *lines[i + 1 :]]


def _before(lines: list[str], text: str, row: str) -> list[str]:
    i = _at(lines, text)
    return [*lines[:i], *_log([row]), *lines[i:]]


def _swap(lines: list[str], text: str, row: str) -> list[str]:
    i = _at(lines, text)
    return [*lines[:i], *_log([row]), *lines[i + 1 :]]


def test_the_timeline_of_a_lead_session() -> None:
    assert live_session.timeline(LEAD) == live_session.Timeline(
        script_one_s=8.0,
        build_one_s=20.0,
        held_s=12.0,
        held_outcome="built",
        first_sound_s=2.1,
        cue_one_acked="fired",
        scene_one_s=351.0,
        greeting_s=0.0,
        map_s=95.0,
        map_source="fresh",
        probe_questions=5,
        probe_stop="rule",
        start_s=300.5,
        commit_wait_s=30.0,
    )


def test_a_build_logged_before_its_script_is_timed() -> None:
    build = "10:05:30,510 INFO tutor.session scene.build scene_id=clip-one attempt=1"
    lines = _before(_without(LEAD, "scene.build"), "script.started", build)
    assert _at(lines, "scene.build") < _at(lines, "script.started")
    assert live_session.timeline(lines).build_one_s == 20.0


def test_probe_check_passes_a_good_log() -> None:
    assert live_session.probe_check(LEAD) == []


def test_probe_check_faults() -> None:
    early_call = (
        "10:00:01,000 INFO tutor.reasoning tool.call name=probe ms=900 finish=stop"
        " prompt_tokens=1 completion_tokens=1"
    )
    cached = "10:00:00,040 INFO tutor.session map.result source=cache ms=40"
    early_strict = (
        "10:00:01,000 INFO tutor.reasoning strict.call name=map_core ms=900 finish=stop"
        " prompt_tokens=1 completion_tokens=1"
    )
    over = PROBE_CAP_QUESTIONS + 1
    past_cap = f"the probe asked {over} questions, past the cap of {PROBE_CAP_QUESTIONS}"
    stopped_over = (
        f"10:05:00,000 INFO tutor.session probe.stopped reason=cap questions={over} s=200"
    )
    edits = {
        "the greeting's first audio came after the map core": _without(LEAD, "words=9"),
        "the hold line played on a cached map": _swap(LEAD, "map.result", cached),
        past_cap: _swap(LEAD, "probe.stopped", stopped_over),
        "the probe never stopped": _without(LEAD, "probe.stopped"),
        "a wait went uncovered": _without(LEAD, "lead.wait_line"),
        "scene one never played": _without(LEAD, "lesson.ack"),
    }
    for fault, lines in edits.items():
        assert live_session.probe_check(lines) == [fault], fault
    assert live_session.probe_check(_before(LEAD, "tts.first_audio", early_call)) == []
    assert live_session.probe_check(_before(LEAD, "tts.first_audio", early_strict)) == []
    asked_over = _before(
        LEAD,
        "probe.stopped",
        f"10:04:50,000 INFO tutor.session probe.asked idea=ratio kind=x n={over}",
    )
    assert live_session.probe_check(asked_over) == [past_cap]
    map_wait_only = _without(_without(LEAD, "lead.wait_line"), "lead.wait kind=start")
    assert live_session.probe_check(map_wait_only) == []
    late_wait = _before(
        _without(LEAD, "lead.wait_line"),
        "lesson.ack",
        "10:05:50,900 INFO tutor.session lead.wait kind=picture",
    )
    assert "a wait went uncovered" in live_session.probe_check(late_wait)
    assert live_session.probe_check(LEAD[:1]) == [
        "the greeting's first audio came after the map core",
        "the probe never stopped",
        "scene one never played",
    ]


def test_probe_check_refuses_a_session_that_never_started() -> None:
    idle = _log(
        [
            "10:00:00,000 INFO tutor.app tutor_ready port=8080",
            "10:00:05,000 WARNING tutor.app loop.lag ms=310",
            "10:00:10,000 WARNING tutor.app loop.lag ms=280",
        ]
    )
    assert live_session.probe_check(idle) == ["the session never started"]
    started = "10:00:20,000 INFO tutor.app session.started name=session-1 live=1"
    assert live_session.probe_check([*idle, *_log([started])]) == [
        "the greeting's first audio came after the map core",
        "the probe never stopped",
        "scene one never played",
    ]


def test_a_hold_line_does_not_cover_a_start_wait() -> None:
    held = _before(
        _without(LEAD, "lead.wait_line"),
        "map.result",
        "10:00:40,000 INFO tutor.session lead.hold_line turn_id=turn-2 n=1",
    )

    assert live_session.probe_check(held) == ["a wait went uncovered"]


def test_a_cached_map_log_parses() -> None:
    lines = _log(
        [
            "10:00:00,000 INFO tutor.app session.started name=session-1 live=1",
            "10:00:00,040 INFO tutor.session map.result source=cache ms=40",
            "10:00:00,050 INFO tutor.session lead.greeting",
            "10:00:01,500 INFO tutor.speech tts.first_audio words=20 ms=1400",
        ]
    ) + _without(LEAD[_at(LEAD, "probe.chain") :], "lead.wait_line")
    got = live_session.timeline(lines)
    assert got.map_source == "cache"
    assert got.map_s == 0.0
    assert got.first_sound_s == 1.5
    assert got.greeting_s == 0.1
    assert live_session.probe_check(lines) == ["a wait went uncovered"]
    assert live_session.probe_check(_without(lines, "lead.wait kind=start")) == []


def test_scene_one_is_read_from_its_own_cue() -> None:
    picture = _log(
        [
            (
                "10:01:37,000 INFO tutor.session lesson.cue turn_id=turn-2 cue_id=1 kind=opening"
                " n=1 chunk_id=0 lead_ms=0"
            ),
            "10:01:37,400 INFO tutor.session lesson.ack cue_id=1 outcome=fired reason=None",
            (
                "10:01:38,000 INFO tutor.session lesson.cue turn_id=turn-3 cue_id=2 kind=opening"
                " n=2 chunk_id=0 lead_ms=0"
            ),
            "10:01:38,400 INFO tutor.session lesson.ack cue_id=2 outcome=fired reason=None",
        ]
    )
    cue = _log(
        [
            (
                "10:05:50,700 INFO tutor.session lesson.cue turn_id=turn-7 cue_id=3 kind=scene n=1"
                " chunk_id=1 lead_ms=120"
            )
        ]
    )
    at = _at(LEAD, "probe.chain")
    told = [*LEAD[:at], *picture, *LEAD[at:-1]]
    ack = "10:05:51,000 INFO tutor.session lesson.ack cue_id=3 outcome={} reason={}"
    played = [*told, *cue, *_log([ack.format("fired", "None")])]
    got = live_session.timeline(played)
    assert got.cue_one_acked == "fired"
    assert got.scene_one_s == 351.0
    assert live_session.probe_check(played) == []
    assert live_session.probe_check(_without(played, "lead.wait_line")) == ["a wait went uncovered"]
    dropped = [*told, *cue, *_log([ack.format("dropped", "stale_revision")])]
    assert live_session.timeline(dropped).cue_one_acked == "dropped"
    assert live_session.probe_check(dropped) == ["scene one never played"]
    for unplayed in (told, [*told, *cue]):
        got = live_session.timeline(unplayed)
        assert got.cue_one_acked is None
        assert got.scene_one_s is None
        assert live_session.probe_check(unplayed) == ["scene one never played"]


def test_answers_are_typed_in_order(tmp_path: Path) -> None:
    answers = ["a", "b"]
    line = live_session.reply_line
    assert line(answers, 0, False, None) == "a"
    assert line(answers, 1, True, "start") == "b"
    assert line(answers, 0, True, "map") is None
    parser = live_session.build_parser()
    session = ["--subject", "s", "--starting", "t", "--out", "o"]
    assert parser.parse_args([*session, "--answers", "a.txt"]).answers == Path("a.txt")
    assert parser.parse_args(session).answers is None
    path = tmp_path / "answers.txt"
    path.write_text("first\n\n  \nsecond\n")
    assert live_session.read_answers(path) == ["first", "second"]
    assert live_session.read_answers(None) == []


def test_the_typed_learner_reads_the_log(tmp_path: Path) -> None:
    asked = _log(
        [
            "10:01:40,000 INFO tutor.session question.asked turn_id=turn-3 kind=probe key=clip:x",
            "10:01:41,000 INFO tutor.session turn.spoken turn_id=turn-3 ms=900",
        ]
    )
    later = _log(["10:02:00,000 INFO tutor.session turn.spoken turn_id=turn-4 ms=700"])
    tell, go = "I'm not sure, tell me.", "go on"
    line = live_session.reply_line
    assert live_session.asked_last(asked)
    assert not live_session.asked_last([*asked, *later])
    assert not live_session.asked_last([])
    assert line(["a"], 1, live_session.asked_last(asked), None) == tell
    assert line(["a"], 1, live_session.asked_last([*asked, *later]), "picture") == go
    assert live_session.server_lines(tmp_path) == []
    (tmp_path / "server.log").write_text("\n".join(asked) + "\n")
    assert live_session.server_lines(tmp_path) == asked
    assert "caption" not in inspect.signature(line).parameters
    late = _without(LEAD, "words=9")
    assert "the greeting's first audio came after the map core" in live_session.probe_check(late)
    assert "the greeting's first audio came after the map core" not in live_session.probe_check(
        LEAD
    )


def test_the_snapshot_reads_the_chip_without_the_bar() -> None:
    assert '".chip.live"' in live_session.SNAP
    assert ".bar" not in live_session.SNAP


def test_the_snapshot_reads_the_panel() -> None:
    names = [
        '".loading"',
        "dataset.wait",
        '".canvas iframe[srcdoc]"',
        '"aside.side"',
        '".stage"',
        '".where-place"',
        '".where-count"',
        '".question-card"',
        '".question-label"',
        '".chip.live"',
        '"#say"',
        '".app.collapsed"',
        "innerWidth",
        "innerHeight",
    ]
    for name in names:
        assert name in live_session.SNAP, name
    assert re.search(r"Math\.min\([^)]*1600[^)]*900[^)]*\)", live_session.SNAP)
    for gone in [".band", ".strip", "loading-card", "canvas-card", "loading-outline"]:
        assert gone not in live_session.SNAP, gone
    assert re.search(
        r"JSON\.stringify\(\{[^}]*\bwhere\b[^}]*\bcard\b[^}]*\bfolded\b", live_session.SNAP
    )
    returned = re.search(r"JSON\.stringify\(\{([^}]*)\}", live_session.SNAP)
    assert returned is not None
    keys = {part.split(":")[0].strip() for part in returned[1].split(",")}
    assert {"layout", "where", "card", "folded", "view", "gliding"} <= keys
    objects = {
        "layout": ["loading", "drawing", "stage", "panel", "foot"],
        "card": ["box", "label"],
        "where": ["place", "count"],
    }
    for name, names in objects.items():
        body = re.search(rf"const {name} = [^{{;]*\{{(.*?)\}};", live_session.SNAP, re.DOTALL)
        assert body is not None, name
        for key in names:
            assert re.search(rf"(?:^|,)\s*{key}:", body[1]), f"{name}.{key}"


RECORDER_STAND_INS = """
globalThis.window = {};
const ready = [];
globalThis.document = {
  addEventListener: (name, handler) => ready.push(handler),
  querySelector: () => ({}),
};
globalThis.MutationObserver = class { observe() {} };
class Channel {
  constructor() { this.handlers = []; }
  addEventListener(name, handler) { this.handlers.push(handler); }
  send() {}
}
globalThis.RTCPeerConnection = class { createDataChannel() { return new Channel(); } };
"""


def test_the_recorder_keeps_what_the_panel_showed() -> None:
    sent = [
        {
            "type": "question.card",
            "seq": 3,
            "label": "Question 1",
            "setup": "A jar holds 3 red marbles and 2 blue ones.",
            "text": "What are the odds the first one drawn is red?",
            "hint": True,
            "turn_id": "t4",
            "lead_ms": 120,
        },
        {
            "type": "question.card",
            "seq": 4,
            "label": "",
            "setup": "",
            "text": None,
            "hint": False,
            "turn_id": "",
            "lead_ms": 0,
        },
        {"type": "example.facts", "seq": 5, "facts": ["3 red", "2 blue"], "lead_ms": 40},
        {"type": "state", "seq": 6, "state": "speaking", "interrupted": True, "lead_ms": 80},
        {"type": "caption", "seq": 7, "turn_id": "t4", "text": "Three of five.", "lead_ms": 0},
    ]
    probe = f"""
for (const handler of ready) handler();
const channel = new RTCPeerConnection().createDataChannel("lesson");
for (const message of {json.dumps(sent)}) {{
  for (const handler of channel.handlers) handler({{data: JSON.stringify(message)}});
}}
process.stdout.write(JSON.stringify(window.__live));
"""
    source = RECORDER_STAND_INS + live_session.RECORDER + probe
    run = subprocess.run(["node", "-e", source], capture_output=True, text=True, check=True)
    kept = json.loads(run.stdout)
    assert all(isinstance(row.pop("t"), int) for row in kept)
    assert kept == [{"dir": "in", **message} for message in sent]


def test_the_recorder_keeps_the_stage() -> None:
    sent = [
        {"type": "opening.stage", "seq": 2, "stage": "story", "filled": 0},
        {"type": "opening.stage", "seq": 9, "stage": None, "filled": 3},
    ]
    probe = f"""
for (const handler of ready) handler();
const channel = new RTCPeerConnection().createDataChannel("lesson");
for (const message of {json.dumps(sent)}) {{
  for (const handler of channel.handlers) handler({{data: JSON.stringify(message)}});
}}
process.stdout.write(JSON.stringify(window.__live));
"""
    source = RECORDER_STAND_INS + live_session.RECORDER + probe
    run = subprocess.run(["node", "-e", source], capture_output=True, text=True, check=True)
    kept = json.loads(run.stdout)
    assert all(isinstance(row.pop("t"), int) for row in kept)
    assert [(row["type"], row["seq"]) for row in kept] == [
        ("opening.stage", 2),
        ("opening.stage", 9),
    ]
    assert kept[0].get("stage", "dropped") == "story"
    assert kept[1].get("stage", "dropped") is None


def test_the_snapshot_reads_the_tutor_audio_element() -> None:
    for name in ['getElementById("tutor")', "paused", "muted", "volume", "currentTime", "audio"]:
        assert name in live_session.SNAP, name


def _climb(rows: list[str], built: str = "none", chain: bool = True) -> list[str]:
    lines = [line for line in LEAD if "probe.asked" not in line and "probe.chain" not in line]
    head = [f"probe.chain ideas=a,b,c,d,e built={built}"] if chain else []
    probe = _log(
        [f"10:02:{i:02d},000 INFO tutor.session {row}" for i, row in enumerate([*head, *rows])]
    )
    i = _at(lines, "probe.stopped")
    return [*lines[:i], *probe, *lines[i:]]


def _ask(idea: str, n: int, kind: str = "explain") -> str:
    return f"probe.asked idea={idea} kind={kind} n={n}"


def _label(idea: str, label: str) -> str:
    return f"probe.label idea={idea} label={label} fast=False"


def _scored(idea: str, status: str) -> str:
    return f"probe.scored idea={idea} status={status} agreed=True ms=900"


def test_the_climb_check() -> None:
    check = live_session.probe_check
    right_a = [_ask("a", 1), _label("a", "answered_right")]
    assert check(_climb([*right_a, _ask("b", 2)])) == []
    assert check(_climb([_ask("c", 1)])) == ["the probe started at c, not a"]
    assert check(_climb([_ask("c", 1)], built="true")) == ["the probe started at c, not a"]
    assert check(_climb([_ask("a", 1)], built="true")) == []
    two = "the probe climbed from a to c, two ideas"
    assert check(_climb([*right_a, _ask("c", 2)])) == [two]
    assert check(_climb([*right_a, "probe.placed idea=c", _ask("c", 2)])) == []
    assert check(_climb([*right_a, "probe.placed idea=d", _ask("c", 2)])) == [two]
    early = ["probe.placed idea=c", "probe.chain ideas=a,b,c,d,e built=true", *right_a]
    assert check(_climb([*early, _ask("c", 2)], chain=False)) == []
    weak = "the probe climbed above b after a weak answer"
    for label in ("answered_wrong", "answered_partly", "not_yet", "tell_me"):
        rows = [*right_a, _ask("b", 2), _label("b", label), _ask("c", 3)]
        assert check(_climb(rows)) == [weak], label
    reasked = [*right_a, _ask("b", 2), _label("b", "go_on"), "probe.reasks_as_tell_me idea=b n=2"]
    assert check(_climb([*reasked, _ask("c", 3)])) == [weak]
    between = [
        _ask("a", 1),
        _label("a", "answered_partly"),
        _ask("a", 2, "follow_up"),
        _label("a", "answered_right"),
        _ask("x", 3),
        _label("x", "answered_wrong"),
    ]
    assert check(_climb([*between, _ask("b", 4)])) == []
    assert check(_climb([*between, _ask("c", 4)])) == [two]
    wrong_b = [*right_a, _ask("b", 2), _label("b", "answered_wrong")]
    branch = [_ask("x", 3), _label("x", "answered_right")]
    assert check(_climb([*wrong_b, *branch, _ask("c", 4)])) == [weak]
    follow = [_ask("b", 3, "follow_up"), _label("b", "answered_wrong")]
    assert check(_climb([*wrong_b, *follow, _ask("a", 4)])) == []
    lifted = [*right_a, _ask("b", 2), _label("b", "answered_wrong"), _scored("b", "solid")]
    assert check(_climb([*lifted, _ask("c", 3)])) == []
    dropped = [*right_a, _ask("b", 2), _label("b", "answered_right"), _scored("b", "wrong")]
    assert check(_climb([*dropped, _ask("c", 3)])) == [weak]
    no_chain = _climb([*right_a, _ask("b", 2)], chain=False)
    assert check(no_chain) == ["the probe logged no chain"]


def _said(turn: str, text: str, kind: str = "caption") -> dict[str, object]:
    return {"t": 1.0, "dir": "in", "type": kind, "turn_id": turn, "text": text}


def test_reply_check(tmp_path: Path) -> None:
    check = partial(live_session.reply_check, counts=tmp_path / "speech_counts.json")
    ack = {"t": 1.0, "dir": "out", "type": "lesson.ack", "cue_id": 1, "outcome": "fired"}
    t1 = [_said("t1", "What is a prior", "transcript"), _said("t1", "Good. What is a prior?")]
    assert check([*t1, ack]) == []
    assert check([*t1, _said("t2", "Why?"), _said("t2", "And how?")]) == [
        "turn t2 holds 2 questions"
    ]
    assert check([*t1, _said("t3", "no idea", "transcript")]) == ["learner turn t3 got no reply"]
    phrase = "That tells me where to start."
    assert check([_said("t1", phrase), *t1, _said("t4", f"Right. {phrase}")]) == []
    assert check([]) == []


def test_reply_check_counts_stand_ins_and_filler(tmp_path: Path) -> None:
    counts = tmp_path / "speech_counts.json"
    said = [_said("t1", "That makes sense. What about the group of cases?")]

    assert live_session.reply_check(said, counts) == []
    assert json.loads(counts.read_text()) == {
        "n": 1,
        "P3": 1,
        "P5": 1,
        "turns": {"t1": {"P3": ["the group of cases"], "P5": ["that makes sense"]}},
    }
    assert not hasattr(live_session, "PHRASE")

    heard = "I think about nine of the ten evenings were dry"
    back = [
        *said,
        _said("t2", heard, "transcript"),
        _said("t2", "So nine of the ten evenings were dry. Got it. How many were wet?"),
        _said("t3", "Which day came first?"),
    ]
    assert live_session.reply_check(back, counts) == []
    assert json.loads(counts.read_text()) == {
        "n": 3,
        "P3": 1,
        "P5": 3,
        "turns": {
            "t1": {"P3": ["the group of cases"], "P5": ["that makes sense"]},
            "t2": {"P3": [], "P5": ["got it", "says back"]},
            "t3": {"P3": [], "P5": []},
        },
    }


LAYOUT = {
    "loading": None,
    "drawing": [378, 71, 878, 494],
    "stage": [364, 0, 906, 636],
    "panel": [0, 0, 364, 636],
    "foot": [0, 578, 364, 58],
}
NARROW = {**LAYOUT, "drawing": [378, 73.31, 870, 489.38], "stage": [364, 0, 898, 636]}
FOLDED = {
    "loading": None,
    "drawing": [94.56, 14, 1080.89, 608],
    "stage": [0, 0, 1270, 636],
    "panel": [-364, 0, 364, 636],
    "foot": [-364, 578, 364, 58],
}


def _snap(elapsed: float, **over: object) -> dict[str, object]:
    row: dict[str, object] = {
        "t": 1.0,
        "elapsed": elapsed,
        "live": "listening",
        "frames": ["stage"],
        "layout": LAYOUT,
        "where": {"place": "Drawing two marbles", "count": "2 of 6"},
        "card": {"box": [14, 400, 336, 150], "label": "Question 1"},
        "folded": False,
        "audio": None,
        "view": [1270, 636],
        "gliding": False,
    }
    return {**row, **over}


def _failed(elapsed: float) -> dict[str, object]:
    return {
        "t": 1.0,
        "elapsed": elapsed,
        "live": None,
        "frames": [],
        "layout": None,
        "view": None,
        "card": None,
    }


def test_layout_check() -> None:
    check = live_session.layout_check
    assert check([_snap(12)]) == []
    small = _snap(12, layout={**LAYOUT, "drawing": [378, 71, 800, 450]})
    assert check([small, {**small, "elapsed": 13}]) == [
        "the drawing is not the largest box in the stage at 12"
    ]
    off_x = _snap(12, layout={**LAYOUT, "drawing": [380, 71, 878, 494]})
    assert check([off_x]) == ["the drawing is not the largest box in the stage at 12"]
    off_y = _snap(12, layout={**LAYOUT, "drawing": [378, 73, 878, 494]})
    assert check([off_y]) == ["the drawing is not the largest box in the stage at 12"]
    near = _snap(12, layout={**LAYOUT, "drawing": [378.9, 71.9, 878, 494]})
    assert check([near]) == []
    assert check([_snap(12), _snap(13, layout=NARROW)]) == ["the drawing changed size at 13"]
    assert check([_snap(12), _failed(12.5), _snap(13, layout=NARROW)]) == [
        "the drawing changed size at 13"
    ]
    assert check([_snap(12, gliding=True), _snap(13, layout=NARROW)]) == []
    assert check([_snap(12), _snap(13, layout=NARROW, gliding=True)]) == []
    assert check([_snap(12), _snap(13, layout=NARROW, folded=True)]) == []
    assert check([_snap(12), _snap(13, layout=NARROW, view=[1262, 636])]) == []
    wide = _snap(12, layout={**LAYOUT, "panel": [0, 0, 400, 636]})
    assert check([wide]) == ["the panel overlaps the drawing at 12"]
    out = _snap(12, card={"box": [14, 400, 366, 150], "label": "Question 1"})
    assert check([out]) == ["the card leaves the panel at 12"]
    left = _snap(12, card={"box": [-2, 400, 336, 150], "label": "Question 1"})
    assert check([left]) == ["the card leaves the panel at 12"]
    top = _snap(12, card={"box": [14, -2, 336, 150], "label": "Question 1"})
    assert check([top]) == ["the card leaves the panel at 12"]
    below = _snap(12, card={"box": [14, 500, 336, 150], "label": "Question 1"})
    assert check([below]) == ["the card leaves the panel at 12"]
    low = _snap(12, layout={**LAYOUT, "foot": [0, 582, 364, 58]})
    assert check([low]) == ["the foot leaves the window at 12"]
    high = _snap(12, layout={**LAYOUT, "foot": [0, -4, 364, 58]})
    assert check([high]) == ["the foot leaves the window at 12"]
    assert check([low, _snap(13, layout={**LAYOUT, "panel": [0, 0, 400, 636]})]) == [
        "the foot leaves the window at 12",
        "the panel overlaps the drawing at 13",
    ]
    folded = _snap(
        12, layout=FOLDED, folded=True, card={"box": [-350, 400, 336, 150], "label": "Question 1"}
    )
    assert check([folded]) == []
    assert check([_snap(12, layout={**LAYOUT, "loading": "map"}, card=None), _failed(13)]) == []


def test_layout_check_skips_a_gliding_drawing() -> None:
    check = live_session.layout_check
    moving = {**LAYOUT, "drawing": [200, 40, 800, 450], "panel": [-120, 0, 364, 636]}
    inside = {"box": [-106, 400, 336, 150], "label": "Question 1"}
    assert check([_snap(606.4, layout=moving, card=inside, gliding=True)]) == []
    assert check([_snap(606.4, layout=moving, card=inside)]) == [
        "the drawing is not the largest box in the stage at 606.4",
        "the panel overlaps the drawing at 606.4",
    ]
    out = {**moving, "foot": [-120, 600, 364, 58]}
    card = {"box": [-120, 400, 380, 150], "label": "Question 1"}
    assert check([_snap(606.4, layout=out, card=card, gliding=True)]) == [
        "the card leaves the panel at 606.4",
        "the foot leaves the window at 606.4",
    ]


def test_the_snapshot_reads_the_glide_from_the_canvas_frames() -> None:
    line = re.search(r"const gliding = (.*?);\n", live_session.SNAP, re.DOTALL)
    assert line is not None
    assert 'document.querySelectorAll(".canvas iframe")' in line[1]
    assert re.search(
        r"getAnimations\(\)\.some\(\(\w+\) => \w+\.playState === \"running\"\)", line[1]
    )
    assert re.search(r"JSON\.stringify\(\{[^}]*\bgliding\b", live_session.SNAP)


async def test_stop_survives_a_group_already_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    def killpg(pid: int, sig: int) -> None:
        raise PermissionError(1, "Operation not permitted")

    class _Proc:
        pid = 4242
        waits = 0

        async def wait(self) -> int:
            self.waits += 1
            return 0

    monkeypatch.setattr(live_session, "os", types.SimpleNamespace(killpg=killpg))
    proc = _Proc()
    await live_session.stop(proc)
    assert proc.waits == 2


def _carded(
    elapsed: float, place: str, count: str, label: str | None, loading: str | None = None
) -> dict[str, object]:
    card = None if label is None else {"box": [14, 400, 336, 150], "label": label}
    layout = {**LAYOUT, "loading": loading}
    return _snap(elapsed, layout=layout, where={"place": place, "count": count}, card=card)


def _opening(loading: str | None) -> list[dict[str, object]]:
    return [
        _carded(5, "Getting started", "", None, loading),
        _failed(6),
        _carded(20, "The story", "", "Question", loading),
        _carded(30, "The story", "", "Question", loading),
        _carded(60, "Quick check", "question 1 of 5", "Question 1", loading),
        _carded(70, "Quick check", "question 2 of 5", "Question 2", loading),
        _carded(90, "Your prediction", "", "Your prediction", loading),
        _carded(95, "Your prediction", "", "Your prediction", loading),
        _carded(250, "Drawing two marbles", "1 of 6", None, loading),
        _carded(300, "Drawing two marbles", "1 of 6", "Question", loading),
        _carded(310, "Drawing two marbles", "2 of 6", "Question", loading),
    ]


def test_still_times_takes_the_story() -> None:
    times = live_session.still_times
    snaps = _opening(None)
    assert all(snap["layout"]["loading"] is None for snap in snaps if snap["layout"])
    got = times(snaps)
    assert got.get("story_card") == 20
    assert got.get("opening_check") == 60
    assert got.get("opening_predict") == 90
    assert got.get("lesson_card") == 300
    assert "lesson_card" not in times(snaps[:-2])
    assert len(got) == 4
    late = times(_opening("map"))
    assert late.get("story_card") == 20
    assert late.get("opening_check") == 60
    assert late.get("opening_predict") == 90
    assert late.get("lesson_card") == 300
    assert "lesson_card" not in times(_opening("map")[:-2])
    assert len(late) == 4


def test_still_times() -> None:
    times = live_session.still_times
    assert times([_failed(6)]) == {}
    assert times([_carded(20, "The story", "", None)]) == {}
    assert times([_carded(10, "Quick check", "question 1 of 5", None, "map")]) == {}
    assert times([_carded(8, "About you", "", "About you", "map")]) == {}
    assert times([_carded(40, "Your prediction", "", "Question 5", "map")]) == {}
    assert times([_carded(40, "First picture", "", "Your prediction", "map")]) == {
        "opening_predict": 40
    }
    assert times([_carded(300, "Quick check", "", "Your prediction")]) == {
        "opening_check": 300,
        "opening_predict": 300,
    }
    assert times([_carded(50, "Quick check", "question 5 of 5", "Your prediction")]) == {
        "opening_check": 50
    }
    assert times([_carded(300, "Drawing two marbles", "2 of 6", "Your prediction")]) == {
        "lesson_card": 300
    }


def test_a_missing_run_file_is_a_fault(tmp_path: Path) -> None:
    check = live_session.row_check
    path = tmp_path / "channel.jsonl"
    replies = partial(live_session.reply_check, counts=tmp_path / "speech_counts.json")
    assert check(path, replies) == ["the run wrote no channel.jsonl"]
    path.write_text('{"type": "caption", "turn_id": "t1", "text": "Why? How?"}\n\n')
    assert check(path, replies) == ["turn t1 holds 2 questions"]
    path.write_text("")
    assert check(path, live_session.layout_check) == []


class _Page:
    def __init__(self, inbound: list[dict[str, Any]]) -> None:
        self.inbound = inbound

    async def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if method == "Page.captureScreenshot":
            return {"data": base64.b64encode(b"png").decode()}
        return {}

    async def evaluate(self, expression: str) -> Any:
        if expression != live_session.SNAP:
            return True
        snap = {
            "live": None,
            "frames": [],
            "layout": None,
            "view": [1440, 900],
            "card": None,
            "msgs": self.inbound,
        }
        self.inbound = []
        return json.dumps(snap)


async def _drive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inbound: list[dict[str, Any]],
    expect_ack: bool = False,
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]]:
    clock = types.SimpleNamespace(now=1000.0)

    async def advance(seconds: float) -> None:
        clock.now += seconds

    monkeypatch.setattr(
        live_session, "time", types.SimpleNamespace(monotonic=lambda: clock.now, time=lambda: 0.0)
    )
    monkeypatch.setattr(live_session, "asyncio", types.SimpleNamespace(sleep=advance))
    (tmp_path / "shots").mkdir()
    args = argparse.Namespace(
        out=tmp_path,
        answers=None,
        window=(1440, 900),
        scale=1.0,
        scheme=None,
        subject="s",
        starting="t",
        turns=0,
        expect_ack=expect_ack,
        seconds=900.0,
    )
    code = await live_session.drive(args, _Page(inbound), "http://127.0.0.1:8080/")

    def rows(name: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (tmp_path / name).read_text().splitlines()]

    return code, rows("events.jsonl"), rows("snaps.jsonl")


async def test_drive_stops_when_the_page_never_connects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, events, snaps = await _drive(tmp_path, monkeypatch, [])
    assert code == 1
    assert events[-1] == {"t": 0.0, "event": "done", "code": 1}
    assert snaps[-1]["elapsed"] == live_session.CONNECT_S
    assert (tmp_path / "shots" / f"{int(live_session.CONNECT_S):04d}.png").exists()
    stop = f"the page never connected in {live_session.CONNECT_S:g} s"
    assert stop in capsys.readouterr().err


async def test_drive_runs_on_once_the_page_connects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hello = {"t": 1, "dir": "in", "type": "status"}
    code, events, snaps = await _drive(tmp_path, monkeypatch, [hello])
    assert code == 0
    assert events[-1] == {"t": 0.0, "event": "done", "code": 0}
    assert snaps[-1]["elapsed"] == 900.0


def _cue(cue_id: int, kind: str, n: int, to: str | None = None) -> dict[str, Any]:
    tag = {"kind": kind, "n": n} if to is None else {"kind": kind, "n": n, "scene_id": to}
    return {"t": 1, "dir": "in", "type": "lesson.cue", "cue_id": cue_id, "tag": tag}


def _acked(cue_id: int, outcome: str = "fired", reason: str | None = None) -> dict[str, Any]:
    return {
        "t": 1,
        "dir": "out",
        "type": "lesson.ack",
        "cue_id": cue_id,
        "outcome": outcome,
        "reason": reason,
    }


PICTURE = [
    _cue(1, "scene", 1, "opening"),
    _acked(1),
    _cue(2, "step", 2),
    _acked(2),
]
SCENE_ONE = _cue(3, "scene", 1, "clip-one")
UNACKED = "no ack for {} in 900 s; page sent 2 lesson.ack, received {} messages, live=None"


@pytest.mark.parametrize(
    ("inbound", "code", "elapsed", "said"),
    [
        ([_cue(1, "scene", 1, "clip-one"), _acked(1)], 0, 0.0, ""),
        (
            [
                PICTURE[0],
                _acked(1, "dropped", "stale_barrier"),
                _cue(2, "scene", 1, "clip-one"),
                _acked(2),
            ],
            0,
            0.0,
            "",
        ),
        ([*PICTURE, SCENE_ONE, _acked(3)], 0, 0.0, ""),
        (
            [*PICTURE, SCENE_ONE, _acked(3, "dropped", "stale_revision")],
            1,
            0.0,
            "page acked cue 3 outcome=dropped reason=stale_revision\n",
        ),
        ([*PICTURE, SCENE_ONE], 1, 900.0, UNACKED.format("cue 3", 3) + "\n"),
        (PICTURE, 1, 900.0, UNACKED.format("scene one's cue", 2) + "\n"),
    ],
    ids=["no-opening", "opening-dropped", "played", "dropped", "unacked", "never-cued"],
)
async def test_drive_takes_scene_ones_ack_not_the_openings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    inbound: list[dict[str, Any]],
    code: int,
    elapsed: float,
    said: str,
) -> None:
    got, events, snaps = await _drive(tmp_path, monkeypatch, list(inbound), expect_ack=True)
    assert got == code
    assert events[-1] == {"t": 0.0, "event": "done", "code": code}
    assert snaps[-1]["elapsed"] == elapsed
    assert capsys.readouterr().err == said
