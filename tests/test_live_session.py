import importlib.util
import re
import wave
from pathlib import Path

import pytest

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
    args = live_session._chrome_args("chrome", tmp_path / "profile", tmp_path / "silent.wav")
    assert args[0] == "chrome"
    assert live_session.MARKER in args
    assert f"--use-file-for-fake-audio-capture={tmp_path / 'silent.wav'}" in args
    assert f"--user-data-dir={tmp_path / 'profile'}" in args
    assert "--headless=new" in args
    assert "--remote-debugging-port=0" in args


LV1_R1 = [
    "2026-10-16 " + line
    for line in [
        "14:39:55,988 INFO tutor.app session.started name=session-1 live=1",
        "14:41:37,263 INFO tutor.session planner.result stage=connect ms=101167 valid=True",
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
    "2026-10-16 14:59:00,715 INFO tutor.session planner.result stage=connect ms=189199 valid=True",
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

R1_TIMELINE = {
    "planner_s": 101.2,
    "script_one_s": 22.2,
    "build_one_s": 34.6,
    "held_s": 12.4,
    "held_outcome": "built",
    "first_sound_s": 139.4,
    "after_plan_s": 38.2,
    "cue_one_acked": None,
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
        planner_s=189.2,
        script_one_s=58.2,
        build_one_s=37.2,
        held_s=None,
        held_outcome=None,
        first_sound_s=249.7,
        after_plan_s=60.4,
        cue_one_acked="fired",
    )


def test_lv1_logs_give_f9() -> None:
    lv1 = SCRIPT.parent.parent / "scratch" / "live" / "lv1-2026-10-16"
    if not lv1.is_dir():
        pytest.skip("the lv1 session logs are not on this machine")
    expected = {
        "r1": (101.2, 139.4, 12.4, 22.2, 34.6),
        "r2": (143.9, 167.2, None, 21.2, 19.8),
        "r3": (189.2, 249.7, None, 58.2, 37.2),
    }
    for run, values in expected.items():
        with (lv1 / run / "server.log").open(errors="replace") as log:
            got = live_session.timeline(log)
        assert (
            got.planner_s,
            got.first_sound_s,
            got.held_s,
            got.script_one_s,
            got.build_one_s,
        ) == values, run


def test_the_snapshot_reads_the_chip_without_the_bar() -> None:
    assert '".chip.live"' in live_session.SNAP
    assert ".bar" not in live_session.SNAP


def test_the_snapshot_reads_the_layout() -> None:
    names = [
        '".loading"',
        "dataset.wait",
        '".canvas iframe[srcdoc]"',
        '".band"',
        '".canvas .title"',
    ]
    for name in names:
        assert name in live_session.SNAP, name
    assert re.search(r"Math\.min\([^)]*1600[^)]*900[^)]*\)", live_session.SNAP)
