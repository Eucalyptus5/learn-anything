import importlib.util
import wave
from pathlib import Path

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


def test_chrome_gets_the_marker(tmp_path: Path) -> None:
    assert live_session.MARKER == "--learn-anything-live-session"
    args = live_session._chrome_args("chrome", tmp_path / "profile", tmp_path / "silent.wav")
    assert args[0] == "chrome"
    assert live_session.MARKER in args
    assert f"--use-file-for-fake-audio-capture={tmp_path / 'silent.wav'}" in args
    assert f"--user-data-dir={tmp_path / 'profile'}" in args
    assert "--headless=new" in args
    assert "--remote-debugging-port=0" in args
