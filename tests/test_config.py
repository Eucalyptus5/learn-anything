import logging
import traceback
from pathlib import Path

import httpx2
import openai
import pytest
from pydantic import SecretStr, ValidationError

from tutor.config import Settings
from tutor.motion.builder import builder_settings, prompt_hash

REPO_ROOT = Path(__file__).resolve().parent.parent
FAKE_BASE = "https://reasoning.invalid/v1"
FAKE_KEY = "sk-test-not-a-real-key"


def _write(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(body)
    return path


def _unauthorized(request: httpx2.Request) -> httpx2.Response:
    assert request.headers["authorization"] == f"Bearer {FAKE_KEY}"
    return httpx2.Response(
        401, json={"error": {"message": "invalid key", "type": "invalid_request"}}
    )


async def _rejected_call(tmp_path: Path) -> openai.AuthenticationError:
    path = _write(
        tmp_path, "canary.env", f"REASONING_API_BASE={FAKE_BASE}\nREASONING_API_KEY={FAKE_KEY}\n"
    )
    cfg = Settings(_env_file=path)
    client = openai.AsyncOpenAI(
        api_key=cfg.reasoning_api_key.get_secret_value(),
        base_url=cfg.reasoning_api_base,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_unauthorized)),
        max_retries=0,
    )
    try:
        with pytest.raises(openai.AuthenticationError) as caught:
            await client.chat.completions.create(
                model=cfg.reasoning_model,
                messages=[{"role": "user", "content": "explain the pool"}],
                max_tokens=cfg.reasoning_max_tokens,
            )
    finally:
        await client.close()
    return caught.value


def test_reads_env_file(tmp_path: Path) -> None:
    path = _write(
        tmp_path, "full.env", f"REASONING_API_BASE={FAKE_BASE}\nREASONING_API_KEY={FAKE_KEY}\n"
    )

    cfg = Settings(_env_file=path)

    assert cfg.reasoning_api_base == FAKE_BASE
    assert isinstance(cfg.reasoning_api_key, SecretStr)
    assert cfg.reasoning_api_key.get_secret_value() == FAKE_KEY


def test_api_base_defaults_to_meta_when_the_env_file_sets_only_the_key(tmp_path: Path) -> None:
    path = _write(tmp_path, "key_only.env", f"REASONING_API_KEY={FAKE_KEY}\n")

    cfg = Settings(_env_file=path)

    assert cfg.reasoning_api_base == "https://api.meta.ai/v1"


def test_blank_or_missing_key_raises(tmp_path: Path) -> None:
    blank = _write(tmp_path, "blank.env", f"REASONING_API_BASE={FAKE_BASE}\nREASONING_API_KEY=\n")
    absent = _write(tmp_path, "absent.env", f"REASONING_API_BASE={FAKE_BASE}\n")

    with pytest.raises(ValidationError):
        Settings(_env_file=blank)

    with pytest.raises(ValidationError):
        Settings(_env_file=absent)


def test_shipped_template_does_not_validate() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=REPO_ROOT / ".env.example")


def _filled_template(tmp_path: Path) -> Path:
    template = (REPO_ROOT / ".env.example").read_text()
    filled = template.replace("REASONING_API_KEY=\n", f"REASONING_API_KEY={FAKE_KEY}\n")
    return _write(tmp_path, "filled.env", filled)


def test_filled_template_yields_defaults(tmp_path: Path) -> None:
    cfg = Settings(_env_file=_filled_template(tmp_path))

    assert cfg.reasoning_api_base == "https://api.meta.ai/v1"
    assert cfg.reasoning_model == "muse-spark-1.3-contributor"
    assert cfg.reasoning_effort == "minimal"
    assert cfg.reasoning_max_tokens == 2000
    assert cfg.history_turns == 10
    assert cfg.scene_model == "muse-spark-1.3-contributor"
    assert cfg.scene_effort == "minimal"
    assert cfg.scene_max_tokens == 128000
    assert cfg.scene_timeout_s == 180.0
    assert cfg.planner_model == "muse-spark-1.3-contributor"
    assert cfg.planner_effort == "high"
    assert cfg.reading_effort == "medium"
    assert cfg.planner_max_tokens == 33000
    assert cfg.planner_timeout_s == 360.0
    assert cfg.signaling_port == 8080


def test_builder_settings_are_the_gate_two_configuration(tmp_path: Path) -> None:
    settings = builder_settings(Settings(_env_file=_filled_template(tmp_path)))

    assert (
        settings.model,
        settings.effort,
        settings.max_tokens,
        settings.rounds,
        settings.timeout_s,
    ) == ("muse-spark-1.3-contributor", "minimal", 128000, 12, 180.0)
    assert prompt_hash() == "50c1e9020b43ee9f97eafdb9d38e555aaff0aa537ab30418b7e2c073e00187d7"


def test_scene_rounds_defaults_and_bounds(tmp_path: Path) -> None:
    key = f"REASONING_API_KEY={FAKE_KEY}\n"
    cfg = Settings(_env_file=_write(tmp_path, "rounds.env", key))

    assert cfg.scene_rounds == 12
    assert cfg.scene_model == "muse-spark-1.3-contributor"
    assert cfg.scene_max_tokens == 128000
    for rounds in (0, 41):
        with pytest.raises(ValidationError):
            Settings(_env_file=_write(tmp_path, f"r{rounds}.env", f"{key}SCENE_ROUNDS={rounds}\n"))


def test_scene_effort_comes_from_the_env_file(tmp_path: Path) -> None:
    body = f"REASONING_API_KEY={FAKE_KEY}\nSCENE_EFFORT=high\n"

    cfg = Settings(_env_file=_write(tmp_path, "effort.env", body))

    assert cfg.scene_effort == "high"


def test_the_look_settings_have_their_defaults(tmp_path: Path) -> None:
    cfg = Settings(_env_file=_write(tmp_path, "look.env", f"REASONING_API_KEY={FAKE_KEY}\n"))

    assert cfg.look_timeout_s == 120.0
    assert cfg.look_dir == "scratch/look"
    assert cfg.look_chrome == "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def test_state_dir_defaults_to_the_repo_state_folder(tmp_path: Path) -> None:
    cfg = Settings(_env_file=_write(tmp_path, "state.env", f"REASONING_API_KEY={FAKE_KEY}\n"))

    assert cfg.state_dir == REPO_ROOT / "state"


def test_the_map_and_scorer_calls_have_their_own_limits(tmp_path: Path) -> None:
    cfg = Settings(_env_file=_write(tmp_path, "limits.env", f"REASONING_API_KEY={FAKE_KEY}\n"))

    assert (cfg.map_max_tokens, cfg.map_timeout_s) == (42000, 450.0)
    assert (cfg.scorer_max_tokens, cfg.scorer_timeout_s) == (5000, 60.0)
    for line in (
        "MAP_MAX_TOKENS=0",
        "MAP_TIMEOUT_S=0",
        "SCORER_MAX_TOKENS=0",
        "SCORER_TIMEOUT_S=0",
    ):
        body = f"REASONING_API_KEY={FAKE_KEY}\n{line}\n"
        with pytest.raises(ValidationError):
            Settings(_env_file=_write(tmp_path, "zero.env", body))


def test_a_zero_look_timeout_is_refused(tmp_path: Path) -> None:
    body = f"REASONING_API_KEY={FAKE_KEY}\nLOOK_TIMEOUT_S=0\n"

    with pytest.raises(ValidationError):
        Settings(_env_file=_write(tmp_path, "zero.env", body))


async def test_key_absent_from_the_error_text(tmp_path: Path) -> None:
    exc = await _rejected_call(tmp_path)

    assert FAKE_KEY not in str(exc)
    assert FAKE_KEY not in repr(exc)


async def test_key_absent_from_the_traceback(tmp_path: Path) -> None:
    exc = await _rejected_call(tmp_path)

    formatted = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))

    assert FAKE_KEY not in formatted


async def test_key_absent_from_debug_logs(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    await _rejected_call(tmp_path)

    assert FAKE_KEY not in caplog.text


def test_the_planner_keeps_high_effort(tmp_path: Path) -> None:
    cfg = Settings(_env_file=_filled_template(tmp_path))

    assert cfg.planner_effort == "high"
    assert "# PLANNER_EFFORT=high" in (REPO_ROOT / ".env.example").read_text().splitlines()


def test_the_reading_effort_is_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    template = _filled_template(tmp_path)

    assert Settings(_env_file=template).reading_effort == "medium"
    assert "# READING_EFFORT=medium" in (REPO_ROOT / ".env.example").read_text().splitlines()
    monkeypatch.setenv("READING_EFFORT", "low")
    cfg = Settings(_env_file=template)
    assert (cfg.reading_effort, cfg.planner_effort) == ("low", "high")


def test_the_template_states_the_scene_timeout_default() -> None:
    assert "# SCENE_TIMEOUT_S=180" in (REPO_ROOT / ".env.example").read_text().splitlines()


def test_the_template_states_the_map_and_planner_timeout_defaults() -> None:
    lines = (REPO_ROOT / ".env.example").read_text().splitlines()

    assert "# MAP_TIMEOUT_S=450" in lines
    assert "# PLANNER_TIMEOUT_S=360" in lines


def test_captions_are_off_unless_the_env_file_turns_them_on(tmp_path: Path) -> None:
    key = f"REASONING_API_KEY={FAKE_KEY}\n"

    assert Settings(_env_file=_write(tmp_path, "off.env", key)).save_captions is False
    assert Settings(_env_file=_filled_template(tmp_path)).save_captions is False
    assert Settings(_env_file=_write(tmp_path, "on.env", f"{key}SAVE_CAPTIONS=1\n")).save_captions
    assert "# SAVE_CAPTIONS=0" in (REPO_ROOT / ".env.example").read_text().splitlines()


def test_seeded_maps_is_off_unless_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REASONING_API_KEY", FAKE_KEY)
    monkeypatch.delenv("SEEDED_MAPS", raising=False)

    assert Settings(_env_file=None).seeded_maps is False
    monkeypatch.setenv("SEEDED_MAPS", "1")
    assert Settings(_env_file=None).seeded_maps is True
    assert "# SEEDED_MAPS=0" in (REPO_ROOT / ".env.example").read_text().splitlines()


def test_lesson_path_defaults_to_planned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REASONING_API_KEY", FAKE_KEY)
    for name in ("LESSON_PATH", "DIRECT_MODEL", "DIRECT_EFFORT", "DIRECT_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)

    cfg = Settings(_env_file=None)

    assert cfg.lesson_path == "planned"
    assert (cfg.direct_model, cfg.direct_effort, cfg.direct_max_tokens) == (
        "muse-ember-1.0",
        "medium",
        12000,
    )
    lines = (REPO_ROOT / ".env.example").read_text().splitlines()
    for line in (
        "# LESSON_PATH=planned",
        "# DIRECT_MODEL=muse-ember-1.0",
        "# DIRECT_EFFORT=medium",
        "# DIRECT_MAX_TOKENS=12000",
    ):
        assert line in lines
    monkeypatch.setenv("LESSON_PATH", "direct")
    assert Settings(_env_file=None).lesson_path == "direct"
    monkeypatch.setenv("LESSON_PATH", "fast")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    monkeypatch.setenv("LESSON_PATH", "direct")
    monkeypatch.setenv("DIRECT_MAX_TOKENS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
