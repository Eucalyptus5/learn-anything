from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    reasoning_api_base: str = Field(default="https://api.meta.ai/v1", min_length=1)
    reasoning_api_key: SecretStr = Field(min_length=1)
    log_level: str = "INFO"
    reasoning_model: str = "muse-spark-1.3-contributor"
    reasoning_effort: str = "minimal"
    reasoning_max_tokens: int = 2000
    history_turns: int = Field(default=10, ge=0)
    scene_model: str = "muse-spark-1.3-contributor"
    scene_effort: str = "minimal"
    scene_max_tokens: int = Field(default=128000, gt=0)
    scene_timeout_s: float = Field(default=180.0, gt=0)
    scene_rounds: int = Field(default=12, ge=1, le=40)
    planner_model: str = "muse-spark-1.3-contributor"
    planner_effort: str = "high"
    reading_effort: str = "medium"
    planner_max_tokens: int = Field(default=33000, gt=0)
    planner_timeout_s: float = Field(default=360.0, gt=0)
    map_max_tokens: int = Field(default=42000, gt=0)
    map_timeout_s: float = Field(default=450.0, gt=0)
    scorer_max_tokens: int = Field(default=5000, gt=0)
    scorer_timeout_s: float = Field(default=60.0, gt=0)
    lesson_path: Literal["planned", "direct"] = "planned"
    direct_model: str = "muse-ember-1.0"
    direct_effort: str = "medium"
    direct_max_tokens: int = Field(default=12000, gt=0)
    signaling_port: int = 8080
    look_chrome: str = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    look_timeout_s: float = Field(default=120.0, gt=0)
    look_dir: str = "scratch/look"
    state_dir: Path = Path(__file__).resolve().parent.parent / "state"
    save_captions: bool = False
    seeded_maps: bool = False


@lru_cache(maxsize=1)
def settings() -> Settings:
    return Settings()
