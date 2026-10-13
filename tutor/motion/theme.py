from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

THEME_PATH = Path(__file__).with_name("theme.json")

Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(gt=0)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Stage(_Model):
    width: Positive
    height: Positive
    min_text: Positive
    min_width_px: Positive


class Rect(_Model):
    x: float
    y: float
    w: Positive
    h: Positive


class Speed(_Model):
    least: Positive
    most: Positive


class Composition(_Model):
    status: str
    new_major_per_step: int
    accent_focus: int
    label_chars: int
    objects_per_region: int
    moves_per_step: int


class WorkCaps(_Model):
    expr_chars: Count
    expr_nodes: Count
    expr_depth: Count
    list_length: Count
    iterate_count: Count
    curve_samples: Count
    surface_samples: Count
    work: Count
    tex_chars: Count


class GeometrySpec(_Model):
    tolerance: float
    slope_tolerance: float
    restore_tolerance: float
    label_gap: float
    leader_distance: float
    motion_samples: int


class CustomLimits(_Model):
    max_code_chars: int = Field(ge=1, le=400)
    max_points: Count
    call_ms: Count
    grid: Count
    max_numbers: Count


class Theme(_Model):
    stage: Stage
    roles: list[str]
    colors: dict[Literal["light", "dark"], dict[str, str]]
    widths: dict[str, float]
    text: dict[str, float]
    spacing: list[float]
    easings: dict[str, list[float]]
    durations: dict[str, float]
    speed: Speed
    boards: dict[str, dict[str, Rect]]
    composition: Composition
    caps: WorkCaps
    geometry: GeometrySpec
    custom: CustomLimits


def load_theme(path: Path = THEME_PATH) -> Theme:
    return Theme.model_validate_json(path.read_text(encoding="ascii"))


THEME = load_theme()
