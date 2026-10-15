import json
import re
from itertools import combinations
from pathlib import Path

import pytest
from pydantic import ValidationError

from tutor.motion.schema import Text
from tutor.motion.theme import THEME, THEME_PATH, Rect, load_theme

ROLES = ["primary", "accent", "muted", "highlight", "warning"]


def inside(region: Rect, width: float, height: float) -> bool:
    return (
        region.x >= 0
        and region.y >= 0
        and region.x + region.w <= width
        and region.y + region.h <= height
    )


def overlap(a: Rect, b: Rect) -> bool:
    return a.x < b.x + b.w and b.x < a.x + a.w and a.y < b.y + b.h and b.y < a.y + a.h


def test_the_stage_is_sixteen_by_nine_and_its_smallest_text_stays_legible() -> None:
    stage = THEME.stage
    assert stage.width * 9 == stage.height * 16
    assert stage.min_text * stage.min_width_px / stage.width >= 12
    assert all(size >= stage.min_text for size in THEME.text.values())


def test_colours_are_roles_with_one_code_per_theme() -> None:
    assert THEME.roles == ROLES
    assert set(THEME.colors) == {"light", "dark"}
    for palette in THEME.colors.values():
        assert set(palette) == {*ROLES, "stage"}
        assert all(re.fullmatch(r"#[0-9a-f]{6}", code) for code in palette.values())


def test_every_motion_family_has_a_duration_and_every_easing_is_a_curve() -> None:
    families = ["enter", "exit", "emphasis", "change", "camera", "compare", "flourish", "stagger"]
    assert set(families) <= set(THEME.durations)
    assert all(THEME.durations[family] > 0 for family in families)
    for curve in THEME.easings.values():
        assert len(curve) == 4
        assert 0 <= curve[0] <= 1 and 0 <= curve[2] <= 1
    assert "standard" in THEME.easings
    assert THEME.speed.least < 1 < THEME.speed.most


def test_every_board_is_one_to_three_regions_inside_the_stage_that_never_overlap() -> None:
    assert {"full", "side", "compare", "strip", "code"} <= set(THEME.boards)
    assert list(THEME.boards["full"]) == ["stage"]
    for regions in THEME.boards.values():
        assert 1 <= len(regions) <= 3
        assert all(inside(r, THEME.stage.width, THEME.stage.height) for r in regions.values())
        assert not any(overlap(a, b) for a, b in combinations(regions.values(), 2))


def test_the_composition_limits_say_where_their_values_come_from() -> None:
    assert "checkpoint E" in THEME.composition.status
    assert THEME.composition.new_major_per_step >= 1
    assert THEME.composition.accent_focus >= 1


def test_the_composition_limits_are_the_rulings_of_checkpoint_e() -> None:
    assert THEME.composition.status.startswith("ruled at checkpoint E")


def test_the_caps_bound_every_kind_of_work() -> None:
    caps = THEME.caps
    assert caps.expr_depth <= 24
    assert caps.list_length <= 32
    assert caps.iterate_count <= 64
    assert caps.work >= caps.expr_nodes * caps.curve_samples


def test_the_escape_hatch_limits_exist(tmp_path: Path) -> None:
    limits = THEME.custom
    assert limits.model_dump() == {
        "max_code_chars": 400,
        "max_points": 2000,
        "call_ms": 50,
        "grid": 9,
        "max_numbers": 200000,
    }
    assert Text(text="x" * limits.max_code_chars).text
    for bad in ({"max_code_chars": 401}, {"max_code_chars": 0}, {"call_ms": 0}):
        data = json.loads(THEME_PATH.read_text())
        data["custom"] |= bad
        path = tmp_path / "theme.json"
        path.write_text(json.dumps(data))
        with pytest.raises(ValidationError):
            load_theme(path)


def test_the_theme_refuses_an_unknown_key(tmp_path: Path) -> None:
    data = json.loads(THEME_PATH.read_text())
    data["palette"] = {}
    path = tmp_path / "theme.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValidationError):
        load_theme(path)


def test_the_file_is_ascii_and_no_colour_code_leaves_the_colours_table() -> None:
    raw = THEME_PATH.read_bytes()
    assert raw.isascii()
    data = json.loads(raw)
    del data["colors"]
    assert "#" not in json.dumps(data)
