import asyncio
import hashlib
import json
import logging
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest

from tests.motion_fakes import AX_BOX, CARDS, DESCENT, TINY, TINY3, FakeLook, box, report
from tests.test_check import CODE, CUSTOM_SCENE
from tests.test_geometry import (
    MOVED,
    ON_ORD,
    S0,
    STACKED,
    STACKED_SHOWN,
    STALE,
    moved_end,
    said,
    stacked_end,
)
from tutor.motion import admit as admit_module
from tutor.motion.admit import (
    Cause,
    Rejection,
    admission_problems,
    admit,
    look_samples,
    say_problems,
    short_of_brief,
)
from tutor.motion.catalogue import CATALOGUE, Catalogue
from tutor.motion.check import compile_scene
from tutor.motion.geometry import geometry_problems
from tutor.motion.language import parse_script
from tutor.motion.look import LookConfig, LookResult, LookSamples
from tutor.motion.report import AxesFrame, LayoutReport, Point, Positions
from tutor.motion.schema import CustomTable, SceneData, Script
from tutor.motion.theme import THEME

AX = ("axes", "stage", AX_BOX)
F = ("plot", "stage", box(500, 160, 600, 540))
P = ("point", "stage", box(940, 555, 20, 20))
SAY = ("The axes and the bowl.", "The start point.")
FRAME = {"ax": AxesFrame(origin=(800, 700), scale=(100, 60))}
BOWL = [(800.0 + 100 * x, 700.0 - 60 * x * x) for x in range(-2, 3)]
SEEN = Positions(axes=FRAME, points={}, segments={}, curves={"f": BOWL})
AT_P = Positions(axes=FRAME, points={"p": (950, 565)}, segments={}, curves={"f": BOWL})
SHOWN = {"ax": AX, "f": F, "p": P}
ENDS = [report(1, {"ax": AX, "f": F}, positions=SEEN), report(2, SHOWN, positions=AT_P)]
LIVE = "lr = dial 0.5 range 0.1..0.9 live\n" + TINY.replace("at 1.5", 'at "1 + lr"')
STROKE = {"kind": "stroke", "role": "primary", "points": [[0, 0], [4, 1]]}
TABLE = CustomTable(dials=["t", "a"], grid=[[0.0, 1.0], [0.0, 2.0]], frames=[[STROKE]] * 4)
WAVE_END = [report(1, {"wave": ("custom", "stage", box(400, 300, 400, 200))})]
SAY_ONE = ["The wave."]
ROOT = Path(__file__).resolve().parent.parent
QUEUES = r"""board compare
g = graph nodes [A, B, C, D] edges [(A, B), (A, C), (B, D), (C, D)] label "graph" in left
q = queue items [A] label "queue" in right
v = queue items [A] label "visited" below q
k = dial 0 range 0..4 by 1
skip = label "skip: D already visited" on g
done = math "\text{visit order A, B, C, D complete}" below v
step 1: draw g; draw q; draw v then visit g, A
step 2: dequeue q then visit g, B; enqueue q, B; enqueue v, B then visit g, C; enqueue q, C; enqueue v, C then turn k to 1
step 3: dequeue q then visit g, D; enqueue q, D; enqueue v, D then turn k to 2
step 4: dequeue q then write skip then turn k to 3
step 5: dequeue q then write done then turn k to 4
"""


def parsed(text: str) -> Script:
    script = parse_script(text)
    assert isinstance(script, Script), script
    return script


def config(tmp_path: Path) -> LookConfig:
    return LookConfig(chrome="/nonexistent/chrome", timeout_s=30, out=tmp_path)


def scene_of(text: str) -> SceneData:
    scene, problems = compile_scene(parsed(text), CARDS, THEME)
    assert scene is not None, problems
    return scene


async def admitted(
    tmp_path: Path,
    fake: FakeLook,
    text: str = TINY,
    say: tuple[str, ...] = SAY,
    previous: SceneData | None = None,
    catalogue: Catalogue = CARDS,
    **options: int,
) -> SceneData | Rejection:
    return await admit(
        parsed(text),
        list(say),
        previous,
        config=config(tmp_path),
        catalogue=catalogue,
        theme=THEME,
        look_fn=fake,
        **options,
    )


def rejected(result: SceneData | Rejection, item: int) -> str:
    assert isinstance(result, Rejection), result
    assert result.item == item, result.render()
    return result.render()


async def test_a_scene_that_passes_every_item_is_admitted_as_its_data(tmp_path: Path) -> None:
    fake = FakeLook(ENDS)
    result = await admitted(tmp_path, fake)
    assert isinstance(result, SceneData), result
    assert [o.name for o in result.objects] == ["ax", "f", "p"]
    assert [asked.motion for asked in fake.asked] == [THEME.geometry.motion_samples]


async def test_item_1_a_script_the_check_refuses(tmp_path: Path) -> None:
    result = await admitted(tmp_path, FakeLook(ENDS), text=TINY.replace("pop p", "dance p"))
    assert "dance" in rejected(result, 1)


async def test_item_1_a_scene_short_of_its_brief(tmp_path: Path) -> None:
    fake = FakeLook(ENDS)
    result = await admitted(tmp_path, fake, steps=3)
    assert isinstance(result, Rejection), result
    assert result.item == 1
    assert result.problems == [
        (
            "the brief plans 3 steps and the script has 2; "
            "write one step per planned step, then one say line per step"
        )
    ]
    assert fake.asked == []


async def test_a_scene_at_or_over_its_brief_count_is_judged_as_before(tmp_path: Path) -> None:
    for options in [{"steps": 2}, {"steps": 1}, {}]:
        fake = FakeLook(ENDS)
        result = await admitted(tmp_path, fake, **options)
        assert isinstance(result, SceneData), (options, result)
        assert len(fake.asked) == 1


def test_short_of_brief_names_both_counts() -> None:
    assert short_of_brief(3, 5) == (
        "the brief plans 5 steps and the script has 3; "
        "write one step per planned step, then one say line per step"
    )
    assert [short_of_brief(5, 5), short_of_brief(5, 3), short_of_brief(3, None)] == [None] * 3


async def test_item_3_the_say_lines_number_the_steps(tmp_path: Path) -> None:
    rejected(await admitted(tmp_path, FakeLook(ENDS), say=SAY[:1]), 3)


async def test_say_problems_are_item_3s_list(tmp_path: Path) -> None:
    count = "there are 2 say lines for 3 steps; write one say line per step"

    assert say_problems(["a", "b"], 3) == [count]
    assert say_problems(["a", "b", "c"], 3) == []
    result = await admitted(tmp_path, FakeLook(ENDS), text=TINY3, say=("a", "b"))
    assert result == Rejection(item=3, problems=[count])


async def test_item_3_a_say_line_that_names_a_path_is_refused_before_the_look(
    tmp_path: Path,
) -> None:
    fake = FakeLook(ENDS)
    result = await admitted(tmp_path, fake, say=(SAY[0], "Open tutor/motion/admit.py here."))
    rejected(result, 3)
    assert fake.asked == []


async def test_item_6_no_custom_piece_in_a_learner_scene(tmp_path: Path) -> None:
    fake = FakeLook(WAVE_END)
    say = tuple(SAY_ONE)
    cards = CARDS.with_custom()
    rejected(await admitted(tmp_path, fake, text=CUSTOM_SCENE, say=say, catalogue=cards), 6)
    assert fake.asked == []


async def custom_admit(
    tmp_path: Path, allow_custom: bool, tables: dict[str, CustomTable] | None = None
) -> SceneData | Rejection:
    return await admit(
        parsed(CUSTOM_SCENE),
        SAY_ONE,
        None,
        config=config(tmp_path),
        catalogue=CARDS.with_custom(),
        theme=THEME,
        look_fn=FakeLook(WAVE_END, tables={"wave": TABLE} if tables is None else tables),
        allow_custom=allow_custom,
    )


async def test_admission_refuses_a_custom_piece_unless_allowed(tmp_path: Path) -> None:
    assert "wave" in rejected(await custom_admit(tmp_path, False), 6)
    result = await custom_admit(tmp_path, True)
    assert isinstance(result, SceneData), result
    assert result.experimental
    assert [piece.name for piece in result.custom] == ["wave"]
    assert result.custom[0].table == TABLE


async def test_an_allowed_custom_piece_without_its_table_is_refused(tmp_path: Path) -> None:
    assert "wave" in rejected(await custom_admit(tmp_path, True, tables={}), 6)


async def test_custom_code_is_stored_as_text_and_round_trips_unchanged(tmp_path: Path) -> None:
    result = await custom_admit(tmp_path, True)
    assert isinstance(result, SceneData), result
    assert result.custom[0].code == CODE
    again = SceneData.model_validate(result.model_dump(mode="json"))
    assert again.custom[0].code == CODE
    assert again == result


async def test_every_custom_use_is_logged_without_its_code(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    assert isinstance(await custom_admit(tmp_path, True), SceneData)
    used = [r.getMessage() for r in caplog.records if "custom.used" in r.getMessage()]
    digest = hashlib.sha256(CODE.encode()).hexdigest()
    assert used == [f"custom.used sha256={digest} chars={len(CODE)}"]
    assert not any(CODE in r.getMessage() for r in caplog.records)


async def test_keep_needs_a_previous_scene_that_has_the_name(tmp_path: Path) -> None:
    kept = "keep ax from previous\n" + TINY
    rejected(await admitted(tmp_path, FakeLook(ENDS), text=kept), 1)
    previous = scene_of(TINY)
    result = await admitted(tmp_path, FakeLook(ENDS), text=kept, previous=previous)
    assert isinstance(result, SceneData), result
    first = previous.model_copy(update={"objects": previous.objects[:1]})
    keep_f = "keep f from previous\n" + TINY
    rejected(await admitted(tmp_path, FakeLook(ENDS), text=keep_f, previous=first), 1)


async def test_a_look_check_that_fails_rejects_under_item_2(tmp_path: Path) -> None:
    fake = FakeLook([], errors=["the look check timed out after 120s"])
    assert "timed out" in rejected(await admitted(tmp_path, fake), 2)


REFUSED = "layout: region side holds 1 objects, smallest text 21.5"
MATH = r"""board side
ax = axes x -3..3 y 0..9
f = plot "x^2" on ax
m = math "x_{k+1} = x_k - \eta f'(x_k) + \frac{1}{2} \eta^2 f''(x_k)" in side
step 1: draw ax; draw f
step 2: write m"""
MATH_LINE = 4
WRITE_LINE = 6
DRAWN = {"ax": AX, "f": F}


def refused(end: LayoutReport, failed: str | None = REFUSED) -> LayoutReport:
    return end.model_copy(update={"failed": failed})


async def test_a_step_the_runtime_refused_rejects_naming_its_line_and_object(
    tmp_path: Path,
) -> None:
    first = report(1, DRAWN, board="side")
    fake = FakeLook([first, refused(report(1, DRAWN, board="side"))])
    result = await admitted(tmp_path, fake, text=MATH, catalogue=CATALOGUE)

    rejected(result, 2)
    assert isinstance(result, Rejection)
    named = [p for p in result.problems if p.startswith(f"error, line {WRITE_LINE}, column 1:")]
    assert len(named) == 1, result.render()
    assert named[0].startswith(f"error, line {WRITE_LINE}, column 1: step 2 does not play")
    assert REFUSED in named[0]
    assert f"m (line {MATH_LINE})" in named[0]
    assert "another region" in named[0]
    assert named[0].endswith("or a later step")
    assert [(c.code, c.step, c.region) for c in result.causes] == [("crowded", 2, "side")]


async def test_a_step_rolled_back_without_a_reason_rejects(tmp_path: Path) -> None:
    first = report(1, DRAWN, board="side")
    fake = FakeLook([first, report(1, DRAWN, board="side")])
    result = await admitted(tmp_path, fake, text=MATH, catalogue=CATALOGUE)

    assert "the runtime rolled it back to step 1" in rejected(result, 2)


async def test_a_refused_load_rejects_naming_the_objects_in_its_region(tmp_path: Path) -> None:
    opening = refused(report(0, {}, board="side"))
    fake = FakeLook([], opening=opening)
    result = await admitted(tmp_path, fake, text=MATH, catalogue=CATALOGUE)

    text = rejected(result, 2)
    assert f"error, line {MATH_LINE}, column 1: the scene does not load" in text
    assert REFUSED in text
    assert f"m (line {MATH_LINE})" in text
    assert "no end for step" not in text


async def test_item_4_show_must_equal_play_through(tmp_path: Path) -> None:
    moved = report(2, SHOWN | {"p": ("point", "stage", box(960, 555, 20, 20))}, positions=AT_P)
    result = await admitted(tmp_path, FakeLook(ENDS, restore=[ENDS[0], moved]))
    assert "show(2) and play(1..2) differ" in rejected(result, 4)


async def test_item_4_dial_snapshots_must_match(tmp_path: Path) -> None:
    turned = report(2, SHOWN, positions=AT_P, dials={"p.opacity": 0.5})
    rejected(await admitted(tmp_path, FakeLook(ENDS, restore=[ENDS[0], turned])), 4)


async def test_restore_compares_a_missing_smallest_text(tmp_path: Path) -> None:
    blank = [
        report(1, {"ax": AX, "f": F}, positions=SEEN, smallest=None),
        report(2, SHOWN, positions=AT_P, smallest=None),
    ]
    result = await admitted(tmp_path, FakeLook(blank))
    assert isinstance(result, SceneData), result
    ends = [ENDS[0], report(2, SHOWN, positions=AT_P, smallest=24)]
    restore = [ENDS[0], report(2, SHOWN, positions=AT_P, smallest=None)]
    assert "smallest text" in rejected(await admitted(tmp_path, FakeLook(ends, restore=restore)), 4)


@pytest.mark.parametrize(
    "end",
    [
        report(2, SHOWN, positions=AT_P, crowding=1.2),
        report(2, SHOWN, positions=AT_P, smallest=THEME.stage.min_text - 1),
        report(2, {"ax": AX, "f": F}, positions=SEEN),
    ],
    ids=["crowding", "small_text", "no_change"],
)
async def test_item_2_crowding_small_text_and_a_step_that_changes_nothing(
    tmp_path: Path, end: LayoutReport
) -> None:
    rejected(await admitted(tmp_path, FakeLook([ENDS[0], end])), 2)


async def test_a_flourish_seen_mid_step_is_a_visible_change(tmp_path: Path) -> None:
    still = report(2, {"ax": AX, "f": F}, positions=SEEN)
    pulsing = {"ax": AX, "f": ("plot", "stage", box(495, 155, 610, 550))}
    mid = report(2, pulsing, progress=0.5, settled=False, positions=SEEN)
    fake = FakeLook([ENDS[0], still], samples=[[], [mid]])
    result = await admitted(tmp_path, fake, text=TINY.replace("pop p", "pulse f"))
    assert isinstance(result, SceneData), result


async def test_item_5_geometry_across_the_samples(tmp_path: Path) -> None:
    off = Positions(axes=FRAME, points={"p": (950, 500)}, segments={}, curves={})
    sample = report(2, SHOWN, progress=0.5, settled=False, positions=off)
    rejected(await admitted(tmp_path, FakeLook(ENDS, samples=[[], [sample]])), 5)


async def test_item_5_a_sample_without_positions_rejects(tmp_path: Path) -> None:
    sample = report(2, SHOWN, progress=0.5, settled=False)
    result = await admitted(tmp_path, FakeLook(ENDS, samples=[[], [sample]]))
    assert "no positions reported at step 2, progress 0.50" in rejected(result, 5)


def stale_look() -> FakeLook:
    ends = [moved_end(1, said("p", S0)), moved_end(2, said("p", S0))]
    return FakeLook(ends, opening=report(0, {}, board="side"))


async def test_item_5_a_stale_label(tmp_path: Path) -> None:
    scene, _ = compile_scene(parsed(MOVED), CATALOGUE, THEME)
    assert scene is not None
    samples = look_samples(scene, CATALOGUE, THEME)
    result = await stale_look()(scene, samples=samples, config=config(tmp_path))

    rejection, _ = admission_problems(scene, samples, result, THEME)

    assert isinstance(rejection, Rejection) and rejection.item == 5
    assert rejection.problems == [f"error, line 9, column 0: {STALE}"]
    geometry = geometry_problems(scene, [step.end for step in result.steps])
    assert "label_value" not in [problem.code for problem in geometry]


def test_item_7_each_live_dial_at_its_ends_and_middle_and_room_made() -> None:
    samples = look_samples(scene_of(DESCENT), CARDS, THEME)
    variants = samples.variants
    assert [variant.name for variant in variants] == ["lr low", "lr middle", "lr high", "room"]
    assert [variant.dials for variant in variants[:3]] == [{"lr": 0.05}, {"lr": 0.475}, {"lr": 0.9}]
    room = variants[3].room
    assert room is not None
    assert room.kind == "math"


async def test_item_7_a_variant_that_crowds_the_stage_rejects(tmp_path: Path) -> None:
    crowded = report(1, {"ax": AX, "f": F}, positions=SEEN, crowding=1.4)
    fake = FakeLook(ENDS, variant_ends={"lr high": [crowded, ENDS[1]]})
    assert "lr high" in rejected(await admitted(tmp_path, fake, text=LIVE), 7)


async def test_item_7_a_failed_room_draw_warns_until_room_is_made(tmp_path: Path) -> None:
    failed = ENDS[1].model_copy(update={"failed": "no room in stage"})
    fake = FakeLook(ENDS, variant_ends={"room": [ENDS[0], failed]})
    result = await admitted(tmp_path, fake)
    assert isinstance(result, SceneData), result


async def test_item_7_a_failed_live_dial_variant_rejects(tmp_path: Path) -> None:
    failed = ENDS[1].model_copy(update={"failed": "the joint check refused lr 0.9"})
    fake = FakeLook(ENDS, variant_ends={"lr high": [ENDS[0], failed]})
    assert "lr high" in rejected(await admitted(tmp_path, fake, text=LIVE), 7)


async def test_the_python_steps_run_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    on_main: list[bool] = []
    real = admit_module.geometry_problems

    def spy(*args: Any, **kwargs: Any) -> Any:
        on_main.append(threading.current_thread() is threading.main_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(admit_module, "geometry_problems", spy)
    assert isinstance(await admitted(tmp_path, FakeLook(ENDS)), SceneData)
    assert on_main
    assert not any(on_main)


def test_a_rejection_renders_its_item_and_problems() -> None:
    rejection = Rejection(
        item=4, problems=["show(2) and play(1..2) differ: p box x 960.0 against 940.0"]
    )
    assert rejection.render() == (
        "Admission item 4 (restore) failed:\n"
        "- show(2) and play(1..2) differ: p box x 960.0 against 940.0"
    )


async def test_a_rejection_lists_each_problem_once(tmp_path: Path) -> None:
    past = report(2, SHOWN | {"p": ("point", "stage", box(1546, 555, 20, 20))}, positions=AT_P)
    fake = FakeLook([ENDS[0], past], samples=[[], [past]])
    result = await admitted(tmp_path, fake)
    problem = "p reaches 30.0 past region stage at step 2, progress 1.00"

    assert rejected(result, 5).count(problem) == 1


async def test_a_dial_variant_names_the_value_it_broke_at(tmp_path: Path) -> None:
    crowded = report(1, {"ax": AX, "f": F}, positions=SEEN, crowding=1.4)
    fake = FakeLook(ENDS, variant_ends={"lr high": [crowded, ENDS[1]]})
    result = await admitted(tmp_path, fake, text=LIVE)

    assert "lr high (lr at 0.9): " in rejected(result, 7)
    assert isinstance(result, Rejection)
    advice = result.problems[-1]
    assert advice.startswith("lr may reach 0.9 while the scene plays; ")
    assert result.problems.count(advice) == 1


async def test_the_may_reach_line_asks_for_room(tmp_path: Path) -> None:
    crowded = report(1, {"ax": AX, "f": F}, positions=SEEN, crowding=1.4)
    fake = FakeLook(ENDS, variant_ends={"lr high": [crowded, ENDS[1]]})
    result = await admitted(tmp_path, fake, text=LIVE)

    rejected(result, 7)
    assert isinstance(result, Rejection)
    assert result.problems[-1] == (
        "lr may reach 0.9 while the scene plays; widen what it moves along so every value stays "
        "inside its region, and keep the range the brief asks for"
    )


async def test_admission_problems_judges_one_look_result(tmp_path: Path) -> None:
    scene = scene_of(TINY)
    samples = look_samples(scene, CARDS, THEME)
    passed = await FakeLook(ENDS)(scene, samples=samples, config=config(tmp_path))
    moved = report(2, SHOWN | {"p": ("point", "stage", box(960, 555, 20, 20))}, positions=AT_P)
    restore = FakeLook(ENDS, restore=[ENDS[0], moved])
    broken = await restore(scene, samples=samples, config=config(tmp_path))

    assert admission_problems(scene, samples, passed, THEME) == (None, [])
    rejection, warnings = admission_problems(scene, samples, broken, THEME)
    assert isinstance(rejection, Rejection) and rejection.item == 4
    assert warnings == []


WIDE = {"ax": AxesFrame(origin=(100, 700), scale=(200, 100))}
SIDE = "board side\n" + TINY
REACH = """lr = dial 0.5 range 0.1..1 live
ax = axes x 0..2.5 y 0..5 in stage
f = plot "x^2" on ax
p0 = point on f at 2
p = point on f at "2 - 4*lr"
step 1: draw ax; draw f
step 2: pop p0
step 3: pop p"""
SETTLED = """ax = axes x 0..2.5 y 0..9 in stage
f = plot "x^2" on ax
p0 = point on f at 2
p = point on f at 2.4
step 1: draw ax; draw f
step 2: pop p0; pop p"""


def stage(x: float, y: float) -> Point:
    return (100 + 200 * x, 700 - 100 * y)


def dot(at: Point) -> tuple[str, str, Any]:
    return ("point", "stage", box(at[0] - 10, at[1] - 10, 20, 20))


def wide(points: dict[str, Point]) -> Positions:
    return Positions(axes=WIDE, points=points, segments={}, curves={})


def crowded(end: LayoutReport, **crowding: float) -> LayoutReport:
    regions = [each.model_copy(update={"crowding": crowding[each.name]}) for each in end.regions]
    return end.model_copy(update={"regions": regions})


def causes(result: SceneData | Rejection, item: int) -> list[Cause]:
    rejected(result, item)
    assert isinstance(result, Rejection)
    return result.causes


async def test_a_crowded_end_carries_its_region_and_step(tmp_path: Path) -> None:
    first = crowded(
        report(1, {"ax": AX, "f": F}, board="side", positions=SEEN), stage=0.9, side=0.5
    )
    second = crowded(report(2, SHOWN, board="side", positions=AT_P), stage=1.2, side=0.4)
    result = await admitted(tmp_path, FakeLook([first, second]), text=SIDE)

    assert causes(result, 2) == [
        Cause(code="crowded", step=2, region="stage", crowding={"stage": 1.2, "side": 0.5})
    ]


async def test_a_restore_difference_carries_its_step_and_most_crowded_region(
    tmp_path: Path,
) -> None:
    first = report(1, {"ax": AX, "f": F}, board="side", positions=SEEN)
    end = report(2, SHOWN, board="side", positions=AT_P, dials={"ax.drawn": 1.0})
    second = crowded(end, stage=0.8, side=1.41)
    show = second.model_copy(update={"dials": {"ax.drawn": 0.5}})
    result = await admitted(tmp_path, FakeLook([first, second], restore=[first, show]), text=SIDE)

    assert causes(result, 4) == [
        Cause(code="restore", step=2, region="side", crowding={"stage": 0.8, "side": 1.41})
    ]


async def test_a_variant_point_off_its_axes_carries_the_reach(tmp_path: Path) -> None:
    drawn = {"ax": AX, "f": F}
    p0 = {"p0": stage(2, 4)}
    ends = [
        report(1, drawn, positions=wide({})),
        report(2, drawn | {"p0": dot(p0["p0"])}, positions=wide(p0)),
        report(
            3,
            drawn | {"p0": dot(p0["p0"]), "p": dot(stage(0, 0))},
            positions=wide(p0 | {"p": stage(0, 0)}),
        ),
    ]
    off = p0 | {"p": stage(-2, 4)}
    high = report(
        3, drawn | {"p0": dot(p0["p0"]), "p": dot(off["p"])}, dials={"lr": 1.0}, positions=wide(off)
    )
    fake = FakeLook(ends, variant_ends={"lr high": [ends[0], ends[1], high]})
    result = await admitted(tmp_path, fake, text=REACH, say=("One.", "Two.", "Three."))

    rendered = rejected(result, 7)
    assert "p reaches" in rendered and "past region stage" in rendered
    [cause] = causes(result, 7)
    assert (cause.code, cause.axes, cause.step, cause.dial, cause.value) == (
        "off_axes",
        "ax",
        3,
        "lr",
        1.0,
    )
    assert cause.reach.keys() == {"x"}
    assert cause.reach["x"] == pytest.approx((-2.0, 2.0), abs=1e-9)


async def test_a_settled_point_off_its_axes_is_a_cause_without_a_dial(tmp_path: Path) -> None:
    drawn = {"ax": AX, "f": F}
    points = {"p0": stage(2, 4), "p": stage(3, 4)}
    ends = [
        report(1, drawn, positions=wide({})),
        report(2, drawn | {name: dot(at) for name, at in points.items()}, positions=wide(points)),
    ]
    result = await admitted(tmp_path, FakeLook(ends), text=SETTLED)

    [cause] = causes(result, 5)
    assert (cause.code, cause.axes, cause.step, cause.dial, cause.value) == (
        "off_axes",
        "ax",
        2,
        None,
        None,
    )
    assert cause.reach["x"] == pytest.approx((2.0, 3.0), abs=1e-9)


def test_causes_never_reach_the_render() -> None:
    plain = Rejection(item=2, problems=["region stage is crowded to 1.20 at the end of step 2"])
    cause = Cause(code="crowded", step=2, region="stage", crowding={"stage": 1.2})

    assert plain.model_copy(update={"causes": [cause]}).render() == plain.render()


async def stacked_rejection(tmp_path: Path, last: LayoutReport) -> Rejection | None:
    scene, _ = compile_scene(parsed(STACKED), CATALOGUE, THEME)
    assert scene is not None
    names = list(STACKED_SHOWN)
    ends = [
        stacked_end(n, overlap=1, shown={name: STACKED_SHOWN[name] for name in names[:n]})
        for n in range(1, 5)
    ]
    fake = FakeLook([*ends, last], opening=report(0, {}, board="compare"))
    samples = look_samples(scene, CATALOGUE, THEME)
    result = await fake(scene, samples=samples, config=config(tmp_path))
    rejection, _ = admission_problems(scene, samples, result, THEME)
    return rejection


async def test_item_5_a_label_on_a_block(tmp_path: Path) -> None:
    crowding = {"left": 0.2, "right": 0.2}
    rejection = await stacked_rejection(tmp_path, stacked_end())
    assert isinstance(rejection, Rejection) and rejection.item == 5
    assert rejection.problems == [f"error, line 4, column 0: {ON_ORD}"]
    assert rejection.causes == [
        Cause(code="label_on_block", step=5, region="right", crowding=crowding, label=None)
    ]

    over_q = box(1000, 110, 60, 30)
    rejection = await stacked_rejection(tmp_path, stacked_end(overlap=1, skip=over_q))
    assert isinstance(rejection, Rejection) and rejection.item == 5
    on_q = 'error, line 6, column 0: the label "skip" of g sits on q at step 5, progress 1.00'
    assert on_q in rejection.problems
    assert rejection.causes == [
        Cause(code="label_on_block", step=5, region="left", crowding=crowding, label="skip")
    ]


async def node_look(scene: SceneData, *, samples: LookSamples, config: LookConfig) -> LookResult:
    node = shutil.which("node")
    assert node is not None, "node must be on PATH"
    request = {
        "scene": scene.model_dump(mode="json"),
        "motion": samples.motion,
        "variants": [variant.model_dump(mode="json") for variant in samples.variants],
    }
    run = await asyncio.to_thread(
        subprocess.run,
        [node, "tests/js/node_look.mjs"],
        input=json.dumps(request),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    return LookResult.model_validate_json(run.stdout)


async def test_a_compare_queue_scene_is_admitted_with_no_geometry_problem(tmp_path: Path) -> None:
    say = [f"Step {n}." for n in range(1, 6)]
    result = await admit(
        parsed(QUEUES),
        say,
        None,
        config=config(tmp_path),
        catalogue=CATALOGUE,
        theme=THEME,
        look_fn=node_look,
    )
    assert isinstance(result, SceneData), result.render()
