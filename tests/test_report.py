import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.motion_fakes import CARDS, DESCENT, TINY, box, canned_look, report
from tutor.motion.check import compile_scene
from tutor.motion.language import parse_script
from tutor.motion.look import look_text
from tutor.motion.report import (
    AxesFrame,
    LabelReport,
    LayoutReport,
    Positions,
    describe,
    read_report,
)
from tutor.motion.schema import SceneData, Script
from tutor.motion.theme import THEME

ROOT = Path(__file__).resolve().parent.parent
AX = ("axes", "stage", box(64, 64, 1472, 772))
F = ("plot", "stage", box(500, 160, 600, 540))
P = ("point", "stage", box(940, 555, 20, 20))
START = LabelReport(
    owner="p", text="start", size=30, box=box(965, 540, 80, 34), side="right", moved=0, leader=False
)
FRAME = Positions(
    axes={"ax": AxesFrame(origin=(800, 700), scale=(100, 60))},
    points={"p": (950, 565)},
    segments={},
    curves={},
)


def scene_of(text: str) -> SceneData:
    script = parse_script(text)
    assert isinstance(script, Script), script
    scene, problems = compile_scene(script, CARDS, THEME)
    assert scene is not None, problems
    return scene


def base() -> dict[str, Any]:
    return report(2, {"ax": AX, "f": F, "p": P}, labels=[START], positions=FRAME).model_dump(
        mode="json"
    )


def test_a_report_from_the_page_validates_at_the_boundary() -> None:
    raw = base()
    assert read_report(raw) == LayoutReport.model_validate(raw)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda raw: raw["objects"][0]["box"].update(x=float("nan")), id="nan"),
        pytest.param(lambda raw: raw["objects"][0]["box"].update(w=-1), id="negative-width"),
        pytest.param(lambda raw: raw.update(extra=1), id="extra-key"),
        pytest.param(lambda raw: raw.update(progress=1.5), id="progress"),
        pytest.param(lambda raw: raw["labels"][0].update(side="inside"), id="side"),
        pytest.param(lambda raw: raw.update(labels=raw["labels"] * 161), id="labels"),
        pytest.param(lambda raw: raw.update(regions=[]), id="regions"),
        pytest.param(
            lambda raw: raw["positions"]["curves"].update(f=[[0.0, 0.0]] * 65), id="curve"
        ),
    ],
)
def test_a_malformed_report_is_refused_with_its_first_problem(
    change: Callable[[dict[str, Any]], None],
) -> None:
    raw = base()
    change(raw)
    refused = read_report(raw)
    assert isinstance(refused, str) and refused


def test_smallest_text_may_be_null() -> None:
    raw = base() | {"smallest_text": None}
    assert read_report(raw) == LayoutReport.model_validate(raw)
    ends = [report(1, {"ax": AX, "f": F}), report(2, {"ax": AX, "f": F, "p": P}, smallest=None)]
    scene = scene_of(TINY)
    text = look_text(scene, canned_look(scene, ends))
    assert "Smallest text 30; crowding: stage 0.20." in text
    assert "Smallest text none; crowding: stage 0.20." in text


def test_something_that_is_not_a_report_is_refused() -> None:
    assert isinstance(read_report([1, 2]), str)
    assert isinstance(read_report("report"), str)


def test_every_report_the_runtime_prints_validates_at_the_boundary() -> None:
    node = shutil.which("node")
    assert node is not None, "node must be on PATH"
    run = subprocess.run(
        [node, "tests/js/report_samples.mjs"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    lines = [(n, line) for n, line in enumerate(run.stdout.splitlines(), 1) if line.strip()]
    assert lines, "tests/js/report_samples.mjs printed no report"
    refused = [
        f"line {n}: {reason}"
        for n, line in lines
        if isinstance(reason := read_report(json.loads(line)), str)
    ]
    assert not refused, "\n".join(refused)


def test_the_descriptions_name_what_shows_where_and_what_it_says() -> None:
    ends = [
        report(1, {"ax": AX, "f": F}, hidden={"p": P}, crowding=0.2),
        report(2, {"ax": AX, "f": F, "p": P}, labels=[START], positions=FRAME, crowding=0.25),
    ]
    assert describe(scene_of(TINY), ends) == [
        (
            "Step 1 ends with:\n"
            "- axes ax in stage\n"
            "- plot f in stage\n"
            "Smallest text 30; crowding: stage 0.20."
        ),
        (
            "Step 2 ends with:\n"
            "- axes ax in stage\n"
            "- plot f in stage\n"
            '- point p in stage at x 1.50, y 2.25, label "start" right\n'
            "Smallest text 30; crowding: stage 0.25."
        ),
    ]


def test_descriptions_carry_dials_lists_highlights_moved_labels_and_math() -> None:
    label = LabelReport(
        owner="d_p",
        text="x_k",
        size=30,
        box=box(965, 540, 60, 34),
        side="above",
        moved=80,
        leader=True,
    )
    third = report(
        3,
        {"ax": AX, "f": F, "d_p": P, "m": ("math", "side", box(1100, 100, 400, 60))},
        board="side",
        dials={"lr": 0.3, "d_k": 7.0, "f.highlight": 1.0, "d_p.opacity": 1.0},
        labels=[label],
        moved=["d_p"],
    )
    ends = [report(1, {}, board="side"), report(2, {}, board="side"), third]
    lines = describe(scene_of(DESCENT), ends)[2].split("\n")
    for line in [
        "Dials: lr 0.30, d_k 7.00.",
        "- plot f in stage, highlighted",
        '- point d_p in stage, label "x_k" above, label moved',
        '- math m in side: "x_{k + 1} = x_k - eta f \' ( x_k )"',
    ]:
        assert line in lines


def test_readouts_stay_out_of_the_description() -> None:
    scene = scene_of(
        TINY.replace(
            "step 1", "t = tangent of f at p\nc = containers capacity 10 level 0.4\nstep 1"
        ).replace("pop p", "pop p; sweep t; draw c")
    )
    shown = {
        "ax": AX,
        "f": F,
        "p": P,
        "t": ("tangent", "stage", box(850, 500, 200, 120)),
        "c": ("containers", "stage", box(100, 600, 200, 150)),
    }
    dials = {"c.level": 0.4, "p.x": 1.5, "p.y": 2.25, "t.slope": 3.0}
    end = report(2, shown, labels=[START], positions=FRAME, dials=dials)
    assert describe(scene, [end]) == [
        (
            "Step 2 ends with:\n"
            "- axes ax in stage\n"
            "- plot f in stage\n"
            '- point p in stage at x 1.50, y 2.25, label "start" right\n'
            "- tangent t in stage\n"
            "- containers c in stage, level 0.40\n"
            "Smallest text 30; crowding: stage 0.20."
        )
    ]
