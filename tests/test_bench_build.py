import hashlib
import importlib.util
import json
from pathlib import Path

from tests.motion_fakes import (
    CARDS,
    MODEL,
    SCENE,
    TINY,
    FakeAdmit,
    Round,
    ScriptedReasoning,
    call,
    settings,
    submit,
    tiny,
)
from tutor.cost import TurnUsage, turn_cost_usd
from tutor.motion.builder import prompt_hash
from tutor.motion.schema import SceneData

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bench_build.py"
_spec = importlib.util.spec_from_file_location("bench_build", SCRIPT)
bench_build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_build)

BUILDER = {
    "model": MODEL,
    "effort": "high",
    "max_tokens": 128000,
    "rounds": 12,
    "prompt_hash": "abc",
}


def test_the_parser_defaults() -> None:
    args = bench_build.build_parser().parse_args(["--scenes", "cases.json"])

    assert args.samples == 5
    assert args.drafts is False
    assert args.criteria is None
    assert str(args.out).endswith("scratch/bench/builds")


def test_drafts_and_criteria_together_are_refused() -> None:
    args = bench_build.build_parser().parse_args(
        ["--scenes", "cases.json", "--drafts", "--criteria", "criteria.json"]
    )

    assert bench_build.refuse(args) == (
        "--drafts is for smoke runs; a run under --criteria uses approved cards only"
    )


def test_a_non_empty_out_is_refused(tmp_path: Path) -> None:
    (tmp_path / "old").mkdir()
    args = bench_build.build_parser().parse_args(["--scenes", "cases.json", "--out", str(tmp_path)])
    empty = bench_build.build_parser().parse_args(
        ["--scenes", "cases.json", "--out", str(tmp_path / "new")]
    )

    assert str(tmp_path) in bench_build.refuse(args)
    assert bench_build.refuse(empty) is None


def test_a_run_whose_settings_or_prompt_differ_from_the_criteria_is_refused(
    tmp_path: Path,
) -> None:
    path = tmp_path / "criteria.json"
    path.write_text(json.dumps({"builder": BUILDER}))

    assert bench_build.check_criteria(path, dict(BUILDER)) is None
    assert "rounds" in bench_build.check_criteria(path, {**BUILDER, "rounds": 10})
    assert "prompt_hash" in bench_build.check_criteria(path, {**BUILDER, "prompt_hash": "abd"})


def test_the_header_names_settings_prompt_hash_scene_file_and_n(tmp_path: Path) -> None:
    scenes = tmp_path / "cases.json"
    scenes.write_text("[]")

    line = bench_build.header({"model": MODEL, "rounds": 12}, prompt_hash(), scenes, 5)

    assert "\n" not in line
    assert f"model={MODEL}" in line
    assert "rounds=12" in line
    assert f"prompt_hash={prompt_hash()}" in line
    assert f"scenes_sha256={hashlib.sha256(b'[]').hexdigest()}" in line
    assert "n=5" in line


def test_the_report_states_n_and_timings_and_no_verdict() -> None:
    times = [60000, 80000, None, 100000]
    samples = [
        bench_build.BuildSample(
            scene_id="descent",
            n=n,
            build_ms=build_ms,
            admitted=build_ms is not None,
            rounds=4,
            tools={"check": 2},
            rejections=0,
            output_tokens=9000,
            cost_usd=0.04,
            outcome="admitted" if build_ms is not None else "rounds",
        )
        for n, build_ms in enumerate(times)
    ]

    text = bench_build.report(samples)

    assert "n=4" in text
    assert "admitted=3" in text
    assert "median" in text
    for word in ["pass", "fail", "target", "verdict"]:
        assert word not in text.lower()


async def test_one_build_meters_every_round_and_writes_the_admitted_scene(tmp_path: Path) -> None:
    inner = ScriptedReasoning([Round([call("check", script=TINY)]), Round([submit()])])
    case = bench_build.Case(subject="Gradient descent", profile="Knows derivatives.", scene=SCENE)
    out = tmp_path / "out"

    sample = await bench_build.one_build(
        bench_build.MeteredReasoning(inner),
        case,
        3,
        settings(tmp_path / "unused"),
        CARDS,
        out,
        admit_fn=FakeAdmit([tiny()]),
    )

    assert (sample.scene_id, sample.n, sample.admitted, sample.outcome) == (
        "descent",
        3,
        True,
        "admitted",
    )
    assert sample.build_ms is not None
    assert (sample.rounds, sample.tools, sample.rejections) == (2, {"check": 1, "submit": 1}, 0)
    assert sample.output_tokens == 1000
    assert sample.cost_usd == turn_cost_usd(TurnUsage(prompt_tokens=2000, completion_tokens=1000))
    run = out / "descent-3"
    assert (run / "script.motion").read_text() == TINY
    assert SceneData.model_validate_json((run / "scene.json").read_text()) == tiny()
    assert [path.name[:5] for path in run.iterdir() if path.is_dir()] == ["look-"]
    assert not (tmp_path / "unused").exists()


async def test_a_failed_build_keeps_its_counts_and_no_time(tmp_path: Path) -> None:
    inner = ScriptedReasoning([Round([call("check", script=TINY)]), Round([], finish="stop")])
    case = bench_build.Case(subject="Gradient descent", profile="Knows derivatives.", scene=SCENE)

    sample = await bench_build.one_build(
        bench_build.MeteredReasoning(inner),
        case,
        0,
        settings(tmp_path),
        CARDS,
        tmp_path / "out",
        admit_fn=FakeAdmit([]),
    )

    assert (sample.admitted, sample.build_ms, sample.outcome) == (False, None, "empty")
    assert (sample.rounds, sample.tools, sample.output_tokens) == (2, {"check": 1}, 1000)


async def test_a_timed_out_build_is_its_own_outcome(tmp_path: Path) -> None:
    inner = ScriptedReasoning([Round([submit()], hang=True)])
    case = bench_build.Case(subject="Gradient descent", profile="Knows derivatives.", scene=SCENE)

    sample = await bench_build.one_build(
        bench_build.MeteredReasoning(inner),
        case,
        0,
        settings(tmp_path, timeout_s=0.05),
        CARDS,
        tmp_path / "out",
        admit_fn=FakeAdmit([]),
    )

    assert (sample.admitted, sample.build_ms, sample.outcome) == (False, None, "timeout")
    assert sample.rounds == 0
    assert inner.streams[0].closed
