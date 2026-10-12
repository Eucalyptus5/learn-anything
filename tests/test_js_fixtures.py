import json
from pathlib import Path

import pytest

from tutor.motion.catalogue import CATALOGUE
from tutor.motion.check import compile_scene
from tutor.motion.language import parse_script
from tutor.motion.theme import THEME

SCENES = Path(__file__).resolve().parent / "js" / "fixtures" / "scenes"

SCRIPTS: dict[str, str] = {
    "dials": """ax = axes x 0..4 y 0..4
h = dial 2 range 0..4
lr = dial 0.1 range 0..1 live
p = dial (0, 0) range 0..2
f = plot "lr * x^2 + h + p[0]" on ax
step 1: draw ax, f; turn lr to 0.4
step 2: turn h to 1
step 3: turn h to 3
""",
    "queue": """q = queue items [a]
step 1: draw q; enqueue q, b
step 2: dequeue q
step 3: dequeue q
step 4: enqueue q, a
""",
    "stages": """ax = axes x 0..4 y 0..4
lr = dial 0.1 range 0..1 live
f = plot "lr * x" on ax
step 1: draw ax, f then turn lr to 0.4
""",
}

EXPECTED: dict[str, dict[str, object]] = {
    "dials": {
        "snapshots": [
            {"h": 2, "lr": 0.1, "p": [0, 0]},
            {"h": 2, "lr": 0.4, "p": [0, 0]},
            {"h": 1, "lr": 0.4, "p": [0, 0]},
            {"h": 3, "lr": 0.4, "p": [0, 0]},
        ]
    },
    "queue": {"trace": [["a"], ["a", "b"], ["b"], [], ["a"]]},
    "stages": {"delay_ms": 900},
}


def scene_fixture(name: str) -> str:
    script = parse_script(SCRIPTS[name])
    assert not isinstance(script, list), "\n".join(error.render() for error in script)
    data, problems = compile_scene(script, CATALOGUE.with_drafts(), THEME)
    assert data is not None, "\n".join(problem.render() for problem in problems)
    dump = json.loads(
        json.dumps({"scene": data.model_dump(mode="json"), "expected": EXPECTED[name]})
    )
    return json.dumps(dump, indent=1, sort_keys=True) + "\n"


def write_scene_fixtures() -> None:
    SCENES.mkdir(parents=True, exist_ok=True)
    for name in SCRIPTS:
        (SCENES / f"{name}.json").write_text(scene_fixture(name))


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_the_scene_fixture_is_current(name: str) -> None:
    assert (SCENES / f"{name}.json").read_text() == scene_fixture(name)


def test_every_scene_fixture_comes_from_a_script() -> None:
    assert sorted(path.stem for path in SCENES.glob("*.json")) == sorted(SCRIPTS)
