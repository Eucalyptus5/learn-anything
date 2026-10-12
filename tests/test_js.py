import re
import shutil
import subprocess
from pathlib import Path

from tutor.signaling import CLIENT_ROOT

JS_TESTS = Path(__file__).resolve().parent / "js"
MOTION = CLIENT_ROOT / "motion"
TAP_COUNT = re.compile(r"^# tests (\d+)$", re.MULTILINE)
FORBIDDEN = [
    re.compile(r"\beval\s*\("),
    re.compile(r"\bnew\s+Function\b"),
    re.compile(r"\bset(?:Timeout|Interval)\s*\(\s*[\"'`]"),
    re.compile(r"\bimport\s*\("),
    re.compile(r"insertAdjacentHTML\s*\("),
    re.compile(r"\.(?:inner|outer)HTML\s*\+?="),
    re.compile(r"document\.write\s*\("),
]


def test_the_javascript_suite_passes_under_node() -> None:
    node = shutil.which("node")
    assert node is not None, "node must be on PATH"
    files = sorted(JS_TESTS.glob("*.test.mjs"))
    assert files, f"no *.test.mjs under {JS_TESTS}"
    run = subprocess.run(
        [node, "--test", "--test-reporter=tap", *map(str, files)],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    output = f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    assert run.returncode == 0, output
    counts = TAP_COUNT.findall(run.stdout)
    assert counts and int(counts[-1]) > 0, output


def test_runtime_modules_never_evaluate_text_or_write_markup() -> None:
    hits = [
        f"{path.name}: {pattern.pattern}"
        for path in sorted(MOTION.glob("*.mjs"))
        for pattern in FORBIDDEN
        if pattern.search(path.read_text())
    ]
    assert hits == []
