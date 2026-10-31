import asyncio
import contextlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.motion_fakes import CARDS, FAKE_CHILD, TINY, canned_look, report
from tests.test_check import CODE, CUSTOM_SCENE
from tests.test_client_visuals import HOST_POLICY, POLICY_META, VISUALS
from tests.test_report import AX, F
from tutor.motion import look as look_module
from tutor.motion.check import compile_scene
from tutor.motion.language import parse_script
from tutor.motion.look import (
    Cdp,
    CdpPage,
    LookConfig,
    LookRequest,
    LookResult,
    LookSamples,
    LookVariant,
    child_env,
    chrome_argv,
    frame,
    look,
    look_text,
    run_plan,
    unframe,
)
from tutor.motion.report import LayoutReport
from tutor.motion.schema import CustomTable, SceneData, Script
from tutor.motion.theme import THEME
from tutor.signaling import CLIENT_ROOT

SAMPLES = LookSamples(motion=3, variants=[])
BLOCKED = [sys.executable, "-c", "import os\nread, _ = os.pipe()\nos.read(read, 1)"]
LOOK_PAGE = CLIENT_ROOT / "look.html"
STAGE_PAGE = CLIENT_ROOT / "motion" / "page.mjs"
LOOK_SOURCE = Path(look_module.__file__)
OUTER_BOUND_S = 30.0
# Shorter than the outer bound, so a spawn held on the loop thread fails the test instead of the
# outer bound abandoning the look task.
SPAWN_HOLD_S = 5.0
# More than the pipe takes in one write but leaving under the 64 KiB high-water mark, so drain()
# returns with the rest of the request still in the write transport's buffer.
UNREAD_REQUEST_BYTES = 100_000
# macOS adds the first to every process, and a Python child coerces the C locale by setting the
# second at startup (PEP 538); neither is inherited.
ADDED_AT_START = {"__CF_USER_TEXT_ENCODING", "LC_CTYPE"}


def tiny() -> SceneData:
    script = parse_script(TINY)
    assert isinstance(script, Script), script
    scene, problems = compile_scene(script, CARDS, THEME)
    assert scene is not None, problems
    return scene


def wave() -> SceneData:
    script = parse_script(CUSTOM_SCENE)
    assert isinstance(script, Script), script
    scene, problems = compile_scene(script, CARDS.with_custom(), THEME)
    assert scene is not None, problems
    return scene


def config(tmp_path: Path, timeout_s: float = 30.0) -> LookConfig:
    return LookConfig(chrome="/nonexistent/chrome", timeout_s=timeout_s, out=tmp_path / "look")


def child(tmp_path: Path, result: LookResult | str, exit_code: int = 0) -> list[str]:
    canned = tmp_path / "canned.txt"
    canned.write_text(result if isinstance(result, str) else result.model_dump_json())
    return [sys.executable, "-c", FAKE_CHILD, str(canned), str(exit_code)]


class FakePage:
    def __init__(
        self,
        scene: SceneData,
        broken_at: str = "",
        tables: object = None,
        failed: str | None = None,
    ) -> None:
        self.scene = scene.model_dump(mode="json")
        self.broken_at = broken_at
        self.tables = tables
        self.failed = failed
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.shots: list[Path] = []

    async def call(self, name: str, *args: object) -> object:
        self.calls.append((name, args))
        if name == "load":
            assert args == (self.scene,)
        if name == self.broken_at:
            return {"nonsense": True}
        if name == "tables":
            return self.tables
        step = args[0] if name in ("play", "show") else 0
        assert isinstance(step, int)
        end = report(step, {"ax": AX, "f": F}).model_dump(mode="json")
        if name == "load" and self.failed is not None:
            return {**report(0, {}).model_dump(mode="json"), "failed": self.failed}
        if name == "play":
            count = args[1]
            assert isinstance(count, int)
            return {"samples": [end] * count, "end": end}
        return end

    async def screenshot(self, path: Path) -> None:
        self.shots.append(path)


def ends() -> list[LayoutReport]:
    return [report(n, {"ax": AX, "f": F}) for n in (1, 2)]


async def test_a_child_result_line_becomes_the_look_result(tmp_path: Path) -> None:
    scene = tiny()
    canned = canned_look(scene, ends())
    run = config(tmp_path)

    result = await look(scene, samples=SAMPLES, config=run, command=child(tmp_path, canned))

    assert result == canned
    request = json.loads((run.out / "request.json").read_text())
    assert LookRequest.model_validate(request).scene == scene
    assert request["scene"] == scene.model_dump(mode="json")
    assert request["samples"]["motion"] == 3


async def test_the_child_starts_with_no_secret_in_its_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REASONING_API_KEY", "sk-test-not-a-real-key")
    scene = tiny()
    run = config(tmp_path)

    await look(
        scene, samples=SAMPLES, config=run, command=child(tmp_path, canned_look(scene, ends()))
    )

    names = set(json.loads((run.out / "environ.json").read_text()))
    assert "REASONING_API_KEY" not in names
    assert {"PATH", "HOME", "TMPDIR"} <= names
    assert names - {"PATH", "HOME", "TMPDIR"} <= ADDED_AT_START


async def test_a_child_that_ends_without_a_result_is_an_error_result(tmp_path: Path) -> None:
    result = await look(
        tiny(), samples=SAMPLES, config=config(tmp_path), command=child(tmp_path, "", 3)
    )

    assert result.steps == []
    assert result.opening is None
    assert "ended without a result" in result.errors[0]
    assert "3" in result.errors[0]


async def test_a_malformed_result_line_is_an_error_result(tmp_path: Path) -> None:
    result = await look(
        tiny(), samples=SAMPLES, config=config(tmp_path), command=child(tmp_path, '{"steps": 3}')
    )

    assert result.steps == []
    assert result.errors
    assert "malformed" in result.errors[0]


async def test_an_oversized_result_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(look_module, "LOOK_RESULT_MAX_BYTES", 1000)

    result = await look(
        tiny(), samples=SAMPLES, config=config(tmp_path), command=child(tmp_path, "x" * 5000)
    )

    assert result.steps == []
    assert "1000" in result.errors[0]


async def test_a_child_that_never_answers_is_stopped_at_the_bound(tmp_path: Path) -> None:
    async with asyncio.timeout(OUTER_BOUND_S):
        result = await look(
            tiny(), samples=SAMPLES, config=config(tmp_path, timeout_s=0.05), command=BLOCKED
        )

    assert result.steps == []
    assert "timed out" in result.errors[0]


class Spawns:
    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, hold: threading.Event | None = None
    ) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
        self.threads: list[int] = []
        self.children: list[subprocess.Popen[bytes]] = []
        self.descriptors: set[int] = set()
        self.held: list[bool] = []
        self.lost: list[Exception | None] = []
        self.spawned = threading.Event()
        self.reading = asyncio.Event()
        real = subprocess.Popen

        def spy(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
            self.calls.append((args, kwargs))
            self.threads.append(threading.get_ident())
            process = real(*args, **kwargs)
            self.children.append(process)
            self.descriptors |= {process.stdin.fileno(), process.stdout.fileno()}
            self.spawned.set()
            if hold is not None:
                self.held.append(hold.wait(timeout=SPAWN_HOLD_S))
            return process

        spawns = self

        class Reader(asyncio.StreamReader):
            async def readline(self) -> bytes:
                spawns.reading.set()
                return await super().readline()

        class Writing(asyncio.streams.FlowControlMixin):
            def connection_lost(self, exc: Exception | None) -> None:
                spawns.lost.append(exc)
                super().connection_lost(exc)

        monkeypatch.setattr(subprocess, "Popen", spy)
        monkeypatch.setattr(asyncio, "StreamReader", Reader)
        monkeypatch.setattr(asyncio.streams, "FlowControlMixin", Writing)

    async def started(self) -> None:
        assert await asyncio.to_thread(self.spawned.wait, OUTER_BOUND_S)

    async def waiting_on_the_result(self) -> None:
        await self.reading.wait()

    def registered(self) -> set[int]:
        return self.descriptors & set(asyncio.get_running_loop()._selector.get_map())


def open_descriptors() -> int:
    return len(os.listdir("/dev/fd"))


async def test_the_child_is_started_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawns = Spawns(monkeypatch)
    scene = tiny()

    await look(
        scene,
        samples=SAMPLES,
        config=config(tmp_path),
        command=child(tmp_path, canned_look(scene, ends())),
    )

    assert len(spawns.threads) == 1
    assert spawns.threads[0] != threading.get_ident()


async def test_the_child_starts_exactly_as_asyncio_started_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawns = Spawns(monkeypatch)
    scene = tiny()
    run = config(tmp_path)
    command = child(tmp_path, canned_look(scene, ends()))

    await look(scene, samples=SAMPLES, config=run, command=command)

    assert spawns.calls == [
        (
            (command,),
            {
                "stdin": subprocess.PIPE,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.DEVNULL,
                "env": child_env(run.out),
                "start_new_session": True,
                "bufsize": 0,
            },
        )
    ]


async def test_a_look_cancelled_while_its_child_is_spawning_leaves_no_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    spawns = Spawns(monkeypatch, hold=release)
    task = asyncio.create_task(
        look(tiny(), samples=SAMPLES, config=config(tmp_path), command=BLOCKED)
    )
    async with asyncio.timeout(OUTER_BOUND_S):
        await spawns.started()
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert spawns.held == [True]
    process = spawns.children[0]
    assert process.returncode in (-signal.SIGTERM, -signal.SIGKILL)
    with pytest.raises(ProcessLookupError):
        os.killpg(process.pid, 0)


async def test_a_look_leaves_no_descriptor_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = tiny()
    before = open_descriptors()

    async with asyncio.timeout(OUTER_BOUND_S):
        await look(
            scene,
            samples=SAMPLES,
            config=config(tmp_path),
            command=child(tmp_path, canned_look(scene, ends())),
        )
    assert open_descriptors() == before

    async with asyncio.timeout(OUTER_BOUND_S):
        await look(scene, samples=SAMPLES, config=config(tmp_path, timeout_s=0.05), command=BLOCKED)
    assert open_descriptors() == before

    spawns = Spawns(monkeypatch)
    task = asyncio.create_task(
        look(scene, samples=SAMPLES, config=config(tmp_path), command=BLOCKED)
    )
    async with asyncio.timeout(OUTER_BOUND_S):
        await spawns.waiting_on_the_result()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert open_descriptors() == before
    assert spawns.registered() == set()


async def test_cancelling_a_look_stops_its_child_and_reraises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawns = Spawns(monkeypatch)
    task = asyncio.create_task(
        look(tiny(), samples=SAMPLES, config=config(tmp_path), command=BLOCKED)
    )
    async with asyncio.timeout(OUTER_BOUND_S):
        await spawns.waiting_on_the_result()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert spawns.children[0].returncode in (-signal.SIGTERM, -signal.SIGKILL)
    assert spawns.registered() == set()


async def test_a_look_that_times_out_with_its_request_unsent_leaves_no_stale_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Padded(LookRequest):
        def model_dump_json(self, **kwargs: object) -> str:
            return super().model_dump_json(**kwargs) + " " * UNREAD_REQUEST_BYTES

    monkeypatch.setattr(look_module, "LookRequest", Padded)
    spawns = Spawns(monkeypatch)

    async with asyncio.timeout(OUTER_BOUND_S):
        result = await look(
            tiny(), samples=SAMPLES, config=config(tmp_path, timeout_s=0.5), command=BLOCKED
        )

    assert "timed out" in result.errors[0]
    assert spawns.registered() == set()
    assert len(spawns.lost) == 1


def refusing(monkeypatch: pytest.MonkeyPatch, refused: signal.Signals) -> None:
    real = os.killpg

    def killpg(pid: int, sent: int) -> None:
        if sent != refused:
            return real(pid, sent)
        with contextlib.suppress(ProcessLookupError):
            real(pid, sent)
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(look_module.os, "killpg", killpg)


@pytest.mark.parametrize("refused", [signal.SIGTERM, signal.SIGKILL])
async def test_a_refused_kill_never_replaces_a_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    refused: signal.Signals,
) -> None:
    refusing(monkeypatch, refused)
    spawns = Spawns(monkeypatch)
    children = spawns.children
    task = asyncio.create_task(
        look(tiny(), samples=SAMPLES, config=config(tmp_path), command=BLOCKED)
    )
    with caplog.at_level(logging.WARNING, logger="look.child"):
        async with asyncio.timeout(OUTER_BOUND_S):
            await spawns.waiting_on_the_result()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    assert children[0].returncode is not None
    assert spawns.registered() == set()
    assert [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.getMessage().startswith("look.kill_refused ")
    ] == [(logging.WARNING, f"look.kill_refused pid={children[0].pid} signal={refused.name}")]


async def test_a_refused_kill_after_a_look_timeout_is_still_the_timeout_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refusing(monkeypatch, signal.SIGKILL)

    async with asyncio.timeout(OUTER_BOUND_S):
        result = await look(
            tiny(), samples=SAMPLES, config=config(tmp_path, timeout_s=0.05), command=BLOCKED
        )

    assert result.steps == []
    assert "timed out" in result.errors[0]


def test_the_child_environment_is_three_names_under_the_run_directory(tmp_path: Path) -> None:
    env = child_env(tmp_path)

    assert set(env) == {"PATH", "HOME", "TMPDIR"}
    assert env["PATH"] == os.environ["PATH"]
    for name in ("HOME", "TMPDIR"):
        assert Path(env[name]).is_relative_to(tmp_path)
        assert Path(env[name]).is_dir()


def test_chrome_runs_on_the_pipe_with_a_private_profile_and_no_network_names(
    tmp_path: Path,
) -> None:
    profile = tmp_path / "profile"
    headless = chrome_argv(config(tmp_path), profile)
    headed = chrome_argv(config(tmp_path).model_copy(update={"headless": False}), profile)

    for argv in (headless, headed):
        assert argv[0] == "/nonexistent/chrome"
        assert "--remote-debugging-pipe" in argv
        assert not any("remote-debugging-port" in arg for arg in argv)
        assert f"--user-data-dir={profile}" in argv
        assert "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1" in argv
    assert "--headless=new" in headless
    assert not any(arg.startswith("--window-position") for arg in headless)
    assert "--headless=new" not in headed
    assert "--window-position=-3000,-3000" in headed


def test_cdp_messages_are_nul_framed_json() -> None:
    first = {"id": 1, "method": "Page.enable", "params": {}}
    second = {"id": 2, "method": "Runtime.enable", "params": {}}

    assert frame(first) == json.dumps(first).encode() + b"\0"
    cut = frame(second)[:7]
    assert unframe(frame(first) + cut) == ([first], cut)


async def test_the_plan_plays_through_then_restores_then_runs_each_variant(
    tmp_path: Path,
) -> None:
    scene = tiny()
    variant = LookVariant(name="k low", dials={"k": 0.0})
    page = FakePage(scene)
    shots = tmp_path / "shots"

    result = await run_plan(page, scene, LookSamples(motion=3, variants=[variant]), shots)

    names = [name for name, _ in page.calls]
    assert names == ["load", "play", "play", "load", "show"] + ["load", "show"] * 3
    assert [args[0] for name, args in page.calls if name == "play"] == [1, 2]
    assert page.calls[4][1] == (1, None)
    assert page.calls[-1][1][1] == variant.model_dump(mode="json")
    assert result.opening is not None
    assert [len(step.samples) for step in result.steps] == [3, 3]
    assert page.shots == [shots / "step-1.png", shots / "step-2.png"]
    assert [step.screenshot for step in result.steps] == [str(path) for path in page.shots]
    assert [restore.n for restore in result.restore] == [1, 2]
    assert [(each.name, len(each.ends)) for each in result.variants] == [("k low", 2)]
    assert result.errors == []


async def test_a_malformed_report_stops_the_plan_with_an_error(tmp_path: Path) -> None:
    scene = tiny()

    result = await run_plan(FakePage(scene, broken_at="show"), scene, SAMPLES, tmp_path)

    assert len(result.steps) == 2
    assert result.restore == []
    assert "malformed" in result.errors[0]


async def test_a_refused_load_stops_the_plan_and_keeps_its_report(tmp_path: Path) -> None:
    scene = tiny()
    failed = "layout: region side holds 1 objects, smallest text 20.2"
    variant = LookVariant(name="k low", dials={"k": 0.0})
    page = FakePage(scene, failed=failed)

    result = await run_plan(page, scene, LookSamples(motion=3, variants=[variant]), tmp_path)

    assert [name for name, _ in page.calls] == ["load"]
    assert result.opening is not None
    assert result.opening.failed == failed
    assert result.steps == []
    assert result.restore == []
    assert result.variants == []
    assert result.errors == []


async def test_a_load_that_fails_to_evaluate_stops_the_plan_and_keeps_its_report(
    tmp_path: Path,
) -> None:
    scene = tiny()
    failed = "runtime: f fails (domain) at the joint dial values"
    page = FakePage(scene, failed=failed)

    result = await run_plan(page, scene, SAMPLES, tmp_path)

    assert [name for name, _ in page.calls] == ["load"]
    assert result.opening is not None
    assert result.opening.failed == failed
    assert result.steps == []
    assert result.restore == []
    assert result.variants == []
    assert result.errors == []


async def test_look_text_lists_a_refused_load_first(tmp_path: Path) -> None:
    scene = tiny()
    failed = "layout: region side holds 1 objects, smallest text 20.2"
    result = await run_plan(FakePage(scene, failed=failed), scene, SAMPLES, tmp_path)
    result.errors.append("the look page raised")

    text = look_text(scene, result)

    assert f"Problems:\n- loading: {failed}\n- the look page raised" in text


STROKE = {"kind": "stroke", "role": "primary", "points": [[0, 0], [4, 1]]}
WAVE_TABLE = {"dials": ["t", "a"], "grid": [[0.0, 1.0], [0.0, 2.0]], "frames": [[STROKE]] * 4}


async def test_a_custom_scene_builds_its_tables_first_and_plays_with_them(tmp_path: Path) -> None:
    scene = wave()
    piece = scene.custom[0]
    table = CustomTable.model_validate(WAVE_TABLE)
    tabled = scene.model_copy(update={"custom": [piece.model_copy(update={"table": table})]})
    answer = {"tables": {"wave": WAVE_TABLE}, "failures": {}}
    page = FakePage(tabled, tables=answer)

    result = await run_plan(page, scene, SAMPLES, tmp_path / "shots")

    assert page.calls[0] == (
        "tables",
        (
            [
                {
                    "name": "wave",
                    "reads": ["t", "a"],
                    "ranges": {"t": [0.0, 1.0], "a": [0.0, 2.0]},
                    "size": [4.0, 2.0],
                    "code": CODE,
                }
            ],
        ),
    )
    assert [name for name, _ in page.calls[1:3]] == ["load", "play"]
    assert result.tables == {"wave": table}
    assert result.errors == []
    assert result.opening is not None


async def test_a_custom_piece_that_builds_no_table_is_an_error(tmp_path: Path) -> None:
    scene = wave()
    page = FakePage(scene, tables={"tables": {}, "failures": {"wave": "time"}})

    result = await run_plan(page, scene, SAMPLES, tmp_path / "shots")

    assert result.tables == {}
    assert any("wave" in error and "time" in error for error in result.errors), result.errors
    assert page.calls[0][0] == "tables"
    assert result.errors == ["the custom piece wave built no table: time"]
    assert [name for name, _ in page.calls] == ["tables"]
    assert result.opening is None


async def test_a_malformed_tables_answer_stops_the_plan_with_an_error(tmp_path: Path) -> None:
    scene = wave()
    for answer in (
        None,
        {"error": "disposed"},
        {"tables": {"wave": {"dials": []}}, "failures": {}},
    ):
        page = FakePage(scene, tables=answer)

        result = await run_plan(page, scene, SAMPLES, tmp_path / "shots")

        assert [name for name, _ in page.calls] == ["tables"], answer
        assert "tables" in result.errors[0], result.errors
        assert result.tables == {}


async def test_a_scene_without_a_custom_piece_builds_no_tables(tmp_path: Path) -> None:
    scene = tiny()
    page = FakePage(scene)

    await run_plan(page, scene, SAMPLES, tmp_path / "shots")

    assert "tables" not in [name for name, _ in page.calls]


async def test_look_text_is_descriptions_and_findings_and_never_a_path(tmp_path: Path) -> None:
    scene = tiny()
    result = await run_plan(FakePage(scene), scene, SAMPLES, tmp_path / "shots")
    result.errors.append("the runtime refused step 2: layout")

    text = look_text(scene, result)

    assert "Step 1 ends with:" in text
    assert "Step 2 ends with:" in text
    assert "the runtime refused step 2: layout" in text
    assert ".png" not in text
    assert str(tmp_path) not in text


def test_the_child_never_reads_configuration() -> None:
    source = LOOK_SOURCE.read_text()

    assert "settings(" not in source
    assert "tutor.config" not in source


def test_the_look_server_takes_any_free_port_unless_given_one(tmp_path: Path) -> None:
    assert config(tmp_path).port == 0
    assert config(tmp_path).model_copy(update={"port": 43117}).port == 43117
    with pytest.raises(ValidationError):
        LookConfig(chrome="/nonexistent/chrome", timeout_s=1.0, out=tmp_path, port=65536)


def test_the_child_log_carries_the_lines_the_escape_probe_reads() -> None:
    source = LOOK_SOURCE.read_text()

    for line in [
        '"look.fetch.failed url=%s"',
        '"look.worker.request url=%s method=%s"',
        '"look.fetch.unavailable url=%s"',
        '"look.worker.blocked url=%s reason=%s"',
        'getLogger("look.serve")',
        '"%(name)s %(message)s"',
    ]:
        assert line in source


class FakeChrome:
    def __init__(self, asked: asyncio.StreamReader, event_write: int) -> None:
        self.asked = asked
        self.event_write = event_write

    async def next(self) -> dict[str, object]:
        return json.loads((await self.asked.readuntil(b"\0"))[:-1])

    def tell(self, message: dict[str, object]) -> None:
        os.write(self.event_write, frame(message))


async def pipe_pair() -> tuple[Cdp, FakeChrome]:
    command_read, command_write = os.pipe()
    event_read, event_write = os.pipe()
    cdp = await Cdp.open(command_write, event_read)
    asked = asyncio.StreamReader()
    await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(asked), os.fdopen(command_read, "rb", buffering=0)
    )
    return cdp, FakeChrome(asked, event_write)


def attached(session: str, kind: str, url: str = "") -> dict[str, object]:
    return {
        "method": "Target.attachedToTarget",
        "sessionId": "page",
        "params": {
            "sessionId": session,
            "targetInfo": {"type": kind, "url": url},
            "waitingForDebugger": True,
        },
    }


async def test_a_worker_is_intercepted_before_it_runs() -> None:
    cdp, chrome = await pipe_pair()
    async with asyncio.timeout(OUTER_BOUND_S):
        chrome.tell(attached("w1", "worker"))
        seen = []
        for _ in range(4):
            asked = await chrome.next()
            seen.append((asked["method"], asked.get("sessionId"), asked["params"]))
            chrome.tell({"id": asked["id"], "result": {}})

    assert seen == [
        ("Network.enable", "w1", {}),
        ("Fetch.enable", "w1", {"patterns": [{"urlPattern": "*"}]}),
        (
            "Target.setAutoAttach",
            "w1",
            {"autoAttach": True, "waitForDebuggerOnStart": True, "flatten": True},
        ),
        ("Runtime.runIfWaitingForDebugger", "w1", {}),
    ]
    assert cdp.errors == []
    os.close(chrome.event_write)


async def test_a_paused_worker_request_is_failed_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    cdp, chrome = await pipe_pair()
    url = "http://127.0.0.1:43117/motion/state.mjs"
    async with asyncio.timeout(OUTER_BOUND_S):
        chrome.tell(attached("w1", "worker"))
        for _ in range(4):
            chrome.tell({"id": (await chrome.next())["id"], "result": {}})
        chrome.tell(
            {
                "method": "Network.requestWillBeSent",
                "sessionId": "w1",
                "params": {"requestId": "n1", "request": {"url": url, "method": "GET"}},
            }
        )
        chrome.tell(
            {
                "method": "Fetch.requestPaused",
                "sessionId": "w1",
                "params": {"requestId": "r1", "request": {"url": url, "method": "GET"}},
            }
        )
        failing = await chrome.next()
        assert "look.fetch.failed" not in caplog.text
        chrome.tell({"id": failing["id"], "result": {}})
        later = asyncio.create_task(cdp.send("Browser.getVersion"))
        chrome.tell({"id": (await chrome.next())["id"], "result": {}})
        await later

    assert failing["method"] == "Fetch.failRequest"
    assert failing["sessionId"] == "w1"
    assert failing["params"] == {"requestId": "r1", "errorReason": "BlockedByClient"}
    assert f"look.worker.request url={url} method=GET" in caplog.text
    assert f"look.fetch.failed url={url}" in caplog.text
    os.close(chrome.event_write)


async def test_a_worker_request_the_browser_blocks_is_logged_with_its_reason(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    cdp, chrome = await pipe_pair()
    blocked = "http://203.0.113.1/x.mjs"
    unreachable = "http://127.0.0.1:43117/motion/state.mjs"
    async with asyncio.timeout(OUTER_BOUND_S):
        chrome.tell(attached("w1", "worker"))
        for _ in range(4):
            chrome.tell({"id": (await chrome.next())["id"], "result": {}})
        for request, url in [("r1", blocked), ("r2", unreachable)]:
            chrome.tell(
                {
                    "method": "Network.requestWillBeSent",
                    "sessionId": "w1",
                    "params": {"requestId": request, "request": {"url": url, "method": "GET"}},
                }
            )
        for request, failure in [
            ("r1", {"errorText": "", "blockedReason": "csp"}),
            ("r2", {"errorText": "net::ERR_CONNECTION_REFUSED"}),
        ]:
            chrome.tell(
                {
                    "method": "Network.loadingFailed",
                    "sessionId": "w1",
                    "params": {"requestId": request, **failure},
                }
            )
        later = asyncio.create_task(cdp.send("Browser.getVersion"))
        chrome.tell({"id": (await chrome.next())["id"], "result": {}})
        await later

    assert f"look.worker.blocked url={blocked} reason=csp" in caplog.text
    assert caplog.text.count("look.worker.blocked") == 1
    os.close(chrome.event_write)


async def test_a_finished_worker_request_is_forgotten(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    cdp, chrome = await pipe_pair()
    url = "http://127.0.0.1:43117/motion/state.mjs"
    async with asyncio.timeout(OUTER_BOUND_S):
        chrome.tell(attached("w1", "worker"))
        for _ in range(4):
            chrome.tell({"id": (await chrome.next())["id"], "result": {}})
        for method, params in [
            ("Network.requestWillBeSent", {"request": {"url": url, "method": "GET"}}),
            ("Network.loadingFinished", {"encodedDataLength": 10}),
            ("Network.loadingFailed", {"errorText": "", "blockedReason": "csp"}),
        ]:
            chrome.tell(
                {"method": method, "sessionId": "w1", "params": {"requestId": "r1", **params}}
            )
        later = asyncio.create_task(cdp.send("Browser.getVersion"))
        chrome.tell({"id": (await chrome.next())["id"], "result": {}})
        await later

    assert f"look.worker.request url={url} method=GET" in caplog.text
    assert f"look.worker.blocked url={url}" not in caplog.text
    os.close(chrome.event_write)


GONE = "Session with given id not found."


async def test_a_worker_that_refuses_interception_is_logged_and_still_resumed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    cdp, chrome = await pipe_pair()
    url = "blob:http://127.0.0.1:43117/5f0c"
    async with asyncio.timeout(OUTER_BOUND_S):
        chrome.tell(attached("w1", "worker", url))
        seen = []
        for _ in range(4):
            asked = await chrome.next()
            seen.append((asked["method"], asked.get("sessionId")))
            if asked["method"] == "Fetch.enable":
                refused = {"code": -32601, "message": "'Fetch.enable' wasn't found"}
                chrome.tell({"id": asked["id"], "error": refused})
            else:
                chrome.tell({"id": asked["id"], "result": {}})
        later = asyncio.create_task(cdp.send("Browser.getVersion"))
        chrome.tell({"id": (await chrome.next())["id"], "result": {}})
        await later

    assert seen == [
        ("Network.enable", "w1"),
        ("Fetch.enable", "w1"),
        ("Target.setAutoAttach", "w1"),
        ("Runtime.runIfWaitingForDebugger", "w1"),
    ]
    assert caplog.text.count("look.fetch.unavailable") == 1
    assert f"look.fetch.unavailable url={url}" in caplog.text
    assert cdp.errors == []
    os.close(chrome.event_write)


async def test_a_stage_frame_auto_attaches_its_workers_without_interception() -> None:
    cdp, chrome = await pipe_pair()
    async with asyncio.timeout(OUTER_BOUND_S):
        chrome.tell(attached("f1", "iframe"))
        seen = []
        for _ in range(2):
            asked = await chrome.next()
            seen.append((asked["method"], asked.get("sessionId"), asked["params"]))
            chrome.tell({"id": asked["id"], "result": {}})
        later = asyncio.create_task(cdp.send("Browser.getVersion"))
        chrome.tell({"id": (await chrome.next())["id"], "result": {}})
        await later

    assert seen == [
        (
            "Target.setAutoAttach",
            "f1",
            {"autoAttach": True, "waitForDebuggerOnStart": True, "flatten": True},
        ),
        ("Runtime.runIfWaitingForDebugger", "f1", {}),
    ]
    assert cdp.errors == []
    os.close(chrome.event_write)


async def resumed_then_refused(detach: bool) -> list[str]:
    cdp, chrome = await pipe_pair()
    async with asyncio.timeout(OUTER_BOUND_S):
        chrome.tell(attached("f1", "iframe"))
        attaching = await chrome.next()
        assert (attaching["method"], attaching["sessionId"]) == ("Target.setAutoAttach", "f1")
        chrome.tell({"id": attaching["id"], "result": {}})
        resuming = await chrome.next()
        if detach:
            chrome.tell(
                {
                    "method": "Target.detachedFromTarget",
                    "sessionId": "page",
                    "params": {"sessionId": "f1", "targetId": "t1"},
                }
            )
        chrome.tell({"id": resuming["id"], "error": {"message": GONE}})
        later = asyncio.create_task(cdp.send("Browser.getVersion"))
        chrome.tell({"id": (await chrome.next())["id"], "result": {}})
        await later
    assert (resuming["method"], resuming["sessionId"]) == ("Runtime.runIfWaitingForDebugger", "f1")
    os.close(chrome.event_write)
    return cdp.errors


async def test_a_frame_that_detaches_before_its_resume_answers_is_no_error() -> None:
    assert await resumed_then_refused(detach=True) == []


async def test_a_refused_resume_on_a_session_still_attached_is_reported() -> None:
    assert await resumed_then_refused(detach=False) == [
        f"the look check lost a worker event: Runtime.runIfWaitingForDebugger failed: {GONE}"
    ]


async def test_a_page_call_sends_data_and_raises_what_the_page_throws() -> None:
    cdp, chrome = await pipe_pair()
    cdp.page_session = "page"
    page = CdpPage(cdp, "window-1")
    async with asyncio.timeout(OUTER_BOUND_S):
        calling = asyncio.create_task(page.call("show", 2, None))
        asked = await chrome.next()
        thrown = {"text": "Uncaught", "exception": {"description": "Error: step 2 never settled"}}
        chrome.tell({"id": asked["id"], "result": {"exceptionDetails": thrown}})
        with pytest.raises(RuntimeError, match="step 2 never settled"):
            await calling

    assert asked["method"] == "Runtime.callFunctionOn"
    assert asked["sessionId"] == "page"
    assert asked["params"] == {
        "functionDeclaration": "function (name, args) { return window.look[name](...args); }",
        "objectId": "window-1",
        "arguments": [{"value": "show"}, {"value": [2, None]}],
        "awaitPromise": True,
        "returnByValue": True,
    }
    os.close(chrome.event_write)


async def test_a_cdp_error_or_a_closed_pipe_raises_a_runtime_error() -> None:
    cdp, chrome = await pipe_pair()
    async with asyncio.timeout(OUTER_BOUND_S):
        refused = asyncio.create_task(cdp.send("Page.navigate", {"url": "about:blank"}))
        chrome.tell({"id": (await chrome.next())["id"], "error": {"message": "no such frame"}})
        with pytest.raises(RuntimeError, match="no such frame"):
            await refused
        stranded = asyncio.create_task(cdp.send("Browser.close"))
        await chrome.next()
        os.close(chrome.event_write)
        with pytest.raises(RuntimeError, match="closed"):
            await stranded
        with pytest.raises(RuntimeError, match="closed"):
            await cdp.send("Browser.close")


async def test_a_malformed_frame_fails_the_pending_call_with_its_cause() -> None:
    cdp, chrome = await pipe_pair()
    cdp.page_session = "page"
    page = CdpPage(cdp, "window-1")
    async with asyncio.timeout(5.0):
        calling = asyncio.create_task(page.call("load", {}))
        await chrome.next()
        os.write(chrome.event_write, b"not json\0")
        with pytest.raises(RuntimeError, match="Expecting value.*Runtime.callFunctionOn"):
            await calling
        with pytest.raises(RuntimeError, match="closed"):
            await cdp.send("Browser.close")
    os.close(chrome.event_write)


def rules(style: str) -> dict[str, dict[str, str]]:
    found = {}
    for selector, body in re.findall(r"([^{}]+)\{([^}]*)\}", style):
        pairs = [part.split(":", 1) for part in body.split(";") if part.strip()]
        found[selector.strip()] = {key.strip(): value.strip() for key, value in pairs}
    return found


def test_the_look_page_fills_the_viewport_only_on_a_live_clock() -> None:
    text = LOOK_PAGE.read_text()
    styles = re.findall(r"<style>(.*?)</style>", text, re.DOTALL)

    assert len(styles) == 1
    found = rules(styles[0])
    assert found["html, body"]["margin"] == "0"
    assert found["html, body"]["overflow"] == "hidden"
    assert found["#container"]["width"] == "1600px"
    assert found["#container"]["height"] == "900px"
    assert found['#container[data-clock="live"]']["width"] == "100vw"
    assert found['#container[data-clock="live"]']["height"] == "100vh"
    assert "container.dataset.clock = clock;" in text


def test_the_look_page_policy_is_the_host_policy_with_connect_none_and_blob_workers() -> None:
    text = LOOK_PAGE.read_text()
    first = re.search(r"<meta[^>]*>", text)
    metas = POLICY_META.findall(text)

    assert first is not None
    assert first.group(0).startswith('<meta http-equiv="Content-Security-Policy"')
    assert len(metas) == 1
    directives = [part.split() for part in metas[0].split(";") if part.strip()]
    policy = {name: sources for name, *sources in directives}
    assert len(policy) == len(directives)
    assert policy == HOST_POLICY | {"connect-src": ["'none'"], "worker-src": ["blob:"]}


def test_only_the_look_page_mounts_a_custom_stage_and_the_stage_never_imports_dynamically() -> None:
    text = LOOK_PAGE.read_text()
    mounts = re.findall(r"mountRuntime\(container, \{([^}]*)\}\)", text)

    assert len(mounts) == 2
    assert all("custom: true" in each for each in mounts), mounts
    assert "tables: (pieces) => runtime.tables(pieces)" in text
    assert "import(" not in STAGE_PAGE.read_text()
    assert 'import { admitTable } from "./custom.mjs";' in STAGE_PAGE.read_text()
    assert "custom" not in VISUALS.read_text()


def test_the_look_page_mounts_through_the_host_api_and_nothing_else() -> None:
    text = LOOK_PAGE.read_text()

    assert 'from "./motion/host.mjs"' in text
    assert "mountRuntime(" in text
    assert "window.look = " in text
    for banned in [
        "eval(",
        "new Function(",
        "innerHTML",
        "fetch(",
        "XMLHttpRequest",
        "WebSocket",
        "theme.json",
        "postMessage(",
        "import(",
    ]:
        assert banned not in text, banned


def test_look_result_tables_default_empty_and_validate() -> None:
    empty = {"opening": None, "steps": [], "restore": [], "variants": [], "errors": [], "ms": 0}
    stroke = {"kind": "stroke", "points": [[0, 0], [4, 1]]}
    table = {"dials": ["t"], "grid": [[0.0, 0.5, 1.0]], "frames": [[stroke]] * 3}

    assert LookResult.model_validate(empty).tables == {}
    result = LookResult.model_validate(empty | {"tables": {"wave": table}})
    assert result.tables == {"wave": CustomTable.model_validate(table)}
    infinite = {**stroke, "points": [[0, 0], [4, float("inf")]]}
    for bad in (
        {**table, "frames": [[stroke]] * 2},
        {**table, "frames": [[stroke], [stroke], [infinite]]},
        {**table, "grid": [[0.0, float("nan"), 1.0]]},
        {**table, "dials": []},
        {**table, "dials": ["t", "a", "b"]},
        {**table, "extra": 1},
    ):
        with pytest.raises(ValidationError):
            LookResult.model_validate(empty | {"tables": {"wave": bad}})
