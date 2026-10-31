import asyncio
import base64
import contextlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Coroutine, Sequence
from pathlib import Path
from typing import Annotated, Any, Protocol, Self

from aiohttp import web
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tutor.motion.report import LayoutReport, describe, read_report
from tutor.motion.schema import CustomTable, DialValue, SceneData, SceneObject
from tutor.motion.theme import THEME
from tutor.signaling import CLIENT_ROOT, HOST, create_app

LOOK_RESULT_MAX_BYTES = 8_000_000
STOP_GRACE_S = 2.0
CHILD = [sys.executable, "-m", "tutor.motion.look"]
SAMPLES_MAX = 9
VARIANTS_MAX = 16
ERRORS_MAX = 20
ERROR_MAX_CHARS = 300
VIEWPORT = (1600, 900)
REQUEST_MAX_BYTES = 2_000_000
CDP_READ_BYTES = 1 << 20
CHROME_PID = "chrome.pid"
WORKER_TYPES = frozenset({"worker", "shared_worker", "service_worker"})
CALL = "function (name, args) { return window.look[name](...args); }"
AUTO_ATTACH = {"autoAttach": True, "waitForDebuggerOnStart": True, "flatten": True}

logger = logging.getLogger("look.child")

# --remote-debugging-pipe fixes fds 3 and 4, and an inherited pipe fd may already be one of them
WRAPPER = (
    'exec 3<&"$1" 4>&"$2" || exit 125; '
    'for fd in "$1" "$2"; do [ "$fd" -gt 4 ] && eval "exec $fd<&-"; done; '
    'echo "$$" > "$3"; shift 3; exec "$@"'
)
CHROME_FLAGS = (
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-background-networking",
    "--disable-component-update",
    "--disable-sync",
    "--disable-extensions",
    "--disable-component-extensions-with-background-pages",
    "--disable-default-apps",
    "--no-pings",
    "--disable-domain-reliability",
    "--disable-breakpad",
    "--disable-client-side-phishing-detection",
    "--disable-renderer-backgrounding",
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1",
    "--hide-scrollbars",
    "--mute-audio",
    "--password-store=basic",
    "--use-mock-keychain",
    "--force-color-profile=srgb",
)

Error = Annotated[str, Field(min_length=1, max_length=ERROR_MAX_CHARS)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LookVariant(_Model):
    name: str
    dials: dict[str, DialValue]
    room: SceneObject | None = None


class LookSamples(_Model):
    motion: int = Field(ge=1, le=SAMPLES_MAX)
    variants: list[LookVariant] = Field(max_length=VARIANTS_MAX)
    screenshots: bool = True


class LookConfig(_Model):
    chrome: str
    timeout_s: float = Field(gt=0)
    out: Path
    headless: bool = True
    port: int = Field(default=0, ge=0, le=65535)


class StepLook(_Model):
    n: int
    samples: list[LayoutReport] = Field(max_length=SAMPLES_MAX)
    end: LayoutReport
    screenshot: str | None


class RestoreLook(_Model):
    n: int
    show: LayoutReport


class VariantLook(_Model):
    name: str
    ends: list[LayoutReport]


class LookResult(_Model):
    opening: LayoutReport | None
    steps: list[StepLook]
    restore: list[RestoreLook]
    variants: list[VariantLook]
    errors: list[Error] = Field(max_length=ERRORS_MAX)
    ms: int = Field(ge=0)
    tables: dict[str, CustomTable] = Field(default_factory=dict)


class _Tables(_Model):
    tables: dict[str, CustomTable]
    failures: dict[str, Error]


class LookRequest(_Model):
    scene: SceneData
    samples: LookSamples
    config: LookConfig


# call raises RuntimeError for whatever the page throws, so a broken step ends the plan as a finding
class LookPage(Protocol):
    async def call(self, name: str, *args: object) -> object: ...

    async def screenshot(self, path: Path) -> None: ...


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _failed(reason: str, start: float) -> LookResult:
    return LookResult(
        opening=None,
        steps=[],
        restore=[],
        variants=[],
        errors=[reason[:ERROR_MAX_CHARS]],
        ms=_ms(start),
    )


def child_env(run: Path) -> dict[str, str]:
    home = run.absolute() / "home"
    tmp = run.absolute() / "tmp"
    home.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    return {"PATH": os.environ.get("PATH", os.defpath), "HOME": str(home), "TMPDIR": str(tmp)}


def chrome_argv(config: LookConfig, profile: Path) -> list[str]:
    width, height = VIEWPORT
    placement = "--headless=new" if config.headless else "--window-position=-3000,-3000"
    return [
        config.chrome,
        *CHROME_FLAGS,
        "--remote-debugging-pipe",
        f"--user-data-dir={profile}",
        f"--window-size={width},{height}",
        "--force-device-scale-factor=1",
        placement,
    ]


def frame(message: dict[str, object]) -> bytes:
    return json.dumps(message).encode() + b"\0"


def unframe(buffer: bytes) -> tuple[list[dict[str, object]], bytes]:
    *whole, rest = buffer.split(b"\0")
    return [json.loads(part) for part in whole], rest


async def _stop(process: subprocess.Popen[bytes]) -> None:
    process.stdin.close()
    process.stdout.close()
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        await asyncio.to_thread(process.wait)
        return
    except PermissionError:
        logger.warning("look.kill_refused pid=%d signal=SIGTERM", process.pid)
    with contextlib.suppress(subprocess.TimeoutExpired):
        await asyncio.to_thread(process.wait, STOP_GRACE_S)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        logger.warning("look.kill_refused pid=%d signal=SIGKILL", process.pid)
    await asyncio.to_thread(process.wait)


def _spawn(command: list[str], run: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=child_env(run),
        start_new_session=True,
        bufsize=0,
    )


async def _stop_spawned(spawn: asyncio.Future[subprocess.Popen[bytes]]) -> None:
    await asyncio.wait([spawn])
    if spawn.exception() is None:
        await _stop(spawn.result())


async def look(
    scene: SceneData,
    *,
    samples: LookSamples,
    config: LookConfig,
    command: Sequence[str] = CHILD,
) -> LookResult:
    start = time.perf_counter()
    request = LookRequest(scene=scene, samples=samples, config=config).model_dump_json()
    # Forking the tutor on the loop thread stalls the loop until the child execs.
    spawn = asyncio.ensure_future(asyncio.to_thread(_spawn, list(command), config.out))
    try:
        process = await asyncio.shield(spawn)
    except asyncio.CancelledError:
        await asyncio.shield(_stop_spawned(spawn))
        raise
    loop = asyncio.get_running_loop()
    read: asyncio.ReadTransport | None = None
    write: asyncio.WriteTransport | None = None
    try:
        async with asyncio.timeout(config.timeout_s):
            reader = asyncio.StreamReader(limit=LOOK_RESULT_MAX_BYTES)
            read, _ = await loop.connect_read_pipe(
                lambda: asyncio.StreamReaderProtocol(reader), process.stdout
            )
            write, protocol = await loop.connect_write_pipe(
                asyncio.streams.FlowControlMixin, process.stdin
            )
            writer = asyncio.StreamWriter(write, protocol, None, loop)
            writer.write(request.encode() + b"\n")
            # A child that dies before reading its request still ends in its exit code below.
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                await writer.drain()
            writer.close()
            line = await reader.readline()
            code = await asyncio.to_thread(process.wait)
    except TimeoutError:
        return _failed(f"the look check timed out after {config.timeout_s}s", start)
    except (ValueError, asyncio.LimitOverrunError):
        return _failed(f"the look result is over {LOOK_RESULT_MAX_BYTES} bytes", start)
    finally:
        # Each transport drops its descriptor from the selector now, so _stop may close the files.
        # A closing write transport still holding request bytes stays registered until they drain.
        if write is not None and (not write.is_closing() or write.get_write_buffer_size() > 0):
            write.abort()
        if read is not None:
            read.close()
        await asyncio.shield(_stop(process))
    if not line:
        return _failed(f"the look check ended without a result (exit {code})", start)
    try:
        return LookResult.model_validate_json(line)
    except ValidationError as error:
        return _failed(f"the look result is malformed: {error.errors()[0]['msg']}", start)


def _checked(raw: object, stage: str, n: int) -> LayoutReport:
    match read_report(raw):
        case LayoutReport() as report:
            return report
        case problem:
            raise RuntimeError(f"the runtime sent a malformed report at {stage} {n}: {problem}")


async def _played(page: LookPage, n: int, count: int) -> tuple[list[LayoutReport], LayoutReport]:
    raw = await page.call("play", n, count)
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("samples"), list)
        or len(raw["samples"]) > SAMPLES_MAX
    ):
        raise RuntimeError(
            f"the runtime sent a malformed report at play {n}: "
            f"a play answer is at most {SAMPLES_MAX} samples and an end"
        )
    played = [_checked(each, "play", n) for each in raw["samples"]]
    return played, _checked(raw.get("end"), "play", n)


async def _tables(page: LookPage, scene: SceneData) -> tuple[dict[str, CustomTable], list[str]]:
    dials = {dial.name: dial for dial in scene.dials}
    pieces = [
        {
            "name": piece.name,
            "reads": piece.reads,
            "ranges": {name: [dials[name].low, dials[name].high] for name in piece.reads},
            "size": list(piece.size),
            "code": piece.code,
        }
        for piece in scene.custom
    ]
    try:
        answer = _Tables.model_validate(await page.call("tables", pieces))
    except ValidationError as error:
        raise RuntimeError(
            f"the runtime sent a malformed tables answer: {error.errors()[0]['msg']}"
        ) from None
    failures = [
        f"the custom piece {name} built no table: {reason}"[:ERROR_MAX_CHARS]
        for name, reason in answer.failures.items()
    ]
    return answer.tables, failures


async def run_plan(
    page: LookPage, scene: SceneData, samples: LookSamples, shots: Path
) -> LookResult:
    start = time.perf_counter()
    steps = range(1, len(scene.steps) + 1)
    result = LookResult(opening=None, steps=[], restore=[], variants=[], errors=[], ms=0)
    try:
        if scene.custom:
            result.tables, failures = await _tables(page, scene)
            result.errors.extend(failures)
            if failures:
                result.ms = _ms(start)
                return result
            pieces = [
                piece.model_copy(update={"table": result.tables.get(piece.name)})
                for piece in scene.custom
            ]
            scene = scene.model_copy(update={"custom": pieces})
        data = scene.model_dump(mode="json")
        result.opening = _checked(await page.call("load", data), "load", 0)
        if result.opening.failed is not None:
            result.ms = _ms(start)
            return result
        for n in steps:
            played, end = await _played(page, n, samples.motion)
            screenshot = None
            if samples.screenshots:
                path = shots / f"step-{n}.png"
                await page.screenshot(path)
                screenshot = str(path)
            result.steps.append(StepLook(n=n, samples=played, end=end, screenshot=screenshot))
        for n in steps:
            _checked(await page.call("load", data), "load", n)
            shown = _checked(await page.call("show", n, None), "show", n)
            result.restore.append(RestoreLook(n=n, show=shown))
        for variant in samples.variants:
            gathered = VariantLook(name=variant.name, ends=[])
            result.variants.append(gathered)
            for n in steps:
                _checked(await page.call("load", data), "load", n)
                shown = await page.call("show", n, variant.model_dump(mode="json"))
                gathered.ends.append(_checked(shown, "show", n))
    except RuntimeError as error:
        result.errors.append(str(error)[:ERROR_MAX_CHARS] or "the look page raised")
    result.ms = _ms(start)
    return result


def look_text(scene: SceneData, result: LookResult) -> str:
    loading = result.opening.failed if result.opening is not None else None
    problems = [
        *([f"loading: {loading}"] if loading is not None else []),
        *result.errors,
        *(f"step {step.n}: {step.end.failed}" for step in result.steps if step.end.failed),
        *(
            f"restoring step {restore.n}: {restore.show.failed}"
            for restore in result.restore
            if restore.show.failed
        ),
        *(
            f"{variant.name} at step {n}: {end.failed}"
            for variant in result.variants
            for n, end in enumerate(variant.ends, start=1)
            if end.failed
        ),
    ]
    findings = "\n".join(["Problems:", *(f"- {problem}" for problem in problems)])
    if not problems:
        findings = "Problems: none."
    return "\n\n".join([*describe(scene, [step.end for step in result.steps]), findings])


def _thrown(details: dict[str, Any]) -> str:
    exception = details.get("exception", {})
    return exception.get("description") or details.get("text") or "the look page threw"


def _shown(argument: dict[str, Any]) -> str:
    if "value" in argument:
        return str(argument["value"])
    return str(argument.get("description", argument.get("type", "")))


class Cdp:
    def __init__(self, write: asyncio.WriteTransport, read: asyncio.StreamReader) -> None:
        self.page_session: str | None = None
        self.loaded = asyncio.Event()
        self.errors: list[str] = []
        self._write = write
        self._read = read
        self._next = 0
        self._calls: dict[int, tuple[str, asyncio.Future[dict[str, Any]]]] = {}
        self._workers: set[str] = set()
        self._requests: dict[tuple[str, str], str] = {}
        self._detached: set[str] = set()
        self._tasks: set[asyncio.Task[None]] = set()
        self._closed = False
        self._pumping = asyncio.create_task(self._pump())

    @classmethod
    async def open(cls, command_fd: int, event_fd: int) -> Self:
        loop = asyncio.get_running_loop()
        read = asyncio.StreamReader()
        await loop.connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(read), os.fdopen(event_fd, "rb", buffering=0)
        )
        write, _ = await loop.connect_write_pipe(
            asyncio.Protocol, os.fdopen(command_fd, "wb", buffering=0)
        )
        return cls(write, read)

    async def send(
        self, method: str, params: dict[str, Any] | None = None, session: str | None = None
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError(f"chrome closed its pipe before {method}")
        self._next += 1
        message: dict[str, Any] = {"id": self._next, "method": method, "params": params or {}}
        if session is not None:
            message["sessionId"] = session
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._calls[self._next] = (method, future)
        self._write.write(frame(message))
        return await future

    def error(self, text: str) -> None:
        if len(self.errors) < ERRORS_MAX:
            self.errors.append(text[:ERROR_MAX_CHARS] or "the look page logged an empty error")

    async def _pump(self) -> None:
        cause = "chrome closed its pipe"
        try:
            rest = b""
            while chunk := await self._read.read(CDP_READ_BYTES):
                messages, rest = unframe(rest + chunk)
                for message in messages:
                    self._dispatch(message)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            cause = f"the cdp pipe broke: {type(error).__name__}: {error}"
        self._closed = True
        for method, future in self._calls.values():
            if not future.done():
                future.set_exception(RuntimeError(f"{cause} during {method}"))
        self._calls.clear()

    def _dispatch(self, message: dict[str, Any]) -> None:
        if "id" in message:
            method, future = self._calls.pop(message["id"], ("", None))
            if future is None or future.done():
                return
            if "error" in message:
                failure = message["error"].get("message", "no message")
                future.set_exception(RuntimeError(f"{method} failed: {failure}"))
            else:
                future.set_result(message.get("result", {}))
            return
        method = message.get("method")
        params = message.get("params", {})
        session = message.get("sessionId")
        if method == "Target.attachedToTarget":
            self._spawn(self._attached(params))
        elif method == "Target.detachedFromTarget":
            self._detached.add(params["sessionId"])
        elif method == "Fetch.requestPaused":
            self._spawn(self._fail(params, session))
        elif method == "Network.requestWillBeSent" and session in self._workers:
            request = params["request"]
            self._requests[session, params["requestId"]] = request["url"]
            logger.info("look.worker.request url=%s method=%s", request["url"], request["method"])
        elif method == "Network.loadingFinished" and session in self._workers:
            self._requests.pop((session, params["requestId"]), None)
        elif method == "Network.loadingFailed" and session in self._workers:
            url = self._requests.pop((session, params["requestId"]), None)
            if params.get("blockedReason"):
                logger.info("look.worker.blocked url=%s reason=%s", url, params["blockedReason"])
        elif session is None or session != self.page_session:
            return
        elif method == "Page.loadEventFired":
            self.loaded.set()
        elif method == "Runtime.exceptionThrown":
            self.error(_thrown(params["exceptionDetails"]))
        elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
            self.error(" ".join(_shown(argument) for argument in params.get("args", [])))

    def _spawn(self, coroutine: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._settled)

    def _settled(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (exception := task.exception()) is not None:
            self.error(f"the look check lost a worker event: {exception}")

    # The pipe is ordered, so a target's detach is dispatched before the error answering any
    # command sent to it afterwards; a stage frame disposed as soon as it attaches ends this way.
    async def _attached(self, params: dict[str, Any]) -> None:
        session = params["sessionId"]
        try:
            kind = params["targetInfo"]["type"]
            if kind in WORKER_TYPES:
                self._workers.add(session)
                await self.send("Network.enable", {}, session)
                try:
                    await self.send("Fetch.enable", {"patterns": [{"urlPattern": "*"}]}, session)
                except RuntimeError:
                    logger.info("look.fetch.unavailable url=%s", params["targetInfo"].get("url"))
                await self.send("Target.setAutoAttach", AUTO_ATTACH, session)
            elif kind == "iframe":
                # Fetch stays off: the stage frame loads its own /motion/ and /vendor/ scripts.
                await self.send("Target.setAutoAttach", AUTO_ATTACH, session)
            await self.send("Runtime.runIfWaitingForDebugger", {}, session)
        except RuntimeError:
            if session not in self._detached:
                raise

    async def _fail(self, params: dict[str, Any], session: str | None) -> None:
        failure = {"requestId": params["requestId"], "errorReason": "BlockedByClient"}
        await self.send("Fetch.failRequest", failure, session)
        logger.info("look.fetch.failed url=%s", params["request"]["url"])


class CdpPage:
    def __init__(self, cdp: Cdp, window: str) -> None:
        self._cdp = cdp
        self._window = window

    async def call(self, name: str, *args: object) -> object:
        params = {
            "functionDeclaration": CALL,
            "objectId": self._window,
            "arguments": [{"value": name}, {"value": list(args)}],
            "awaitPromise": True,
            "returnByValue": True,
        }
        answer = await self._cdp.send("Runtime.callFunctionOn", params, self._cdp.page_session)
        if "exceptionDetails" in answer:
            raise RuntimeError(_thrown(answer["exceptionDetails"]))
        return answer["result"].get("value")

    async def screenshot(self, path: Path) -> None:
        width, height = VIEWPORT
        clip = {"x": 0, "y": 0, "width": width, "height": height, "scale": 1}
        params = {"format": "png", "clip": clip}
        shot = await self._cdp.send("Page.captureScreenshot", params, self._cdp.page_session)
        path.write_bytes(base64.b64decode(shot["data"]))


async def _opened(cdp: Cdp, port: int) -> CdpPage:
    target = await cdp.send("Target.createTarget", {"url": "about:blank"})
    attached = await cdp.send(
        "Target.attachToTarget", {"targetId": target["targetId"], "flatten": True}
    )
    session = cdp.page_session = attached["sessionId"]
    await cdp.send("Page.enable", {}, session)
    await cdp.send("Runtime.enable", {}, session)
    await cdp.send("Target.setAutoAttach", AUTO_ATTACH, session)
    # --window-size sizes the window, and the page inside it comes out shorter than the window
    width, height = VIEWPORT
    metrics = {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False}
    await cdp.send("Emulation.setDeviceMetricsOverride", metrics, session)
    cdp.loaded.clear()
    navigated = await cdp.send("Page.navigate", {"url": f"http://{HOST}:{port}/look.html"}, session)
    if "errorText" in navigated:
        raise RuntimeError(f"the look page did not load: {navigated['errorText']}")
    await cdp.loaded.wait()
    window = await cdp.send("Runtime.evaluate", {"expression": "window"}, session)
    page = CdpPage(cdp, window["result"]["objectId"])
    await page.call("mount", THEME.model_dump(mode="json"), "manual")
    return page


async def _drive(cdp: Cdp, request: LookRequest, port: int, shots: Path) -> LookResult:
    start = time.perf_counter()
    try:
        page = await _opened(cdp, port)
    except RuntimeError as error:
        result = _failed(str(error) or "the look page did not open", start)
    else:
        shots.mkdir(exist_ok=True)
        result = await run_plan(page, request.scene, request.samples, shots)
    result.errors = [*result.errors, *cdp.errors][:ERRORS_MAX]
    return result


async def _child(request: LookRequest) -> None:
    config = request.config
    out = config.out.absolute()
    runner = web.AppRunner(
        create_app(CLIENT_ROOT, look=True), access_log=logging.getLogger("look.serve")
    )
    await runner.setup()
    try:
        await web.TCPSite(runner, HOST, config.port).start()
        port = runner.addresses[0][1]
        command_read, command_write = os.pipe()
        event_read, event_write = os.pipe()
        chrome = await asyncio.create_subprocess_exec(
            "/bin/bash",
            "-c",
            WRAPPER,
            "look-chrome",
            str(command_read),
            str(event_write),
            str(out / CHROME_PID),
            *chrome_argv(config, out / "profile"),
            "about:blank",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            env=child_env(out),
            pass_fds=(command_read, event_write),
        )
        os.close(command_read)
        os.close(event_write)
        cdp = await Cdp.open(command_write, event_read)
        try:
            result = await _drive(cdp, request, port, out / "shots")
            sys.stdout.write(result.model_dump_json() + "\n")
            sys.stdout.flush()
        finally:
            # the parent waits for this exit after the result line, so a Chrome that ignores
            # Browser.close must not turn a finished look into a timeout
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(STOP_GRACE_S):
                    with contextlib.suppress(RuntimeError):
                        await cdp.send("Browser.close")
                    await chrome.wait()
            if chrome.returncode is None:
                chrome.kill()
                await chrome.wait()
    finally:
        await runner.cleanup()


def main() -> None:
    raw = sys.stdin.buffer.readline(REQUEST_MAX_BYTES + 1)
    if len(raw) > REQUEST_MAX_BYTES:
        sys.exit(f"the look request is over {REQUEST_MAX_BYTES} bytes")
    request = LookRequest.model_validate_json(raw)
    request.config.out.mkdir(parents=True, exist_ok=True)
    log = os.open(request.config.out / "child.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.dup2(log, 2)
    os.close(log)
    logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s", stream=sys.stderr)
    asyncio.run(_child(request))


if __name__ == "__main__":
    main()
