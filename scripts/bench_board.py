"""Time from a direct data line being read to the page's direct.drawn for its picture, or with
--scene from a graph scene's push to its direct.drawn.

Serves the real page to headless Chrome over a real connection. No reasoning model, recognizer
or synthesizer runs, and no key is read.
"""

import argparse
import asyncio
import json
import math
import shutil
import signal
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, NamedTuple

import aiohttp
from aiohttp import web
from pydantic import ValidationError

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.live_session import LOADED, Cdp, _chrome_args, devtools_port, silent_wav, stop
from tutor.config import Settings
from tutor.direct.lesson import Lesson
from tutor.direct.scene import StageScene, compiled, sends
from tutor.signaling import HOST, SessionRequest, create_app
from tutor.transport import Connection
from tutor.visuals import DirectDrawn, DirectOutline, DirectPicture, DirectScene, VisualChannel

STATES = REPO / "tests" / "js" / "fixtures" / "direct_states.json"
PICTURE_LINES = ("ARRAY", "ARROWS", "TABLE", "ROW", "STEP", "MARK", "CLEAR")
SAMPLES = 24
WARMUPS = 3
DRAWN_S = 10.0
CONNECT_S = 60.0
LOAD_S = 30.0
SILENCE_S = 10.0
SUBMIT = (
    "(() => { const c = document.querySelector('.composer');"
    " c.querySelector('.subject').value = 'board bench';"
    " c.querySelector('.connect').click(); return true; })()"
)


class Draw(NamedTuple):
    state: str
    before: list[str]
    line: str


def p90(values: list[int]) -> int:
    return sorted(values)[math.ceil(0.9 * len(values)) - 1]


def summary(times: list[int], span: str = "data line") -> str:
    return (
        f"{span} to direct.drawn  n={len(times)} median={int(statistics.median(times))}ms "
        f"p90={p90(times)}ms max={max(times)}ms\n"
        f"(plus {WARMUPS} discarded warm-ups)"
    )


def draws(states: list[dict[str, Any]], count: int) -> list[Draw]:
    pictured = []
    for state in states:
        if state["picture"] is None:
            continue
        lines = state["lines"]
        last = max(i for i, line in enumerate(lines) if line.partition(":")[0] in PICTURE_LINES)
        pictured.append(Draw(state["name"], lines[:last], lines[last]))
    return [pictured[i % len(pictured)] for i in range(count)]


async def _answer(
    answers: asyncio.Queue[tuple[float, DirectDrawn]], seq: int
) -> tuple[float, bool]:
    while True:
        at, drawn = await answers.get()
        if drawn.seq == seq:
            return at, drawn.ok


def _listen(connection: Connection) -> asyncio.Queue[tuple[float, DirectDrawn]]:
    answers: asyncio.Queue[tuple[float, DirectDrawn]] = asyncio.Queue()

    def heard(payload: dict[str, object]) -> None:
        if payload.get("type") != "direct.drawn":
            return
        try:
            drawn = DirectDrawn.model_validate(payload)
        except ValidationError:
            return
        answers.put_nowait((time.perf_counter(), drawn))

    connection.on_json(heard)
    return answers


async def run(connection: Connection, plan: list[Draw], out: Path, bound_s: float = DRAWN_S) -> int:
    answers = _listen(connection)
    channel = VisualChannel(connection)
    await channel.push(DirectOutline(parts=[]))
    times: list[int] = []
    with (out / "draws.jsonl").open("w") as rows:
        for n, draw in enumerate(plan):
            # VisualChannel numbers its pushes from 1, and the outline took the first.
            seq = n + 2
            draft = Lesson("board bench").draft()
            draft.feed("".join(f"{line}\n" for line in draw.before))
            start = time.perf_counter()
            (shown,) = draft.feed(draw.line) + draft.close()
            await channel.push(DirectPicture(picture=shown.picture, lead_ms=0))
            try:
                at, ok = await asyncio.wait_for(_answer(answers, seq), bound_s)
            except TimeoutError:
                print(f"no direct.drawn for seq {seq} in {bound_s:g} s", file=sys.stderr)
                return 1
            ms = int((at - start) * 1000)
            warmup = n < WARMUPS
            row = {
                "seq": seq,
                "state": draw.state,
                "line": draw.line,
                "warmup": warmup,
                "ok": ok,
                "line_to_drawn_ms": ms,
            }
            rows.write(json.dumps(row) + "\n")
            if not ok:
                print(f"the page refused the picture at seq {seq} ({draw.state})", file=sys.stderr)
                return 1
            if not warmup:
                times.append(ms)
    print(summary(times))
    return 0


def graph(n: int) -> StageScene:
    return StageScene(
        scene_id=f"bench-{n}",
        nodes=["A", "B", "C", "D", "E"],
        links=[("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"), ("C", "E"), ("D", "E")],
        row="queue",
        drawn_row=True,
        items=["A"],
        visited=[],
        steps=[],
        folded=False,
    )


async def run_scenes(
    connection: Connection, count: int, out: Path, bound_s: float = DRAWN_S
) -> int:
    answers = _listen(connection)
    channel = VisualChannel(connection)
    await channel.push(DirectOutline(parts=[]))
    times: list[int] = []
    with (out / "draws.jsonl").open("w") as rows:
        for n in range(count):
            # A new id each time, so every sample is a first draw over the scene before it.
            (send,) = sends(graph(n + 1))
            data = await asyncio.to_thread(compiled, send.scene)
            scene = DirectScene(
                scene_id=send.scene.scene_id, version=n + 1, data=data, play=send.play
            )
            seq = n + 2
            start = time.perf_counter()
            await channel.push(scene)
            try:
                at, ok = await asyncio.wait_for(_answer(answers, seq), bound_s)
            except TimeoutError:
                print(f"no direct.drawn for seq {seq} in {bound_s:g} s", file=sys.stderr)
                return 1
            ms = int((at - start) * 1000)
            warmup = n < WARMUPS
            row = {
                "seq": seq,
                "scene_id": scene.scene_id,
                "warmup": warmup,
                "ok": ok,
                "push_to_drawn_ms": ms,
            }
            rows.write(json.dumps(row) + "\n")
            if not ok:
                print(
                    f"the page refused the scene at seq {seq} ({scene.scene_id})", file=sys.stderr
                )
                return 1
            if not warmup:
                times.append(ms)
    print(summary(times, "scene push"))
    return 0


def sample_count(text: str) -> int:
    count = int(text)
    if count < 1:
        raise argparse.ArgumentTypeError(f"expected at least 1 sample, not {count}")
    return count


def out_folder(text: str) -> Path:
    # Chrome does not read a relative fake-microphone file.
    return Path(text).resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=sample_count, default=SAMPLES)
    parser.add_argument("--out", type=out_folder, required=True)
    parser.add_argument("--scene", action="store_true")
    return parser


async def submit(cdp: Cdp, url: str) -> str | None:
    await cdp.call("Page.navigate", {"url": url})
    deadline = time.monotonic() + LOAD_S
    while not await cdp.evaluate(LOADED):
        if time.monotonic() > deadline:
            return f"page at {url} did not load in {LOAD_S:g} s"
        await asyncio.sleep(0.2)
    if await cdp.evaluate(SUBMIT) is not True:
        return f"the composer at {url} did not start the lesson"
    return None


async def main() -> int:
    args = build_parser().parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    plan = draws(json.loads(STATES.read_text()), WARMUPS + args.samples)
    wav = out / "silent.wav"
    silent_wav(wav, SILENCE_S)
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    opened: asyncio.Future[Connection] = loop.create_future()

    def on_connection(connection: Connection, request: SessionRequest) -> None:
        # The page sends its theme as the channel opens, so the first message means it is open.
        def first(payload: dict[str, object]) -> None:
            if not opened.done():
                opened.set_result(connection)

        connection.on_json(first)

    runner = web.AppRunner(create_app(on_connection=on_connection))
    chrome: asyncio.subprocess.Process | None = None
    profile = Path(tempfile.mkdtemp(prefix="chrome-", dir=out))
    try:
        await runner.setup()
        await web.TCPSite(runner, HOST, 0).start()
        url = f"http://{HOST}:{runner.addresses[0][1]}/"
        # Settings() would demand the reasoning key, which this run never uses.
        binary = Settings.model_fields["look_chrome"].default
        with (out / "chrome.stderr").open("wb") as sink:
            chrome = await asyncio.create_subprocess_exec(
                *_chrome_args(binary, profile, wav, scale=1.0),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=sink,
                start_new_session=True,
            )
        port = await devtools_port(profile, chrome)
        if port is None:
            print("chrome gave no devtools port", file=sys.stderr)
            return 1
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://{HOST}:{port}/json/list") as reply:
                targets = await reply.json()
            page = next((target for target in targets if target["type"] == "page"), None)
            if page is None:
                print("chrome listed no page target", file=sys.stderr)
                return 1
            async with http.ws_connect(page["webSocketDebuggerUrl"], max_msg_size=0) as ws:
                cdp = Cdp(ws, out)
                pump = asyncio.create_task(cdp.pump())
                try:
                    fault = await submit(cdp, url)
                    if fault is not None:
                        print(fault, file=sys.stderr)
                        return 1
                    try:
                        connection = await asyncio.wait_for(opened, CONNECT_S)
                    except TimeoutError:
                        print(f"the page never connected in {CONNECT_S:g} s", file=sys.stderr)
                        return 1
                    if args.scene:
                        return await run_scenes(connection, WARMUPS + args.samples, out)
                    return await run(connection, plan, out)
                finally:
                    pump.cancel()
                    await asyncio.gather(pump, return_exceptions=True)
    finally:
        if chrome is not None:
            await stop(chrome)
        await runner.cleanup()
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
