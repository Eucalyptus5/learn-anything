"""Time from a spoken answer's last word to the tutor's first sound, heard in the page.

Boots the tutor on the direct path and plays recorded answers into the real page through a
WebAudio microphone, one a turn. Every reply is a real model call.
"""

import argparse
import asyncio
import base64
import json
import math
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, NamedTuple

import aiohttp
from pydantic import BaseModel, TypeAdapter, ValidationError

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.live_session import (
    CONNECT_S,
    LOAD_S,
    LOADED,
    READY_S,
    SILENCE_S,
    Cdp,
    _chrome_args,
    _tutor_env,
    append,
    devtools_port,
    ready,
    silent_wav,
    stop,
)
from tutor.config import settings
from tutor.signaling import HOST

CLIP_RATE = 16000
QUIET_S = 1.0
POLL_S = 0.2
SECONDS = 1800.0
BAR_MS = 10_000
MIN_WAITS = 30
MIN_LESSONS = 3
CODES = {"PASS": 0, "MISS": 1, "REFUSED": 2}
ACCESSIBLE = ("local.natively.chrome-accessible", "chrome (accessible)")

PAGE = r"""
(() => {
  const devices = navigator.mediaDevices;
  const real = devices.getUserMedia.bind(devices);
  let ctx = null;
  let sink = null;
  const open = async () => {
    if (ctx === null) {
      ctx = new AudioContext();
      sink = ctx.createMediaStreamDestination();
      // An idle destination sends no packets at all; a zero source keeps silence flowing.
      const zero = ctx.createConstantSource();
      zero.offset.value = 0;
      zero.connect(sink);
      zero.start();
    }
    await ctx.resume();
  };
  devices.getUserMedia = async (constraints) => {
    if (!constraints || !constraints.audio) return real(constraints);
    await open();
    return new MediaStream([sink.stream.getAudioTracks()[0].clone()]);
  };
  const LEVEL = 0.01;
  const HANGOVER_MS = 500;
  const heard = {done: [], open: null};
  const seen = [];
  const meters = [];
  const listen = () => {
    const now = Date.now();
    let loud = false;
    for (const {analyser, frame} of meters) {
      analyser.getFloatTimeDomainData(frame);
      let sum = 0;
      for (const v of frame) sum += v * v;
      if (Math.sqrt(sum / frame.length) > LEVEL) loud = true;
    }
    if (loud) {
      if (heard.open === null) heard.open = [now, now];
      else heard.open[1] = now;
    } else if (heard.open !== null && now - heard.open[1] > HANGOVER_MS) {
      heard.done.push(heard.open);
      heard.open = null;
    }
  };
  window.RTCPeerConnection = class extends RTCPeerConnection {
    constructor(...args) {
      super(...args);
      // Chrome feeds a remote track to WebAudio only while a media element plays it; the page's
      // own audio element does, so this meter hears what the learner hears.
      this.addEventListener("track", async (event) => {
        if (event.track.kind !== "audio") return;
        await open();
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 2048;
        ctx.createMediaStreamSource(new MediaStream([event.track])).connect(analyser);
        meters.push({analyser, frame: new Float32Array(analyser.fftSize)});
        if (meters.length === 1) setInterval(listen, 50);
      });
    }
    createDataChannel(...args) {
      const channel = super.createDataChannel(...args);
      channel.addEventListener("message", (event) => {
        const payload = JSON.parse(event.data);
        const row = {t: Date.now(), type: payload.type};
        for (const key of ["state", "interrupted", "kind"]) {
          if (key in payload) row[key] = payload[key];
        }
        seen.push(row);
      });
      return channel;
    }
  };
  window.__bench = {
    async play(b64, rate) {
      await open();
      const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      const pcm = new Int16Array(bytes.buffer);
      const buffer = ctx.createBuffer(1, pcm.length, rate);
      const samples = buffer.getChannelData(0);
      for (let i = 0; i < pcm.length; i++) samples[i] = pcm[i] / 32768;
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(sink);
      source.start();
      return Date.now();
    },
    take() {
      return JSON.stringify(
        {msgs: seen.splice(0), done: heard.done.splice(0), open: heard.open, at: Date.now()});
    },
  };
})();
"""
TAKE = "window.__bench.take()"


class Turn(NamedTuple):
    clip: str
    wait_ms: int | None


class Run(NamedTuple):
    lesson: str
    turns: list[Turn]


class Clip(NamedTuple):
    id: str
    speech_end_ms: int
    duration_s: float
    b64: str


class Listed(BaseModel):
    id: str
    path: str
    speech_end_ms: int


class Refused(Exception):
    pass


def p90(values: list[int]) -> int:
    return sorted(values)[math.ceil(0.9 * len(values)) - 1]


def turns(clips: list[dict[str, Any]], audio: list[dict[str, Any]]) -> list[Turn]:
    rises = sorted(row["start"] for row in audio)
    found = []
    for n, clip in enumerate(clips):
        said = clip["t"] + clip["speech_end_ms"] / 1000
        until = clips[n + 1]["t"] if n + 1 < len(clips) else math.inf
        rise = next((at for at in rises if said < at < until), None)
        found.append(Turn(clip["id"], None if rise is None else round((rise - said) * 1000)))
    return found


def waits(runs: list[Run]) -> list[int]:
    return [turn.wait_ms for run in runs for turn in run.turns if turn.wait_ms is not None]


def table(runs: list[Run]) -> str:
    lesson = max(len(run.lesson) for run in runs)
    clip = max((len(turn.clip) for run in runs for turn in run.turns), default=0)
    return "\n".join(
        f"{run.lesson:<{lesson}}  {turn.clip:<{clip}}  "
        f"{'no reply' if turn.wait_ms is None else turn.wait_ms}"
        for run in runs
        for turn in run.turns
    )


def _figures(runs: list[Run]) -> str:
    times = waits(runs)
    played = sum(len(run.turns) for run in runs)
    spread = (
        f" median={int(statistics.median(times))}ms p90={p90(times)}ms max={max(times)}ms"
        if times
        else ""
    )
    return f"n={len(times)}{spread} no_reply={played - len(times)}"


def summary(runs: list[Run]) -> str:
    lines = [f"{run.lesson}  {_figures([run])}" for run in runs]
    lines.append(f"last word to first tutor sound  lessons={len(runs)} {_figures(runs)}")
    return "\n".join(lines)


def verdict(times: list[int], lessons: int) -> str:
    if len(times) < MIN_WAITS or lessons < MIN_LESSONS:
        return "REFUSED"
    return "PASS" if p90(times) <= BAR_MS else "MISS"


def bar_line(times: list[int], lessons: int) -> str:
    found = verdict(times, lessons)
    if found == "REFUSED":
        return f"M7 REFUSED n={len(times)} lessons={lessons}"
    return "M7 PASS" if found == "PASS" else f"M7 MISS p90={p90(times)}"


class Pacer:
    def __init__(self) -> None:
        self.listening_at: float | None = None

    def state(self, state: str, interrupted: bool, at: float) -> None:
        self.listening_at = at if state == "listening" and not interrupted else None

    def played(self) -> None:
        self.listening_at = None

    def ready(self, audible: bool, heard_end: float | None, now: float) -> bool:
        if audible or self.listening_at is None:
            return False
        quiet_since = self.listening_at if heard_end is None else max(heard_end, self.listening_at)
        return now - quiet_since >= QUIET_S


def measure(folders: list[Path]) -> int:
    runs = []
    for folder in folders:
        rows = []
        for name in ("clips.jsonl", "tutor_audio.jsonl"):
            path = folder / name
            if not path.is_file():
                print(f"refused: {folder} holds no {name}", file=sys.stderr)
                return 2
            rows.append([json.loads(line) for line in path.read_text().splitlines()])
        runs.append(Run(folder.resolve().name, turns(*rows)))
    times = waits(runs)
    print(table(runs))
    print(summary(runs))
    print(bar_line(times, len(runs)))
    return CODES[verdict(times, len(runs))]


def accessible_running(processes: str, pid: int) -> bool:
    rows = [line.split(None, 2) for line in processes.splitlines()]
    parents = {int(row[0]): int(row[1]) for row in rows}
    above: set[int] = set()
    # A shell that launched the bench may quote the app's name in its own command line.
    while pid in parents and pid not in above:
        above.add(pid)
        pid = parents[pid]
    return any(
        int(row[0]) not in above and any(name in row[2].lower() for name in ACCESSIBLE)
        for row in rows
        if len(row) == 3
    )


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        return probe.getsockname()[1]


def load(listed: Listed, folder: Path) -> Clip:
    path = folder / listed.path
    with wave.open(str(path)) as clip:
        if (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) != (CLIP_RATE, 1, 2):
            raise ValueError(f"{path} is not 16 kHz mono 16-bit")
        frames = clip.getnframes()
        b64 = base64.b64encode(clip.readframes(frames)).decode()
    return Clip(listed.id, listed.speech_end_ms, frames / CLIP_RATE, b64)


def chosen(path: Path, ids: list[str]) -> list[Clip]:
    if not path.is_file():
        raise Refused(f"{path} is not a file")
    try:
        entries = TypeAdapter(list[Listed]).validate_json(path.read_bytes())
    except ValidationError:
        raise Refused(f"{path} is not a list of clips with id, path and speech_end_ms") from None
    listed = {entry.id: entry for entry in entries}
    unknown = [name for name in ids if name not in listed]
    if unknown:
        raise Refused(f"{path} holds no {', '.join(unknown)}")
    try:
        return [load(listed[name], path.parent) for name in ids]
    except (OSError, wave.Error, ValueError) as error:
        raise Refused(str(error)) from None


async def play(cdp: Cdp, b64: str) -> float | None:
    reply = await cdp.call(
        "Runtime.evaluate",
        {
            "expression": f"window.__bench.play({json.dumps(b64)}, {CLIP_RATE})",
            "awaitPromise": True,
            "returnByValue": True,
        },
    )
    value = reply.get("result", {}).get("value")
    return value / 1000 if isinstance(value, int | float) else None


async def drive(args: argparse.Namespace, clips: list[Clip], cdp: Cdp, url: str) -> int:
    out: Path = args.out
    await cdp.call("Page.enable")
    await cdp.call("Runtime.enable")
    await cdp.call("Log.enable")
    await cdp.call("Page.addScriptToEvaluateOnNewDocument", {"source": PAGE})
    await cdp.call("Page.navigate", {"url": url})
    deadline = time.monotonic() + LOAD_S
    while not await cdp.evaluate(LOADED):
        if time.monotonic() > deadline:
            print(f"page at {url} did not load in {LOAD_S:g} s", file=sys.stderr)
            return 1
        await asyncio.sleep(POLL_S)
    fill = (
        "(() => { const c = document.querySelector('.composer');"
        f" c.querySelector('.subject').value = {json.dumps(args.subject)};"
        " c.querySelector('.connect').click(); return true; })()"
    )
    if await cdp.evaluate(fill) is not True:
        print(f"the composer at {url} did not start the lesson", file=sys.stderr)
        return 1
    start = time.monotonic()
    pacer, sent, received, reason = Pacer(), 0, 0, "seconds"
    heard_end: float | None = None
    while True:
        elapsed = time.monotonic() - start
        value = await cdp.evaluate(TAKE)
        if value is None:
            print("the page stopped answering", file=sys.stderr)
            return 1
        taken = json.loads(value)
        over = False
        for message in taken["msgs"]:
            received += 1
            append(out / "channel.jsonl", message)
            if message["type"] == "state":
                pacer.state(message["state"], message["interrupted"], message["t"] / 1000)
            over = over or (message["type"] == "direct.notice" and message["kind"] == "over")
        for rose, fell in taken["done"]:
            append(out / "tutor_audio.jsonl", {"start": rose / 1000, "end": fell / 1000})
            heard_end = fell / 1000
        sounding, now = taken["open"], taken["at"] / 1000
        if sounding is not None:
            heard_end = sounding[1] / 1000
        if over:
            reason = "over"
            break
        if pacer.ready(sounding is not None, heard_end, now):
            if sent == len(clips):
                reason = "replied"
                break
            clip = clips[sent]
            at = await play(cdp, clip.b64)
            if at is None:
                print(f"the page did not play {clip.id}", file=sys.stderr)
                return 1
            pacer.played()
            sent += 1
            row = {
                "id": clip.id,
                "t": at,
                "duration_s": clip.duration_s,
                "speech_end_ms": clip.speech_end_ms,
            }
            append(out / "clips.jsonl", row)
        if not received and elapsed >= CONNECT_S:
            print(f"the page never connected in {CONNECT_S:g} s", file=sys.stderr)
            return 1
        if elapsed >= args.seconds:
            break
        await asyncio.sleep(POLL_S)
    if sounding is not None:
        append(out / "tutor_audio.jsonl", {"start": sounding[0] / 1000, "end": now})
    print(f"{out}: played {sent} of {len(clips)} clips, ended by {reason}")
    return 0 if sent == len(clips) else 1


async def session(args: argparse.Namespace, clips: list[Clip], binary: str) -> int:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "clips.jsonl").touch()
    (out / "tutor_audio.jsonl").touch()
    wav = out / "silent.wav"
    silent_wav(wav, SILENCE_S)
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    port = free_port()
    log = out / "server.log"
    with log.open("wb") as sink:
        tutor = await asyncio.create_subprocess_exec(
            "uv",
            "run",
            "tutor",
            cwd=REPO,
            env={**_tutor_env(port, os.environ), "LESSON_PATH": "direct"},
            stdin=asyncio.subprocess.DEVNULL,
            stdout=sink,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
    chrome: asyncio.subprocess.Process | None = None
    profile = Path(tempfile.mkdtemp(prefix="chrome-", dir=out))
    try:
        if not await ready(log, tutor):
            print(f"tutor not ready in {READY_S:g} s, see {log}", file=sys.stderr)
            return 1
        with (out / "chrome.stderr").open("wb") as sink:
            chrome = await asyncio.create_subprocess_exec(
                *_chrome_args(binary, profile, wav, scale=1.0),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=sink,
                start_new_session=True,
            )
        devtools = await devtools_port(profile, chrome)
        if devtools is None:
            print("chrome gave no devtools port", file=sys.stderr)
            return 1
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://{HOST}:{devtools}/json/list") as reply:
                targets = await reply.json()
            page = next((target for target in targets if target["type"] == "page"), None)
            if page is None:
                print("chrome listed no page target", file=sys.stderr)
                return 1
            async with http.ws_connect(page["webSocketDebuggerUrl"], max_msg_size=0) as ws:
                cdp = Cdp(ws, out)
                pump = asyncio.create_task(cdp.pump())
                try:
                    return await drive(args, clips, cdp, f"http://{HOST}:{port}/")
                finally:
                    pump.cancel()
                    await asyncio.gather(pump, return_exceptions=True)
    finally:
        if chrome is not None:
            await stop(chrome)
        await stop(tutor)
        shutil.rmtree(profile, ignore_errors=True)


def out_folder(text: str) -> Path:
    return Path(text).resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject")
    parser.add_argument("--clips", type=Path)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--out", type=out_folder)
    parser.add_argument("--seconds", type=float, default=SECONDS)
    parser.add_argument("--measure", type=Path, nargs="+")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.measure is not None:
        return measure(args.measure)
    absent = [name for name in ("subject", "clips", "ids", "out") if getattr(args, name) is None]
    if absent:
        parser.error("a run needs " + ", ".join(f"--{name}" for name in absent))
    try:
        clips = chosen(args.clips, args.ids)
    except Refused as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return 2
    if args.out.exists() and not args.out.is_dir():
        print(f"refused: {args.out} is not a folder", file=sys.stderr)
        return 2
    if args.out.exists() and any(args.out.iterdir()):
        print(f"refused: {args.out} already holds files", file=sys.stderr)
        return 2
    try:
        cfg = settings()
    except ValidationError:
        print("refused: the settings in .env do not validate", file=sys.stderr)
        return 2
    if not Path(cfg.look_chrome).is_file():
        print(f"refused: no Chrome at {cfg.look_chrome}", file=sys.stderr)
        return 2
    processes = subprocess.run(
        ["ps", "-Ao", "pid=,ppid=,command="], capture_output=True, text=True, check=True
    ).stdout
    if accessible_running(processes, os.getpid()):
        print(
            "refused: the Chrome (accessible) app is running; it quits every Chrome",
            file=sys.stderr,
        )
        return 2
    return asyncio.run(session(args, clips, cfg.look_chrome))


if __name__ == "__main__":
    raise SystemExit(main())
