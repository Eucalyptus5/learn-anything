import argparse
import asyncio
import base64
import contextlib
import json
import os
import re
import shutil
import signal
import socket
import sys
import tempfile
import time
import wave
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import aiohttp
from pydantic import ValidationError

from tutor.config import settings
from tutor.probe import PROBE_CAP_QUESTIONS, RESULTS, WEAK
from tutor.said import fillers, says_back, stand_ins
from tutor.visuals import YOUR_PREDICTION

MARKER = "--learn-anything-live-session"
ROOT = Path(__file__).resolve().parent.parent
RATE = 48000
SILENCE_S = 10.0
READY_S = 60.0
CHROME_S = 30.0
LOAD_S = 30.0
CALL_S = 30.0
SHOT_S = 5.0
QUIET_S = 5.0
STOP_S = 5.0
CONNECT_S = 60.0
COUNTS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
STAGE_PAD = 14
QUICK_CHECK = "Quick check"
THE_STORY = "The story"
OPENING = "opening"
SCENE_COUNT = re.compile(r"\d+ of \d+")

RECORDER = r"""
(() => {
  window.__live = [];
  const keys = ["seq", "scene_id", "version", "cue_id", "chunk_id", "barrier", "epoch",
    "outcome", "reason", "step", "revision", "lead_ms", "audio_ms", "turn_id", "tag"];
  const more = new Map([
    ["caption", ["text"]],
    ["transcript", ["text"]],
    ["question.card", ["label", "setup", "text", "hint"]],
    ["example.facts", ["facts"]],
    ["state", ["state", "interrupted"]],
    ["opening.stage", ["stage"]],
  ]);
  const note = (dir, raw) => {
    let p;
    try { p = JSON.parse(raw); } catch (e) {
      window.__live.push({t: Date.now(), dir, raw: String(raw).slice(0, 200)});
      return;
    }
    const r = {t: Date.now(), dir, type: p.type};
    for (const k of [...keys, ...(more.get(p.type) ?? [])]) if (k in p) r[k] = p[k];
    window.__live.push(r);
  };
  const make = RTCPeerConnection.prototype.createDataChannel;
  RTCPeerConnection.prototype.createDataChannel = function (...a) {
    const ch = make.apply(this, a);
    ch.addEventListener("message", (e) => note("in", e.data));
    const send = ch.send.bind(ch);
    ch.send = (d) => { note("out", d); return send(d); };
    return ch;
  };
  document.addEventListener("DOMContentLoaded", () => {
    new MutationObserver((records) => {
      for (const record of records) for (const node of record.removedNodes) {
        if (node.tagName !== "IFRAME") continue;
        window.__live.push({t: Date.now(), dir: "dom", type: "iframe.removed",
          frame: node.hasAttribute("srcdoc") ? "srcdoc" : node.getAttribute("src")});
      }
    }).observe(document.querySelector(".canvas"), {childList: true, subtree: true});
  });
})();
"""

SNAP = r"""
(() => {
  const live = document.querySelector(".chip.live")?.lastElementChild?.textContent ?? null;
  const frames = [...document.querySelectorAll(".canvas iframe")].map((f) =>
    (f.hasAttribute("srcdoc") ? "stage" : (f.getAttribute("src") || "app")) +
    (f.hidden ? ":hidden" : ""));
  const shown = (el) => (el && el.getClientRects().length > 0 ? el.getBoundingClientRect() : null);
  const box = (x, y, w, h) => [x, y, w, h].map((v) => Math.round(v * 100) / 100);
  const room = (el) => {
    const rect = shown(el);
    return rect && box(rect.x, rect.y, rect.width, rect.height);
  };
  const loading = document.querySelector(".loading");
  const frame = shown(document.querySelector(".canvas iframe[srcdoc]"));
  const fit = frame && Math.min(frame.width / 1600, frame.height / 900);
  const layout = {
    loading: loading && !loading.hidden ? loading.dataset.wait ?? null : null,
    drawing: frame && box(frame.x + (frame.width - 1600 * fit) / 2,
      frame.y + (frame.height - 900 * fit) / 2, 1600 * fit, 900 * fit),
    stage: room(document.querySelector(".stage")),
    panel: room(document.querySelector("aside.side")),
    foot: room(document.querySelector("#say")?.parentElement),
  };
  const text = (selector) => document.querySelector(selector)?.textContent ?? null;
  const where = {place: text(".where-place"), count: text(".where-count")};
  const question = room(document.querySelector(".question-card"));
  const card = question && {box: question, label: text(".question-label")};
  const folded = document.querySelector(".app.collapsed") !== null;
  const tutor = document.getElementById("tutor");
  const audio = tutor &&
    {paused: tutor.paused, muted: tutor.muted, volume: tutor.volume, time: tutor.currentTime};
  const view = [innerWidth, innerHeight];
  const gliding = [...document.querySelectorAll(".canvas iframe")]
    .some((f) => f.getAnimations().some((a) => a.playState === "running"));
  return JSON.stringify({live, frames, layout, where, card, folded, audio, view, gliding,
    msgs: window.__live.splice(0)});
})()
"""

LOADED = "document.readyState === 'complete'"

LOG_LINE = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) \S+ \S+ (\S+)(.*)")


class Event(NamedTuple):
    at: datetime
    name: str
    fields: dict[str, str]


class Timeline(NamedTuple):
    script_one_s: float | None
    build_one_s: float | None
    held_s: float | None
    held_outcome: str | None
    first_sound_s: float | None
    cue_one_acked: str | None
    scene_one_s: float | None
    greeting_s: float | None
    map_s: float | None
    map_source: str | None
    probe_questions: int | None
    probe_stop: str | None
    start_s: float | None
    commit_wait_s: float | None


def _events(lines: Iterable[str]) -> list[Event]:
    events = []
    for line in lines:
        match = LOG_LINE.match(line)
        if match is None:
            continue
        stamp, name, rest = match.groups()
        fields = dict(token.split("=", 1) for token in rest.split() if "=" in token)
        events.append(Event(datetime.fromisoformat(stamp.replace(",", ".")), name, fields))
    return events


def _find(events: list[Event], name: str, start: int | None = 0, **want: str | None) -> int | None:
    if start is None:
        return None
    for i in range(start, len(events)):
        if events[i].name == name and want.items() <= events[i].fields.items():
            return i
    return None


def _scene_one(events: list[Event]) -> str | None:
    if _find(events, "lesson.cue", kind=OPENING) is None:
        return "1"
    cue = _find(events, "lesson.cue", kind="scene", n="1")
    return None if cue is None else events[cue].fields["cue_id"]


def timeline(lines: Iterable[str]) -> Timeline:
    events = _events(lines)
    find = partial(_find, events)

    def field(i: int | None, key: str) -> str | None:
        return None if i is None else events[i].fields.get(key)

    def seconds(ms: str | None) -> float | None:
        return None if ms is None else round(int(ms) / 1000, 1)

    def span(a: int | None, b: int | None) -> float | None:
        if a is None or b is None:
            return None
        return round((events[b].at - events[a].at).total_seconds(), 1)

    started = find("session.started")
    planned = find("lesson.planned")
    script = find("script.started", planned)
    scene = field(script, "scene_id")
    build = find("scene.build", planned, scene_id=scene)
    held = find("speech.held", scene_id=scene)
    mapped = find("map.result")
    stopped = find("probe.stopped")
    questions = field(stopped, "questions")
    begun = find("probe.start")
    acked = find("lesson.ack", cue_id=_scene_one(events))
    return Timeline(
        script_one_s=seconds(field(find("script.written", script, scene_id=scene), "ms")),
        build_one_s=span(build, find("scene.built", build, scene_id=scene)),
        held_s=seconds(field(held, "ms")),
        held_outcome=field(held, "outcome"),
        first_sound_s=span(started, find("tts.first_audio")),
        cue_one_acked=field(acked, "outcome"),
        scene_one_s=span(started, acked),
        greeting_s=span(started, find("lead.greeting")),
        map_s=seconds(field(mapped, "ms")),
        map_source=field(mapped, "source"),
        probe_questions=None if questions is None else int(questions),
        probe_stop=field(stopped, "reason"),
        start_s=span(started, begun),
        commit_wait_s=span(begun, find("commit.adopted", begun)),
    )


def probe_check(lines: Iterable[str]) -> list[str]:
    events = _events(lines)
    names = [event.name for event in events]
    if "session.started" not in names:
        return ["the session never started"]

    def first(*wanted: str) -> int | None:
        return next((i for i, name in enumerate(names) if name in wanted), None)

    faults = []
    mapped = first("map.result")
    cached = _find(events, "map.result", source="cache") is not None
    sound = first("tts.first_audio")
    if not cached and (sound is None or (mapped is not None and mapped < sound)):
        faults.append("the greeting's first audio came after the map core")
    if cached and "lead.hold" in names:
        faults.append("the hold line played on a cached map")
    asked = [
        int(event.fields["questions" if event.name == "probe.stopped" else "n"])
        for event in events
        if event.name in ("probe.stopped", "probe.asked")
    ]
    if max(asked, default=0) > PROBE_CAP_QUESTIONS:
        faults.append(
            f"the probe asked {max(asked)} questions, past the cap of {PROBE_CAP_QUESTIONS}"
        )
    if "probe.stopped" not in names:
        faults.append("the probe never stopped")
    one = _scene_one(events)
    scene = _find(events, "lesson.ack", cue_id=one)
    before = events[: len(events) if scene is None else scene]
    waited = any(e.name == "lead.wait" and e.fields.get("kind") != "map" for e in before)
    if waited and not any(e.name == "lead.wait_line" for e in before):
        faults.append("a wait went uncovered")
    if _find(events, "lesson.ack", cue_id=one, outcome="fired") is None:
        faults.append("scene one never played")
    return faults + _climb(events)


def _climb(events: list[Event]) -> list[str]:
    chained = _find(events, "probe.chain")
    if chained is None:
        return ["the probe logged no chain"] if _find(events, "probe.asked") is not None else []
    chain = events[chained].fields["ideas"].split(",")
    asks: list[dict[str, str]] = []
    started = False
    # the reading can land before the introduction logs the chain
    placed = next((e.fields["idea"] for e in events if e.name == "probe.placed"), None)
    faults = []
    for event in events[chained:]:
        idea = event.fields.get("idea")
        mine = [ask for ask in asks if ask["idea"] == idea]
        if event.name == "probe.label" and event.fields["label"] in RESULTS:
            mine[-1]["label"] = RESULTS[event.fields["label"]]
        elif event.name == "probe.reasks_as_tell_me":
            mine[-1]["label"] = RESULTS["tell_me"]
        elif event.name == "probe.scored":
            # the score line names no ask, so it goes to the oldest unscored answer of the idea
            waiting = [ask for ask in mine if "label" in ask and "status" not in ask]
            waiting[0]["status"] = event.fields["status"]
        if event.name != "probe.asked":
            continue
        asks.append({"idea": idea})
        if event.fields["kind"] == "follow_up" or idea not in chain:
            continue
        results = {
            ask["idea"]: ask.get("status", ask.get("label")) for ask in asks if "label" in ask
        }
        at = chain.index(idea)
        if not started:
            started = True
            if idea != chain[0]:
                faults.append(f"the probe started at {idea}, not {chain[0]}")
            continue
        solid = max((i for i, each in enumerate(chain) if results.get(each) == "solid"), default=-1)
        weak = [i for i in range(solid + 1, at) if results.get(chain[i]) in WEAK]
        if weak:
            faults.append(f"the probe climbed above {chain[weak[0]]} after a weak answer")
        elif solid >= 0 and at > solid + 1 and idea != placed:
            steps = at - solid
            count = COUNTS[steps] if steps < len(COUNTS) else str(steps)
            faults.append(f"the probe climbed from {chain[solid]} to {idea}, {count} ideas")
    return faults


def reply_check(messages: list[dict[str, Any]], counts: Path) -> list[str]:
    turns: dict[str, list[str]] = {}
    learner: dict[str, list[str]] = {}
    for message in messages:
        if message.get("type") == "caption":
            turns.setdefault(message["turn_id"], []).append(message["text"])
        elif message.get("type") == "transcript":
            turns.setdefault(message["turn_id"], [])
            learner.setdefault(message["turn_id"], []).append(message["text"])
    faults = []
    hits: dict[str, dict[str, list[str]]] = {}
    for turn, captions in turns.items():
        text = " ".join(captions)
        if text.count("?") > 1:
            faults.append(f"turn {turn} holds {text.count('?')} questions")
        if turn in learner and not captions:
            faults.append(f"learner turn {turn} got no reply")
        if captions:
            heard = " ".join(learner.get(turn, []))
            back = ["says back"] if says_back(text, heard) else []
            hits[turn] = {"P3": stand_ins(text), "P5": [*fillers(text), *back]}
    totals = {key: sum(len(found[key]) for found in hits.values()) for key in ("P3", "P5")}
    counts.write_text(json.dumps({"n": len(hits), **totals, "turns": hits}, indent=2) + "\n")
    return faults


def layout_check(snaps: list[dict[str, Any]]) -> list[str]:
    faults: dict[str, str] = {}
    earlier: dict[str, Any] | None = None
    for snap in snaps:
        at = f"{snap['elapsed']:g}"
        layout, card, view = snap.get("layout") or {}, snap.get("card"), snap.get("view")
        stage, drawing, panel, foot = (layout.get(k) for k in ("stage", "drawing", "panel", "foot"))
        # The fold glide sets the stage's box at once and moves the drawing and the panel through it.
        still = not snap.get("gliding")
        if still and stage is not None and drawing is not None:
            x, y, w, h = stage
            fit_w = min(w - 2 * STAGE_PAD, (h - 2 * STAGE_PAD) * 16 / 9)
            fit = (x + (w - fit_w) / 2, y + (h - fit_w * 9 / 16) / 2, fit_w, fit_w * 9 / 16)
            if any(abs(have - want) > 1 for have, want in zip(drawing, fit, strict=True)):
                faults.setdefault(
                    "largest", f"the drawing is not the largest box in the stage at {at}"
                )
        if drawing is not None:
            if (
                earlier is not None
                and still
                and not earlier.get("gliding")
                and earlier["view"] == view
                and earlier.get("folded") == snap.get("folded")
                and any(
                    abs(a - b) > 1 for a, b in zip(earlier["layout"]["drawing"][2:], drawing[2:])
                )
            ):
                faults.setdefault("size", f"the drawing changed size at {at}")
            earlier = snap
        if panel is not None:
            px, py, pw, ph = panel
            if still and drawing is not None:
                x, y, w, h = drawing
                if px < x + w and x < px + pw and py < y + h and y < py + ph:
                    faults.setdefault("overlap", f"the panel overlaps the drawing at {at}")
            if card is not None:
                x, y, w, h = card["box"]
                if x < px or y < py or x + w > px + pw or y + h > py + ph:
                    faults.setdefault("card", f"the card leaves the panel at {at}")
        if foot is not None and (foot[1] < 0 or foot[1] + foot[3] > view[1]):
            faults.setdefault("foot", f"the foot leaves the window at {at}")
    return list(faults.values())


def still_times(snaps: list[dict[str, Any]]) -> dict[str, float]:
    times: dict[str, float] = {}
    for snap in snaps:
        card = snap.get("card")
        if card is None:
            continue
        where = snap.get("where") or {}
        place, count = where.get("place"), where.get("count") or ""
        if place == THE_STORY:
            times.setdefault("story_card", snap["elapsed"])
        if place == QUICK_CHECK:
            times.setdefault("opening_check", snap["elapsed"])
        if card.get("label") == YOUR_PREDICTION and not count:
            times.setdefault("opening_predict", snap["elapsed"])
        if SCENE_COUNT.fullmatch(count):
            times.setdefault("lesson_card", snap["elapsed"])
    return times


def row_check(path: Path, check: Callable[[list[dict[str, Any]]], list[str]]) -> list[str]:
    if not path.exists():
        return [f"the run wrote no {path.name}"]
    return check([json.loads(line) for line in path.read_text().splitlines() if line.strip()])


def read_answers(path: Path | None) -> list[str]:
    if path is None:
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def asked_last(lines: Iterable[str]) -> bool:
    events = _events(lines)
    spoken = [event.fields.get("turn_id") for event in events if event.name == "turn.spoken"]
    return bool(spoken) and any(
        event.name == "question.asked" and event.fields.get("turn_id") == spoken[-1]
        for event in events
    )


def server_lines(out: Path) -> list[str]:
    log = out / "server.log"
    return log.read_text(errors="replace").splitlines() if log.exists() else []


def reply_line(answers: list[str], typed: int, asked: bool, wait: str | None) -> str | None:
    if wait == "map":
        return None
    if typed < len(answers):
        return answers[typed]
    return "I'm not sure, tell me." if asked else "go on"


class Cdp:
    def __init__(self, ws: aiohttp.ClientWebSocketResponse, out: Path) -> None:
        self.ws = ws
        self.out = out
        self.next = 0
        self.waiting: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self.attaching: set[asyncio.Task[dict[str, Any]]] = set()

    async def call(
        self, method: str, params: dict[str, Any] | None = None, session: str | None = None
    ) -> dict[str, Any]:
        self.next += 1
        message: dict[str, Any] = {"id": self.next, "method": method, "params": params or {}}
        if session is not None:
            message["sessionId"] = session
        future = asyncio.get_running_loop().create_future()
        self.waiting[self.next] = future
        await self.ws.send_str(json.dumps(message))
        return await asyncio.wait_for(future, CALL_S)

    async def evaluate(self, expression: str) -> Any:
        reply = await self.call(
            "Runtime.evaluate", {"expression": expression, "returnByValue": True}
        )
        return reply.get("result", {}).get("value")

    async def pump(self) -> None:
        async for message in self.ws:
            data = json.loads(message.data)
            future = self.waiting.pop(data.get("id"), None)
            if future is not None:
                if not future.done():
                    future.set_result(data.get("result", data.get("error", {})))
                continue
            self.event(data.get("method", ""), data.get("params", {}), data.get("sessionId"))

    def event(self, method: str, params: dict[str, Any], session: str | None) -> None:
        now = time.time()
        if method == "Target.attachedToTarget":
            child = params["sessionId"]
            for domain in ("Runtime.enable", "Log.enable"):
                task = asyncio.create_task(self.call(domain, session=child))
                self.attaching.add(task)
                task.add_done_callback(self.attaching.discard)
        elif method == "Runtime.consoleAPICalled":
            args = [arg.get("value", arg.get("description")) for arg in params.get("args", [])]
            append(
                self.out / "console.jsonl",
                {"t": now, "s": session, "level": params["type"], "args": args},
            )
        elif method == "Runtime.exceptionThrown":
            details = params["exceptionDetails"]
            append(
                self.out / "console.jsonl",
                {
                    "t": now,
                    "s": session,
                    "level": "exception",
                    "text": details.get("text"),
                    "desc": details.get("exception", {}).get("description"),
                    "url": details.get("url"),
                    "line": details.get("lineNumber"),
                },
            )
        elif method == "Log.entryAdded":
            entry = params["entry"]
            append(
                self.out / "console.jsonl",
                {
                    "t": now,
                    "s": session,
                    "level": "log." + entry["level"],
                    "text": entry.get("text"),
                    "url": entry.get("url"),
                },
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", required=True)
    parser.add_argument("--starting", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--turns", type=int, default=0)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--expect-ack", action="store_true")
    parser.add_argument("--window", type=window_size, default=(1440, 900))
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--scheme", choices=("light", "dark"))
    parser.add_argument("--port", type=int)
    parser.add_argument("--sound", action="store_true")
    return parser


def window_size(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"([1-9]\d*)x([1-9]\d*)", text)
    if match is None:
        raise argparse.ArgumentTypeError(f"expected WxH, as in 1440x900, not {text!r}")
    return int(match[1]), int(match[2])


def emulation(
    window: tuple[int, int], scale: float, scheme: str | None
) -> list[tuple[str, dict[str, Any]]]:
    width, height = window
    commands: list[tuple[str, dict[str, Any]]] = [
        (
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": height, "deviceScaleFactor": scale, "mobile": False},
        )
    ]
    if scheme is not None:
        commands.append(
            (
                "Emulation.setEmulatedMedia",
                {"features": [{"name": "prefers-color-scheme", "value": scheme}]},
            )
        )
    return commands


def silent_wav(path: Path, seconds: float) -> None:
    frames = round(RATE * seconds)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(bytes(2 * frames))


def _chrome_args(
    chrome: str, profile: Path, wav: Path, *, scale: float, muted: bool = True
) -> list[str]:
    return [
        chrome,
        "--headless=new",
        "--remote-debugging-port=0",
        f"--user-data-dir={profile}",
        "--window-size=1440,900",
        # the CDP override never reaches the out-of-process scene frame, which paints at ratio 1
        f"--force-device-scale-factor={scale:g}",
        "--use-fake-ui-for-media-stream",
        "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-audio-capture={wav}",
        "--autoplay-policy=no-user-gesture-required",
        "--no-first-run",
        "--no-default-browser-check",
        *(["--mute-audio"] if muted else []),
        MARKER,
        "about:blank",
    ]


def _tutor_env(port: int, base: Mapping[str, str]) -> dict[str, str]:
    return {**base, "SIGNALING_PORT": str(port)}


def append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def listening(port: int) -> bool:
    with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout=1):
        return True
    return False


async def stop(proc: asyncio.subprocess.Process) -> None:
    # macOS answers EPERM, not ESRCH, for a group whose members exited but are not yet reaped.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGTERM)
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(proc.wait(), STOP_S)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    await proc.wait()


async def ready(log: Path, tutor: asyncio.subprocess.Process) -> bool:
    deadline = time.monotonic() + READY_S
    while time.monotonic() < deadline and tutor.returncode is None:
        if "tutor_ready" in log.read_text(errors="replace"):
            return True
        await asyncio.sleep(0.2)
    return False


async def devtools_port(profile: Path, chrome: asyncio.subprocess.Process) -> int | None:
    path = profile / "DevToolsActivePort"
    deadline = time.monotonic() + CHROME_S
    while time.monotonic() < deadline and chrome.returncode is None:
        if path.exists() and path.read_text().strip():
            return int(path.read_text().split()[0])
        await asyncio.sleep(0.2)
    return None


async def drive(args: argparse.Namespace, cdp: Cdp, url: str) -> int:
    out: Path = args.out
    answers = read_answers(args.answers)
    await cdp.call("Page.enable")
    await cdp.call("Runtime.enable")
    await cdp.call("Log.enable")
    await cdp.call(
        "Target.setAutoAttach",
        {"autoAttach": True, "waitForDebuggerOnStart": False, "flatten": True},
    )
    await cdp.call("Page.addScriptToEvaluateOnNewDocument", {"source": RECORDER})
    for method, params in emulation(args.window, args.scale, args.scheme):
        reply = await cdp.call(method, params)
        if "message" in reply:
            print(f"{method} refused: {reply['message']}", file=sys.stderr)
            return 1
    await cdp.call("Page.navigate", {"url": url})
    deadline = time.monotonic() + LOAD_S
    while not await cdp.evaluate(LOADED):
        if time.monotonic() > deadline:
            print(f"page at {url} did not load in {LOAD_S:g} s", file=sys.stderr)
            return 1
        await asyncio.sleep(0.2)
    fill = (
        "(() => { const c = document.querySelector('.composer');"
        f" c.querySelector('.subject').value = {json.dumps(args.subject)};"
        f" c.querySelector('.starting').value = {json.dumps(args.starting)};"
        " c.querySelector('.connect').click(); return true; })()"
    )
    await cdp.evaluate(fill)
    start = time.monotonic()
    append(out / "events.jsonl", {"t": time.time(), "event": "connect"})
    last_live, quiet_since, spoke, turns = None, None, False, 0
    received, acks, last_shot = 0, 0, -SHOT_S
    code, seen = 0, ""
    scene_one: int | None = None
    while True:
        elapsed = time.monotonic() - start
        value = await cdp.evaluate(SNAP)
        if value is None:
            append(out / "events.jsonl", {"t": time.time(), "event": "snap_failed"})
            snap: dict[str, Any] = {
                "live": None,
                "frames": [],
                "layout": None,
                "view": None,
                "card": None,
                "msgs": [],
            }
        else:
            snap = json.loads(value)
        for message in snap.pop("msgs"):
            append(out / "channel.jsonl", message)
            if message["dir"] == "in":
                received += 1
                tag = message.get("tag") or {}
                if (
                    scene_one is None
                    and message.get("type") == "lesson.cue"
                    and tag.get("kind") == "scene"
                    and tag.get("scene_id") != OPENING
                ):
                    scene_one = message["cue_id"]
            if message["dir"] == "out" and message.get("type") == "lesson.ack":
                acks += 1
                if message.get("cue_id") == scene_one and args.expect_ack and not seen:
                    outcome, reason = message.get("outcome"), message.get("reason")
                    seen = f"page acked cue {scene_one} outcome={outcome} reason={reason}"
                    code = 0 if outcome == "fired" else 1
        append(out / "snaps.jsonl", {"t": time.time(), "elapsed": round(elapsed, 1), **snap})
        if seen:
            break
        live = snap["live"]
        if live == "speaking":
            spoke = True
        if live != last_live:
            quiet_since = time.monotonic() if live == "listening" else None
            last_live = live
        wait = (snap["layout"] or {}).get("loading")
        if (
            spoke
            and quiet_since is not None
            and time.monotonic() - quiet_since > QUIET_S
            and turns < args.turns
            and (line := reply_line(answers, turns, asked_last(server_lines(out)), wait))
            is not None
        ):
            typed = (
                "(() => { const s = document.getElementById('say');"
                f" s.value = {json.dumps(line)};"
                " s.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true}));"
                " return true; })()"
            )
            await cdp.evaluate(typed)
            turns += 1
            append(out / "events.jsonl", {"t": time.time(), "event": "typed", "text": line})
            quiet_since = None
        if elapsed - last_shot >= SHOT_S:
            last_shot = elapsed
            shot = await cdp.call("Page.captureScreenshot", {"format": "png"})
            if "data" in shot:
                (out / "shots" / f"{int(elapsed):04d}.png").write_bytes(
                    base64.b64decode(shot["data"])
                )
        if not received and elapsed >= CONNECT_S:
            seen, code = f"the page never connected in {CONNECT_S:g} s", 1
            break
        if elapsed >= args.seconds:
            if args.expect_ack:
                cue = "scene one's cue" if scene_one is None else f"cue {scene_one}"
                seen = (
                    f"no ack for {cue} in {args.seconds:g} s; page sent {acks} lesson.ack,"
                    f" received {received} messages, live={live}"
                )
                code = 1
            break
        await asyncio.sleep(1)
    append(out / "events.jsonl", {"t": time.time(), "event": "done", "code": code})
    if code != 0:
        print(seen, file=sys.stderr)
    print(
        f"{out}: received {received} messages, sent {acks} lesson.ack, typed {turns} turns,"
        f" exit {code}"
    )
    return code


async def main() -> int:
    args = build_parser().parse_args()
    try:
        cfg = settings()
    except ValidationError:
        print("refused: the settings in .env do not validate", file=sys.stderr)
        return 2
    lesson_port = cfg.signaling_port if args.port is None else args.port
    if listening(lesson_port):
        print(f"refused: port {lesson_port} is already listening", file=sys.stderr)
        return 2
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    out: Path = args.out
    (out / "shots").mkdir(parents=True, exist_ok=True)
    wav = out / "silent.wav"
    silent_wav(wav, SILENCE_S)
    log = out / "server.log"
    with log.open("wb") as sink:
        tutor = await asyncio.create_subprocess_exec(
            "uv",
            "run",
            "tutor",
            cwd=ROOT,
            env=_tutor_env(lesson_port, os.environ),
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
        chrome_args = _chrome_args(
            cfg.look_chrome, profile, wav, scale=args.scale, muted=not args.sound
        )
        (out / "chrome.json").write_text(json.dumps(chrome_args) + "\n")
        with (out / "chrome.stderr").open("wb") as sink:
            chrome = await asyncio.create_subprocess_exec(
                *chrome_args,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=sink,
                start_new_session=True,
            )
        port = await devtools_port(profile, chrome)
        if port is None:
            print(f"chrome gave no devtools port in {CHROME_S:g} s", file=sys.stderr)
            return 1
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://127.0.0.1:{port}/json/list") as reply:
                targets = await reply.json()
            page = next(target for target in targets if target["type"] == "page")
            async with http.ws_connect(page["webSocketDebuggerUrl"], max_msg_size=0) as ws:
                cdp = Cdp(ws, out)
                pump = asyncio.create_task(cdp.pump())
                try:
                    return await drive(args, cdp, f"http://127.0.0.1:{lesson_port}/")
                finally:
                    pump.cancel()
                    await asyncio.gather(pump, return_exceptions=True)
    finally:
        if chrome is not None:
            await stop(chrome)
        await stop(tutor)
        shutil.rmtree(profile, ignore_errors=True)
        lines = log.read_text(errors="replace").splitlines()
        (out / "timeline.json").write_text(json.dumps(timeline(lines)._asdict(), indent=2) + "\n")
        (out / "probe_check.json").write_text(json.dumps(probe_check(lines), indent=2) + "\n")
        replies = row_check(
            out / "channel.jsonl", partial(reply_check, counts=out / "speech_counts.json")
        )
        (out / "reply_check.json").write_text(json.dumps(replies, indent=2) + "\n")
        layout = row_check(out / "snaps.jsonl", layout_check)
        (out / "layout_check.json").write_text(json.dumps(layout, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
