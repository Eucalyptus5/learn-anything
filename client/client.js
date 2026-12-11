import { entries, mount, onPayload, receive, reset, staged, theme, transitionMs } from "/visuals.js";
import { createCues } from "/cues.js";
import {
  ackFor,
  checkpointFor,
  coversPicture,
  createScenes,
  cueCommand,
  landing,
} from "/motion/host.mjs";
import { createLatest } from "/latest.mjs";
import { createComposing } from "/compose.mjs";
import { atFoot, holdsSentence, justTold, partGroups, whereLine } from "/panel.mjs";

const app = document.querySelector(".app");
const welcome = document.querySelector(".welcome");
const composer = document.querySelector(".composer");
const subjectInput = composer.querySelector(".subject");
const folderInput = composer.querySelector(".folder");
const startingInput = composer.querySelector(".starting");
const note = composer.querySelector(".note");
const connectButton = composer.querySelector(".connect");
const debug = document.querySelector(".debug");
const stage = document.querySelector(".stage");
const canvas = stage.querySelector(".canvas");
const expandButton = canvas.querySelector(".expand");
const say = document.getElementById("say");
const side = document.querySelector(".side");
const sideSubject = side.querySelector(".side-subject");
const sideFolder = side.querySelector(".side-folder");
const where = side.querySelector(".where");
const wherePlace = where.querySelector(".where-place");
const whereCount = where.querySelector(".where-count");
const outline = document.getElementById("outline");
const lessonList = side.querySelector(".lesson");
const facts = side.querySelector(".facts");
const factsList = facts.querySelector("ul");
const partsNav = side.querySelector(".parts");
const thread = side.querySelector(".thread");
const questionCard = side.querySelector(".question-card");
const directNotice = side.querySelector(".direct-notice");
const listeningNotice = side.querySelector(".listening-notice");
const stoppedNotice = side.querySelector(".stopped-notice");
const liveText = side.querySelector(".chip.live").lastElementChild;
const keysButton = side.querySelector(".keys-button");
const keys = document.getElementById("keys");
const collapseButton = side.querySelector(".collapse");
const loading = document.querySelector(".loading");
const loadingSubject = loading.querySelector(".loading-subject");
const drawing = sketchbook(loading.querySelector(".sketchbook"));
const cover = canvas.querySelector(".canvas-wait");
const waiting = sketchbook(canvas.querySelector(".canvas-wait .sketchbook"));
const audioEl = document.getElementById("tutor");
const dark = matchMedia("(prefers-color-scheme: dark)");
const UNPLACED = { scene_id: null, version: 0, step: 0, revision: 0 };

const handlers = new Map();
const openHandlers = [];
const turns = [];
const held = new Set();
const factTimers = new Set();
const divided = new Set();

const state = {
  stage: "idle",
  echoCancellation: "unknown",
  connection: "new",
  channel: "none",
  packetsSent: 0,
  packetsReceived: 0,
  audioLevel: 0,
};

let pc = null;
let channel = null;
let statsTimer = null;
let mic = null;
let card = null;
let replyTurn = "";
let pendingState = null;
let stateTimer = null;
let asked = null;
let told = { seq: 0, facts: [], marked: [] };
let rows = [];
let scenes = createScenes();
let epoch = 0;
let position = UNPLACED;
let opening = { stage: null, filled: 0 };
let lastCue = 0;
let chain = Promise.resolve();
let glides = [];
let holding = false;
let leaving = null;
let questionTimer = null;
// A held scene's first caption shares its lead with the scene cue, so a caption may close the
// canvas cover only after a barge-in, when no transition is coming.
let bargedIn = false;

function after(run) {
  chain = chain.then(run).catch((error) => console.warn("lesson message failed: " + error));
}

function sendLesson(message) {
  if (channel !== null && channel.readyState === "open") sendJson(message);
}

const cues = createCues({
  setTimer: (run, ms) => setTimeout(run, ms),
  clearTimer: (timer) => clearTimeout(timer),
  fire: (cue) => {
    endLoading();
    const { op, args, stamp } = cueCommand(cue, scenes);
    const answered = staged.then((runtime) => runtime.cue(op, args, stamp));
    after(async () => {
      const result = await answered;
      sendLesson(ackFor(cue, result, position));
      if (result.position !== null) moved(result.position);
      if (result.outcome === "fired") {
        lastCue = cue.cue_id;
        if (op === "transition") endWait(transitionMs());
        else if (canvas.dataset.wait === "prediction") endWait(0);
      }
    });
  },
  drop: (cue, reason) => {
    endLoading();
    const result = { outcome: "dropped", reason, position: null, report: null };
    after(() => sendLesson(ackFor(cue, result, position)));
  },
});

const outlines = createLatest({
  setTimer: (run, ms) => setTimeout(run, ms),
  clearTimer: (timer) => clearTimeout(timer),
  apply: showParts,
});

const pictures = createLatest({
  setTimer: (run, ms) => setTimeout(run, ms),
  clearTimer: (timer) => clearTimeout(timer),
  apply: showPicture,
});

const composing = createComposing({
  send: sendLesson,
  setTimeout: (run, ms) => setTimeout(run, ms),
  clearTimeout: (timer) => clearTimeout(timer),
});

function typed(text) {
  if (app.dataset.path === "direct") composing.input(text);
}

staged.then((runtime) =>
  runtime.onCheckpoint((checkpoint) =>
    after(() => {
      moved(checkpoint);
      if (app.dataset.path !== "direct") sendLesson(checkpointFor(epoch, checkpoint));
    }),
  ),
);

function render() {
  debug.textContent = [
    ["stage", state.stage],
    ["applied echoCancellation", state.echoCancellation],
    ["connection state", state.connection],
    ["data channel", state.channel],
    ["audio packets sent", state.packetsSent],
    ["audio packets received", state.packetsReceived],
    ["mic level", state.audioLevel.toFixed(4)],
  ]
    .map(([label, value]) => label.padEnd(24) + " " + value)
    .join("\n");
}

export function onJson(type, handler) {
  handlers.set(type, handler);
}

export function onOpen(handler) {
  openHandlers.push(handler);
}

export function sendJson(obj) {
  channel.send(JSON.stringify(obj));
}

function dropHeld() {
  for (const timer of [...held, ...factTimers]) clearTimeout(timer);
  held.clear();
  factTimers.clear();
  cues.drop("barrier");
  clearTimeout(stateTimer);
  pendingState = null;
}

function applyState(payload) {
  pendingState = null;
  if (app.dataset.lesson !== "over") liveText.textContent = payload.state;
  if (payload.state !== "speaking") thread.querySelector(".now")?.classList.remove("now");
}

function settle(timer) {
  if (pendingState === null) return;
  pendingState.waits.delete(timer);
  if (pendingState.waits.size === 0) applyState(pendingState.payload);
}

function startTurn(turnId) {
  cues.drop("barrier");
  replyTurn = turnId;
}

function release(reason) {
  state.stage = reason;
  clearInterval(statsTimer);
  statsTimer = null;
  dropHeld();
  if (mic !== null) {
    mic.getTracks().forEach((track) => track.stop());
    mic = null;
  }
  if (pc !== null) {
    const peer = pc;
    pc = null;
    peer.close();
    state.connection = "closed";
  }
  unfold();
  app.classList.remove("entering");
  side.hidden = true;
  drawing.stop();
  loading.hidden = true;
  loading.classList.remove("leaving");
  delete loading.dataset.wait;
  holding = false;
  closeWait();
  note.textContent = reason;
  welcome.hidden = false;
  stage.hidden = true;
  connectButton.disabled = false;
  clearTimeout(questionTimer);
  showQuestion(null);
  outlines.drop();
  pictures.drop();
  partsNav.replaceChildren();
  directNotice.hidden = true;
  listeningNotice.hidden = true;
  stoppedNotice.hidden = true;
  say.disabled = false;
  composing.input("");
  delete app.dataset.path;
  if (app.dataset.lesson === "over") liveText.textContent = "listening";
  delete app.dataset.lesson;
  render();
}

function begin() {
  sideSubject.textContent = card.subject;
  sideFolder.textContent = card.folder;
  sideFolder.hidden = card.folder === "";
  dropHeld();
  clearTimeout(questionTimer);
  replyTurn = "";
  say.value = "";
  thread.replaceChildren();
  divided.clear();
  turns.length = 0;
  told = { seq: 0, facts: [], marked: [] };
  showFacts({ seq: 0, facts: [] });
  showQuestion(null);
  rows = [];
  lessonList.replaceChildren();
  where.disabled = true;
  toggleWhere(false);
  opening = { stage: null, filled: 0 };
  showWhere();
  liveText.textContent = "listening";
  welcome.hidden = true;
  stage.hidden = false;
  app.classList.add("entering");
  side.hidden = false;
}

function openLoading() {
  loading.hidden = false;
  loading.dataset.wait = "map";
  loadingSubject.textContent = card.subject;
  drawing.start(matchMedia("(prefers-reduced-motion: reduce)").matches);
}

function endLoading() {
  if (loading.hidden || loading.classList.contains("leaving")) return;
  loading.classList.add("leaving");
  const close = () => {
    drawing.stop();
    loading.hidden = true;
  };
  const fades = loading.getAnimations();
  if (fades.length === 0) close();
  else Promise.all(fades.map((fade) => fade.finished)).then(close, close);
}

function divide(row) {
  const follow = atFoot(thread.scrollTop, thread.clientHeight, thread.scrollHeight);
  const line = document.createElement("div");
  line.className = "scene";
  line.dataset.scene = row.id;
  line.textContent = row.title;
  thread.append(line);
  divided.add(row.id);
  if (follow) thread.scrollTop = thread.scrollHeight;
}

function leaveOut(line) {
  for (const sentence of line.children) {
    sentence.hidden =
      asked !== null &&
      line.dataset.turn === asked.turn_id &&
      holdsSentence(asked.text, sentence.textContent);
  }
  line.hidden = [...line.children].every((sentence) => sentence.hidden);
}

function showSentence(payload) {
  const row = rows.find((each) => each.id === payload.scene_id);
  if (row !== undefined && thread.lastElementChild?.dataset.scene !== row.id) divide(row);
  const follow = atFoot(thread.scrollTop, thread.clientHeight, thread.scrollHeight);
  let line = thread.lastElementChild;
  if (line === null || line.dataset.turn !== payload.turn_id) {
    line = document.createElement("p");
    line.className = "tutor";
    line.dataset.turn = payload.turn_id;
    thread.append(line);
  }
  thread.querySelector(".now")?.classList.remove("now");
  const sentence = document.createElement("span");
  sentence.className = "now";
  sentence.textContent = payload.text;
  line.append(sentence, " ");
  leaveOut(line);
  if (follow) thread.scrollTop = thread.scrollHeight;
}

function showQuestion(payload) {
  const follow = atFoot(thread.scrollTop, thread.clientHeight, thread.scrollHeight);
  asked = payload;
  for (const line of thread.querySelectorAll(".tutor")) leaveOut(line);
  questionCard.hidden = payload === null;
  if (payload !== null) {
    const [label, setup, text, hint] = ["label", "setup", "text", "hint"].map((part) =>
      questionCard.querySelector(".question-" + part),
    );
    label.textContent = payload.label;
    setup.textContent = payload.setup;
    setup.hidden = payload.setup === "";
    text.textContent = payload.text;
    hint.hidden = !payload.hint;
  }
  if (follow) thread.scrollTop = thread.scrollHeight;
}

function showFacts(payload) {
  if (payload.seq < told.seq) return;
  const follow = atFoot(thread.scrollTop, thread.clientHeight, thread.scrollHeight);
  const marked = justTold(told.facts, payload.facts, told.marked);
  told = { seq: payload.seq, facts: payload.facts, marked };
  factsList.replaceChildren(
    ...payload.facts.map((fact) => {
      const item = document.createElement("li");
      item.textContent = fact;
      if (marked.includes(fact)) item.className = "new";
      return item;
    }),
  );
  facts.hidden = payload.facts.length === 0;
  facts.scrollTop = facts.scrollHeight;
  if (follow) thread.scrollTop = thread.scrollHeight;
}

function showParts(payload) {
  partsNav.replaceChildren(
    ...partGroups(payload.parts).map(({ group, parts }) => {
      const wrap = document.createElement("div");
      wrap.className = "parts-group";
      if (group !== null) {
        const label = document.createElement("p");
        label.className = "parts-label";
        label.textContent = group;
        wrap.append(label);
      }
      const list = document.createElement("ol");
      list.className = "lesson";
      for (const part of parts) {
        const item = document.createElement("li");
        item.textContent = part.name;
        item.dataset.state = part.state;
        if (part.state === "passed") item.dataset.status = "done";
        if (part.state === "here") item.setAttribute("aria-current", "step");
        list.append(item);
      }
      wrap.append(list);
      return wrap;
    }),
  );
  for (const tier of ["roomy", "snug", "dense"]) {
    partsNav.dataset.tier = tier;
    if (partsNav.scrollHeight <= partsNav.clientHeight) break;
  }
  const here = partsNav.querySelector('[aria-current="step"]');
  if (here !== null && partsNav.scrollHeight > partsNav.clientHeight) {
    here.scrollIntoView({ block: "center" });
  }
}

function showPicture(payload) {
  const drawn = staged.then((runtime) => {
    if (payload.type !== "direct.scene") {
      return runtime.board(payload.picture, payload.settle).then((result) => result.ok === true);
    }
    const { scene_id, version, data, play } = payload;
    return runtime.scene({ scene_id, version, data, play });
  });
  after(async () => {
    sendLesson({ type: "direct.drawn", seq: payload.seq, ok: await drawn });
  });
}

function showWhere() {
  const { place, count } = whereLine(opening.stage, opening.filled, rows, position.scene_id);
  wherePlace.textContent = place;
  whereCount.textContent = count;
}

function openWait() {
  bargedIn = false;
  clearTimeout(leaving);
  leaving = null;
  cover.classList.remove("leaving");
  if (canvas.dataset.wait === "picture") return;
  canvas.dataset.wait = "picture";
  waiting.start(matchMedia("(prefers-reduced-motion: reduce)").matches);
}

// A scene still being drawn keeps its own wait; a picture wait already leaving gives way, since
// the scene it uncovers would otherwise show beside the open card.
function coverPrediction() {
  if (canvas.dataset.wait === "picture" && leaving === null) return;
  clearTimeout(leaving);
  leaving = null;
  cover.classList.remove("leaving");
  waiting.stop();
  canvas.dataset.wait = "prediction";
}

// The runtime fades the old scene out for settle_ms after a transition fires, whatever the
// motion setting, so the cover stays opaque until that fade is over.
function endWait(settle_ms) {
  if (holding || canvas.dataset.wait === undefined || leaving !== null) return;
  const timer = setTimeout(() => {
    cover.classList.add("leaving");
    const close = () => {
      if (leaving === timer) closeWait();
    };
    const fades = cover.getAnimations();
    if (fades.length === 0) close();
    else Promise.all(fades.map((fade) => fade.finished)).then(close, close);
  }, settle_ms);
  leaving = timer;
}

function closeWait() {
  clearTimeout(leaving);
  leaving = null;
  cover.classList.remove("leaving");
  waiting.stop();
  delete canvas.dataset.wait;
}

function sketchbook(svg) {
  const NS = "http://www.w3.org/2000/svg";
  const SHEET =
    "M210 50C242 34 302 30 364 37Q371 38 371 45L369 175Q369 182 362 182C300 177 248 179 210 194Z";
  const REST = [380, 189];
  const STROKE_EASE = "cubic-bezier(.4,.05,.6,.95)";
  const TURN_EASE = "cubic-bezier(.42,0,.3,1)";
  const DRAW = [{ strokeDashoffset: 1 }, { strokeDashoffset: 0 }];
  const HOLD = [{ opacity: 1 }, { opacity: 1 }];
  // Chrome draws no zero-length dash that lands exactly on a path's end, so the dot stops at 1.001.
  const RIDE = [
    { strokeDashoffset: 2, opacity: 1 },
    { strokeDashoffset: 1.001, opacity: 1 },
  ];
  const bookPaths = [...svg.querySelectorAll(".book path")];
  const loopsLayer = svg.querySelector(".loops");
  const pointsLayer = svg.querySelector(".points");
  const fmt = (n) => Math.round(n * 100) / 100;
  const xy = (x, y) => `${fmt(x)} ${fmt(y)}`;

  function rng(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function make(parent, name, attrs) {
    const node = document.createElementNS(NS, name);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    parent.append(node);
    return node;
  }

  function ring(cx, cy, r, from = 0) {
    const ax = fmt(cx + r * Math.cos(from));
    const ay = fmt(cy + r * Math.sin(from));
    const bx = fmt(cx - r * Math.cos(from));
    const by = fmt(cy - r * Math.sin(from));
    return `M${ax} ${ay}A${r} ${r} 0 1 1 ${bx} ${by}A${r} ${r} 0 1 1 ${ax} ${ay}`;
  }

  function oval(cx, cy, rx, ry, deg) {
    const f = (deg * Math.PI) / 180;
    const pt = (t) => {
      const x = rx * Math.cos(t);
      const y = ry * Math.sin(t);
      return xy(cx + x * Math.cos(f) - y * Math.sin(f), cy + x * Math.sin(f) + y * Math.cos(f));
    };
    const arc = (t) => `A${rx} ${ry} ${deg} 0 1 ${pt(t)}`;
    const quarters = [1, 2, 3, 4].map((q) => arc((q * Math.PI) / 2)).join("");
    return `M${pt(0)}${quarters}`;
  }

  function trace(fn, from, to, steps) {
    let d = "";
    for (let i = 0; i <= steps; i++) {
      const [x, y] = fn(from + ((to - from) * i) / steps);
      d += `${i === 0 ? "M" : "L"}${fmt(x)} ${fmt(y)}`;
    }
    return d;
  }

  function edge(a, b, r) {
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const ux = (b[0] - a[0]) / len;
    const uy = (b[1] - a[1]) / len;
    return `M${xy(a[0] + ux * r, a[1] + uy * r)}L${xy(b[0] - ux * r, b[1] - uy * r)}`;
  }

  function tree() {
    const n = {
      a: [294, 68],
      b: [258, 108],
      c: [330, 108],
      d: [240, 150],
      e: [276, 150],
      f: [348, 150],
    };
    const r = 7;
    const node = (p, q) => ring(p[0], p[1], r, Math.atan2(q[1] - p[1], q[0] - p[0]));
    return [
      ring(n.a[0], n.a[1], r, Math.PI / 2),
      edge(n.a, n.b, r),
      node(n.b, n.a),
      edge(n.b, n.d, r),
      node(n.d, n.b),
      edge(n.b, n.e, r),
      node(n.e, n.b),
      edge(n.a, n.c, r),
      node(n.c, n.a),
      edge(n.c, n.f, r),
      node(n.f, n.c),
    ];
  }

  const FIGURES = [
    [
      "M240 62L240 160L354 160",
      "M246 152C266 150 282 78 304 76C324 74 336 116 352 122",
      "M282 75.6L328 75.6",
      ring(304, 76, 3.6, Math.PI),
    ],
    [
      "M252 154L252 80L334 154Z",
      "M252 142H264V154",
      ring(274.8, 131.2, 22.8, Math.PI),
      "M316 154A18 18 0 0 1 320.6 141.9",
    ],
    [
      "M238 160L354 160",
      "M246 160V146H260V124H274V96H288V78H302V88H316V114H330V136H344V160",
      "M240 153C266 151 272 70 295 68C318 66 326 151 352 153",
    ],
    [
      oval(294, 112, 56, 17, 0),
      oval(294, 112, 56, 17, 60),
      oval(294, 112, 56, 17, -60),
      ring(294, 112, 4.5, 0),
      ring(350, 112, 2.4, 0),
    ],
    tree(),
    [
      "M284 62V96L252 154Q249 162 258 162H330Q339 162 336 154L304 96V62",
      "M278 62H310",
      "M266 134Q275 129 284 134T302 134T320 134",
      ring(290, 118, 3.2, Math.PI / 2),
      ring(297, 105, 2.2, Math.PI / 2),
    ],
    [
      ring(258, 112, 26, 0),
      "M258 112L277.9 95.3",
      "M267 112A9 9 0 0 0 264.9 106.2",
      "M277.9 95.3L302.7 95.3",
      trace((x) => [x, 112 - 26 * Math.sin(((x - 296) / 60) * 2 * Math.PI)], 296, 356, 40),
    ],
  ];

  const TURN = [];
  for (let i = 0; i <= 12; i++) {
    const th = (Math.PI * i) / 12;
    const c = Math.abs(Math.cos(th)) < 0.001 ? 0.001 : Math.cos(th);
    const skew = fmt(-9 * Math.sin(th));
    TURN.push({ transform: `scale(${fmt(c * 1000) / 1000}, 1) skewY(${skew}deg)` });
  }

  function word(x0, base, letters, scale, rand) {
    const k = 1.15 * scale;
    const pts = [];
    for (let i = 0; i < letters; i++) {
      const h = (rand() < 0.24 ? 11 : 5.4) * scale;
      const loop = (rand() < 0.62 ? 1.75 : 0.7) * k;
      for (let s = i === 0 ? 0 : 1; s <= 12; s++) {
        const t = 2 * Math.PI * (i + s / 12);
        const y = base - (h * (1 - Math.cos(t))) / 2;
        pts.push([x0 + k * t + loop * Math.sin(t) + (base - y) * 0.26, y]);
      }
    }
    const d = pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${fmt(x)} ${fmt(y)}`).join("");
    return { d, end: Math.max(...pts.map((p) => p[0])) };
  }

  let seed = 1;
  let timer = 0;
  let next = 0;
  let index = 0;
  let built = [];
  const orders = new Map();

  function play(node, frames, start, duration, easing = "linear", fill = "both") {
    const anim = node.animate(frames, { duration, easing, fill });
    anim.startTime = start;
    return anim;
  }

  function sequence(into, dots, start, at, still) {
    const s = { into, t: start, at };
    s.stroke = (d, cls, speed) => {
      const ink = make(s.into, "path", { d, class: `ink ${cls}` });
      if (still) {
        ink.setAttribute("pathLength", "1");
        return;
      }
      const length = ink.getTotalLength();
      const a = ink.getPointAtLength(0);
      const b = ink.getPointAtLength(length);
      ink.setAttribute("pathLength", "1");
      s.travel([a.x, a.y]);
      const duration = Math.max(220, (length / speed) * 1000);
      play(ink, DRAW, s.t, duration, STROKE_EASE);
      for (const name of ["halo", "dot"]) {
        const dot = make(dots, "path", { d, class: name, pathLength: "1" });
        play(dot, RIDE, s.t, duration, STROKE_EASE, "none");
      }
      s.t += duration;
      s.at = [b.x, b.y];
    };
    s.travel = (p) => {
      const [x0, y0] = s.at;
      const [x1, y1] = p;
      const dist = Math.hypot(x1 - x0, y1 - y0);
      if (dist < 0.5) return;
      const lift = Math.min(14, dist * 0.2);
      const d = `M${xy(x0, y0)}Q${xy((x0 + x1) / 2, (y0 + y1) / 2 - lift)} ${xy(x1, y1)}`;
      const duration = Math.min(760, 170 + dist * 2.3);
      const dot = make(dots, "path", { d, class: "dot lifted", pathLength: "1" });
      play(dot, RIDE, s.t, duration, "cubic-bezier(.45,0,.55,1)", "none");
      s.t += duration;
      s.at = p;
    };
    s.rest = (ms) => {
      const [x, y] = s.at;
      const tip = make(dots, "path", { d: `M${fmt(x)} ${fmt(y)}h0.01`, class: "tip" });
      play(tip, HOLD, s.t, ms, "linear", "none");
      s.t += ms;
    };
    return s;
  }

  function order(cycle) {
    if (!orders.has(cycle)) {
      const rand = rng(seed * 7919 + cycle * 104729 + 17);
      const list = FIGURES.map((_, i) => i);
      for (let i = list.length - 1; i > 0; i--) {
        const j = Math.floor(rand() * (i + 1));
        [list[i], list[j]] = [list[j], list[i]];
      }
      if (cycle > 0 && list[0] === order(cycle - 1).at(-1)) [list[0], list[1]] = [list[1], list[0]];
      orders.set(cycle, list);
    }
    return orders.get(cycle);
  }

  function notes(s, rand) {
    const left = 66;
    let y = 70;
    const title = word(left, y, 4 + Math.floor(rand() * 3), 1.3, rand);
    s.stroke(title.d, "title", 220);
    const mid = xy((left + title.end) / 2, y + 4.6);
    s.stroke(`M${xy(left - 2, y + 6)}Q${mid} ${xy(title.end + 5, y + 6)}`, "title", 260);
    const lines = rand() < 0.5 ? 2 : 3;
    for (let line = 0; line < lines; line++) {
      y += line === 0 ? 27 : 21;
      const limit = left + (line === lines - 1 ? 46 + rand() * 40 : 112 + rand() * 12);
      let x = left + (line === 0 ? 0 : rand() < 0.25 ? 10 : 0);
      while (x < limit - 12) {
        const w = word(x, y, 2 + Math.floor(rand() * 5), 1, rand);
        if (w.end > limit + 4 && x > left + 12) break;
        s.stroke(w.d, "note", 280);
        x = w.end + 6 + rand() * 4;
      }
    }
  }

  function intro(start) {
    const dots = make(pointsLayer, "g", {});
    const s = sequence(loopsLayer, dots, start, [210, 50], false);
    s.rest(380);
    for (const path of bookPaths.slice(0, 3)) {
      const length = path.getTotalLength();
      const a = path.getPointAtLength(0);
      s.travel([a.x, a.y]);
      const duration = (length / 380) * 1000;
      play(path, DRAW, s.t, duration, STROKE_EASE, "backwards");
      const d = path.getAttribute("d");
      for (const name of ["halo", "dot"]) {
        const dot = make(dots, "path", { d, class: name, pathLength: "1" });
        play(dot, RIDE, s.t, duration, STROKE_EASE, "none");
      }
      s.t += duration;
      const b = path.getPointAtLength(length);
      s.at = [b.x, b.y];
    }
    for (const path of bookPaths.slice(3)) {
      play(path, [{ opacity: 0 }, { opacity: 1 }], s.t - 200, 700, "ease", "backwards");
    }
    s.travel(REST);
    s.rest(500);
    return { end: s.t, nodes: [dots] };
  }

  function loop(k, start, still) {
    const rand = rng(seed * 1000003 + k * 7907 + 3);
    const group = make(loopsLayer, "g", { class: "loop" });
    const writing = make(group, "g", {});
    const leaf = make(group, "g", { class: "leaf" });
    make(leaf, "path", { d: SHEET, class: "sheet" });
    const figure = make(leaf, "g", {});
    const dots = make(pointsLayer, "g", { class: "loop" });
    const s = sequence(writing, dots, start, REST, still);
    notes(s, rand);
    s.into = figure;
    const n = FIGURES.length;
    for (const d of FIGURES[order(Math.floor(k / n))[k % n]]) s.stroke(d, "", 132);
    if (still) return;
    s.travel(REST);
    s.rest(1100 + rand() * 600);
    const turn = 1800;
    play(leaf, TURN, s.t, turn, TURN_EASE);
    const hide = [{ opacity: 1, offset: 0.5 }, { opacity: 0, offset: 0.5 }];
    play(figure, [{ opacity: 1 }, ...hide, { opacity: 0 }], s.t, turn, TURN_EASE);
    s.rest(turn + 300);
    for (const g of [group, dots]) play(g, HOLD, start, s.t - start, "linear", "none");
    return { end: s.t, nodes: [group, dots] };
  }

  function pump() {
    const now = document.timeline.currentTime;
    // A hidden tab throttles this timer; the drawing resumes now rather than replay the gap.
    next = Math.max(next, now);
    while (next < now + 2500) {
      const piece = loop(index++, next, false);
      built.push(piece);
      next = piece.end;
    }
    const done = built.filter((piece) => piece.end < now - 200);
    for (const piece of done) piece.nodes.forEach((node) => node.remove());
    built = built.filter((piece) => piece.end >= now - 200);
    timer = setTimeout(pump, 700);
  }

  function stop() {
    clearTimeout(timer);
    for (const anim of svg.getAnimations({ subtree: true })) anim.cancel();
    loopsLayer.replaceChildren();
    pointsLayer.replaceChildren();
    built = [];
    orders.clear();
  }

  function start(still) {
    stop();
    seed = Math.floor(Math.random() * 1e6);
    svg.classList.toggle("still", still);
    if (still) {
      loop(seed % FIGURES.length, 0, true);
      return;
    }
    const first = intro(document.timeline.currentTime);
    built = [first];
    next = first.end;
    index = 0;
    pump();
  }

  return { start, stop };
}

function toggleKeys(open = keys.hidden) {
  keys.hidden = !open;
  keysButton.setAttribute("aria-expanded", String(open));
}

function toggleWhere(open = outline.hidden) {
  outline.hidden = !open;
  where.setAttribute("aria-expanded", String(open));
}

function unfold() {
  app.classList.remove("collapsed");
  side.inert = false;
  collapseButton.setAttribute("aria-expanded", "true");
}

function fold() {
  toggleKeys(false);
  toggleWhere(false);
  app.classList.add("collapsed");
  side.inert = true;
  collapseButton.setAttribute("aria-expanded", "false");
}

function toggleOutline() {
  for (const running of [...side.getAnimations(), ...glides]) running.finish();
  const moving = [...canvas.children].filter((each) => each !== cover);
  if (!loading.hidden) moving.push(...loading.children);
  const first = moving.map((each) => each.getBoundingClientRect());
  if (app.classList.contains("collapsed")) unfold();
  else fold();
  glides = [];
  // getAnimations flushes style, so it holds the slide just started; none runs under reduced motion.
  const [slide] = side.getAnimations();
  if (slide === undefined) return;
  const { duration, easing } = slide.effect.getTiming();
  const fit = (box) => Math.min(box.width / 1600, box.height / 900);
  moving.forEach((each, i) => {
    const last = each.getBoundingClientRect();
    if (last.width === 0) return;
    // A frame centres a 1600 by 900 drawing at its fit, so the drawing holds its centre and scale.
    const frame = each.tagName === "IFRAME";
    const x = first[i].x - last.x + (frame ? (first[i].width - last.width) / 2 : 0);
    const y = first[i].y - last.y + (frame ? (first[i].height - last.height) / 2 : 0);
    const scale = frame ? fit(first[i]) / fit(last) : 1;
    const from = `translate(${x}px, ${y}px) scale(${scale})`;
    glides.push(each.animate([{ transform: from }, { transform: "none" }], { duration, easing }));
  });
}

function sendTheme() {
  const name = dark.matches ? "dark" : "light";
  sendJson({ type: "theme", theme: name });
  theme(name);
}

function download(name, type, text) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function markdown() {
  const lines = [`# ${card.subject}`, ""];
  turns.forEach((turn, i) => {
    lines.push(`## turn ${i + 1}`, "");
    lines.push(`**you:** ${turn.learner}`, "");
    lines.push(`**tutor:** ${turn.tutor.join(" ")}`, "");
  });
  lines.push("## visuals", "");
  for (const { title } of entries()) lines.push(`_visual: ${title}_`);
  return lines.join("\n") + "\n";
}

function exportSession(format) {
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  const stamp =
    `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}` +
    `-${pad(now.getHours())}${pad(now.getMinutes())}`;
  const slug = card.subject.toLowerCase().replace(/[^a-z0-9]+/g, "-");
  const name = `tutor-${slug}-${stamp}`;
  if (format === "json") {
    const session = {
      version: 1,
      subject: card.subject,
      starting_from: card.starting_from,
      theme: dark.matches ? "dark" : "light",
      exported_at: now.toISOString(),
      turns,
      visuals: entries(),
    };
    download(`${name}.json`, "application/json", JSON.stringify(session, null, 2));
  } else {
    download(`${name}.md`, "text/markdown", markdown());
  }
}

function gatheringComplete(peer) {
  if (peer.iceGatheringState === "complete") return Promise.resolve();
  return new Promise((resolve) => {
    peer.addEventListener("icegatheringstatechange", () => {
      if (peer.iceGatheringState === "complete") resolve();
    });
  });
}

async function pollStats(peer) {
  const report = await peer.getStats();
  if (peer !== pc) return;
  report.forEach((entry) => {
    if (entry.kind !== "audio") return;
    if (entry.type === "outbound-rtp") state.packetsSent = entry.packetsSent;
    if (entry.type === "inbound-rtp") state.packetsReceived = entry.packetsReceived;
    if (entry.type === "media-source") state.audioLevel = entry.audioLevel ?? 0;
  });
  render();
}

async function connect() {
  state.stage = "requesting microphone";
  render();

  mic = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false },
  });
  const micTrack = mic.getAudioTracks()[0];
  const applied = micTrack.getSettings().echoCancellation;
  state.echoCancellation =
    applied === true ? "true" : String(applied) + " (requested true; the tutor will hear itself)";

  const peer = new RTCPeerConnection();
  pc = peer;

  peer.addEventListener("track", (event) => {
    audioEl.srcObject = new MediaStream([event.track]);
  });

  peer.addEventListener("connectionstatechange", () => {
    if (peer !== pc) return;
    state.connection = peer.connectionState;
    clearInterval(statsTimer);
    statsTimer = null;
    if (peer.connectionState === "connected") {
      statsTimer = setInterval(() => {
        pollStats(peer).catch((error) => release("stats unavailable: " + error));
      }, 1000);
    }
    if (["disconnected", "failed", "closed"].includes(peer.connectionState)) {
      release("connection " + peer.connectionState);
      return;
    }
    render();
  });

  channel = peer.createDataChannel("tutor");
  channel.addEventListener("open", () => {
    state.channel = "open";
    openHandlers.forEach((handler) => handler());
    render();
  });
  channel.addEventListener("close", () => {
    state.channel = "closed";
    render();
  });
  channel.addEventListener("message", (event) => {
    const payload = JSON.parse(event.data);
    const handler = handlers.get(payload.type);
    if (handler) handler(payload);
  });
  state.channel = "connecting";

  peer.addTrack(micTrack, mic);
  await peer.setLocalDescription(await peer.createOffer());

  state.stage = "gathering ice candidates";
  render();
  await gatheringComplete(peer);

  state.stage = "posting offer";
  render();
  const response = await fetch("/offer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      sdp: peer.localDescription.sdp,
      type: "offer",
      session: {
        subject: card.subject,
        folder: card.folder,
        starting_from: card.starting_from,
      },
    }),
  });
  if (!response.ok) {
    release("offer rejected with " + response.status);
    return;
  }

  await peer.setRemoteDescription(new RTCSessionDescription(await response.json()));
  state.stage = "answer applied";
  render();
}

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  card = {
    subject: subjectInput.value,
    folder: folderInput.value,
    starting_from: startingInput.value,
  };
  connectButton.disabled = true;
  connect().catch((error) => release("failed: " + error));
});

document.addEventListener("keydown", (event) => {
  if (event.repeat || event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.key === "Escape") {
    toggleKeys(false);
    toggleWhere(false);
    return;
  }
  if (["INPUT", "TEXTAREA", "SELECT"].includes(event.target.tagName)) return;
  const open = channel !== null && channel.readyState === "open";
  if (event.key === "d") {
    debug.hidden = !debug.hidden;
  } else if (event.key === "e" && open) {
    exportSession("json");
  } else if (event.key === "m" && open) {
    exportSession("markdown");
  } else if (event.key === "o" && !side.hidden && app.dataset.path !== "direct") {
    toggleOutline();
  }
});

keysButton.addEventListener("click", () => toggleKeys());
where.addEventListener("click", () => toggleWhere());
collapseButton.addEventListener("click", toggleOutline);
expandButton.addEventListener("click", toggleOutline);

document.addEventListener("pointerdown", (event) => {
  if (!outline.contains(event.target) && !where.contains(event.target)) toggleWhere(false);
});

// A press inside a frame never reaches this document; the window losing focus is its only trace.
window.addEventListener("blur", () => toggleWhere(false));

say.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.isComposing) {
    event.preventDefault();
    const text = say.value.trim();
    if (text !== "" && channel !== null && channel.readyState === "open") {
      sendJson({ type: "say", text });
      say.value = "";
      typed("");
    }
  }
});

say.addEventListener("input", () => typed(say.value));

dark.addEventListener("change", () => {
  if (channel !== null && channel.readyState === "open") sendTheme();
});

onPayload("state", (payload) => {
  if (payload.interrupted) {
    dropHeld();
    clearTimeout(questionTimer);
  }
  bargedIn ||= payload.interrupted;
  clearTimeout(stateTimer);
  const waits = new Set(held);
  if (payload.lead_ms > 0 && !payload.interrupted) {
    stateTimer = setTimeout(() => settle(stateTimer), payload.lead_ms);
    waits.add(stateTimer);
  }
  if (waits.size === 0) applyState(payload);
  else pendingState = { payload, waits };
});

onPayload("caption", (payload) => {
  let turn = turns.find((each) => each.turn_id === payload.turn_id);
  if (turn === undefined) {
    turn = { turn_id: payload.turn_id, learner: "", tutor: [] };
    turns.push(turn);
  }
  turn.tutor.push(payload.text);
  if (payload.turn_id !== replyTurn) startTurn(payload.turn_id);
  const timer = setTimeout(() => {
    held.delete(timer);
    if (bargedIn && canvas.dataset.wait === "picture") endWait(0);
    showSentence(payload);
    settle(timer);
  }, payload.lead_ms);
  held.add(timer);
});

onPayload("transcript", (payload) => {
  turns.push({ turn_id: payload.turn_id, learner: payload.text, tutor: [] });
  startTurn(payload.turn_id);
  const line = document.createElement("p");
  line.className = "learner";
  line.textContent = payload.text;
  thread.append(line);
  thread.scrollTop = thread.scrollHeight;
});

onPayload("attach", (payload) => {
  scenes = createScenes();
  cues.attach(payload.epoch);
  staged.then((runtime) => runtime.cue("attach", { epoch: payload.epoch }, null));
  after(() => {
    epoch = payload.epoch;
    moved(UNPLACED);
    lastCue = 0;
  });
});

onPayload("cue", (payload) => {
  cues.hold(payload);
});

onPayload("sync", (payload) => {
  if (!cues.sync(payload)) return;
  const synced = staged.then((runtime) => runtime.cue("sync", {}, null));
  after(async () => {
    const result = await synced;
    const { scene_id, step, revision } = result.position ?? position;
    sendLesson({
      type: "lesson.synced",
      epoch,
      barrier: payload.barrier,
      scene_id,
      step,
      revision,
      last_cue: lastCue,
    });
  });
});

onPayload("scene", (payload) => {
  if (!scenes.put(payload)) return;
  after(() => {
    const command = landing(payload, position);
    if (command === null) return;
    staged.then((runtime) => runtime.cue(command.op, command.args, command.stamp));
  });
});

function markCurrent() {
  const current = position.scene_id;
  for (const item of lessonList.children) {
    if (item.dataset.id === current) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  }
}

function moved(next) {
  const entered = next.scene_id !== position.scene_id;
  const { scene_id, version, step, revision } = next;
  position = { scene_id, version, step, revision };
  if (!entered) return;
  markCurrent();
  showWhere();
  const row = rows.find((each) => each.id === scene_id);
  if (row !== undefined && !divided.has(row.id)) divide(row);
}

onPayload("lesson", (payload) => {
  holding = payload.wait === "picture";
  if (holding && loading.hidden) openWait();
  rows = payload.scenes;
  const current = position.scene_id ?? payload.current;
  lessonList.replaceChildren(
    ...rows.map((scene) => {
      const item = document.createElement("li");
      item.textContent = scene.title;
      item.dataset.id = scene.id;
      item.dataset.status = scene.status;
      if (scene.id === current) item.setAttribute("aria-current", "step");
      return item;
    }),
  );
  where.disabled = rows.length === 0;
  if (where.disabled) toggleWhere(false);
  showWhere();
  if (!loading.hidden && payload.wait !== null) loading.dataset.wait = payload.wait;
});

onPayload("question", (payload) => {
  clearTimeout(questionTimer);
  if (payload.text === null) {
    showQuestion(null);
    return;
  }
  questionTimer = setTimeout(() => {
    showQuestion(payload);
    const lifted = loading.hidden || loading.classList.contains("leaving");
    if (lifted && coversPicture(payload.label, payload.text)) coverPrediction();
  }, payload.lead_ms);
});

onPayload("facts", (payload) => {
  if (payload.lead_ms === 0) {
    showFacts(payload);
    return;
  }
  const timer = setTimeout(() => {
    factTimers.delete(timer);
    showFacts(payload);
  }, payload.lead_ms);
  factTimers.add(timer);
});

onPayload("stage", (payload) => {
  opening = { stage: payload.stage, filled: payload.filled };
  showWhere();
});

onPayload("outline", (payload) => {
  app.dataset.path = "direct";
  endLoading();
  outlines.hold(payload);
});

onPayload("picture", (payload) => {
  pictures.hold(payload);
});

onPayload("direct.scene", (payload) => {
  pictures.hold(payload);
});

onPayload("notice", (payload) => {
  const follow = atFoot(thread.scrollTop, thread.clientHeight, thread.scrollHeight);
  directNotice.hidden = payload.kind !== "waiting";
  listeningNotice.hidden = payload.kind !== "listening";
  stoppedNotice.hidden = payload.kind !== "stopped";
  if (follow) thread.scrollTop = thread.scrollHeight;
  if (payload.kind !== "over" && payload.kind !== "stopped") return;
  app.dataset.lesson = "over";
  say.disabled = true;
  liveText.textContent = "lesson over";
  thread.querySelector(".now")?.classList.remove("now");
});

mount(canvas);
onJson("diagram.push", receive);
onJson("diagram.clear", receive);
onJson("source.highlight", receive);
onJson("app.push", receive);
onJson("state", receive);
onJson("caption", receive);
onJson("transcript", receive);
onJson("lesson.scene", receive);
onJson("lesson.attach", receive);
onJson("lesson.cue", receive);
onJson("lesson.sync", receive);
onJson("lesson.state", receive);
onJson("question.card", receive);
onJson("example.facts", receive);
onJson("opening.stage", receive);
onJson("direct.outline", receive);
onJson("direct.picture", receive);
onJson("direct.scene", receive);
onJson("direct.notice", receive);
onOpen(reset);
onOpen(begin);
onOpen(openLoading);
onOpen(sendTheme);
render();
