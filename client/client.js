import { entries, mount, onPayload, receive, reset, staged, theme } from "/visuals.js";
import { createCues } from "/cues.js";
import { ackFor, checkpointFor, createScenes, cueCommand, landing } from "/motion/host.mjs";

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
const canvasTitle = canvas.querySelector(".title");
const expandButton = canvas.querySelector(".expand");
const band = stage.querySelector(".band");
const liveText = stage.querySelector(".band .chip.live").lastElementChild;
const reply = stage.querySelector(".reply");
const you = reply.querySelector(".you");
const said = reply.querySelector(".said p");
const say = document.getElementById("say");
const side = document.querySelector(".side");
const sideSubject = side.querySelector(".side-subject");
const sideFolder = side.querySelector(".side-folder");
const lessonList = side.querySelector(".lesson");
const keysButton = side.querySelector(".keys-button");
const keys = document.getElementById("keys");
const collapseButton = side.querySelector(".collapse");
const loading = document.querySelector(".loading");
const loadingSubject = loading.querySelector(".loading-subject");
const loadingOutline = loading.querySelector(".loading-outline");
const drawer = document.querySelector(".drawer");
const thread = drawer.querySelector(".thread");
const audioEl = document.getElementById("tutor");
const dark = matchMedia("(prefers-color-scheme: dark)");
const UNPLACED = { scene_id: null, version: 0, step: 0, revision: 0 };

const handlers = new Map();
const openHandlers = [];
const turns = [];
const held = new Set();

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
let rows = [];
let scenes = createScenes();
let epoch = 0;
let position = UNPLACED;
let lastCue = 0;
let chain = Promise.resolve();
let glides = [];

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
    const { op, args, stamp } = cueCommand(cue, scenes);
    const answered = staged.then((runtime) => runtime.cue(op, args, stamp));
    after(async () => {
      const result = await answered;
      sendLesson(ackFor(cue, result, position));
      if (result.position !== null) moved(result.position);
      if (result.outcome === "fired") lastCue = cue.cue_id;
    });
  },
  drop: (cue, reason) => {
    const result = { outcome: "dropped", reason, position: null, report: null };
    after(() => sendLesson(ackFor(cue, result, position)));
  },
});

staged.then((runtime) =>
  runtime.onCheckpoint((checkpoint) =>
    after(() => {
      moved(checkpoint);
      sendLesson(checkpointFor(epoch, checkpoint));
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
  for (const timer of held) clearTimeout(timer);
  held.clear();
  cues.drop("barrier");
  pendingState = null;
}

function applyState(payload) {
  liveText.textContent = payload.state;
  reply.classList.toggle("speaking", payload.state === "speaking");
}

function startTurn(turnId) {
  dropHeld();
  replyTurn = turnId;
  you.textContent = "";
  said.replaceChildren();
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
  loading.hidden = true;
  loading.classList.remove("leaving");
  delete loading.dataset.wait;
  note.textContent = reason;
  welcome.hidden = false;
  stage.hidden = true;
  connectButton.disabled = false;
  render();
}

function begin() {
  sideSubject.textContent = card.subject;
  sideFolder.textContent = card.folder;
  sideFolder.hidden = card.folder === "";
  startTurn("");
  say.value = "";
  reply.classList.remove("speaking");
  thread.replaceChildren();
  turns.length = 0;
  rows = [];
  lessonList.replaceChildren();
  liveText.textContent = "listening";
  welcome.hidden = true;
  stage.hidden = false;
  side.hidden = false;
}

function openLoading() {
  loading.hidden = false;
  loading.dataset.wait = "planning";
  loadingSubject.textContent = card.subject;
  loadingOutline.replaceChildren();
}

function endLoading() {
  if (loading.hidden || loading.classList.contains("leaving")) return;
  loading.classList.add("leaving");
  app.classList.add("entering");
  const close = () => {
    loading.hidden = true;
  };
  const fades = loading.getAnimations();
  if (fades.length === 0) close();
  else Promise.all(fades.map((fade) => fade.finished)).then(close, close);
}

function toggleKeys(open = keys.hidden) {
  keys.hidden = !open;
  keysButton.setAttribute("aria-expanded", String(open));
}

function unfold() {
  app.classList.remove("collapsed");
  side.inert = false;
  collapseButton.setAttribute("aria-expanded", "true");
}

function fold() {
  toggleKeys(false);
  app.classList.add("collapsed");
  side.inert = true;
  collapseButton.setAttribute("aria-expanded", "false");
}

function toggleOutline() {
  for (const running of [...side.getAnimations(), ...glides]) running.finish();
  const moving = [...canvas.children, ...band.children];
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
    // A caption that widens keeps its old wrap until it lands, so no line runs into the box beside it.
    const hold = !frame && first[i].width < last.width ? { maxWidth: `${first[i].width}px` } : {};
    const frames = [{ transform: from, ...hold }, { transform: "none", ...hold }];
    glides.push(each.animate(frames, { duration, easing }));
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
  if (["INPUT", "TEXTAREA", "SELECT"].includes(event.target.tagName)) return;
  const open = channel !== null && channel.readyState === "open";
  if (event.key === "t") {
    drawer.hidden = !drawer.hidden;
    app.classList.toggle("with-drawer", !drawer.hidden);
  } else if (event.key === "d") {
    debug.hidden = !debug.hidden;
  } else if (event.key === "e" && open) {
    exportSession("json");
  } else if (event.key === "m" && open) {
    exportSession("markdown");
  } else if (event.key === "o" && !side.hidden) {
    toggleOutline();
  } else if (event.key === "Escape") {
    toggleKeys(false);
  }
});

keysButton.addEventListener("click", () => toggleKeys());
collapseButton.addEventListener("click", toggleOutline);
expandButton.addEventListener("click", toggleOutline);

say.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.isComposing) {
    event.preventDefault();
    const text = say.value.trim();
    if (text !== "" && channel !== null && channel.readyState === "open") {
      sendJson({ type: "say", text });
      say.value = "";
    }
  }
});

dark.addEventListener("change", () => {
  if (channel !== null && channel.readyState === "open") sendTheme();
});

onPayload("state", (payload) => {
  if (payload.interrupted) dropHeld();
  pendingState = null;
  if (payload.state === "listening" && !payload.interrupted && held.size > 0) {
    pendingState = payload;
    return;
  }
  applyState(payload);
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
    const span = document.createElement("span");
    span.className = "now";
    span.textContent = payload.text;
    said.querySelector(".now")?.classList.remove("now");
    said.append(" ", span);
    endLoading();
    you.textContent = "";
    if (held.size === 0 && pendingState !== null) applyState(pendingState);
  }, payload.lead_ms);
  held.add(timer);
  const last = thread.lastElementChild;
  if (last !== null && last.classList.contains("tutor") && last.dataset.turn === payload.turn_id) {
    last.textContent += " " + payload.text;
  } else {
    const line = document.createElement("p");
    line.className = "tutor";
    line.dataset.turn = payload.turn_id;
    line.textContent = payload.text;
    thread.append(line);
  }
  thread.scrollTop = thread.scrollHeight;
});

onPayload("transcript", (payload) => {
  turns.push({ turn_id: payload.turn_id, learner: payload.text, tutor: [] });
  startTurn(payload.turn_id);
  you.textContent = payload.text;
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

function setSceneLine(text) {
  if (canvasTitle.textContent === text) return;
  canvasTitle.textContent = text;
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  canvasTitle.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 500, easing: "ease" });
}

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
  setSceneLine(rows.find((row) => row.id === scene_id)?.title ?? "");
  markCurrent();
}

onPayload("lesson", (payload) => {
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
  if (rows.length > 0) setSceneLine(rows.find((row) => row.id === current)?.title ?? "");
  if (!loading.hidden && rows.length > 0) {
    loading.dataset.wait = "preparing";
    const first = loadingOutline.children.length === 0;
    loadingOutline.replaceChildren(
      ...rows.map((row, i) => {
        const entry = document.createElement("li");
        entry.textContent = row.title;
        entry.dataset.status = row.status;
        if (first) {
          entry.className = "rise";
          entry.style.setProperty("--i", String(i));
        }
        return entry;
      }),
    );
  }
});

onPayload("history", (items, current) => {
  setSceneLine(current >= 0 ? items[current].title : "");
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
onOpen(reset);
onOpen(begin);
onOpen(openLoading);
onOpen(sendTheme);
render();
