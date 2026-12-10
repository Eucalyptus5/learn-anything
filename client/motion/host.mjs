export const STAGE_DOCUMENT =
  '<!doctype html><meta charset="utf-8"><body><script type="module" src="/motion/page.mjs"></script></body>';

const PREDICTION = "Your prediction";
// The names tutor/direct/scene.py gives the graph and its row in every scene it writes.
const KEPT = ["g", "r"];

function plain(value) {
  return (
    value !== null && typeof value === "object" && Object.getPrototypeOf(value) === Object.prototype
  );
}

function reported(result) {
  return result.report === null ? { error: result.reason } : result.report;
}

function sceneCommands({ scene_id, version, data, play }, kept) {
  const landing = {
    scene_id,
    scene: { scene_id, version, data },
    keep: kept ? KEPT : [],
    step: kept ? 1 : 0,
  };
  // The data reaches here checked only for its format, so its step list is not trusted to exist.
  const last = Array.isArray(data.steps) ? data.steps.length : 0;
  if (play === null) return [["transition", landing], ["show", { step: last }]];
  const led = play > 2 ? [["show", { step: play - 1 }]] : [];
  return [["transition", landing], ...led, ["play", { step: play }]];
}

export function mountRuntime(container, { clock, theme, scheme, custom = false }) {
  const doc = container.ownerDocument;
  const win = doc.defaultView;
  const frame = doc.createElement("iframe");
  frame.setAttribute("sandbox", "allow-scripts");
  frame.setAttribute("allow", "");
  frame.setAttribute("referrerpolicy", "no-referrer");
  Object.assign(frame.style, { display: "block", width: "100%", height: "100%", border: "0" });
  frame.srcdoc = STAGE_DOCUMENT;
  const pending = new Map();
  const callbacks = [];
  const framed = [];
  let showing = null;
  let sent = null;
  let owed = 0;
  let queue = [];
  let next = 1;
  let disposed = false;

  function post(message) {
    frame.contentWindow.postMessage(message, "*");
  }

  function send(op, args, stamp, shape) {
    if (disposed) return Promise.resolve({ error: "disposed" });
    const id = next;
    next += 1;
    const message = { type: "motion.command", id, op, args, stamp };
    if (queue === null) post(message);
    else queue.push(message);
    return new Promise((resolve) => pending.set(id, { resolve, shape }));
  }

  function received(event) {
    if (event.source !== frame.contentWindow || !plain(event.data)) return;
    const { data } = event;
    if (data.type === "motion.checkpoint") {
      for (const callback of callbacks) callback(data.checkpoint);
      return;
    }
    if (data.type === "motion.presented") {
      for (const resolve of framed.splice(0)) resolve(true);
      return;
    }
    if (data.type !== "motion.result" || !pending.has(data.id) || !plain(data.result)) return;
    const { resolve, shape } = pending.get(data.id);
    pending.delete(data.id);
    resolve(shape(data.result));
  }

  frame.addEventListener(
    "load",
    () => {
      if (disposed) return;
      const mount = { type: "motion.mount", clock, theme, scheme };
      post(custom ? { ...mount, custom: true } : mount);
      for (const message of queue) post(message);
      queue = null;
    },
    { once: true },
  );
  win.addEventListener("message", received);
  container.append(frame);

  function command(name, args) {
    return send(name, args, null, reported);
  }

  // Only the frame's answers tell which scene it shows. While one is owed, what was sent is taken
  // to have landed, so two pushes of one scene sent together still glide from one to the next.
  function asked(id) {
    const same = id !== null && id === (owed === 0 ? showing : sent);
    sent = id;
    owed += 1;
    return same;
  }

  function answered(id, fired) {
    owed -= 1;
    if (fired) showing = id;
  }

  // Results come back in the order sent, so the last one knows whether every command fired; only
  // then does the frame's next presented frame answer for the scene.
  function drawn(id, commands) {
    let fired = true;
    const answers = commands.map(([op, args], at) =>
      send(op, args, null, (result) => {
        fired = fired && result.outcome === "fired";
        if (at === 0) answered(id, fired);
        if (!fired || at < commands.length - 1) return fired;
        return new Promise((resolve) => framed.push(resolve));
      }),
    );
    return answers.at(-1).then((answer) => answer === true);
  }

  return {
    command,
    cue: (op, args, stamp) => send(op, args, stamp, (result) => result),
    tick: (ms) =>
      send("tick", { ms }, null, (result) => (result.report === null ? reported(result) : null)),
    probe: () => command("probe", {}),
    scheme: (name) => send("scheme", { scheme: name }, null, () => null),
    tables: (pieces) => send("tables", { pieces }, null, (result) => result),
    board(picture, settle = false) {
      asked(null);
      return send("board", { picture, settle }, null, (result) => {
        // A board the frame ran took the scene off, whether or not the picture was drawn.
        answered(null, Object.hasOwn(result, "ok"));
        return result;
      });
    },
    scene(payload) {
      if (payload === null) {
        asked(null);
        return drawn(null, [["transition", { scene_id: null, scene: null, keep: [] }]]);
      }
      const { scene_id } = payload;
      return drawn(scene_id, sceneCommands(payload, asked(scene_id)));
    },
    onCheckpoint(callback) {
      callbacks.push(callback);
    },
    dispose() {
      disposed = true;
      win.removeEventListener("message", received);
      frame.remove();
      for (const { resolve } of pending.values()) resolve({ error: "disposed" });
      pending.clear();
      for (const resolve of framed.splice(0)) resolve(false);
      return Promise.resolve();
    },
  };
}

export function createScenes() {
  const held = new Map();
  return {
    put(payload) {
      const kept = held.get(payload.scene_id);
      if (kept !== undefined && kept.version >= payload.version) return false;
      const { scene_id, version, data } = payload;
      held.set(scene_id, { scene_id, version, data });
      return true;
    },
    get: (sceneId) => held.get(sceneId) ?? null,
  };
}

export function coversPicture(label, text) {
  return label === PREDICTION && text !== null;
}

export function cueCommand(cue, scenes) {
  const stamp = { epoch: cue.epoch, scene_id: cue.scene_id, revision: cue.revision };
  if (cue.tag.kind === "step") {
    return { op: "play", args: { step: cue.tag.n, timing: { audio_ms: cue.audio_ms } }, stamp };
  }
  const scene = scenes.get(cue.tag.scene_id);
  const keep = scene === null ? [] : scene.data.keep;
  return { op: "transition", args: { scene_id: cue.tag.scene_id, scene, keep, step: 1 }, stamp };
}

export function landing(payload, position) {
  if (payload.scene_id !== position.scene_id || payload.version <= position.version) return null;
  const { scene_id, version, data } = payload;
  return { op: "load", args: { scene: { scene_id, version, data } }, stamp: null };
}

export function ackFor(cue, result, last) {
  const { scene_id, step, revision } = result.position ?? last;
  return {
    type: "lesson.ack",
    epoch: cue.epoch,
    barrier: cue.barrier,
    cue_id: cue.cue_id,
    outcome: result.outcome,
    reason: result.reason,
    scene_id,
    step,
    revision,
  };
}

export function checkpointFor(epoch, { scene_id, version, step, revision }) {
  return { type: "lesson.checkpoint", epoch, scene_id, version, step, revision };
}
