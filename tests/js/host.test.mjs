import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";

import {
  ackFor,
  checkpointFor,
  coversPicture,
  createScenes,
  cueCommand,
  landing,
  mountRuntime,
} from "../../client/motion/host.mjs";

const STAGE_DOCUMENT =
  '<!doctype html><meta charset="utf-8"><body><script type="module" src="/motion/page.mjs"></script></body>';
const THEME = { roles: ["primary"] };
const OPTIONS = { clock: "manual", theme: THEME, scheme: "light" };
const MOUNT = { type: "motion.mount", ...OPTIONS };
const REPORT = { step: 1, settled: true, failed: null };
const POSITION = { scene_id: null, version: 0, step: 1, revision: 1 };
const FIRED = { outcome: "fired", reason: null, position: POSITION, report: REPORT };
const DROPPED = { outcome: "dropped", reason: "range", position: POSITION, report: null };
const STAMP = { epoch: 1, scene_id: null, revision: 0 };

function fakeWindow() {
  const listeners = [];
  return {
    listeners,
    addEventListener(type, callback) {
      listeners.push([type, callback]);
    },
    removeEventListener(type, callback) {
      const at = listeners.findIndex((each) => each[0] === type && each[1] === callback);
      if (at !== -1) listeners.splice(at, 1);
    },
    dispatch(event) {
      for (const [type, callback] of [...listeners]) if (type === "message") callback(event);
    },
  };
}

function fakeFrame() {
  const listeners = [];
  const posted = [];
  return {
    listeners,
    posted,
    attributes: [],
    style: {},
    srcdoc: null,
    removed: false,
    contentWindow: {
      postMessage(message, origin) {
        posted.push({ message, origin });
      },
    },
    setAttribute(name, value) {
      this.attributes.push([name, value]);
    },
    addEventListener(type, callback) {
      listeners.push([type, callback]);
    },
    fire(type) {
      for (const [each, callback] of listeners) if (each === type) callback();
    },
    remove() {
      this.removed = true;
    },
  };
}

function mounted(options = OPTIONS) {
  const win = fakeWindow();
  const created = [];
  const appended = [];
  const container = {
    ownerDocument: {
      defaultView: win,
      createElement(tag) {
        const element = fakeFrame();
        created.push([tag, element]);
        return element;
      },
    },
    append(node) {
      appended.push(node);
    },
  };
  const runtime = mountRuntime(container, options);
  const [[, frame]] = created;
  return { win, created, appended, frame, runtime };
}

function messages(frame) {
  return frame.posted.map(({ message }) => message);
}

function answer(win, frame, id, result) {
  win.dispatch({ source: frame.contentWindow, data: { type: "motion.result", id, result } });
}

function flush() {
  return new Promise((resolve) => setImmediate(resolve));
}

test("the runtime mounts one sandboxed stage frame holding the fixed stage document", () => {
  const { created, appended, frame, win } = mounted();
  assert.deepEqual(
    created.map(([tag]) => tag),
    ["iframe"],
  );
  assert.deepEqual(appended, [frame]);
  assert.equal(frame.srcdoc, STAGE_DOCUMENT);
  assert.deepEqual(
    [...frame.attributes].sort(),
    [
      ["allow", ""],
      ["referrerpolicy", "no-referrer"],
      ["sandbox", "allow-scripts"],
    ],
  );
  assert.deepEqual(
    win.listeners.map(([type]) => type),
    ["message"],
  );
  assert.deepEqual(frame.posted, []);
});

test("the mount is posted first on the frame's load, and earlier commands follow it in order", async () => {
  const { frame, runtime, win } = mounted();
  const loading = runtime.command("load", { scene: null });
  const cued = runtime.cue("show", { step: 1 }, STAMP);
  assert.deepEqual(frame.posted, []);
  frame.fire("load");
  assert.deepEqual(
    frame.posted.map(({ origin }) => origin),
    ["*", "*", "*"],
  );
  assert.deepEqual(messages(frame), [
    MOUNT,
    { type: "motion.command", id: 1, op: "load", args: { scene: null }, stamp: null },
    { type: "motion.command", id: 2, op: "show", args: { step: 1 }, stamp: STAMP },
  ]);
  answer(win, frame, 2, FIRED);
  answer(win, frame, 1, DROPPED);
  assert.deepEqual(await cued, FIRED);
  assert.deepEqual(await loading, { error: "range" });
});

test("command posts unstamped and resolves to the report, or an error when there is none", async () => {
  const { frame, runtime, win } = mounted();
  frame.fire("load");
  const fired = runtime.command("show", { step: 1 });
  const failed = runtime.command("draw", { additions: {} });
  const refused = runtime.command("show", { step: 99 });
  assert.deepEqual(
    messages(frame)
      .slice(1)
      .map(({ op, stamp }) => [op, stamp]),
    [
      ["show", null],
      ["draw", null],
      ["show", null],
    ],
  );
  const failure = { outcome: "failed", reason: "layout", position: POSITION, report: REPORT };
  answer(win, frame, 1, FIRED);
  answer(win, frame, 2, failure);
  answer(win, frame, 3, DROPPED);
  assert.deepEqual(await fired, REPORT);
  assert.deepEqual(await failed, REPORT);
  assert.deepEqual(await refused, { error: "range" });
});

test("cue posts its stamp and resolves to the whole result", async () => {
  const { frame, runtime, win } = mounted();
  frame.fire("load");
  const cued = runtime.cue("play", { step: 1 }, STAMP);
  assert.deepEqual(messages(frame)[1], {
    type: "motion.command",
    id: 1,
    op: "play",
    args: { step: 1 },
    stamp: STAMP,
  });
  answer(win, frame, 1, DROPPED);
  assert.deepEqual(await cued, DROPPED);
});

test("tick and probe post their ops, and tick resolves to null unless it is refused", async () => {
  const { frame, runtime, win } = mounted();
  frame.fire("load");
  const ticked = runtime.tick(33);
  const probed = runtime.probe();
  const refused = runtime.tick(33);
  assert.deepEqual(
    messages(frame)
      .slice(1)
      .map(({ op, args, stamp }) => [op, args, stamp]),
    [
      ["tick", { ms: 33 }, null],
      ["probe", {}, null],
      ["tick", { ms: 33 }, null],
    ],
  );
  answer(win, frame, 1, FIRED);
  answer(win, frame, 2, FIRED);
  answer(win, frame, 3, { ...DROPPED, reason: "invalid" });
  assert.equal(await ticked, null);
  assert.deepEqual(await probed, REPORT);
  assert.deepEqual(await refused, { error: "invalid" });
});

test("a scheme change is one unstamped command and resolves to null", async () => {
  const { frame, runtime, win } = mounted();
  frame.fire("load");
  const changed = runtime.scheme("dark");
  assert.deepEqual(messages(frame), [
    MOUNT,
    { type: "motion.command", id: 1, op: "scheme", args: { scheme: "dark" }, stamp: null },
  ]);
  answer(win, frame, 1, FIRED);
  assert.equal(await changed, null);
});

test("a message from another source, for an id not pending, or with no plain result is ignored", async () => {
  const { frame, runtime, win } = mounted();
  frame.fire("load");
  let settled = null;
  runtime.command("show", { step: 1 }).then((value) => {
    settled = value;
  });
  const data = { type: "motion.result", id: 1, result: FIRED };
  for (const source of [null, undefined, {}, win]) win.dispatch({ source, data });
  for (const result of [null, [], "fired", 1]) answer(win, frame, 1, result);
  answer(win, frame, 2, FIRED);
  win.dispatch({ source: frame.contentWindow, data: null });
  win.dispatch({ source: frame.contentWindow, data: "motion.result" });
  await flush();
  assert.equal(settled, null);
  answer(win, frame, 1, FIRED);
  await flush();
  assert.deepEqual(settled, REPORT);
  answer(win, frame, 1, DROPPED);
  await flush();
  assert.deepEqual(settled, REPORT);
});

test("a checkpoint from the stage reaches every checkpoint callback", () => {
  const { frame, runtime, win } = mounted();
  const seen = [];
  runtime.onCheckpoint((checkpoint) => seen.push(["first", checkpoint]));
  runtime.onCheckpoint((checkpoint) => seen.push(["second", checkpoint]));
  const checkpoint = { scene_id: "descent", version: 1, step: 2, revision: 4 };
  win.dispatch({ source: {}, data: { type: "motion.checkpoint", checkpoint } });
  win.dispatch({ source: frame.contentWindow, data: { type: "motion.checkpoint", checkpoint } });
  assert.deepEqual(seen, [
    ["first", checkpoint],
    ["second", checkpoint],
  ]);
});

test("dispose removes the frame and its listener and answers every pending command", async () => {
  const { frame, runtime, win } = mounted();
  const posted = runtime.command("show", { step: 1 });
  frame.fire("load");
  const sent = [runtime.cue("play", { step: 1 }, STAMP), runtime.probe()];
  const disposed = runtime.dispose();
  const unloaded = mounted();
  const waiting = [unloaded.runtime.tick(33), unloaded.runtime.scheme("dark")];
  unloaded.runtime.dispose();
  assert.equal(await disposed, undefined);
  assert.equal(frame.removed, true);
  assert.deepEqual(win.listeners, []);
  assert.equal(unloaded.frame.removed, true);
  for (const pending of [posted, ...sent, ...waiting]) {
    assert.deepEqual(await pending, { error: "disposed" });
  }
  unloaded.frame.fire("load");
  assert.deepEqual(unloaded.frame.posted, []);
  answer(win, frame, 1, FIRED);
  assert.deepEqual(await runtime.command("show", { step: 1 }), { error: "disposed" });
});

test("a custom mount puts custom: true in the mount message", () => {
  const { frame } = mounted({ ...OPTIONS, custom: true });
  frame.fire("load");
  assert.deepEqual(messages(frame), [{ ...MOUNT, custom: true }]);
});

test("tables posts the tables op unstamped and resolves to its tables and failures", async () => {
  const { frame, runtime, win } = mounted({ ...OPTIONS, custom: true });
  frame.fire("load");
  const pieces = [{ name: "wave", reads: ["a"], ranges: { a: [0, 2] }, size: [4, 2], code: "x" }];
  const asked = runtime.tables(pieces);
  assert.deepEqual(messages(frame)[1], {
    type: "motion.command",
    id: 1,
    op: "tables",
    args: { pieces },
    stamp: null,
  });
  const result = { tables: {}, failures: { wave: "time" } };
  answer(win, frame, 1, result);
  assert.deepEqual(await asked, result);
});

test("the handle offers board", async () => {
  const { frame, runtime, win } = mounted();
  frame.fire("load");
  const picture = {
    kind: "array",
    cells: ["1", "<b>3</b>"],
    arrows: [{ label: "left", cell: 1 }],
    mark: null,
  };
  const drawn = runtime.board(picture);
  const cleared = runtime.board(null);
  assert.deepEqual(messages(frame).slice(1), [
    {
      type: "motion.command",
      id: 1,
      op: "board",
      args: { picture, settle: false },
      stamp: null,
    },
    {
      type: "motion.command",
      id: 2,
      op: "board",
      args: { picture: null, settle: false },
      stamp: null,
    },
  ]);
  const result = { ok: true, kind: "array", size: 60.72 };
  const refusal = { ok: false, reason: "surface" };
  answer(win, frame, 2, refusal);
  answer(win, frame, 1, result);
  assert.deepEqual(await drawn, result);
  assert.deepEqual(await cleared, refusal);
  const invalid = runtime.board({ ...picture, cells: [] });
  answer(win, frame, 3, { ...DROPPED, reason: "invalid", position: null });
  assert.deepEqual(await invalid, { ...DROPPED, reason: "invalid", position: null });
});

test("a settle lands final", () => {
  const { frame, runtime } = mounted();
  frame.fire("load");
  const picture = { kind: "chain", steps: ["one"], mark: null };
  runtime.board(picture, true);
  runtime.board(picture);
  assert.deepEqual(messages(frame).slice(1), [
    {
      type: "motion.command",
      id: 1,
      op: "board",
      args: { picture, settle: true },
      stamp: null,
    },
    {
      type: "motion.command",
      id: 2,
      op: "board",
      args: { picture, settle: false },
      stamp: null,
    },
  ]);
});

const SCENE_DATA = { format: "motion/1", steps: [{ n: 1 }, { n: 2 }, { n: 3 }, { n: 4 }] };

function pushed(play, version = 1, scene_id = "bfs") {
  return { scene_id, version, data: SCENE_DATA, play };
}

function sent(frame, from) {
  return messages(frame)
    .slice(from)
    .map(({ op, args, stamp }) => [op, args, stamp]);
}

function landed(version, keep, step, scene_id = "bfs") {
  const scene = { scene_id, version, data: SCENE_DATA };
  return ["transition", { scene_id, scene, keep, step }, null];
}

function present(win, frame) {
  win.dispatch({ source: frame.contentWindow, data: { type: "motion.presented" } });
}

function settling(...promises) {
  const settled = promises.map(() => "pending");
  promises.forEach((promise, at) =>
    promise.then((value) => {
      settled[at] = value;
    }),
  );
  return settled;
}

test("scene transitions then plays", async () => {
  const { frame, runtime, win } = mounted();
  frame.fire("load");
  runtime.scene(pushed(1));
  const second = runtime.scene(pushed(2, 2));
  const fourth = runtime.scene(pushed(4, 3));
  assert.deepEqual(sent(frame, 3), [
    landed(2, ["g", "r"], 1),
    ["play", { step: 2 }, null],
    landed(3, ["g", "r"], 1),
    ["show", { step: 3 }, null],
    ["play", { step: 4 }, null],
  ]);
  const settled = settling(second, fourth);
  for (const id of [1, 2, 3, 4, 5, 6]) answer(win, frame, id, FIRED);
  win.dispatch({ source: win, data: { type: "motion.presented" } });
  await flush();
  assert.deepEqual(settled, ["pending", "pending"]);
  present(win, frame);
  await flush();
  assert.deepEqual(settled, [true, "pending"]);
  answer(win, frame, 7, FIRED);
  await flush();
  assert.deepEqual(settled, [true, "pending"]);
  present(win, frame);
  assert.equal(await fourth, true);
});

test("a scene the frame refuses resolves false without waiting for a frame", async () => {
  const { frame, runtime, win } = mounted();
  frame.fire("load");
  const unlanded = runtime.scene(pushed(3));
  const unplayed = runtime.scene(pushed(2, 2));
  answer(win, frame, 1, { ...DROPPED, reason: "invalid" });
  answer(win, frame, 2, FIRED);
  answer(win, frame, 3, FIRED);
  answer(win, frame, 4, FIRED);
  answer(win, frame, 5, DROPPED);
  assert.equal(await unlanded, false);
  assert.equal(await unplayed, false);
  const waiting = runtime.scene(pushed(1, 3));
  answer(win, frame, 6, FIRED);
  answer(win, frame, 7, FIRED);
  const unsent = runtime.dispose().then(() => runtime.scene(pushed(1, 4)));
  assert.equal(await waiting, false);
  assert.equal(await unsent, false);
});

test("a new scene id transitions from step 0", () => {
  const { frame, runtime } = mounted();
  frame.fire("load");
  runtime.scene(pushed(1));
  runtime.scene(pushed(2, 2, "dfs"));
  runtime.scene(pushed(2, 3, "dfs"));
  runtime.board(null);
  runtime.scene(pushed(3, 4, "dfs"));
  assert.deepEqual(sent(frame, 1), [
    landed(1, [], 0),
    ["play", { step: 1 }, null],
    landed(2, [], 0, "dfs"),
    ["play", { step: 2 }, null],
    landed(3, ["g", "r"], 1, "dfs"),
    ["play", { step: 2 }, null],
    ["board", { picture: null, settle: false }, null],
    landed(4, [], 0, "dfs"),
    ["show", { step: 2 }, null],
    ["play", { step: 3 }, null],
  ]);
});

test("scene with no play lands on its last step", async () => {
  const { frame, runtime, win } = mounted();
  frame.fire("load");
  const settled = runtime.scene(pushed(null));
  const bare = { scene_id: "bare", version: 2, data: { format: "motion/1" } };
  runtime.scene({ ...bare, play: null });
  assert.deepEqual(sent(frame, 1), [
    landed(1, [], 0),
    ["show", { step: 4 }, null],
    ["transition", { scene_id: "bare", scene: bare, keep: [], step: 0 }, null],
    ["show", { step: 0 }, null],
  ]);
  answer(win, frame, 1, FIRED);
  answer(win, frame, 2, FIRED);
  present(win, frame);
  assert.equal(await settled, true);
});

test("scene null transitions to nothing", async () => {
  const { frame, runtime, win } = mounted();
  frame.fire("load");
  runtime.scene(pushed(1));
  const cleared = runtime.scene(null);
  runtime.scene(pushed(2, 2));
  assert.deepEqual(sent(frame, 3), [
    ["transition", { scene_id: null, scene: null, keep: [] }, null],
    landed(2, [], 0),
    ["play", { step: 2 }, null],
  ]);
  for (const id of [1, 2, 3]) answer(win, frame, id, FIRED);
  present(win, frame);
  assert.equal(await cleared, true);
});

test("a scene is kept only when the frame answered that its id is showing", async () => {
  const { frame, runtime, win } = mounted();
  frame.fire("load");
  const answered = (from, ...results) => {
    results.forEach((result, at) => answer(win, frame, from + at, result));
  };
  const refused = runtime.scene(pushed(1));
  answered(1, { ...DROPPED, reason: "invalid" }, DROPPED);
  assert.equal(await refused, false);
  runtime.scene(pushed(1, 2));
  assert.deepEqual(sent(frame, 3), [landed(2, [], 0), ["play", { step: 1 }, null]]);
  answered(3, FIRED, FIRED);
  runtime.scene(pushed(2, 3, "dfs"));
  answered(5, { ...DROPPED, reason: "invalid" }, DROPPED);
  runtime.scene(pushed(2, 4));
  assert.deepEqual(sent(frame, 7), [landed(4, ["g", "r"], 1), ["play", { step: 2 }, null]]);
  answered(7, FIRED, FIRED);
  runtime.scene(null);
  answered(9, { ...DROPPED, reason: "owned" });
  runtime.scene(pushed(3, 5));
  assert.deepEqual(sent(frame, 10), [
    landed(5, ["g", "r"], 1),
    ["show", { step: 2 }, null],
    ["play", { step: 3 }, null],
  ]);
  answered(10, FIRED, FIRED, FIRED);
  runtime.board({ kind: "chain", steps: [], mark: null });
  answered(13, { ...DROPPED, reason: "invalid", position: null });
  runtime.scene(pushed(4, 6));
  assert.deepEqual(sent(frame, 14)[0], landed(6, ["g", "r"], 1));
  answered(14, FIRED, FIRED, FIRED);
  runtime.board({ kind: "chain", steps: ["one"], mark: null });
  answered(17, { ok: false, reason: "surface" });
  runtime.scene(pushed(null, 7));
  assert.deepEqual(sent(frame, 18), [landed(7, [], 0), ["show", { step: 4 }, null]]);
  answered(18, FIRED, FIRED);
  runtime.scene(null);
  answered(20, FIRED);
  runtime.scene(pushed(1, 8));
  assert.deepEqual(sent(frame, 21)[0], landed(8, [], 0));
});

test("scenes sent before an answer are taken to fire", () => {
  const { frame, runtime, win } = mounted();
  frame.fire("load");
  runtime.scene(pushed(1));
  runtime.scene(pushed(1, 2, "dfs"));
  answer(win, frame, 1, FIRED);
  answer(win, frame, 2, FIRED);
  runtime.scene(pushed(2, 3, "dfs"));
  assert.deepEqual(sent(frame, 5)[0], landed(3, ["g", "r"], 1, "dfs"));
  answer(win, frame, 3, { ...DROPPED, reason: "invalid" });
  answer(win, frame, 4, DROPPED);
  runtime.scene(pushed(2, 4));
  assert.deepEqual(sent(frame, 7)[0], landed(4, [], 0));
  answer(win, frame, 5, { ...DROPPED, reason: "invalid" });
  answer(win, frame, 6, DROPPED);
  answer(win, frame, 7, { ...DROPPED, reason: "invalid" });
  answer(win, frame, 8, DROPPED);
  runtime.scene(pushed(2, 5));
  assert.deepEqual(sent(frame, 9)[0], landed(5, ["g", "r"], 1));
});

test("host.mjs and its imports touch no browser global at import", () => {
  const names = ["window", "document", "devicePixelRatio", "MathJax", "requestAnimationFrame"];
  const host = new URL("../../client/motion/host.mjs", import.meta.url).href;
  const source = `
    const touched = [];
    for (const name of ${JSON.stringify(names)}) {
      Object.defineProperty(globalThis, name, {
        configurable: true,
        get() {
          touched.push(name);
          return undefined;
        },
      });
    }
    const host = await import(${JSON.stringify(host)});
    console.log(JSON.stringify({ touched, exports: Object.keys(host).sort() }));
  `;
  const output = execFileSync(process.execPath, ["--input-type=module", "-e", source], {
    encoding: "utf8",
  });
  assert.deepEqual(JSON.parse(output), {
    touched: [],
    exports: [
      "STAGE_DOCUMENT",
      "ackFor",
      "checkpointFor",
      "coversPicture",
      "createScenes",
      "cueCommand",
      "landing",
      "mountRuntime",
    ],
  });
});

const DATA = { keep: ["ax"] };
const CUE_STAMP = { epoch: 2, scene_id: "descent", revision: 5 };

function cue(tag) {
  return {
    type: "lesson.cue",
    seq: 1,
    epoch: 2,
    barrier: 3,
    cue_id: 9,
    chunk_id: 14,
    scene_id: "descent",
    revision: 5,
    lead_ms: 120,
    audio_ms: 1800,
    tag,
  };
}

function built(id, version, data = DATA) {
  return { type: "lesson.scene", seq: 1, scene_id: id, version, data, say: ["a", "b", "c"] };
}

test("a step cue becomes a stamped play carrying its chunk's audio length", () => {
  assert.deepEqual(cueCommand(cue({ kind: "step", n: 3 }), createScenes()), {
    op: "play",
    args: { step: 3, timing: { audio_ms: 1800 } },
    stamp: CUE_STAMP,
  });
});

test("a scene cue becomes a transition to the cached scene with its kept objects, landing on step 1", () => {
  const scenes = createScenes();
  scenes.put(built("bfs", 1));
  assert.deepEqual(cueCommand(cue({ kind: "scene", n: 2, scene_id: "bfs" }), scenes), {
    op: "transition",
    args: {
      scene_id: "bfs",
      scene: { scene_id: "bfs", version: 1, data: DATA },
      keep: ["ax"],
      step: 1,
    },
    stamp: CUE_STAMP,
  });
});

test("a scene cue for a scene not yet built becomes a transition to the blank board at step 1", () => {
  assert.deepEqual(cueCommand(cue({ kind: "scene", n: 2, scene_id: "bfs" }), createScenes()), {
    op: "transition",
    args: { scene_id: "bfs", scene: null, keep: [], step: 1 },
    stamp: CUE_STAMP,
  });
});

test("the cache keeps the newest version of each scene and nothing else", () => {
  const scenes = createScenes();
  const first = [2, 1, 2].map((version) => scenes.put(built("bfs", version)));
  assert.deepEqual(first, [true, false, false]);
  assert.equal(scenes.get("bfs").version, 2);
  assert.equal(scenes.put(built("bfs", 3)), true);
  assert.equal(scenes.get("bfs").version, 3);
  assert.equal(scenes.get("water"), null);
  assert.equal(scenes.get("__proto__"), null);
});

test("a newer version of the scene being taught lands as an unstamped load", () => {
  const position = { scene_id: "bfs", version: 0, step: 2, revision: 7 };
  assert.deepEqual(landing(built("bfs", 1), position), {
    op: "load",
    args: { scene: { scene_id: "bfs", version: 1, data: DATA } },
    stamp: null,
  });
  assert.equal(landing(built("bfs", 1), { ...position, version: 1 }), null);
  assert.equal(landing(built("water", 1), position), null);
});

test("an ack carries the cue's identity and the runtime's outcome and position", () => {
  const position = { scene_id: "descent", version: 1, step: 2, revision: 5 };
  const result = { outcome: "failed", reason: "runtime", position, report: REPORT };
  const last = { scene_id: null, version: 0, step: 0, revision: 0 };
  assert.deepEqual(ackFor(cue({ kind: "step", n: 2 }), result, last), {
    type: "lesson.ack",
    epoch: 2,
    barrier: 3,
    cue_id: 9,
    outcome: "failed",
    reason: "runtime",
    scene_id: "descent",
    step: 2,
    revision: 5,
  });
});

test("an ack for a refused command without a position uses the last known one", () => {
  const result = { outcome: "dropped", reason: "invalid", position: null, report: null };
  const last = { scene_id: "descent", version: 1, step: 1, revision: 5 };
  assert.deepEqual(ackFor(cue({ kind: "step", n: 2 }), result, last), {
    type: "lesson.ack",
    epoch: 2,
    barrier: 3,
    cue_id: 9,
    outcome: "dropped",
    reason: "invalid",
    scene_id: "descent",
    step: 1,
    revision: 5,
  });
});

test("a checkpoint from the frame becomes the lesson checkpoint the session reads", () => {
  const checkpoint = {
    scene_id: "bfs",
    version: 1,
    step: 2,
    revision: 7,
    dials: { k: 2 },
    live: {},
    handed: null,
    owner_rev: 0,
  };
  assert.deepEqual(checkpointFor(2, checkpoint), {
    type: "lesson.checkpoint",
    epoch: 2,
    scene_id: "bfs",
    version: 1,
    step: 2,
    revision: 7,
  });
});

test("only an open prediction covers the picture", () => {
  assert.equal(coversPicture("Your prediction", "Will she?"), true);
  assert.equal(coversPicture("Question", "Why?"), false);
  assert.equal(coversPicture("Question 2", "Why?"), false);
  assert.equal(coversPicture("Your prediction", null), false);
});
