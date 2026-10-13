import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";

import { mountRuntime } from "../../client/motion/host.mjs";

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
    exports: ["STAGE_DOCUMENT", "mountRuntime"],
  });
});
