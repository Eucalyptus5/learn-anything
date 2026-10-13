import { test } from "node:test";
import assert from "node:assert/strict";

import { start } from "../../client/motion/frame.mjs";

const STAMP = { epoch: 1, scene_id: null, revision: 0 };
const RESULT = { outcome: "fired", reason: null, position: { scene_id: null, version: 0, step: 1, revision: 1 }, report: null };
const INVALID = { outcome: "dropped", reason: "invalid", position: null, report: null };
const MOUNT = { type: "motion.mount", clock: "manual", theme: { roles: ["primary"] }, scheme: "light" };
const SET_CHECKPOINT = { scene_id: null, version: 0, step: 1, revision: 2 };

function fakeWindow() {
  const listeners = [];
  const posted = [];
  return {
    listeners,
    posted,
    parent: {
      postMessage(message, origin) {
        posted.push({ message, origin });
      },
    },
    addEventListener(type, callback) {
      listeners.push([type, callback]);
    },
    dispatch(event) {
      for (const [, callback] of listeners) callback(event);
    },
  };
}

function fakeRuntime() {
  const calls = [];
  const callbacks = [];
  const emit = (checkpoint) => {
    for (const callback of callbacks) callback(checkpoint);
  };
  return {
    calls,
    command(op, args, stamp) {
      calls.push([op, args, stamp]);
      if (op === "set") emit(SET_CHECKPOINT);
      return RESULT;
    },
    onCheckpoint(callback) {
      callbacks.push(callback);
    },
    settle: emit,
  };
}

function started({ mount = MOUNT } = {}) {
  const win = fakeWindow();
  const runtime = fakeRuntime();
  const built = [];
  start(win, (options) => {
    built.push(options);
    return runtime;
  });
  if (mount !== null) win.dispatch({ source: win.parent, data: mount });
  return { win, runtime, built };
}

function command(op, args, stamp = STAMP, id = 7) {
  return { type: "motion.command", id, op, args, stamp };
}

function from(win, data) {
  win.dispatch({ source: win.parent, data });
}

test("the frame registers exactly one message listener", () => {
  const { win } = started();
  assert.deepEqual(
    win.listeners.map(([type]) => type),
    ["message"],
  );
});

test("the mount builds the runtime once with its clock, theme and scheme and posts nothing", () => {
  const { win, built } = started();
  from(win, { ...MOUNT, clock: "live" });
  assert.deepEqual(built, [{ clock: "manual", theme: MOUNT.theme, scheme: "light" }]);
  assert.deepEqual(win.posted, []);
});

test("a malformed mount builds nothing, and a command before the mount is invalid", () => {
  const malformed = [
    { ...MOUNT, clock: "fast" },
    { ...MOUNT, theme: null },
    { ...MOUNT, scheme: "blue" },
    { ...MOUNT, extra: 1 },
  ];
  for (const mount of malformed) {
    const { win, built } = started({ mount });
    from(win, command("show", { step: 1 }));
    assert.deepEqual(built, [], JSON.stringify(mount));
    assert.deepEqual(win.posted, [
      { message: { type: "motion.result", id: 7, result: INVALID }, origin: "*" },
    ]);
  }
});

test("a valid command from the parent runs once and is answered under its id", () => {
  const { win, runtime } = started();
  const args = { step: 1, timing: { audio_ms: 1800 } };
  from(win, command("play", args));
  assert.deepEqual(runtime.calls, [["play", args, STAMP]]);
  assert.deepEqual(win.posted, [
    { message: { type: "motion.result", id: 7, result: RESULT }, origin: "*" },
  ]);
});

test("a scene cue's transition, landing on step 1, is accepted", () => {
  const { win, runtime } = started();
  const args = { scene_id: "bfs", scene: null, keep: [], step: 1 };
  from(win, command("transition", args));
  assert.deepEqual(runtime.calls, [["transition", args, STAMP]]);
  assert.deepEqual(win.posted[0].message.result, RESULT);
});

test("an unstamped command is accepted, as a landing and the look check send them", () => {
  const { win, runtime } = started();
  const scene = { scene_id: "look", version: 1, data: { board: "full", objects: [] } };
  const sent = [
    ["load", { scene }],
    ["sync", {}],
    ["tick", { ms: 33 }],
    ["scheme", { scheme: "dark" }],
  ];
  sent.forEach(([op, args], i) => from(win, command(op, args, null, i + 1)));
  assert.deepEqual(
    runtime.calls,
    sent.map(([op, args]) => [op, args, null]),
  );
  assert.deepEqual(
    win.posted.map(({ message }) => [message.id, message.result.outcome]),
    [
      [1, "fired"],
      [2, "fired"],
      [3, "fired"],
      [4, "fired"],
    ],
  );
});

test("a message from any source but the parent is ignored", () => {
  const { win, runtime } = started({ mount: null });
  for (const source of [null, undefined, {}, win]) {
    win.dispatch({ source, data: MOUNT });
    win.dispatch({ source, data: command("show", { step: 1 }) });
  }
  from(win, MOUNT);
  for (const source of [null, undefined, {}, win]) {
    win.dispatch({ source, data: command("show", { step: 1 }) });
  }
  assert.deepEqual(runtime.calls, []);
  assert.deepEqual(win.posted, []);
});

test("a malformed command with a usable id is answered invalid and never runs", () => {
  const scene = { scene_id: "look", version: 1, data: {} };
  const malformed = [
    { ...command("show", { step: 1 }), extra: 1 },
    command("eval", {}),
    command("__proto__", {}),
    command("show", { step: 1.5 }),
    command("show", { step: "1" }),
    command("show", { step: 1, extra: 1 }),
    command("play", { step: 0 }),
    command("play", { step: 1, timing: { audio_ms: -5 } }),
    command("play", { step: 1, timing: { audio_ms: 900, lead_ms: 400 } }),
    command("set", { dial: "lr", value: Infinity }),
    command("set", { dial: "lr", value: [0, NaN] }),
    command("set", { dial: "lr", value: "0.5" }),
    command("set", { dial: "d".repeat(40), value: 0.5 }),
    command("set", { dial: "no spaces", value: 0.5 }),
    command("draw", { additions: [] }),
    command("clear", { id: 3 }),
    command("transition", { scene_id: "Bad Id", scene: null, keep: [] }),
    command("transition", { scene_id: "bfs", scene: [], keep: [] }),
    command("transition", { scene_id: "bfs", scene: null, keep: [], step: 2 }),
    command("load", { scene: null }),
    command("attach", { epoch: 0 }),
    command("sync", { extra: 1 }),
    command("tick", { ms: -1 }),
    command("tick", { ms: 5000 }),
    command("probe", { extra: 1 }),
    command("scheme", { scheme: "blue" }, null),
    command("scheme", { scheme: "dark", extra: 1 }, null),
    command("scheme", { scheme: "dark" }),
    command("show", { step: 1 }, { ...STAMP, epoch: 0 }),
    command("show", { step: 1 }, { epoch: 1, scene_id: null }),
    command("load", { scene: { ...scene, extra: 1 } }),
  ];
  for (const message of malformed) {
    const { win, runtime } = started();
    from(win, message);
    assert.deepEqual(runtime.calls, [], JSON.stringify(message));
    assert.deepEqual(
      win.posted,
      [{ message: { type: "motion.result", id: 7, result: INVALID }, origin: "*" }],
      JSON.stringify(message),
    );
  }
});

test("a message without a usable id or type is ignored without a reply", () => {
  const { win, runtime } = started();
  const unusable = [
    null,
    "play",
    7,
    [],
    command("show", { step: 1 }, STAMP, 0),
    command("show", { step: 1 }, STAMP, 1.5),
    { ...command("show", { step: 1 }), type: "scene.ready" },
  ];
  for (const data of unusable) from(win, data);
  assert.deepEqual(runtime.calls, []);
  assert.deepEqual(win.posted, []);
});

test("a checkpoint the runtime emits during a command is posted after that command's result", () => {
  const { win } = started();
  from(win, command("set", { dial: "lr", value: 0.5 }));
  assert.deepEqual(
    win.posted.map(({ message }) => message.type),
    ["motion.result", "motion.checkpoint"],
  );
  assert.deepEqual(win.posted[1], {
    message: { type: "motion.checkpoint", checkpoint: SET_CHECKPOINT },
    origin: "*",
  });
});

test("a settled checkpoint is posted to the parent and nowhere else", () => {
  const { win, runtime } = started();
  const checkpoint = { scene_id: "descent", version: 1, step: 2, revision: 4 };
  runtime.settle(checkpoint);
  assert.deepEqual(win.posted, [
    { message: { type: "motion.checkpoint", checkpoint }, origin: "*" },
  ]);
});
