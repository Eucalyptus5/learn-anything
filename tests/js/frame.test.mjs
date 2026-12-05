import { test } from "node:test";
import assert from "node:assert/strict";

import { readFileSync } from "node:fs";

import { RUNTIME_FAILED, start } from "../../client/motion/frame.mjs";

const OPEN = JSON.parse(
  readFileSync(new URL("./fixtures/direct_states.json", import.meta.url), "utf8"),
).find((state) => state.name === "open").picture;

const STAMP = { epoch: 1, scene_id: null, revision: 0 };
const RESULT = { outcome: "fired", reason: null, position: { scene_id: null, version: 0, step: 1, revision: 1 }, report: null };
const INVALID = { outcome: "dropped", reason: "invalid", position: null, report: null };
const MOUNT = { type: "motion.mount", clock: "manual", theme: { roles: ["primary"] }, scheme: "light" };
const SET_CHECKPOINT = { scene_id: null, version: 0, step: 1, revision: 2 };
const CUSTOM_THEME = { roles: ["primary"], custom: { max_code_chars: 40 } };
const CUSTOM_MOUNT = { ...MOUNT, theme: CUSTOM_THEME, custom: true };
const PIECE = {
  name: "wave",
  reads: ["t", "a"],
  ranges: { t: [0, 1], a: [0, 2] },
  size: [4, 2],
  code: "(d) => []",
};
const BUILT = {
  tables: { wave: { dials: ["a"], grid: [[0, 1]], frames: [[], []] } },
  failures: {},
};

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

function fakeRuntime(tables) {
  const calls = [];
  const callbacks = [];
  const emit = (checkpoint) => {
    for (const callback of callbacks) callback(checkpoint);
  };
  return {
    calls,
    command(op, args, stamp) {
      calls.push([op, args, stamp]);
      if (op === "tables") return tables();
      if (op === "set") emit(SET_CHECKPOINT);
      return RESULT;
    },
    onCheckpoint(callback) {
      callbacks.push(callback);
    },
    settle: emit,
  };
}

function started({ mount = MOUNT, tables = () => Promise.resolve(BUILT) } = {}) {
  const win = fakeWindow();
  const runtime = fakeRuntime(tables);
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

function flush() {
  return new Promise((resolve) => setImmediate(resolve));
}

function deferred() {
  let settle;
  const promise = new Promise((resolve, reject) => {
    settle = { resolve, reject };
  });
  return { promise, ...settle };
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

test("a command whose runtime throws is answered and checkpoints flow again", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const win = fakeWindow();
  const runtime = fakeRuntime();
  const failure = new Error("broken");
  const answered = runtime.command;
  let first = true;
  runtime.command = (op, args, stamp) => {
    if (!first) return answered(op, args, stamp);
    first = false;
    runtime.settle(SET_CHECKPOINT);
    throw failure;
  };
  start(win, () => runtime);
  from(win, MOUNT);
  from(win, command("sync", {}, STAMP, 1));
  const later = { ...SET_CHECKPOINT, revision: 3 };
  runtime.settle(later);
  assert.deepEqual(
    win.posted.map(({ message }) => message),
    [
      { type: "motion.result", id: 1, result: RUNTIME_FAILED },
      { type: "motion.checkpoint", checkpoint: SET_CHECKPOINT },
      { type: "motion.checkpoint", checkpoint: later },
    ],
  );
  assert.throws(() => t.mock.timers.tick(0), (error) => error === failure);
  from(win, command("sync", {}, STAMP, 2));
  assert.deepEqual(win.posted.at(-1).message, { type: "motion.result", id: 2, result: RESULT });
});

test("a settled checkpoint is posted to the parent and nowhere else", () => {
  const { win, runtime } = started();
  const checkpoint = { scene_id: "descent", version: 1, step: 2, revision: 4 };
  runtime.settle(checkpoint);
  assert.deepEqual(win.posted, [
    { message: { type: "motion.checkpoint", checkpoint }, origin: "*" },
  ]);
});

test("the mount accepts an optional custom: true and passes it to build", () => {
  const { built } = started({ mount: CUSTOM_MOUNT });
  assert.deepEqual(built, [
    { clock: "manual", theme: CUSTOM_THEME, scheme: "light", custom: true },
  ]);
  const malformed = [
    { ...CUSTOM_MOUNT, custom: false },
    { ...CUSTOM_MOUNT, custom: "true" },
    { ...CUSTOM_MOUNT, custom: 1 },
    { ...CUSTOM_MOUNT, theme: MOUNT.theme },
    { ...CUSTOM_MOUNT, theme: { ...CUSTOM_THEME, custom: { max_code_chars: 0 } } },
  ];
  for (const mount of malformed) {
    assert.deepEqual(started({ mount }).built, [], JSON.stringify(mount));
  }
});

test("tables is invalid unless the frame was mounted with custom: true", async () => {
  const { win, runtime } = started();
  from(win, command("tables", { pieces: [PIECE] }, null));
  await flush();
  assert.deepEqual(runtime.calls, []);
  assert.deepEqual(win.posted, [
    { message: { type: "motion.result", id: 7, result: INVALID }, origin: "*" },
  ]);
});

test("tables on a custom mount runs with valid pieces and refuses malformed ones", async () => {
  const valid = [[], [PIECE], [{ ...PIECE, reads: ["a"], ranges: { a: [-1, 1] } }]];
  for (const pieces of valid) {
    const { win, runtime } = started({ mount: CUSTOM_MOUNT });
    from(win, command("tables", { pieces }, null));
    await flush();
    assert.deepEqual(runtime.calls, [["tables", { pieces }, null]], JSON.stringify(pieces));
    assert.deepEqual(win.posted, [
      { message: { type: "motion.result", id: 7, result: BUILT }, origin: "*" },
    ]);
  }
  const without = (key) => Object.fromEntries(Object.entries(PIECE).filter(([k]) => k !== key));
  const malformed = [
    command("tables", { pieces: [PIECE] }),
    command("tables", { pieces: [PIECE], extra: 1 }, null),
    command("tables", {}, null),
    command("tables", { pieces: PIECE }, null),
    command("tables", { pieces: [PIECE, { ...PIECE, name: "wave2" }] }, null),
    ...[
      { ...PIECE, extra: 1 },
      without("code"),
      without("ranges"),
      null,
      [],
      { ...PIECE, name: "no spaces" },
      { ...PIECE, name: 7 },
      { ...PIECE, reads: [] },
      { ...PIECE, reads: ["t", "a", "b"], ranges: { t: [0, 1], a: [0, 2], b: [0, 1] } },
      { ...PIECE, reads: ["t", 3] },
      { ...PIECE, reads: "t" },
      { ...PIECE, reads: ["t", "t"], ranges: { t: [0, 1] } },
      { ...PIECE, ranges: { t: [0, 1] } },
      { ...PIECE, ranges: { t: [0, 1], a: [0, 2], b: [0, 1] } },
      { ...PIECE, ranges: { t: [1, 1], a: [0, 2] } },
      { ...PIECE, ranges: { t: [2, 1], a: [0, 2] } },
      { ...PIECE, ranges: { t: [0, Infinity], a: [0, 2] } },
      { ...PIECE, ranges: { t: [0, NaN], a: [0, 2] } },
      { ...PIECE, ranges: { t: [0, 1, 2], a: [0, 2] } },
      { ...PIECE, ranges: { t: ["0", 1], a: [0, 2] } },
      { ...PIECE, size: [4] },
      { ...PIECE, size: [4, 0] },
      { ...PIECE, size: [-4, 2] },
      { ...PIECE, size: [4, Infinity] },
      { ...PIECE, size: [4, 2, 1] },
      { ...PIECE, code: "" },
      { ...PIECE, code: "x".repeat(41) },
      { ...PIECE, code: 7 },
    ].map((piece) => command("tables", { pieces: [piece] }, null)),
  ];
  for (const message of malformed) {
    const { win, runtime } = started({ mount: CUSTOM_MOUNT });
    from(win, message);
    await flush();
    assert.deepEqual(runtime.calls, [], JSON.stringify(message));
    assert.deepEqual(
      win.posted,
      [{ message: { type: "motion.result", id: 7, result: INVALID }, origin: "*" }],
      JSON.stringify(message),
    );
  }
  const longest = { ...PIECE, code: "x".repeat(40) };
  const { win, runtime } = started({ mount: CUSTOM_MOUNT });
  from(win, command("tables", { pieces: [longest] }, null));
  assert.deepEqual(runtime.calls, [["tables", { pieces: [longest] }, null]]);
  await flush();
  assert.equal(win.posted.length, 1);
});

test("tables is answered once after its promise settles; other ops answer at once", async () => {
  const pending = deferred();
  const { win, runtime } = started({ mount: CUSTOM_MOUNT, tables: () => pending.promise });
  from(win, command("tables", { pieces: [PIECE] }, null, 3));
  from(win, command("set", { dial: "lr", value: 0.5 }, STAMP, 4));
  assert.deepEqual(
    win.posted.map(({ message }) => [message.type, message.id ?? null]),
    [
      ["motion.result", 4],
      ["motion.checkpoint", null],
    ],
  );
  await flush();
  assert.equal(win.posted.length, 2);
  pending.resolve(BUILT);
  await flush();
  pending.resolve({ tables: {}, failures: {} });
  await flush();
  assert.deepEqual(win.posted.slice(2), [
    { message: { type: "motion.result", id: 3, result: BUILT }, origin: "*" },
  ]);
  assert.deepEqual(
    runtime.calls.map(([op]) => op),
    ["tables", "set"],
  );
});

test("a rejected tables is answered with a crash for each piece", async () => {
  const pending = deferred();
  const { win } = started({ mount: CUSTOM_MOUNT, tables: () => pending.promise });
  from(win, command("tables", { pieces: [PIECE] }, null));
  pending.reject(new Error("the worker would not start"));
  await flush();
  assert.deepEqual(win.posted, [
    {
      message: {
        type: "motion.result",
        id: 7,
        result: { tables: {}, failures: { wave: "crash" } },
      },
      origin: "*",
    },
  ]);
});

test("the frame takes a checked board", () => {
  const drawn = { ok: true, kind: "array", size: 60.72 };
  for (const picture of [OPEN, null]) {
    const { win, runtime } = started();
    runtime.command = (op, args, stamp) => {
      runtime.calls.push([op, args, stamp]);
      return drawn;
    };
    from(win, command("board", { picture }, null));
    assert.deepEqual(runtime.calls, [["board", { picture }, null]]);
    assert.deepEqual(win.posted, [
      { message: { type: "motion.result", id: 7, result: drawn }, origin: "*" },
    ]);
  }
  const cells = Array.from({ length: 17 }, (_, i) => String(i));
  const holed = structuredClone([, "3"]);
  const malformed = {
    "17 cells": command("board", { picture: { ...OPEN, cells } }, null),
    "a stamp": command("board", { picture: OPEN }),
    "an extra arg": command("board", { picture: OPEN, size: 44 }, null),
    "no picture": command("board", {}, null),
    "a picture with an extra key": command("board", { picture: { ...OPEN, d: "M0 0" } }, null),
    "a cell list with a hole": command("board", { picture: { ...OPEN, cells: holed } }, null),
    "a cell past plain characters": command(
      "board",
      { picture: { ...OPEN, cells: ["caf\u00e9"] } },
      null,
    ),
    "args in a list": command("board", [OPEN], null),
  };
  for (const [name, message] of Object.entries(malformed)) {
    const { win, runtime } = started();
    from(win, message);
    assert.deepEqual(runtime.calls, [], name);
    assert.deepEqual(
      win.posted,
      [{ message: { type: "motion.result", id: 7, result: INVALID }, origin: "*" }],
      name,
    );
  }
});
