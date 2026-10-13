import { test } from "node:test";
import assert from "node:assert/strict";

import { admitTable, buildTable, wrap } from "../../client/motion/custom.mjs";
import { sample } from "../../client/motion/table.mjs";

const THEME = {
  roles: ["primary", "accent", "muted", "highlight", "warning"],
  custom: { max_points: 8, call_ms: 50, grid: 3, max_numbers: 1000 },
};

const PIECE = {
  name: "wave",
  reads: ["a"],
  ranges: { a: [0, 2] },
  size: [4, 2],
  code: "(d) => [{ kind: 'stroke', role: 'primary', points: [[0, 0], [4, d.a]] }]",
};

function stroke(a) {
  return { kind: "stroke", role: "primary", points: [[0, 0], [4, a]] };
}

function fakeSpawn(respond, { ready = true, extra = null } = {}) {
  const workers = [];
  function spawn(text) {
    const index = workers.length;
    const worker = {
      text,
      calls: [],
      terminated: false,
      onmessage: null,
      onerror: null,
      postMessage(message) {
        worker.calls.push(message);
        queueMicrotask(() => {
          const answer = respond(message.dials, index);
          if (answer === "silent") return;
          if (answer === "crash") {
            worker.onerror({ message: "boom" });
            return;
          }
          worker.onmessage({ data: { id: message.id, frames: answer } });
          if (extra !== null) worker.onmessage({ data: extra });
        });
      },
      terminate() {
        worker.terminated = true;
      },
    };
    workers.push(worker);
    if (ready) queueMicrotask(() => worker.onmessage({ data: { ready: true } }));
    return worker;
  }
  return { spawn, workers };
}

function flush() {
  return new Promise((resolve) => setImmediate(resolve));
}

function build(t, respond, { theme = THEME, ...options } = {}) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const fake = fakeSpawn(respond, options);
  const result = buildTable(PIECE, { spawn: fake.spawn, theme, order: "forward" });
  return { fake, result };
}

test("a valid piece builds a table over its grid, twice, in fresh workers and opposite orders", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { spawn, workers } = fakeSpawn((d) => [stroke(d.a)]);

  const result = await admitTable(PIECE, { spawn, theme: THEME });

  assert.equal(result.ok, true);
  assert.deepEqual(result.table.dials, ["a"]);
  assert.deepEqual(result.table.grid, [[0, 1, 2]]);
  assert.deepEqual(result.table.frames, [[stroke(0)], [stroke(1)], [stroke(2)]]);
  assert.equal(workers.length, 2);
  assert.deepEqual(
    workers.map((worker) => worker.calls.map((call) => call.dials.a)),
    [
      [0, 1, 2],
      [2, 1, 0],
    ],
  );
  assert.ok(workers.every((worker) => worker.terminated));
  assert.ok(workers.every((worker) => worker.text === wrap(PIECE.code)));
});

test("output that breaks a rule fails the piece with that rule's reason", async (t) => {
  const cases = [
    [() => "not a list", "malformed"],
    [() => [{ ...stroke(0), kind: "blob" }], "malformed"],
    [() => [{ ...stroke(0), role: "#ff0000" }], "malformed"],
    [() => [{ ...stroke(0), kind: "surface" }], "malformed"],
    [() => [{ ...stroke(0), kind: "glyph" }], "glyph"],
    [() => [stroke(Number.NaN)], "nonfinite"],
    [() => [{ ...stroke(0), points: Array.from({ length: 9 }, () => [1, 1]) }], "points"],
    [() => [{ ...stroke(0), points: [[5, 1]] }], "bounds"],
    [(d) => (d.a > 1 ? [stroke(d.a), stroke(0)] : [stroke(d.a)]), "shape"],
  ];
  for (const [respond, reason] of cases) {
    await t.test(reason, async (t) => {
      const { fake, result } = build(t, respond);
      assert.deepEqual(await result, { ok: false, reason });
      assert.ok(fake.workers.every((worker) => worker.terminated));
    });
  }
});

test("a message that is not the reply to the pending call fails the piece as malformed", async (t) => {
  const extras = [{ id: 1, frames: [stroke(0)] }, { id: 99, frames: [stroke(0)] }, { ready: true }];
  for (const extra of [...extras, "hello"]) {
    await t.test(JSON.stringify(extra), async (t) => {
      const { fake, result } = build(t, (d) => [stroke(d.a)], { extra });
      assert.deepEqual(await result, { ok: false, reason: "malformed" });
      assert.ok(fake.workers.every((worker) => worker.terminated));
    });
  }
});

test("a call with no reply inside the time limit fails the piece and ends the worker", async (t) => {
  let settled = false;
  const { fake, result } = build(t, () => "silent");
  result.then(() => (settled = true));
  await flush();
  assert.equal(fake.workers[0].calls.length, 1);
  t.mock.timers.tick(THEME.custom.call_ms - 1);
  await flush();
  assert.equal(settled, false);
  t.mock.timers.tick(1);

  assert.deepEqual(await result, { ok: false, reason: "time" });
  assert.equal(fake.workers[0].terminated, true);
});

test("a worker's start-up never counts against a call, and one that never starts is a crash", async (t) => {
  let settled = false;
  const { fake, result } = build(t, (d) => [stroke(d.a)], { ready: false });
  result.then(() => (settled = true));
  await flush();
  t.mock.timers.tick(4 * THEME.custom.call_ms - 1);
  await flush();
  assert.deepEqual(fake.workers[0].calls, []);
  assert.equal(settled, false);
  t.mock.timers.tick(1);

  assert.deepEqual(await result, { ok: false, reason: "crash" });
  assert.equal(fake.workers[0].terminated, true);
});

test("a worker that errors fails the piece as a crash", async (t) => {
  const { fake, result } = build(t, (d) => (d.a === 1 ? "crash" : [stroke(d.a)]));

  assert.deepEqual(await result, { ok: false, reason: "crash" });
  assert.equal(fake.workers[0].terminated, true);
});

test("two builds that disagree fail the piece as nondeterministic", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { spawn, workers } = fakeSpawn((d, index) => [stroke(index === 0 ? d.a : 2 - d.a)]);

  const result = await admitTable(PIECE, { spawn, theme: THEME });

  assert.deepEqual(result, { ok: false, reason: "nondeterministic" });
  assert.equal(workers.length, 2);
  assert.ok(workers.every((worker) => worker.terminated));
});

test("a table over the size cap fails the piece", async (t) => {
  const theme = { ...THEME, custom: { ...THEME.custom, max_numbers: 5 } };
  const { fake, result } = build(t, (d) => [stroke(d.a)], { theme });

  assert.deepEqual(await result, { ok: false, reason: "size" });
  assert.equal(fake.workers[0].terminated, true);
});

test("the worker's script posts ready before the piece exists and shadows every network name", () => {
  const code = "(d) => []";
  const text = wrap(code);
  const before = text.slice(0, text.indexOf(code));

  assert.ok(text.includes(code));
  assert.match(before, /ready: true/);
  const names = ["fetch", "XMLHttpRequest", "WebSocket", "EventSource"];
  for (const name of [...names, "importScripts", "indexedDB", "caches"]) {
    assert.match(before, new RegExp(`\\b${name}\\b`), name);
  }
});

test("the page draws from the table between grid points and never past its ends", () => {
  const table = { dials: ["a"], grid: [[0, 1, 2]], frames: [[stroke(0)], [stroke(1)], [stroke(2)]] };

  const between = sample(table, { a: 0.5 });
  const past = sample(table, { a: 7 });

  assert.equal(between.length, 1);
  assert.deepEqual(between[0], stroke(0.5));
  assert.deepEqual(past[0].points, [
    [0, 0],
    [4, 2],
  ]);
});
