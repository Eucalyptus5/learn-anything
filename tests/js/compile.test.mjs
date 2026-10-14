import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { compileScene } from "../../client/motion/compile.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface, standInBlocks } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const DIALS = read("./fixtures/scenes/dials.json");
const QUEUE = read("./fixtures/scenes/queue.json");
const STAGES = read("./fixtures/scenes/stages.json");
const VISIT = read("./fixtures/scenes/visit.json");

function compiled(fixture, scene_id) {
  const result = compileScene({ scene_id, version: 1, data: fixture.scene }, THEME);
  assert.equal(result.ok, true, JSON.stringify(result));
  return result;
}

function runtime() {
  return createRuntime({
    surface: recordingSurface(),
    clock: manualClock(),
    typeset: fixedTypeset(),
    theme: THEME,
    blocks: standInBlocks(),
  });
}

test("a scene compiles to the book's shape", () => {
  const { compiled: scene, objects } = compiled(DIALS, "dials");
  assert.equal(scene.scene_id, "dials");
  assert.equal(scene.version, 1);
  assert.deepEqual(
    Object.keys(scene.dials),
    DIALS.scene.dials.map((dial) => dial.name),
  );
  assert.deepEqual(scene.dials.h, { value: 2, low: 0, high: 4, live: false });
  assert.deepEqual(scene.dials.lr, { value: 0.1, low: 0, high: 1, live: true });
  assert.deepEqual(scene.dials.p, { value: [0, 0], low: 0, high: 2, live: false });
  assert.deepEqual(scene.dials["ax.drawn"], { value: 0, low: 0, high: 1, live: false });
  assert.equal(scene.steps.length, 3);
  assert.deepEqual(scene.steps[0], [
    { dial: "ax.drawn", to: 1, duration_ms: 900, delay_ms: 0, easing: "enter", steps: 1 },
    {
      dial: "f.drawn",
      to: 1,
      duration_ms: 900,
      delay_ms: THEME.durations.stagger * 900,
      easing: "enter",
      steps: 1,
    },
    { dial: "lr", to: 0.4, duration_ms: 1200, delay_ms: 0, easing: "standard", steps: 1 },
  ]);
  assert.deepEqual(scene.steps[1], [
    { dial: "h", to: 1, duration_ms: 1200, delay_ms: 0, easing: "standard", steps: 1 },
  ]);
  assert.deepEqual(Object.keys(objects), ["ax", "f"]);
  assert.equal(objects.f.kind, "plot");
  DIALS.expected.snapshots.forEach((expected, n) => {
    for (const [name, value] of Object.entries(expected)) {
      assert.deepEqual(DIALS.scene.snapshots[n][name], value, `${name} at ${n}`);
    }
  });
});

test("a list dial becomes a moment index over its trace", () => {
  const { compiled: scene, traces } = compiled(QUEUE, "queue");
  assert.deepEqual(scene.dials["q.items"], { value: 0, low: 0, high: 4, live: false });
  const indexes = scene.steps.map((moves) =>
    moves.filter((move) => move.dial === "q.items").map((move) => move.to),
  );
  assert.deepEqual(indexes, [[1], [2], [3], [4]]);
  assert.deepEqual(traces["q.items"], [["a"], ["a", "b"], ["b"], [], ["a"]]);
  assert.deepEqual(traces["q.items"], QUEUE.expected.trace);

  const page = runtime();
  page.load({ scene_id: "queue", version: 1, data: QUEUE.scene });
  QUEUE.scene.snapshots.forEach((snapshot, n) => {
    assert.deepEqual(page.show(n).report.dials, snapshot, `snapshot ${n}`);
  });
});

test("an unknown easing or board refuses the scene", () => {
  const bounce = structuredClone(DIALS.scene);
  bounce.steps[0].stages[0].find((plan) => plan.verb === "turn").ease = "bounce";
  const triple = structuredClone(DIALS.scene);
  triple.board = "triple";
  for (const [data, name] of [
    [bounce, "bounce"],
    [triple, "triple"],
  ]) {
    const result = compileScene({ scene_id: "dials", version: 1, data }, THEME);
    assert.equal(result.ok, false);
    assert.ok(result.detail.includes(name), result.detail);
    const loaded = runtime().load({ scene_id: "dials", version: 1, data });
    assert.equal(loaded.outcome, "dropped");
    assert.equal(loaded.reason, "invalid");
    assert.equal(loaded.report, null);
  }
});

test("a later stage starts when the stage before it ends", () => {
  const { compiled: scene } = compiled(STAGES, "stages");
  const [[draw], [turn]] = STAGES.scene.steps[0].stages;
  const moves = scene.steps[0];
  const drawn = moves.filter((move) => draw.moves.some((m) => m.dial === move.dial));
  const turned = moves.filter((move) => turn.moves.some((m) => m.dial === move.dial));
  assert.equal(drawn.length, 1);
  assert.equal(turned.length, 1);
  for (const move of drawn) assert.equal(move.delay_ms, 0);
  assert.equal(turned[0].delay_ms, drawn[0].duration_ms);
  assert.equal(turned[0].delay_ms, STAGES.expected.delay_ms);
  assert.equal(turned[0].duration_ms, turn.duration_s * 1000);
});

test("a list dial gains a moment per stage, so a visit joined by then lands before the next", () => {
  const { compiled: scene, traces } = compiled(VISIT, "visit");
  assert.deepEqual(traces["g.visited"], VISIT.expected.trace);
  const [[shop], [park]] = VISIT.scene.steps[2].stages;
  const moves = scene.steps[2].filter((move) => move.dial === "g.visited");
  assert.deepEqual(
    moves.map(({ to, delay_ms }) => ({ to, delay_ms })),
    [
      { to: 2, delay_ms: 0 },
      { to: 3, delay_ms: shop.duration_s * 1000 },
    ],
  );
  assert.equal(moves[1].duration_ms, park.duration_s * 1000);
});
