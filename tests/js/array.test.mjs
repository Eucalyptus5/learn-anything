import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import { manualClock, recordingSurface } from "./doubles.mjs";
import { classic, mathjax } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const ARRAY = read("./fixtures/scenes/array.json");
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const TYPESET = createTypeset(await mathjax());
const FRAME = 1000 / 30;
const SETTLE = 6000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = ARRAY.scene.steps.length;
const { cells } = ARRAY.expected;

function mount() {
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock,
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE, d3: D3 },
  });
  const loaded = runtime.load({ scene_id: "array", version: 1, data: ARRAY.scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  return { clock, runtime };
}

function settled(runtime, clock, n) {
  const fired = runtime.play(n);
  assert.equal(fired.outcome, "fired", JSON.stringify(fired));
  let report = fired.report;
  for (let frames = 0; !report.settled; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    clock.advance(FRAME);
    report = runtime.probe();
  }
  return report;
}

function within(actual, expected, path) {
  if (typeof expected === "number" && typeof actual === "number") {
    assert.ok(Math.abs(actual - expected) <= TOLERANCE, `${path}: ${actual} is not ${expected}`);
    return;
  }
  if (expected === null || typeof expected !== "object") {
    assert.equal(actual, expected, path);
    return;
  }
  assert.equal(Array.isArray(actual), Array.isArray(expected), path);
  assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort(), path);
  for (const key of Object.keys(expected)) within(actual[key], expected[key], `${path}.${key}`);
}

test("show of each array step equals playing up to it", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const shown = mount();
    const played = mount();
    let end = null;
    for (let k = 1; k <= n; k += 1) end = settled(played.runtime, played.clock, k);
    const result = shown.runtime.show(n);
    assert.equal(result.outcome, "fired", JSON.stringify(result));
    within(end.dials, result.report.dials, `step ${n} dials`);
    within(end, result.report, `step ${n}`);
  }
});

test("an array lays its cells left to right, one size, edge to edge inside its box", () => {
  const { runtime } = mount();
  const report = runtime.show(STEPS).report;
  for (const [name, count] of Object.entries(cells)) {
    const [owner] = report.objects.filter((object) => object.name === name);
    assert.equal(owner.kind, "array");
    const row = report.objects.filter(
      (object) => object.kind === "cell" && object.name.startsWith(`${name}.`),
    );
    assert.deepEqual(
      row.map((object) => object.name),
      Array.from({ length: count }, (_, i) => `${name}.${i}`),
    );
    for (const [i, { box }] of row.entries()) {
      assert.ok(Math.abs(box.w - row[0].box.w) <= TOLERANCE, `${name}.${i} width`);
      assert.ok(Math.abs(box.y - owner.box.y) <= TOLERANCE, `${name}.${i} top`);
      if (i > 0) {
        const before = row[i - 1].box;
        assert.ok(Math.abs(before.x + before.w - box.x) <= TOLERANCE, `${name}.${i} edge`);
      }
    }
    const last = row[count - 1].box;
    assert.ok(Math.abs(row[0].box.x - owner.box.x) <= TOLERANCE, `${name} left`);
    assert.ok(last.x + last.w <= owner.box.x + owner.box.w + TOLERANCE, `${name} right`);
  }
});
