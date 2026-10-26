import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import { manualClock, recordingSurface, shownTexts } from "./doubles.mjs";
import { classic, mathjax } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const TABLE = read("./fixtures/scenes/table.json");
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const TYPESET = createTypeset(await mathjax());
const FRAME = 1000 / 30;
const SETTLE = 6000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = TABLE.scene.steps.length;
const { rows } = TABLE.expected;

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
  const loaded = runtime.load({ scene_id: "table", version: 1, data: TABLE.scene });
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

test("show of each table step equals playing up to it", () => {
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

test("a table stacks its rows top to bottom, one height, edge to edge across its box", () => {
  const { runtime } = mount();
  const report = runtime.show(STEPS).report;
  for (const [name, count] of Object.entries(rows)) {
    const [owner] = report.objects.filter((object) => object.name === name);
    assert.equal(owner.kind, "table");
    const stack = report.objects.filter(
      (object) => object.kind === "row" && object.name.startsWith(`${name}.`),
    );
    assert.deepEqual(
      stack.map((object) => object.name),
      Array.from({ length: count }, (_, r) => `${name}.${r}`),
    );
    for (const [r, { box }] of stack.entries()) {
      assert.ok(Math.abs(box.h - stack[0].box.h) <= TOLERANCE, `${name}.${r} height`);
      assert.ok(Math.abs(box.x - owner.box.x) <= TOLERANCE, `${name}.${r} left`);
      assert.ok(Math.abs(box.w - owner.box.w) <= TOLERANCE, `${name}.${r} width`);
      const above = r === 0 ? owner.box.y : stack[r - 1].box.y + stack[r - 1].box.h;
      assert.ok(Math.abs(box.y - above) <= TOLERANCE, `${name}.${r} edge`);
    }
    const last = stack[count - 1].box;
    assert.ok(last.y + last.h <= owner.box.y + owner.box.h + TOLERANCE, `${name} bottom`);
  }
});

test("each cell's text reaches the labels as text, around its own ink", () => {
  const read = shownTexts({ scene: TABLE.scene, name: "pages", theme: THEME });
  assert.equal(read.boxes.length, 10);
  assert.ok(read.glyphs > 0);
  assert.equal(read.stray, 0);
  for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
});
