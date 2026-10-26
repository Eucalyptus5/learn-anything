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
const PIPELINE = read("./fixtures/scenes/pipeline.json");
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const TYPESET = createTypeset(await mathjax());
const FRAME = 1000 / 30;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = PIPELINE.scene.steps.length;
const { stages, visited } = PIPELINE.expected;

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
  const loaded = runtime.load({ scene_id: "pipeline", version: 1, data: PIPELINE.scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  return { clock, runtime };
}

function fired(result) {
  assert.equal(result.outcome, "fired", JSON.stringify(result).slice(0, 400));
  return result.report;
}

function settle(clock, runtime) {
  let report = runtime.probe();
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

function restored() {
  const played = mount();
  const pairs = [];
  for (let n = 1; n <= STEPS; n += 1) {
    fired(played.runtime.play(n));
    const end = settle(played.clock, played.runtime);
    const shown = fired(mount().runtime.show(n));
    pairs.push({ n, end, shown });
  }
  return pairs;
}

test("show of each pipeline step equals playing up to it", () => {
  for (const { n, end, shown } of restored()) {
    within(end.dials, shown.dials, `step ${n} dials`);
    within(end.positions, shown.positions, `step ${n} positions`);
    within(end.objects, shown.objects, `step ${n} objects`);
    within(end.labels, shown.labels, `step ${n} labels`);
  }
  const last = fired(mount().runtime.show(STEPS));
  assert.deepEqual(last.dials["link.visited"], visited);
  assert.equal(last.dials["link.highlight"], 1);
});

test("each stage restores its point, first to last along the row", () => {
  for (const { n, end, shown } of restored()) {
    const names = stages.map((stage) => `link.${stage}`);
    assert.deepEqual(Object.keys(shown.positions.points).sort(), [...names].sort(), `step ${n}`);
    within(end.positions.points, shown.positions.points, `step ${n} points`);
    const centres = names.map((name) => shown.positions.points[name]);
    for (let k = 1; k < centres.length; k += 1) {
      const right = centres[k][0] > centres[k - 1][0];
      assert.ok(right, `step ${n}: ${names[k]} is not right of the last`);
      assert.ok(Math.abs(centres[k][1] - centres[0][1]) <= TOLERANCE, `step ${n}: ${names[k]}`);
    }
    const parts = shown.objects.filter((object) => names.includes(object.name));
    assert.deepEqual(
      parts.map((part) => part.kind),
      names.map(() => "node"),
    );
  }
});

test("each stage name reaches the labels as text, around its own ink", () => {
  const read = shownTexts({ scene: PIPELINE.scene, name: "link", theme: THEME });
  assert.equal(read.boxes.length, 3);
  assert.ok(read.glyphs > 0);
  assert.equal(read.stray, 0);
  for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
});
