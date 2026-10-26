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

const CLEAR = THEME.spacing[1];
const CAPTIONS = 2 * THEME.spacing[2];

function separation(a, b) {
  const dx = Math.max(0, b.x - (a.x + a.w), a.x - (b.x + b.w));
  const dy = Math.max(0, b.y - (a.y + a.h), a.y - (b.y + b.h));
  return Math.hypot(dx, dy);
}

function endings() {
  const each = [];
  for (let n = 1; n <= STEPS; n += 1) {
    const shown = mount();
    each.push([`step ${n} shown`, shown.runtime.show(n).report]);
    const played = mount();
    let end = null;
    for (let k = 1; k <= n; k += 1) end = settled(played.runtime, played.clock, k);
    each.push([`step ${n} played`, end]);
  }
  return each;
}

function subjects(report) {
  return report.objects.filter(
    (object) => object.visible && object.kind !== "cell" && object.kind !== "label",
  );
}

test("every array label sits unmoved by what it names, nearer it than anything else", () => {
  for (const [when, report] of endings()) {
    assert.ok(report.labels.length > 0, `${when}: no labels`);
    for (const label of report.labels) {
      const at = `${when} ${label.text}`;
      assert.ok(label.moved <= TOLERANCE, `${at} was pushed ${label.moved} off its spot`);
      assert.equal(label.leader, false, `${at} needs a leader`);
      const [nearest] = subjects(report)
        .map((object) => [object.name, separation(label.box, object.box)])
        .sort((a, b) => a[1] - b[1]);
      assert.equal(nearest[0], label.owner, `${at} sits nearest ${nearest[0]}`);
    }
  }
});

test("array labels keep two gaps from each other and a step from what they do not name", () => {
  for (const [when, report] of endings()) {
    for (const [i, label] of report.labels.entries()) {
      for (const other of report.labels.slice(i + 1)) {
        const apart = separation(label.box, other.box);
        assert.ok(apart >= CAPTIONS, `${when}: ${label.text} is ${apart} from ${other.text}`);
      }
      for (const object of subjects(report).filter((each) => each.name !== label.owner)) {
        const apart = separation(label.box, object.box);
        assert.ok(apart >= CLEAR, `${when}: ${label.text} is ${apart} from ${object.name}`);
      }
    }
  }
});

test("each cell's text reaches the labels as text, around its own ink", () => {
  const read = shownTexts({ scene: ARRAY.scene, name: "xs", theme: THEME });
  assert.equal(read.boxes.length, 7);
  assert.ok(read.glyphs > 0);
  assert.equal(read.stray, 0);
  for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
});
