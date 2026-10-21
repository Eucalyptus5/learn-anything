import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/derivation.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { lines: LINES, tag: TAG, region: REGION, entered: ENTERED, tags: TAGS } = FIXTURE.expected;
const MEMBERS = [...LINES, TAG];

function mount() {
  const clock = manualClock(FRAME);
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: {},
  });
  const loaded = runtime.load({ scene_id: "derivation", version: 1, data: FIXTURE.scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded).slice(0, 400));
  return { clock, runtime, surface };
}

function settled({ clock, runtime }, fired) {
  assert.equal(fired.outcome, "fired", JSON.stringify(fired).slice(0, 400));
  let report = runtime.probe();
  for (let frames = 0; !report.settled; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    clock.advance(FRAME);
    report = runtime.probe();
  }
  return report;
}

function playedTo(n) {
  const mounted = mount();
  let report = null;
  for (let step = 1; step <= n; step += 1) report = settled(mounted, mounted.runtime.play(step));
  return report;
}

function shownAt(n) {
  const { clock, runtime } = mount();
  const shown = runtime.show(n);
  assert.equal(shown.outcome, "fired", JSON.stringify(shown).slice(0, 400));
  clock.advance(FRAME);
  return shown.report;
}

function within(actual, expected, path) {
  if (typeof expected === "number") {
    assert.equal(typeof actual, "number", path);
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

function objectOf(report, name) {
  return report.objects.find((object) => object.name === name);
}

test("show of each step restores what playing up to it leaves", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const shown = shownAt(n);
    within(shown.dials, played.dials, `step ${n} dials`);
    within(shown.positions, played.positions, `step ${n} positions`);
    within(shown.objects, played.objects, `step ${n} objects`);
    within(shown.labels, played.labels, `step ${n} labels`);
  }
});

test("each beat brings in one line and the caption lands with the result", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    for (const report of [shownAt(n), playedTo(n)]) {
      const visible = MEMBERS.filter((name) => objectOf(report, name).visible);
      assert.deepEqual(visible, ENTERED[n - 1], `visible at step ${n}`);
      for (const [owner, steps] of Object.entries(TAGS)) {
        const texts = report.labels.filter((label) => label.owner === owner).map((l) => l.text);
        const tag = steps[n - 1];
        assert.deepEqual(texts, tag === null ? [] : [tag], `${owner} reads at step ${n}`);
      }
    }
  }
});

test("the lines stack top to bottom in the region and the caption sits under the result", () => {
  for (const report of [shownAt(STEPS), playedTo(STEPS)]) {
    for (const name of MEMBERS) assert.equal(objectOf(report, name).region, REGION, name);
    const boxes = LINES.map((name) => objectOf(report, name).box);
    for (let i = 1; i < boxes.length; i += 1) {
      const above = boxes[i - 1];
      assert.ok(above.y + above.h <= boxes[i].y, `${LINES[i]} sits below ${LINES[i - 1]}`);
    }
    const result = boxes.at(-1);
    const tag = objectOf(report, TAG).box;
    assert.ok(result.y + result.h <= tag.y, `${TAG} sits below ${LINES.at(-1)}`);
  }
});
