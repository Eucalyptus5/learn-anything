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
const FIXTURE = read("./fixtures/scenes/free_body.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { ends: ENDS, labels: LABELS, entered: ENTERED } = FIXTURE.expected;
const FORCES = Object.keys(ENDS).sort();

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
  const loaded = runtime.load({ scene_id: "free_body", version: 1, data: FIXTURE.scene });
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

function units({ origin, scale }, [x, y]) {
  return [(x - origin[0]) / scale[0], (origin[1] - y) / scale[1]];
}

function visible(report, name) {
  return report.objects.some((object) => object.name === name && object.visible);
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

test("the body is in from the first step and the forces arrive one per step", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    for (const report of [shownAt(n), playedTo(n)]) {
      assert.ok(visible(report, "c_mass"), `c_mass at step ${n}`);
      const arrived = FORCES.filter((name) => visible(report, name));
      assert.deepEqual(arrived, ENTERED[n - 1], `forces at step ${n}`);
    }
  }
});

test("every force runs from the body's centre to its own components, labelled", () => {
  for (const report of [shownAt(STEPS), playedTo(STEPS)]) {
    const frame = report.positions.axes.ax;
    const centre = report.positions.points.c_mass;
    within(units(frame, centre), [0, 0], "c_mass centre");
    assert.deepEqual(Object.keys(report.positions.segments).sort(), FORCES);
    for (const name of FORCES) {
      const [tail, tip] = report.positions.segments[name];
      within(tail, centre, `${name} tail`);
      within([tail, tip].map((point) => units(frame, point)), ENDS[name], name);
      const texts = report.labels.filter((label) => label.owner === name).map((l) => l.text);
      assert.deepEqual(texts, [LABELS[name]], `${name} label`);
    }
  }
});

test("each arrow's drawn length is its force's size times one scale", () => {
  const report = shownAt(STEPS);
  const scales = FORCES.map((name) => {
    const [[ax, ay], [bx, by]] = report.positions.segments[name];
    const [[fx, fy], [gx, gy]] = ENDS[name];
    return Math.hypot(bx - ax, by - ay) / Math.hypot(gx - fx, gy - fy);
  });
  for (const scale of scales) {
    assert.ok(Math.abs(scale - scales[0]) <= TOLERANCE, `${scales} share one scale`);
  }
});
