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
const FIXTURE = read("./fixtures/scenes/curve_marker.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { at: AT, readouts: READOUTS, curves: CURVES } = FIXTURE.expected;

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
  const loaded = runtime.load({ scene_id: "curve_marker", version: 1, data: FIXTURE.scene });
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

function heightAt(curve, x) {
  const i = curve.findIndex(([cx], k) => k > 0 && cx >= x);
  const [[x0, y0], [x1, y1]] = [curve[i - 1], curve[i]];
  return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0);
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

test("the axes frame holds still while the slider walks", () => {
  const first = playedTo(1).positions.axes;
  assert.deepEqual(Object.keys(first), ["ax"]);
  for (let n = 1; n <= STEPS; n += 1) {
    for (const report of [shownAt(n), playedTo(n)]) {
      within(report.positions.axes, first, `step ${n} axes`);
    }
  }
});

test("the dot sits at the slider on the curve and its readout reads it", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    for (const report of [shownAt(n), playedTo(n)]) {
      const frame = report.positions.axes.ax;
      assert.deepEqual(Object.keys(report.positions.points).sort(), Object.keys(AT).sort());
      for (const [name, steps] of Object.entries(AT)) {
        const [x, y] = steps[n - 1];
        within(units(frame, report.positions.points[name]), [x, y], `${name} at step ${n}`);
        within([report.dials[`${name}.x`], report.dials[`${name}.y`]], [x, y], `${name} dials`);
        const texts = report.labels.filter((label) => label.owner === name).map(({ text }) => text);
        const readout = READOUTS[name][n - 1];
        assert.deepEqual(texts, readout === null ? [] : [readout], `${name} reads at step ${n}`);
      }
    }
  }
});

test("the curve spans the axes and the dot stays on it through the sweep", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    for (const report of [shownAt(n), playedTo(n)]) {
      const frame = report.positions.axes.ax;
      assert.deepEqual(Object.keys(report.positions.curves).sort(), Object.keys(CURVES).sort());
      for (const [name, { start, end, points }] of Object.entries(CURVES)) {
        const curve = report.positions.curves[name].map((point) => units(frame, point));
        assert.equal(curve.length, points, `${name} at step ${n}`);
        within(curve[0], start, `${name} starts at step ${n}`);
        within(curve.at(-1), end, `${name} ends at step ${n}`);
      }
      const [x, y] = units(frame, report.positions.points.c_dot);
      const curve = report.positions.curves.c_curve.map((point) => units(frame, point));
      within(heightAt(curve, x), y, `c_dot on c_curve at step ${n}`);
    }
  }
});
