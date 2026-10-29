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
const FIXTURE = read("./fixtures/scenes/bell_curve.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { entered: ENTERED, at: AT, areas: AREAS } = FIXTURE.expected;
const NAMES = ENTERED.at(-1);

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
  const loaded = runtime.load({ scene_id: "bell_curve", version: 1, data: FIXTURE.scene });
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

test("arrive brings in the curve and the peak, spread the sd marks, shade the area", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    for (const report of [shownAt(n), playedTo(n)]) {
      const visible = NAMES.filter(
        (name) => report.objects.find((object) => object.name === name).visible,
      );
      assert.deepEqual(visible, ENTERED[n - 1], `objects at step ${n}`);
    }
  }
});

test("the peak and the sd marks sit on the curve at the mean and one sd either side", () => {
  for (const report of [shownAt(STEPS), playedTo(STEPS)]) {
    const frame = report.positions.axes.ax;
    const curve = report.positions.curves.n_curve.map((point) => units(frame, point));
    for (const [name, [x, y]] of Object.entries(AT)) {
      within(units(frame, report.positions.points[name]), [x, y], `${name} on the axes`);
      within([report.dials[`${name}.x`], report.dials[`${name}.y`]], [x, y], `${name} dials`);
      within(heightAt(curve, x), y, `${name} on n_curve`);
    }
    for (const [x, y] of curve) {
      assert.ok(y <= AT.n_top[1] + TOLERANCE, `n_curve rises past its peak at ${x}`);
    }
  }
});

// At mean 0 on axes spanning 0 the y axis runs up through the peak, so a drop from the peak to
// the x axis would be drawn on top of it and never seen.
test("no stroke of the pattern runs on the y axis that rises through a mean of 0", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    for (const report of [shownAt(n), playedTo(n)]) {
      const frame = report.positions.axes.ax;
      for (const [name, ends] of Object.entries(report.positions.segments ?? {})) {
        if (!name.startsWith("n_")) continue;
        const xs = ends.map((point) => units(frame, point)[0]);
        assert.ok(
          xs.some((x) => Math.abs(x - AT.n_top[0]) > TOLERANCE),
          `${name} runs on the y axis at step ${n}`,
        );
      }
    }
  }
});

test("the peak reads the mean and the area reads the share within one sd", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    for (const report of [shownAt(n), playedTo(n)]) {
      for (const [name, area] of Object.entries(AREAS)) {
        within(report.dials[`${name}.area`], area, `${name}.area at step ${n}`);
      }
    }
  }
  const texts = Object.fromEntries(playedTo(STEPS).labels.map(({ owner, text }) => [owner, text]));
  assert.equal(texts.n_top, "mean 0");
  assert.equal(texts.n_low, "-1 sd");
  assert.equal(texts.n_high, "+1 sd");
  assert.equal(texts.n_shade, `area ${AREAS.n_shade.toFixed(2)}`);
});
