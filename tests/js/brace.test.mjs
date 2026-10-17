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
const FIXTURE = read("./fixtures/scenes/brace.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;

function mount(data = FIXTURE.scene) {
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: {},
  });
  const loaded = runtime.load({ scene_id: "brace", version: 1, data });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded).slice(0, 400));
  return { clock, runtime };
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

function shownAt(n, data = FIXTURE.scene) {
  const { runtime } = mount(data);
  const shown = runtime.show(n);
  assert.equal(shown.outcome, "fired", JSON.stringify(shown).slice(0, 400));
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
  assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort(), path);
  for (const key of Object.keys(expected)) within(actual[key], expected[key], `${path}.${key}`);
}

function units({ origin, scale }, [x, y]) {
  return [(x - origin[0]) / scale[0], (origin[1] - y) / scale[1]];
}

test("show of each step restores what playing up to it leaves", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const shown = shownAt(n);
    within(shown.dials, played.dials, `step ${n} dials`);
    within(shown.positions, played.positions, `step ${n} positions`);
  }
});

test("a brace's curve spans its points' gap on its side and its label reads the length", () => {
  const { spans, labels } = FIXTURE.expected;
  for (const report of [shownAt(STEPS), playedTo(STEPS)]) {
    const frame = report.positions.axes.ax;
    for (const [name, [low, high]] of Object.entries(spans)) {
      const curve = report.positions.curves[name].map((point) => units(frame, point));
      const xs = curve.map(([x]) => x);
      within([Math.min(...xs), Math.max(...xs)], [low, high], name);
      const lowest = Math.min(...FIXTURE.scene.objects
        .filter((object) => object.kind === "point")
        .map((object) => units(frame, report.positions.points[object.name])[1]));
      assert.ok(curve.every(([, y]) => y < lowest), `${name} bows below its points`);
      within(report.dials[`${name}.length`], high - low, `${name}.length`);
      const texts = report.labels.filter((label) => label.owner === name).map(({ text }) => text);
      assert.deepEqual(texts, [labels[name]]);
    }
  }
});

test("a brace bows out on its side and measures the gap across it", () => {
  const beyond = {
    above: (curve, { ys }) => curve.every(([, y]) => y > Math.max(...ys)),
    left: (curve, { xs }) => curve.every(([x]) => x < Math.min(...xs)),
    right: (curve, { xs }) => curve.every(([x]) => x > Math.max(...xs)),
  };
  for (const [side, outside] of Object.entries(beyond)) {
    const data = structuredClone(FIXTURE.scene);
    const brace = data.objects.find((object) => object.kind === "brace");
    brace.settings.side = { kind: "ref", name: side, index: null };
    const report = shownAt(STEPS, data);
    const frame = report.positions.axes.ax;
    const points = data.objects
      .filter((object) => object.kind === "point")
      .map((object) => units(frame, report.positions.points[object.name]));
    const spread = { xs: points.map(([x]) => x), ys: points.map(([, y]) => y) };
    const curve = report.positions.curves[brace.name].map((point) => units(frame, point));
    assert.ok(outside(curve, spread), side);
    const across = side === "above" ? spread.xs : spread.ys;
    within(report.dials[`${brace.name}.length`], Math.max(...across) - Math.min(...across), side);
  }
});
