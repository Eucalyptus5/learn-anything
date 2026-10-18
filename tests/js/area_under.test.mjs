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
const FIXTURE = read("./fixtures/scenes/area_under.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { areas: AREAS, spans: SPANS } = FIXTURE.expected;

function mount(scene = FIXTURE.scene) {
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
  const loaded = runtime.load({ scene_id: "area_under", version: 1, data: scene });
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

function playedTo(n, scene = FIXTURE.scene) {
  const mounted = mount(scene);
  let report = null;
  for (let step = 1; step <= n; step += 1) report = settled(mounted, mounted.runtime.play(step));
  return { ...report, surface: mounted.surface };
}

function shownAt(n) {
  const { clock, runtime, surface } = mount();
  const shown = runtime.show(n);
  assert.equal(shown.outcome, "fired", JSON.stringify(shown).slice(0, 400));
  clock.advance(FRAME);
  return { ...shown.report, surface };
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

function plotted(scene, tree) {
  const objects = scene.objects.map((object) =>
    object.name === "f"
      ? { ...object, settings: { ...object.settings, value: { ...object.settings.value, tree } } }
      : object,
  );
  return { ...scene, objects };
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

test("an area under a plot reads its signed area and its label shows it", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    for (const report of [playedTo(n), shownAt(n)]) {
      for (const [name, areas] of Object.entries(AREAS)) {
        within(report.dials[`${name}.area`], areas[n - 1], `${name}.area at step ${n}`);
      }
    }
  }
  const labels = playedTo(STEPS).labels.filter((label) => label.owner === "A");
  assert.deepEqual(labels.map(({ text }) => text), [`A = ${AREAS.A.at(-1)}`]);
  const below = { kind: "unary", op: "-", arg: { kind: "name", id: "x" } };
  const flipped = playedTo(STEPS, plotted(FIXTURE.scene, below));
  within(flipped.dials["A.area"], -AREAS.A.at(-1), "a region below y = 0");
});

test("an area's outline runs along its plot from its from to its to, then back along y = 0", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const shown = shownAt(n);
    within(shown.positions.curves, played.positions.curves, `step ${n} curves`);
    for (const [name, spans] of Object.entries(SPANS)) {
      const [from, to] = spans[n - 1];
      for (const report of [played, shown]) {
        const frame = report.positions.axes.ax;
        const outline = report.positions.curves[name].map((point) => units(frame, point));
        within(outline[0], [from, 0], `${name} starts on y = 0 at step ${n}`);
        within(outline.at(-1), [from, 0], `${name} closes at step ${n}`);
        within(outline.at(-2), [to, 0], `${name} returns along y = 0 at step ${n}`);
        const edge = outline.slice(1, -2);
        within(edge[0], [from, from], `${name}'s edge starts at step ${n}`);
        within(edge.at(-1), [to, to], `${name}'s edge ends at step ${n}`);
        for (const [i, [x, y]] of edge.entries()) {
          assert.ok(Math.abs(x - y) <= TOLERANCE, `${name}[${i}] at step ${n} leaves y = x`);
        }
      }
    }
  }
});

test("draw sweeps the fill in from the left bound and the fill stays inside the axes", () => {
  const mounted = mount();
  settled(mounted, mounted.runtime.play(1));
  const fired = mounted.runtime.play(2);
  assert.equal(fired.outcome, "fired", JSON.stringify(fired).slice(0, 400));
  const [from, to] = SPANS.A[1];
  const swept = [];
  for (let frames = 0; ; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    mounted.clock.advance(FRAME);
    const report = mounted.runtime.probe();
    if (report.settled) break;
    const drawn = report.dials["A.drawn"];
    const fill = mounted.surface.records.get("A:fill");
    if (drawn <= 0 || drawn >= 1 || fill === undefined) continue;
    const xs = fill.points.map((point) => units(report.positions.axes.ax, point)[0]);
    swept.push(drawn);
    within(Math.min(...xs), from, `the fill's left at drawn ${drawn}`);
    within(Math.max(...xs), from + drawn * (to - from), `the fill's right at drawn ${drawn}`);
  }
  assert.ok(swept.length > 0, "the fill was never seen part drawn");
  const above = { kind: "num", value: 9 };
  const report = playedTo(STEPS, plotted(FIXTURE.scene, above));
  const { x, y } = FIXTURE.scene.objects.find((object) => object.name === "ax").settings;
  const fill = report.surface.records.get("A:fill");
  for (const point of fill.points) {
    const [ux, uy] = units(report.positions.axes.ax, point);
    assert.ok(ux >= x.low - TOLERANCE && ux <= x.high + TOLERANCE, `${ux} leaves the axes`);
    assert.ok(uy >= y.low - TOLERANCE && uy <= y.high + TOLERANCE, `${uy} leaves the axes`);
  }
  within(report.dials["A.area"], 9 * SPANS.A.at(-1)[1], "the area counts what the axes cut off");
});
