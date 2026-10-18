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
const FIXTURE = read("./fixtures/scenes/projection.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { feet: FEET, lengths: LENGTHS } = FIXTURE.expected;
const FROM = { da: [1.7, 2.7], db: [2.3, 3.3], ha: [1.7, 2.7], hb: [2.3, 3.3] };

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
  const loaded = runtime.load({ scene_id: "projection", version: 1, data: scene });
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

const ref = (name) => ({ index: null, kind: "ref", name });
const pair = (...values) => ({
  items: values.map((value) => ({ kind: "number", value })),
  kind: "tuple",
});

// u is never drawn by a step, so it shows whole; da drops a onto u's line and db drops u itself.
function ontoVector() {
  const scene = structuredClone(FIXTURE.scene);
  const vector = {
    kind: "vector",
    line: 9,
    major: false,
    name: "u",
    pattern: null,
    props: [],
    region: "stage",
    settings: { on: ref("ax"), to: pair(4, 2) },
  };
  scene.objects.splice(4, 0, vector);
  const named = new Map(scene.objects.map((object) => [object.name, object]));
  named.get("da").settings.on = ref("u");
  named.get("db").settings.of = ref("u");
  return scene;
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

test("a projection reads its foot and the length of its drop, and its label shows them", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    for (const report of [playedTo(n), shownAt(n)]) {
      for (const [name, feet] of Object.entries(FEET)) {
        within([report.dials[`${name}.x`], report.dials[`${name}.y`]], feet[n - 1], `${name} foot`);
        within(report.dials[`${name}.length`], LENGTHS[name][n - 1], `${name}.length`);
      }
    }
  }
  const texts = Object.fromEntries(playedTo(STEPS).labels.map(({ owner, text }) => [owner, text]));
  assert.equal(texts.da, `x = ${FEET.da.at(-1)[0]}`);
  assert.equal(texts.hb, `f = ${FEET.hb.at(-1)[1]}`);
});

test("a projection's segment runs from what it drops from down to its foot", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const shown = shownAt(n);
    within(shown.positions.segments, played.positions.segments, `step ${n} segments`);
    for (const report of [played, shown]) {
      const frame = report.positions.axes.ax;
      for (const [name, feet] of Object.entries(FEET)) {
        const [start, end] = report.positions.segments[name].map((point) => units(frame, point));
        within(start, FROM[name], `${name} starts at what it drops from at step ${n}`);
        within(end, feet[n - 1], `${name} ends at its foot at step ${n}`);
      }
    }
  }
});

test("a projection's point is its foot, where its label starts", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const shown = shownAt(n);
    within(shown.positions.points, played.positions.points, `step ${n} points`);
    for (const report of [played, shown]) {
      const frame = report.positions.axes.ax;
      for (const [name, feet] of Object.entries(FEET)) {
        within(units(frame, report.positions.points[name]), feet[n - 1], `${name} at step ${n}`);
      }
    }
  }
  const report = playedTo(STEPS);
  const foot = report.positions.points.da;
  const label = report.labels.find(({ owner }) => owner === "da");
  assert.ok(label.box.y >= foot[1], "a drop to the x axis is labelled below its foot");
  const left = report.labels.find(({ owner }) => owner === "ha");
  assert.ok(left.box.x + left.box.w <= report.positions.points.ha[0], "side left labels left");
});

test("draw reveals the dashes in order from the start down to the foot", () => {
  const mounted = mount();
  settled(mounted, mounted.runtime.play(1));
  settled(mounted, mounted.runtime.play(2));
  const fired = mounted.runtime.play(3);
  assert.equal(fired.outcome, "fired", JSON.stringify(fired).slice(0, 400));
  let partway = 0;
  for (let frames = 0; ; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    mounted.clock.advance(FRAME);
    const report = mounted.runtime.probe();
    if (report.settled) break;
    const drawn = report.dials["da.drawn"];
    if (drawn <= 0 || drawn >= 1) continue;
    const dashes = [...mounted.surface.records.entries()]
      .filter(([id]) => id.startsWith("da:dash:"))
      .sort(([a], [b]) => Number(a.split(":")[2]) - Number(b.split(":")[2]))
      .map(([, record]) => record);
    assert.ok(dashes.length > 1, "the drop is drawn as separate dashes");
    for (const [n, dash] of dashes.entries()) {
      assert.equal(dash.width, "thin");
      assert.equal(dash.role, "muted");
      assert.ok(dash.progress >= 0 && dash.progress <= 1 + 1e-9, `dash ${n} at ${dash.progress}`);
      if (n > 0) assert.ok(dash.progress <= dashes[n - 1].progress + 1e-9, `dash ${n} leads`);
    }
    if (dashes[0].progress >= 1 - 1e-9 && dashes.at(-1).progress <= 1e-9) partway += 1;
  }
  assert.ok(partway > 0, "the drop was never seen part drawn, first dash whole and last unstarted");
  const done = playedTo(STEPS);
  const dot = done.surface.records.get("da:foot");
  within(units(done.positions.axes.ax, dot.at), FEET.da.at(-1), "a dot sits at the foot");
});

test("a drop onto a vector's line marks its foot and a dropped vector casts a shadow", () => {
  const report = playedTo(STEPS, ontoVector());
  const frame = report.positions.axes.ax;
  const share = (4 * 1.7 + 2 * 2.7) / 20;
  const foot = [4 * share, 2 * share];
  within([report.dials["da.x"], report.dials["da.y"]], foot, "da drops a square onto u's line");
  const [start, end] = report.positions.segments.da.map((point) => units(frame, point));
  const along = [end[0] - start[0], end[1] - start[1]];
  within(along[0] * 4 + along[1] * 2, 0, "the drop is square to u in the axes' units");
  const square = report.surface.records.get("da:square");
  assert.equal(square.points.length, 3);
  const [first, second] = square.points;
  const side = Math.hypot(second[0] - first[0], second[1] - first[1]);
  within(side, THEME.spacing[1], "the square mark is the second spacing step");
  assert.equal(report.surface.records.has("db:square"), false);
  within([report.dials["db.x"], report.dials["db.y"]], [4, 0], "a vector drops its tip");
  within(report.dials["db.length"], 2, "the drop runs from u's tip to the x axis");
  const shaft = report.surface.records.get("db:shadow:shaft");
  const shadow = shaft.points.map((point) => units(frame, point));
  within(shadow[0], [0, 0], "the shadow starts at the foot of u's tail");
  within(shadow.at(-1)[1], 0, "the shadow runs along the x axis");
  assert.ok(report.surface.records.has("db:shadow:head"), "the shadow is an arrow");
});
