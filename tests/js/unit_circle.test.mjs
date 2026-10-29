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
const FIXTURE = read("./fixtures/scenes/unit_circle.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { ends: ENDS, curves: CURVES, labels: LABELS } = FIXTURE.expected;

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
  const loaded = runtime.load({ scene_id: "unit_circle", version: 1, data: FIXTURE.scene });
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

test("the radius and the two legs close a right triangle in the axes", () => {
  for (const report of [shownAt(STEPS), playedTo(STEPS)]) {
    const frame = report.positions.axes.ax;
    assert.deepEqual(Object.keys(report.positions.segments).sort(), Object.keys(ENDS).sort());
    for (const [name, expected] of Object.entries(ENDS)) {
      const drawn = report.positions.segments[name].map((point) => units(frame, point));
      within(drawn, expected, name);
      assert.ok(report.objects.some((object) => object.name === name && object.visible), name);
    }
  }
});

test("the circle and the angle mark keep their radius from the start to the end of their range", () => {
  for (const report of [shownAt(STEPS), playedTo(STEPS)]) {
    const frame = report.positions.axes.ax;
    for (const [name, { radius, start, end }] of Object.entries(CURVES)) {
      const curve = report.positions.curves[name].map((point) => units(frame, point));
      within(curve[0], start, `${name} starts`);
      within(curve.at(-1), end, `${name} ends`);
      for (const [i, [x, y]] of curve.entries()) {
        assert.ok(Math.abs(Math.hypot(x, y) - radius) <= TOLERANCE, `${name}[${i}]`);
      }
    }
  }
});

test("the circle, the angle mark and the two legs carry their labels once drawn", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    for (const report of [shownAt(n), playedTo(n)]) {
      for (const [owner, text] of Object.entries(LABELS)) {
        const drawn = report.dials[`${owner}.drawn`] > 0;
        const found = report.labels.filter((label) => label.owner === owner);
        assert.equal(found.length, drawn ? 1 : 0, `${owner} at step ${n}`);
        if (drawn) assert.equal(found[0].text, text, `${owner} at step ${n}`);
      }
      assert.ok(!report.labels.some((label) => label.owner === "u_radius"), `step ${n}`);
    }
  }
});

function bounds(points) {
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const [x, y] = [Math.min(...xs), Math.min(...ys)];
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

function separation(a, b) {
  const dx = Math.max(0, b.x - (a.x + a.w), a.x - (b.x + b.w));
  const dy = Math.max(0, b.y - (a.y + a.h), a.y - (b.y + b.h));
  return Math.hypot(dx, dy);
}

function beside(report, owner, at) {
  const [label] = report.labels.filter((each) => each.owner === owner);
  const mark = bounds(report.positions.curves[owner]);
  const off = separation(label.box, mark);
  assert.ok(off <= THEME.geometry.leader_distance, `${owner} ${at}: ${off} px from its curve`);
}

test("the angle mark's label sits beside the mark, not above the axes", () => {
  for (let n = 2; n <= STEPS; n += 1) {
    for (const report of [shownAt(n), playedTo(n)]) beside(report, "u_arc", `step ${n}`);
  }
});

test("the angle mark's label stands where it settles while the mark is drawn", () => {
  const end = playedTo(2).labels.find((label) => label.owner === "u_arc");
  const mounted = mount();
  settled(mounted, mounted.runtime.play(1));
  const fired = mounted.runtime.play(2);
  assert.equal(fired.outcome, "fired", JSON.stringify(fired).slice(0, 400));
  let report = mounted.runtime.probe();
  let seen = 0;
  for (let frames = 0; !report.settled; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    const label = report.labels.find((each) => each.owner === "u_arc");
    if (label !== undefined) {
      seen += 1;
      beside(report, "u_arc", `frame ${frames}`);
      within(label.box, end.box, `u_arc label at frame ${frames}`);
    }
    mounted.clock.advance(FRAME);
    report = mounted.runtime.probe();
  }
  assert.ok(seen > 0, "the label was never shown mid-motion");
});
