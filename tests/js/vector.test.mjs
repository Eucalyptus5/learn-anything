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
const FIXTURE = read("./fixtures/scenes/vector.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const BESIDE = THEME.spacing[0] + THEME.geometry.label_gap;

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
  const loaded = runtime.load({ scene_id: "vector", version: 1, data: FIXTURE.scene });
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
  const { runtime } = mount();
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

function apart([x, y], box) {
  const dx = Math.max(box.x - x, 0, x - (box.x + box.w));
  const dy = Math.max(box.y - y, 0, y - (box.y + box.h));
  return Math.hypot(dx, dy);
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

test("each vector's segment runs from its tail to its tip in its axes", () => {
  const { ends } = FIXTURE.expected;
  for (const report of [shownAt(STEPS), playedTo(STEPS)]) {
    const frame = report.positions.axes.ax;
    assert.deepEqual(Object.keys(report.positions.segments).sort(), Object.keys(ends).sort());
    for (const [name, expected] of Object.entries(ends)) {
      const drawn = report.positions.segments[name].map((point) => units(frame, point));
      within(drawn, expected, name);
    }
    for (const name of Object.keys(ends)) {
      assert.ok(report.objects.some((object) => object.name === name && object.visible), name);
      assert.ok(report.labels.some((label) => label.owner === name), `${name} has a label`);
    }
  }
});

test("each vector's label sits beside its tip at every step endpoint", () => {
  const owners = new Set(Object.keys(FIXTURE.expected.ends));
  for (let n = 1; n <= STEPS; n += 1) {
    for (const report of [shownAt(n), playedTo(n)]) {
      for (const label of report.labels.filter(({ owner }) => owners.has(owner))) {
        const tip = report.positions.segments[label.owner][1];
        const gap = apart(tip, label.box);
        assert.ok(gap <= BESIDE, `step ${n}: ${label.owner}'s label is ${gap} from its tip`);
      }
    }
  }
});

test("a vector's head rides the drawn end of its shaft while it draws", () => {
  const mounted = mount();
  settled(mounted, mounted.runtime.play(1));
  const { clock, runtime, surface } = mounted;
  assert.equal(runtime.play(2).outcome, "fired");
  const seen = [];
  for (let frames = 0; !runtime.probe().settled; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    clock.advance(FRAME);
    const shaft = surface.records.get("a:shaft");
    const head = surface.records.get("a:head");
    if (shaft === undefined || head === undefined || shaft.progress >= 1) continue;
    const [[x1, y1], [x2, y2]] = shaft.points;
    const reached = [x1 + (x2 - x1) * shaft.progress, y1 + (y2 - y1) * shaft.progress];
    const [, [bx1, by1], [bx2, by2]] = head.points;
    within([(bx1 + bx2) / 2, (by1 + by2) / 2], reached, `progress ${shaft.progress}`);
    seen.push(shaft.progress);
  }
  assert.ok(seen.length > 0, "no frame caught the shaft part drawn");
});
