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
const FIXTURE = read("./fixtures/scenes/binary_search.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { windows: WINDOWS, entered: ENTERED, captions: CAPTIONS } = FIXTURE.expected;
// The fixture sorts its keys, so the windows' order comes from the last step's list.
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
  const loaded = runtime.load({ scene_id: "binary_search", version: 1, data: FIXTURE.scene });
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

function bounds(points) {
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const [x, y] = [Math.min(...xs), Math.min(...ys)];
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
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

test("each beat brings in one window and the windows before it stay", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    for (const report of [shownAt(n), playedTo(n)]) {
      const visible = NAMES.filter((name) => objectOf(report, name).visible);
      assert.deepEqual(visible, ENTERED[n - 1], `windows at step ${n}`);
    }
  }
});

test("each window after the first ends just inside the walls of the cells it keeps", () => {
  const report = playedTo(STEPS);
  for (const name of NAMES.slice(1)) {
    const cells = WINDOWS[name];
    const frame = bounds(report.positions.curves[name]);
    const boxes = cells.map((cell) => objectOf(report, cell).box);
    const [first, last] = [boxes[0], boxes.at(-1)];
    const end = frame.x + frame.w;
    assert.ok(frame.x >= first.x - 1, `${name}'s left end ${frame.x} is past ${first.x}`);
    assert.ok(frame.x <= first.x + first.w / 4, `${name}'s left end ${frame.x} is deep in a cell`);
    assert.ok(end <= last.x + last.w + 1, `${name}'s right end ${end} is past its last cell`);
    assert.ok(end >= last.x + (3 * last.w) / 4, `${name}'s right end ${end} is deep in a cell`);
  }
});

test("each window lies inside every window before it with no line in common", () => {
  const report = playedTo(STEPS);
  const frames = NAMES.map((name) => bounds(report.positions.curves[name]));
  for (let i = 1; i < frames.length; i += 1) {
    for (let k = 0; k < i; k += 1) {
      const [outer, inner] = [frames[k], frames[i]];
      const pair = `${NAMES[i]} in ${NAMES[k]}`;
      assert.ok(inner.y > outer.y + 1, `${pair}: top ${inner.y} is on or above ${outer.y}`);
      assert.ok(inner.x > outer.x + 1, `${pair}: left ${inner.x} is on or past ${outer.x}`);
      const [right, bottom] = [inner.x + inner.w, inner.y + inner.h];
      assert.ok(right < outer.x + outer.w - 1, `${pair}: right ${right} is on or past its edge`);
      assert.ok(bottom < outer.y + outer.h - 1, `${pair}: bottom ${bottom} is on or below it`);
    }
  }
});

test("the first window and the target carry captions that sit apart", () => {
  const report = playedTo(STEPS);
  const boxes = Object.keys(CAPTIONS).map((name) => objectOf(report, `${name}.caption`).box);
  for (const name of NAMES) {
    const caption = objectOf(report, `${name}.caption`);
    assert.equal(caption !== undefined, Object.hasOwn(CAPTIONS, name), `${name}'s caption`);
  }
  const [a, b] = boxes;
  const apart = a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y;
  assert.ok(apart, "the two captions overlap");
});

test("each caption sits outside every window's frame", () => {
  const report = playedTo(STEPS);
  const frames = NAMES.map((name) => [name, bounds(report.positions.curves[name])]);
  for (const name of Object.keys(CAPTIONS)) {
    const { box: c } = objectOf(report, `${name}.caption`);
    for (const [other, f] of frames) {
      const apart = c.x + c.w <= f.x || f.x + f.w <= c.x || c.y + c.h <= f.y || f.y + f.h <= c.y;
      assert.ok(apart, `${name}'s caption sits on ${other}'s frame`);
    }
  }
});
