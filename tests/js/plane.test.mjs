import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/plane.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { spans: SPANS, numbers: NUMBERS } = FIXTURE.expected;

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
  const loaded = runtime.load({ scene_id: "plane", version: 1, data: FIXTURE.scene });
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

function stage({ origin, scale }, [x, y]) {
  return [origin[0] + scale[0] * x, origin[1] - scale[1] * y];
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

test("a plane's frame has one scale on both axes and a line at every whole unit", () => {
  for (const report of [shownAt(STEPS), playedTo(STEPS)]) {
    for (const [name, [[xl, xh], [yl, yh]]] of Object.entries(SPANS)) {
      const frame = report.positions.axes[name];
      assert.ok(frame.scale[0] > 0, `${name} has a scale`);
      within(frame.scale[1], frame.scale[0], `${name}'s y unit is its x unit`);
      const box = report.objects.find((object) => object.name === name).box;
      const [left, top] = stage(frame, [xl, yh]);
      const [right, bottom] = stage(frame, [xh, yl]);
      assert.ok(left >= box.x - TOLERANCE && right <= box.x + box.w + TOLERANCE, name);
      assert.ok(top >= box.y - TOLERANCE && bottom <= box.y + box.h + TOLERANCE, name);
      const lines = [...report.surface.records]
        .filter(([id, record]) => id.startsWith(`${name}:`) && record.kind === "stroke")
        .filter(([id]) => !id.includes(":highlight:"))
        .map(([, record]) => record.points.map((point) => units(frame, point)));
      const across = lines.filter(([[, a], [, b]]) => Math.abs(a - b) <= TOLERANCE);
      const down = lines.filter(([[a], [b]]) => Math.abs(a - b) <= TOLERANCE);
      assert.equal(across.length + down.length, lines.length, `${name} draws only grid lines`);
      within(
        down.map(([[x]]) => x).sort((a, b) => a - b),
        Array.from({ length: xh - xl + 1 }, (_, i) => xl + i),
        `${name}'s lines down`,
      );
      within(
        across.map(([[, y]]) => y).sort((a, b) => a - b),
        Array.from({ length: yh - yl + 1 }, (_, i) => yl + i),
        `${name}'s lines across`,
      );
      for (const [[, b], [, d]] of down) within([b, d].sort((p, q) => p - q), [yl, yh], name);
      for (const [[a], [c]] of across) within([a, c].sort((p, q) => p - q), [xl, xh], name);
      const numbered = new Set(
        [...report.surface.records.keys()]
          .filter((id) => /:(xnumber:\d+|ynumber:\d+|origin):\d+$/.test(id))
          .filter((id) => id.startsWith(`${name}:`))
          .map((id) => id.split(":").slice(0, -1).join(":")),
      );
      assert.equal(numbered.size, NUMBERS[name], `${name}'s numbers`);
    }
  }
});

test("each axis number reaches the labels as text, around its own ink", () => {
  const read = shownTexts({ scene: FIXTURE.scene, name: "pl", theme: THEME });
  assert.equal(read.boxes.length, 8);
  assert.ok(read.glyphs > 0);
  assert.equal(read.stray, 0);
  for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
});
