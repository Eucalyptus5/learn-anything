import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FUNNEL = read("./fixtures/scenes/funnel.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;

function mount() {
  const surface = recordingSurface();
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: {},
    blocks: BLOCKS,
  });
  return { surface, clock, runtime };
}

function fired(result) {
  assert.equal(result.outcome, "fired", JSON.stringify(result).slice(0, 400));
  return result;
}

function settle(clock, runtime) {
  let report = runtime.probe();
  for (let frames = 0; !report.settled; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    clock.advance(FRAME);
    report = runtime.probe();
  }
  return report;
}

function within(actual, expected, path) {
  if (typeof expected === "number" && typeof actual === "number") {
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

function loaded(data = FUNNEL.scene) {
  const mounted = mount();
  fired(mounted.runtime.load({ scene_id: "funnel", version: 1, data }));
  return mounted;
}

function stages(report) {
  return report.objects.filter((object) => object.kind === "stage");
}

test("show of each funnel step equals playing up to it, dials, stages and positions alike", () => {
  const shown = loaded();
  const played = loaded();
  for (let n = 1; n <= FUNNEL.scene.steps.length; n += 1) {
    fired(played.runtime.play(n));
    const end = settle(played.clock, played.runtime);
    const report = fired(shown.runtime.show(n)).report;
    within(end.dials, report.dials, `step ${n} dials`);
    within(end, report, `step ${n}`);
    assert.deepEqual(stages(report).map((stage) => stage.name), FUNNEL.expected.parts);
    assert.deepEqual(report.positions, { axes: {}, points: {}, segments: {}, curves: {} });
  }
});

test("each stage's top is as wide as its share of the first count, on the band above it", () => {
  const { runtime } = loaded();
  const report = fired(runtime.show(FUNNEL.scene.steps.length)).report;
  assert.equal(report.failed, null);
  const whole = report.objects.find((object) => object.name === "signup").box;
  const boxes = stages(report).map((stage) => stage.box);
  const axis = boxes[0].x + boxes[0].w / 2;
  boxes.forEach((box, n) => {
    assert.ok(Math.abs(box.w / boxes[0].w - FUNNEL.expected.widths[n]) <= 0.001, `${n}: ${box.w}`);
    assert.ok(Math.abs(box.x + box.w / 2 - axis) <= TOLERANCE, `${n} is off the axis`);
    assert.ok(box.x >= whole.x && box.x + box.w <= whole.x + whole.w);
    assert.ok(box.y >= whole.y && box.y + box.h <= whole.y + whole.h);
    if (n > 0) {
      const above = boxes[n - 1].y + boxes[n - 1].h;
      assert.ok(Math.abs(box.y - above) <= TOLERANCE, `${n} does not meet the one above`);
    }
  });
  assert.deepEqual(
    report.labels.map((label) => [label.owner, label.text]),
    [["signup", "signup flow"]],
  );
});

test("a stage equal to the one before keeps its full width", () => {
  const data = structuredClone(FUNNEL.scene);
  const signup = data.objects.find((object) => object.name === "signup");
  signup.settings.items.items[1].items[1].value = 1000;
  const { runtime } = loaded(data);
  const [first, second] = stages(fired(runtime.show(1)).report).map((stage) => stage.box);
  assert.ok(Math.abs(first.w - second.w) <= TOLERANCE);
});

test("eight stages each get their own band, none over another", () => {
  const data = structuredClone(FUNNEL.scene);
  const signup = data.objects.find((object) => object.name === "signup");
  signup.settings.items.items = Array.from({ length: 8 }, (_, n) => ({
    kind: "tuple",
    items: [
      { kind: "ref", name: `stage${n}`, index: null },
      { kind: "number", value: 800 - 100 * n },
    ],
  }));
  const { runtime } = loaded(data);
  const report = fired(runtime.show(1)).report;
  assert.equal(report.failed, null);
  const boxes = stages(report).map((stage) => stage.box);
  assert.equal(boxes.length, 8);
  boxes.slice(1).forEach((box, n) => assert.ok(box.y >= boxes[n].y + boxes[n].h - TOLERANCE));
});

function drawn(runtime, surface, clock, n) {
  fired(runtime.show(n));
  clock.advance(FRAME);
  return { report: runtime.probe(), records: surface.records };
}

test("each band's foot is the next band's top, so the bands taper as one shape", () => {
  const { runtime, surface, clock } = loaded();
  const { records } = drawn(runtime, surface, clock, FUNNEL.scene.steps.length);
  const fills = FUNNEL.expected.parts.map((_, i) => records.get(`signup:fill:${i}`).points);
  fills.slice(1).forEach((below, i) => {
    const [, , footRight, footLeft] = fills[i];
    const [topLeft, topRight] = below;
    for (const [a, b] of [
      [footLeft, topLeft],
      [footRight, topRight],
    ]) {
      assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1]) <= TOLERANCE, `band ${i} leaves a gap`);
    }
  });
  const last = fills.at(-1);
  assert.ok(Math.abs(last[2][0] - last[3][0] - (last[1][0] - last[0][0])) <= TOLERANCE);
  const outline = records.get("signup:outline:1").points;
  assert.deepEqual(outline.at(-1)[1], last[2][1]);
});

function inkOf(records, i) {
  const ink = [...records]
    .filter(([id]) => id.startsWith(`signup:stage:${i}:`))
    .map(([, record]) => record);
  assert.ok(ink.length > 0);
  return ink;
}

function bandAt(fill, y) {
  const [topLeft, topRight, footRight, footLeft] = fill;
  const t = (y - topLeft[1]) / (footLeft[1] - topLeft[1]);
  return [
    topLeft[0] + (footLeft[0] - topLeft[0]) * t,
    topRight[0] + (footRight[0] - topRight[0]) * t,
  ];
}

test("each stage's name and count sit centred inside its own band", () => {
  const { runtime, surface, clock } = loaded();
  const { report, records } = drawn(runtime, surface, clock, FUNNEL.scene.steps.length);
  const boxes = stages(report).map((stage) => stage.box);
  const axis = boxes[0].x + boxes[0].w / 2;
  boxes.forEach((box, i) => {
    const ink = inkOf(records, i);
    const fill = records.get(`signup:fill:${i}`).points;
    const left = Math.min(...ink.map((record) => record.x));
    const right = Math.max(...ink.map((record) => record.x));
    const middle = box.y + box.h / 2;
    for (const record of ink) {
      assert.ok(record.y > box.y && record.y < box.y + box.h, `${i} leaves its band`);
      const [from, to] = bandAt(fill, record.y);
      assert.ok(record.x > from && record.x < to, `${i} reaches past its band's edge`);
    }
    assert.ok(Math.abs((left + right) / 2 - axis) <= THEME.text.small, `${i} is off centre`);
    const ys = ink.map((record) => record.y);
    assert.ok(Math.min(...ys) < middle + THEME.text.small, `${i} sits low in its band`);
    assert.ok(Math.max(...ys) > middle - THEME.text.small, `${i} sits high in its band`);
  });
});

test("a band too narrow for its words has them just beside its right edge, inside the box", () => {
  const data = structuredClone(FUNNEL.scene);
  const signup = data.objects.find((object) => object.name === "signup");
  signup.settings.items.items[2].items[1].value = 5;
  const { runtime, surface, clock } = loaded(data);
  const { report, records } = drawn(runtime, surface, clock, FUNNEL.scene.steps.length);
  const whole = report.objects.find((object) => object.name === "signup").box;
  const boxes = stages(report).map((stage) => stage.box);
  const spout = boxes.at(-1);
  const ink = inkOf(records, 2);
  const left = Math.min(...ink.map((record) => record.x));
  assert.ok(left > spout.x + spout.w, "the words still sit in the spout");
  assert.ok(left <= spout.x + spout.w + THEME.spacing[2], "the words float away from the spout");
  for (const record of ink) assert.ok(record.x <= whole.x + whole.w + TOLERANCE);
  const first = inkOf(records, 0);
  const firstLeft = Math.min(...first.map((record) => record.x));
  const inBand = firstLeft > boxes[0].x && firstLeft < boxes[0].x + boxes[0].w / 2;
  assert.ok(inBand, "the first stage's words left its band");
});

test("the caption keeps clear of the spout", () => {
  const { runtime } = loaded();
  const report = fired(runtime.show(FUNNEL.scene.steps.length)).report;
  const spout = stages(report).at(-1).box;
  const [caption] = report.labels;
  assert.ok(caption.box.y - (spout.y + spout.h) >= THEME.spacing[2], `${caption.box.y}`);
});

test("each stage's name and count reach the labels as text, around its own ink", () => {
  const read = shownTexts({ scene: FUNNEL.scene, name: "signup", theme: THEME });
  assert.equal(read.boxes.length, 3);
  assert.ok(read.glyphs > 0);
  assert.equal(read.stray, 0);
  for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
});
