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
const FIXTURE = read("./fixtures/scenes/histogram.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { bins: BINS } = FIXTURE.expected;

function mount(scene = FIXTURE.scene, typeset = fixedTypeset()) {
  const clock = manualClock(FRAME);
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: {},
  });
  const loaded = runtime.load({ scene_id: "histogram", version: 1, data: scene });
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

function shownAt(n, scene = FIXTURE.scene, typeset = fixedTypeset()) {
  const { clock, runtime, surface } = mount(scene, typeset);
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

function binsOf(report, name) {
  return report.objects.filter(
    (object) => object.kind === "bin" && object.name.startsWith(`${name}.`),
  );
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

test("a histogram's bins touch, share one baseline and rise to their counts", () => {
  for (const report of [shownAt(STEPS), playedTo(STEPS)]) {
    for (const [name, counts] of Object.entries(BINS)) {
      const [owner] = report.objects.filter((object) => object.name === name);
      assert.equal(owner.kind, "histogram");
      const bins = binsOf(report, name);
      assert.deepEqual(
        bins.map((bin) => bin.name),
        counts.map((_, n) => `${name}.bin${n + 1}`),
      );
      const boxes = bins.map((bin) => bin.box);
      const baseline = boxes[0].y + boxes[0].h;
      const tallest = Math.max(...counts);
      const unit = boxes[counts.indexOf(tallest)].h / tallest;
      boxes.forEach((box, n) => {
        within(box.w, boxes[0].w, `${name}.bin${n + 1} width`);
        within(box.y + box.h, baseline, `${name}.bin${n + 1} baseline`);
        within(box.h, unit * counts[n], `${name}.bin${n + 1} height`);
        if (n > 0) within(box.x, boxes[n - 1].x + boxes[n - 1].w, `${name}.bin${n + 1} edge`);
        assert.ok(box.x >= owner.box.x - TOLERANCE, `${name}.bin${n + 1} left`);
        assert.ok(box.x + box.w <= owner.box.x + owner.box.w + TOLERANCE, `${name} right`);
        assert.ok(box.y >= owner.box.y - TOLERANCE, `${name}.bin${n + 1} top`);
      });
    }
  }
});

test("the x range's ends are written beneath the baseline and the scale's to its left", () => {
  const asked = [];
  const typeset = fixedTypeset();
  const report = shownAt(1, FIXTURE.scene, (input) => {
    if (Object.hasOwn(input, "label")) asked.push(input.label);
    return typeset(input);
  });
  for (const written of ["4.5", "8", "0", "400"]) assert.ok(asked.includes(written), written);
  const boxes = binsOf(report, "means").map((bin) => bin.box);
  const baseline = boxes[0].y + boxes[0].h;
  const glyphs = (part) =>
    [...report.surface.records]
      .filter(([id]) => id.startsWith(`means:${part}:`))
      .map(([, record]) => record);
  const [from, to, low, high] = ["from", "to", "low", "high"].map(glyphs);
  for (const record of [...from, ...to]) assert.ok(record.y > baseline, "an x end above its base");
  assert.ok(Math.min(...from.map((record) => record.x)) >= boxes[0].x - TOLERANCE);
  assert.ok(Math.max(...to.map((record) => record.x)) <= boxes.at(-1).x + boxes.at(-1).w);
  for (const record of [...low, ...high]) assert.ok(record.x < boxes[0].x, "a count end inside");
});

test("without a range the scale runs from 0 to the tallest bin", () => {
  const scene = structuredClone(FIXTURE.scene);
  delete scene.objects.find((object) => object.name === "means").settings.range;
  const unranged = binsOf(shownAt(1, scene), "means").map((bin) => bin.box);
  const ranged = binsOf(shownAt(1), "means").map((bin) => bin.box);
  const tallest = unranged[3];
  assert.ok(tallest.h > ranged[3].h);
  for (const box of unranged) assert.ok(box.y >= tallest.y - TOLERANCE);
});

test("each range and scale end reaches the labels as text, around its own ink", () => {
  const read = shownTexts({ scene: FIXTURE.scene, name: "means", theme: THEME });
  assert.equal(read.boxes.length, 4);
  assert.ok(read.glyphs > 0);
  assert.equal(read.stray, 0);
  for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
});
