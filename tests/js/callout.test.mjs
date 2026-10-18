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
const FIXTURE = read("./fixtures/scenes/callout.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { aims: AIMS, notes: NOTES } = FIXTURE.expected;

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
  const loaded = runtime.load({ scene_id: "callout", version: 1, data: scene });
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

function framed(surface, name) {
  const xs = surface.records.get(`${name}:frame`).points.map(([x]) => x);
  const ys = surface.records.get(`${name}:frame`).points.map(([, y]) => y);
  const [x, y] = [Math.min(...xs), Math.min(...ys)];
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

function onEdge([x, y], box, path) {
  const right = box.x + box.w;
  const bottom = box.y + box.h;
  const inside = x >= box.x - TOLERANCE && x <= right + TOLERANCE;
  const between = y >= box.y - TOLERANCE && y <= bottom + TOLERANCE;
  const edge = [box.x - x, x - right, box.y - y, y - bottom].some(
    (gap) => Math.abs(gap) <= TOLERANCE,
  );
  assert.ok(inside && between && edge, `${path}: ${x}, ${y} is not on the edge of its target`);
}

function boxOf(report, name) {
  return report.objects.find((object) => object.name === name).box;
}

function aimedAt(change) {
  const scene = structuredClone(FIXTURE.scene);
  change(scene.objects.find((object) => object.name === "best").settings);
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

test("a callout's arrow runs from its note to the part it names", () => {
  for (const report of [playedTo(STEPS), shownAt(STEPS)]) {
    for (const [name, part] of Object.entries(AIMS)) {
      const target = boxOf(report, part);
      const note = framed(report.surface, name);
      const [tip] = report.surface.records.get(`${name}:arrow:head`).points;
      const [tail] = report.surface.records.get(`${name}:arrow:shaft`).points;
      onEdge(tip, target, `${name}'s tip`);
      onEdge(tail, note, `${name}'s tail`);
      assert.ok(note.y + note.h < target.y, `${name}'s note sits above ${part}`);
      const glyphs = [...report.surface.records.keys()].filter((id) => id.startsWith(`${name}:g:`));
      assert.equal(glyphs.length, NOTES[name].replaceAll(" ", "").length);
    }
  }
});

test("without at the arrow lands on the whole target, and at moves it to another part", () => {
  const whole = playedTo(STEPS, aimedAt((settings) => delete settings.at));
  const [tip] = whole.surface.records.get("best:arrow:head").points;
  onEdge(tip, boxOf(whole, "gains"), "the whole bars");
  const other = playedTo(
    STEPS,
    aimedAt((settings) => Object.assign(settings.at, { text: "split_a" })),
  );
  const [aimed] = other.surface.records.get("best:arrow:head").points;
  onEdge(aimed, boxOf(other, "gains.split_a"), "split_a");
});

test("a note with no room on its side takes the next side that clears its target", () => {
  const report = playedTo(
    STEPS,
    aimedAt((settings) => {
      settings.at.text = "split_a";
      settings.side.name = "left";
    }),
  );
  const note = framed(report.surface, "best");
  const target = boxOf(report, "gains.split_a");
  const region = report.regions.find(({ name }) => name === "stage").box;
  assert.ok(note.x >= region.x - TOLERANCE, "the note stays inside its region");
  assert.ok(note.y + note.h < target.y, "the note moves above the bar it could not sit left of");
  const [tip] = report.surface.records.get("best:arrow:head").points;
  onEdge(tip, target, "split_a");
});

test("draw strokes the arrow from the note toward its target and writes the note", () => {
  const mounted = mount();
  settled(mounted, mounted.runtime.play(1));
  settled(mounted, mounted.runtime.play(2));
  assert.equal(mounted.surface.records.has("best:frame"), false, "an undrawn note shows nothing");
  const fired = mounted.runtime.play(3);
  assert.equal(fired.outcome, "fired", JSON.stringify(fired).slice(0, 400));
  const total = NOTES.best.replaceAll(" ", "").length;
  let partway = 0;
  for (let frames = 0; ; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    mounted.clock.advance(FRAME);
    const report = mounted.runtime.probe();
    if (report.settled) break;
    const drawn = report.dials["best.drawn"];
    if (drawn <= 0 || drawn >= 1) continue;
    const { records } = mounted.surface;
    const shaft = records.get("best:arrow:shaft");
    const [head] = records.get("best:arrow:head").points;
    const [tail, base] = shaft.points;
    const glyphs = [...records.keys()].filter((id) => id.startsWith("best:g:")).length;
    within(shaft.progress, drawn, "the shaft is stroked as far as the callout is drawn");
    const shaftLength = Math.hypot(base[0] - tail[0], base[1] - tail[1]);
    const point = Math.min(THEME.spacing[1], (shaftLength + THEME.spacing[1]) / 2);
    const reached = Math.hypot(head[0] - tail[0], head[1] - tail[1]);
    within(reached, shaft.progress * shaftLength + point, "the head rides the shaft's drawn end");
    if (glyphs > 0 && glyphs < total) partway += 1;
  }
  assert.ok(partway > 0, "the note was never seen part written");
});
