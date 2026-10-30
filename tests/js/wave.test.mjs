import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { DESCENT } from "../../client/motion/descent.mjs";
import { createGlyphCache } from "../../client/motion/glyphs.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/wave.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { marked: MARKED, time: TIMES } = FIXTURE.expected;

function mount(scene) {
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
  const loaded = runtime.load({ scene_id: "wave", version: 1, data: scene });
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
  const mounted = mount(FIXTURE.scene);
  let report = null;
  for (let step = 1; step <= n; step += 1) report = settled(mounted, mounted.runtime.play(step));
  return { ...report, surface: mounted.surface };
}

function shownAt(n) {
  const { clock, runtime, surface } = mount(FIXTURE.scene);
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

const FRAMED = { origin: [100, 500], scale: [100, 100] };
const SPAN = (low, high) => ({ kind: "span", low, high });
const NUMBER = (value) => ({ kind: "number", value });
const REF = (name) => ({ kind: "ref", name });

function axes(name, x, y) {
  return { name, kind: "axes", settings: { x: SPAN(...x), y: SPAN(...y) } };
}

function waveObject(name, settings, form) {
  const value = form === undefined ? {} : { value: { kind: "text", text: form } };
  return { name, kind: "wave", settings: { on: REF("ax"), ...value, ...settings } };
}

function drawWith(objects, values = {}) {
  const named = new Map(objects.map((object) => [object.name, object]));
  const ctx = {
    theme: THEME,
    values,
    env: values,
    glyphs: createGlyphCache(fixedTypeset()),
    objects: named,
    positions: { axes: { ax: FRAMED, low: FRAMED } },
  };
  return (name) => DESCENT.wave.draw(named.get(name), ctx);
}

function heightAt(points, x) {
  const at = FRAMED.origin[0] + FRAMED.scale[0] * x;
  const k = points.findIndex(([px], n) => n > 0 && px >= at - 1e-9);
  assert.ok(k > 0, `no samples around x = ${x}`);
  const [[x0, y0], [x1, y1]] = [points[k - 1], points[k]];
  const y = y0 + ((y1 - y0) * (at - x0)) / (x1 - x0);
  return (FRAMED.origin[1] - y) / FRAMED.scale[1];
}

function ids(drawn) {
  return drawn.records.map(({ id }) => id);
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

test("each step leaves the time dial where the script turns it", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const report = playedTo(n);
    within(report.dials.t, TIMES[n - 1], `step ${n} time`);
    assert.ok(Object.hasOwn(report.positions.curves, MARKED), `step ${n}: ${MARKED} is traced`);
  }
});

test("a travelling wave moves on by its rate times the time", () => {
  const settings = {
    amplitude: NUMBER(1),
    wavelength: NUMBER(4),
    rate: NUMBER(2),
    at: REF("t"),
  };
  const objects = [axes("ax", [0, 12], [-2, 2]), waveObject("w", settings)];
  const before = drawWith(objects, { t: 0 })("w").records[0].record.points;
  const after = drawWith(objects, { t: 0.5 })("w").records[0].record.points;
  for (const x of [2, 4.5, 7, 11.5]) within(heightAt(after, x), heightAt(before, x - 1), `x = ${x}`);
  within(heightAt(before, 1), 1, "the crest at a quarter wavelength");
  within(heightAt(after, 2), 1, "that crest a rate times a half later");
});

test("the first wave on its axes marks amplitude and wavelength, a second and a sum do not", () => {
  const objects = [
    axes("ax", [0, 12], [-2, 2]),
    waveObject("a", { amplitude: NUMBER(1), wavelength: NUMBER(4) }),
    waveObject("b", { amplitude: NUMBER(0.5), wavelength: NUMBER(3) }),
    waveObject("s", { from: { kind: "list", items: [REF("a"), REF("b")] } }),
  ];
  const draw = drawWith(objects);
  const first = ids(draw("a"));
  assert.ok(first.includes("a:wavelength:brace"), "a has no wavelength brace");
  assert.ok(first.includes("a:amplitude:brace"), "a has no amplitude brace");
  assert.deepEqual(Object.keys(draw("a").positions.marks.a), ["lines", "numerals"]);
  for (const name of ["b", "s"]) {
    assert.ok(!ids(draw(name)).some((id) => id.includes(":brace")), `${name} draws a brace`);
  }
  const wavelength = draw("a").records.find(({ id }) => id === "a:wavelength:brace").record;
  const xs = wavelength.points.map(([x]) => x);
  within((Math.max(...xs) - Math.min(...xs)) / FRAMED.scale[0], 4, "the brace spans 4");
  within(Math.min(...xs), FRAMED.origin[0] + FRAMED.scale[0] * 5, "it starts on the crest at 5");
});

test("a sum is its parts added at every x", () => {
  const objects = [
    axes("ax", [0, 12], [-2, 2]),
    waveObject("a", { amplitude: NUMBER(0.5), wavelength: NUMBER(2) }),
    waveObject("b", { amplitude: NUMBER(0.5), wavelength: NUMBER(2.2) }),
    waveObject("s", { from: { kind: "list", items: [REF("a"), REF("b")] } }),
  ];
  const draw = drawWith(objects);
  const [a, b, s] = ["a", "b", "s"].map((name) => draw(name).records[0].record.points);
  for (const x of [0, 1.5, 3, 6, 11]) {
    within(heightAt(s, x), heightAt(a, x) + heightAt(b, x), `x = ${x}`);
  }
});

test("a standing wave's nodes stay at rest and its ends never move", () => {
  const settings = { amplitude: NUMBER(1), wavelength: NUMBER(4), rate: NUMBER(4), at: REF("t") };
  const objects = [axes("ax", [0, 8], [-2, 2]), waveObject("g", settings, "standing")];
  for (const t of [0, 0.3, 0.5, 0.8]) {
    const drawn = drawWith(objects, { t })("g");
    const curve = drawn.records[0].record.points;
    for (const x of [0, 2, 4, 6, 8]) within(heightAt(curve, x), 0, `t = ${t}, x = ${x}`);
    const nodes = drawn.records.filter(({ id }) => id.startsWith("g:node:"));
    assert.equal(nodes.length, 5, `t = ${t}`);
    for (const { record } of nodes) within(record.at[1], FRAMED.origin[1], "a node on y = 0");
    assert.ok(!ids(drawn).some((id) => id.includes(":brace")), "a standing wave draws a brace");
  }
});

test("a longitudinal wave's dots keep their order and stay inside the x range", () => {
  const settings = { amplitude: NUMBER(0.6), wavelength: NUMBER(4), at: REF("t") };
  const objects = [axes("ax", [0, 12], [-2, 2]), waveObject("s", settings, "longitudinal")];
  for (const t of [0, 0.7, 1.9, 3.2]) {
    const drawn = drawWith(objects, { t })("s");
    const row = drawn.records
      .filter(({ id }) => id.startsWith("s:dot:0:"))
      .map(({ record }) => record.at[0]);
    assert.ok(row.length > 10, `t = ${t}: ${row.length} dots`);
    for (let i = 1; i < row.length; i += 1) assert.ok(row[i] > row[i - 1], `t = ${t}: dot ${i}`);
    assert.ok(row[0] >= FRAMED.origin[0], `t = ${t}: a dot leaves the left end`);
    assert.ok(row.at(-1) <= FRAMED.origin[0] + 1200, `t = ${t}: a dot leaves the right end`);
    assert.ok(ids(drawn).includes("s:wavelength:brace"), `t = ${t}: no wavelength brace`);
    assert.ok(!ids(drawn).includes("s:amplitude:brace"), `t = ${t}: an amplitude brace`);
  }
});

test("a damped wave's crests shrink by e over every one over its damping", () => {
  const settings = { amplitude: NUMBER(1), wavelength: NUMBER(2), damping: NUMBER(0.25) };
  const objects = [axes("ax", [0, 8], [-2, 2]), waveObject("w", settings)];
  const curve = drawWith(objects)("w").records[0].record.points;
  within(heightAt(curve, 4.5) / heightAt(curve, 0.5), Math.exp(-1), "four along, e times lower");
});

test("the marks fade as they near the next crest instead of jumping", () => {
  const settings = { amplitude: NUMBER(1), wavelength: NUMBER(4), at: REF("t") };
  const objects = [axes("ax", [0, 12], [-2, 2]), waveObject("w", settings)];
  const opacity = (t) => {
    const found = drawWith(objects, { t })("w").records.find(({ id }) => id === "w:wavelength:brace");
    return found === undefined ? 0 : found.record.opacity;
  };
  assert.equal(opacity(0), 1);
  assert.ok(opacity(1.95) < 0.5, `just before the hand-on it reads ${opacity(1.95)}`);
  assert.ok(opacity(2.05) < 0.5, `just after the hand-on it reads ${opacity(2.05)}`);
  assert.equal(opacity(4), 1);
});
