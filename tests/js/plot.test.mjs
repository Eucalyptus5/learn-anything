import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { raised } from "../../client/motion/descent.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import {
  fixedTypeset,
  inkedBox,
  manualClock,
  recordingSurface,
  shownTexts,
} from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/plot.json");
const DESCENT = read("./fixtures/scenes/descent.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const [TICK] = THEME.spacing;
const STEPS = FIXTURE.scene.steps.length;
const { names: NAMES, colors: COLORS, numbers: NUMBERS } = FIXTURE.expected;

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
  const loaded = runtime.load({ scene_id: "plot", version: 1, data: scene });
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

function shownAt(n, scene = FIXTURE.scene) {
  const { clock, runtime, surface } = mount(scene);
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

function spans(name) {
  const { x, y } = FIXTURE.scene.objects.find((object) => object.name === name).settings;
  return { x, y };
}

function owned(surface, prefix) {
  return [...surface.records].filter(([id]) => id.startsWith(prefix));
}

function glyphBoxes(surface, prefix) {
  const groups = new Map();
  for (const [id, record] of owned(surface, prefix)) {
    if (record.kind !== "glyph") continue;
    const stem = id.split(":").slice(0, 2).join(":");
    groups.set(stem, [...(groups.get(stem) ?? []), record]);
  }
  return groups;
}

function grown(box, by) {
  return { x: box.x - by, y: box.y - by, w: box.w + 2 * by, h: box.h + 2 * by };
}

function overlapping(a, b) {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

// Each labelled plot's legend row: its stroke and the ink box of its label's glyphs.
function legendRows(surface) {
  return Object.keys(COLORS).map((name) => {
    const records = owned(surface, `${name}:legend:`);
    const swatch = records.find(([id]) => id === `${name}:legend:swatch`)?.[1];
    const glyphs = records.filter(([, record]) => record.kind === "glyph").map(([, r]) => r);
    return { name, swatch, glyphs, ink: glyphs.length === 0 ? null : inkedBox(glyphs) };
  });
}

function crossesBox([[x1, y1], [x2, y2]], box) {
  if (Math.abs(x1 - x2) <= 1e-9) {
    const [low, high] = [Math.min(y1, y2), Math.max(y1, y2)];
    return x1 > box.x && x1 < box.x + box.w && high > box.y && low < box.y + box.h;
  }
  const [low, high] = [Math.min(x1, x2), Math.max(x1, x2)];
  return y1 > box.y && y1 < box.y + box.h && high > box.x && low < box.x + box.w;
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

test("named axes and their legend fill their box, each range with a unit of its own", () => {
  const report = shownAt(STEPS);
  for (const name of Object.keys(NAMES)) {
    const frame = report.positions.axes[name];
    const box = report.objects.find((object) => object.name === name).box;
    const { x, y } = spans(name);
    const [left, top] = stage(frame, [x.low, y.high]);
    const [right, bottom] = stage(frame, [x.high, y.low]);
    assert.ok(left >= box.x - TOLERANCE && right <= box.x + box.w + TOLERANCE, name);
    assert.ok(top >= box.y - TOLERANCE && bottom <= box.y + box.h + TOLERANCE, name);
    const keys = legendRows(report.surface).map(({ ink }) => ink.x + ink.w);
    const reach = Math.max(right, ...keys) - left;
    assert.ok(reach >= 0.8 * box.w, `${name} and its legend are ${reach} of ${box.w} wide`);
    assert.ok(right - left >= 0.7 * box.w, `${name} is ${right - left} of ${box.w} wide`);
    assert.ok(bottom - top >= 0.75 * box.h, `${name} is ${bottom - top} of ${box.h} tall`);
    const ratio = (x.high - x.low) / (y.high - y.low);
    const shape = (right - left) / (bottom - top);
    assert.ok(Math.abs(shape - ratio) > 0.5, `${name} kept the ranges' shape`);
  }
});

test("named axes number every tick and rule a faint grid line at each one but the axes'", () => {
  const report = shownAt(STEPS);
  for (const name of Object.keys(NAMES)) {
    const frame = report.positions.axes[name];
    const { x, y } = spans(name);
    const ticks = (axis) => owned(report.surface, `${name}:${axis}tick:`).length;
    // Both axes cross at zero, so one 0 at the corner numbers both of their zero ticks.
    assert.equal(ticks("x") - 1 + ticks("y") - 1 + 1, NUMBERS[name], `${name}'s ticks`);
    const read = shownTexts({ scene: FIXTURE.scene, name, theme: THEME });
    assert.equal(read.boxes.length, NUMBERS[name] + 2, `${name}'s numbers and names`);
    assert.equal(read.stray, 0);
    for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
    const grid = (axis) =>
      owned(report.surface, `${name}:${axis}grid:`).map(([, record]) => {
        assert.equal(record.role, "muted");
        assert.ok(record.opacity < 1, `${name}'s grid is faint`);
        return record.points.map((point) => units(frame, point));
      });
    const down = new Set(grid("x").map(([[at]]) => Math.round(at * 1000) / 1000));
    const across = new Set(grid("y").map(([[, at]]) => Math.round(at * 1000) / 1000));
    assert.equal(down.size, ticks("x") - 1, `${name}'s lines down at ${[...down]}`);
    assert.equal(across.size, ticks("y") - 1, `${name}'s lines across at ${[...across]}`);
    for (const at of down) assert.ok(at >= x.low && at <= x.high && at !== 0, `${at}`);
    for (const at of across) assert.ok(at >= y.low && at <= y.high && at !== 0, `${at}`);
  }
});

test("a grid line stops a tick's length short of every number and name its axes write", () => {
  const report = shownAt(STEPS);
  for (const name of Object.keys(NAMES)) {
    const read = shownTexts({ scene: FIXTURE.scene, name, theme: THEME });
    const lines = ["xgrid", "ygrid"].flatMap((part) => owned(report.surface, `${name}:${part}:`));
    assert.ok(lines.length > 0);
    for (const [id, record] of lines) {
      for (const box of read.boxes) {
        const clear = grown(box, TICK - 1e-6);
        assert.ok(!crossesBox(record.points, clear), `${id} runs into ${JSON.stringify(box)}`);
      }
    }
  }
});

test("each axis name is written outside the frame, past the end of its axis line", () => {
  const report = shownAt(STEPS);
  for (const [name, [across, up]] of Object.entries(NAMES)) {
    const frame = report.positions.axes[name];
    const box = report.objects.find((object) => object.name === name).box;
    const { x, y } = spans(name);
    const [right] = stage(frame, [x.high, 0]);
    const [, top] = stage(frame, [0, y.high]);
    const written = glyphBoxes(report.surface, `${name}:`);
    const xname = written.get(`${name}:xname`);
    const yname = written.get(`${name}:yname`);
    assert.equal(xname.length, across.length);
    assert.equal(yname.length, up.length);
    for (const record of xname) assert.ok(record.x > right, `${name}'s x name at ${record.x}`);
    for (const record of yname) assert.ok(record.y < top, `${name}'s y name at ${record.y}`);
    for (const record of [...xname, ...yname]) {
      assert.ok(record.x >= box.x && record.x <= box.x + box.w, `${name}'s name leaves its box`);
      assert.ok(record.y >= box.y && record.y <= box.y + box.h, `${name}'s name leaves its box`);
    }
  }
});

test("uncoloured curves on named axes take theme colours in turn, as do their legend rows", () => {
  const report = shownAt(STEPS);
  for (const [name, role] of Object.entries(COLORS)) {
    const curves = owned(report.surface, `${name}:curve:`);
    assert.ok(curves.length > 0, name);
    for (const [, record] of curves) assert.equal(record.role, role, name);
    const row = owned(report.surface, `${name}:legend:`);
    assert.ok(row.length > 1, `${name} has a legend row`);
    for (const [, record] of row) assert.equal(record.role, role, `${name}'s legend row`);
  }
});

test("every curve label on named axes is a row of one legend, each part on one edge", () => {
  const report = shownAt(STEPS);
  const frame = report.positions.axes.ax;
  const box = report.objects.find((object) => object.name === "ax").box;
  const { x, y } = spans("ax");
  const [right, top] = stage(frame, [x.high, y.high]);
  const rows = legendRows(report.surface);
  const solved = new Set(report.labels.map((label) => label.text));
  for (const { name, swatch, ink } of rows) {
    const text = FIXTURE.scene.objects.find((object) => object.name === name).settings.label.text;
    assert.ok(!solved.has(text), `${name}'s label is placed beside its curve`);
    assert.ok(swatch !== undefined && ink !== null, `${name} has no legend row`);
    const [[from, level], [to, again]] = swatch.points;
    assert.equal(level, again, `${name}'s stroke is level`);
    assert.ok(from > right, `${name}'s row starts inside the frame`);
    assert.ok(level > ink.y && level < ink.y + ink.h, `${name}'s stroke misses its label`);
    assert.ok(ink.x >= to, `${name}'s label sits on its stroke`);
    assert.ok(ink.x + ink.w <= box.x + box.w + TOLERANCE, `${name}'s row leaves the box`);
  }
  const lefts = (pick) => new Set(rows.map((row) => Math.round(pick(row) * 1000) / 1000));
  assert.equal(lefts(({ swatch }) => swatch.points[0][0]).size, 1, "strokes start apart");
  assert.equal(lefts(({ glyphs }) => Math.min(...glyphs.map((g) => g.x))).size, 1, "labels apart");
  assert.ok(Math.abs(rows[0].ink.y - top) <= TICK, "the legend does not start level with the top");
  for (const [n, row] of rows.entries()) {
    for (const other of rows.slice(n + 1)) {
      assert.ok(row.ink.y + row.ink.h <= other.ink.y, `${row.name} and ${other.name} overlap`);
    }
  }
});

test("a curve's legend row writes on with the curve", () => {
  const before = legendRows(shownAt(1).surface);
  for (const row of before) assert.equal(row.ink, null, `${row.name} shows before it is drawn`);
  const [f, g] = legendRows(shownAt(2).surface);
  assert.ok(f.ink !== null && g.ink === null);
});

test("the legend drops to the foot of the frame when the x name sits by its top", () => {
  const scene = structuredClone(FIXTURE.scene);
  const ax = scene.objects.find((object) => object.name === "ax");
  ax.settings.y = { high: 0.0, kind: "span", low: -9.0 };
  const report = shownAt(STEPS, scene);
  const xname = inkedBox(glyphBoxes(report.surface, "ax:").get("ax:xname"));
  const rows = legendRows(report.surface);
  for (const { name, ink } of rows) {
    assert.ok(!overlapping(grown(ink, TICK / 2), xname), `${name}'s row meets the x name`);
  }
  const frame = report.positions.axes.ax;
  const [, bottom] = stage(frame, [0, -9]);
  const last = rows.at(-1).ink;
  assert.ok(Math.abs(last.y + last.h - bottom) <= TICK, "the legend is not at the frame's foot");
});

test("a caret in a curve label raises what follows as an exponent", () => {
  const text = (value) => ({ kind: "text", style: "text", text: value });
  const up = (base, sup) => ({ kind: "scripts", base: text(base), sup: text(sup) });
  assert.deepEqual(raised("y = x + 2"), { label: "y = x + 2" });
  assert.deepEqual(raised("y = x^2"), { kind: "row", items: [text("y = "), up("x", "2")] });
  assert.deepEqual(raised("2^x"), { kind: "row", items: [up("2", "x")] });
  assert.deepEqual(raised("h = 45 - 4.9 t^2"), {
    kind: "row",
    items: [text("h = 45 - 4.9 "), up("t", "2")],
  });
  assert.deepEqual(raised("e^{-x} + 1"), { kind: "row", items: [up("e", "-x"), text(" + 1")] });
  assert.deepEqual(raised("x^10 m"), { kind: "row", items: [up("x", "10"), text(" m")] });
  assert.deepEqual(raised("a ^ b"), { label: "a ^ b" });
  const [f] = legendRows(shownAt(STEPS).surface);
  assert.equal(f.glyphs.length, "y=x2".length, "the caret is written");
});

test("a given colour is kept and the others skip it", () => {
  for (const [given, expected] of [
    ["accent", "highlight"],
    ["highlight", "accent"],
  ]) {
    const scene = structuredClone(FIXTURE.scene);
    const f = scene.objects.find((object) => object.name === "f");
    f.settings.color = { index: null, kind: "ref", name: given };
    const report = shownAt(STEPS, scene);
    for (const [, record] of owned(report.surface, "f:curve:")) assert.equal(record.role, given);
    const curves = owned(report.surface, "g:curve:");
    assert.ok(curves.length > 0);
    for (const [, record] of curves) assert.equal(record.role, expected, `f given ${given}`);
  }
});

test("labels on named axes keep clear of the grid lines", () => {
  const report = shownAt(STEPS);
  const lines = [...report.surface.records]
    .filter(([id]) => /:(xgrid|ygrid):\d+$/.test(id))
    .map(([, record]) => record.points);
  assert.ok(report.labels.length >= 2, JSON.stringify(report.labels));
  for (const label of report.labels) {
    for (const points of lines) {
      assert.ok(!crossesBox(points, label.box), `"${label.text}" sits on a grid line`);
    }
  }
});

test("unnamed axes keep their curves primary and draw no grid", () => {
  const report = shownAt(1, DESCENT.scene);
  assert.equal(owned(report.surface, "ax:xgrid:").length, 0);
  assert.equal(owned(report.surface, "ax:ygrid:").length, 0);
  const shown = shownAt(DESCENT.scene.steps.length, DESCENT.scene);
  const curves = owned(shown.surface, "f:curve:");
  assert.ok(curves.length > 0);
  for (const [, record] of curves) assert.equal(record.role, "primary");
  const [sx, sy] = shown.positions.axes.ax.scale;
  assert.ok(Math.abs(sx - sy) < 1e-9, `${sx} and ${sy}`);
});
