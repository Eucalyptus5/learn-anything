import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, inkedBox, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const LAYERS = read("./fixtures/scenes/layers.json");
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

function loaded(data = LAYERS.scene) {
  const mounted = mount();
  fired(mounted.runtime.load({ scene_id: "layers", version: 1, data }));
  return mounted;
}

function strata(report) {
  return report.objects.filter((object) => object.kind === "layer");
}

function drawn(data, n) {
  const { runtime, surface, clock } = loaded(data);
  fired(runtime.show(n));
  clock.advance(FRAME);
  return { report: runtime.probe(), records: surface.records };
}

function ink(records, prefix) {
  const glyphs = [...records]
    .filter(([id, record]) => id.startsWith(prefix) && record.kind === "glyph")
    .map(([, record]) => record);
  return glyphs.length === 0 ? null : inkedBox(glyphs);
}

function ref(name) {
  return { kind: "ref", name, index: null };
}

function relaid(change) {
  const data = structuredClone(LAYERS.scene);
  change(data.objects.find((object) => object.name === "earth").settings);
  return data;
}

const BANDS = relaid((settings) => {
  delete settings.value;
  settings.items.items = settings.items.items.map(({ items: [word] }) => ref(word.name));
});

const STRATA = relaid((settings) => {
  delete settings.value;
  settings.items.items = [
    ["crust", 2],
    ["mantle", 30],
    ["outer_core", 12],
    ["inner_core", 40],
  ].map(([name, value]) => ({ kind: "tuple", items: [ref(name), { kind: "number", value }] }));
});

test("show of each layers step equals playing up to it, dials, layers and positions alike", () => {
  const shown = loaded();
  const played = loaded();
  for (let n = 1; n <= LAYERS.scene.steps.length; n += 1) {
    fired(played.runtime.play(n));
    const end = settle(played.clock, played.runtime);
    const report = fired(shown.runtime.show(n)).report;
    within(end.dials, report.dials, `step ${n} dials`);
    within(end, report, `step ${n}`);
    assert.deepEqual(strata(report).map((layer) => layer.name), LAYERS.expected.parts);
    assert.deepEqual(report.positions, { axes: {}, points: {}, segments: {}, curves: {} });
  }
});

test("each ring is as thick as its share of the thicknesses, all round one centre", () => {
  const { report } = drawn(LAYERS.scene, 1);
  assert.equal(report.failed, null);
  const boxes = strata(report).map((layer) => layer.box);
  const centre = [boxes[0].x + boxes[0].w / 2, boxes[0].y + boxes[0].h / 2];
  const total = LAYERS.expected.thick.reduce((sum, each) => sum + each, 0);
  const radii = [...boxes.map((box) => box.w / 2), 0];
  boxes.forEach((box, i) => {
    assert.ok(Math.abs(box.w - box.h) <= TOLERANCE, `${i} is not round`);
    assert.ok(Math.abs(box.x + box.w / 2 - centre[0]) <= TOLERANCE, `${i} is off centre`);
    assert.ok(Math.abs(box.y + box.h / 2 - centre[1]) <= TOLERANCE, `${i} is off centre`);
    const share = (radii[i] - radii[i + 1]) / radii[0];
    assert.ok(Math.abs(share - LAYERS.expected.thick[i] / total) <= 1e-6, `${i}: ${share}`);
  });
});

test("rings list each name and note down one column to their right, outside layer first", () => {
  const { report, records } = drawn(LAYERS.scene, 1);
  const outer = strata(report)[0].box;
  const names = LAYERS.expected.parts.map((_, i) => ink(records, `earth:name:${i}:`));
  const notes = LAYERS.expected.parts.map((_, i) => ink(records, `earth:note:${i}:`));
  const left = names[0].x;
  names.forEach((name, i) => {
    assert.ok(name.x > outer.x + outer.w, `${i} sits on the rings`);
    assert.ok(Math.abs(name.x - left) <= TOLERANCE, `${i} leaves the column`);
    assert.ok(notes[i].x > name.x + name.w, `${i}'s note is not after its name`);
    assert.ok(Math.abs(notes[i].y - name.y) <= TOLERANCE, `${i}'s note leaves its row`);
    if (i > 0) assert.ok(name.y >= names[i - 1].y + names[i - 1].h, `${i} overlaps the row above`);
  });
});

test("each ring's line runs straight out from the centre, mid-ring to just before its name", () => {
  const { report, records } = drawn(LAYERS.scene, 1);
  const boxes = strata(report).map((layer) => layer.box);
  const centre = [boxes[0].x + boxes[0].w / 2, boxes[0].y + boxes[0].h / 2];
  const radii = [...boxes.map((box) => box.w / 2), 0];
  boxes.forEach((_, i) => {
    const [from, to] = records.get(`earth:leader:${i}`).points;
    const out = Math.hypot(from[0] - centre[0], from[1] - centre[1]);
    const middle = (radii[i] + radii[i + 1]) / 2;
    assert.ok(Math.abs(out - middle) <= TOLERANCE, `${i} starts off mid-ring`);
    const cross =
      (from[0] - centre[0]) * (to[1] - centre[1]) - (from[1] - centre[1]) * (to[0] - centre[0]);
    const reach = Math.hypot(to[0] - centre[0], to[1] - centre[1]);
    assert.ok(Math.abs(cross / reach) <= TOLERANCE, `${i} does not run from the centre`);
    const name = ink(records, `earth:name:${i}:`);
    assert.ok(to[0] < name.x, `${i} runs into its name`);
    assert.ok(to[1] > name.y && to[1] < name.y + name.h, `${i} misses its row`);
  });
});

test("each ring's line is inked in primary, so it shows across the rings it crosses", () => {
  const { records } = drawn(LAYERS.scene, 1);
  const shades = LAYERS.expected.parts.map((_, i) => records.get(`earth:fill:${i}`).role);
  assert.ok(shades.includes("muted"), "no ring is shaded muted");
  LAYERS.expected.parts.forEach((_, i) => {
    const line = records.get(`earth:leader:${i}`);
    assert.equal(line.role, "primary", `${i}'s line is ${line.role}`);
    assert.equal(line.opacity, 1);
  });
  const band = drawn(STRATA, 1).records.get("earth:leader:0");
  assert.equal(band.role, "muted", "a band's line runs on paper and stays muted");
});

function lit(records, i) {
  return [...records]
    .filter(([id]) => id.startsWith(`earth:visit:${i}:`))
    .some(([, record]) => record.opacity > 0 && record.progress > 0);
}

test("visit marks the visited ring and no other", () => {
  const before = drawn(LAYERS.scene, 1).records;
  LAYERS.expected.parts.forEach((_, i) => assert.equal(lit(before, i), false, `${i} before`));
  const after = drawn(LAYERS.scene, 2).records;
  const visited = LAYERS.expected.parts.indexOf(`earth.${LAYERS.expected.visited}`);
  LAYERS.expected.parts.forEach((_, i) => assert.equal(lit(after, i), i === visited, `${i}`));
});

test("bands with no thickness are equally thick, each holding its name centred inside it", () => {
  const { report, records } = drawn(BANDS, 1);
  assert.equal(report.failed, null);
  const boxes = strata(report).map((layer) => layer.box);
  boxes.forEach((box, i) => {
    assert.ok(Math.abs(box.h - boxes[0].h) <= TOLERANCE, `${i} is not as thick as the first`);
    if (i > 0) assert.ok(Math.abs(box.y - (boxes[i - 1].y + boxes[i - 1].h)) <= TOLERANCE);
    const name = ink(records, `earth:name:${i}:`);
    assert.ok(name.x > box.x && name.x + name.w < box.x + box.w, `${i} leaves its band`);
    assert.ok(name.y > box.y && name.y + name.h < box.y + box.h, `${i} leaves its band`);
    assert.ok(Math.abs(name.x + name.w / 2 - (box.x + box.w / 2)) <= 1, `${i} is off centre`);
    assert.equal(records.has(`earth:leader:${i}`), false);
  });
  assert.deepEqual(
    report.labels.map((label) => [label.owner, label.text]),
    [["earth", "inside the Earth"]],
  );
});

test("a band too thin for its name has it just right of the band, with a line back to it", () => {
  const { report, records } = drawn(STRATA, 1);
  assert.equal(report.failed, null);
  const whole = report.objects.find((object) => object.name === "earth").box;
  const boxes = strata(report).map((layer) => layer.box);
  assert.ok(Math.abs(boxes[0].h / boxes[3].h - 2 / 40) <= 1e-6);
  const thin = ink(records, "earth:name:0:");
  const right = boxes[0].x + boxes[0].w;
  assert.ok(thin.x > right, "the thin band's name sits in the band");
  assert.ok(thin.x <= right + THEME.spacing[3], "the thin band's name floats away");
  assert.ok(thin.x + thin.w <= whole.x + whole.w + TOLERANCE, "the name leaves the box");
  const [from, to] = records.get("earth:leader:0").points;
  assert.ok(Math.abs(from[0] - right) <= TOLERANCE);
  assert.ok(Math.abs(from[1] - (boxes[0].y + boxes[0].h / 2)) <= TOLERANCE);
  assert.ok(to[0] < thin.x && to[1] > thin.y && to[1] < thin.y + thin.h);
  const wide = ink(records, "earth:name:3:");
  assert.ok(wide.x > boxes[3].x && wide.x + wide.w < right, "a thick band's name left it");
});

test("eight layers each get their own band, and the names beside them never overlap", () => {
  const data = relaid((settings) => {
    delete settings.value;
    settings.items.items = [1, 1, 1, 1, 1, 1, 1, 30].map((value, n) => ({
      kind: "tuple",
      items: [ref(`stratum${n}`), { kind: "number", value }],
    }));
  });
  data.steps = data.steps.slice(0, 1);
  const { report, records } = drawn(data, 1);
  assert.equal(report.failed, null);
  const boxes = strata(report).map((layer) => layer.box);
  assert.equal(boxes.length, 8);
  boxes.slice(1).forEach((box, n) => assert.ok(box.y >= boxes[n].y + boxes[n].h - TOLERANCE));
  const names = boxes.map((_, i) => ink(records, `earth:name:${i}:`));
  names.slice(1).forEach((name, n) => {
    const above = names[n];
    const apart = name.y >= above.y + above.h || name.x >= above.x + above.w;
    assert.ok(apart || name.x + name.w <= above.x, `${n + 1} overlaps ${n}`);
  });
});

test("the caption keeps clear of the layers", () => {
  for (const data of [LAYERS.scene, BANDS]) {
    const { report } = drawn(data, 1);
    const lowest = Math.max(...strata(report).map(({ box }) => box.y + box.h));
    const [caption] = report.labels;
    assert.ok(caption.box.y - lowest >= THEME.spacing[1], `${caption.box.y}`);
  }
});

test("each layer's name and note reach the labels as text, around their own ink", () => {
  for (const scene of [LAYERS.scene, BANDS]) {
    const read = shownTexts({ scene, name: "earth", theme: THEME });
    const notes = scene === BANDS ? 0 : LAYERS.expected.notes.length;
    assert.equal(read.boxes.length, LAYERS.expected.names.length + notes);
    assert.ok(read.glyphs > 0);
    assert.equal(read.stray, 0);
    for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
  }
});
