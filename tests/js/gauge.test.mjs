import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { DATA } from "../../client/motion/data.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/gauge.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { needles: NEEDLES, labels: LABELS } = FIXTURE.expected;
const EM = 1000;
const ADVANCE = 0.6;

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
  const loaded = runtime.load({ scene_id: "gauge", version: 1, data: scene });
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

// Degrees clockwise from straight up, in stage pixels where y grows downward.
function bearing([[x0, y0], [x1, y1]]) {
  return (Math.atan2(x1 - x0, y0 - y1) * 180) / Math.PI;
}

function expectedBearing(value, { low, high }) {
  return -120 + (240 * (value - low)) / (high - low);
}

function dial(name, value, low, high, owner) {
  return { name, value, low, high, by: null, live: false, owner };
}

function stage(verb, family, target, dialName, to) {
  return {
    verb,
    family,
    targets: [target],
    moves: [{ dial: dialName, to }],
    flourish: false,
    fit: "theme",
    duration_s: 0.9,
    ease: "enter",
    steps: 1,
    line: 3,
  };
}

// lr = dial 0.2 range 0..1, g = gauge reads lr range 0..1, step 1: draw g, step 2: turn lr to 0.8.
function turnedScene() {
  const props = ["drawn", "opacity", "highlight"].map((prop) => `g.${prop}`);
  const dials = [
    dial("lr", 0.2, 0, 1, null),
    dial("g.drawn", 0, 0, 1, "g"),
    dial("g.opacity", 1, 0, 1, "g"),
    dial("g.highlight", 0, 0, 1, "g"),
  ];
  const first = Object.fromEntries(dials.map(({ name, value }) => [name, value]));
  const drawn = { ...first, "g.drawn": 1 };
  return {
    format: "motion/1",
    board: "full",
    regions: ["stage"],
    keep: [],
    dials,
    objects: [
      {
        name: "g",
        kind: "gauge",
        region: "stage",
        major: true,
        pattern: null,
        line: 2,
        props,
        settings: {
          reads: { kind: "ref", name: "lr", index: null },
          range: { kind: "span", low: 0, high: 1 },
        },
      },
    ],
    steps: [
      { n: 1, stages: [[stage("draw", "enter", "g", "g.drawn", 1)]] },
      { n: 2, stages: [[stage("turn", "change", "lr", "lr", 0.8)]] },
    ],
    snapshots: [first, drawn, { ...drawn, lr: 0.8 }],
    experimental: false,
    custom: [],
  };
}

const BOX = { x: 100, y: 50, w: 400, h: 400 };

function drawn(settings, values = {}, box = BOX) {
  const object = { name: "g", kind: "gauge", region: "stage", settings };
  const typeset = fixedTypeset();
  const ctx = { theme: THEME, zoom: 1, values, env: {}, box, glyphs: { get: typeset } };
  const result = DATA.gauge.draw(object, ctx);
  assert.ok(!Object.hasOwn(result, "error"), JSON.stringify(result));
  return { ...result, records: new Map(result.records.map(({ id, record }) => [id, record])) };
}

const SPAN = (low, high) => ({ kind: "span", low, high });
const FIXED = (value) => ({ kind: "number", value });

function shown(record, drawnValue) {
  if (record.kind === "stroke") return record.progress * drawnValue > 0;
  return record.opacity > 0;
}

test("show of each step restores what playing up to it leaves", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const restored = shownAt(n);
    within(restored.dials, played.dials, `step ${n} dials`);
    within(restored.positions, played.positions, `step ${n} positions`);
    within(restored.objects, played.objects, `step ${n} objects`);
    within(restored.labels, played.labels, `step ${n} labels`);
  }
});

test("the needle points at the dial's value", () => {
  const scene = turnedScene();
  const range = scene.objects[0].settings.range;
  for (const [n, value] of [
    [1, 0.2],
    [2, 0.8],
  ]) {
    for (const report of [playedTo(n, scene), shownAt(n, scene)]) {
      const needle = report.surface.records.get("g:needle");
      assert.ok(needle !== undefined, `step ${n} draws a needle`);
      const gap = Math.abs(bearing(needle.points) - expectedBearing(value, range));
      assert.ok(gap <= 0.5, `step ${n}: the needle is ${gap} degrees off ${value}`);
    }
  }
});

test("the fixture's needle follows its dial at each step end and its label reads the last", () => {
  const [object] = FIXTURE.scene.objects;
  for (const [name, values] of Object.entries(NEEDLES)) {
    for (let n = 1; n <= STEPS; n += 1) {
      const report = playedTo(n);
      const needle = report.surface.records.get(`${name}:needle`);
      const goal = expectedBearing(values[n - 1], object.settings.range);
      const gap = Math.abs(bearing(needle.points) - goal);
      assert.ok(gap <= 0.5, `step ${n}: ${name}'s needle is ${gap} degrees off`);
      if (n < STEPS) continue;
      const label = report.labels.find(({ owner }) => owner === name);
      assert.equal(label.text, LABELS[name]);
      const box = report.objects.find((each) => each.name === name).box;
      assert.ok(label.box.y >= box.y + box.h, `${name}'s label sits below its face`);
    }
  }
});

test("eleven ticks, the end two longer, and only the ends numbered as the range gives them", () => {
  const { records } = drawn({ reads: FIXED(-5), range: SPAN(-30, 50) }, { "g.drawn": 1 });
  const ticks = [...records.keys()].filter((id) => id.startsWith("g:tick:"));
  assert.equal(ticks.length, 11);
  const length = (id) => {
    const [[x0, y0], [x1, y1]] = records.get(id).points;
    return Math.hypot(x1 - x0, y1 - y0);
  };
  const ends = [length("g:tick:0"), length("g:tick:10")];
  for (let k = 1; k < 10; k += 1) {
    assert.ok(length(`g:tick:${k}`) < Math.min(...ends), `tick ${k} is shorter than the ends`);
  }
  const bearings = ticks.map((id) => bearing([...records.get(id).points].reverse()));
  bearings.forEach((each, k) => assert.ok(Math.abs(each - (-120 + 24 * k)) <= 1e-6, `tick ${k}`));
  const low = [...records.keys()].filter((id) => id.startsWith("g:low:"));
  const high = [...records.keys()].filter((id) => id.startsWith("g:high:"));
  assert.deepEqual([low.length, high.length], ["-30".length, "50".length]);
  const glyphs = [...records.values()].filter((record) => record.kind === "glyph");
  assert.equal(glyphs.length, low.length + high.length);
});

test("the face, its ticks, needle and end numbers stay inside the gauge's box", () => {
  for (const box of [BOX, { x: 0, y: 0, w: 300, h: 200 }, { x: 10, y: 20, w: 120, h: 400 }]) {
    for (const reads of [FIXED(0), FIXED(7000), FIXED(3500)]) {
      const { records } = drawn({ reads, range: SPAN(0, 7000) }, { "g.drawn": 1 }, box);
      const half = Math.max(...Object.values(THEME.widths)) / 2;
      for (const [id, record] of records) {
        const corners =
          record.kind === "glyph"
            ? [
                [record.x, record.y - record.scale * EM],
                [record.x + record.scale * ADVANCE * EM, record.y],
              ]
            : record.points;
        const reach = record.kind === "stroke" ? THEME.widths[record.width] / 2 : 0;
        assert.ok(reach <= half);
        for (const [x, y] of corners) {
          const inside =
            x - reach >= box.x - 1e-9 &&
            x + reach <= box.x + box.w + 1e-9 &&
            y - reach >= box.y - 1e-9 &&
            y + reach <= box.y + box.h + 1e-9;
          assert.ok(inside, `${id} at (${x}, ${y}) leaves ${JSON.stringify(box)}`);
        }
      }
    }
  }
});

test("draw strokes the face in, writes the ends, then swings the needle up from low", () => {
  const settings = { reads: { kind: "ref", name: "lr", index: null }, range: SPAN(0, 1) };
  const at = (value) => drawn(settings, { lr: 0.8, "g.drawn": value }).records;
  const early = at(0.2);
  assert.ok(early.get("g:face").progress * 0.2 > 0, "the face is stroking in");
  assert.ok(!shown(early.get("g:needle"), 0.2), "no needle while the face strokes in");
  assert.ok([...early.values()].every((record) => record.kind !== "glyph" || record.opacity === 0));
  const swinging = [0.75, 0.85, 0.95, 1].map((value) => {
    const records = at(value);
    const face = records.get("g:face").progress * value;
    assert.ok(Math.abs(face - 1) <= 1e-9, `the face is whole at ${value}`);
    const glyphs = [...records.values()].filter((record) => record.kind === "glyph");
    assert.ok(glyphs.every((record) => record.opacity === 1), `the ends are written at ${value}`);
    assert.ok(shown(records.get("g:needle"), value), `the needle shows at ${value}`);
    return bearing(records.get("g:needle").points);
  });
  assert.ok(swinging[0] > -120 - 1e-9 && swinging[0] < expectedBearing(0.8, SPAN(0, 1)));
  for (let n = 1; n < swinging.length; n += 1) assert.ok(swinging[n] > swinging[n - 1]);
  assert.ok(Math.abs(swinging.at(-1) - expectedBearing(0.8, SPAN(0, 1))) <= 1e-9);
});

test("a fixed reading on either end puts the needle on that end", () => {
  for (const [value, end] of [
    [0, -120],
    [60, 120],
  ]) {
    const { records } = drawn({ reads: FIXED(value), range: SPAN(0, 60) }, { "g.drawn": 1 });
    assert.ok(Math.abs(bearing(records.get("g:needle").points) - end) <= 1e-9);
    assert.equal(records.get("g:hub").kind, "fill");
  }
});
