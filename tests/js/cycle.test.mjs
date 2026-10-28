import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { SYSTEMS } from "../../client/motion/systems.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import { fixedTypeset, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";
import { mathjax } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const CYCLE = read("./fixtures/scenes/cycle.json");
const TYPESET = createTypeset(await mathjax());
const FRAME = 1000 / 30;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = CYCLE.scene.steps.length;
const { stages: STAGES, labels: LABELS } = CYCLE.expected;
const WIDE = { x: 64, y: 100, w: 1472, h: 700 };
const NARROW = { x: 1100, y: 100, w: 300, h: 300 };
const LONG = ["observe", "question", "hypothesize", "predict", "experiment", "analyze"];

function mount() {
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock,
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: {},
  });
  const loaded = runtime.load({ scene_id: "cycle", version: 1, data: CYCLE.scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  return { clock, runtime };
}

function fired(result) {
  assert.equal(result.outcome, "fired", JSON.stringify(result).slice(0, 400));
  return result.report;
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

function restored() {
  const played = mount();
  const pairs = [];
  for (let n = 1; n <= STEPS; n += 1) {
    fired(played.runtime.play(n));
    const end = settle(played.clock, played.runtime);
    const shown = fired(mount().runtime.show(n));
    pairs.push({ n, end, shown });
  }
  return pairs;
}

function drawn(names, box = WIDE, values = { "c.drawn": 1 }) {
  const items = names.map((name) => ({ kind: "ref", name, index: null }));
  const object = { name: "c", kind: "cycle", region: "stage", settings: { nodes: { items } } };
  const ctx = { theme: THEME, zoom: 1, values, env: {}, box, glyphs: { get: fixedTypeset() } };
  const result = SYSTEMS.cycle.draw(object, ctx);
  assert.ok(!Object.hasOwn(result, "error"), JSON.stringify(result));
  return { ...result, records: new Map(result.records.map(({ id, record }) => [id, record])) };
}

function frames(result, names) {
  return names.map((name) => {
    const { points } = result.records.get(`c:stage:${name}`);
    const xs = points.map(([x]) => x);
    const ys = points.map(([, y]) => y);
    const [x, y] = [Math.min(...xs), Math.min(...ys)];
    return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
  });
}

function gap([px, py], box) {
  const dx = Math.max(box.x - px, 0, px - box.x - box.w);
  const dy = Math.max(box.y - py, 0, py - box.y - box.h);
  return Math.max(dx, dy);
}

function nearest(point, boxes) {
  const gaps = boxes.map((box) => gap(point, box));
  return gaps.indexOf(Math.min(...gaps));
}

const SIZES = [3, 4, 5, 6].map((count) => LONG.slice(0, count));

test("show of each cycle step equals playing up to it", () => {
  for (const { n, end, shown } of restored()) {
    within(end.dials, shown.dials, `step ${n} dials`);
    within(end.positions, shown.positions, `step ${n} positions`);
    within(end.objects, shown.objects, `step ${n} objects`);
    within(end.labels, shown.labels, `step ${n} labels`);
  }
  const last = fired(mount().runtime.show(STEPS));
  assert.equal(last.dials["water.drawn"], 1);
  assert.equal(last.dials["water.highlight"], 1);
  const texts = JSON.stringify(last.labels);
  for (const text of Object.values(LABELS)) assert.ok(texts.includes(text), texts);
});

test("stages sit evenly round one circle, the first at the top and the rest clockwise", () => {
  const { shown } = restored().at(-1);
  const centres = STAGES.map((stage) => shown.positions.points[`water.${stage}`]);
  const [cx, cy] = [0, 1].map((k) => centres.reduce((sum, c) => sum + c[k], 0) / centres.length);
  const radii = centres.map(([x, y]) => Math.hypot(x - cx, y - cy));
  const angles = centres.map(([x, y]) => Math.atan2(y - cy, x - cx));
  // Positions are reported rounded, so an angle is good to the rounding over the radius.
  const slack = (2 * TOLERANCE) / radii[0];
  for (const radius of radii) assert.ok(Math.abs(radius - radii[0]) <= TOLERANCE, `${radii}`);
  assert.ok(Math.abs(angles[0] + Math.PI / 2) <= slack, `${angles[0]}`);
  for (let k = 1; k < angles.length; k += 1) {
    const turn = (angles[k] - angles[k - 1] + 2 * Math.PI) % (2 * Math.PI);
    assert.ok(Math.abs(turn - (2 * Math.PI) / angles.length) <= slack, `stage ${k}: ${turn}`);
  }
});

test("an arrow runs from each stage to the next and from the last back to the first", () => {
  for (const names of SIZES) {
    const result = drawn(names);
    const boxes = frames(result, names);
    const shafts = [...result.records.keys()].filter((id) => id.endsWith(":shaft"));
    assert.equal(shafts.length, names.length, `${names.length} stages`);
    names.forEach((_, k) => {
      const shaft = result.records.get(`c:arrow:${k}:shaft`).points;
      const [tip] = result.records.get(`c:arrow:${k}:head`).points;
      const next = (k + 1) % names.length;
      assert.equal(nearest(shaft[0], boxes), k, `${names.length} stages, arrow ${k} leaves`);
      assert.equal(nearest(tip, boxes), next, `${names.length} stages, arrow ${k} arrives`);
      const [left, right] = [gap(shaft[0], boxes[k]), gap(tip, boxes[next])];
      assert.ok(right > 0, `arrow ${k} ends outside its stage`);
      assert.ok(Math.abs(left - right) <= 1e-6, `arrow ${k} stops ${left} and ${right} short`);
    });
  }
});

test("no arrow crosses a stage and no two stages touch", () => {
  for (const names of SIZES) {
    for (const box of [WIDE, NARROW]) {
      const result = drawn(names, box);
      const boxes = frames(result, names);
      names.forEach((_, k) => {
        const shaft = result.records.get(`c:arrow:${k}:shaft`).points;
        for (const point of shaft) {
          for (const frame of boxes) assert.ok(gap(point, frame) > 0, `arrow ${k} crosses a box`);
        }
      });
      for (let a = 0; a < boxes.length; a += 1) {
        for (let b = a + 1; b < boxes.length; b += 1) {
          const [p, q] = [boxes[a], boxes[b]];
          const clear = p.x + p.w < q.x || q.x + q.w < p.x || p.y + p.h < q.y || q.y + q.h < p.y;
          assert.ok(clear, `${names.length} stages: boxes ${a} and ${b} touch`);
        }
      }
    }
  }
});

test("every stroke, fill and stage name stays inside the box, a narrow one drawing smaller", () => {
  for (const names of SIZES) {
    const sizes = [];
    for (const box of [WIDE, NARROW]) {
      const result = drawn(names, box);
      const shapes = [...result.records.values()].filter((record) => record.kind !== "glyph");
      for (const point of shapes.flatMap((record) => record.points)) {
        assert.ok(gap(point, box) <= 1e-6, `${names.length} stages: ${point} leaves the box`);
      }
      const texts = result.positions.marks.c.numerals;
      for (const text of texts) {
        assert.ok(gap([text.x, text.y], box) <= 1e-6, `${names.length} stages: a name leaves`);
        assert.ok(gap([text.x + text.w, text.y + text.h], box) <= 1e-6, "a name leaves");
      }
      sizes.push(texts[0].h);
    }
    assert.ok(sizes[1] < sizes[0], `${names.length} stages: ${sizes}`);
  }
});

test("draw brings each stage in, then its arrow onward, the arrow back into the first last", () => {
  const names = LONG.slice(0, 4);
  const pieces = 2 * names.length;
  for (const share of [0.25, 0.5, 0.8, 0.95, 1]) {
    const { records } = drawn(names, WIDE, { "c.drawn": share });
    names.forEach((name, k) => {
      const stage = records.get(`c:stage:${name}`).progress * share;
      const arrow = records.get(`c:arrow:${k}:shaft`).progress * share;
      const expect = (piece) => Math.min(Math.max(share * pieces - piece, 0), 1);
      assert.ok(Math.abs(stage - expect(2 * k)) <= 1e-9, `${share}: stage ${k} is ${stage}`);
      assert.ok(Math.abs(arrow - expect(2 * k + 1)) <= 1e-9, `${share}: arrow ${k} is ${arrow}`);
    });
  }
});

test("each stage name reaches the labels as text, around its own ink", () => {
  const seen = shownTexts({ scene: CYCLE.scene, name: "water", theme: THEME });
  assert.equal(seen.boxes.length, STAGES.length);
  assert.ok(seen.glyphs > 0);
  assert.equal(seen.stray, 0);
  for (const off of seen.off) assert.ok(off <= 1e-6, `${off}`);
});
