import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { forwardPass, shownValue, STRUCTURES } from "../../client/motion/structures.mjs";
import { fixedTypeset, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/neural_network.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { values: VALUES, labels: LABELS } = FIXTURE.expected;
const EM = 1000;
const ADVANCE = 0.6;
const [NET] = FIXTURE.scene.objects;

function mount(scene, frame = FRAME) {
  const clock = manualClock(frame);
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: {},
  });
  const loaded = runtime.load({ scene_id: "neural_network", version: 1, data: scene });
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

function glyphCount(records, prefix) {
  return [...records.keys()].filter((id) => id.startsWith(prefix)).length;
}

const BOX = { x: 100, y: 80, w: 1200, h: 600 };

function drawn(settings, values = {}, box = BOX, dials = {}) {
  const object = { name: "n", kind: "neural_network", region: "stage", settings };
  const ctx = {
    theme: THEME,
    zoom: 1,
    values: { "n.drawn": 1, ...values },
    env: {},
    box,
    dials,
    glyphs: { get: fixedTypeset() },
  };
  const result = STRUCTURES.neural_network.draw(object, ctx);
  assert.ok(!Object.hasOwn(result, "error"), JSON.stringify(result));
  return { ...result, records: new Map(result.records.map(({ id, record }) => [id, record])) };
}

const NUMBER = (value) => ({ kind: "number", value });
const REF = (name) => ({ kind: "ref", name, index: null });
const LIST = (items) => ({ kind: "list", items });

function network(counts, x, edges, extra = {}) {
  const wrap = (item) => (typeof item === "string" ? REF(item) : NUMBER(item));
  return {
    nodes: LIST(counts.map(NUMBER)),
    x: LIST(x.map(wrap)),
    edges: LIST(edges.map((layer) => LIST(layer.map((into) => LIST(into.map(wrap)))))),
    ...extra,
  };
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

test("the fixture's nodes write the values the forward pass reaches at each step end", () => {
  for (const [name, steps] of Object.entries(VALUES)) {
    for (let n = 1; n <= STEPS; n += 1) {
      const snapshot = FIXTURE.scene.snapshots[n];
      const layers = forwardPass(NET, snapshot);
      const expected = steps[n - 1];
      expected.forEach((layer, l) => {
        if (layer.length === 0) return;
        assert.deepEqual(layers[l].map(shownValue), layer, `step ${n} layer ${l}`);
      });
      for (const report of [playedTo(n), shownAt(n)]) {
        expected.forEach((layer, l) => {
          const count = NET.settings.nodes.items[l].value;
          for (let j = 0; j < count; j += 1) {
            const glyphs = glyphCount(report.surface.records, `${name}:value:${l}:${j}:`);
            const want = layer.length === 0 ? 0 : layer[j].length;
            assert.equal(glyphs, want, `step ${n}: ${name} node ${l}.${j}`);
          }
        });
      }
      if (n < STEPS) continue;
      const label = playedTo(n).labels.find(({ owner }) => owner === name);
      assert.equal(label.text, LABELS[name]);
    }
  }
});

test("hidden nodes write relu of their sum and the output writes its plain sum", () => {
  const settings = network([2, 2, 1], [1, 1], [[[1, -3], [2, 1]], [[1, -2]]]);
  const object = { name: "n", kind: "neural_network", settings };
  assert.deepEqual(forwardPass(object, {}), [[1, 1], [0, 3], [-6]]);
  assert.deepEqual(forwardPass(object, {}).flat().map(shownValue), ["1", "1", "0", "3", "-6"]);
});

test("a value is written to two places below 10, one below 100 and none from there", () => {
  const cases = [
    [0.6000000000000001, "0.6"],
    [-0.03000000000000003, "-0.03"],
    [-0.001, "0"],
    [1.005, "1"],
    [12.345, "12.3"],
    [-99.94, "-99.9"],
    [150.4, "150"],
    [0, "0"],
  ];
  for (const [value, text] of cases) assert.equal(shownValue(value), text, `${value}`);
});

test("an edge's colour is its weight's sign and its width its share of the largest weight", () => {
  const settings = network([3, 1], [1, 1, 1], [[[3, -1.5, 0.5]]]);
  const { records } = drawn(settings);
  const edge = (i) => records.get(`n:edge:0:0:${i}`);
  assert.deepEqual(
    [0, 1, 2].map((i) => [edge(i).role, edge(i).width]),
    [
      ["accent", "bold"],
      ["warning", "regular"],
      ["accent", "thin"],
    ],
  );
  const zero = drawn(network([1, 1], [1], [[[0]]])).records.get("n:edge:0:0:0");
  assert.deepEqual([zero.role, zero.width], ["muted", "thin"]);
});

test("a turned weight keeps the scale of its dial's whole range", () => {
  const settings = network([2, 1], [1, 1], [[["w", 1]]]);
  const dials = { w: { value: 1, low: -4, high: 4 } };
  for (const [w, role, width] of [
    [1, "accent", "thin"],
    [4, "accent", "bold"],
    [-2.5, "warning", "regular"],
  ]) {
    const { records } = drawn(settings, { w }, BOX, dials);
    const turned = records.get("n:edge:0:0:0");
    const fixed = records.get("n:edge:0:0:1");
    assert.deepEqual([turned.role, turned.width], [role, width], `w = ${w}`);
    assert.deepEqual([fixed.role, fixed.width], ["accent", "thin"], `w = ${w}`);
  }
});

test("a count writes the layers it has reached and a signal rides the edges into the next", () => {
  const settings = network([2, 2, 1], [1, 1], [[[1, 1], [1, -1]], [[1, 1]]], {
    count: REF("k"),
  });
  const dials = { k: { value: 0, low: 0, high: 2 } };
  const valued = (records, l) => [...records.keys()].some((id) => id.startsWith(`n:value:${l}:`));
  const signals = (records) => [...records.keys()].filter((id) => id.startsWith("n:signal:"));
  for (const k of [0, 1, 2]) {
    const { records } = drawn(settings, { k }, BOX, dials);
    assert.deepEqual([0, 1, 2].map((l) => valued(records, l)), [0, 1, 2].map((l) => l <= k));
    assert.deepEqual(signals(records), [], `k = ${k}`);
  }
  const { records } = drawn(settings, { k: 1.25 }, BOX, dials);
  assert.deepEqual(signals(records), ["n:signal:1:0:0", "n:signal:1:0:1"]);
  for (const i of [0, 1]) {
    const [start, end] = records.get(`n:edge:1:0:${i}`).points;
    const { at } = records.get(`n:signal:1:0:${i}`);
    for (const axis of [0, 1]) {
      const expected = start[axis] + 0.25 * (end[axis] - start[axis]);
      assert.ok(Math.abs(at[axis] - expected) <= 1e-9, `signal ${i} sits a quarter along`);
    }
  }
  const fixed = drawn(network([2, 1], [1, 1], [[[1, 1]]], { count: NUMBER(0) })).records;
  assert.deepEqual([valued(fixed, 0), valued(fixed, 1)], [true, false]);
});

test("each layer stands in one column, left to right, and edges stop at the rings", () => {
  const counts = [5, 3, 5, 1];
  const fill = (rows, columns) => Array.from({ length: rows }, () => Array(columns).fill(0.1));
  const edges = counts.slice(1).map((count, k) => fill(count, counts[k]));
  const { records } = drawn(network(counts, Array(5).fill(1), edges));
  const centre = (l, j) => {
    const points = records.get(`n:node:${l}:${j}`).points;
    const xs = points.map(([x]) => x);
    const ys = points.map(([, y]) => y);
    return [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2];
  };
  const columns = counts.map((count, l) => {
    const xs = Array.from({ length: count }, (_, j) => centre(l, j)[0]);
    xs.forEach((x) => assert.ok(Math.abs(x - xs[0]) <= 1e-6, `layer ${l} stands in one column`));
    return xs[0];
  });
  columns.slice(1).forEach((x, l) => assert.ok(x > columns[l], `layer ${l + 1} is right of ${l}`));
  const [a, b] = [centre(0, 0), centre(1, 0)];
  const r = Math.hypot(...records.get("n:node:0:0").points[0].map((v, i) => v - a[i]));
  const [start, end] = records.get("n:edge:0:0:0").points;
  assert.ok(Math.abs(Math.hypot(start[0] - a[0], start[1] - a[1]) - r) <= 1e-6);
  assert.ok(Math.abs(Math.hypot(end[0] - b[0], end[1] - b[1]) - r) <= 1e-6);
});

test("nodes, edges and values stay inside the network's box", () => {
  const counts = [5, 5, 5, 5, 5];
  const fill = () => Array.from({ length: 5 }, () => Array(5).fill(-0.2));
  const settings = network(counts, [-8.88, 8, 1, 1, 1], [fill(), fill(), fill(), fill()]);
  for (const box of [BOX, { x: 0, y: 0, w: 600, h: 200 }, { x: 10, y: 20, w: 300, h: 700 }]) {
    const { records } = drawn(settings, {}, box);
    for (const [id, record] of records) {
      const corners =
        record.kind === "glyph"
          ? [
              [record.x, record.y - record.scale * EM],
              [record.x + record.scale * ADVANCE * EM, record.y],
            ]
          : record.points;
      const reach = record.kind === "stroke" ? THEME.widths[record.width] / 2 : 0;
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
});

test("each node value reaches the labels as text, around its own ink", () => {
  const read = shownTexts({ scene: FIXTURE.scene, name: "net", theme: THEME });
  assert.equal(read.boxes.length, 6);
  assert.ok(read.glyphs > 0);
  assert.equal(read.stray, 0);
  for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
});
