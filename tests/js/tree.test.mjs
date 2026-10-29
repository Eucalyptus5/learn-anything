import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { STRUCTURES } from "../../client/motion/structures.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/tree.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { levels: LEVELS, children: CHILDREN, caption: CAPTION } = FIXTURE.expected;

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
  const loaded = runtime.load({ scene_id: "tree", version: 1, data: scene });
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

function ref(name) {
  return { kind: "ref", name, index: null };
}

function settings(nodes, edges) {
  return {
    nodes: { kind: "list", items: nodes.map(ref) },
    edges: {
      kind: "list",
      items: edges.map((pair) => ({ kind: "tuple", items: pair.map(ref) })),
    },
  };
}

// Drawn in a box of the size it measures, so it draws at the scale it is laid out at.
function drawn(given, visited = []) {
  const object = { name: "t", kind: "tree", region: "stage", settings: given };
  const kit = { theme: THEME, zoom: 1, env: {}, glyphs: { get: fixedTypeset() } };
  const { w, h } = STRUCTURES.tree.measure(object, { ...kit, values: {} });
  const ctx = {
    ...kit,
    values: { "t.visited": visited.length === 0 ? 0 : 1 },
    traces: { "t.visited": visited.length === 0 ? [[]] : [[], visited] },
    box: { x: 0, y: 0, w, h },
  };
  return STRUCTURES.tree.draw(object, ctx);
}

function laid(given, visited) {
  const result = drawn(given, visited);
  assert.ok(!Object.hasOwn(result, "error"), JSON.stringify(result));
  const records = new Map(result.records.map(({ id, record }) => [id, record]));
  const centres = new Map(
    Object.entries(result.positions.points).map(([key, at]) => [key.slice(2), at]),
  );
  const [name, [x]] = centres.entries().next().value;
  const r = records.get(`t:node:${name}`).points[0][0] - x;
  return { records, centres, r };
}

function apart([px, py], [ax, ay], [bx, by]) {
  const [dx, dy] = [bx - ax, by - ay];
  const t = Math.min(Math.max(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0), 1);
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

const FAMILY = settings(
  ["Rose", "Ann", "Tom", "Lily", "Sam", "Kate"],
  [
    ["Rose", "Ann"],
    ["Rose", "Tom"],
    ["Ann", "Lily"],
    ["Ann", "Sam"],
    ["Tom", "Kate"],
  ],
);
const FAN = settings(
  ["root", "left", "right", "a", "b", "c", "d", "e", "f"],
  [
    ["root", "left"],
    ["root", "right"],
    ["left", "a"],
    ["right", "b"],
    ["right", "c"],
    ["right", "d"],
    ["right", "e"],
    ["right", "f"],
  ],
);

const LONG_NAMES = ["p", "c1", "c2", "c3", "l1", "l2", "l3", "l4", "l5", "l6"].map((name) =>
  name.padEnd(10, "x"),
);
const LONG = settings(LONG_NAMES, [
  [LONG_NAMES[0], LONG_NAMES[1]],
  [LONG_NAMES[0], LONG_NAMES[2]],
  [LONG_NAMES[0], LONG_NAMES[3]],
  ...LONG_NAMES.slice(4).map((leaf) => [LONG_NAMES[3], leaf]),
]);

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

test("each level is one row, its nodes left to right in the order their edges list them", () => {
  const { centres, r } = laid(FIXTURE.scene.objects[0].settings);
  const ys = LEVELS.map((level) => centres.get(level[0])[1]);
  ys.slice(1).forEach((y, k) => assert.ok(y > ys[k] + 2 * r, `level ${k + 1} sits below`));
  for (const [k, level] of LEVELS.entries()) {
    const row = level.map((name) => centres.get(name));
    assert.ok(row.every(([, y]) => Math.abs(y - ys[k]) <= 1e-9), `level ${k} shares one row`);
    row.slice(1).forEach(([x], i) => {
      const gap = x - row[i][0];
      assert.ok(gap >= 2 * r + THEME.spacing[3] - 1e-6, `${level[i]} and ${level[i + 1]} ${gap}`);
    });
  }
});

test("every parent stands above its children, centred over its first and last", () => {
  for (const given of [FIXTURE.scene.objects[0].settings, FAMILY, FAN]) {
    const { centres } = laid(given);
    const kids = new Map();
    for (const { items } of given.edges.items) {
      const [a, b] = items.map(({ name }) => name);
      kids.set(a, [...(kids.get(a) ?? []), b]);
    }
    for (const [parent, children] of kids) {
      const [px, py] = centres.get(parent);
      for (const child of children) assert.ok(centres.get(child)[1] > py, `${child} under`);
      const middle = (centres.get(children[0])[0] + centres.get(children.at(-1))[0]) / 2;
      assert.ok(Math.abs(px - middle) <= 1e-9, `${parent} at ${px}, not ${middle}`);
    }
  }
  const { centres } = laid(FIXTURE.scene.objects[0].settings);
  for (const [parent, children] of Object.entries(CHILDREN)) {
    const xs = children.map((child) => centres.get(child)[0]);
    xs.slice(1).forEach((x, i) => assert.ok(x > xs[i], `${parent}'s children keep their order`));
  }
});

test("an edge joins each parent to each child, from ring to ring", () => {
  const { records, centres, r } = laid(FAMILY);
  const edges = [...records].filter(([id]) => id.startsWith("t:edge:"));
  assert.equal(edges.length, FAMILY.edges.items.length);
  const pairs = FAMILY.edges.items.map(({ items }) => items.map(({ name }) => name));
  for (const [id, record] of edges) {
    assert.equal(record.points.length, 2, id);
    const [start, end] = record.points;
    const joins = pairs.filter(([a, b]) => {
      const [pa, pb] = [centres.get(a), centres.get(b)];
      const onRing = (point, centre) =>
        Math.abs(Math.hypot(point[0] - centre[0], point[1] - centre[1]) - r) <= 1e-6;
      return onRing(start, pa) && onRing(end, pb);
    });
    assert.equal(joins.length, 1, `${id} runs from one parent's ring to its child's`);
  }
});

test("no edge comes within spacing[0] of a node it does not end on, a wide fan included", () => {
  for (const given of [FAMILY, FAN, LONG, FIXTURE.scene.objects[0].settings]) {
    const { centres, r } = laid(given);
    for (const { items } of given.edges.items) {
      const [a, b] = items.map(({ name }) => name);
      for (const [name, centre] of centres) {
        if (name === a || name === b) continue;
        const gap = apart(centre, centres.get(a), centres.get(b)) - r;
        assert.ok(gap > THEME.spacing[0], `(${a}, ${b}) passes ${name} at ${gap}`);
      }
    }
  }
});

// Long names make wide nodes, and the root's edge to its first child then grazes the second
// child unless the level gap widens.
test("a level gap widens past its resting size only where an edge would graze a node", () => {
  const rows = (given) => {
    const { centres, r } = laid(given);
    const ys = [...new Set([...centres.values()].map(([, y]) => y))].sort((a, b) => a - b);
    return { gaps: ys.slice(1).map((y, k) => y - ys[k]), rest: 2 * r + THEME.spacing[4] };
  };
  const family = rows(FAMILY);
  for (const gap of family.gaps) assert.ok(Math.abs(gap - family.rest) <= 1e-9, `${gap}`);
  const long = rows(LONG);
  assert.ok(long.gaps[0] > long.rest + 1e-9, `${long.gaps[0]} is the resting ${long.rest}`);
  for (const gap of long.gaps) {
    const widened = (gap - long.rest) / THEME.spacing[2];
    assert.ok(Math.abs(widened - Math.round(widened)) <= 1e-9, `${gap} widens by whole steps`);
  }
});

test("a tree's caption is a muted title above its root", () => {
  const { clock, runtime, surface } = mount(FIXTURE.scene);
  const report = settled({ clock, runtime }, runtime.play(1));
  assert.equal(report.labels.length, 1);
  const [title] = report.labels;
  assert.equal(title.text, CAPTION);
  assert.equal(title.leader, false);
  const root = surface.records.get(`t:node:${LEVELS[0][0]}`).points;
  const top = Math.min(...root.map(([, y]) => y));
  assert.ok(title.box.y + title.box.h <= top, "the title sits above the root");
  const glyphs = [...surface.records].filter(([id]) => id.startsWith("t:label:"));
  assert.ok(glyphs.length > 0);
  for (const [id, record] of glyphs) assert.equal(record.role, "muted", id);
});

test("visit lights the visited node and no other", () => {
  const { records } = laid(FAMILY, ["Ann"]);
  for (const { name } of FAMILY.nodes.items) {
    const lit = records.get(`t:visit:${name}`).opacity > 0;
    assert.equal(lit, name === "Ann", name);
  }
});

test("a tree whose edges leave a node unreached from its root is not drawn", () => {
  const looped = settings(
    ["a", "b", "c", "d"],
    [
      ["a", "b"],
      ["c", "d"],
      ["d", "c"],
    ],
  );
  assert.deepEqual(drawn(looped), { error: "t could not be drawn" });
  const twice = settings(
    ["a", "b", "c"],
    [
      ["a", "b"],
      ["a", "c"],
      ["b", "c"],
    ],
  );
  assert.deepEqual(drawn(twice), { error: "t could not be drawn" });
});
