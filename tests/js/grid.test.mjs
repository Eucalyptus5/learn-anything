import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { cellName, STRUCTURES } from "../../client/motion/structures.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/grid.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { walls: WALLS, start: START, goal: GOAL, path: PATH, caption: CAPTION } = FIXTURE.expected;
const MAZE = FIXTURE.scene.objects[0].settings;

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
  const loaded = runtime.load({ scene_id: "grid", version: 1, data: scene });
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

function cell(value) {
  return typeof value === "number" ? { kind: "number", value } : ref(value);
}

function listed(rows, extra = {}) {
  return {
    items: { kind: "list", items: rows.map((row) => ({ kind: "list", items: row.map(cell) })) },
    ...extra,
  };
}

// Drawn in a box of the size it measures, so it draws at the scale it is laid out at.
function drawn(given, visited = [], { fraction = 1, before = [] } = {}) {
  const object = { name: "g", kind: "grid", region: "stage", settings: given };
  const kit = { theme: THEME, zoom: 1, env: {}, glyphs: { get: fixedTypeset() } };
  const { w, h } = STRUCTURES.grid.measure(object, { ...kit, values: {} });
  const trace = visited.length === 0 ? [[]] : [before, visited];
  const ctx = {
    ...kit,
    values: { "g.visited": visited.length === 0 ? 0 : fraction },
    traces: { "g.visited": trace },
    box: { x: 0, y: 0, w, h },
  };
  return STRUCTURES.grid.draw(object, ctx);
}

function laid(given, visited, options) {
  const result = drawn(given, visited, options);
  assert.ok(!Object.hasOwn(result, "error"), JSON.stringify(result));
  const records = new Map(result.records.map(({ id, record }) => [id, record]));
  const cells = new Map(result.parts.map((part) => [part.name.slice(2), part.box]));
  return { records, cells, marks: result.positions.marks.g.numerals };
}

function bounds(points) {
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const [left, top] = [Math.min(...xs), Math.min(...ys)];
  return { left, top, right: Math.max(...xs), bottom: Math.max(...ys) };
}

function inside(inner, box) {
  return (
    inner.x >= box.x - 1e-9 &&
    inner.y >= box.y - 1e-9 &&
    inner.x + inner.w <= box.x + box.w + 1e-9 &&
    inner.y + inner.h <= box.y + box.h + 1e-9
  );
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

test("cells are equal squares named from the top left by column letter and row number", () => {
  const { cells } = laid(MAZE);
  const rows = MAZE.items.items.length;
  const columns = MAZE.items.items[0].text.length;
  assert.equal(cells.size, rows * columns);
  const side = cells.get("a1").w;
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < columns; c += 1) {
      const box = cells.get(cellName(r, c));
      assert.ok(Math.abs(box.w - side) <= 1e-9 && Math.abs(box.h - side) <= 1e-9, cellName(r, c));
      assert.ok(Math.abs(box.x - (cells.get("a1").x + c * side)) <= 1e-9, `${cellName(r, c)} x`);
      assert.ok(Math.abs(box.y - (cells.get("a1").y + r * side)) <= 1e-9, `${cellName(r, c)} y`);
    }
  }
});

test("a map fills its walls and tints its start and goal, and writes S and G only", () => {
  const { records, cells, marks } = laid(MAZE);
  const marked = [...records].filter(([id]) => id.startsWith("g:mark:"));
  const names = marked.map(([id]) => id.slice("g:mark:".length)).sort();
  assert.deepEqual(names, [...WALLS, START, GOAL].sort());
  for (const wall of WALLS) assert.equal(records.get(`g:mark:${wall}`).role, "primary", wall);
  assert.equal(records.get(`g:mark:${START}`).role, "highlight");
  assert.equal(records.get(`g:mark:${GOAL}`).role, "warning");
  assert.equal(marks.length, 2);
  assert.ok(inside(marks[0], cells.get(START)), "S sits in the start cell");
  assert.ok(inside(marks[1], cells.get(GOAL)), "G sits in the goal cell");
});

test("visit tints each visited cell and no other, and never puts a tint on a wall", () => {
  const walked = PATH.slice(0, 4);
  const { records, cells } = laid(MAZE, walked);
  for (const name of cells.keys()) {
    const tint = records.get(`g:visit:${name}`);
    if (WALLS.includes(name)) {
      assert.equal(tint, undefined, name);
      continue;
    }
    assert.equal(tint.opacity > 0, walked.includes(name), name);
  }
});

test("the marker rings the last visited cell inside its edges", () => {
  const walked = PATH.slice(0, 3);
  const { records, cells } = laid(MAZE, walked);
  const box = cells.get(walked.at(-1));
  const ring = bounds(records.get("g:marker").points);
  assert.ok(ring.left > box.x && ring.right < box.x + box.w, "the ring sits inside across");
  assert.ok(ring.top > box.y && ring.bottom < box.y + box.h, "the ring sits inside down");
  assert.equal(laid(MAZE).records.has("g:marker"), false, "no visit, no marker");
});

test("while a visit runs the marker glides from the cell before to the cell visited", () => {
  const before = PATH.slice(0, 2);
  const visited = PATH.slice(0, 3);
  const { records, cells } = laid(MAZE, visited, { fraction: 0.5, before });
  const ring = bounds(records.get("g:marker").points);
  const centre = (box) => [box.x + box.w / 2, box.y + box.h / 2];
  const [ax, ay] = centre(cells.get(before.at(-1)));
  const [bx, by] = centre(cells.get(visited.at(-1)));
  const middle = [(ring.left + ring.right) / 2, (ring.top + ring.bottom) / 2];
  assert.ok(Math.abs(middle[0] - (ax + bx) / 2) <= 1e-6, `${middle[0]}`);
  assert.ok(Math.abs(middle[1] - (ay + by) / 2) <= 1e-6, `${middle[1]}`);
  assert.ok(records.get(`g:visit:${visited.at(-1)}`).opacity < records.get("g:visit:a1").opacity);
});

test("a list grid writes each cell centred in its own square, its headers outside", () => {
  const given = listed(
    [
      ["BB", "Bb"],
      ["Bb", "bb"],
    ],
    {
      x: { kind: "list", items: [ref("B"), ref("b")] },
      y: { kind: "list", items: [ref("B"), ref("b")] },
    },
  );
  const { cells, marks } = laid(given);
  assert.equal(marks.length, 8);
  const [top, side, ...texts] = [marks.slice(0, 2), marks.slice(2, 4), ...marks.slice(4)];
  const a1 = cells.get("a1");
  for (const header of top) assert.ok(header.y + header.h <= a1.y, "a column header sits above");
  for (const header of side) assert.ok(header.x + header.w <= a1.x, "a row header sits left");
  ["a1", "b1", "a2", "b2"].forEach((name, n) => {
    const box = cells.get(name);
    const text = texts[n];
    assert.ok(inside(text, box), name);
    assert.ok(Math.abs(text.x + text.w / 2 - (box.x + box.w / 2)) <= 1e-6, `${name} centred`);
  });
});

test("range shades each cell by its number and draws a key from clear to full", () => {
  const span = { kind: "span", low: 0, high: 1 };
  const given = listed(
    [
      [0, 0.5],
      [1, 0.25],
    ],
    { range: span },
  );
  const { records, cells } = laid(given);
  const shade = (name) => records.get(`g:shade:${name}`).opacity;
  assert.equal(shade("a1"), 0);
  assert.ok(shade("b2") < shade("b1") && shade("b1") < shade("a2"));
  const keys = [...records].filter(([id]) => id.startsWith("g:key:")).map(([, record]) => record);
  assert.ok(keys.length > 1);
  keys.slice(1).forEach((key, k) => assert.ok(key.opacity > keys[k].opacity, `slice ${k + 1}`));
  const right = Math.max(...[...cells.values()].map((box) => box.x + box.w));
  for (const key of keys) assert.ok(bounds(key.points).left > right, "the key sits right");
  const plain = laid(listed([[0, 0.5]]));
  assert.equal([...plain.records.keys()].filter((id) => id.startsWith("g:key:")).length, 0);
});

test("a grid's caption is its label", () => {
  const { clock, runtime } = mount(FIXTURE.scene);
  const report = settled({ clock, runtime }, runtime.play(1));
  assert.deepEqual(report.labels.map((label) => label.text), [CAPTION]);
});
