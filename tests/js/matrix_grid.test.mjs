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
const FIXTURE = read("./fixtures/scenes/matrix_grid.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { grids: GRIDS } = FIXTURE.expected;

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
  const loaded = runtime.load({ scene_id: "matrix_grid", version: 1, data: scene });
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

test("a matrix_grid's cells sit row by row in aligned columns between its brackets", () => {
  for (const report of [shownAt(STEPS), playedTo(STEPS)]) {
    for (const [name, [rows, columns]] of Object.entries(GRIDS)) {
      const [owner] = report.objects.filter((object) => object.name === name);
      assert.equal(owner.kind, "matrix_grid");
      const cells = report.objects.filter(
        (object) => object.kind === "cell" && object.name.startsWith(`${name}.`),
      );
      const names = Array.from({ length: rows }, (_, r) =>
        Array.from({ length: columns }, (_, c) => `${name}.${r}.${c}`),
      ).flat();
      assert.deepEqual(cells.map((cell) => cell.name), names);
      const box = (r, c) => cells[r * columns + c].box;
      const spines = [0, 1].flatMap((n) =>
        report.surface.records.get(`${name}:bracket:${n}`).points.map(([x]) => x),
      );
      for (let r = 0; r < rows; r += 1) {
        for (let c = 0; c < columns; c += 1) {
          const at = box(r, c);
          within(at.y, box(r, 0).y, `${name}.${r}.${c} row`);
          within(at.h, box(0, 0).h, `${name}.${r}.${c} height`);
          within(at.x, box(0, c).x, `${name}.${r}.${c} column`);
          within(at.w, box(0, c).w, `${name}.${r}.${c} width`);
          if (r > 0) within(at.y, box(r - 1, c).y + box(r - 1, c).h, `${name}.${r}.${c} edge`);
          assert.ok(at.x > Math.min(...spines) && at.x + at.w < Math.max(...spines), name);
          assert.ok(at.y >= owner.box.y - TOLERANCE, `${name}.${r}.${c} top`);
          assert.ok(at.y + at.h <= owner.box.y + owner.box.h + TOLERANCE, `${name} bottom`);
        }
      }
    }
  }
});

test("a cell writes its number as Python's g form writes it", () => {
  const values = [
    [0.33, "0.33"],
    [-0.5, "-0.5"],
    [1.81, "1.81"],
    [2, "2"],
    [1e-5, "1e-05"],
    [1000005, "1e+06"],
    [100000.5, "100000"],
    [-0, "-0"],
    [0.0001, "0.0001"],
    [999999.5, "1e+06"],
  ];
  const scene = structuredClone(FIXTURE.scene);
  const [grid] = scene.objects.filter((object) => object.name === "P");
  grid.settings.items.items = [values.slice(0, 5), values.slice(5)].map((row) => ({
    kind: "list",
    items: row.map(([value]) => ({ kind: "number", value })),
  }));
  const asked = [];
  const typeset = fixedTypeset();
  const { runtime } = mount(scene, (input) => {
    if (Object.hasOwn(input, "label")) asked.push(input.label);
    return typeset(input);
  });
  const shown = runtime.show(1);
  assert.equal(shown.outcome, "fired", JSON.stringify(shown).slice(0, 400));
  for (const [value, written] of values) {
    assert.ok(asked.includes(written), `${value} is not written ${written}`);
  }
  for (const stray of ["1e-5", "1000005", "100000.5", "0", "999999.5"]) {
    assert.ok(!asked.includes(stray), `${stray} was written`);
  }
});

test("under a range a cell is shaded from clear at the low end to full at the high", () => {
  const scene = structuredClone(FIXTURE.scene);
  const [grid] = scene.objects.filter((object) => object.name === "P");
  grid.settings.range = { kind: "span", low: -1, high: 1 };
  const { clock, runtime, surface } = mount(scene);
  const shown = runtime.show(1);
  assert.equal(shown.outcome, "fired", JSON.stringify(shown).slice(0, 400));
  clock.advance(FRAME);
  const shades = [...surface.records].filter(([id]) => id.startsWith("P:shade:"));
  within(
    Object.fromEntries(shades.map(([id, record]) => [id, record.opacity])),
    { "P:shade:0:0": 1, "P:shade:0:1": 1, "P:shade:1:0": 1, "P:shade:1:1": 0 },
    "P's shades",
  );
  const plain = [...shownAt(STEPS).surface.records.keys()];
  assert.deepEqual(plain.filter((id) => id.includes(":shade:")), []);
});

test("each entry reaches the labels as text, around its own ink", () => {
  const read = shownTexts({ scene: FIXTURE.scene, name: "P", theme: THEME });
  assert.equal(read.boxes.length, 4);
  assert.ok(read.glyphs > 0);
  assert.equal(read.stray, 0);
  for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
});
