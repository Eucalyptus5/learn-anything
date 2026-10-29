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
const STACK = read("./fixtures/scenes/stack.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = STACK.scene.steps.length;
const { steps: HELD, frames: FRAMES } = STACK.expected;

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
  const loaded = runtime.load({ scene_id: "stack", version: 1, data: STACK.scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded).slice(0, 400));
  return { surface, clock, runtime };
}

function settle({ clock, runtime }, fired) {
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
  for (let step = 1; step <= n; step += 1) report = settle(mounted, mounted.runtime.play(step));
  return report;
}

function shownAt(n) {
  const mounted = mount();
  const shown = mounted.runtime.show(n);
  assert.equal(shown.outcome, "fired", JSON.stringify(shown).slice(0, 400));
  mounted.clock.advance(FRAME);
  return { report: mounted.runtime.probe(), surface: mounted.surface };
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

function boxes(report) {
  return report.objects
    .filter((object) => object.kind === "item")
    .sort((a, b) => b.box.y - a.box.y)
    .map(({ name, box }) => ({ name: name.slice("calls.".length), box }));
}

function at(report, item) {
  return boxes(report).find(({ name }) => name === item)?.box;
}

function glyphs(surface, prefix) {
  return [...surface.records]
    .filter(([id, record]) => id.startsWith(prefix) && record.kind === "glyph")
    .map(([, record]) => inkedBox([record]));
}

function inside(ink, box) {
  return (
    ink.x >= box.x &&
    ink.y >= box.y &&
    ink.x + ink.w <= box.x + box.w &&
    ink.y + ink.h <= box.y + box.h
  );
}

test("show of each stack step equals playing up to it, dials and positions alike", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const { report: restored } = shownAt(n);
    within(restored.dials, played.dials, `step ${n} dials`);
    within(restored.positions, played.positions, `step ${n} positions`);
    within(restored.objects, played.objects, `step ${n} objects`);
    within(restored.labels, played.labels, `step ${n} labels`);
  }
});

test("the boxes stand bottom first, one size and a gap apart, on a floor that holds still", () => {
  const floors = new Set();
  const bottoms = new Set();
  for (let n = 1; n <= STEPS; n += 1) {
    const { report, surface } = shownAt(n);
    const pile = boxes(report);
    assert.deepEqual(
      pile.map(({ name }) => name),
      HELD[n - 1],
      `step ${n}`,
    );
    const [first] = pile;
    for (const { box } of pile) {
      assert.ok(Math.abs(box.w - first.box.w) <= 1e-9 && Math.abs(box.h - first.box.h) <= 1e-9);
      assert.ok(Math.abs(box.x - first.box.x) <= 1e-9, `step ${n}: the pile is one column`);
    }
    pile.slice(1).forEach(({ box }, i) => {
      const gap = pile[i].box.y - (box.y + box.h);
      assert.ok(gap > THEME.widths.regular, `step ${n}: boxes ${i} and ${i + 1} ${gap} apart`);
    });
    const floor = surface.records.get("calls:floor");
    const [[left, y], [right, level]] = floor.points;
    assert.equal(y, level);
    assert.ok(left < first.box.x && right > first.box.x + first.box.w, `step ${n}: floor width`);
    assert.ok(y > first.box.y + first.box.h + THEME.widths.regular, `step ${n}: floor gap`);
    floors.add(y.toFixed(6));
    bottoms.add((first.box.y + first.box.h).toFixed(6));
  }
  assert.equal(floors.size, 1, [...floors].join(" "));
  assert.equal(bottoms.size, 1, [...bottoms].join(" "));
});

test("push drops the new box from above and pop_top lifts the top one away, the rest still", () => {
  for (const [step, item, entering] of [
    [2, "fact3", true],
    [4, "fact1", false],
  ]) {
    const mounted = mount();
    const { clock, runtime } = mounted;
    assert.equal(runtime.show(step - 1).outcome, "fired");
    clock.advance(FRAME);
    const before = runtime.probe();
    const [[plan]] = STACK.scene.steps[step - 1].stages;
    assert.equal(plan.verb, entering ? "push" : "pop_top");
    assert.equal(runtime.play(step).outcome, "fired");
    clock.advance(FRAME);
    const start = runtime.probe();
    clock.advance((plan.duration_s * 1000) / 2 - FRAME);
    const middle = runtime.probe();
    assert.equal(middle.settled, false);
    const end = settle(mounted, { outcome: "fired" });
    const [a, b] = [at(start, item).y, at(middle, item).y];
    if (entering) {
      assert.ok(a < b && b < at(end, item).y, `${item} drops: ${a} ${b} ${at(end, item).y}`);
    } else {
      assert.ok(at(before, item).y > a && a > b, `${item} lifts: ${a} ${b}`);
      assert.equal(at(end, item), undefined);
    }
    for (const kept of HELD[step - 1].filter((name) => name !== item)) {
      for (const report of [start, middle, end]) {
        assert.ok(Math.abs(at(report, kept).y - at(before, kept).y) <= 1e-9, `${kept} stays`);
      }
    }
  }
});

test("a box given values writes them under its name, both inside the box", () => {
  const { report, surface } = shownAt(3);
  const names = glyphs(surface, "calls:text:");
  const values = glyphs(surface, "calls:value:");
  const pile = boxes(report);
  assert.deepEqual(Object.keys(FRAMES).sort(), pile.map(({ name }) => name).sort());
  for (const { name, box } of pile) {
    const own = names.filter((ink) => inside(ink, box));
    const held = values.filter((ink) => inside(ink, box));
    assert.equal(own.length, name.length, name);
    assert.equal(held.length, FRAMES[name].replaceAll(" ", "").length, name);
    const under = Math.max(...own.map((ink) => ink.y + ink.h));
    assert.ok(under < Math.min(...held.map((ink) => ink.y)), `${name}: values sit under it`);
  }
  const caption = glyphs(surface, "calls:label").length;
  assert.equal(names.length + values.length, glyphs(surface, "calls:").length - caption);
});

test("each box name and its values reach the labels as text, around their own ink", () => {
  const read = shownTexts({ scene: STACK.scene, name: "calls", theme: THEME });
  assert.equal(read.boxes.length, 2 * HELD.at(-1).length);
  assert.ok(read.glyphs > 0);
  assert.equal(read.stray, 0);
  for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
});

test("a stack that never holds a box draws its floor alone", () => {
  const settings = { items: { kind: "list", items: [] } };
  const object = { name: "s", kind: "stack", region: "stage", settings };
  const kit = { theme: THEME, zoom: 1, env: {}, glyphs: { get: fixedTypeset() } };
  const traces = { "s.items": [[]] };
  const { w, h } = BLOCKS.stack.measure(object, { ...kit, traces, values: { "s.items": 0 } });
  assert.ok(w > 0 && h > 0);
  const drawn = BLOCKS.stack.draw(object, {
    ...kit,
    traces,
    values: { "s.items": 0 },
    box: { x: 0, y: 0, w, h },
  });
  assert.deepEqual(
    drawn.records.map(({ id }) => id),
    ["s:floor"],
  );
  assert.deepEqual(drawn.parts, []);
});
