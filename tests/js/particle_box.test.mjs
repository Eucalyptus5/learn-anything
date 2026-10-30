import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { Budget, evaluate } from "../../client/motion/evaluate.mjs";
import { createGlyphCache } from "../../client/motion/glyphs.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { swarm } from "../../client/motion/particles.mjs";
import { radius } from "../../client/motion/primitives.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const BOX = read("./fixtures/scenes/particle_box.json");
const FRAME = 50;
const SETTLE = 20000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const FRAME_BOX = { x: 64, y: 64, w: 1000, h: 750 };
const HALF = THEME.widths.regular / 2;

function mount(frame) {
  const surface = recordingSurface();
  const clock = manualClock(frame);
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

function loaded(data = BOX.scene, frame = FRAME) {
  const mounted = mount(frame);
  fired(mounted.runtime.load({ scene_id: "particle_box", version: 1, data }));
  return mounted;
}

// The fixture's box with some settings replaced and others left out.
function gas(update = {}, dropped = []) {
  const object = structuredClone(BOX.scene.objects.find((each) => each.name === "gas"));
  object.settings = { ...object.settings, ...update };
  for (const key of dropped) delete object.settings[key];
  return object;
}

function ref(name) {
  return { index: null, kind: "ref", name };
}

function number(value) {
  return { kind: "number", value };
}

function grouped(pairs) {
  const items = pairs.map(([name, count]) => ({
    kind: "tuple",
    items: [ref(name), typeof count === "number" ? number(count) : ref(count)],
  }));
  const trees = pairs.map(([, count]) =>
    typeof count === "number" ? { kind: "num", value: count } : { kind: "name", id: count },
  );
  const tree = trees.length === 1 ? trees[0] : { kind: "tuple", items: trees };
  return { items: { kind: "list", items }, counts: { kind: "expr", params: [], tree } };
}

// One frame of the block alone, as drawObjects hands it its context, with every label it asks
// for kept so its key can be read back.
function drawn(object, values, env = {}) {
  const cache = createGlyphCache(fixedTypeset());
  const asked = [];
  const glyphs = {
    get(input) {
      asked.push(input.label);
      return cache.get(input);
    },
  };
  const ctx = {
    theme: THEME,
    glyphs,
    evaluate,
    Budget,
    values: { "gas.drawn": 1, ...values },
    env: { ...values, ...env },
    traces: {},
    dials: {},
    box: FRAME_BOX,
    zoom: 1,
  };
  const result = BLOCKS.particle_box.draw(object, ctx);
  assert.ok(!Object.hasOwn(result, "error"), JSON.stringify(result));
  const records = new Map(result.records.map(({ id, record }) => [id, record]));
  return { records, asked, result };
}

function dots(records) {
  return [...records.entries()].filter(([id]) => id.startsWith("gas:dot:"));
}

function frameOf(records) {
  const xs = records.get("gas:box").points.map(([x]) => x);
  const ys = records.get("gas:box").points.map(([, y]) => y);
  const [left, right] = [Math.min(...xs), Math.max(...xs)];
  return { left, right, top: Math.min(...ys), bottom: Math.max(...ys) };
}

test("show of each particle box step equals playing up to it, dials and positions alike", () => {
  const shown = loaded();
  const played = loaded();
  for (let n = 1; n <= BOX.scene.steps.length; n += 1) {
    fired(played.runtime.play(n));
    const end = settle(played.clock, played.runtime);
    const report = fired(shown.runtime.show(n)).report;
    within(end.dials, report.dials, `step ${n} dials`);
    within(end, report, `step ${n}`);
  }
});

test("the same moment puts every dot in the same place, however the scene got there", () => {
  const shown = loaded();
  fired(shown.runtime.show(2));
  shown.clock.advance(FRAME);
  const played = loaded();
  for (const n of [1, 2]) {
    fired(played.runtime.play(n));
    settle(played.clock, played.runtime);
  }
  const place = (surface) =>
    [...surface.records.entries()]
      .filter(([id]) => id.startsWith("gas:dot:"))
      .map(([id, record]) => [id, record.at, record.role]);
  assert.equal(place(shown.surface).length, 80);
  assert.deepEqual(place(played.surface), place(shown.surface));
  const again = drawn(gas(), { t: 13.7 });
  assert.deepEqual(dots(drawn(gas(), { t: 13.7 }).records), dots(again.records));
});

test("each group keeps to its side of the wall until it lifts, then they mix", () => {
  const before = drawn(gas(), { t: 3.9 }).records;
  const wall = before.get("gas:wall").points[0][0];
  const sides = (records, group) =>
    dots(records)
      .filter(([id]) => id.startsWith(`gas:dot:${group}:`))
      .map(([, record]) => record.at[0]);
  const r = radius(dots(before)[0][1].size, THEME);
  assert.ok(sides(before, 0).every((x) => x <= wall - HALF - r + 1e-6));
  assert.ok(sides(before, 1).every((x) => x >= wall + HALF + r - 1e-6));
  const after = drawn(gas(), { t: 48 }).records;
  assert.equal(after.has("gas:wall"), false);
  assert.ok(sides(after, 0).some((x) => x > wall));
  assert.ok(sides(after, 1).some((x) => x < wall));
  const rising = drawn(gas(), { t: 4.5 }).records.get("gas:wall").points;
  assert.ok(rising[1][1] < before.get("gas:wall").points[1][1]);
});

test("no dot crosses the middle while any of the wall still stands", () => {
  let standing = 0;
  for (let t = 3.5; t <= 8; t += 0.1) {
    const { records } = drawn(gas(), { t });
    const wall = records.get("gas:wall");
    if (wall === undefined) continue;
    standing += 1;
    const x = wall.points[0][0];
    for (const [id, record] of dots(records)) {
      const r = radius(record.size, THEME);
      const clear = id.startsWith("gas:dot:0:")
        ? record.at[0] <= x - HALF - r + 1e-6
        : record.at[0] >= x + HALF + r - 1e-6;
      assert.ok(clear, `${id} meets the wall at t ${t.toFixed(1)}`);
    }
  }
  assert.ok(standing > 30, `the wall stood in ${standing} of the sampled moments`);
});

test("the first example's dots are small enough that no pile of more than four overlaps", () => {
  for (let t = 0; t <= 48; t += 0.4) {
    const placed = dots(drawn(gas(), { t }).records).map(([, record]) => record);
    const reach = 2 * radius(placed[0].size, THEME);
    const seen = placed.map(() => false);
    for (let i = 0; i < placed.length; i += 1) {
      if (seen[i]) continue;
      seen[i] = true;
      const pile = [i];
      for (let n = 0; n < pile.length; n += 1) {
        const [x, y] = placed[pile[n]].at;
        placed.forEach((other, k) => {
          if (seen[k] || Math.hypot(other.at[0] - x, other.at[1] - y) >= reach) return;
          seen[k] = true;
          pile.push(k);
        });
      }
      assert.ok(pile.length <= 4, `${pile.length} dots overlap in one pile at t ${t.toFixed(1)}`);
    }
  }
});

test("every dot stays inside the box at every moment, its rim clear of the walls", () => {
  for (let t = 0; t <= 48; t += 0.8) {
    const { records } = drawn(gas(), { t });
    const { left, right, top, bottom } = frameOf(records);
    for (const [id, record] of dots(records)) {
      const r = radius(record.size, THEME);
      const [x, y] = record.at;
      assert.ok(x - r >= left + HALF - 1e-6 && x + r <= right - HALF + 1e-6, `${id} at ${t}`);
      assert.ok(y - r >= top + HALF - 1e-6 && y + r <= bottom - HALF + 1e-6, `${id} at ${t}`);
    }
  }
});

test("the first example's walk, played at thirty frames a second, keeps every dot followable", () => {
  const { runtime, surface, clock } = loaded(BOX.scene, 1000 / 30);
  fired(runtime.play(1));
  settle(clock, runtime);
  fired(runtime.play(2));
  const places = () => new Map(dots(surface.records));
  let last = places();
  let frames = 0;
  let fastest = 0;
  const travelled = new Map();
  for (let report = runtime.probe(); !report.settled; report = runtime.probe()) {
    clock.advance(1000 / 30);
    frames += 1;
    const now = places();
    for (const [id, record] of now) {
      const [x, y] = last.get(id).at;
      const far = Math.hypot(record.at[0] - x, record.at[1] - y);
      assert.ok(far <= radius(record.size, THEME), `${id} jumps ${far} in frame ${frames}`);
      fastest = Math.max(fastest, far);
      travelled.set(id, (travelled.get(id) ?? 0) + far);
    }
    last = now;
  }
  assert.ok(frames >= 8 * 30, `the walk took ${frames} frames`);
  const { left, right } = frameOf(surface.records);
  const typical = [...travelled.values()].sort((a, b) => a - b)[travelled.size >> 1];
  assert.ok(typical > (right - left) / 2, `a typical dot flew ${typical}`);
  assert.ok(fastest > 0);
});

test("a count dial adds dots and leaves the dots already there in their places", () => {
  const object = gas({ ...grouped([["oxygen", 40], ["nitrogen", "k"]]) });
  const few = dots(drawn(object, { t: 8 }, { k: 10 }).records);
  const more = new Map(dots(drawn(object, { t: 8 }, { k: 20 }).records));
  assert.equal(few.length, 50);
  assert.equal(more.size, 60);
  for (const [id, record] of few) assert.deepEqual(more.get(id).at, record.at, id);
});

test("a hotter box carries every dot as far in half the time", () => {
  const air = grouped([["air", 30]]);
  const cool = dots(drawn(gas(air, ["wall"]), { t: 6 }).records);
  const hot = new Map(dots(drawn(gas({ ...air, rate: number(2) }, ["wall"]), { t: 3 }).records));
  for (const [id, record] of cool) {
    hot.get(id).at.forEach((value, axis) => assert.ok(Math.abs(value - record.at[axis]) <= 1e-6));
  }
});

test("the counter counts more wall hits in a hotter box and in a squeezed one", () => {
  const air = grouped([["air", 60]]);
  const counted = (update, t = 10) => {
    const { asked } = drawn(gas({ ...air, ...update }, ["wall"]), { t });
    const line = asked.filter((text) => text.startsWith("wall hits ")).at(-1);
    return Number(line.slice("wall hits ".length));
  };
  const plain = counted({});
  assert.ok(plain > 0);
  assert.ok(counted({ rate: number(2) }) > 1.5 * plain);
  assert.ok(counted({ capacity: number(0.5) }) > 1.2 * plain);
  const squeezed = drawn(gas({ ...air, capacity: number(0.5) }, ["wall"]), { t: 10 }).records;
  const face = squeezed.get("gas:piston").points[0][0];
  for (const [, record] of dots(squeezed)) {
    assert.ok(record.at[0] + radius(record.size, THEME) <= face - HALF + 1e-6);
  }
});

test("a reaction turns both dots that meet and keeps the dots counted", () => {
  const react = { kind: "tuple", items: [ref("sick"), ref("well"), ref("sick")] };
  const object = gas({ ...grouped([["well", 39], ["sick", 1]]), react }, ["wall", "count"]);
  let last = 1;
  for (const t of [0, 10, 25, 40]) {
    const { records, asked } = drawn(object, { t });
    const sick = dots(records).filter(([, record]) => record.role === "warning").length;
    assert.ok(sick >= last, `${sick} sick at ${t}`);
    assert.equal(dots(records).length, 40);
    assert.ok(asked.includes(`sick ${sick}`) && asked.includes(`well ${40 - sick}`), `${asked}`);
    last = sick;
  }
  assert.ok(last > 1, "nobody caught it");
});

test("a solid sits packed on the floor and a gas fills the box", () => {
  const water = grouped([["water", 48]]);
  const object = gas(water, ["wall", "count"]);
  const solid = drawn(gas({ ...water, phase: number(0) }, ["wall", "count"]), { t: 5 }).records;
  const { top, bottom } = frameOf(solid);
  const heights = dots(solid).map(([, record]) => record.at[1]);
  assert.ok(Math.min(...heights) > top + (bottom - top) / 2, "the solid floats");
  const free = dots(drawn(object, { t: 5 }).records).map(([, record]) => record.at[1]);
  assert.ok(Math.min(...free) < top + (bottom - top) / 3, "the gas lies on the floor");
});

test("a trailed dot leaves a trail that darkens up to where it is now", () => {
  const trail = { kind: "text", text: "pollen" };
  const object = gas({ ...grouped([["water", 20], ["pollen", 1]]), trail }, ["wall"]);
  const { records } = drawn(object, { t: 9 });
  const pieces = [...records.entries()].filter(([id]) => id.startsWith("gas:trail:"));
  assert.equal(pieces.length, 8);
  const shades = pieces.map(([, record]) => record.opacity);
  assert.ok(shades.every((each, n) => n === 0 || each > shades[n - 1]));
  const head = pieces.at(-1)[1].points.at(-1);
  const dot = records.get("gas:dot:1:0").at;
  head.forEach((value, axis) => assert.ok(Math.abs(value - dot[axis]) <= 1e-6));
});

test("draw strokes the box first, then sets the dots in one by one", () => {
  const { runtime, surface, clock } = loaded(BOX.scene, 1000 / 60);
  fired(runtime.play(1));
  const order = [];
  for (let n = 0; n < Math.round(THEME.durations.enter * 60) + 10; n += 1) {
    clock.advance(1000 / 60);
    const box = surface.records.get("gas:box")?.progress ?? 0;
    const set = [...surface.records.keys()].filter((id) => id.startsWith("gas:dot:")).length;
    if (set > 0) assert.ok(box >= 1 - 1e-9, `frame ${n}: dots before the box`);
    order.push(set);
  }
  const increments = order.slice(1).map((each, k) => each - order[k]);
  assert.ok(increments.every((each) => each >= 0), `${order}`);
  assert.equal(order.at(-1), 80);
});

test("a box holds at most two hundred dots and no count below 0", () => {
  const object = gas({ ...grouped([["air", "k"], ["helium", 50]]) });
  const count = (k) =>
    swarm(object, evaluate(object.settings.counts.tree, { k }, new Budget(THEME.caps.work)));
  assert.deepEqual(count(150).dots, [150, 50]);
  assert.equal(count(151), null);
  assert.equal(count(-1), null);
  assert.deepEqual(count(2.5).dots, [2, 50]);
});

test("every key line reaches the labels as text, around its own ink", () => {
  const texts = shownTexts({ scene: BOX.scene, name: "gas", theme: THEME });
  assert.ok(texts.glyphs > 0);
  assert.equal(texts.stray, 0);
  for (const off of texts.off) assert.ok(off <= 1e-6, `${off}`);
  assert.deepEqual(BOX.expected.dots, [40, 40]);
});
