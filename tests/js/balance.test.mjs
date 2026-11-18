import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { loads, tipped } from "../../client/motion/data.mjs";
import { Budget, evaluate } from "../../client/motion/evaluate.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, inkedBox, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const BALANCE = read("./fixtures/scenes/balance.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const GAP = THEME.spacing[0];
const HALF = THEME.widths.regular / 2;
const TILT = Math.PI / 12;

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

function settle(clock, runtime, each = () => {}) {
  let report = runtime.probe();
  for (let frames = 0; !report.settled; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    clock.advance(FRAME);
    report = runtime.probe();
    each(report);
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

function loaded(data = BALANCE.scene, frame = FRAME) {
  const mounted = mount(frame);
  fired(mounted.runtime.load({ scene_id: "balance", version: 1, data }));
  return mounted;
}

function scale(data) {
  return data.objects.find((object) => object.name === "s");
}

// The fixture with x weighing w instead of 4, so the beam tips one way or the other.
function weighing(w) {
  const data = structuredClone(BALANCE.scene);
  scale(data).settings.left_weights.tree.items[0] = { kind: "num", value: w };
  return data;
}

function beam(surface) {
  const [left, right] = surface.records.get("s:beam").points;
  return { left, right, turn: Math.atan2(left[1] - right[1], right[0] - left[0]) };
}

function boxes(surface, pan) {
  return [...surface.records.entries()]
    .filter(([id, record]) => id.startsWith(`s:box:${pan}:`) && id.endsWith(":edge"))
    .filter(([, record]) => record.opacity > 0)
    .map(([id, record]) => {
      const xs = record.points.map(([x]) => x);
      const ys = record.points.map(([, y]) => y);
      const [x, y] = [Math.min(...xs), Math.min(...ys)];
      const box = { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
      return { id: id.slice(0, -":edge".length), box, record };
    });
}

function ink(surface, id) {
  const glyphs = [...surface.records.entries()]
    .filter(([key, record]) => key.startsWith(`${id}:text`) && record.kind === "glyph")
    .filter(([, record]) => record.opacity > 0)
    .map(([, record]) => record);
  return glyphs.length === 0 ? null : inkedBox(glyphs);
}

function count(object, env) {
  return loads(object, (tree) => evaluate(tree, env, new Budget(THEME.caps.work)));
}

test("show of each balance step equals playing up to it, dials and positions alike", () => {
  const shown = loaded();
  const played = loaded();
  for (let n = 1; n <= BALANCE.scene.steps.length; n += 1) {
    fired(played.runtime.play(n));
    const end = settle(played.clock, played.runtime);
    const report = fired(shown.runtime.show(n)).report;
    within(end.dials, report.dials, `step ${n} dials`);
    within(end, report, `step ${n}`);
  }
});

test("each pan holds its boxes as listed, each written inside its outline", () => {
  BALANCE.expected.counts.forEach(([left, right], step) => {
    const { runtime, surface, clock } = loaded();
    const report = fired(runtime.show(step + 1)).report;
    clock.advance(FRAME);
    assert.equal(report.failed, null);
    [left, right].forEach((counts, p) => {
      const held = boxes(surface, p);
      assert.equal(held.length, counts.reduce((sum, each) => sum + each, 0), `pan ${p}`);
      counts.forEach((number, i) => {
        const own = held.filter(({ id }) => id.startsWith(`s:box:${p}:${i}:`));
        assert.equal(own.length, number, `pan ${p} kind ${i}`);
        for (const { id, box } of own) {
          const text = ink(surface, id);
          assert.ok(text !== null, `${id} is written`);
          assert.ok(text.x >= box.x + HALF && text.x + text.w <= box.x + box.w - HALF, id);
          assert.ok(text.y >= box.y + HALF && text.y + text.h <= box.y + box.h - HALF, id);
        }
      });
    });
    assert.deepEqual(
      report.labels.map((label) => [label.owner, label.text]),
      [["s", BALANCE.expected.labels.s]],
    );
  });
});

test("the beam stays level while one dial takes the same boxes off both pans", () => {
  const { runtime, surface, clock } = loaded();
  let shown = null;
  for (const n of [1, 2]) {
    fired(runtime.play(n));
    shown = settle(clock, runtime);
  }
  // Each box is placed inside the balance's own box, since a later step may frame the board anew.
  const placed = (report) => {
    const s = report.objects.find(({ name }) => name === "s").box;
    return new Map(
      [0, 1]
        .flatMap((p) => boxes(surface, p))
        .map(({ id, box }) => [
          id,
          [(box.x - s.x) / s.w, (box.y - s.y) / s.h, box.w / s.w, box.h / s.h],
        ]),
    );
  };
  const before = placed(shown);
  fired(runtime.play(3));
  const seen = new Set();
  const end = settle(clock, runtime, () => {
    assert.ok(Math.abs(beam(surface).turn) <= 1e-9, `turn ${beam(surface).turn}`);
    const fading = [0, 1].map((p) =>
      boxes(surface, p).filter(({ record }) => record.opacity < 1 - 1e-9).length,
    );
    seen.add(fading.join(","));
  });
  assert.ok(seen.has("1,1"), `fading ${[...seen]}`);
  assert.ok(!seen.has("1,0") && !seen.has("0,1"), `fading ${[...seen]}`);
  for (const [id, place] of placed(end)) {
    place.forEach((value, n) => {
      const was = before.get(id)[n];
      assert.ok(Math.abs(value - was) <= 1e-4, `${id} ${n}: ${value} is not ${was}`);
    });
  }
});

test("the beam tips down toward the heavier pan, never past its most", () => {
  const level = loaded();
  fired(level.runtime.show(1));
  level.clock.advance(FRAME);
  assert.ok(Math.abs(beam(level.surface).turn) <= 1e-9);
  let last = -Infinity;
  for (const w of [5, 7, 40, 4000]) {
    const { runtime, surface, clock } = loaded(weighing(w));
    assert.equal(fired(runtime.show(1)).report.failed, null);
    clock.advance(FRAME);
    const { left, right, turn } = beam(surface);
    assert.ok(left[1] > right[1], `left pan down at ${w}`);
    assert.ok(turn > last && turn <= TILT + 1e-9, `turn ${turn} at ${w}`);
    last = turn;
  }
  const { runtime, surface, clock } = loaded(weighing(1));
  fired(runtime.show(1));
  clock.advance(FRAME);
  const { left, right } = beam(surface);
  assert.ok(right[1] > left[1], "right pan down");
});

test("each pan's boxes sit on its floor and stay clear of the stand", () => {
  const { runtime, surface, clock } = loaded(weighing(40));
  fired(runtime.show(1));
  clock.advance(FRAME);
  const stand = surface.records.get("s:stand").points;
  const apex = stand[1];
  [0, 1].forEach((p) => {
    const pan = surface.records.get(`s:pan:${p}`).points;
    const floor = pan[1][1];
    const held = boxes(surface, p);
    const lowest = Math.max(...held.map(({ box }) => box.y + box.h));
    assert.ok(Math.abs(floor - lowest - THEME.widths.regular) <= 1e-6, `pan ${p}`);
    for (const { box } of held) {
      assert.ok(box.x >= pan[1][0] - 1e-6 && box.x + box.w <= pan[2][0] + 1e-6, `pan ${p}`);
    }
    const inner = p === 0 ? pan[3][0] : pan[0][0];
    assert.ok(Math.abs(inner - apex[0]) > GAP, `pan ${p} clear of the stand`);
  });
});

test("draw raises the stand, then the beam, then the pans, then sets the boxes one by one", () => {
  const { runtime, surface, clock } = loaded(BALANCE.scene, 1000 / 60);
  fired(runtime.play(1));
  const order = [];
  for (let n = 0; n < Math.round(THEME.durations.enter * 60) + 10; n += 1) {
    clock.advance(1000 / 60);
    const progress = (id) => surface.records.get(id)?.progress ?? 0;
    const stage = [progress("s:stand"), progress("s:beam"), progress("s:pan:0")];
    for (let k = 1; k < stage.length; k += 1) {
      if (stage[k] > 1e-9) assert.ok(stage[k - 1] >= 1 - 1e-9, `frame ${n}: ${stage}`);
    }
    const held = [0, 1].flatMap((p) => boxes(surface, p));
    const set = held.filter(({ record }) => record.progress > 1e-9);
    if (set.length > 0) assert.ok(stage[2] >= 1 - 1e-9, `frame ${n}: boxes before the pans`);
    order.push(set.length);
    if (n === 2) assert.ok(stage[0] <= 1e-9, `the stand at ${stage[0]} on frame 3`);
  }
  const increments = order.slice(1).map((each, k) => each - order[k]);
  assert.ok(increments.every((each) => each >= 0 && each <= 2), `${order}`);
  assert.equal(order.at(-1), 1 + 3 + 7);
});

test("a pan holds at most twelve boxes and no count or weight below 0", () => {
  const object = scale(BALANCE.scene);
  assert.notEqual(count(object, { k: 3 }), null);
  assert.equal(count(object, { k: 9 }), null);
  assert.equal(count(object, { k: -1 }), null);
  const [left, right] = count(object, { k: 3 });
  assert.deepEqual([left.weight, right.weight], [7, 7]);
  assert.equal(tipped([left, right]), 0);
  assert.equal(tipped([{ weight: 0 }, { weight: 0 }]), 0);
  assert.ok(Math.abs(tipped([{ weight: 1 }, { weight: 0 }]) - TILT * Math.tanh(6)) <= 1e-12);
});

test("every box's number or name reaches the labels as text, around its own ink", () => {
  const texts = shownTexts({ scene: BALANCE.scene, name: "s", theme: THEME });
  assert.equal(texts.boxes.length, 1 + 4);
  assert.ok(texts.glyphs > 0);
  assert.equal(texts.stray, 0);
  for (const off of texts.off) assert.ok(off <= 1e-6, `${off}`);
});
