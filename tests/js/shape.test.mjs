import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { wholeDegrees } from "../../client/motion/shapes.mjs";
import { fixedTypeset, inkedBox, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const SHAPE = read("./fixtures/scenes/shape.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const GAP = THEME.spacing[0];
const ROUNDED = 1e-3;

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

function loaded(data = SHAPE.scene, frame = FRAME) {
  const mounted = mount(frame);
  fired(mounted.runtime.load({ scene_id: "shape", version: 1, data }));
  return mounted;
}

function shown(n) {
  const mounted = loaded();
  assert.equal(fired(mounted.runtime.show(n)).report.failed, null);
  mounted.clock.advance(FRAME);
  return mounted;
}

function sides(surface) {
  return [0, 1, 2].map((i) => surface.records.get(`abc:side:${i}`).points);
}

function glyphs(surface, prefix) {
  return [...surface.records.entries()]
    .filter(([id, record]) => id.startsWith(prefix) && record.kind === "glyph")
    .filter(([, record]) => record.opacity > 0)
    .map(([, record]) => record);
}

function strokes(surface) {
  return [...surface.records.entries()]
    .filter(([id, record]) => id.startsWith("abc:") && record.kind === "stroke")
    .filter(([id, record]) => !id.includes(":highlight:") && record.progress > 0)
    .map(([id, record]) => ({ id, points: record.points }));
}

function texts(surface) {
  const stems = new Map();
  for (const [id, record] of surface.records) {
    if (!id.startsWith("abc:") || record.kind !== "glyph" || record.opacity <= 0) continue;
    const stem = id.replace(/:\d+$/, "");
    stems.set(stem, [...(stems.get(stem) ?? []), record]);
  }
  return new Map([...stems].map(([stem, records]) => [stem, inkedBox(records)]));
}

function distance([x, y], [a, b]) {
  const d = [b[0] - a[0], b[1] - a[1]];
  const length = d[0] * d[0] + d[1] * d[1];
  const t = Math.max(0, Math.min(1, ((x - a[0]) * d[0] + (y - a[1]) * d[1]) / length));
  return Math.hypot(x - (a[0] + t * d[0]), y - (a[1] + t * d[1]));
}

// A segment meets a box when it crosses it or passes nearer than the gap to any of its edges.
function nearest(box, [a, b]) {
  const steps = 64;
  let least = Infinity;
  for (let k = 0; k <= steps; k += 1) {
    const at = [a[0] + ((b[0] - a[0]) * k) / steps, a[1] + ((b[1] - a[1]) * k) / steps];
    const dx = Math.max(0, box.x - at[0], at[0] - box.x - box.w);
    const dy = Math.max(0, box.y - at[1], at[1] - box.y - box.h);
    least = Math.min(least, Math.hypot(dx, dy));
  }
  const corners = [
    [box.x, box.y],
    [box.x + box.w, box.y],
    [box.x, box.y + box.h],
    [box.x + box.w, box.y + box.h],
  ];
  return Math.min(least, ...corners.map((corner) => distance(corner, [a, b])));
}

test("show of each shape step equals playing up to it, dials and positions alike", () => {
  const showing = loaded();
  const played = loaded();
  for (let n = 1; n <= SHAPE.scene.steps.length; n += 1) {
    fired(played.runtime.play(n));
    const end = settle(played.clock, played.runtime);
    const report = fired(showing.runtime.show(n)).report;
    within(end.dials, report.dials, `step ${n} dials`);
    within(end, report, `step ${n}`);
  }
});

test("each step draws the corners true to one scale, which holds still as a corner moves", () => {
  let unit = null;
  SHAPE.expected.corners.forEach((world, n) => {
    const { surface } = shown(n + 1);
    const drawn = sides(surface).map(([from]) => from);
    const scale = Math.hypot(drawn[1][0] - drawn[0][0], drawn[1][1] - drawn[0][1]) / 6;
    unit ??= scale;
    assert.ok(Math.abs(scale - unit) <= 1e-6, `step ${n + 1} scale ${scale}, not ${unit}`);
    world.forEach(([x, y], i) => {
      const at = [drawn[0][0] + x * scale, drawn[0][1] - y * scale];
      assert.ok(Math.hypot(at[0] - drawn[i][0], at[1] - drawn[i][1]) <= 1e-6, `corner ${i}`);
    });
  });
});

test("each length and angle is written with as many glyphs as its number holds", () => {
  SHAPE.expected.degrees.forEach((degrees, n) => {
    const { surface } = shown(n + 1);
    degrees.forEach((each, i) => {
      assert.equal(glyphs(surface, `abc:angle:${i}:`).length, `${each}`.length + 1, `angle ${i}`);
    });
    SHAPE.expected.lengths[n].forEach((each, i) => {
      assert.equal(glyphs(surface, `abc:number:${i}:`).length, each.length, `side ${i}`);
    });
    const height = SHAPE.expected.height.replace(/ /g, "").length;
    assert.equal(glyphs(surface, "abc:height:label:").length, height);
  });
});

test("whole degrees keep equal angles equal and add up to the shape's total", () => {
  assert.deepEqual(wholeDegrees([71.565, 30.964, 77.471]), [72, 31, 77]);
  assert.deepEqual(wholeDegrees([36.87, 71.565, 71.565]), [36, 72, 72]);
  assert.deepEqual(wholeDegrees([45, 45, 90]), [45, 45, 90]);
  assert.deepEqual(wholeDegrees([89.9999999, 36.8698976, 53.1301024]), [90, 37, 53]);
  assert.deepEqual(wholeDegrees(Array(8).fill(135)), Array(8).fill(135));
  const parallelogram = wholeDegrees([60.25, 119.75, 60.25, 119.75]);
  assert.equal(parallelogram[0], parallelogram[2]);
  assert.equal(parallelogram.reduce((sum, each) => sum + each, 0), 360);
  const equilateral = [60.4, 60.3, 59.3];
  assert.equal(wholeDegrees(equilateral).reduce((sum, each) => sum + each, 0), 180);
});

test("a right angle shows its square and no arc, and the height its foot", () => {
  const before = shown(1).surface;
  assert.ok(before.records.has("abc:arc:2"));
  assert.ok(!before.records.has("abc:square:2"));
  const after = shown(2).surface;
  assert.ok(after.records.has("abc:square:2"));
  assert.ok(!after.records.has("abc:arc:2"));
  const [apex, foot] = after.records.get("abc:height").points;
  const [a, b] = sides(after)[0];
  assert.ok(Math.abs(foot[1] - a[1]) <= 1e-6);
  assert.ok(Math.abs(foot[0] - (a[0] + b[0]) / 2) <= 1e-6);
  assert.ok(apex[1] < foot[1]);
  assert.ok(after.records.has("abc:foot"));
});

test("no line of the shape comes within the gap of its text, and no two texts meet", () => {
  for (let n = 1; n <= SHAPE.scene.steps.length; n += 1) {
    const { surface } = shown(n);
    const boxes = [...texts(surface)];
    assert.ok(boxes.length >= 9, `${boxes.length} texts at step ${n}`);
    for (const [stem, box] of boxes) {
      for (const { id, points } of strokes(surface)) {
        for (let k = 1; k < points.length; k += 1) {
          const gap = nearest(box, [points[k - 1], points[k]]);
          assert.ok(gap >= GAP - 0.5, `${id} is ${gap} from ${stem} at step ${n}`);
        }
      }
    }
    boxes.forEach(([a, p], i) => {
      for (const [b, q] of boxes.slice(i + 1)) {
        const clear =
          q.x >= p.x + p.w || p.x >= q.x + q.w || q.y >= p.y + p.h || p.y >= q.y + q.h;
        assert.ok(clear, `${a} meets ${b} at step ${n}`);
      }
    });
  }
});

test("draw strokes the sides in turn, then the marks, then writes the names and numbers", () => {
  const { runtime, surface, clock } = loaded(SHAPE.scene, 1000 / 60);
  fired(runtime.play(1));
  let seen = 0;
  for (let report = runtime.probe(); !report.settled; report = runtime.probe()) {
    clock.advance(1000 / 60);
    const drawn = runtime.probe().dials["abc.drawn"];
    if (!(drawn > ROUNDED && drawn < 1 - ROUNDED)) continue;
    seen += 1;
    const progress = [0, 1, 2].map((i) => surface.records.get(`abc:side:${i}`)?.progress ?? 0);
    for (let i = 1; i < 3; i += 1) {
      if (progress[i] > 0) assert.ok(progress[i - 1] >= 1 - 1e-9, `${progress}`);
    }
    const closed = progress.every((done) => done >= 1 - 1e-9);
    const arc = surface.records.get("abc:arc:0")?.progress ?? 0;
    if (!closed) assert.equal(arc, 0, `arc before the sides close at ${drawn}`);
    const marked = arc >= 1 - 1e-9;
    const own = ["name", "number", "angle", "height"].flatMap((part) =>
      glyphs(surface, `abc:${part}:`),
    );
    if (!marked) assert.equal(own.length, 0, `text at drawn ${drawn}`);
  }
  assert.ok(seen >= 10, `${seen} frames mid-draw`);
  assert.ok(glyphs(surface, "abc:name:").length === 3);
});

test("every name and number reaches the labels as text, around its own ink", () => {
  const found = shownTexts({ scene: SHAPE.scene, name: "abc", theme: THEME });
  assert.ok(found.boxes.length >= 9);
  assert.ok(found.glyphs > 0);
  assert.equal(found.stray, 0);
  for (const off of found.off) assert.ok(off <= 1e-6, `${off}`);
});
