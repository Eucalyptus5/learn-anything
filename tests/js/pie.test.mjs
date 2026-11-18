import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const PIE = read("./fixtures/scenes/pie.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const SHARES = PIE.expected.shares.budget;
const TURN = 2 * Math.PI;
// A probe reports each dial rounded to three places.
const ROUNDED = 1e-3;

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

function loaded(data = PIE.scene) {
  const mounted = mount();
  fired(mounted.runtime.load({ scene_id: "pie", version: 1, data }));
  return mounted;
}

// Clockwise from straight up, in stage pixels where y grows downward, in [0, 2 pi).
function bearing([x0, y0], [x1, y1]) {
  return (Math.atan2(x1 - x0, y0 - y1) + TURN) % TURN;
}

function slices(surface) {
  return [...surface.records.entries()]
    .filter(([id]) => id.startsWith("budget:slice:"))
    .sort(([a], [b]) => Number(a.split(":")[2]) - Number(b.split(":")[2]))
    .map(([, record]) => {
      const [centre, first, ...rest] = record.points;
      const from = bearing(centre, first);
      const span = (bearing(centre, rest.at(-1)) - from + TURN) % TURN || TURN;
      return { from, span, role: record.role };
    });
}

function names(surface) {
  const shown = new Set();
  for (const [id, record] of surface.records.entries()) {
    if (id.startsWith("budget:name:") && record.opacity > 0) shown.add(Number(id.split(":")[2]));
  }
  return [...shown].sort((a, b) => a - b);
}

test("show of each pie step equals playing up to it, dials and positions alike", () => {
  const shown = loaded();
  const played = loaded();
  for (let n = 1; n <= PIE.scene.steps.length; n += 1) {
    fired(played.runtime.play(n));
    const end = settle(played.clock, played.runtime);
    const report = fired(shown.runtime.show(n)).report;
    within(end.dials, report.dials, `step ${n} dials`);
    within(end, report, `step ${n}`);
    assert.deepEqual(report.positions, { axes: {}, points: {}, segments: {}, curves: {} });
  }
});

test("each slice turns through its value's share of the circle, clockwise from the top", () => {
  const { runtime, surface, clock } = loaded();
  const report = fired(runtime.show(PIE.scene.steps.length)).report;
  clock.advance(FRAME);
  assert.equal(report.failed, null);
  const drawn = slices(surface);
  assert.equal(drawn.length, SHARES.length);
  let before = 0;
  drawn.forEach(({ from, span }, i) => {
    assert.ok(Math.abs(from - ((TURN * before) % TURN)) <= 1e-6, `slice ${i} starts at ${from}`);
    assert.ok(Math.abs(span / TURN - SHARES[i]) <= 1e-6, `slice ${i} spans ${span / TURN}`);
    before += SHARES[i];
  });
  const roles = drawn.map(({ role }) => role);
  roles.forEach((role, i) => assert.notEqual(role, roles[(i + 1) % roles.length], `slice ${i}`));
  assert.deepEqual(names(surface), [0, 1, 2, 3]);
  assert.deepEqual(
    report.labels.map((label) => [label.owner, label.text]),
    [["budget", PIE.expected.labels.budget]],
  );
});

test("draw sweeps the slices in clockwise and writes a name once its slice is half swept", () => {
  const { runtime, surface, clock } = loaded();
  fired(runtime.play(1));
  let seen = 0;
  for (let report = runtime.probe(); !report.settled; report = runtime.probe()) {
    clock.advance(FRAME);
    const drawn = runtime.probe().dials["budget.drawn"];
    if (!(drawn > 0 && drawn < 1)) continue;
    seen += 1;
    const swept = slices(surface).reduce((sum, { span }) => sum + span, 0);
    assert.ok(Math.abs(swept - TURN * drawn) <= TURN * ROUNDED, `${swept} at drawn ${drawn}`);
    let before = 0;
    const halfway = SHARES.map((share) => {
      before += share;
      return before - share / 2;
    });
    const expected = halfway.flatMap((middle, i) => (middle <= drawn + ROUNDED ? [i] : []));
    const written = names(surface);
    assert.ok(written.every((i) => expected.includes(i)), `${written} at drawn ${drawn}`);
  }
  assert.ok(seen >= 3, `${seen} frames mid-draw`);
});

test("a single slice is the whole circle and draws no edge", () => {
  const data = structuredClone(PIE.scene);
  const budget = data.objects.find((object) => object.name === "budget");
  budget.settings.items.items = budget.settings.items.items.slice(0, 1);
  const { runtime, surface, clock } = loaded(data);
  assert.equal(fired(runtime.show(1)).report.failed, null);
  clock.advance(FRAME);
  const [whole] = slices(surface);
  assert.ok(Math.abs(whole.span - TURN) <= 1e-6, `${whole.span}`);
  assert.equal([...surface.records.keys()].filter((id) => id.includes(":edge:")).length, 0);
});

test("a fifth slice beside the first takes the second's colour, so no neighbours match", () => {
  const data = structuredClone(PIE.scene);
  const budget = data.objects.find((object) => object.name === "budget");
  const fifth = structuredClone(budget.settings.items.items[0]);
  fifth.items[0].name = "leisure";
  budget.settings.items.items.push(fifth);
  const { runtime, surface, clock } = loaded(data);
  assert.equal(fired(runtime.show(1)).report.failed, null);
  clock.advance(FRAME);
  const roles = slices(surface).map(({ role }) => role);
  assert.equal(roles.length, 5);
  assert.equal(roles[4], roles[1]);
  roles.forEach((role, i) => assert.notEqual(role, roles[(i + 1) % roles.length], `slice ${i}`));
});

test("each slice name reaches the labels as text, around its own ink, outside the circle", () => {
  const texts = shownTexts({ scene: PIE.scene, name: "budget", theme: THEME });
  assert.equal(texts.boxes.length, SHARES.length);
  assert.ok(texts.glyphs > 0);
  assert.equal(texts.stray, 0);
  for (const off of texts.off) assert.ok(off <= 1e-6, `${off}`);
  const { runtime, surface, clock } = loaded();
  fired(runtime.show(PIE.scene.steps.length));
  clock.advance(FRAME);
  const rim = surface.records.get("budget:rim").points;
  const xs = rim.map(([x]) => x);
  const ys = rim.map(([, y]) => y);
  const centre = [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2];
  const r = (Math.max(...xs) - Math.min(...xs)) / 2;
  for (const { x, y, w, h } of texts.boxes) {
    const nearest = [
      Math.min(Math.max(centre[0], x), x + w),
      Math.min(Math.max(centre[1], y), y + h),
    ];
    assert.ok(Math.hypot(nearest[0] - centre[0], nearest[1] - centre[1]) > r, `${x}, ${y}`);
  }
});
