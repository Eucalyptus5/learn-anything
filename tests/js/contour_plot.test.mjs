import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/contour_plot.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { levels: LEVELS, radii: RADII } = FIXTURE.expected;

function mount(scene = FIXTURE.scene) {
  const clock = manualClock(FRAME);
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: {},
  });
  const loaded = runtime.load({ scene_id: "contour_plot", version: 1, data: scene });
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

function units({ origin, scale }, [x, y]) {
  return [(x - origin[0]) / scale[0], (origin[1] - y) / scale[1]];
}

function relabelled(label) {
  const objects = FIXTURE.scene.objects.map((object) =>
    object.name === "hill" ? { ...object, settings: { ...object.settings, label } } : object,
  );
  return { ...FIXTURE.scene, objects };
}

const CAPTION = { kind: "text", line: 2, column: 1, text: "f = 3, 2, 1" };

function overlaps(a, b) {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

function crossed(points, box) {
  const inside = ([x, y]) => x > box.x && x < box.x + box.w && y > box.y && y < box.y + box.h;
  return points.slice(1).some((point, k) => {
    const middle = [(point[0] + points[k][0]) / 2, (point[1] + points[k][1]) / 2];
    return inside(points[k]) || inside(middle);
  });
}

function apart(a, b) {
  return Math.max(b.x - (a.x + a.w), a.x - (b.x + b.w), b.y - (a.y + a.h), a.y - (b.y + b.h));
}

function heightsOf(report) {
  return report.labels.filter((label) => label.owner === "hill");
}

function moved(name, [x, y]) {
  const at = { kind: "tuple", items: [x, y].map((value) => ({ kind: "num", value })) };
  const objects = FIXTURE.scene.objects.map((object) =>
    object.name === name
      ? { ...object, settings: { ...object.settings, at: { ...object.settings.at, tree: at } } }
      : object,
  );
  return { ...FIXTURE.scene, objects };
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

test("each level's longest line is published as a closed curve on its circle", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const shown = shownAt(n);
    within(shown.positions.curves, played.positions.curves, `step ${n} curves`);
    for (const report of [played, shown]) {
      const frame = report.positions.axes.ax;
      const named = Object.keys(report.positions.curves).filter((name) => name.startsWith("hill"));
      assert.deepEqual(named.sort(), LEVELS.hill.map((_, k) => `hill.${k}`));
      for (const [k, radius] of RADII.hill.entries()) {
        const curve = report.positions.curves[`hill.${k}`].map((point) => units(frame, point));
        within(curve.at(-1), curve[0], `hill.${k} closes at step ${n}`);
        for (const [i, [x, y]] of curve.entries()) {
          within(Math.hypot(x, y), radius, `hill.${k}[${i}] at step ${n}`);
        }
      }
    }
  }
});

test("a caption stands beside the first level, so a leader to it starts on that line's box", () => {
  const report = playedTo(STEPS, relabelled(CAPTION));
  const [caption] = report.labels.filter((label) => label.owner === "hill");
  assert.equal(caption.text, CAPTION.text);
  assert.ok(caption.leader, "the caption was placed beside its first level");
  const first = report.positions.curves["hill.0"];
  const [xs, ys] = [first.map(([x]) => x), first.map(([, y]) => y)];
  const [[x, y]] = report.surface.records.get("hill:leader").points;
  const edge = Math.min(
    Math.abs(x - Math.min(...xs)),
    Math.abs(x - Math.max(...xs)),
    Math.abs(y - Math.min(...ys)),
    Math.abs(y - Math.max(...ys)),
  );
  assert.ok(edge <= TOLERANCE, `the leader starts at ${x}, ${y}, off the first level's box`);
  const spans = (value, all) =>
    value >= Math.min(...all) - TOLERANCE && value <= Math.max(...all) + TOLERANCE;
  assert.ok(spans(x, xs) && spans(y, ys), `the leader starts at ${x}, ${y}, outside that box`);
});

test("draw strokes the levels in the order they are listed", () => {
  const mounted = mount();
  const fired = mounted.runtime.play(1);
  assert.equal(fired.outcome, "fired", JSON.stringify(fired).slice(0, 400));
  const seen = new Set();
  for (let frames = 0; ; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    mounted.clock.advance(FRAME);
    const report = mounted.runtime.probe();
    const drawn = report.dials["hill.drawn"];
    const progress = LEVELS.hill.map((_, k) =>
      [...mounted.surface.records]
        .filter(([id]) => id.startsWith(`hill:line:${k}:`))
        .map(([, record]) => record.progress),
    );
    for (const [k, each] of progress.entries()) {
      const expected = Math.min(Math.max(drawn * LEVELS.hill.length - k, 0), 1);
      for (const value of each) within(value, expected, `level ${k} at drawn ${drawn}`);
      if (each.length > 0 && expected > 0 && expected < 1) seen.add(k);
    }
    if (report.settled) break;
  }
  assert.deepEqual([...seen].sort(), [0, 1, 2]);
});

test("a label that writes {level} lists each height as a label of its plot, clear of every line", () => {
  const report = playedTo(STEPS);
  const heights = heightsOf(report);
  assert.deepEqual(
    heights.map((label) => label.text),
    LEVELS.hill.map((level) => `f = ${level}`),
  );
  for (const [k, { box }] of heights.entries()) {
    for (const [id, record] of report.surface.records) {
      if (!id.startsWith("hill:line:")) continue;
      assert.ok(!crossed(record.points, box), `${id} runs through the height of level ${k}`);
    }
    for (const other of heights.slice(k + 1)) {
      assert.ok(apart(box, other.box) >= THEME.geometry.label_gap - 1e-3, `level ${k} crowds`);
    }
  }
  const glyphs = [...report.surface.records.keys()].filter((id) => id.startsWith("hill:label:"));
  const inked = heights.reduce((sum, label) => sum + label.text.replaceAll(" ", "").length, 0);
  assert.equal(glyphs.length, inked, "every height is drawn, not only the first");
  const plain = playedTo(STEPS, relabelled(CAPTION));
  assert.deepEqual(
    heightsOf(plain).map((label) => label.text),
    [CAPTION.text],
  );
});

test("a height whose spot a point covers moves clear of the point", () => {
  const before = playedTo(STEPS);
  const frame = before.positions.axes.ax;
  const [{ text, box }] = heightsOf(before);
  const spot = units(frame, [box.x + box.w / 2, box.y + box.h / 2]);
  const after = playedTo(STEPS, moved("p", spot));
  const dot = after.objects.find((object) => object.name === "p").box;
  within(units(frame, [dot.x + dot.w / 2, dot.y + dot.h / 2]), spot, "the point sits on the spot");
  assert.ok(overlaps(box, dot), "the point covers the height's first spot");
  const height = heightsOf(after).find((label) => label.text === text);
  assert.ok(!overlaps(height.box, dot), `the height ${text} still sits on the point`);
});
