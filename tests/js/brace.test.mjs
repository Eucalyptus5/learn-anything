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
const FIXTURE = read("./fixtures/scenes/brace.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const BOWS = { below: [0, 1], above: [0, -1], left: [-1, 0], right: [1, 0] };
const SAMPLES = 32;

function mount(data = FIXTURE.scene) {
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
  const loaded = runtime.load({ scene_id: "brace", version: 1, data });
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
  mounted.clock.advance(FRAME);
  return { report, drawn: mounted.surface.records };
}

function shownAt(n, data = FIXTURE.scene) {
  const { clock, runtime, surface } = mount(data);
  const shown = runtime.show(n);
  assert.equal(shown.outcome, "fired", JSON.stringify(shown).slice(0, 400));
  clock.advance(FRAME);
  return { report: shown.report, drawn: surface.records };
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
  assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort(), path);
  for (const key of Object.keys(expected)) within(actual[key], expected[key], `${path}.${key}`);
}

function units({ origin, scale }, [x, y]) {
  return [(x - origin[0]) / scale[0], (origin[1] - y) / scale[1]];
}

function unit([x, y]) {
  const length = Math.hypot(x, y);
  return [x / length, y / length];
}

function dot(p, q) {
  return p[0] * q[0] + p[1] * q[1];
}

function braceOf(data) {
  const brace = data.objects.find((object) => object.kind === "brace");
  const ends = brace.settings.between.items.map((item) => item.name);
  return { brace, ends, side: brace.settings.side?.name ?? "below" };
}

function spanned(report, data) {
  const { brace, ends, side } = braceOf(data);
  const [a, b] = ends.map((name) => report.positions.points[name]);
  const along = unit([b[0] - a[0], b[1] - a[1]]);
  const normal = [-along[1], along[0]];
  const out = dot(normal, BOWS[side]) < 0 ? [-normal[0], -normal[1]] : normal;
  return { brace, ends, a, b, along, out, curve: report.positions.curves[brace.name] };
}

function crosses([p, q], box) {
  return Array.from({ length: SAMPLES + 1 }, (_, n) => n / SAMPLES).some((t) => {
    const [x, y] = [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
    return x > box.x && x < box.x + box.w && y > box.y && y < box.y + box.h;
  });
}

function overlaps(a, b) {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

test("show of each step restores what playing up to it leaves", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n).report;
    const shown = shownAt(n).report;
    within(shown.dials, played.dials, `step ${n} dials`);
    within(shown.positions, played.positions, `step ${n} positions`);
  }
});

test("a brace lies along the segment between its points and its label reads the distance", () => {
  for (const { report } of [shownAt(STEPS), playedTo(STEPS)]) {
    const { brace, ends, a, b, along, out, curve } = spanned(report, FIXTURE.scene);
    const first = [curve[0][0] - a[0], curve[0][1] - a[1]];
    const last = [curve.at(-1)[0] - b[0], curve.at(-1)[1] - b[1]];
    within(unit([curve.at(-1)[0] - curve[0][0], curve.at(-1)[1] - curve[0][1]]), along, "along");
    within(last, first, "its offset at either end");
    within(dot(unit(first), along), 0, "its offset is square to the segment");
    assert.ok(dot(first, out) > 0, "its offset leans to its side");
    const frame = report.positions.axes.ax;
    const [ua, ub] = [a, b].map((point) => units(frame, point));
    const length = Math.hypot(ub[0] - ua[0], ub[1] - ua[1]);
    within(report.dials[`${brace.name}.length`], length, ends.join(" to "));
    const owned = report.labels.filter((label) => label.owner === brace.name);
    assert.deepEqual(owned.map(({ text }) => text), [FIXTURE.expected.labels[brace.name]]);
  }
});

test("a brace bows out on its side of the segment and stays within its ends", () => {
  for (const side of Object.keys(BOWS)) {
    const data = structuredClone(FIXTURE.scene);
    braceOf(data).brace.settings.side = { kind: "ref", name: side, index: null };
    const { a, b, along, out, curve } = spanned(shownAt(STEPS, data).report, data);
    const away = curve.map(([x, y]) => dot([x - a[0], y - a[1]], out));
    assert.ok(away.every((distance) => distance > 0), `${side}: it bows away from the segment`);
    const reach = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const runs = curve.map(([x, y]) => dot([x - a[0], y - a[1]], along));
    assert.ok(runs.every((run) => run >= -TOLERANCE && run <= reach + TOLERANCE), side);
  }
});

test("a brace leaves no faded copy behind and runs through no label", () => {
  const { brace } = braceOf(FIXTURE.scene);
  for (const { report, drawn } of [shownAt(STEPS), playedTo(STEPS)]) {
    const strokes = [...drawn].filter(
      ([id, record]) => id.startsWith(`${brace.name}:`) && record.kind === "stroke",
    );
    assert.deepEqual(strokes.map(([id]) => id), [`${brace.name}:brace`]);
    const pieces = strokes.flatMap(([, { points }]) =>
      points.slice(1).map((point, n) => [points[n], point]),
    );
    for (const [n, label] of report.labels.entries()) {
      for (const other of report.labels.slice(n + 1)) {
        assert.ok(!overlaps(label.box, other.box), `${label.text} overlaps ${other.text}`);
      }
      assert.ok(!pieces.some((piece) => crosses(piece, label.box)), `${label.text} is crossed`);
    }
  }
});
