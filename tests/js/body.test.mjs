import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createCheck } from "../../client/motion/check.mjs";
import { DESCENT, tangentStep } from "../../client/motion/descent.mjs";
import { Budget, evaluate } from "../../client/motion/evaluate.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/body.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { rests: RESTS, labels: LABELS } = FIXTURE.expected;
const SIZE = THEME.spacing[3];

function mount(scene) {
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
  const loaded = runtime.load({ scene_id: "body", version: 1, data: scene });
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

function shownAt(n, scene = FIXTURE.scene) {
  const { clock, runtime, surface } = mount(scene);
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

function bounds(points) {
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const [x, y] = [Math.min(...xs), Math.min(...ys)];
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

function overlaps(a, b) {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

function close(actual, expected, slack, path) {
  for (const axis of [0, 1]) {
    const gap = Math.abs(actual[axis] - expected[axis]);
    assert.ok(gap <= slack, `${path}: ${actual} is not ${expected}`);
  }
}

function base(corners) {
  const [a, b] = corners;
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
}

function onLine(surface, line, x) {
  const [[left, y], [right]] = surface.records.get(`${line.name}:line`).points;
  const { low, high } = line.settings.x;
  return [left + ((x - low) / (high - low)) * (right - left), y];
}

function dial(name, value, low, high, owner, by = null) {
  return { name, value, low, high, by, live: false, owner };
}

function stage(verb, family, target, dialName, to, steps = 1) {
  return {
    verb,
    family,
    targets: [target],
    moves: [{ dial: dialName, to }],
    flourish: false,
    fit: "theme",
    duration_s: 0.9,
    ease: "enter",
    steps,
    line: 4,
  };
}

// nl = number_line x 0..10, k = dial 2 range 2..8 by 2, b = body block on nl at k,
// step 1: draw nl then pop b, step 2: walk k.
function walkedScene() {
  const props = (name, names) => names.map((prop) => `${name}.${prop}`);
  const objects = [
    {
      name: "nl",
      kind: "number_line",
      region: "stage",
      major: false,
      pattern: null,
      line: 1,
      props: props("nl", ["drawn", "opacity", "highlight"]),
      settings: { x: { kind: "span", low: 0, high: 10 } },
    },
    {
      name: "b",
      kind: "body",
      region: "stage",
      major: false,
      pattern: null,
      line: 3,
      props: props("b", ["opacity", "highlight", "ghost"]),
      settings: {
        on: { kind: "ref", name: "nl", index: null },
        at: { kind: "expr", params: [], tree: { kind: "name", id: "k" } },
        value: { kind: "text", text: "block", line: 3, column: 1 },
      },
    },
  ];
  const dials = [
    dial("nl.drawn", 0, 0, 1, "nl"),
    dial("nl.opacity", 1, 0, 1, "nl"),
    dial("nl.highlight", 0, 0, 1, "nl"),
    dial("k", 2, 2, 8, null, 2),
    dial("b.opacity", 0, 0, 1, "b"),
    dial("b.highlight", 0, 0, 1, "b"),
    dial("b.ghost", 0, 0, 1, "b"),
  ];
  const first = Object.fromEntries(dials.map(({ name, value }) => [name, value]));
  const popped = { ...first, "nl.drawn": 1, "b.opacity": 1 };
  return {
    format: "motion/1",
    board: "full",
    regions: ["stage"],
    keep: [],
    dials,
    objects,
    steps: [
      {
        n: 1,
        stages: [
          [stage("draw", "enter", "nl", "nl.drawn", 1)],
          [stage("pop", "enter", "b", "b.opacity", 1)],
        ],
      },
      { n: 2, stages: [[stage("walk", "change", "k", "k", 8, 3)]] },
    ],
    snapshots: [first, popped, { ...popped, k: 8 }],
    experimental: false,
    custom: [],
  };
}

const AX = { name: "ax", kind: "axes", region: "stage", settings: {} };
const CURVE = {
  kind: "binary",
  op: "*",
  left: { kind: "name", id: "x" },
  right: { kind: "name", id: "x" },
};
const RAMP = {
  name: "ramp",
  kind: "plot",
  region: "stage",
  settings: {
    on: { kind: "ref", name: "ax", index: null },
    value: { kind: "expr", params: ["x"], tree: CURVE },
  },
};
const AXES_FRAME = { origin: [100, 700], scale: [200, 300] };

function drawn(settings, zoom = 1) {
  const object = { name: "b", kind: "body", region: "stage", settings };
  const ctx = {
    theme: THEME,
    evaluate,
    Budget,
    objects: new Map([AX, RAMP, object].map((each) => [each.name, each])),
    zoom,
    values: {},
    env: {},
    positions: { axes: { ax: AXES_FRAME }, points: {}, segments: {}, curves: {} },
  };
  const result = DESCENT.body.draw(object, ctx);
  const records = new Map(result.records.map(({ id, record }) => [id, record]));
  return { ...result, records, corners: records.get("b:edge").points };
}

function placed(x) {
  return { kind: "expr", params: [], tree: { kind: "num", value: x } };
}

function paired(x, y) {
  const items = [x, y].map((value) => ({ kind: "num", value }));
  return { kind: "expr", params: [], tree: { kind: "tuple", items } };
}

const ON = (name) => ({ kind: "ref", name, index: null });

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

test("show of each step puts each body's point where playing up to it does", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const shown = shownAt(n);
    for (const name of Object.keys(RESTS)) {
      assert.ok(played.positions.points[name] !== undefined, `step ${n}: ${name} has a point`);
    }
    within(shown.positions.points, played.positions.points, `step ${n} points`);
  }
});

test("a body sits on its line at its position", () => {
  const scene = walkedScene();
  const report = playedTo(scene.steps.length, scene);
  const corners = report.surface.records.get("b:edge").points;
  close(base(corners), onLine(report.surface, scene.objects[0], 8), 1, "b's base");
  assert.equal(report.dials["b.x"], 8);
  assert.ok(!Object.hasOwn(report.dials, "b.y"), "a body on a number line reads no height");
});

test("the fixture's body rests on its line at the walked value and reads it", () => {
  const report = playedTo(STEPS);
  const lines = new Map(FIXTURE.scene.objects.map((object) => [object.name, object]));
  for (const [name, [on, x]] of Object.entries(RESTS)) {
    const corners = report.surface.records.get(`${name}:edge`).points;
    close(base(corners), onLine(report.surface, lines.get(on), x), 1, `${name}'s base`);
    const label = report.labels.find(({ owner }) => owner === name);
    assert.equal(label.text, LABELS[name]);
    assert.ok(!overlaps(label.box, bounds(corners)), `${name}'s label keeps off it`);
  }
});

test("a body on a plot lies along the tangent in stage pixels", () => {
  for (const shape of ["block", "ball"]) {
    const { corners, positions, dials } = drawn({
      on: ON("ramp"),
      at: placed(0.5),
      value: { kind: "text", text: shape },
    });
    const [a, b] = corners.slice(0, 2);
    const h = tangentStep(0.5);
    const ends = [0.5 - h, 0.5 + h].map((x) => [
      AXES_FRAME.origin[0] + AXES_FRAME.scale[0] * x,
      AXES_FRAME.origin[1] - AXES_FRAME.scale[1] * x * x,
    ]);
    const degrees = ([p, q]) => (Math.atan2(q[1] - p[1], q[0] - p[0]) * 180) / Math.PI;
    if (shape === "block") assert.ok(Math.abs(degrees([a, b]) - degrees(ends)) <= 0.5);
    const contact = shape === "block" ? base(corners) : corners[0];
    close(contact, [200, 700 - 300 * 0.25], 1, `the ${shape}'s base`);
    const centre = positions.points.b;
    assert.ok(centre[1] < contact[1], `the ${shape} stands above the curve`);
    const gap = Math.hypot(centre[0] - contact[0], centre[1] - contact[1]);
    assert.ok(Math.abs(gap - SIZE / 2) <= 1e-6, `the ${shape}'s centre is half its size up`);
    assert.deepEqual(dials, { "b.x": 0.5, "b.y": 0.25 });
  }
});

test("a body on axes is centred upright on its pair", () => {
  const { corners, positions, dials } = drawn({ on: ON("ax"), at: paired(0.5, 0.5) });
  const centre = [100 + 200 * 0.5, 700 - 300 * 0.5];
  close(positions.points.b, centre, 1e-9, "b's point");
  const box = bounds(corners);
  close([box.x + box.w / 2, box.y + box.h / 2], centre, 1e-9, "b's drawn box");
  assert.equal(corners[0][1], corners[1][1], "its base is level");
  assert.deepEqual(dials, { "b.x": 0.5, "b.y": 0.5 });
});

test("a body is spacing[3] across at its region's zoom, whatever the units", () => {
  for (const zoom of [1, 2]) {
    const block = bounds(drawn({ on: ON("ax"), at: paired(0.5, 0.5) }, zoom).corners);
    assert.ok(Math.abs(block.w - SIZE * zoom) <= 1e-9 && Math.abs(block.h - SIZE * zoom) <= 1e-9);
    const ball = drawn(
      { on: ON("ax"), at: paired(0.5, 0.5), value: { kind: "text", text: "ball" } },
      zoom,
    );
    assert.ok(ball.corners.length >= 24, "a ball reads round");
    const round = bounds(ball.corners);
    assert.ok(Math.abs(round.w - SIZE * zoom) <= 1e-9 && Math.abs(round.h - SIZE * zoom) <= 1e-9);
  }
});

test("a body draws a closed fill and a closed stroke in its colour role and marks its box", () => {
  const plain = drawn({ on: ON("ax"), at: paired(1, 1) });
  const fill = plain.records.get("b:fill");
  const edge = plain.records.get("b:edge");
  assert.equal(fill.kind, "fill");
  assert.deepEqual(fill.points, edge.points);
  assert.equal(edge.closed, true);
  assert.equal(edge.role, "accent");
  assert.equal(fill.role, "accent");
  assert.deepEqual(plain.positions.marks.b, { lines: [bounds(edge.points)], numerals: [] });
  const warned = drawn({ on: ON("ax"), at: paired(1, 1), color: { kind: "ref", name: "warning" } });
  assert.equal(warned.records.get("b:edge").role, "warning");
});

test("the page check fails a body its host cannot place", () => {
  const line = { name: "nl", kind: "number_line", region: "stage", settings: {} };
  const inverse = { kind: "binary", op: "/", left: { kind: "num", value: 1 }, right: CURVE.left };
  const steep = {
    ...RAMP,
    settings: { ...RAMP.settings, value: { kind: "expr", params: ["x"], tree: inverse } },
  };
  const spanned = { ...AX, settings: { x: { kind: "span", low: 1, high: 2 } } };
  function judged(on, at) {
    const b = { kind: "body", name: "b", settings: { on: ON(on.name), at } };
    const notes = [];
    const check = createCheck({
      compiled: { dials: {} },
      objects: { ax: spanned, [on.name]: on, b },
      theme: THEME,
      evaluate,
      layout: () => null,
      note: (text) => notes.push(text),
    });
    return { reason: check({}, { op: "frame" }), notes };
  }
  assert.deepEqual(judged(line, placed(3)), { reason: null, notes: [] });
  assert.deepEqual(judged(steep, placed(2)), { reason: null, notes: [] });
  const cases = [
    [line, paired(1, 2), "type"],
    [steep, placed(0), "domain"],
    [spanned, placed(1), "type"],
  ];
  for (const [on, at, kind] of cases) {
    assert.deepEqual(judged(on, at), {
      reason: "runtime",
      notes: [`runtime: b fails (${kind}) at the joint dial values`],
    });
  }
});
