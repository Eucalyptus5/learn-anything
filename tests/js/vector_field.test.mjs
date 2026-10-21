import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { DESCENT } from "../../client/motion/descent.mjs";
import { Budget, evaluate, iterate } from "../../client/motion/evaluate.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/vector_field.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { arrows: ARROWS } = FIXTURE.expected;
const REACH = 0.9;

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
  const loaded = runtime.load({ scene_id: "vector_field", version: 1, data: scene });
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

const NAME = (id) => ({ kind: "name", id });
const NUM = (value) => ({ kind: "num", value });
const TIMES = (left, right) => ({ kind: "binary", op: "*", left, right });
const MINUS = (left, right) => ({ kind: "binary", op: "-", left, right });
const PAIR = (u, v) => ({ kind: "tuple", items: [u, v] });
const SPAN = (low, high) => ({ kind: "span", low, high });

function changed(field, x, y) {
  const objects = FIXTURE.scene.objects.map((object) => {
    if (object.name === "ax") return { ...object, settings: { ...object.settings, x, y } };
    if (object.name !== "ef") return object;
    const value = { ...object.settings.value, tree: field };
    return { ...object, settings: { ...object.settings, value } };
  });
  return { ...FIXTURE.scene, objects };
}

function arrowsOf(records, name) {
  const found = new Map();
  for (const [id, record] of records) {
    const match = id.match(new RegExp(`^${name}:arrow:(\\d+):(shaft|head)$`));
    if (match === null) continue;
    const arrow = found.get(match[1]) ?? {};
    arrow[match[2]] = record;
    found.set(match[1], arrow);
  }
  return found;
}

function length(arrow) {
  const [tail] = arrow.shaft.points;
  const [tip] = arrow.head.points;
  return Math.hypot(tip[0] - tail[0], tip[1] - tail[1]);
}

function middle(arrow) {
  const [tail] = arrow.shaft.points;
  const [tip] = arrow.head.points;
  return [(tail[0] + tip[0]) / 2, (tail[1] + tip[1]) / 2];
}

const FRAMED = { origin: [400, 500], scale: [100, 100] };

function drawnField(tree, settings, { dials = {}, env = {}, values = {} } = {}) {
  const axes = { name: "ax", kind: "axes", settings };
  const object = {
    name: "w",
    kind: "vector_field",
    settings: {
      value: { kind: "expr", params: ["x", "y"], tree },
      on: { kind: "ref", name: "ax" },
      by: { kind: "number", value: 1 },
    },
  };
  const ctx = {
    theme: THEME,
    evaluate,
    iterate,
    Budget,
    dials,
    traces: {},
    values,
    env,
    objects: new Map([
      ["ax", axes],
      ["w", object],
    ]),
    positions: { axes: { ax: FRAMED } },
  };
  return (more) => DESCENT.vector_field.draw(object, { ...ctx, ...more });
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

test("show of each step puts each arrow where playing up to it does", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const shown = shownAt(n);
    for (const [name, count] of Object.entries(ARROWS)) {
      const own = Object.keys(played.positions.segments).filter((key) =>
        key.startsWith(`${name}.`),
      );
      assert.equal(own.length, count, `step ${n}: ${name} publishes ${count} arrows`);
    }
    within(shown.positions.segments, played.positions.segments, `step ${n} segments`);
  }
});

test("no arrow reaches its neighbour", () => {
  const scene = changed(PAIR(NUM(1), NUM(0)), SPAN(0, 4), SPAN(0, 4));
  const arrows = arrowsOf(playedTo(STEPS, scene).surface.records, "ef");
  assert.equal(arrows.size, 16);
  const [first, second] = [middle(arrows.get("0")), middle(arrows.get("1"))];
  const step = Math.hypot(second[0] - first[0], second[1] - first[1]);
  for (const [k, arrow] of arrows) {
    const most = REACH * step;
    assert.ok(length(arrow) <= most + 1e-9, `arrow ${k} is ${length(arrow)} long, past ${most}`);
  }
});

test("the caption is written once, above the grid the arrows fill", () => {
  const report = playedTo(STEPS);
  const captions = report.labels.filter(({ owner }) => owner === "ef");
  assert.deepEqual(
    captions.map(({ text }) => text),
    ["E"],
  );
  const { origin, scale } = report.positions.axes.ax;
  const top = origin[1] - scale[1] * 2;
  assert.ok(captions[0].box.y + captions[0].box.h <= top, "the caption sits above the grid");
});

test("a dial turned later lengthens or shortens every arrow on one fixed scale", () => {
  const swirl = PAIR(TIMES(TIMES(NUM(-1), NAME("k")), NAME("y")), TIMES(NAME("k"), NAME("x")));
  const dials = { k: { value: 1, low: 0.5, high: 2, live: false } };
  const draw = drawnField(swirl, { x: SPAN(-2, 2), y: SPAN(-2, 2) }, { dials });
  const before = draw({ env: { k: 1 } }).positions.segments;
  const after = draw({ env: { k: 2 } }).positions.segments;
  assert.equal(Object.keys(before).length, 16);
  assert.deepEqual(Object.keys(after), Object.keys(before));
  const long = ([[x0, y0], [x1, y1]]) => Math.hypot(x1 - x0, y1 - y0);
  let most = 0;
  for (const [name, segment] of Object.entries(before)) {
    const ratio = long(after[name]) / long(segment);
    assert.ok(Math.abs(ratio - 2) <= 1e-9, `${name} grows by ${ratio}, not 2`);
    most = Math.max(most, long(after[name]));
  }
  assert.ok(Math.abs(most - REACH * FRAMED.scale[0]) <= 1e-9, `the strongest is ${most} long`);
});

test("an arrow past the probed scale is cut to 0.9 of a step along its own direction", () => {
  const dials = {
    a: { value: 0, low: 0, high: 1, live: false },
    b: { value: 0, low: 0, high: 1, live: false },
  };
  const draw = drawnField(PAIR(NAME("a"), NAME("b")), { x: SPAN(0, 4), y: SPAN(0, 4) }, { dials });
  const { records } = draw({ env: { a: 1, b: 1 } });
  const arrows = arrowsOf(new Map(records.map(({ id, record }) => [id, record])), "w");
  assert.equal(arrows.size, 16);
  const most = REACH * FRAMED.scale[0];
  for (const [k, arrow] of arrows) {
    assert.ok(length(arrow) <= most + 1e-9, `arrow ${k} is ${length(arrow)} long, past ${most}`);
    const [[x0, y0], [x1, y1]] = [arrow.shaft.points[0], arrow.head.points[0]];
    assert.ok(x1 - x0 > 0, `arrow ${k} points left`);
    assert.ok(Math.abs(x1 - x0 + (y1 - y0)) <= 1e-9, `arrow ${k} leaves 45 degrees`);
  }
});

test("a square where the field is zero has no arrow", () => {
  const spring = PAIR(MINUS(NAME("x"), NUM(2.5)), MINUS(NAME("y"), NUM(2.5)));
  const drawn = drawnField(spring, { x: SPAN(0, 5), y: SPAN(0, 5) })({});
  const ids = drawn.records.map(({ id }) => id);
  assert.equal(Object.keys(drawn.positions.segments).length, 24);
  assert.ok(!Object.hasOwn(drawn.positions.segments, "w.12"), "the middle square has an arrow");
  assert.ok(!ids.some((id) => id.startsWith("w:arrow:12:")), "the middle square draws an arrow");
});

test("draw grows every arrow out from its tail together", () => {
  const spring = PAIR(MINUS(NAME("x"), NUM(2.5)), MINUS(NAME("y"), NUM(2.5)));
  const draw = drawnField(spring, { x: SPAN(0, 5), y: SPAN(0, 5) });
  const at = (drawn) => {
    const { records } = draw({ values: { "w.drawn": drawn } });
    return arrowsOf(new Map(records.map(({ id, record }) => [id, record])), "w");
  };
  const [half, whole] = [at(0.5), at(1)];
  assert.equal(whole.size, 24);
  for (const [k, arrow] of whole) {
    const [tip, base] = [arrow.head.points[0], arrow.shaft.points[1]];
    const head = Math.hypot(tip[0] - base[0], tip[1] - base[1]);
    assert.deepEqual(half.get(k).shaft.points, arrow.shaft.points, `arrow ${k} keeps its tail`);
    const share = (length(half.get(k)) - head) / (length(arrow) - head);
    assert.ok(Math.abs(share - 0.5) <= 1e-9, `arrow ${k} is ${share} grown, not 0.5`);
  }
});
