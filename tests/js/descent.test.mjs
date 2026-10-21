import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS as ALL } from "../../client/motion/blocks.mjs";
import { SCALE_MAX } from "../../client/motion/camera.mjs";
import { DESCENT as BLOCKS } from "../../client/motion/descent.mjs";
import { easer } from "../../client/motion/ease.mjs";
import { Budget, evaluate, iterate } from "../../client/motion/evaluate.mjs";
import { createGlyphCache } from "../../client/motion/glyphs.mjs";
import { createLabelSolver, crosses } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import { drawnScene, manualClock, recordingSurface } from "./doubles.mjs";
import { classic, mathjax } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const DESCENT = read("./fixtures/scenes/descent.json");
const ZOOM = read("./fixtures/scenes/zoom.json");
const PATTERN = read("./fixtures/scenes/pattern_descent.json");
const MATRIX = read("./fixtures/scenes/matrix_on_space.json");
const PROJECTION = read("./fixtures/scenes/projection.json");
const PROSE = read("./fixtures/scenes/prose.json");
const CALLOUT = read("./fixtures/scenes/callout.json");
const BARS = read("./fixtures/scenes/bars.json");
const TYPESET = createTypeset(await mathjax());
const LIBS = { d3: classic("d3.min.js", "d3"), dagre: classic("dagre.min.js", "dagre") };
const FRAME = 1000 / 30;
const SETTLE = 10000;
const ROUNDED = 1e-3;
const OBJECTS = Object.fromEntries(DESCENT.scene.objects.map((object) => [object.name, object]));
const F = OBJECTS.f.settings.value.tree;

function mount(scene = DESCENT.scene, scene_id = "descent") {
  const clock = manualClock(FRAME);
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: LIBS,
  });
  const loaded = runtime.load({ scene_id, version: 1, data: scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  clock.advance(FRAME);
  return { clock, surface, runtime, loaded: loaded.report };
}

function shown(runtime, clock, n) {
  const result = runtime.show(n);
  assert.equal(result.outcome, "fired", JSON.stringify(result));
  clock.advance(FRAME);
  return result.report;
}

function played(runtime, clock, fired) {
  assert.equal(fired.outcome, "fired", JSON.stringify(fired));
  const reports = [fired.report];
  while (!reports.at(-1).settled) {
    clock.advance(FRAME);
    reports.push(runtime.probe());
    assert.ok(reports.length < SETTLE / FRAME, "the motion never settled");
  }
  return reports;
}

function f(x) {
  return evaluate(F, { x }, new Budget(THEME.caps.work));
}

function units({ origin, scale }, [x, y]) {
  return [(x - origin[0]) / scale[0], (origin[1] - y) / scale[1]];
}

function stage({ origin, scale }, [x, y]) {
  return [origin[0] + scale[0] * x, origin[1] - scale[1] * y];
}

function inked(record) {
  if (record.kind === "stroke") return record.points;
  if (record.kind === "dot") return [record.at];
  const numbers = record.d.match(/-?\d*\.?\d+(?:e[-+]?\d+)?/g).map(Number);
  const points = [];
  for (let i = 0; i < numbers.length; i += 2) {
    points.push([record.x + record.scale * numbers[i], record.y + record.scale * numbers[i + 1]]);
  }
  return points;
}

function within(points, box, slack = 1e-9) {
  for (const [x, y] of points) {
    assert.ok(
      x >= box.x - slack && x <= box.x + box.w + slack,
      `x ${x} leaves ${JSON.stringify(box)}`,
    );
    assert.ok(
      y >= box.y - slack && y <= box.y + box.h + slack,
      `y ${y} leaves ${JSON.stringify(box)}`,
    );
  }
}

function owned(surface, prefix) {
  return [...surface.records].filter(([id]) => id.startsWith(prefix));
}

function boxOf(report, name) {
  return report.objects.find((object) => object.name === name).box;
}

function centre(box) {
  return { x: box.x + box.w / 2, y: box.y + box.h / 2 };
}

function slopeAt(x) {
  const h = 1e-4 * Math.max(1, Math.abs(x));
  return (f(x + h) - f(x - h)) / (2 * h);
}

function rounded(list) {
  return list.map((x) => Math.round(x * 1000) / 1000);
}

function lists(lr) {
  const { from, next, count } = OBJECTS.xs.settings;
  return iterate(from.value, next.tree, count.value, { lr, k: 0 }, new Budget(THEME.caps.work));
}

test("axes draw their spans and ticks inside their region", () => {
  const { clock, surface, runtime } = mount();
  const report = shown(runtime, clock, 1);
  const region = report.regions.find((each) => each.name === "stage").box;
  const records = owned(surface, "ax:");
  assert.ok(records.length > 0);
  for (const [, record] of records) within(inked(record), region);
  for (const axis of ["x", "y"]) {
    const ticks = owned(surface, `ax:${axis}tick:`);
    assert.ok(ticks.length >= 4 && ticks.length <= 8, `${axis}: ${ticks.length} ticks`);
    assert.ok(owned(surface, `ax:${axis}low:`).length > 0);
    assert.ok(owned(surface, `ax:${axis}high:`).length > 0);
  }
  const frame = report.positions.axes.ax;
  const xs = surface.records.get("ax:xaxis").points.map((point) => units(frame, point)[0]);
  const ys = surface.records.get("ax:yaxis").points.map((point) => units(frame, point)[1]);
  const { x, y } = OBJECTS.ax.settings;
  for (const [ends, span] of [
    [xs, x],
    [ys, y],
  ]) {
    assert.ok(Math.abs(Math.min(...ends) - span.low) <= ROUNDED, `${Math.min(...ends)}`);
    assert.ok(Math.abs(Math.max(...ends) - span.high) <= ROUNDED, `${Math.max(...ends)}`);
  }
});

test("every vertex of the plot satisfies y = f(x) and nothing leaves the axes", () => {
  const { clock, surface, runtime } = mount();
  const report = shown(runtime, clock, 1);
  const frame = report.positions.axes.ax;
  const pieces = owned(surface, "f:curve:");
  assert.ok(pieces.length > 0);
  const vertices = pieces.flatMap(([, record]) => record.points);
  assert.ok(vertices.length <= THEME.caps.curve_samples, `${vertices.length} vertices`);
  assert.ok(vertices.length >= THEME.caps.curve_samples / 2);
  for (const vertex of vertices) {
    const [x, y] = units(frame, vertex);
    const expected = f(x);
    assert.ok(Math.abs(y - expected) <= ROUNDED * Math.max(1, Math.abs(expected)), `${x}: ${y}`);
  }
  within(vertices, boxOf(report, "ax"), ROUNDED);
  for (const [, record] of pieces) assert.equal(record.progress, 1);
  const curve = report.positions.curves.f;
  assert.ok(curve.length >= 2 && curve.length <= 64);
});

test("a point stays on its curve at every frame", () => {
  const { clock, runtime } = mount();
  shown(runtime, clock, 3);
  const reports = played(runtime, clock, runtime.play(4));
  assert.ok(reports.length > 10);
  const seen = new Set();
  for (const report of reports) {
    const frame = report.positions.axes.ax;
    const point = report.positions.points.p;
    const [x] = units(frame, point);
    const [, y] = stage(frame, [x, f(x)]);
    assert.ok(Math.abs(point[1] - y) <= THEME.geometry.tolerance, `${point} off the curve`);
    seen.add(point.join());
  }
  assert.ok(seen.size > 10);
});

test("a tangent passes through its point with the curve's slope", () => {
  const { clock, runtime, loaded } = mount();
  const reports = [loaded];
  for (let n = 1; n <= 3; n += 1) reports.push(shown(runtime, clock, n));
  reports.push(...played(runtime, clock, runtime.play(4)));
  for (const report of reports) {
    const frame = report.positions.axes.ax;
    const point = report.positions.points.p;
    const [a, b] = report.positions.segments.t;
    assert.ok(Math.abs((a[0] + b[0]) / 2 - point[0]) <= THEME.geometry.tolerance);
    assert.ok(Math.abs((a[1] + b[1]) / 2 - point[1]) <= THEME.geometry.tolerance);
    const [x1, y1] = units(frame, a);
    const [x2, y2] = units(frame, b);
    const expected = slopeAt(units(frame, point)[0]);
    const slope = (y2 - y1) / (x2 - x1);
    assert.ok(Math.abs(slope - expected) <= THEME.geometry.slope_tolerance, `${slope}`);
    within([a, b], boxOf(report, "ax"));
  }
});

test("a point publishes its x and y and a tangent its slope", () => {
  const { clock, runtime } = mount();
  shown(runtime, clock, 3);
  const reports = played(runtime, clock, runtime.play(4));
  const seen = new Set();
  for (const { dials, positions } of reports) {
    const frame = positions.axes.ax;
    const [x, y] = units(frame, positions.points.p);
    assert.ok(Math.abs(dials["p.x"] - x) <= ROUNDED, `${dials["p.x"]} against ${x}`);
    assert.ok(Math.abs(dials["p.y"] - y) <= ROUNDED, `${dials["p.y"]} against ${y}`);
    const [a, b] = positions.segments.t.map((end) => units(frame, end));
    const drawn = (b[1] - a[1]) / (b[0] - a[0]);
    const slope = dials["t.slope"];
    assert.ok(Math.abs(slope - drawn) <= ROUNDED, `${slope} against ${drawn}`);
    seen.add(dials["p.x"]);
  }
  assert.ok(seen.size > 10);
});

test("a live label block draws through a walk and settles on the value at its end", () => {
  const scene = structuredClone(DESCENT.scene);
  const slope = { kind: "readout", name: "slope", owner: "t" };
  scene.objects.find((object) => object.name === "slope").settings.value = {
    kind: "live_text",
    line: 1,
    column: 1,
    parts: ["slope ", slope],
  };
  const { clock, surface, runtime } = mount(scene);
  shown(runtime, clock, 3);
  let report = runtime.play(4).report;
  let frames = 0;
  while (!report.settled) {
    clock.advance(FRAME);
    assert.ok([...surface.records.keys()].some((id) => id.startsWith("slope:g:")), `${frames}`);
    report = runtime.probe();
    frames += 1;
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
  }
  assert.ok(frames > 10);
  const [label] = report.labels.filter((each) => each.owner === "t");
  const value = Number(label.text.replace("slope ", ""));
  assert.ok(Math.abs(value - report.dials["t.slope"]) <= 0.005 + ROUNDED, label.text);
});

test("an iterate list follows the dials it reads", () => {
  const { clock, runtime } = mount();
  const before = shown(runtime, clock, 4);
  assert.deepEqual(before.dials.xs, rounded(lists(0.1)));
  const turned = DESCENT.expected.turned;
  const reports = played(runtime, clock, runtime.set("lr", turned));
  assert.ok(reports.length > 10);
  const half = ROUNDED / 2;
  for (const report of reports) {
    const [low, high] = [lists(report.dials.lr - half), lists(report.dials.lr + half)];
    assert.equal(report.dials.xs.length, low.length);
    report.dials.xs.forEach((x, i) => {
      const [a, b] = [Math.min(low[i], high[i]) - half, Math.max(low[i], high[i]) + half];
      assert.ok(x >= a - 1e-9 && x <= b + 1e-9, `${x} is outside ${a}..${b}`);
    });
  }
  assert.equal(reports.at(-1).dials.lr, turned);
  assert.deepEqual(reports.at(-1).dials.xs, rounded(lists(turned)));
  assert.notDeepEqual(reports.at(-1).dials.xs, before.dials.xs);
  const jump = THEME.spacing[3];
  const placed = (report) => [
    report.positions.points.p,
    ...report.dials.xs.map((x) => stage(report.positions.axes.ax, [x, f(x)])),
  ];
  for (let n = 1; n < reports.length; n += 1) {
    const now = placed(reports[n]);
    placed(reports[n - 1]).forEach(([x, y], i) => {
      const moved = Math.hypot(now[i][0] - x, now[i][1] - y);
      assert.ok(moved <= jump, `iterate ${i} jumped ${moved} at frame ${n}`);
    });
  }
});

test("a math block lays its glyphs inside its box", () => {
  const { clock, surface, runtime } = mount();
  const report = shown(runtime, clock, 3);
  const glyphs = owned(surface, "rule:g:");
  assert.equal(glyphs.length, TYPESET(OBJECTS.rule.settings.value.tree).glyphs.length);
  for (const [, record] of glyphs) {
    assert.equal(record.kind, "glyph");
    within(inked(record), boxOf(report, "rule"), ROUNDED);
  }
});

test("load and settle reports carry the geometry check's positions", () => {
  const { clock, runtime, loaded } = mount();
  const reports = [loaded];
  for (let n = 1; n <= DESCENT.scene.steps.length; n += 1) {
    reports.push(played(runtime, clock, runtime.play(n)).at(-1));
    reports.push(shown(runtime, clock, n));
  }
  for (const report of reports) {
    const { axes, points, segments, curves } = report.positions;
    const [ax, p, t, curve] = [axes.ax, points.p, segments.t, curves.f];
    assert.ok([ax, p, t, curve].every((each) => each !== undefined), JSON.stringify(report));
    assert.equal(ax.origin.length, 2);
    assert.equal(ax.scale.length, 2);
    assert.equal(p.length, 2);
    assert.equal(t.length, 2);
    assert.ok(curve.length >= 2 && curve.length <= 64);
    for (const value of [ax.origin, ax.scale, p, ...t, ...curve].flat()) {
      assert.ok(Number.isFinite(value));
    }
  }
  assert.ok(reports.every((report) => report.settled));
});

test("a label sits on its subject's preferred side and moves with it", () => {
  const { clock, runtime, loaded } = mount();
  const label = (report) => report.labels.find((each) => each.text === "slope 0.73");
  assert.deepEqual(loaded.labels, []);
  const before = shown(runtime, clock, 3);
  const first = label(before);
  assert.deepEqual(
    before.labels.map((each) => each.owner),
    DESCENT.expected.owners,
  );
  assert.equal(first.side, "above");
  assert.ok(first.box.y + first.box.h <= boxOf(before, "t").y);
  const offset = (report) => {
    const middle = centre(boxOf(report, "t"));
    const { box } = label(report);
    return { x: box.x - middle.x, y: box.y - middle.y };
  };
  const reports = played(runtime, clock, runtime.play(4));
  const after = reports.at(-1);
  assert.notDeepEqual(centre(boxOf(before, "t")), centre(boxOf(after, "t")));
  const [[walk]] = DESCENT.scene.steps[3].stages;
  const curve = easer(THEME);
  const [start, end] = [offset(before), offset(after)];
  reports.forEach((report, n) => {
    const t = curve(walk.ease, (n * FRAME) / (walk.duration_s * 1000), walk.steps);
    const now = offset(report);
    assert.ok(Math.abs(now.x - (start.x + (end.x - start.x) * t)) <= 2 * ROUNDED);
    assert.ok(Math.abs(now.y - (start.y + (end.y - start.y) * t)) <= 2 * ROUNDED);
    assert.equal(label(report).owner, "t");
  });
});

function highlighted(names) {
  const scene = structuredClone(DESCENT.scene);
  const lit = new Set(names.map((name) => `${name}.highlight`));
  for (const dial of scene.dials) if (lit.has(dial.name)) dial.value = 1;
  return scene;
}

test("highlight copies only an object's strokes, one width step heavier", () => {
  const names = ["ax", "p", "t", "rule"];
  const { clock, surface, runtime } = mount(highlighted(names));
  shown(runtime, clock, 3);
  const heavier = { thin: "regular", regular: "bold", bold: "bold" };
  for (const name of names) {
    const own = owned(surface, `${name}:`).filter(([id]) => !id.includes(":highlight:"));
    const strokes = own.map(([, record]) => record).filter((record) => record.kind === "stroke");
    const lit = owned(surface, `${name}:highlight:`).map(([, record]) => record);
    assert.equal(lit.length, strokes.length, name);
    lit.forEach((record, n) => {
      assert.equal(record.kind, "stroke");
      assert.equal(record.role, "highlight");
      assert.equal(record.width, heavier[strokes[n].width]);
    });
  }
  assert.equal(owned(surface, "t:highlight:").length, 1);
  assert.equal(owned(surface, "p:highlight:").length, 0);
  assert.equal(owned(surface, "rule:highlight:").length, 0);
});

test("every surface id names an object, a part and at most an index", () => {
  const runs = [
    [DESCENT.scene, "descent"],
    [highlighted(["ax", "f", "p", "t", "slope", "rule"]), "descent"],
    [ZOOM.scene, "zoom"],
  ];
  const ids = new Set();
  for (const [scene, scene_id] of runs) {
    const { clock, surface, runtime } = mount(scene, scene_id);
    for (let n = 1; n <= scene.steps.length; n += 1) shown(runtime, clock, n);
    for (const [op, id] of surface.calls) if (op === "put") ids.add(id);
  }
  assert.ok([...ids].some((id) => id.startsWith("f:label:")), "the plot's label drew nothing");
  assert.ok([...ids].some((id) => id.includes(":highlight:")));
  for (const id of ids) {
    const parts = id.split(":");
    assert.ok(parts.length === 2 || parts.length === 3, id);
    assert.ok(parts.every((part) => part !== ""), id);
  }
});

function pair(...items) {
  return { kind: "tuple", items };
}

function num(value) {
  return { kind: "num", value };
}

function withAxesPoint(tree) {
  const scene = structuredClone(DESCENT.scene);
  scene.objects.push({
    ...structuredClone(OBJECTS.p),
    name: "q",
    props: ["q.opacity", "q.highlight", "q.ghost"],
    settings: {
      on: { index: null, kind: "ref", name: "ax" },
      at: { kind: "expr", params: [], tree },
    },
  });
  for (const prop of ["opacity", "highlight", "ghost"]) {
    const [name, value] = [`q.${prop}`, prop === "opacity" ? 1 : 0];
    scene.dials.push({ by: null, high: 1, live: false, low: 0, name, owner: "q", value });
  }
  return scene;
}

test("a point on axes draws its dot at its pair in their frame and publishes x and y", () => {
  const { clock, surface, runtime } = mount(withAxesPoint(pair(num(1.5), num(4))));
  const report = shown(runtime, clock, 3);
  const frame = report.positions.axes.ax;
  const at = report.positions.points.q;
  const [x, y] = units(frame, at);
  assert.ok(Math.abs(x - 1.5) <= ROUNDED && Math.abs(y - 4) <= ROUNDED, `${x}, ${y}`);
  const [dx, dy] = surface.records.get("q:dot").at;
  assert.ok(Math.abs(dx - at[0]) <= ROUNDED && Math.abs(dy - at[1]) <= ROUNDED, `${dx}, ${dy}`);
  assert.equal(report.dials["q.x"], 1.5);
  assert.equal(report.dials["q.y"], 4);
});

test("a point on a plot still sits on its curve beside a point on axes", () => {
  const { clock, runtime } = mount(withAxesPoint(pair(num(1.5), num(4))));
  const report = shown(runtime, clock, 3);
  const [x] = lists(0.1);
  const [px, py] = units(report.positions.axes.ax, report.positions.points.p);
  assert.ok(Math.abs(px - x) <= ROUNDED && Math.abs(py - f(x)) <= ROUNDED, `${px}, ${py}`);
  assert.ok(Math.abs(report.dials["p.x"] - x) <= ROUNDED);
  assert.ok(Math.abs(report.dials["p.y"] - f(x)) <= ROUNDED);
});

test("a point on axes whose at is not a pair draws the failed placeholder", () => {
  // The check's own rule would refuse these first; only its layout runs, so the draw is reached.
  const unchecked = ({ layout }) => layout;
  const division = { kind: "binary", left: num(1), op: "/", right: num(0) };
  for (const tree of [num(1.5), pair(num(1), num(2), num(3)), pair(division, num(2))]) {
    const runtime = createRuntime({
      surface: recordingSurface(),
      clock: manualClock(FRAME),
      typeset: TYPESET,
      theme: THEME,
      labels: createLabelSolver({ theme: THEME }),
      libs: LIBS,
      checker: unchecked,
    });
    const loaded = runtime.load({ scene_id: "descent", version: 1, data: withAxesPoint(tree) });
    assert.equal(loaded.outcome, "failed", JSON.stringify(tree));
    assert.equal(loaded.report.failed, "runtime: q could not be evaluated");
  }
});

function axesOnly([xlow, xhigh], [ylow, yhigh]) {
  const scene = structuredClone(DESCENT.scene);
  const span = (low, high) => ({ kind: "span", low, high });
  const settings = { x: span(xlow, xhigh), y: span(ylow, yhigh) };
  scene.objects = [{ ...structuredClone(OBJECTS.ax), settings }];
  scene.dials = scene.dials.filter((dial) => dial.owner === "ax");
  scene.snapshots = scene.snapshots
    .slice(0, 2)
    .map((snapshot) =>
      Object.fromEntries(Object.entries(snapshot).filter(([dial]) => dial.startsWith("ax."))),
    );
  const [[draw]] = scene.steps[0].stages;
  const moves = [{ dial: "ax.drawn", to: 1 }];
  scene.steps = [{ n: 1, stages: [[{ ...draw, moves, targets: ["ax"] }]] }];
  return scene;
}

function bounds(points) {
  const [xs, ys] = [points.map((point) => point[0]), points.map((point) => point[1])];
  const [left, top] = [Math.min(...xs), Math.min(...ys)];
  return { x: left, y: top, w: Math.max(...xs) - left, h: Math.max(...ys) - top };
}

function endLabels(x, y) {
  const { clock, surface, runtime } = mount(axesOnly(x, y), "corner");
  const report = shown(runtime, clock, 1);
  const parts = new Map();
  for (const [id, record] of owned(surface, "ax:")) {
    const part = id.split(":")[1];
    if (["xaxis", "yaxis", "xtick", "ytick"].includes(part)) continue;
    parts.set(part, [...(parts.get(part) ?? []), ...inked(record)]);
  }
  const boxes = [...parts].map(([part, points]) => ({ part, ...bounds(points) }));
  const crossing = ([low, high]) => (low <= 0 && high >= 0 ? 0 : low);
  const [cx, cy] = stage(report.positions.axes.ax, [crossing(x), crossing(y)]);
  const near = boxes.filter((box) => {
    const middle = centre(box);
    return Math.hypot(middle.x - cx, middle.y - cy) <= 2 * THEME.text.small;
  });
  return { boxes, near, corner: [cx, cy], box: boxOf(report, "ax") };
}

function overlapping(a, b) {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

test("axes whose ends meet at zero label their corner with a single 0 clear of both axes", () => {
  for (const [x, y] of [
    [[0, 4], [0, 8]],
    [[-4, 0], [0, 8]],
    [[0, 4], [-8, 0]],
    [[-4, 0], [-8, 0]],
  ]) {
    const { near, corner, box } = endLabels(x, y);
    const where = JSON.stringify({ x, y });
    assert.equal(near.length, 1, `${where}: ${JSON.stringify(near)}`);
    const [label] = near;
    assert.ok(label.x > corner[0] || label.x + label.w < corner[0], `${where} crosses the y axis`);
    assert.ok(label.y > corner[1] || label.y + label.h < corner[1], `${where} crosses the x axis`);
    within([[label.x, label.y], [label.x + label.w, label.y + label.h]], box);
  }
});

test("end labels never overlap, and a corner of two non-zero ends keeps both", () => {
  for (const [x, y] of [
    [[1, 5], [2, 8]],
    [[0, 4], [-0.2, 10]],
    [[0, 4], [0, 8]],
    [[-3, 3], [-1, 9]],
  ]) {
    const { boxes, near } = endLabels(x, y);
    const where = JSON.stringify({ x, y });
    for (const [n, a] of boxes.entries()) {
      for (const b of boxes.slice(n + 1)) {
        assert.ok(!overlapping(a, b), `${where}: ${a.part} overlaps ${b.part}`);
      }
    }
    if (x[0] === 1) assert.equal(near.length, 2, `${where}: ${JSON.stringify(near)}`);
  }
});

function drawnAxes(x, y) {
  const { clock, surface, runtime } = mount(axesOnly(x, y), "units");
  const report = shown(runtime, clock, 1);
  const length = (id) => {
    const [[x1, y1], [x2, y2]] = surface.records.get(id).points;
    return Math.hypot(x2 - x1, y2 - y1);
  };
  const box = boxOf(report, "ax");
  for (const [, record] of owned(surface, "ax:")) within(inked(record), box, ROUNDED);
  return { frame: report.positions.axes.ax, w: length("ax:xaxis"), h: length("ax:yaxis") };
}

test("axes whose ranges are within 2:1 draw one unit of x as long as one unit of y", () => {
  for (const [x, y] of [
    [[0, 4], [0, 6]],
    [[0, 4], [0, 8]],
    [[-3, 3], [-1, 9]],
    [[0, 8], [0, 4]],
    [[0, 1], [0, 2]],
  ]) {
    const { frame, w, h } = drawnAxes(x, y);
    const where = JSON.stringify({ x, y });
    assert.ok(Math.abs(frame.scale[0] - frame.scale[1]) < 1e-9, `${where}: ${frame.scale}`);
    const ratio = (x[1] - x[0]) / (y[1] - y[0]);
    assert.ok(Math.abs(w / h - ratio) < 1e-6, `${where}: ${w} by ${h}`);
  }
});

test("axes wider or taller than 2:1 stretch only as far as 2:1, inside their box", () => {
  for (const [x, y, wide] of [
    [[0, 3], [0, 1], true],
    [[0, 1], [0, 3], false],
    [[-6, 6], [-1.5, 1.5], true],
    [[0, 1], [0, 10], false],
    [[0, 8], [-25, 2], false],
  ]) {
    const { w, h } = drawnAxes(x, y);
    const where = JSON.stringify({ x, y });
    assert.ok(Math.abs((wide ? w / h : h / w) - 2) < 1e-6, `${where}: ${w} by ${h}`);
  }
});

test("axes within 2:1 give x and y the very same scale before the report rounds it", () => {
  const glyphs = { get: () => ({ width: 0, height: 0, depth: 0, glyphs: [] }) };
  const inset = THEME.spacing[1];
  for (const [xr, yr, width] of [
    [8.8, 7.7, 500],
    [4, 6, 999.9],
    [2.5, 4.1, 1108.477],
    [7.3, 4.1, 640.1],
    [1.7, 1.3, 333.3],
    [1, 2, 999.9],
  ]) {
    const box = { x: 0, y: 0, w: width + 2 * inset, h: 4000 };
    const span = (high) => ({ kind: "span", low: 0, high });
    const object = { name: "ax", settings: { x: span(xr), y: span(yr) } };
    const ctx = { box, theme: THEME, glyphs, objects: new Map([["ax", object]]), zoom: 1 };
    const { positions } = BLOCKS.axes.draw(object, ctx);
    const [sx, sy] = positions.axes.ax.scale;
    assert.equal(sx, sy, JSON.stringify({ xr, yr, width }));
  }
});

// The curve_descent card's script: axes reaching below zero, and a rate that walks the point down
// to the bottom of the bowl, where its label and its tangent's meet both axes.
function descentCard() {
  const scene = structuredClone(PATTERN.scene);
  const named = Object.fromEntries(scene.objects.map((object) => [object.name, object]));
  named.ax.settings.y.low = -1;
  named.d_xs.settings.from.value = 2.6;
  for (const dial of scene.dials) if (dial.name === "lr") dial.value = 0.3;
  scene.steps = scene.steps.slice(0, 3);
  scene.snapshots = scene.snapshots.slice(0, 4).map((snapshot) => ({ ...snapshot, lr: 0.3 }));
  return scene;
}

function finished(scene, scene_id) {
  const { clock, surface, runtime } = mount(scene, scene_id);
  return { surface, report: shown(runtime, clock, scene.steps.length) };
}

function marks(surface) {
  const groups = new Map();
  for (const [id, record] of owned(surface, "ax:")) {
    const part = id.split(":")[1];
    const group = { xtick: "xaxis", ytick: "yaxis" }[part] ?? part;
    groups.set(group, [...(groups.get(group) ?? []), ...inked(record)]);
  }
  const all = [...groups].map(([part, points]) => ({ part, ...bounds(points) }));
  const lines = all.filter(({ part }) => part === "xaxis" || part === "yaxis");
  return { lines, numerals: all.filter((each) => !lines.includes(each)) };
}

test("a label keeps clear of the axis lines and tick numerals", () => {
  for (const [scene, scene_id] of [
    [descentCard(), "curve_descent"],
    [MATRIX.scene, "matrix_on_space"],
  ]) {
    const { surface, report } = finished(scene, scene_id);
    const { lines, numerals } = marks(surface);
    assert.equal(lines.length, 2);
    assert.ok(numerals.length >= 4, `${scene_id}: ${JSON.stringify(numerals)}`);
    assert.ok(report.labels.length >= 2, `${scene_id}: ${JSON.stringify(report.labels)}`);
    for (const label of report.labels) {
      for (const mark of [...lines, ...numerals]) {
        assert.ok(!overlapping(label.box, mark), `${scene_id}: "${label.text}" on ${mark.part}`);
      }
    }
  }
});

test("labels on one axes keep a gap between them", () => {
  const { report } = finished(PROJECTION.scene, "projection");
  const [word, line] = [THEME.spacing[2], THEME.geometry.label_gap];
  assert.equal(report.labels.length, 5);
  for (const [n, { box: a, text }] of report.labels.entries()) {
    for (const { box: b, text: other } of report.labels.slice(n + 1)) {
      const across = Math.max(b.x - (a.x + a.w), a.x - (b.x + b.w));
      const down = Math.max(b.y - (a.y + a.h), a.y - (b.y + b.h));
      assert.ok(across >= word || down >= line, `"${text}" and "${other}": ${across}, ${down}`);
    }
  }
});

test("a curve never runs through a tick numeral", () => {
  const { surface } = finished(PROSE.scene, "prose");
  const { numerals } = marks(surface);
  assert.equal(numerals.length, 4);
  const curve = owned(surface, "f:curve:").flatMap(([, record]) => record.points);
  assert.ok(curve.length > 0);
  for (const [x, y] of curve) {
    for (const box of numerals) {
      const inside = x > box.x && x < box.x + box.w && y > box.y && y < box.y + box.h;
      assert.ok(!inside, `the curve at ${x}, ${y} runs through ${box.part}`);
    }
  }
});

function scales(surface, prefix) {
  return new Set(
    owned(surface, prefix)
      .filter(([, record]) => record.kind === "glyph")
      .map(([, record]) => record.scale),
  );
}

test("a region the camera does not scale up draws its numerals at text.small", () => {
  const wide = { w: 1500, h: 700, texts: [THEME.text.body] };
  const surface = recordingSurface();
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: LIBS,
    blocks: { ...ALL, axes: { ...ALL.axes, measure: () => structuredClone(wide) } },
  });
  const loaded = runtime.load({ scene_id: "descent", version: 1, data: DESCENT.scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  const report = shown(runtime, clock, 1);
  assert.ok(boxOf(report, "ax").w < wide.w, JSON.stringify(boxOf(report, "ax")));
  assert.deepEqual([...scales(surface, "ax:")], [THEME.text.small / 1000]);
});

test("numerals, bar names, labels and callouts follow their region's zoom", () => {
  const glyphs = createGlyphCache(TYPESET);
  const box = { x: 100, y: 100, w: 800, h: 600 };
  const span = (low, high) => ({ kind: "span", low, high });
  const ax = { name: "ax", settings: { x: span(0, 4), y: span(0, 3) } };
  const drawn = BLOCKS.axes.draw(ax, {
    box,
    theme: THEME,
    glyphs,
    objects: new Map([["ax", ax]]),
    values: {},
    zoom: 1.5,
  });
  const numerals = drawn.records.filter(({ record }) => record.kind === "glyph");
  assert.ok(numerals.length > 0);
  for (const { record } of numerals) {
    assert.ok(Math.abs(record.scale - (1.5 * THEME.text.small) / 1000) < 1e-12);
  }

  const tag = { name: "t", settings: { value: { kind: "text", text: "rate" } } };
  const lettered = BLOCKS.label.draw(tag, { box, theme: THEME, glyphs, zoom: 1.5 });
  assert.ok(lettered.records.length > 0);
  for (const { record } of lettered.records) {
    assert.ok(Math.abs(record.scale - (1.5 * THEME.text.body) / 1000) < 1e-12);
  }

  const bars = finished(BARS.scene, "bars").surface;
  const [bar] = scales(bars, "scores:name:");
  const [caption] = scales(bars, "scores:label:");
  const zoom = (bar * 1000) / THEME.text.small;
  assert.ok(zoom > 1, `${zoom}`);
  assert.ok(Math.abs((caption * 1000) / THEME.text.body - zoom) < 1e-12, `${caption} ${bar}`);

  const { surface } = finished(CALLOUT.scene, "callout");
  const [cell] = scales(surface, "buckets:text:");
  const [note] = scales(surface, "hash:g:");
  const zoomed = (cell * 1000) / THEME.text.body;
  assert.ok(zoomed > 1, `${zoomed}`);
  assert.ok(Math.abs((note * 1000) / THEME.text.body - zoomed) < 1e-12, `${note} ${cell}`);
});

const span = (low, high) => ({ kind: "span", low, high });
const text = (value) => ({ kind: "text", text: value });
const ref = (name) => ({ kind: "ref", name, index: null });

// Axes x 0..5, y 0..4 drawn beside the given objects, with each kept numeral's box and a way to
// draw one of the objects in the axes' frame.
function axesWith(others, zoom) {
  const glyphs = createGlyphCache(TYPESET);
  const ax = { name: "ax", kind: "axes", settings: { x: span(0, 5), y: span(0, 4) } };
  const objects = new Map([ax, ...others].map((object) => [object.name, object]));
  const ctx = { box: { x: 100, y: 100, w: 800, h: 600 }, theme: THEME, glyphs, objects, zoom };
  const drawn = BLOCKS.axes.draw(ax, { ...ctx, values: {}, env: {}, positions: { axes: {} } });
  const frame = drawn.positions.axes.ax;
  const strokes = (object) =>
    BLOCKS[object.kind]
      .draw(object, { ...ctx, values: {}, env: {}, positions: { axes: { ax: frame } } })
      .records.filter(({ record }) => record.kind === "stroke")
      .map(({ record }) => record.points);
  const ids = drawn.records.map(({ id }) => id);
  const parts = ["xhigh", "yhigh", "origin"].filter((part) => ids.includes(`ax:${part}:0`));
  const numerals = drawn.positions.marks.ax.numerals;
  assert.equal(numerals.length, parts.length);
  const sized = (label) => {
    const result = glyphs.get({ label });
    const size = (THEME.text.small * zoom) / 1000;
    return [result.width * size, (result.height + result.depth) * size];
  };
  return { frame, strokes, sized, kept: parts.map((part, n) => ({ part, box: numerals[n] })) };
}

function struck(strokes, { x, y, w, h }) {
  const clear = THEME.widths.regular / 2;
  const grown = { x: x - clear, y: y - clear, w: w + 2 * clear, h: h + 2 * clear };
  return strokes.some((points) =>
    points.slice(1).some((point, n) => crosses([points[n], point], grown)),
  );
}

const tuple = (...values) => ({
  kind: "tuple",
  items: values.map((value) => ({ kind: "number", value })),
});

test("numerals give way to a vector on their axes", () => {
  const v = { name: "v", kind: "vector", settings: { on: ref("ax"), to: tuple(4, 2) } };
  const [tick] = THEME.spacing;
  for (const zoom of [1, 2]) {
    const { frame, strokes, sized, kept } = axesWith([v], zoom);
    const shaft = strokes(v);
    const [w, h] = sized("0");
    const [ax0, ay0] = frame.origin;
    const usual = { x: ax0 + tick, y: ay0 - tick - h, w, h };
    assert.ok(struck(shaft, usual), `the shaft misses the origin's usual spot at ${zoom}`);
    for (const { part, box } of kept) {
      assert.ok(!struck(shaft, box), `${part} at ${zoom}: ${JSON.stringify(box)}`);
    }
  }
});

test("numerals give way to a projection on their axes", () => {
  const v = { name: "v", kind: "vector", settings: { on: ref("ax"), to: tuple(5, 3) } };
  const p = { name: "p", kind: "projection", settings: { of: ref("v") } };
  const [tick] = THEME.spacing;
  for (const zoom of [1, 2]) {
    const { frame, strokes, sized, kept } = axesWith([v, p], zoom);
    const dashes = strokes(p);
    const [w, h] = sized("5");
    const right = frame.origin[0] + frame.scale[0] * 5;
    const usual = { x: right - w, y: frame.origin[1] - tick - h, w, h };
    assert.ok(struck(dashes, usual), `the dashes miss the usual spot of 5 at ${zoom}`);
    for (const { part, box } of kept) {
      assert.ok(!struck(dashes, box), `${part} at ${zoom}: ${JSON.stringify(box)}`);
    }
  }
});

// The box is where the axes card's first example lays x 0..8 by y -25..2, whose top number 2 and
// low number 0 both want the corner above the x axis.
test("axes numbers keep a tick apart", () => {
  const [tick] = THEME.spacing;
  const ax = { name: "ax", kind: "axes", settings: { x: span(0, 8), y: span(-25, 2) } };
  const ctx = {
    box: { x: 627, y: 104, w: 346, h: 692 },
    theme: THEME,
    glyphs: createGlyphCache(TYPESET),
    objects: new Map([["ax", ax]]),
    zoom: 1,
    values: {},
    env: {},
    positions: { axes: {} },
  };
  const drawn = BLOCKS.axes.draw(ax, ctx);
  const ids = drawn.records.map(({ id }) => id);
  const parts = ["xlow", "xhigh", "ylow", "yhigh"].filter((part) => ids.includes(`ax:${part}:0`));
  assert.ok(parts.includes("yhigh"), JSON.stringify(parts));
  const numerals = drawn.positions.marks.ax.numerals;
  assert.equal(numerals.length, parts.length);
  for (const [n, a] of numerals.entries()) {
    for (const [m, b] of numerals.slice(n + 1).entries()) {
      const across = Math.max(b.x - (a.x + a.w), a.x - (b.x + b.w));
      const down = Math.max(b.y - (a.y + a.h), a.y - (b.y + b.h));
      const pair = `${parts[n]} and ${parts[n + 1 + m]}`;
      assert.ok(across >= tick || down >= tick, `${pair}: ${across}, ${down}`);
    }
  }
});

function lineNumbers(x, w) {
  const object = { name: "nl", settings: { x: span(...x) } };
  const box = { x: 0, y: 0, w, h: 200 };
  const ctx = { box, theme: THEME, glyphs: createGlyphCache(TYPESET), values: {}, zoom: 1 };
  const drawn = BLOCKS.number_line.draw(object, ctx);
  const records = new Map(drawn.records.map(({ id, record }) => [id, record]));
  const frame = drawn.positions.axes.nl;
  const numbered = new Map();
  for (const [id, record] of records) {
    const [, part, n] = id.split(":");
    if (part === "number") numbered.set(n, [...(numbered.get(n) ?? []), ...inked(record)]);
  }
  const numbers = [...numbered].map(([n, points]) => ({
    value: Number(units(frame, records.get(`nl:tick:${n}`).points[0])[0].toPrecision(6)),
    ...bounds(points),
  }));
  const ticks = [...records.keys()].filter((id) => id.startsWith("nl:tick:")).length;
  return { numbers, ticks, marks: drawn.positions.marks?.nl };
}

function reported({ numbers, marks }) {
  assert.ok(marks !== undefined, "the line reports no marks");
  assert.equal(marks.lines.length, 1);
  assert.equal(marks.numerals.length, numbers.length);
  for (const [n, number] of numbers.entries()) {
    const [x, y] = [number.x + number.w / 2, number.y + number.h / 2];
    within([[x, y]], marks.numerals[n]);
  }
}

test("a 128.7 px number line over 0..8 numbers 0, 4 and 8, a gap apart, and reports them", () => {
  const line = lineNumbers([0, 8], 128.7);
  assert.equal(line.ticks, 5);
  assert.deepEqual(
    line.numbers.map(({ value }) => value),
    [0, 4, 8],
  );
  for (const [n, number] of line.numbers.slice(1).entries()) {
    const before = line.numbers[n];
    assert.ok(number.x - (before.x + before.w) >= THEME.spacing[1], JSON.stringify(line.numbers));
  }
  reported(line);
});

test("a wide number line numbers every tick and reports each number", () => {
  for (const x of [
    [0, 8],
    [-0.3, 0.3],
    [1, 7],
  ]) {
    const line = lineNumbers(x, 1200);
    assert.equal(line.numbers.length, line.ticks, JSON.stringify(x));
    reported(line);
  }
});

test("a number line too short for two numbers apart numbers its first tick alone", () => {
  const line = lineNumbers([0, 8], 50);
  assert.equal(line.ticks, 5);
  assert.deepEqual(
    line.numbers.map(({ value }) => value),
    [0],
  );
  reported(line);
});

test("a number line keeps a caption's room under its numbers", () => {
  const object = { name: "nl", settings: { x: span(-0.3, 0.3) } };
  const glyphs = createGlyphCache(TYPESET);
  const { tall } = BLOCKS.number_line.measure(object, { theme: THEME, glyphs, zoom: 1 });
  const box = { x: 0, y: 40, w: 600, h: tall };
  const ctx = { box, theme: THEME, glyphs, values: {}, zoom: 1 };
  const drawn = BLOCKS.number_line.draw(object, ctx);
  const { numerals } = drawn.positions.marks.nl;
  const lowest = Math.max(...numerals.map(({ y, h }) => y + h));
  const room = box.y + box.h - lowest;
  assert.ok(room >= THEME.spacing[1] - 1e-9, `${lowest} in ${JSON.stringify(box)}`);
  const ink = drawn.records
    .filter(({ id }) => id.startsWith("nl:number:"))
    .flatMap(({ record }) => inked(record));
  assert.ok(Math.max(...ink.map(([, y]) => y)) <= lowest + 1e-9);
  const [, line] = drawn.positions.axes.nl.origin;
  assert.ok(Math.abs(line - (box.y + (box.h - THEME.spacing[1]) / 2)) < 1e-9, `${line}`);
});

// The axes under the line are measured taller than 2:1, which narrows the stack's one width to
// about the width the line had when the stack was first drawn.
function observations(aspect) {
  const scene = drawnScene([
    { name: "nl", kind: "number_line", settings: { x: span(0, 8), label: text("observations") } },
    {
      name: "dots",
      kind: "scatter",
      settings: {
        on: ref("nl"),
        items: { kind: "list", items: [2, 3, 7].map((value) => ({ kind: "number", value })) },
        label: text("data"),
      },
    },
    {
      name: "ax",
      kind: "axes",
      settings: {
        x: span(0, 8),
        y: span(-25, 2),
        label: text("mu versus log-likelihood"),
        below: ref("nl"),
      },
    },
  ]);
  const measure = (object, ctx) => ({ ...ALL.axes.measure(object, ctx), aspect });
  const surface = recordingSurface();
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: LIBS,
    blocks: { ...ALL, axes: { ...ALL.axes, measure } },
  });
  const loaded = runtime.load({ scene_id: "observations", version: 1, data: scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  const report = shown(runtime, clock, 1);
  const numbered = new Map();
  for (const [id, record] of owned(surface, "nl:number:")) {
    const part = id.split(":").slice(0, 3).join(":");
    numbered.set(part, [...(numbered.get(part) ?? []), ...inked(record)]);
  }
  return { report, numbers: [...numbered].map(([part, points]) => ({ part, points })) };
}

test("a number line's numbers stay inside its box, however narrow the line", () => {
  for (const aspect of [0.5, 0.2]) {
    const { report, numbers } = observations(aspect);
    const box = boxOf(report, "nl");
    assert.ok(numbers.length >= 2, `${aspect}: ${numbers.length}`);
    for (const { points } of numbers) within(points, box, ROUNDED);
  }
});

test("a number line keeps its numbers, its caption and its dots' label apart", () => {
  for (const aspect of [0.5, 0.2]) {
    const { report, numbers } = observations(aspect);
    const boxes = numbers.map(({ part, points }) => ({ part, ...bounds(points) }));
    const captions = report.labels.filter(({ owner }) => owner === "nl" || owner === "dots");
    assert.equal(captions.length, 2, JSON.stringify(report.labels));
    for (const [n, a] of boxes.entries()) {
      for (const b of boxes.slice(n + 1)) {
        assert.ok(!overlapping(a, b), `${aspect}: ${a.part} overlaps ${b.part}`);
      }
      for (const { text: words, box } of captions) {
        assert.ok(!overlapping(a, box), `${aspect}: "${words}" on ${a.part}`);
      }
    }
    assert.ok(!overlapping(captions[0].box, captions[1].box), JSON.stringify(captions));
  }
});

// One object enters per step, so a step can be shown before and after any one of them draws.
function stepped(objects, board = "full") {
  const scene = drawnScene(objects);
  const stages = scene.steps[0].stages;
  const snapshots = [scene.snapshots[0]];
  for (const [stage] of stages) snapshots.push({ ...snapshots.at(-1), [stage.moves[0].dial]: 1 });
  const regions = board === "side" ? ["stage", "side"] : ["stage"];
  const verbs = { prose: "write", point: "pop" };
  const verb = (stage, n) => verbs[objects[n].kind] ?? stage.verb;
  const steps = stages.map(([stage], n) => ({
    n: n + 1,
    stages: [[{ ...stage, verb: verb(stage, n) }]],
  }));
  return { ...scene, board, regions, steps, snapshots };
}

const cells = (count) => ({
  kind: "list",
  items: [...Array(count).keys()].map((value) => ({ kind: "number", value })),
});

function noteOn(name, on, at, side, words) {
  const settings = { value: text(words), on: ref(on), side: ref(side) };
  return {
    name,
    kind: "callout",
    settings: at === null ? settings : { ...settings, at: text(at) },
  };
}

function buckets(settings = {}) {
  const array = { items: cells(8), label: text("buckets"), ...settings };
  return { name: "buckets", kind: "array", settings: array };
}

function hashed() {
  const db = { value: text("DB 0 holds mykey"), in: ref("stage") };
  return stepped(
    [
      { name: "db", kind: "prose", settings: db },
      buckets({ below: ref("db") }),
      noteOn("hash", "buckets", "5", "above", "hash(mykey) = 5"),
      {
        name: "val",
        kind: "prose",
        settings: { value: text("value hello"), below: ref("buckets") },
      },
    ],
    "side",
  );
}

function tipOf(surface, name) {
  return surface.records.get(`${name}:arrow:head`).points[0];
}

function holds([x, y], box) {
  const slack = THEME.geometry.restore_tolerance;
  return (
    x >= box.x - slack &&
    x <= box.x + box.w + slack &&
    y >= box.y - slack &&
    y <= box.y + box.h + slack
  );
}

function contains(outer, inner) {
  const slack = THEME.geometry.restore_tolerance;
  return (
    inner.x >= outer.x - slack &&
    inner.y >= outer.y - slack &&
    inner.x + inner.w <= outer.x + outer.w + slack &&
    inner.y + inner.h <= outer.y + outer.h + slack
  );
}

test("a note on an array cell sits in the room kept above it and aims at that cell", () => {
  const scene = hashed();
  const { clock, surface, runtime } = mount(scene, "hashed");
  const before = shown(runtime, clock, 2);
  const report = shown(runtime, clock, 4);
  const after = shown(runtime, clock, 3);
  for (const { name, box } of before.objects) {
    if (name.startsWith("hash")) continue;
    const moved = Math.max(
      ...["x", "y", "w", "h"].map((key) => Math.abs(box[key] - boxOf(after, name)[key])),
    );
    assert.ok(moved <= ROUNDED, `${name} moved ${moved} when the note drew`);
  }
  assert.deepEqual(boxOf(before, "hash.note"), boxOf(after, "hash.note"));
  const note = boxOf(report, "hash.note");
  const [db, array, cell] = ["db", "buckets", "buckets.5"].map((name) => boxOf(report, name));
  const stage = report.regions.find(({ name }) => name === "stage").box;
  assert.ok(contains(stage, note), JSON.stringify({ note, stage }));
  assert.ok(
    note.y >= db.y + db.h && note.y + note.h <= array.y,
    JSON.stringify({ db, note, array }),
  );
  assert.ok(array.y - (db.y + db.h) >= note.h, "buckets starts past the note's room");
  for (const { owner, box } of report.labels) {
    assert.ok(!overlapping(note, box), `the note sits on the caption of ${owner}`);
  }
  assert.ok(
    holds(tipOf(surface, "hash"), cell),
    JSON.stringify({ tip: tipOf(surface, "hash"), cell }),
  );
  assert.ok(note.x <= cell.x + cell.w && note.x + note.w >= cell.x, "the note sits over cell 5");
});

test("a note on the last cell slides along its array only as far as its room", () => {
  const scene = stepped([buckets(), noteOn("last", "buckets", "7", "above", "hash(b) = 7, last")]);
  const { clock, surface, runtime } = mount(scene, "last");
  const report = shown(runtime, clock, 2);
  const note = boxOf(report, "last.note");
  const [array, cell] = ["buckets", "buckets.7"].map((name) => boxOf(report, name));
  const centred = cell.x + cell.w / 2 - note.w / 2;
  const expected = Math.min(Math.max(centred, array.x), array.x + array.w - note.w);
  assert.ok(expected < centred, "a note centred on cell 7 would overhang the array");
  assert.ok(Math.abs(note.x - expected) <= ROUNDED, `${note.x} is not ${expected}`);
  assert.ok(note.x + note.w <= array.x + array.w + ROUNDED, "the note stays inside its room");
  assert.ok(note.y + note.h <= array.y, "the note sits above the array");
  assert.ok(holds(tipOf(surface, "last"), cell), "the arrow ends on cell 7");
});

test("a second note on one side of an array takes the next clear side", () => {
  const keys = { name: "keys", kind: "array", settings: { items: cells(4), label: text("keys") } };
  const scene = stepped([
    keys,
    noteOn("first", "keys", "1", "above", "pivot"),
    noteOn("second", "keys", "2", "above", "next"),
  ]);
  const { clock, surface, runtime } = mount(scene, "two");
  const report = shown(runtime, clock, 3);
  const [first, second, array] = ["first.note", "second.note", "keys"].map((name) =>
    boxOf(report, name),
  );
  const stage = report.regions.find(({ name }) => name === "stage").box;
  assert.ok(first.y + first.h <= array.y, "the first note keeps its side");
  assert.ok(!overlapping(first, second), JSON.stringify({ first, second }));
  assert.ok(!overlapping(second, array) && contains(stage, second), JSON.stringify(second));
  for (const { owner, box } of report.labels) {
    assert.ok(!overlapping(second, box), `the second note sits on the caption of ${owner}`);
  }
  assert.ok(holds(tipOf(surface, "first"), boxOf(report, "keys.1")));
  assert.ok(holds(tipOf(surface, "second"), boxOf(report, "keys.2")));
});

test("a note wider than its array is framed and centred with it", () => {
  const pair = () => ({ items: cells(2) });
  const scene = stepped(
    [
      {
        name: "mem",
        kind: "array",
        settings: { ...pair(), label: text("Memory"), in: ref("stage") },
      },
      {
        name: "disk",
        kind: "array",
        settings: { ...pair(), label: text("Disk File"), below: ref("mem") },
      },
      {
        name: "logbox",
        kind: "array",
        settings: { ...pair(), label: text("Log"), beside: ref("mem") },
      },
      noteOn("replay", "logbox", null, "above", "replay after crash"),
    ],
    "side",
  );
  const { clock, runtime } = mount(scene, "replay");
  const report = shown(runtime, clock, 4);
  const note = boxOf(report, "replay.note");
  const [mem, disk, logbox] = ["mem", "disk", "logbox"].map((name) => boxOf(report, name));
  assert.ok(note.w > logbox.w, "the note is wider than its array");
  assert.ok(!overlapping(note, mem) && note.x >= mem.x + mem.w, "the note clears mem");
  for (const { owner, box } of report.labels) {
    assert.ok(!overlapping(note, box), `the note sits on the caption of ${owner}`);
  }
  const stage = report.regions.find(({ name }) => name === "stage").box;
  assert.ok(contains(stage, note));
  // The camera centres the note's room, which is the drawn note but for its frame's padding: the
  // room scales with the camera's zoom and the padding does not.
  const left = Math.min(mem.x, disk.x, note.x);
  const right = Math.max(...[mem, disk, logbox, note].map((box) => box.x + box.w));
  const slack = THEME.spacing[0] * (SCALE_MAX - 1);
  assert.ok(Math.abs((left + right) / 2 - (stage.x + stage.w / 2)) <= slack, `${left} ${right}`);
});

test("a note above a member laid beside another sits in that member's kept room", () => {
  const pair = () => ({ items: cells(2) });
  const written = { value: text("DB 0 holds mykey"), in: ref("stage") };
  const scene = stepped(
    [
      { name: "db", kind: "prose", settings: written },
      {
        name: "mem",
        kind: "array",
        settings: { ...pair(), label: text("Memory"), below: ref("db") },
      },
      {
        name: "logbox",
        kind: "array",
        settings: { ...pair(), label: text("Log"), beside: ref("mem") },
      },
      noteOn("replay", "logbox", null, "above", "replay after crash"),
    ],
    "side",
  );
  const { clock, runtime } = mount(scene, "replay-row");
  const report = shown(runtime, clock, 4);
  const note = boxOf(report, "replay.note");
  const [db, mem, logbox] = ["db", "mem", "logbox"].map((name) => boxOf(report, name));
  assert.ok(note.y + note.h <= logbox.y, JSON.stringify({ note, logbox }));
  assert.ok(note.y >= db.y + db.h, JSON.stringify({ note, db }));
  for (const box of [db, mem, logbox]) assert.ok(!overlapping(note, box), JSON.stringify(note));
  for (const { owner, box } of report.labels) {
    assert.ok(!overlapping(note, box), `the note sits on the caption of ${owner}`);
  }
});

test("a second note on an attached object skips every host its object attaches through", () => {
  const axes = { x: { kind: "span", low: -3, high: 3 }, y: { kind: "span", low: 0, high: 9 } };
  const square = {
    kind: "expr",
    params: ["x"],
    tree: {
      kind: "binary",
      op: "^",
      left: { kind: "name", id: "x" },
      right: { kind: "num", value: 2 },
    },
  };
  const two = { kind: "expr", params: [], tree: { kind: "num", value: 2 } };
  for (const target of ["p", "t"]) {
    const scene = stepped([
      { name: "ax", kind: "axes", settings: axes },
      { name: "f", kind: "plot", settings: { value: square, on: ref("ax") } },
      { name: "p", kind: "point", settings: { at: two, on: ref("f") } },
      { name: "t", kind: "tangent", settings: { at: ref("p"), of: ref("f") } },
      noteOn("first", target, null, "above", "here"),
      noteOn("second", target, null, "above", "and here"),
    ]);
    const { clock, runtime } = mount(scene, `notes-${target}`);
    const report = shown(runtime, clock, 6);
    const [first, second] = ["first.note", "second.note"].map((name) => boxOf(report, name));
    assert.ok(!overlapping(first, second), JSON.stringify({ target, first, second }));
  }
});
