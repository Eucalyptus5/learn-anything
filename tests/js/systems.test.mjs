import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { Budget, evaluate } from "../../client/motion/evaluate.mjs";
import { createGlyphCache } from "../../client/motion/glyphs.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { flowRoom, SYSTEMS } from "../../client/motion/systems.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import { manualClock, recordingSurface } from "./doubles.mjs";
import { classic, mathjax } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const WATER = read("./fixtures/scenes/water.json");
const FLOW = read("./fixtures/scenes/flow.json");
const RATED = read("./fixtures/scenes/rated.json");
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const TYPESET = createTypeset(await mathjax());
const FRAME = 1000 / 30;
const SETTLE = 10000;
const REACH = THEME.spacing[4];
const JAR = WATER.scene.objects.find((object) => object.name === "w_jar").settings;
const STEPS = WATER.scene.steps.length;

function mount(scene = WATER.scene, id = "water") {
  const clock = manualClock(FRAME);
  const surface = recordingSurface();
  const puts = [];
  const put = surface.put;
  surface.put = (id, record) => {
    puts.push([id, record]);
    put(id, record);
  };
  const runtime = createRuntime({
    surface,
    clock,
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE, d3: D3 },
  });
  const loaded = runtime.load({ scene_id: id, version: 1, data: scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  clock.advance(FRAME);
  return { clock, surface, puts, runtime, loaded: loaded.report };
}

function shown(runtime, clock, n) {
  const result = runtime.show(n);
  assert.equal(result.outcome, "fired", JSON.stringify(result));
  clock.advance(FRAME);
  return result.report;
}

function played(runtime, clock, fired, each = () => {}) {
  assert.equal(fired.outcome, "fired", JSON.stringify(fired));
  const reports = [fired.report];
  while (!reports.at(-1).settled) {
    clock.advance(FRAME);
    reports.push(runtime.probe());
    each(reports.at(-1));
    assert.ok(reports.length < SETTLE / FRAME, "the motion never settled");
  }
  return reports;
}

function bounds(points) {
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const [x, y] = [Math.min(...xs), Math.min(...ys)];
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

function inside(points, box) {
  const slack = 1e-9;
  return points.every(
    ([x, y]) =>
      x >= box.x - slack &&
      x <= box.x + box.w + slack &&
      y >= box.y - slack &&
      y <= box.y + box.h + slack,
  );
}

function boxOf(report, name) {
  return report.objects.find((object) => object.name === name).box;
}

function apart(a, b) {
  const dx = Math.max(0, a.x - (b.x + b.w), b.x - (a.x + a.w));
  const dy = Math.max(0, a.y - (b.y + b.h), b.y - (a.y + a.h));
  return Math.hypot(dx, dy);
}

function near(a, b, tolerance = 1e-9) {
  return Math.abs(a[0] - b[0]) <= tolerance && Math.abs(a[1] - b[1]) <= tolerance;
}

test("a container's level is a recipe over dials and never leaves its container", () => {
  const { clock, surface, runtime } = mount();
  shown(runtime, clock, 1);
  const levels = new Set();
  const reports = played(runtime, clock, runtime.play(2), (report) => {
    const outline = bounds(surface.records.get("w_jar:outline").points);
    const fill = surface.records.get("w_jar:level");
    assert.equal(fill.kind, "fill");
    assert.ok(inside(fill.points, outline));
    const top = Math.min(...fill.points.map(([, y]) => y));
    const level = report.dials["w_jar.level"];
    const half = 5e-4;
    const recipe = (w_t) => evaluate(JAR.level.tree, { w_t }, new Budget(THEME.caps.work));
    const [low, high] = [recipe(report.dials.w_t - half), recipe(report.dials.w_t + half)].sort(
      (a, b) => a - b,
    );
    assert.ok(level >= low - half - 1e-9 && level <= high + half + 1e-9, `${level}`);
    const share = (outline.y + outline.h - top) / outline.h;
    const wanted = level / JAR.capacity.value;
    const slack = (half + 1e-9) / JAR.capacity.value;
    assert.ok(Math.abs(share - wanted) <= slack, `${share} against ${wanted}`);
    levels.add(level);
  });
  assert.ok(reports.length > 10);
  assert.ok(levels.size > 10);
});

test("a level above capacity is a runtime failure, never an overflow drawing", () => {
  const scene = structuredClone(WATER.scene);
  scene.objects.find((object) => object.name === "w_jar").settings.capacity.value =
    WATER.expected.capacity;
  const { clock, puts, runtime } = mount(scene);
  shown(runtime, clock, 1);
  const result = runtime.set("w_t", WATER.expected.over);
  assert.equal(result.outcome, "failed");
  assert.equal(result.reason, "runtime");
  assert.match(result.report.failed, /^runtime: /);
  clock.advance(FRAME * 60);
  runtime.probe();
  const put = (name) => puts.filter(([id]) => id === name).map(([, record]) => record);
  const outlines = put("w_jar:outline").map((record) => bounds(record.points));
  const fills = put("w_jar:level");
  assert.ok(outlines.length > 0 && fills.length > 0);
  for (const outline of outlines) assert.deepEqual(outline, outlines[0]);
  for (const fill of fills) {
    assert.ok(inside(fill.points, outlines[0]), JSON.stringify(fill.points));
  }
});

test("flows are labelled arrows between containers or from outside", () => {
  const { clock, surface, runtime } = mount();
  const report = shown(runtime, clock, 1);
  const jar = boxOf(report, "w_jar");
  const middle = jar.y + jar.h / 2;
  const arrow = (name) => [
    surface.records.get(`${name}:shaft`).points[0],
    surface.records.get(`${name}:head`).points[0],
  ];
  const reach = boxOf(report, "w_fill").w;
  assert.ok(reach > REACH, `${reach}`);
  const [fillStart, fillEnd] = arrow("w_fill");
  assert.ok(near(fillStart, [jar.x - reach, middle]), `${fillStart}`);
  assert.ok(near(fillEnd, [jar.x, middle]), `${fillEnd}`);
  const [drainStart, drainEnd] = arrow("w_drain");
  assert.ok(near(drainStart, [jar.x + jar.w, middle]), `${drainStart}`);
  assert.ok(near(drainEnd, [jar.x + jar.w + reach, middle]), `${drainEnd}`);
  for (const [start, end] of [arrow("w_fill"), arrow("w_drain")]) {
    assert.ok(Math.hypot(end[0] - start[0], end[1] - start[1]) >= reach - 1e-2);
  }
  for (const name of ["w_fill", "w_drain"]) {
    assert.equal(surface.records.get(`${name}:head`).kind, "fill");
    const owned = report.labels.filter((label) => label.owner === name);
    assert.equal(owned.length, 1, name);
    const distance = apart(owned[0].box, boxOf(report, name));
    assert.ok(distance <= THEME.spacing[3], `${name} label ${distance} away`);
    assert.ok([...surface.records.keys()].some((id) => id.startsWith(`${name}:label:`)), name);
  }
  assert.deepEqual(
    report.labels.map((label) => label.text).sort(),
    ["2", "40 of 100", "6"],
  );
});

function grown(box, by) {
  return { x: box.x - by, y: box.y - by, w: box.w + 2 * by, h: box.h + 2 * by };
}

function hull(...boxes) {
  const x = Math.min(...boxes.map((box) => box.x));
  const y = Math.min(...boxes.map((box) => box.y));
  const w = Math.max(...boxes.map((box) => box.x + box.w)) - x;
  return { x, y, w, h: Math.max(...boxes.map((box) => box.y + box.h)) - y };
}

test("a flow label keeps clear space from every container stroke and every arrow", () => {
  const half = Math.max(...Object.values(THEME.widths)) / 2;
  for (const [fixture, step] of [
    [WATER, 1],
    [FLOW, 2],
  ]) {
    const { clock, surface, runtime } = mount(fixture.scene, fixture === FLOW ? "flow" : "water");
    const report = shown(runtime, clock, step);
    const kinds = new Map(fixture.scene.objects.map((object) => [object.name, object.kind]));
    const named = (kind) => [...kinds].filter(([, each]) => each === kind).map(([name]) => name);
    const outlines = named("containers").map((name) =>
      grown(bounds(surface.records.get(`${name}:outline`).points), half),
    );
    const arrows = named("flow").map((name) =>
      hull(
        grown(bounds(surface.records.get(`${name}:shaft`).points), half),
        bounds(surface.records.get(`${name}:head`).points),
      ),
    );
    const labels = report.labels.filter((label) => kinds.get(label.owner) === "flow");
    assert.equal(labels.length, 2);
    for (const label of labels) {
      for (const outline of outlines) {
        const clear = apart(label.box, outline);
        assert.ok(clear >= THEME.spacing[1] - 1e-9, `${label.text} ${clear} from its container`);
      }
      for (const arrow of arrows) {
        const clear = apart(label.box, arrow);
        assert.ok(clear >= THEME.spacing[0] - 1e-9, `${label.text} ${clear} from an arrow`);
      }
    }
    if (fixture === FLOW) {
      assert.deepEqual(labels.map((label) => label.text).sort(), FLOW.expected.labels);
    }
  }
});

test("an unlabelled flow on a live dial keeps its arrow and its container when the dial is set", () => {
  const { clock, surface, runtime } = mount(RATED.scene, "rated");
  const before = shown(runtime, clock, 1);
  const shaft = () => surface.records.get("fill:shaft").points.map((point) => [...point]);
  const drawn = shaft();
  const reports = played(runtime, clock, runtime.set("c", RATED.expected.turned));
  const after = reports.at(-1);
  assert.equal(after.dials["fill.rate"], RATED.expected.turned);
  assert.deepEqual(boxOf(after, "jar"), boxOf(before, "jar"));
  assert.deepEqual(boxOf(after, "fill"), boxOf(before, "fill"));
  assert.deepEqual(shaft(), drawn);
  assert.deepEqual(
    after.labels.filter((label) => label.owner === "fill").map((label) => label.text),
    [String(RATED.expected.turned)],
  );
});

test("reports carry each level and rate as property dials", () => {
  const { clock, runtime, loaded } = mount();
  const reports = [loaded];
  for (let n = 1; n <= STEPS; n += 1) {
    reports.push(played(runtime, clock, runtime.play(n)).at(-1));
    reports.push(shown(runtime, clock, n));
  }
  for (const report of reports) {
    assert.ok(report.settled);
    for (const dial of ["w_jar.level", "w_fill.rate", "w_drain.rate"]) {
      assert.ok(Number.isFinite(report.dials[dial]), `${dial} at step ${report.step}`);
    }
    assert.equal(report.dials["w_fill.rate"], 6);
    assert.equal(report.dials["w_drain.rate"], 2);
  }
  assert.equal(reports[0].dials["w_jar.level"], 40);
  assert.equal(reports.at(-1).dials["w_jar.level"], 80);
});

test("a live flow caption is measured at both ends of its rate dial", () => {
  const glyphs = createGlyphCache(TYPESET);
  const label = {
    kind: "live_text",
    line: 1,
    column: 1,
    parts: [{ kind: "readout", name: "rate", owner: "fill" }, " litres per hour"],
  };
  const fill = {
    name: "fill",
    kind: "flow",
    region: "stage",
    settings: { into: { kind: "ref", name: "jar" }, rate: { kind: "ref", name: "r" }, label },
  };
  const dials = { r: { value: 6, low: 0, high: 1000, live: true } };
  const measured = (r) =>
    SYSTEMS.flow.measure(fill, { theme: THEME, glyphs, values: { r }, dials });
  const wide = (text) => (glyphs.get({ label: text }).width * THEME.text.body) / 1000;
  const room = flowRoom(THEME) + THEME.spacing[0];
  const widest = Math.max(wide("0 litres per hour"), wide("1000 litres per hour"));
  const { w } = measured(6);
  assert.ok(widest + room > THEME.spacing[4]);
  assert.equal(w, widest + room);
  assert.ok(w > wide("6 litres per hour") + room);
  assert.equal(measured(500).w, w);
});
