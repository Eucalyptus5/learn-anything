import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { easer } from "../../client/motion/ease.mjs";
import { layoutScene } from "../../client/motion/layout.mjs";
import { layoutReport } from "../../client/motion/report.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import {
  fixedMeasure,
  fixedTypeset,
  manualClock,
  recordingSurface,
  standInBlocks,
} from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const LAYOUT = read("./fixtures/scenes/layout.json");
const QUEUE = read("./fixtures/scenes/queue.json");
const GAP = THEME.spacing[2];
const INSET = THEME.spacing[1];
const REACH = THEME.spacing[4];
const SIZES = {
  axes: { w: 600, h: 300, texts: [24] },
  graph: { w: 420, h: 180, texts: [30] },
  queue: { w: 300, h: 260, texts: [30] },
  math: { w: 360, h: 60, texts: [34] },
};

function mount(measure) {
  return createRuntime({
    surface: recordingSurface(),
    clock: manualClock(1000 / 30),
    typeset: fixedTypeset(),
    theme: THEME,
    blocks: standInBlocks(measure),
  });
}

function boxes(report) {
  return Object.fromEntries(report.objects.map((object) => [object.name, object.box]));
}

function inside(box, region) {
  return (
    box.x >= region.x &&
    box.y >= region.y &&
    box.x + box.w <= region.x + region.w &&
    box.y + box.h <= region.y + region.h
  );
}

function copied(scene, from, names) {
  const crowded = structuredClone(scene);
  const source = crowded.objects.find((object) => object.name === from);
  for (const name of names) {
    const rename = (prop) => `${name}.${prop.slice(from.length + 1)}`;
    crowded.objects.push({ ...structuredClone(source), name, props: source.props.map(rename) });
    for (const dial of crowded.dials.filter((each) => each.owner === from)) {
      crowded.dials.push({ ...dial, name: rename(dial.name), owner: name });
    }
    for (const snapshot of crowded.snapshots) {
      for (const prop of source.props) snapshot[rename(prop)] = snapshot[prop];
    }
  }
  return crowded;
}

test("relations place an object one spacing step from its reference", () => {
  const runtime = mount(fixedMeasure(SIZES));
  assert.equal(runtime.load({ scene_id: "layout", version: 1, data: LAYOUT.scene }).outcome, "fired");
  const report = runtime.show(2).report;
  const [region] = report.regions;
  assert.equal(region.name, "stage");
  assert.equal(region.count, 4);
  assert.ok(region.crowding > 0 && region.crowding <= 1, `${region.crowding}`);
  const { ax, g, q, eq } = boxes(report);
  assert.equal(ax.x, region.box.x + INSET);
  assert.equal(ax.y, region.box.y + INSET);
  assert.equal(g.y, ax.y + ax.h + GAP);
  assert.equal(q.x, g.x + g.w + GAP);
  assert.equal(q.y, g.y);
  const lowest = Math.max(...[ax, g, q].map((box) => box.y + box.h));
  assert.equal(eq.y, lowest + GAP);
  assert.equal(eq.x, region.box.x + INSET);
  assert.equal(report.smallest_text, 24);
  assert.equal(report.failed, null);
});

test("a region too full for legible text fails with the region, its count and the smallest size", () => {
  const tall = { w: 300, h: 400, texts: [30] };
  const measure = fixedMeasure({ axes: tall, graph: tall, queue: tall, math: tall });
  const scene = copied(LAYOUT.scene, "eq", ["e1", "e2"]);
  const result = mount(measure).load({ scene_id: "layout", version: 1, data: scene });
  assert.equal(result.outcome, "failed");
  assert.equal(result.reason, "layout");
  assert.match(result.report.failed, /^layout: region stage holds 6 objects, smallest text \d+\.\d$/);
  assert.ok(Number(result.report.failed.split(" ").at(-1)) < THEME.stage.min_text);
  assert.equal(result.position.scene_id, null);

  const roomy = mount(fixedMeasure()).load({ scene_id: "layout", version: 1, data: scene });
  assert.equal(roomy.outcome, "fired");
  assert.equal(roomy.report.regions[0].count, 6);
});

function byItems(object, values) {
  const items = values[`${object.name}.items`];
  return { w: 100 * (items === undefined ? 1 : items.length), h: 100, texts: [30] };
}

function midDequeue() {
  const clock = manualClock(1000 / 30);
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    blocks: standInBlocks(byItems),
  });
  runtime.load({ scene_id: "queue", version: 1, data: QUEUE.scene });
  assert.equal(boxes(runtime.show(1).report).q.w, 200);
  const [[dequeue]] = QUEUE.scene.steps[1].stages;
  assert.equal(runtime.play(2).outcome, "fired");
  clock.advance((dequeue.duration_s * 1000) / 2);
  return { clock, runtime, dequeue };
}

test("a box moves between its endpoints by the step's eased progress", () => {
  const { clock, runtime, dequeue } = midDequeue();
  const middle = runtime.probe();
  assert.equal(middle.settled, false);
  const eased = easer(THEME)(dequeue.ease, 0.5);
  assert.ok(Math.abs(boxes(middle).q.w - (200 - 100 * eased)) <= 1e-3, `${boxes(middle).q.w}`);
  clock.advance(dequeue.duration_s * 1000);
  assert.equal(boxes(runtime.probe()).q.w, 100);
});

test("a command that starts no motion leaves a moving box where it is", () => {
  const { clock, runtime, dequeue } = midDequeue();
  const before = boxes(runtime.probe()).q;
  const drawn = runtime.draw({ g: { kind: "plot" } });
  assert.equal(drawn.outcome, "fired");
  assert.deepEqual(boxes(drawn.report).q, before);
  assert.deepEqual(boxes(runtime.probe()).q, before);
  clock.advance(dequeue.duration_s * 1000);
  assert.equal(boxes(runtime.probe()).q.w, 100);
});

test("a live addition is laid out under its key in the board's first region", () => {
  const runtime = mount(fixedMeasure());
  runtime.load({ scene_id: "layout", version: 1, data: LAYOUT.scene });
  const drawn = runtime.draw({ g2: { kind: "plot" } });
  assert.equal(drawn.outcome, "fired");
  const added = drawn.report.objects.find((object) => object.name === "g2");
  assert.equal(added.kind, "plot");
  assert.equal(added.region, "stage");
  const [region] = drawn.report.regions;
  assert.ok(inside(added.box, region.box), JSON.stringify(added.box));
  for (const other of drawn.report.objects.filter((o) => o !== added)) {
    const { x, y, w, h } = other.box;
    const clear =
      added.box.x >= x + w + GAP ||
      x >= added.box.x + added.box.w + GAP ||
      added.box.y >= y + h + GAP ||
      y >= added.box.y + added.box.h + GAP;
    assert.ok(clear, `${other.name} ${JSON.stringify([other.box, added.box])}`);
  }

  const blank = mount(fixedMeasure(SIZES)).draw({ g: { kind: "plot" } });
  assert.equal(blank.outcome, "fired");
  assert.deepEqual(
    blank.report.objects.map((object) => [object.name, object.region]),
    [["g", "stage"]],
  );
});

test("align right lines an object up with its region's right side", () => {
  const ref = (name) => ({ kind: "ref", name, index: null });
  const scene = {
    board: "side",
    objects: [
      { name: "ax", kind: "axes", region: "stage", settings: {} },
      { name: "eq", kind: "math", region: "side", settings: { align: ref("right") } },
      { name: "rule", kind: "math", region: "side", settings: { align: ref("left") } },
    ],
  };
  const laid = layoutScene({
    scene,
    values: {},
    live: {},
    theme: THEME,
    measure: fixedMeasure(SIZES),
  });
  const { eq, rule } = Object.fromEntries(laid.objects.map((each) => [each.name, each.box]));
  const side = THEME.boards.side.side;
  assert.equal(eq.x + eq.w, side.x + side.w - INSET);
  assert.equal(eq.y, side.y + INSET);
  assert.equal(rule.x, side.x + INSET);
  assert.equal(rule.y, eq.y + eq.h + GAP);
});

test("attached objects take their subject's box and flows join their containers", () => {
  const ref = (name) => ({ kind: "ref", name, index: null });
  const object = (name, kind, settings = {}) => ({ name, kind, region: "stage", settings });
  const scene = {
    board: "full",
    objects: [
      object("ax", "axes"),
      object("f", "plot", { on: ref("ax") }),
      object("p", "point", { on: ref("f") }),
      object("tag", "label", { on: ref("p") }),
      object("h", "dial"),
      object("xs", "iterate"),
      object("jar", "containers", { below: ref("ax") }),
      object("pot", "containers", { beside: ref("jar") }),
      object("fill", "flow", { into: ref("jar") }),
      object("pour", "flow", { from: ref("jar"), into: ref("pot") }),
    ],
  };
  const laid = layoutScene({
    scene,
    values: {},
    live: {},
    theme: THEME,
    measure: fixedMeasure(SIZES),
  });
  const placed = Object.fromEntries(laid.objects.map((each) => [each.name, each.box]));
  assert.deepEqual(Object.keys(placed), ["ax", "f", "p", "tag", "jar", "pot", "fill", "pour"]);
  for (const name of ["f", "p", "tag"]) assert.deepEqual(placed[name], placed.ax);
  assert.equal(laid.regions[0].count, 6);
  const { jar, pot, fill, pour } = placed;
  assert.equal(jar.x, placed.ax.x + REACH);
  assert.equal(jar.y, placed.ax.y + placed.ax.h + GAP);
  assert.deepEqual(fill, { x: jar.x - REACH, y: jar.y + jar.h / 2, w: REACH, h: 0 });
  assert.equal(pot.x, jar.x + jar.w + GAP);
  assert.equal(pour.x, jar.x + jar.w);
  assert.equal(pour.w, pot.x - (jar.x + jar.w));
});

test("a 3D region lays out like any region", () => {
  const theme = structuredClone(THEME);
  theme.boards.space = {
    stage: { x: 64, y: 64, w: 976, h: 772 },
    view: { x: 1080, y: 64, w: 456, h: 772 },
  };
  const scene = {
    board: "space",
    objects: [
      { name: "ax", kind: "axes", region: "stage", settings: {} },
      { name: "globe", kind: "sphere", region: "view", settings: {} },
    ],
  };
  const measure = fixedMeasure({ ...SIZES, sphere: { w: 300, h: 300, texts: [], three: true } });
  const layout = layoutScene({ scene, values: {}, live: {}, theme, measure });
  const report = layoutReport({
    step: 0,
    progress: 1,
    settled: true,
    dials: { "globe.opacity": 1, "globe.drawn": 1 },
    layout: { ...layout, labels: [], parts: [] },
    blank: false,
    failed: null,
  });
  const [axes, globe] = report.objects;
  assert.deepEqual(Object.keys(globe).sort(), Object.keys(axes).sort());
  assert.equal(globe.region, "view");
  assert.equal(globe.visible, true);
  assert.ok(inside(globe.box, theme.boards.space.view), JSON.stringify(globe.box));
  assert.deepEqual(
    report.regions.map((region) => [region.name, region.count]),
    [
      ["stage", 1],
      ["view", 1],
    ],
  );
});
