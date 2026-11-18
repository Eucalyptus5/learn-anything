import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { easer } from "../../client/motion/ease.mjs";
import { frameLayout, SCALE_MAX } from "../../client/motion/camera.mjs";
import { createGlyphCache } from "../../client/motion/glyphs.mjs";
import {
  layoutScene,
  legibility,
  mixLayout,
  placeDrawings,
  reached,
} from "../../client/motion/layout.mjs";
import { layoutReport } from "../../client/motion/report.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import {
  fixedMeasure,
  fixedTypeset,
  manualClock,
  recordingSurface,
  standInBlocks,
} from "./doubles.mjs";
import { classic, mathjax } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const LAYOUT = read("./fixtures/scenes/layout.json");
const QUEUE = read("./fixtures/scenes/queue.json");
const CENTRE = read("./fixtures/scenes/centre.json");
const REVEAL = read("./fixtures/scenes/reveal.json");
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const TYPESET = createTypeset(await mathjax());
const GAP = THEME.spacing[2];
const INSET = THEME.spacing[1];
const REACH = THEME.spacing[4];
const ROUNDED = 1e-2;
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

function real() {
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock: manualClock(1000 / 30),
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE, d3: D3 },
  });
  const loaded = runtime.load({ scene_id: "centre", version: 1, data: CENTRE.scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  return runtime;
}

function close(actual, expected, tolerance) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} is not ${expected}`);
}

function centred(content, region, tolerance = 1e-3) {
  close(content.x + content.w / 2, region.x + region.w / 2, tolerance);
  close(content.y + content.h / 2, region.y + region.h / 2, tolerance);
}

function spanned(...each) {
  const left = Math.min(...each.map((box) => box.x));
  const top = Math.min(...each.map((box) => box.y));
  return {
    x: left,
    y: top,
    w: Math.max(...each.map((box) => box.x + box.w)) - left,
    h: Math.max(...each.map((box) => box.y + box.h)) - top,
  };
}

function lone(sizes, settings = {}) {
  const scene = {
    board: "full",
    objects: [{ name: "eq", kind: "math", region: "stage", settings }],
  };
  return layoutScene({ scene, values: {}, live: {}, theme: THEME, measure: fixedMeasure(sizes) });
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
  centred(spanned(ax, g, q, eq), region.box, ROUNDED);
  const scale = ax.w / SIZES.axes.w;
  assert.ok(scale > 1, `${scale}`);
  close(g.y, ax.y + ax.h + GAP * scale, ROUNDED);
  close(q.x, g.x + g.w + GAP * scale, ROUNDED);
  assert.equal(q.y, g.y);
  const lowest = Math.max(...[ax, g, q].map((box) => box.y + box.h));
  close(eq.y, lowest + GAP * scale, ROUNDED);
  const row = spanned(g, q);
  close(row.x + row.w / 2, ax.x + ax.w / 2, ROUNDED);
  close(eq.x + eq.w / 2, ax.x + ax.w / 2, ROUNDED);
  close(report.smallest_text, 24 * scale, ROUNDED);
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
  assert.equal(boxes(runtime.show(1).report).q.w, 200 * SCALE_MAX);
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
  const width = SCALE_MAX * (200 - 100 * eased);
  assert.ok(Math.abs(boxes(middle).q.w - width) <= 1e-3, `${boxes(middle).q.w}`);
  clock.advance(dequeue.duration_s * 1000);
  assert.equal(boxes(runtime.probe()).q.w, 100 * SCALE_MAX);
});

test("a command that starts no motion leaves a moving box where it is", () => {
  const { clock, runtime, dequeue } = midDequeue();
  const before = boxes(runtime.probe()).q;
  const drawn = runtime.draw({ g: { kind: "plot" } });
  assert.equal(drawn.outcome, "fired");
  assert.deepEqual(boxes(drawn.report).q, before);
  assert.deepEqual(boxes(runtime.probe()).q, before);
  clock.advance(dequeue.duration_s * 1000);
  assert.equal(boxes(runtime.probe()).q.w, 100 * SCALE_MAX);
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
  assert.equal(rule.x, side.x + INSET);
  assert.equal(rule.y, eq.y + eq.h + GAP);
  const both = spanned(eq, rule);
  close(both.y + both.h / 2, side.y + side.h / 2, 1e-3);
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
  close((jar.x - REACH + pot.x + pot.w) / 2, placed.ax.x + placed.ax.w / 2, 1e-9);
  assert.equal(jar.y, placed.ax.y + placed.ax.h + GAP);
  const head = THEME.spacing[1];
  assert.deepEqual(fill, { x: jar.x - REACH, y: jar.y + jar.h / 2 - head / 2, w: REACH, h: head });
  assert.equal(pot.x, jar.x + jar.w + GAP);
  assert.equal(pour.x, jar.x + jar.w);
  assert.equal(pour.w, pot.x - (jar.x + jar.w));
});

test("a flow reaches as far as its measure asks and its container makes room for it", () => {
  const ref = (name) => ({ kind: "ref", name, index: null });
  const object = (name, kind, settings = {}) => ({ name, kind, region: "stage", settings });
  const scene = {
    board: "full",
    objects: [
      object("jar", "containers", { align: ref("left") }),
      object("fill", "flow", { into: ref("jar") }),
      object("trickle", "flow", { into: ref("jar") }),
      object("drain", "flow", { from: ref("jar") }),
    ],
  };
  const reaches = { fill: 3 * REACH, trickle: REACH, drain: 5 * REACH };
  const measure = (each) =>
    each.kind === "flow" ? { w: reaches[each.name], h: 0, texts: [] } : { ...SIZES.queue };
  const laid = layoutScene({ scene, values: {}, live: {}, theme: THEME, measure });
  const placed = Object.fromEntries(laid.objects.map((each) => [each.name, each.box]));
  const { jar, fill, trickle, drain } = placed;
  const area = laid.regions[0].box;
  assert.equal(fill.x, area.x + INSET);
  assert.equal(jar.x, fill.x + 3 * REACH);
  assert.equal(fill.w, 3 * REACH);
  assert.equal(trickle.x, jar.x - REACH);
  assert.equal(drain.x, jar.x + jar.w);
  assert.equal(drain.w, 5 * REACH);
  for (const flow of [fill, trickle, drain]) {
    assert.equal(flow.y + flow.h / 2, jar.y + jar.h / 2);
    assert.equal(flow.h, THEME.spacing[1]);
  }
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

test("a region's scene content is centred in its region", () => {
  const report = real().show(3).report;
  const { g, m, q } = boxes(report);
  const homes = Object.fromEntries(report.objects.map((object) => [object.name, object.region]));
  for (const [name, region] of Object.entries(CENTRE.expected.regions)) {
    assert.equal(homes[name], region);
  }
  const { stage, strip } = THEME.boards.strip;
  centred(spanned(g, m), stage);
  centred(q, strip);
});

test("an object holds still until its own region gains a member", () => {
  const runtime = real();
  const first = boxes(runtime.show(1).report).g;
  assert.deepEqual(boxes(runtime.show(2).report).g, first);
  const { g, m } = boxes(runtime.show(3).report);
  assert.ok(g.w <= first.w, JSON.stringify([g, first]));
  centred(spanned(g, m), THEME.boards.strip.stage);
});

test("crowding is the content's size over the region's, wherever it sits", () => {
  const sizes = { math: { w: 400, h: 100, texts: [30] } };
  const stage = THEME.boards.full.stage;
  close(lone(sizes).regions[0].crowding, (400 + 32) / 1472, 1e-9);
  const right = lone(sizes, { align: { kind: "ref", name: "right", index: null } });
  close(right.regions[0].crowding, (400 + 32) / 1472, 1e-9);
  const [eq] = right.objects;
  assert.equal(eq.box.x + eq.box.w, stage.x + stage.w - INSET);
});

test("an overfull region shrinks and stays centred", () => {
  const laid = lone({ math: { w: 1600, h: 100, texts: [40] } });
  const crowding = (1600 + 32) / 1472;
  close(laid.regions[0].crowding, crowding, 1e-9);
  const [eq] = laid.objects;
  close(eq.box.w, 1600 / crowding, 1e-6);
  centred(eq.box, THEME.boards.full.stage);
  assert.equal(laid.smallest_text, 40 / crowding);
});

test("a live drawing lands in free space beside centred content", () => {
  const runtime = real();
  const shown = runtime.show(1).report;
  const before = boxes(shown).g;
  const m = CENTRE.scene.objects.find((object) => object.name === "m");
  const drawn = runtime.draw({ extra: { kind: "math", settings: structuredClone(m.settings) } });
  assert.equal(drawn.outcome, "fired", JSON.stringify(drawn));
  const added = drawn.report.objects.find((object) => object.name === "extra");
  const region = THEME.boards.strip[added.region];
  const inner = {
    x: region.x + INSET,
    y: region.y + INSET,
    w: region.w - 2 * INSET,
    h: region.h - 2 * INSET,
  };
  assert.ok(inside(added.box, inner), JSON.stringify(added.box));
  for (const other of drawn.report.objects.filter((each) => each !== added)) {
    const { x, y, w, h } = other.box;
    const clear =
      added.box.x >= x + w + GAP ||
      x >= added.box.x + added.box.w + GAP ||
      added.box.y >= y + h + GAP ||
      y >= added.box.y + added.box.h + GAP;
    assert.ok(clear, `${other.name} ${JSON.stringify([other.box, added.box])}`);
  }
  assert.deepEqual(boxes(drawn.report).g, before);
});

test("a region whose blocks hold no text reports no smallest text", () => {
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock: manualClock(1000 / 30),
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
  });
  const loaded = runtime.load({ scene_id: "reveal", version: 1, data: REVEAL.scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  const report = runtime.show(2).report;
  assert.equal(report.labels.length, 2);
  assert.equal(report.smallest_text, null);
  assert.equal(report.failed, null);
  assert.deepEqual(legibility([], THEME), { smallest_text: null, failed: null });
  const empty = { objects: [], regions: [], smallest_text: null, failed: null };
  assert.equal(mixLayout(empty, { ...empty, smallest_text: 30 }, 0.5).smallest_text, 30);
});

test("a mix carries each region's scale, box and view", () => {
  const from = {
    objects: [],
    regions: [{ name: "stage", box: { x: 0, y: 0, w: 100, h: 100 }, crowding: 0 }],
    scales: { stage: 3 },
    views: { stage: { x: 0, y: 0, w: 300, h: 300 } },
    shown: ["a"],
    whole: false,
    smallest_text: null,
    failed: null,
  };
  const to = {
    ...from,
    regions: [{ name: "stage", box: { x: 100, y: 0, w: 100, h: 100 }, crowding: 0 }],
    scales: { stage: 2 },
    views: { stage: { x: 100, y: 0, w: 100, h: 100 } },
    shown: ["a", "b"],
    whole: true,
  };
  const mixed = mixLayout(from, to, 0.25);
  assert.equal(mixed.scales.stage, 2.75);
  assert.deepEqual(mixed.regions[0].box, { x: 25, y: 0, w: 100, h: 100 });
  assert.deepEqual(mixed.views.stage, { x: 25, y: 0, w: 250, h: 250 });
  assert.deepEqual(mixed.shown, ["a", "b"]);
  assert.equal(mixed.whole, true);
  const bare = mixLayout({ ...from, scales: {}, views: {} }, to, 0.25);
  assert.deepEqual(bare.scales, to.scales);
  assert.deepEqual(bare.views, to.views);
});

function labelled(characters) {
  const dial = (name, value) => ({ name, owner: name.split(".")[0], value, low: 0, high: 1 });
  const write = (n, name) => ({
    n,
    stages: [
      [
        {
          verb: "write",
          family: "enter",
          ease: "enter",
          fit: "theme",
          flourish: false,
          duration_s: 0.9,
          steps: 1,
          targets: [name],
          moves: [{ dial: `${name}.drawn`, to: 1 }],
        },
      ],
    ],
  });
  const atom = { kind: "atom", role: "ident", text: "x".repeat(characters) };
  const tree = { kind: "row", items: [atom] };
  return {
    board: "side",
    regions: ["side"],
    objects: [
      {
        name: "m",
        kind: "math",
        region: "side",
        props: ["m.drawn", "m.opacity"],
        settings: { value: { kind: "tex", tree } },
      },
      {
        name: "tag",
        kind: "label",
        region: "side",
        props: ["tag.drawn", "tag.opacity"],
        settings: {
          on: { kind: "ref", name: "m", index: null },
          value: { kind: "text", text: "the update rule" },
        },
      },
    ],
    dials: ["m", "tag"].flatMap((name) => [dial(`${name}.drawn`, 0), dial(`${name}.opacity`, 1)]),
    steps: [write(1, "m"), write(2, "tag")],
  };
}

test("the camera counts members not yet seen, so a crowded scene fails at load", () => {
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock: manualClock(1000 / 30),
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
  });
  const crowded = runtime.load({ scene_id: "labelled", version: 1, data: labelled(27) });
  assert.equal(crowded.outcome, "failed", JSON.stringify(crowded));
  assert.equal(crowded.reason, "layout");
  assert.match(crowded.report.failed, /^layout: region side holds 2 objects/);
  assert.ok(crowded.report.smallest_text < THEME.stage.min_text, JSON.stringify(crowded.report));
});

test("a label keeps its body size, so a crowded region's legibility leaves it out", () => {
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock: manualClock(1000 / 30),
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
  });
  const loaded = runtime.load({ scene_id: "labelled", version: 1, data: labelled(25) });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  assert.equal(loaded.report.failed, null);
  const report = runtime.show(2).report;
  assert.equal(report.failed, null);
  const [tag] = report.labels.filter((label) => label.text === "the update rule");
  assert.equal(tag.owner, "m");
  assert.equal(tag.size, THEME.text.body);

  const side = THEME.boards.side.side;
  const width = 25 * 0.6 * THEME.text.math;
  const crowding = (width + 2 * INSET) / side.w;
  const camera = side.w / (width / crowding + 2 * THEME.spacing[3]);
  const [region] = report.regions.filter((each) => each.name === "side");
  close(region.crowding, crowding, 1e-3);
  close(report.smallest_text, (THEME.text.math / crowding) * camera, 1e-3);
  assert.ok(report.smallest_text < THEME.text.body);
});

const LABEL_GAP = THEME.geometry.label_gap;
const RESERVE = 20 + LABEL_GAP;

function captioned(objects, values = {}) {
  const layout = layoutScene({
    scene: { board: "full", objects },
    values,
    live: {},
    theme: THEME,
    measure: fixedMeasure(SIZES),
    extent: (text) => ({ w: 10 * text.length, h: 20, size: 24 }),
  });
  assert.ok(layout.regions[0].crowding <= 1, `${layout.regions[0].crowding}`);
  return boxes(layout);
}

function placing(name, kind, settings = {}) {
  return { name, kind, region: "stage", settings };
}

function ref(name) {
  return { kind: "ref", name, index: null };
}

function words(text) {
  return { kind: "text", text, line: 1, column: 1 };
}

test("an object placed below a captioned block starts below its caption", () => {
  const { q, m } = captioned([
    placing("q", "queue", { label: words("visited") }),
    placing("m", "math", { below: ref("q") }),
  ]);
  assert.equal(m.y, q.y + q.h + RESERVE + GAP);
  close(m.x + m.w / 2, q.x + q.w / 2, 1e-9);
});

test("a label block on a block reserves its height", () => {
  const counted = { kind: "readout", name: "n", owner: null };
  const once = captioned([
    placing("g", "graph"),
    placing("tag", "label", { on: ref("g"), value: words("frontier") }),
    placing("q", "queue", { below: ref("g") }),
  ]);
  assert.equal(once.q.y, once.g.y + once.g.h + RESERVE + GAP);
  const twice = captioned([
    placing("g", "graph"),
    placing("tag", "label", { on: ref("g"), value: words("frontier") }),
    placing("seen", "label", {
      on: ref("g"),
      value: { kind: "live_text", parts: ["seen ", counted], line: 1, column: 1 },
    }),
    placing("q", "queue", { below: ref("g") }),
  ]);
  assert.equal(twice.q.y, twice.g.y + twice.g.h + 2 * RESERVE + GAP);
});

test("side-by-side captions keep two gaps apart and clear an overhanging neighbour", () => {
  const wide = captioned([
    placing("q1", "queue", { label: words("x".repeat(40)) }),
    placing("q2", "queue", { beside: ref("q1"), label: words("y".repeat(36)) }),
  ]);
  assert.equal(wide.q2.x, wide.q1.x + wide.q1.w + 50 + 2 * GAP + 30);
  assert.equal(wide.q2.y, wide.q1.y);
  const tagged = captioned([
    placing("q1", "queue"),
    placing("tag", "label", { on: ref("q1"), value: words("z".repeat(34)) }),
    placing("q2", "queue", { beside: ref("q1") }),
  ]);
  assert.equal(tagged.q2.x, tagged.q1.x + tagged.q1.w + 20 + GAP);
  const narrow = captioned([
    placing("q1", "queue", { label: words("visited") }),
    placing("q2", "queue", { beside: ref("q1"), label: words("waiting") }),
  ]);
  assert.equal(narrow.q2.x, narrow.q1.x + narrow.q1.w + GAP);
  const near = captioned([
    placing("q1", "queue", { label: words("v".repeat(28)) }),
    placing("q2", "queue", { beside: ref("q1"), label: words("w".repeat(28)) }),
  ]);
  assert.equal(near.q2.x, near.q1.x + near.q1.w - 10 + 2 * GAP - 10);
});

test("the region floor clears the caption above", () => {
  const { q1, q2 } = captioned([
    placing("q1", "queue", { label: words("visited") }),
    placing("q2", "queue"),
  ]);
  assert.equal(q2.y, q1.y + q1.h + RESERVE + GAP);
});

test("a title or an above caption reserves nothing below", () => {
  const titled = captioned([
    placing("g", "graph", { label: words("the graph") }),
    placing("q", "queue", { below: ref("g") }),
  ]);
  assert.equal(titled.q.y, titled.g.y + titled.g.h + GAP);
  const plotted = captioned([
    placing("ax", "axes"),
    placing("f", "plot", { on: ref("ax"), label: words("f of x") }),
    placing("m", "math", { below: ref("ax") }),
  ]);
  assert.equal(plotted.m.y, plotted.ax.y + plotted.ax.h + GAP);
  const followed = captioned([
    placing("ax", "axes"),
    placing("f", "plot", { on: ref("ax"), label: words("f of x") }),
    placing("m", "math"),
  ]);
  assert.equal(followed.m.y, followed.ax.y + followed.ax.h + GAP);
});

function observing() {
  const dial = (name, value) => ({ name, owner: name.split(".")[0], value, low: 0, high: 1 });
  const span = (low, high) => ({ kind: "span", low, high });
  const drawing = (name) => ({
    verb: "draw",
    family: "enter",
    ease: "enter",
    fit: "theme",
    flourish: false,
    duration_s: 0.9,
    steps: 1,
    targets: [name],
    moves: [{ dial: `${name}.drawn`, to: 1 }],
  });
  const object = (name, kind, settings) => ({
    ...placing(name, kind, settings),
    region: "side",
    props: [`${name}.drawn`, `${name}.opacity`],
  });
  const x = { kind: "name", id: "x" };
  const squared = { kind: "binary", op: "*", left: x, right: x };
  const tree = { kind: "binary", op: "-", left: { kind: "num", value: 2 }, right: squared };
  return {
    board: "side",
    regions: ["side"],
    objects: [
      object("nl", "number_line", { x: span(0, 8), label: words("observations") }),
      object("ax", "axes", { x: span(0, 8), y: span(-25, 2), below: ref("nl") }),
      object("f", "plot", {
        value: { kind: "expr", tree, params: ["x"] },
        on: ref("ax"),
        label: words("log-likelihood"),
      }),
    ],
    dials: ["nl", "ax", "f"].flatMap((name) => [
      dial(`${name}.drawn`, 0),
      dial(`${name}.opacity`, 1),
    ]),
    steps: [
      { n: 1, stages: [[drawing("nl")]] },
      { n: 2, stages: [[drawing("ax"), drawing("f")]] },
    ],
  };
}

test("an axes below a captioned member leaves room for its plot's label", () => {
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock: manualClock(1000 / 30),
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
  });
  const loaded = runtime.load({ scene_id: "observing", version: 1, data: observing() });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  let judged = 0;
  for (let n = 0; n <= 2; n += 1) {
    const { labels } = runtime.show(n).report;
    const caption = labels.find((label) => label.owner === "nl");
    const plotted = labels.find((label) => label.owner === "f");
    if (caption === undefined || plotted === undefined) continue;
    judged += 1;
    const zoom = Math.max(caption.size, plotted.size) / THEME.text.body;
    const below = plotted.box.y - (caption.box.y + caption.box.h);
    assert.ok(below >= GAP * zoom, JSON.stringify([n, caption, plotted]));
    assert.equal(plotted.moved, 0);
  }
  assert.equal(judged, 1);
});

test("a number line caption sits one label gap under its line", () => {
  const line = {
    ...placing("nl", "number_line", { x: span(0, 10), label: words("count") }),
    props: ["nl.drawn", "nl.opacity"],
  };
  const scene = {
    board: "full",
    regions: ["stage"],
    objects: [line],
    dials: ["nl.drawn", "nl.opacity"].map((name) => ({
      name,
      owner: "nl",
      value: 1,
      low: 0,
      high: 1,
    })),
    steps: [],
  };
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock: manualClock(1000 / 30),
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
  });
  const loaded = runtime.load({ scene_id: "lined", version: 1, data: scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  const report = runtime.show(0).report;
  const { box } = report.objects.find((object) => object.name === "nl");
  const caption = report.labels.find((label) => label.owner === "nl");
  const zoom = Math.max(1, caption.size / THEME.text.body);
  const ctx = { box, theme: THEME, glyphs: createGlyphCache(TYPESET), values: {}, zoom };
  const { numerals } = BLOCKS.number_line.draw(line, ctx).positions.marks.nl;
  const numbered = Math.max(...numerals.map((each) => each.y + each.h));
  close(caption.box.y - numbered, THEME.geometry.label_gap, 1);
});

test("no object moves when its caption appears", () => {
  const objects = [
    placing("q", "queue", { label: words("visited") }),
    placing("m", "math", { below: ref("q") }),
  ];
  const unseen = captioned(objects, { "q.opacity": 0 });
  const seen = captioned(objects, { "q.opacity": 1 });
  assert.deepEqual(unseen, seen);
  for (const { q, m } of [unseen, seen]) assert.equal(m.y, q.y + q.h + RESERVE + GAP);
});

const NOTE_PAD = THEME.spacing[0];
const NOTE_REACH = THEME.spacing[3];
const NOTE_H = 20 + 2 * NOTE_PAD;

function noting(objects, values = {}) {
  return layoutScene({
    scene: { board: "full", objects },
    values,
    live: {},
    theme: THEME,
    measure: fixedMeasure(SIZES),
    extent: (text) => ({ w: 10 * text.length, h: 20, size: 24 }),
  });
}

function note(name, on, side, text) {
  return placing(name, "callout", { on: ref(on), value: words(text), side: ref(side) });
}

function laid(layout, name) {
  return layout.objects.find((object) => object.name === name);
}

test("a note's room is kept on its callout's side, so a member there starts past it", () => {
  const plain = [placing("db", "math"), placing("q", "queue", { below: ref("db") })];
  const bare = boxes(noting(plain));
  assert.equal(bare.q.y, bare.db.y + bare.db.h + GAP);
  const objects = [...plain, note("c", "q", "above", "x".repeat(8))];
  for (const drawn of [0, 1]) {
    const layout = noting(objects, { "c.drawn": drawn });
    const { db, q, c } = boxes(layout);
    assert.equal(q.y, db.y + db.h + GAP + NOTE_REACH + NOTE_H);
    assert.deepEqual(c, q);
    assert.deepEqual(laid(layout, "c").reach, {
      top: NOTE_REACH + NOTE_H,
      bottom: 0,
      left: 0,
      right: 0,
    });
  }
  assert.deepEqual(noting(objects, { "c.drawn": 0 }), noting(objects, { "c.drawn": 1 }));
});

test("a note wider than its member keeps its overhang, and a note below sits past the caption", () => {
  const wide = 10 * 40 + 2 * NOTE_PAD;
  const over = (wide - SIZES.queue.w) / 2;
  const layout = noting([
    placing("q", "queue", { label: words("visited") }),
    note("c", "q", "below", "y".repeat(40)),
    placing("m", "math", { below: ref("q") }),
    placing("q2", "queue", { beside: ref("q") }),
  ]);
  const { q, m, q2 } = boxes(layout);
  const deep = RESERVE + NOTE_REACH + NOTE_H;
  assert.deepEqual(laid(layout, "c").reach, { top: 0, bottom: deep, left: over, right: over });
  assert.equal(m.y, q.y + q.h + deep + GAP);
  assert.equal(q2.x, q.x + q.w + over + GAP);
  const right = noting([placing("q", "queue"), note("c", "q", "right", "z".repeat(10))]);
  assert.deepEqual(laid(right, "c").reach, {
    top: 0,
    bottom: 0,
    left: 0,
    right: NOTE_REACH + 10 * 10 + 2 * NOTE_PAD,
  });
});

test("a region centres a note's room with its member", () => {
  const layout = noting([
    placing("q", "queue"),
    placing("q2", "queue", { beside: ref("q") }),
    note("c", "q2", "above", "w".repeat(50)),
  ]);
  const { q, q2 } = boxes(layout);
  const room = reached(laid(layout, "c").box, laid(layout, "c").reach);
  centred(spanned(q, q2, room), THEME.boards.full.stage);
});

test("a note above a member beside another keeps its room, and the row moves down as one", () => {
  const scenes = [
    [
      placing("db", "prose", { value: words("DB 0 holds mykey") }),
      placing("mem", "array", { below: ref("db") }),
      placing("logbox", "array", { beside: ref("mem") }),
      note("replay", "logbox", "above", "replay after crash"),
    ],
    [
      placing("a", "math"),
      placing("b", "queue", { below: ref("a") }),
      placing("c", "queue", { beside: ref("b") }),
      note("n", "c", "above", "x".repeat(12)),
    ],
  ];
  for (const objects of scenes) {
    const [over, lead, member, callout] = objects.map((object) => object.name);
    const layout = noting(objects, { [`${callout}.drawn`]: 0 });
    const laidBoxes = boxes(layout);
    const top = laid(layout, callout).reach.top;
    assert.ok(top > 0, `${callout} keeps no room above ${member}`);
    const above = laidBoxes[over];
    assert.ok(
      laidBoxes[member].y - top >= above.y + above.h - ROUNDED,
      JSON.stringify({ over: above, member: laidBoxes[member], top }),
    );
    assert.equal(laidBoxes[lead].y, laidBoxes[member].y);
    assert.deepEqual(layout, noting(objects, { [`${callout}.drawn`]: 1 }));
  }
});

test("a member below a row starts past the note room kept under any member of that row", () => {
  const layout = noting([
    placing("q", "queue"),
    placing("q2", "queue", { beside: ref("q") }),
    note("c", "q2", "below", "x".repeat(30)),
    placing("m", "math", { below: ref("q") }),
  ]);
  const { q, q2, m } = boxes(layout);
  assert.equal(q.y, q2.y);
  assert.ok(m.x + m.w > q2.x, "m reaches under q2");
  assert.equal(m.y, q2.y + q2.h + NOTE_REACH + NOTE_H + GAP);
});

test("a member below a short lead ignores a taller captioned member beside it", () => {
  const layout = noting([
    placing("a", "math"),
    placing("q", "queue", { beside: ref("a"), label: words("visited") }),
    placing("m", "math", { below: ref("a") }),
  ]);
  const { a } = boxes(layout);
  assert.deepEqual(boxes(layout), {
    a,
    q: { x: a.x + a.w + GAP, y: a.y, w: SIZES.queue.w, h: SIZES.queue.h },
    m: {
      x: a.x + (a.w + GAP + SIZES.queue.w - SIZES.math.w) / 2,
      y: a.y + a.h + GAP,
      w: SIZES.math.w,
      h: SIZES.math.h,
    },
  });
});

function sized(objects, sizes) {
  const scene = { board: "full", objects };
  const measure = fixedMeasure(sizes);
  return boxes(layoutScene({ scene, values: {}, live: {}, theme: THEME, measure }));
}

test("a narrow member sits on its column's middle", () => {
  const { ax, eq } = sized([placing("ax", "axes"), placing("eq", "math", { below: ref("ax") })], {
    axes: { w: 900, h: 200, texts: [24] },
    math: { w: 200, h: 60, texts: [34] },
  });
  close(eq.x + eq.w / 2, ax.x + ax.w / 2, 1);
  assert.ok(eq.x > ax.x + 1, JSON.stringify([ax, eq]));
});

test("a row beside one another is centred as a whole", () => {
  const { ax, q, eq } = sized(
    [
      placing("ax", "axes"),
      placing("q", "queue", { below: ref("ax") }),
      placing("eq", "math", { beside: ref("q") }),
    ],
    {
      axes: { w: 900, h: 200, texts: [24] },
      queue: { w: 200, h: 100, texts: [30] },
      math: { w: 240, h: 100, texts: [34] },
    },
  );
  const row = spanned(q, eq);
  close(row.x + row.w / 2, ax.x + ax.w / 2, 1);
  close(eq.x, q.x + q.w + GAP, ROUNDED);
});

test("a row whose members keep caption or note room is centred with that room", () => {
  const kept = [
    [{ label: words("x".repeat(40)) }, []],
    [{}, [note("c", "q", "right", "x".repeat(8))]],
  ];
  for (const [caption, notes] of kept) {
    const { ax, q, eq } = boxes(
      noting([
        placing("ax", "axes"),
        placing("q", "queue", { below: ref("ax"), ...caption }),
        placing("eq", "math", { beside: ref("q") }),
        ...notes,
      ]),
    );
    assert.ok(eq.x - (q.x + q.w) > GAP + 1, JSON.stringify([q, eq]));
    const whole = spanned(q, eq);
    close(whole.x + whole.w / 2, ax.x + ax.w / 2, 1);
  }
});

test("a member beside a taller one sits level with its middle", () => {
  const sizes = {
    queue: { w: 200, h: 260, texts: [30] },
    math: { w: 240, h: 60, texts: [34] },
  };
  const short = sized([placing("q", "queue"), placing("eq", "math", { beside: ref("q") })], sizes);
  close(short.eq.y + short.eq.h / 2, short.q.y + short.q.h / 2, 1);
  const tall = sized([placing("eq", "math"), placing("q", "queue", { beside: ref("eq") })], sizes);
  assert.equal(tall.q.y, tall.eq.y);
});

test("a live drawing looks first in its own region and keeps out of a reach on compare", () => {
  const q = { name: "q", kind: "queue", region: "right", settings: {} };
  const scene = { board: "compare", objects: [q] };
  const reach = { left: REACH, right: 300, top: 0, bottom: 0 };
  const measure = (object) =>
    object.kind === "queue"
      ? { w: 220, h: 80, texts: [30], reach }
      : { w: 440, h: 280, texts: [24] };
  const laid = (live) => {
    const layout = layoutScene({ scene, values: {}, live, theme: THEME, measure });
    const framed = frameLayout({
      layout,
      values: {},
      theme: THEME,
      objects: scene.objects,
      board: "compare",
      zooming: false,
    });
    return placeDrawings(framed, THEME);
  };
  const homed = laid({ panel: { kind: "math", region: "right" } });
  const [queue, panel] = ["q", "panel"].map((name) => homed.objects.find((o) => o.name === name));
  assert.equal(panel.region, "right");
  assert.deepEqual([panel.box.w, panel.box.h], [440, 280]);
  const scale = queue.box.w / 220;
  assert.ok(scale > 1, `${scale}`);
  const left = Math.min(panel.box.x, queue.box.x - reach.left * scale);
  const right = Math.max(
    panel.box.x + panel.box.w,
    queue.box.x + queue.box.w + reach.right * scale,
  );
  assert.ok(right - left + 2 * THEME.spacing[3] <= THEME.boards.compare.right.w);
  const unhomed = laid({ panel: { kind: "math" } });
  assert.equal(unhomed.objects.find((o) => o.name === "panel").region, "left");
});

test("a stage-only side board lays out on the full board's stage", () => {
  const regions = (objects) =>
    layoutScene({
      scene: { board: "side", objects },
      values: {},
      live: {},
      theme: THEME,
      measure: fixedMeasure(SIZES),
    }).regions.map((region) => [region.name, region.box]);
  const staged = [placing("eq", "math"), placing("q", "queue")];
  assert.deepEqual(regions(staged), [["stage", THEME.boards.full.stage]]);
  const split = [placing("eq", "math"), { ...placing("q", "queue"), region: "side" }];
  assert.deepEqual(regions(split), [
    ["stage", THEME.boards.side.stage],
    ["side", THEME.boards.side.side],
  ]);
});

function span(low, high) {
  return { kind: "span", low, high };
}

function stacked(objects, reach = undefined) {
  const glyphs = createGlyphCache(fixedTypeset());
  const measure = (object) => {
    if (object.kind === "math") return structuredClone(SIZES.math);
    const ctx = { theme: THEME, glyphs };
    const size = BLOCKS[object.kind].measure(object, ctx);
    return object.kind === "bars" && reach !== undefined ? { ...size, reach } : size;
  };
  const scene = { board: "side", objects };
  return boxes(layoutScene({ scene, values: {}, live: {}, theme: THEME, measure }));
}

function pairs(reach = undefined) {
  const axes = (name, below) => ({
    ...placing(name, "axes", { x: span(1, 6), y: span(0, 7) }),
    ...(below === null ? {} : { settings: { x: span(1, 6), y: span(0, 7), below: ref(below) } }),
  });
  const bars = (name, below) => placing(name, "bars", { below: ref(below) });
  const objects = [axes("a1", null), bars("b1", "a1"), axes("a2", "b1"), bars("b2", "a2")];
  return stacked(objects, reach);
}

test("a full-height narrow stack wraps into two columns", () => {
  const { a1, b1, a2, b2 } = pairs();
  const height = THEME.boards.full.stage.h - 2 * THEME.spacing[3] - 3 * GAP;
  const single = height / (2 * (7 / 5 + 10 / 16));
  assert.ok(a1.w > single + 1 && a2.w > single + 1, `${a1.w} ${a2.w} ${single}`);
  assert.equal(a2.w, a1.w);
  assert.ok(a2.x >= a1.x + a1.w + 2 * GAP - 1e-9, JSON.stringify([a1, a2]));
  assert.ok(b2.x >= b1.x + b1.w + 2 * GAP - 1e-9, JSON.stringify([b1, b2]));
  assert.equal(a2.y, a1.y);
});

test("a stack that uses the width stays one column", () => {
  const objects = [
    placing("ax", "axes", { x: span(0, 9), y: span(0, 5) }),
    placing("eq", "math", { below: ref("ax") }),
  ];
  const { ax, eq } = stacked(objects);
  close(eq.x + eq.w / 2, ax.x + ax.w / 2, 1e-9);
  close(eq.y, ax.y + ax.h + GAP, 1e-9);
});

test("below keeps its meaning inside a column", () => {
  const { a1, b1, a2, b2 } = pairs();
  assert.equal(b1.x, a1.x);
  close(b1.y, a1.y + a1.h + GAP, 1e-9);
  assert.equal(b2.x, a2.x);
  close(b2.y, a2.y + a2.h + GAP, 1e-9);
});

test("a split that overflows with reach is refused", () => {
  const { a1, b1, a2 } = pairs({ left: 0, right: 1000, top: 0, bottom: 0 });
  assert.equal(a2.x, a1.x);
  close(a2.y, b1.y + b1.h + GAP, 1e-9);
});

test("column two sits beside the member it follows", () => {
  const objects = [
    placing("ax", "axes", { x: span(-1, 3), y: span(-1, 3) }),
    placing("eq", "math"),
  ];
  const { ax, eq } = stacked(objects);
  assert.ok(Math.abs(eq.y + eq.h / 2 - (ax.y + ax.h / 2)) <= 1, JSON.stringify([ax, eq]));
  close(eq.x, ax.x + ax.w + 2 * GAP, 1e-9);
});

test("a split that keeps every below inside one column wins", () => {
  const objects = [
    placing("nl", "number_line", { x: span(0, 1) }),
    placing("ax", "axes", { x: span(0, 4), y: span(0, 4), below: ref("nl") }),
    placing("m1", "math"),
    placing("m2", "math", { below: ref("m1") }),
  ];
  const { nl, ax, m1, m2 } = stacked(objects);
  assert.equal(ax.x, nl.x);
  close(ax.y, nl.y + nl.h + GAP, 1e-9);
  assert.ok(m1.x >= ax.x + ax.w + 2 * GAP - 1e-9, JSON.stringify([ax, m1]));
  assert.equal(m2.x, m1.x);
  close(m2.y, m1.y + m1.h + GAP, 1e-9);
});

function wrapped(objects, extra = {}, math = { w: 200, h: 100, texts: [30] }) {
  const measure = (object) => {
    if (object.kind === "math") return structuredClone(math);
    if (object.kind === "flow") return { w: REACH, h: 0, texts: [], ...extra[object.name] };
    return { ...BLOCKS[object.kind].measure(object, { theme: THEME }), ...extra[object.name] };
  };
  const scene = { board: "side", objects };
  const laid = layoutScene({ scene, values: {}, live: {}, theme: THEME, measure });
  return Object.fromEntries(laid.objects.map((object) => [object.name, object]));
}

function reaching({ box, reach }) {
  if (reach === undefined) return box;
  return {
    x: box.x - reach.left,
    y: box.y - reach.top,
    w: box.w + reach.left + reach.right,
    h: box.h + reach.top + reach.bottom,
  };
}

function axesPair(name, below) {
  const settings = { x: span(1, 6), y: span(0, 7) };
  return placing(name, "axes", below === null ? settings : { ...settings, below: ref(below) });
}

test("column two starts past column one's reach and beside members", () => {
  const bars = (name, below) => placing(name, "bars", { below: ref(below) });
  const cases = [
    [
      [
        axesPair("a1", null),
        placing("m", "math", { beside: ref("a1") }),
        bars("b1", "a1"),
        axesPair("a2", "b1"),
        bars("b2", "a2"),
      ],
      {},
      ["a1", "m", "b1"],
    ],
    [
      [axesPair("a1", null), bars("b1", "a1"), axesPair("a2", "b1"), bars("b2", "a2")],
      { b1: { reach: { left: 0, right: 120, top: 0, bottom: 0 } } },
      ["a1", "b1"],
    ],
  ];
  for (const [objects, extra, first] of cases) {
    const laid = wrapped(objects, extra);
    assert.equal(laid.a2.box.y, laid.a1.box.y, JSON.stringify(laid));
    const one = first.map((name) => reaching(laid[name]));
    const two = ["a2", "b2"].map((name) => reaching(laid[name]));
    for (const a of one) {
      for (const b of two) {
        const apart = a.x + a.w <= b.x || b.y + b.h <= a.y || a.y + a.h <= b.y;
        assert.ok(apart, JSON.stringify([a, b]));
      }
    }
    const reach = Math.max(...one.map((box) => box.x + box.w));
    close(Math.min(...two.map((box) => box.x)), reach + 2 * GAP, 1e-9);
  }
});

test("align keeps its meaning inside a column", () => {
  const centre = ref("below");
  const objects = [
    axesPair("a1", null),
    placing("m1", "math", { below: ref("a1"), align: centre }),
    axesPair("a2", null),
    placing("m2", "math", { below: ref("a2"), align: centre }),
  ];
  const { a1, m1, a2, m2 } = wrapped(objects, {}, { w: 60, h: 30, texts: [30] });
  assert.equal(a2.box.y, a1.box.y, JSON.stringify([a1, a2]));
  assert.ok(a2.box.x >= a1.box.x + a1.box.w + 2 * GAP - 1e-9, JSON.stringify([a1, a2]));
  assert.ok(m1.box.w < a1.box.w, JSON.stringify([a1, m1]));
  close(m1.box.x + m1.box.w / 2, a1.box.x + a1.box.w / 2, 1e-9);
  close(m2.box.x + m2.box.w / 2, a2.box.x + a2.box.w / 2, 1e-9);
  close(m2.box.y, a2.box.y + a2.box.h + GAP, 1e-9);
});

test("an arrow into column two starts clear of column one", () => {
  const bars = (name, below) => placing(name, "bars", { below: ref(below) });
  const laid = wrapped([
    axesPair("a1", null),
    bars("b1", "a1"),
    axesPair("a2", "b1"),
    bars("b2", "a2"),
    placing("f", "flow", { into: ref("a2") }),
  ]);
  assert.equal(laid.a2.box.y, laid.a1.box.y, JSON.stringify(laid));
  const one = ["a1", "b1"].map((name) => reaching(laid[name]));
  const arrow = laid.f.box;
  const edge = Math.max(...one.map((box) => box.x + box.w));
  assert.ok(arrow.x >= edge + 2 * GAP - 1e-9, JSON.stringify([one, arrow]));
  const y = arrow.y + arrow.h / 2;
  for (const x of [arrow.x, arrow.x + arrow.w]) {
    for (const box of one) {
      const within = x > box.x && x < box.x + box.w && y > box.y && y < box.y + box.h;
      assert.ok(!within, JSON.stringify([x, y, box]));
    }
  }
});

test("an arrow out of column one ends clear of column two", () => {
  const bars = (name, below) => placing(name, "bars", { below: ref(below) });
  for (const [from, w] of [
    ["a1", REACH],
    ["a1", 160],
    ["b1", REACH],
  ]) {
    const laid = wrapped(
      [
        axesPair("a1", null),
        bars("b1", "a1"),
        axesPair("a2", "b1"),
        bars("b2", "a2"),
        placing("f", "flow", { from: ref(from) }),
      ],
      { f: { w } },
    );
    assert.equal(laid.a2.box.y, laid.a1.box.y, JSON.stringify(laid));
    const two = ["a2", "b2"].map((name) => reaching(laid[name]));
    const arrow = laid.f.box;
    const edge = Math.min(...two.map((box) => box.x));
    assert.ok(arrow.x + arrow.w + 2 * GAP <= edge + 1e-9, JSON.stringify([from, w, two, arrow]));
    const y = arrow.y + arrow.h / 2;
    for (const box of two) {
      const crosses =
        arrow.x < box.x + box.w && arrow.x + arrow.w > box.x && y > box.y && y < box.y + box.h;
      assert.ok(!crosses, JSON.stringify([from, w, arrow, box]));
    }
  }
});

function widths(objects, w) {
  const measure = (object) => ({ w: w[object.name], h: 60, texts: [34] });
  const scene = { board: "full", objects };
  const layout = layoutScene({ scene, values: {}, live: {}, theme: THEME, measure });
  const [stage] = layout.regions;
  return { ...boxes(layout), middle: stage.box.x + stage.box.w / 2 };
}

test("stacked equations share one left edge", () => {
  const run = widths(
    [
      placing("start", "math"),
      placing("step", "math", { below: ref("start") }),
      placing("result", "math", { below: ref("step") }),
    ],
    { start: 200, step: 420, result: 300 },
  );
  assert.equal(run.step.x, run.start.x);
  assert.equal(run.result.x, run.start.x);
  close(run.start.x + 420 / 2, run.middle, 0.5);

  const mixed = widths(
    [
      placing("start", "math"),
      placing("words", "prose", { below: ref("start") }),
      placing("result", "math", { below: ref("words") }),
    ],
    { start: 200, words: 500, result: 300 },
  );
  for (const name of ["start", "words", "result"]) {
    close(mixed[name].x + mixed[name].w / 2, mixed.middle, 0.5);
  }
});
