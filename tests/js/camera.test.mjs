import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import {
  frameLayout,
  frameRegion,
  SCALE_MAX,
  STEP_SCALE_MAX,
} from "../../client/motion/camera.mjs";
import { easer } from "../../client/motion/ease.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { layoutScene, placeDrawings, reached } from "../../client/motion/layout.mjs";
import { swell, swellReach } from "../../client/motion/motions.mjs";
import { radius } from "../../client/motion/primitives.mjs";
import { createRuntime, moved } from "../../client/motion/runtime.mjs";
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
const ZOOM = read("./fixtures/scenes/zoom.json");
const TANK = read("./fixtures/scenes/tank.json");
const QUEUES = read("./fixtures/scenes/compare_queue.json");
const TYPESET = createTypeset(await mathjax());
const FRAME = 1000 / 30;
const PAD = THEME.spacing[3];
const ROUNDED = 1e-3;
const CENTRED = 2e-3;
const STAGE = THEME.boards.full.stage;
const BOARD = THEME.boards.side;
const COMPARE = THEME.boards.compare;
const SIZES = {
  axes: { w: (BOARD.stage.w - 2 * PAD) / 2, h: (BOARD.stage.h - 2 * PAD) / 2, texts: [24] },
  graph: { w: (BOARD.side.w - 2 * PAD) / 2, h: (BOARD.side.h - 2 * PAD) / 2, texts: [24] },
};

function mount(sizes, scene = ZOOM.scene, blocks = standInBlocks(fixedMeasure(sizes))) {
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    blocks,
    labels: createLabelSolver({ theme: THEME }),
  });
  const loaded = runtime.load({ scene_id: "zoom", version: 1, data: scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  return { clock, runtime };
}

function boxes(report) {
  return Object.fromEntries(report.objects.map((object) => [object.name, object.box]));
}

function framing(members, values, board, zooming = false) {
  const layout = {
    regions: Object.entries(THEME.boards[board]).map(([name, box]) => ({ name, box })),
    objects: members,
    texts: [],
  };
  const objects = members.map(({ name }) => ({ name, settings: {} }));
  return frameLayout({ layout, values, theme: THEME, objects, board, zooming });
}

function framed(members, values, board) {
  return boxes(framing(members, values, board));
}

function inside(box, region) {
  return (
    box.x >= region.x &&
    box.y >= region.y &&
    box.x + box.w <= region.x + region.w &&
    box.y + box.h <= region.y + region.h
  );
}

function close(actual, expected, tolerance = 1e-9) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} is not ${expected}`);
}

test("the camera frames every active object inside the region", () => {
  const { runtime } = mount(SIZES);
  for (const n of [0, 1, 2, 3]) {
    const report = runtime.show(n).report;
    const visible = report.objects.filter((object) => object.visible);
    if (n === 1) assert.deepEqual(visible.map((object) => object.name), ZOOM.expected.visible);
    for (const object of visible) {
      const off = `${n} ${object.name} ${JSON.stringify(object.box)}`;
      assert.ok(inside(object.box, BOARD[object.region]), off);
    }
  }

  const lone = { x: 200, y: 200, w: 100, h: 50 };
  const still = frameRegion({ region: STAGE, active: [lone], zooms: [], theme: THEME });
  assert.deepEqual(still, { scale: 1, x: 0, y: 0 });
  const wide = { x: STAGE.x, y: 300, w: STAGE.w, h: 100 };
  const shrunk = frameRegion({ region: STAGE, active: [wide], zooms: [], theme: THEME });
  close(shrunk.scale, STAGE.w / (STAGE.w + 2 * PAD));

  const huge = { w: BOARD.stage.w, h: BOARD.stage.h, texts: [30] };
  const crowded = mount({ axes: huge }).runtime.show(1).report;
  const natural = layoutScene({
    scene: ZOOM.scene,
    values: ZOOM.scene.snapshots[1],
    live: {},
    theme: THEME,
    measure: fixedMeasure({ axes: huge }),
  }).objects.find((object) => object.name === "ax").box;
  const { ax, f } = boxes(crowded);
  assert.ok(ax.h < natural.h && ax.w < natural.w, JSON.stringify([ax, natural]));
  close(ax.w / ax.h, natural.w / natural.h, ROUNDED);
  close(ax.h + 2 * PAD * (ax.h / natural.h), BOARD.stage.h, ROUNDED);
  assert.ok(inside(ax, BOARD.stage), JSON.stringify(ax));
  assert.deepEqual(f, ax);
});

test("the camera is computed per endpoint and interpolated", () => {
  const { clock, runtime } = mount(SIZES);
  const shown = boxes(runtime.show(2).report);
  const before = shown.g;
  assert.equal(runtime.play(3).outcome, "fired");
  const frames = [];
  for (let n = 0; n < 60; n += 1) {
    clock.advance(FRAME);
    frames.push(runtime.probe());
  }
  const last = frames.at(-1);
  assert.equal(last.settled, true);
  const after = boxes(last).g;
  assert.deepEqual(after, boxes(mount(SIZES).runtime.show(3).report).g);

  const at = frames.findIndex((report) => report.progress >= 0.5);
  const middle = frames[at];
  assert.equal(middle.settled, false);
  const [[zoom]] = ZOOM.scene.steps[2].stages;
  const t = easer(THEME)(zoom.ease, ((at + 1) * FRAME) / (zoom.duration_s * 1000));
  const now = boxes(middle).g;
  for (const key of ["x", "y", "w", "h"]) {
    assert.notEqual(before[key], after[key]);
    close(now[key], before[key] + (after[key] - before[key]) * t, ROUNDED);
  }

  close(after.x, BOARD.side.x + PAD, ROUNDED);
  close(after.y, BOARD.side.y + PAD, ROUNDED);
  close(after.w, BOARD.side.w - 2 * PAD, ROUNDED);
  close(after.h, BOARD.side.h - 2 * PAD, ROUNDED);
  assert.deepEqual(boxes(last).ax, shown.ax);
  const label = last.labels.find((each) => each.owner === "g");
  close(label.box.x + label.box.w / 2, after.x + after.w / 2, CENTRED);
  close(label.box.y, after.y, ROUNDED);
});

test("text keeps pace with a zoom", () => {
  const stand = standInBlocks(fixedMeasure(SIZES));
  const drawn = [];
  const graph = {
    ...stand.graph,
    draw(object, ctx) {
      drawn.push({ zoom: ctx.zoom, box: ctx.box });
      return stand.graph.draw(object, ctx);
    },
  };
  const { clock, runtime } = mount(SIZES, ZOOM.scene, { ...stand, graph });
  runtime.show(2);
  assert.equal(runtime.play(3).outcome, "fired");
  let report = null;
  for (let n = 0; n < 120 && report?.settled !== true; n += 1) {
    clock.advance(FRAME);
    report = runtime.probe();
  }
  assert.equal(report.settled, true);
  for (const { zoom, box } of drawn) close(zoom, Math.max(1, box.w / SIZES.graph.w), 1e-6);
  assert.ok(new Set(drawn.map(({ box }) => box.w)).size > 2, JSON.stringify(drawn));
});

test("the camera's scale counts toward the smallest text and can fail the layout", () => {
  const legible = mount({ axes: { w: 900, h: 740, texts: [27] } }).runtime.show(1);
  assert.equal(legible.outcome, "fired", JSON.stringify(legible.report));
  const scale = boxes(legible.report).ax.h / 740;
  assert.ok(scale < 1, `${scale}`);
  close(legible.report.smallest_text, 27 * scale, ROUNDED);

  const runtime = createRuntime({
    surface: recordingSurface(),
    clock: manualClock(FRAME),
    typeset: fixedTypeset(),
    theme: THEME,
    blocks: standInBlocks(fixedMeasure({ axes: { w: 900, h: 740, texts: [25] } })),
    labels: createLabelSolver({ theme: THEME }),
  });
  const result = runtime.load({ scene_id: "zoom", version: 1, data: ZOOM.scene });
  assert.equal(result.outcome, "failed");
  assert.equal(result.reason, "layout");
  assert.equal(
    result.report.failed,
    `layout: region stage holds 2 objects, smallest text ${(25 * scale).toFixed(1)}`,
  );
  assert.ok(25 * scale < THEME.stage.min_text);
});

test("an overflowing region is scaled about its content's centre", () => {
  const region = { x: 64, y: 64, w: 1472, h: 772 };
  const box = { x: 90, y: 350, w: 1420, h: 100 };
  const frame = frameRegion({ region, active: [box], zooms: [], theme: THEME });
  close(frame.scale, 1472 / 1500);
  close(box.x * frame.scale + frame.x + (box.w * frame.scale) / 2, 800);
});

test("a zoom fills the region with its block and what attaches to it", () => {
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock: manualClock(FRAME),
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
  });
  assert.equal(runtime.load({ scene_id: "tank", version: 1, data: TANK.scene }).outcome, "fired");
  const { report } = runtime.show(2);
  const region = THEME.boards.side.side;
  const placed = boxes(report);
  for (const name of TANK.expected.group) {
    const box = placed[name];
    const off = `${name} ${JSON.stringify(box)}`;
    assert.ok(box.x >= region.x - 1e-6 && box.y >= region.y - 1e-6, off);
    assert.ok(box.x + box.w <= region.x + region.w + 1e-6, off);
    assert.ok(box.y + box.h <= region.y + region.h + 1e-6, off);
  }
});

test("a small compare region is scaled up to the ceiling about its centre", () => {
  const box = { x: 372, y: 425, w: 100, h: 50 };
  const { a } = framed([{ name: "a", region: "left", box }], {}, "compare");
  assert.equal(SCALE_MAX, 3);
  close(a.w / box.w, SCALE_MAX);
  close(a.h / box.h, SCALE_MAX);
  close(a.x + a.w / 2, COMPARE.left.x + COMPARE.left.w / 2, CENTRED);
  close(a.y + a.h / 2, COMPARE.left.y + COMPARE.left.h / 2, CENTRED);
});

test("a compare region scales up only as far as its region allows", () => {
  const box = { x: 122, y: 300, w: 600, h: 300 };
  const { a } = framed([{ name: "a", region: "left", box }], {}, "compare");
  close(a.w / box.w, COMPARE.left.w / (600 + 2 * PAD), ROUNDED);
  close(a.h / box.h, COMPARE.left.w / (600 + 2 * PAD), ROUNDED);
});

test("a member not yet seen is left out of its region's frame", () => {
  const members = [
    { name: "a", region: "left", box: { x: 100, y: 100, w: 400, h: 300 } },
    { name: "b", region: "left", box: { x: 300, y: 500, w: 450, h: 300 } },
  ];
  const { a } = framed(members, { "b.opacity": 0 }, "compare");
  close(a.w / 400, Math.min((STEP_SCALE_MAX * 716) / 730, 716 / 480));
  close(a.x + a.w / 2, 422, CENTRED);
  close(a.y + a.h / 2, 450, CENTRED);
  const both = framed(members, {}, "compare");
  assert.deepEqual(framed(members, { "a.opacity": 0, "b.opacity": 0 }, "compare"), both);
  close(both.a.w / 400, 716 / 730);
});

test("the layout names what is seen and gives each region its view", () => {
  const members = [
    { name: "a", region: "left", box: { x: 100, y: 100, w: 400, h: 300 } },
    { name: "b", region: "left", box: { x: 300, y: 500, w: 450, h: 300 } },
  ];
  for (const values of [{ "b.opacity": 0 }, { "b.drawn": 0 }]) {
    assert.deepEqual(framing(members, values, "compare").shown, ["a"], JSON.stringify(values));
  }
  const both = framing(members, {}, "compare");
  assert.deepEqual(both.shown, ["a", "b"]);
  assert.equal(both.whole, true);
  assert.deepEqual(both.views, { left: COMPARE.left, right: COMPARE.right });
});

test("an overflowing compare region still scales down", () => {
  const box = { x: 0, y: 400, w: 900, h: 100 };
  const { a } = framed([{ name: "a", region: "right", box }], {}, "compare");
  const scale = a.w / box.w;
  assert.ok(scale < 1, `${scale}`);
  close(scale, COMPARE.right.w / (900 + 2 * PAD), ROUNDED);
  assert.ok(inside(a, COMPARE.right), JSON.stringify(a));
});

test("a small full-board region is scaled up to the ceiling about its centre", () => {
  const box = { x: 700, y: 400, w: 200, h: 100 };
  const { a } = framed([{ name: "a", region: "stage", box }], {}, "full");
  close(a.w / box.w, SCALE_MAX);
  close(a.h / box.h, SCALE_MAX);
  close(a.x + a.w / 2, STAGE.x + STAGE.w / 2, CENTRED);
  close(a.y + a.h / 2, STAGE.y + STAGE.h / 2, CENTRED);
});

test("a compare member's reach is framed inside its region", () => {
  const box = { x: 200, y: 400, w: 500, h: 100 };
  const reach = { left: 64, right: 120, top: 0, bottom: 0 };
  const { a } = framed([{ name: "a", region: "left", box, reach }], {}, "compare");
  const scale = a.w / box.w;
  close(scale, COMPARE.left.w / (500 + 64 + 120 + 2 * PAD), ROUNDED);
  const reached = {
    x: a.x - reach.left * scale,
    y: a.y,
    w: a.w + (reach.left + reach.right) * scale,
    h: a.h,
  };
  assert.ok(inside(reached, COMPARE.left), JSON.stringify(reached));
});

test("a full-board member's reach is framed inside its region", () => {
  const box = { x: 322, y: 400, w: 1200, h: 100 };
  const reach = { left: 64, right: 64, top: 0, bottom: 0 };
  const { a } = framed([{ name: "a", region: "stage", box, reach }], {}, "full");
  const scale = a.w / box.w;
  close(scale, STAGE.w / (1200 + 128 + 2 * PAD), ROUNDED);
  const reached = { x: a.x - 64 * scale, y: a.y, w: a.w + 128 * scale, h: a.h };
  assert.ok(inside(reached, STAGE), JSON.stringify(reached));
});

test("every board frames what is drawn, up to its own ceiling", () => {
  const box = { x: 300, y: 300, w: 200, h: 100 };
  const alone = framing([{ name: "a", region: "stage", box }], {}, "side");
  assert.equal(alone.scales.stage, SCALE_MAX);
  assert.deepEqual(
    alone.regions.map((region) => region.box),
    [BOARD.stage, BOARD.side],
  );
  const { a } = boxes(alone);
  close(a.w, 200 * SCALE_MAX);
  assert.ok(inside(a, BOARD.stage), JSON.stringify(a));

  const members = [
    { name: "a", region: "stage", box },
    { name: "b", region: "stage", box: { x: 300, y: 500, w: 200, h: 100 } },
  ];
  const part = framing(members, { "b.opacity": 0, "b.drawn": 0 }, "side");
  close(part.scales.stage, Math.min(SCALE_MAX, (STEP_SCALE_MAX * BOARD.stage.h) / (300 + 2 * PAD)));
  const first = boxes(part).a;
  close(first.x + first.w / 2, 552, CENTRED);
  close(first.y + first.h / 2, 450, CENTRED);
  assert.deepEqual(
    part.regions.map((region) => region.box),
    [BOARD.stage, BOARD.side],
  );
  const both = framing(members, {}, "side");
  close(both.scales.stage, BOARD.stage.h / (300 + 2 * PAD));
});

test("a part alone is enlarged by the limit and no more", () => {
  const layout = {
    regions: [{ name: "stage", box: STAGE }],
    objects: [
      { name: "a", region: "stage", box: { x: 100, y: 100, w: 150, h: 100 } },
      { name: "b", region: "stage", box: { x: 100, y: 400, w: 1300, h: 400 } },
    ],
    texts: [{ region: "stage", count: 2, size: 30 }],
  };
  const objects = layout.objects.map(({ name }) => ({ name, settings: {} }));
  const part = frameLayout({
    layout,
    values: { "b.drawn": 0 },
    theme: THEME,
    objects,
    board: "full",
    zooming: false,
  });
  close(part.scales.stage, (STEP_SCALE_MAX * 772) / 780);
  const { a, b } = boxes(part);
  close(a.x + a.w / 2, 800, CENTRED);
  close(a.y + a.h / 2, 450, CENTRED);
  assert.equal(part.whole, false);
  close(part.smallest_text, (30 * 772) / 780);
  close(part.views.stage.w, 1472 * STEP_SCALE_MAX);
  assert.ok(inside(b, part.views.stage), JSON.stringify([b, part.views.stage]));
});

test("a part never frames smaller than the finished picture", () => {
  const members = [
    {
      name: "a",
      region: "stage",
      box: { x: 100, y: 100, w: 1300, h: 300 },
      caption: { over: 60, below: 0 },
    },
    { name: "b", region: "stage", box: { x: 100, y: 450, w: 200, h: 100 } },
  ];
  const part = framing(members, { "b.drawn": 0 }, "full");
  close(part.scales.stage, 1472 / 1380);
  const { a } = boxes(part);
  close(a.x + a.w / 2, 800, CENTRED);
});

test("a member drawn on another's box leaves the frame as it was", () => {
  const box = { x: 300, y: 300, w: 400, h: 300 };
  const members = [
    { name: "a", region: "stage", box },
    { name: "p", region: "stage", box },
  ];
  const drawn = framing(members, { "p.drawn": 0 }, "full");
  const all = framing(members, {}, "full");
  assert.equal(drawn.whole, true);
  assert.deepEqual(boxes(drawn), boxes(all));
  assert.deepEqual(drawn.regions, all.regions);
  assert.deepEqual(drawn.views, all.views);
});

function rowed(stage, side, zooming = false) {
  const members = [
    { name: "a", region: "stage", box: { x: 100, y: 100, w: 200, h: 100 }, ...stage },
    { name: "b", region: "side", box: { x: 1100, y: 100, w: 100, h: 50 }, ...side },
  ];
  return framing(members, {}, "side", zooming);
}

test("a side board frames both regions as one row at one scale", () => {
  const row = rowed({}, {});
  assert.deepEqual(row.scales, { stage: SCALE_MAX, side: SCALE_MAX });
  const [stage, side] = row.regions.map((region) => region.box);
  assert.deepEqual(stage, { x: 64, y: 64, w: 886, h: 772 });
  assert.deepEqual(side, { x: 950, y: 64, w: 586, h: 772 });
  const { a, b } = boxes(row);
  close(a.x, 310, ROUNDED);
  close(a.x + a.w, 910, ROUNDED);
  close(b.x, 990, ROUNDED);
  close(b.x + b.w, 1290, ROUNDED);
  close((a.x + b.x + b.w) / 2, 800, ROUNDED);
  close(a.y + a.h / 2, BOARD.stage.y + BOARD.stage.h / 2, ROUNDED);
  close(b.y + b.h / 2, BOARD.stage.y + BOARD.stage.h / 2, ROUNDED);
});

test("the row frames a member's caption", () => {
  const box = { x: 100, y: 100, w: 200, h: 250 };
  const row = rowed({ box, caption: { over: 0, below: 50 } }, {});
  close(row.scales.stage, 692 / 300);
  close(row.scales.side, 692 / 300);
  const { a } = boxes(row);
  close(a.y + a.h + 50 * row.scales.stage, BOARD.stage.y + BOARD.stage.h - PAD, ROUNDED);
});

test("a row that would scale below 1 keeps each region's own scale", () => {
  const row = rowed(
    { box: { x: 100, y: 100, w: 900, h: 700 } },
    { box: { x: 1100, y: 100, w: 400, h: 100 } },
  );
  close(row.scales.stage, 772 / 780);
  close(row.scales.side, 456 / 480);
  const { a, b } = boxes(row);
  const [stage, side] = row.regions.map((region) => region.box);
  close(stage.x + stage.w, side.x);
  close(b.x - (a.x + a.w), 2 * PAD, ROUNDED);
  close((a.x + b.x + b.w) / 2, 800, ROUNDED);
  assert.ok(inside(a, stage) && inside(b, side), JSON.stringify([a, b, stage, side]));
});

test("a shrunk row keeps every member's captioned box inside its own half", () => {
  const row = rowed(
    { box: { x: 180, y: 100, w: 900, h: 600 }, caption: { over: 80, below: 40 } },
    { box: { x: 1100, y: 100, w: 400, h: 100 }, caption: { over: 20, below: 30 } },
  );
  assert.ok(row.scales.stage < 1, JSON.stringify(row.scales));
  const halves = Object.fromEntries(row.regions.map(({ name, box }) => [name, box]));
  for (const object of row.objects) {
    const scale = row.scales[object.region];
    const { over, below } = object.caption;
    const box = {
      x: object.box.x - over * scale,
      y: object.box.y,
      w: object.box.w + 2 * over * scale,
      h: object.box.h + below * scale,
    };
    const half = halves[object.region];
    assert.ok(past(box, half) <= ROUNDED, JSON.stringify([object.name, box, half]));
  }
});

const MIDDLE = BOARD.stage.x + (BOARD.side.x + BOARD.side.w - BOARD.stage.x) / 2;

function gaps(row, stage, side) {
  const framed = boxes(row);
  const left = Math.min(...side.map((name) => framed[name].x));
  return { framed, between: stage.map((name) => left - (framed[name].x + framed[name].w)) };
}

test("a rowed side board centres its groups and leaves no empty middle", () => {
  const below = { over: 0, below: 36 };
  const members = [
    { name: "a", region: "stage", box: { x: 80, y: 200, w: 180, h: 130 }, caption: below },
    { name: "m", region: "stage", box: { x: 108, y: 400, w: 124, h: 86 }, caption: below },
    { name: "eq", region: "side", box: { x: 1140, y: 430, w: 336, h: 42 } },
  ];
  const row = framing(members, {}, "side");
  const { framed, between } = gaps(row, ["a"], ["eq"]);
  close(between[0], 2 * PAD, ROUNDED);
  const { a, m, eq } = framed;
  close(m.x + m.w / 2, a.x + a.w / 2, ROUNDED);
  close((a.x + eq.x + eq.w) / 2, MIDDLE, 1);
});

test("a rowed region with an aligned member keeps its arrangement", () => {
  const members = [
    { name: "a", region: "stage", box: { x: 80, y: 100, w: 120, h: 120 } },
    { name: "line", region: "stage", box: { x: 80, y: 260, w: 700, h: 50 } },
    { name: "eq", region: "side", box: { x: 1140, y: 200, w: 300, h: 40 } },
  ];
  const layout = {
    regions: Object.entries(BOARD).map(([name, box]) => ({ name, box })),
    objects: members,
    texts: [],
  };
  const objects = [
    { name: "a", region: "stage", settings: { align: { kind: "ref", name: "left" } } },
    { name: "line", region: "stage", settings: {} },
    { name: "eq", region: "side", settings: {} },
  ];
  const row = frameLayout({ layout, values: {}, theme: THEME, objects, board: "side" });
  const { a, line } = boxes(row);
  close(a.x, line.x, ROUNDED);
});

function union(boxes) {
  const left = Math.min(...boxes.map((box) => box.x));
  const top = Math.min(...boxes.map((box) => box.y));
  const right = Math.max(...boxes.map((box) => box.x + box.w));
  const bottom = Math.max(...boxes.map((box) => box.y + box.h));
  return { x: left, y: top, w: right - left, h: bottom - top };
}

const WHOLE = union([BOARD.stage, BOARD.side]);

function boarded(members, settings = {}, values = {}) {
  const layout = {
    regions: Object.entries(BOARD).map(([name, box]) => ({ name, box })),
    objects: members,
    texts: [],
  };
  const objects = members.map(({ name, region }) => ({
    name,
    region,
    settings: settings[name] ?? {},
  }));
  return frameLayout({ layout, values, theme: THEME, objects, board: "side" });
}

const DOCKING = [
  { name: "n1", region: "stage", box: { x: 100, y: 100, w: 150, h: 100 } },
  { name: "n2", region: "stage", box: { x: 100, y: 240, w: 150, h: 100 } },
  { name: "wide", region: "stage", box: { x: 100, y: 380, w: 600, h: 120 } },
  { name: "s", region: "side", box: { x: 1100, y: 100, w: 200, h: 80 } },
];

test("a side group docks beside the stage's narrower bands", () => {
  const docked = boarded(DOCKING);
  const { n1, n2, wide, s } = boxes(docked);
  assert.ok(s.x >= wide.x && s.x + s.w <= wide.x + wide.w, JSON.stringify([wide, s]));
  const run = union([n1, n2]);
  const both = union([run, s]);
  close(both.x + both.w / 2, wide.x + wide.w / 2, 1);
  close(s.y + s.h / 2, run.y + run.h / 2, 1);
  assert.equal(docked.scales.stage, docked.scales.side);
  const [stage, side] = docked.regions.map((region) => region.box);
  assert.deepEqual(stage, WHOLE);
  assert.ok(inside(s, side), JSON.stringify([s, side]));
});

test("a docked board frames the stage group to fill the board, centred", () => {
  const docked = boarded(DOCKING);
  const content = union(DOCKING.filter(({ region }) => region === "stage").map(({ box }) => box));
  const scale = Math.min(
    SCALE_MAX,
    WHOLE.w / (content.w + 2 * PAD),
    WHOLE.h / (content.h + 2 * PAD),
  );
  close(docked.scales.stage, scale, 1e-6);
  const { n1, n2, wide } = boxes(docked);
  const framed = union([n1, n2, wide]);
  close(framed.x + framed.w / 2, WHOLE.x + WHOLE.w / 2, 1);
  close(framed.y + framed.h / 2, WHOLE.y + WHOLE.h / 2, 1);
});

test("a shift on a docked board moves the side region with its group", () => {
  const docked = boarded(DOCKING);
  const before = docked.regions.find((region) => region.name === "side").box;
  const shifted = moved(docked, { x: 120, y: 60 });
  const region = Object.fromEntries(shifted.regions.map(({ name, box }) => [name, box]));
  assert.deepEqual(region.stage, WHOLE);
  assert.deepEqual(region.side, { ...before, x: before.x + 120, y: before.y + 60 });
  const side = shifted.objects.filter((object) => object.region === "side");
  assert.ok(side.length > 0);
  for (const { name, box } of side) assert.ok(inside(box, region.side), `${name}`);
});

function shiftedRegions(layout, shift) {
  const shifted = moved(layout, shift);
  const region = Object.fromEntries(shifted.regions.map(({ name, box }) => [name, box]));
  for (const { name, box, region: own } of shifted.objects) {
    assert.ok(inside(box, region[own]), JSON.stringify([name, box, region[own]]));
  }
  return region;
}

test("a shift on a side board moves its cut across", () => {
  const row = rowed({}, {});
  const [stage, side] = row.regions.map((region) => region.box);
  const region = shiftedRegions(row, { x: 40, y: 30 });
  assert.deepEqual(region.stage, { ...stage, w: stage.w + 40 });
  assert.deepEqual(region.side, { ...side, x: side.x + 40, w: side.w - 40 });
});

test("a shift on a stacked board moves its cut down", () => {
  const members = [
    { name: "a", region: "stage", box: { x: 200, y: 200, w: 300, h: 150 } },
    { name: "b", region: "strip", box: { x: 200, y: 700, w: 400, h: 60 } },
  ];
  const strip = framing(members, {}, "strip");
  const [stage, lower] = strip.regions.map((region) => region.box);
  const region = shiftedRegions(strip, { x: 100, y: 30 });
  assert.deepEqual(region.stage, { ...stage, h: stage.h + 30 });
  assert.deepEqual(region.strip, { ...lower, y: lower.y + 30, h: lower.h - 30 });
});

test("a shift leaves each view on its moved region", () => {
  const layout = {
    objects: [],
    regions: Object.entries(BOARD).map(([name, box]) => ({ name, box })),
    views: { stage: BOARD.stage, side: BOARD.side },
  };
  const { views } = moved(layout, { x: 10, y: 0 });
  assert.deepEqual(views.stage, { x: 64, y: 64, w: 986, h: 772 });
  assert.deepEqual(views.side, { x: 1090, y: 64, w: 446, h: 772 });
});

test("a side group no band has room for stays in the row", () => {
  const row = boarded([DOCKING[2], DOCKING[3]]);
  const { wide, s } = boxes(row);
  const [stage, side] = row.regions.map((region) => region.box);
  assert.equal(stage.x + stage.w, side.x);
  assert.ok(inside(wide, stage) && inside(s, side), JSON.stringify([wide, s, stage, side]));
  close(s.x - (wide.x + wide.w), 2 * PAD, ROUNDED);
  close((wide.x + s.x + s.w) / 2, MIDDLE, ROUNDED);
  close(row.scales.stage, (WHOLE.w - 4 * PAD) / 800);
  assert.equal(row.scales.side, row.scales.stage);
});

test("a stage member with align keeps the board in the row", () => {
  const align = { align: { kind: "ref", name: "left" } };
  const row = boarded(DOCKING, { n1: align });
  const { n1, n2, wide, s } = boxes(row);
  close(n1.x, wide.x, ROUNDED);
  close(n2.x, wide.x, ROUNDED);
  const [stage, side] = row.regions.map((region) => region.box);
  assert.equal(stage.x + stage.w, side.x);
  close(s.x - (wide.x + wide.w), 2 * PAD, ROUNDED);
});

const LINED = [
  { name: "a", region: "stage", box: { x: 100, y: 100, w: 200, h: 100 } },
  { name: "b", region: "side", box: { x: 1100, y: 100, w: 100, h: 50 } },
];

test("one half of a row drawn stands alone on the whole board", () => {
  const part = framing(LINED, { "b.drawn": 0 }, "side");
  const { a } = boxes(part);
  close(a.w, 600);
  close(a.x + a.w / 2, 800);
  close(a.y + a.h / 2, 450);
  assert.deepEqual(
    part.regions.map((region) => region.box),
    [WHOLE, WHOLE],
  );
  assert.equal(part.whole, false);
  assert.deepEqual(framing(LINED, {}, "side"), rowed({}, {}));
});

test("a row of what is drawn keeps the row's shape under the limit", () => {
  const members = [
    ...LINED,
    { name: "b2", region: "side", box: { x: 1100, y: 200, w: 400, h: 500 } },
  ];
  const part = framing(members, { "b2.drawn": 0 }, "side");
  const limit = Math.min(SCALE_MAX, (STEP_SCALE_MAX * 692) / 600);
  close(part.scales.stage, limit);
  close(part.scales.side, limit);
  const { a, b } = boxes(part);
  close(b.x - (a.x + a.w), 2 * PAD, ROUNDED);
  close((a.x + b.x + b.w) / 2, 800, ROUNDED);
  const all = framing(members, {}, "side");
  close(all.scales.stage, 692 / 600);
  close(all.scales.side, 692 / 600);
});

test("a docked board frames what is drawn and keeps its arrangement", () => {
  const finished = boarded(DOCKING);
  const placed = boxes(finished);
  const part = boarded(DOCKING, {}, { "wide.drawn": 0 });
  const { n1, n2, s } = boxes(part);
  const drawn = union([n1, n2, s]);
  close(drawn.x + drawn.w / 2, 800, 1);
  close(drawn.y + drawn.h / 2, 450, 1);
  close((n1.x - s.x) / s.w, (placed.n1.x - placed.s.x) / placed.s.w);
  close((n2.y - s.y) / s.h, (placed.n2.y - placed.s.y) / placed.s.h);
  const scale = part.scales.stage;
  assert.equal(part.scales.side, scale);
  const most = Math.min(SCALE_MAX, STEP_SCALE_MAX * finished.scales.stage);
  assert.ok(scale >= finished.scales.stage && scale <= most, JSON.stringify([scale, most]));
  const [stage, side] = part.regions.map((region) => region.box);
  assert.deepEqual(stage, WHOLE);
  assert.ok(inside(s, side), JSON.stringify([s, side]));

  const bare = boarded(DOCKING, {}, { "wide.drawn": 0, "s.drawn": 0 });
  assert.deepEqual(
    bare.regions.map((region) => region.box),
    [WHOLE, WHOLE],
  );
  const hidden = boarded(DOCKING, {}, { "s.drawn": 0 });
  assert.deepEqual(boxes(hidden), placed);
  assert.deepEqual(hidden.regions, finished.regions);
  assert.deepEqual(hidden.views, finished.views);
});

test("a scene that moves a zoom dial frames each region alone", () => {
  const { runtime } = mount(SIZES);
  for (const n of [0, 1, 2, 3]) {
    const { regions } = runtime.show(n).report;
    assert.deepEqual(
      regions.map((region) => region.box),
      [BOARD.stage, BOARD.side],
      `${n}`,
    );
  }
  const alone = rowed({}, {}, true);
  assert.deepEqual(
    alone.regions.map((region) => region.box),
    [BOARD.stage, BOARD.side],
  );
  assert.equal(alone.scales.stage, SCALE_MAX);
  close(alone.scales.side, 456 / 180);
});

function written(board, homes, steps) {
  const dial = (name, value) => ({ name, owner: name.split(".")[0], value, low: 0, high: 1 });
  const write = (names) => ({
    verb: "write",
    family: "enter",
    ease: "enter",
    fit: "theme",
    flourish: false,
    duration_s: 0.9,
    steps: 1,
    targets: names,
    moves: names.map((name) => ({ dial: `${name}.drawn`, to: 1 })),
  });
  const names = Object.keys(homes);
  return {
    board,
    regions: Object.keys(THEME.boards[board]),
    objects: names.map((name) => ({
      name,
      kind: "math",
      region: homes[name],
      props: [`${name}.drawn`, `${name}.opacity`],
      settings: { value: { kind: "tex", tree: { kind: "row", items: [] } } },
    })),
    dials: names.flatMap((name) => [dial(`${name}.drawn`, 0), dial(`${name}.opacity`, 1)]),
    steps: steps.map((stages, n) => ({ n: n + 1, stages: stages.map((names) => [write(names)]) })),
  };
}

const MATH = { math: { w: 200, h: 100, texts: [30] } };
const PAIR = written("full", { a: "stage", b: "stage" }, [[["a"]], [["b"]]]);

function stepped(runtime, clock, n) {
  const answer = runtime.play(n);
  assert.equal(answer.outcome, "fired", JSON.stringify(answer));
  const probes = [answer.report];
  for (let waited = 0; !probes.at(-1).settled; waited += FRAME) {
    assert.ok(waited < 20000, `step ${n} never settled`);
    clock.advance(FRAME);
    probes.push(runtime.probe());
  }
  return probes;
}

test("a live addition never moves the frame the prepared scene set", () => {
  const scene = written("side", { a: "stage", b: "side" }, [[["a"]], [["b"]]]);
  const { runtime } = mount(MATH, scene);
  const before = runtime.show(2).report;
  const { a, b } = boxes(before);
  close(a.w, 600, ROUNDED);
  close(b.w, 600, ROUNDED);
  const drawn = runtime.draw({ extra: { kind: "queue", region: "stage" } });
  assert.equal(drawn.outcome, "fired", JSON.stringify(drawn));
  const after = boxes(drawn.report);
  assert.deepEqual([after.a, after.b], [a, b]);
  const regions = (report) => report.regions.map((region) => region.box);
  assert.deepEqual(regions(drawn.report), regions(before));
  const extra = drawn.report.objects.find((object) => object.name === "extra");
  assert.equal(extra.region, "stage");
  assert.deepEqual([extra.box.w, extra.box.h], [240, 120]);
});

test("the first part stands centred and large, and a seek gives the same frame", () => {
  const { runtime } = mount(MATH, PAIR);
  const first = runtime.show(1).report;
  const finished = boxes(runtime.show(2).report).a.w / 200;
  const { a } = boxes(first);
  close(a.w, 200 * Math.min(SCALE_MAX, STEP_SCALE_MAX * finished), ROUNDED);
  close(a.x + a.w / 2, 800, CENTRED);
  close(a.y + a.h / 2, 450, CENTRED);
  const frame = ({ objects, labels, regions }) => ({ objects, labels, regions });
  assert.deepEqual(frame(runtime.show(1).report), frame(first));
  const fresh = mount(MATH, PAIR);
  const settled = stepped(fresh.runtime, fresh.clock, 1).at(-1);
  assert.deepEqual(frame(settled), frame(first));
});

test("the view glides out with the part that arrives", () => {
  const { clock, runtime } = mount(MATH, PAIR);
  const end = boxes(runtime.show(2).report);
  const start = boxes(runtime.show(1).report);
  const probes = stepped(runtime, clock, 2);
  const sides = ({ x, y, w, h }) => [x, y, x + w, y + h];
  let between = 0;
  for (const probe of probes) {
    const t = probe.dials["b.drawn"];
    const now = boxes(probe);
    for (const name of ["a", "b"]) {
      const [from, to, at] = [start[name], end[name], now[name]].map(sides);
      for (const n of [0, 1, 2, 3]) close(at[n], from[n] + (to[n] - from[n]) * t, 0.5);
    }
    const regions = Object.fromEntries(probe.regions.map(({ name, box }) => [name, box]));
    for (const object of probe.objects.filter(({ visible }) => visible)) {
      const off = `${object.name} ${JSON.stringify([object.box, regions[object.region]])} at ${t}`;
      assert.ok(inside(object.box, regions[object.region]), off);
    }
    if (t > 0 && t < 1) {
      between += 1;
      assert.ok(regions.stage.w > STAGE.w, JSON.stringify(regions.stage));
    }
  }
  assert.ok(between > 0);
  assert.deepEqual(probes.at(-1).regions[0].box, STAGE);
});

test("the view is out by the time the first arriving part is drawn", () => {
  const scene = written("full", { a: "stage", b: "stage", c: "stage" }, [[["a"]], [["b"], ["c"]]]);
  const { clock, runtime } = mount(MATH, scene);
  const end = boxes(runtime.show(2).report).a;
  runtime.show(1);
  const drawn = stepped(runtime, clock, 2).find((probe) => probe.dials["b.drawn"] === 1);
  assert.ok(drawn.dials["c.drawn"] < 1, JSON.stringify(drawn.dials));
  const { a } = boxes(drawn);
  for (const side of ["x", "y", "w", "h"]) close(a[side], end[side], 0.5);
});

test("text keeps pace with the view", () => {
  const stand = standInBlocks(fixedMeasure(MATH));
  const drawn = [];
  const math = {
    ...stand.math,
    draw(object, ctx) {
      if (object.name === "a") drawn.push({ zoom: ctx.zoom, box: ctx.box });
      return stand.math.draw(object, ctx);
    },
  };
  const { clock, runtime } = mount(MATH, PAIR, { ...stand, math });
  runtime.show(1);
  drawn.length = 0;
  stepped(runtime, clock, 2);
  for (const { zoom, box } of drawn) close(zoom, box.w / 200, 1e-6);
  const widths = new Set(drawn.map(({ box }) => box.w));
  assert.ok(widths.size > 2, JSON.stringify([...widths]));
});

test("on a side board the first part stands alone and its text keeps pace with the view", () => {
  const sizes = { math: { w: 400, h: 200, texts: [30] } };
  const scene = written("side", { a: "stage", b: "side" }, [[["a"]], [["b"]]]);
  const stand = standInBlocks(fixedMeasure(sizes));
  const drawn = [];
  const math = {
    ...stand.math,
    draw(object, ctx) {
      if (object.name === "a") drawn.push({ zoom: ctx.zoom, box: ctx.box });
      return stand.math.draw(object, ctx);
    },
  };
  const { clock, runtime } = mount(sizes, scene, { ...stand, math });
  const { a } = boxes(runtime.show(1).report);
  close(a.w, 400 * Math.min(SCALE_MAX, (STEP_SCALE_MAX * 1312) / 800), ROUNDED);
  close(a.x + a.w / 2, 800, CENTRED);
  close(a.y + a.h / 2, 450, CENTRED);
  drawn.length = 0;
  const probes = stepped(runtime, clock, 2);
  for (const { zoom, box } of drawn) close(zoom, Math.max(1, box.w / 400), 1e-6);
  const widths = new Set(drawn.map(({ box }) => box.w));
  assert.ok(widths.size > 2, JSON.stringify([...widths]));
  for (const probe of probes) {
    const regions = Object.fromEntries(probe.regions.map(({ name, box }) => [name, box]));
    for (const object of probe.objects.filter(({ visible }) => visible)) {
      const off = `${object.name} ${JSON.stringify([object.box, regions[object.region]])}`;
      assert.ok(inside(object.box, regions[object.region]), `${off} at ${probe.progress}`);
    }
  }
});

function played(scene) {
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock,
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { d3: classic("d3.min.js", "d3"), dagre: classic("dagre.min.js", "dagre") },
  });
  const loaded = runtime.load({ scene_id: "queues", version: 1, data: scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  const probes = [];
  for (let n = 1; n <= scene.steps.length; n += 1) {
    const answer = runtime.play(n);
    assert.equal(answer.outcome, "fired", JSON.stringify(answer));
    probes.push(answer.report);
    for (let waited = 0; !probes.at(-1).settled; waited += FRAME) {
      assert.ok(waited < 20000, `step ${n} never settled`);
      clock.advance(FRAME);
      probes.push(runtime.probe());
    }
  }
  return probes;
}


function past(box, region) {
  return Math.max(
    region.x - box.x,
    region.y - box.y,
    box.x + box.w - (region.x + region.w),
    box.y + box.h - (region.y + region.h),
  );
}

test("a compare queue keeps every item inside its region through each step", () => {
  const probes = played(QUEUES.scene);
  const tolerance = THEME.geometry.tolerance;
  for (const n of [1, 2, 3]) {
    const own = probes.filter((probe) => probe.step === n);
    assert.ok(own.some((probe) => probe.progress === 0), `step ${n} has no progress 0`);
    assert.ok(own.some((probe) => probe.settled), `step ${n} has no end`);
  }
  const outside = probes.flatMap((probe) => {
    const reported = Object.fromEntries(probe.regions.map(({ name, box }) => [name, box]));
    const held = probe.settled ? COMPARE : reported;
    return probe.objects
      .filter((object) => object.visible && object.kind !== "label")
      .map((object) => [object.name, past(object.box, held[object.region])])
      .filter(([, over]) => over > tolerance)
      .map(([name, over]) => `${name} ${over} at ${probe.step} ${probe.progress}`);
  });
  assert.deepEqual(outside, []);
});

test("a pulsed compare math is framed with room for its swell", () => {
  const { runtime } = mount(
    { math: { w: 620, h: 40, texts: [34] }, queue: { w: 90, h: 90, texts: [30] } },
    QUEUES.scene,
  );
  const report = runtime.show(3).report;
  assert.equal(report.failed, null, report.failed);
  const box = report.objects.find((object) => object.name === QUEUES.expected.pulsed).box;
  const peak = swell(0.5);
  const swollen = {
    x: box.x - (box.w * (peak - 1)) / 2,
    y: box.y - (box.h * (peak - 1)) / 2,
    w: box.w * peak,
    h: box.h * peak,
  };
  assert.ok(past(swollen, COMPARE.right) <= THEME.geometry.tolerance, JSON.stringify(swollen));
});

const CONTOUR = read("./fixtures/scenes/contour_plot.json");
const MIDDLE_OFF = 0.05;

function inkOf(records) {
  const points = [...records.values()].flatMap((record) => {
    if (record.opacity <= 0) return [];
    if (record.kind === "stroke") return record.progress > 0 ? record.points : [];
    if (record.kind === "fill") return record.points;
    if (record.kind === "dot") {
      const r = radius(record.size, THEME);
      return [record.at.map((v) => v - r), record.at.map((v) => v + r)];
    }
    if (record.kind !== "glyph") return [];
    const numbers = record.d.match(/-?\d*\.?\d+(?:e-?\d+)?/g).map(Number);
    const outline = [];
    for (let n = 0; n + 1 < numbers.length; n += 2) {
      const [x, y] = [numbers[n], numbers[n + 1]];
      outline.push([record.x + record.scale * x, record.y + record.scale * y]);
    }
    return outline;
  });
  return union(points.map(([x, y]) => ({ x, y, w: 0, h: 0 })));
}

function offMiddle(records, regions) {
  const ink = inkOf(records);
  const frame = union(regions.map((region) => region.box));
  const dx = frame.x + frame.w / 2 - (ink.x + ink.w / 2);
  const dy = frame.y + frame.h / 2 - (ink.y + ink.h / 2);
  return Math.max(Math.abs(dx) / THEME.stage.width, Math.abs(dy) / THEME.stage.height);
}

test("a scene whose drawn ink sits off the middle is moved until it is centred", () => {
  const surface = recordingSurface();
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { d3: classic("d3.min.js", "d3"), dagre: classic("dagre.min.js", "dagre") },
  });
  const loaded = runtime.load({ scene_id: "contour", version: 1, data: CONTOUR.scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  const first = boxes(runtime.show(1).report);
  const report = runtime.show(CONTOUR.scene.steps.length).report;
  clock.advance(FRAME);
  const away = offMiddle(surface.records, report.regions);
  assert.ok(away <= MIDDLE_OFF, `${away}`);
  assert.deepEqual(boxes(report).ax, first.ax);
});

test("a scene near the middle keeps the frame the camera gives it", () => {
  const sizes = { math: { w: 300, h: 80, texts: [30] }, queue: { w: 200, h: 160, texts: [30] } };
  const tail = MIDDLE_OFF * THEME.stage.width;
  const inked = Object.fromEntries(
    Object.entries(standInBlocks(fixedMeasure(sizes))).map(([kind, block]) => [
      kind,
      {
        ...block,
        draw: (object, { box }) => {
          const right = box.x + box.w + (object.name === "eq" ? tail : 0);
          return {
            records: [
              {
                id: `${object.name}:ink`,
                record: {
                  kind: "fill",
                  points: [
                    [box.x, box.y],
                    [right, box.y],
                    [right, box.y + box.h],
                    [box.x, box.y + box.h],
                  ],
                  role: "accent",
                  opacity: 1,
                },
              },
            ],
            positions: {},
            labels: [],
            dials: {},
          };
        },
      },
    ]),
  );
  const placed = (name, kind, settings = {}) => ({
    name,
    kind,
    region: "stage",
    props: [`${name}.drawn`, `${name}.opacity`],
    settings: { value: { kind: "tex", tree: { kind: "row", items: [] } }, ...settings },
  });
  const dial = (name, value) => ({ name, owner: name.split(".")[0], value, low: 0, high: 1 });
  const objects = [
    placed("eq", "math"),
    placed("q", "queue", { below: { kind: "ref", name: "eq", index: null } }),
  ];
  const scene = {
    board: "full",
    regions: ["stage"],
    objects,
    dials: ["eq", "q"].flatMap((name) => [dial(`${name}.drawn`, 1), dial(`${name}.opacity`, 1)]),
    steps: [],
  };
  const surface = recordingSurface();
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    blocks: inked,
    labels: createLabelSolver({ theme: THEME }),
  });
  assert.equal(runtime.load({ scene_id: "near", version: 1, data: scene }).outcome, "fired");
  const report = runtime.show(0).report;
  clock.advance(FRAME);
  assert.ok(surface.records.size > 0);
  close(offMiddle(surface.records, report.regions), MIDDLE_OFF / 2, ROUNDED);
  const layout = layoutScene({
    scene,
    values: {},
    live: {},
    theme: THEME,
    measure: fixedMeasure(sizes),
    extent: () => null,
  });
  const framed = frameLayout({
    layout,
    values: {},
    theme: THEME,
    objects,
    board: "full",
    zooming: false,
  });
  const given = boxes(placeDrawings(framed, THEME));
  const laid = boxes(report);
  assert.deepEqual(Object.keys(laid), Object.keys(given));
  for (const [name, box] of Object.entries(given)) {
    for (const side of ["x", "y", "w", "h"]) close(laid[name][side], box[side], ROUNDED);
  }
});

const GAUGE = read("./fixtures/scenes/gauge.json");

// The gauge's ink sits low because its caption hangs under a box the camera fits to the stage; the
// swelling math's ink runs far right of a box the camera fits with room for its swell.
function hanging() {
  const tail = 900;
  const blocks = standInBlocks(fixedMeasure({ math: { w: 600, h: 300, texts: [30] } }));
  const inked = {
    ...blocks,
    math: {
      ...blocks.math,
      draw: (object, { box }) => {
        const right = box.x + box.w + tail;
        const points = [
          [box.x, box.y],
          [right, box.y],
          [right, box.y + box.h],
          [box.x, box.y + box.h],
        ];
        const record = { kind: "fill", points, role: "accent", opacity: 1 };
        return { records: [{ id: "eq:ink", record }], positions: {}, labels: [], dials: {} };
      },
    },
  };
  const dial = (name, value) => ({ name, owner: "eq", value, low: 0, high: 1 });
  const plan = (verb, family, moves, flourish) => ({
    verb,
    family,
    targets: ["eq"],
    moves,
    flourish,
    fit: "theme",
    duration_s: 0.6,
    ease: "standard",
    steps: 1,
    line: 2,
  });
  const scene = {
    board: "full",
    regions: ["stage"],
    objects: [
      {
        name: "eq",
        kind: "math",
        region: "stage",
        props: ["eq.drawn", "eq.opacity"],
        settings: { value: { kind: "tex", tree: { kind: "row", items: [] } } },
      },
    ],
    dials: [dial("eq.drawn", 0), dial("eq.opacity", 1)],
    steps: [
      { n: 1, stages: [[plan("write", "enter", [{ dial: "eq.drawn", to: 1 }], false)]] },
      { n: 2, stages: [[plan("pulse", "emphasis", [], true)]] },
    ],
  };
  return { scene, blocks: inked, typeset: fixedTypeset(), lead: "eq" };
}

test("a part frame takes no centring shift", () => {
  const scene = written("full", { eq: "stage", b: "stage" }, [[["eq"]], [["b"]]]);
  const { runtime } = mount({}, scene, hanging().blocks);
  const first = boxes(runtime.show(1).report).eq;
  close(first.x + first.w / 2, 800, CENTRED);
  const { eq } = boxes(runtime.show(2).report);
  assert.ok(eq.x < (1600 - eq.w) / 2, JSON.stringify(eq));
});

test("a centring shift never moves a laid box off the board", () => {
  const gauge = { scene: GAUGE.scene, blocks: undefined, typeset: TYPESET, lead: "clock" };
  for (const { scene, blocks, typeset, lead } of [gauge, hanging()]) {
    const flourished = new Set(
      scene.steps
        .flatMap((step) => step.stages.flat())
        .filter((plan) => plan.flourish)
        .flatMap((plan) => plan.targets),
    );
    const clock = manualClock(FRAME);
    const runtime = createRuntime({
      surface: recordingSurface(),
      clock,
      typeset,
      theme: THEME,
      blocks,
      labels: createLabelSolver({ theme: THEME }),
      libs: {},
    });
    const loaded = runtime.load({ scene_id: lead, version: 1, data: scene });
    assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
    const fired = runtime.play(1);
    assert.equal(fired.outcome, "fired", JSON.stringify(fired));
    clock.advance(FRAME * 8);
    const moving = runtime.probe();
    assert.ok(moving.progress > 0 && moving.progress < 1, `${moving.progress}`);
    const ends = scene.steps.map(({ n }) => runtime.show(n).report);
    for (const report of [moving, ...ends]) {
      const regions = Object.fromEntries(report.regions.map(({ name, box }) => [name, box]));
      for (const { name, kind, region, box } of report.objects) {
        if (kind === "label") continue;
        const held = reached(box, flourished.has(name) ? swellReach(box) : undefined);
        const over = past(held, regions[region]);
        assert.ok(over <= THEME.geometry.tolerance, `${name} ${over} at ${report.step}`);
      }
    }
    const frames = ends.map((report) => boxes(report)[lead]);
    for (const frame of frames) assert.deepEqual(frame, frames[0]);
  }
});
