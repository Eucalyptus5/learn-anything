import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { COMPARE_SCALE_MAX, frameLayout, frameRegion } from "../../client/motion/camera.mjs";
import { easer } from "../../client/motion/ease.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { layoutScene } from "../../client/motion/layout.mjs";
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
const ZOOM = read("./fixtures/scenes/zoom.json");
const TANK = read("./fixtures/scenes/tank.json");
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

function mount(sizes) {
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    blocks: standInBlocks(fixedMeasure(sizes)),
    labels: createLabelSolver({ theme: THEME }),
  });
  const loaded = runtime.load({ scene_id: "zoom", version: 1, data: ZOOM.scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  return { clock, runtime };
}

function boxes(report) {
  return Object.fromEntries(report.objects.map((object) => [object.name, object.box]));
}

function framed(members, values, board) {
  const layout = {
    regions: Object.entries(THEME.boards[board]).map(([name, box]) => ({ name, box })),
    objects: members,
    texts: [],
  };
  const objects = members.map(({ name }) => ({ name, settings: {} }));
  return boxes(frameLayout({ layout, values, theme: THEME, objects, board }));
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

test("the camera's scale counts toward the smallest text and can fail the layout", () => {
  const legible = mount({ axes: { w: 900, h: 740, texts: [27] } }).runtime.show(1);
  assert.equal(legible.outcome, "fired", JSON.stringify(legible.report));
  const scale = boxes(legible.report).ax.h / 740;
  assert.ok(scale < 1, `${scale}`);
  close(legible.report.smallest_text, 27 * scale, ROUNDED);

  const result = mount({ axes: { w: 900, h: 740, texts: [25] } }).runtime.show(1);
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
  const box = { x: 322, y: 400, w: 200, h: 100 };
  const { a } = framed([{ name: "a", region: "left", box }], {}, "compare");
  assert.equal(COMPARE_SCALE_MAX, 1.5);
  close(a.w / box.w, COMPARE_SCALE_MAX);
  close(a.h / box.h, COMPARE_SCALE_MAX);
  close(a.x + a.w / 2, COMPARE.left.x + COMPARE.left.w / 2, CENTRED);
  close(a.y + a.h / 2, COMPARE.left.y + COMPARE.left.h / 2, CENTRED);
});

test("a compare region scales up only as far as its region allows", () => {
  const box = { x: 122, y: 300, w: 600, h: 300 };
  const { a } = framed([{ name: "a", region: "left", box }], {}, "compare");
  close(a.w / box.w, COMPARE.left.w / (600 + 2 * PAD), ROUNDED);
  close(a.h / box.h, COMPARE.left.w / (600 + 2 * PAD), ROUNDED);
});

test("a compare member not yet seen still counts toward its frame", () => {
  const members = [
    { name: "a", region: "left", box: { x: 100, y: 100, w: 400, h: 300 } },
    { name: "b", region: "left", box: { x: 300, y: 500, w: 450, h: 300 } },
  ];
  const hidden = framed(members, { "b.opacity": 0 }, "compare");
  const both = framed(members, {}, "compare");
  assert.deepEqual(hidden, both);
  close(both.a.w / 400, COMPARE.left.w / (650 + 2 * PAD), ROUNDED);
});

test("an overflowing compare region still scales down", () => {
  const box = { x: 0, y: 400, w: 900, h: 100 };
  const { a } = framed([{ name: "a", region: "right", box }], {}, "compare");
  const scale = a.w / box.w;
  assert.ok(scale < 1, `${scale}`);
  close(scale, COMPARE.right.w / (900 + 2 * PAD), ROUNDED);
  assert.ok(inside(a, COMPARE.right), JSON.stringify(a));
});

test("other boards never scale above 1", () => {
  const box = { x: 322, y: 400, w: 200, h: 100 };
  const { a } = framed([{ name: "a", region: "stage", box }], {}, "full");
  assert.deepEqual(a, box);
});
