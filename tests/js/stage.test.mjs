import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { canvasPainter } from "../../client/motion/painter.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { regionBoxes, stageFit } from "../../client/motion/stage.mjs";
import { createSurface } from "../../client/motion/surface.mjs";
import { fixedTypeset, manualClock, recordingSurface, standInBlocks } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const LAYOUT = read("./fixtures/scenes/layout.json");
const FRAME = 1000 / 30;
const GUTTER = 64;

function canvas(width, height) {
  const transforms = [];
  const context = {
    setTransform: (...matrix) => transforms.push(matrix),
    fillRect() {},
  };
  return { width, height, transforms, getContext: () => context };
}

function placed(width, height) {
  const target = canvas(width, height);
  const surface = createSurface({ painter: canvasPainter(target, THEME), theme: THEME });
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    blocks: standInBlocks(),
  });
  assert.equal(runtime.load({ scene_id: "layout", version: 1, data: LAYOUT.scene }).outcome, "fired");
  assert.equal(runtime.show(2).outcome, "fired");
  clock.advance(FRAME);
  const { scale, x, y } = stageFit({ width, height }, THEME);
  assert.deepEqual(target.transforms.at(-2), [scale, 0, 0, scale, x, y]);
  const { objects, regions } = runtime.probe();
  return { objects, regions };
}

function overlap(a, b) {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

test("the stage letterboxes and reports the same bounds at any viewport", () => {
  const fit = stageFit({ width: 1000, height: 1000 }, THEME);
  assert.equal(fit.scale, 0.625);
  assert.equal(fit.x, 0);
  const bottom = 1000 - (fit.y + THEME.stage.height * fit.scale);
  assert.ok(fit.y > 0);
  assert.equal(fit.y, bottom);
  const wide = placed(1600, 900);
  assert.deepEqual(
    wide.objects.map((object) => object.name),
    LAYOUT.expected.order,
  );
  assert.deepEqual(placed(800, 800), wide);
});

test("each board tiles the stage inside its gutters", () => {
  const { width, height } = THEME.stage;
  for (const [board, regions] of Object.entries(THEME.boards)) {
    const boxes = regionBoxes(board, THEME);
    assert.deepEqual(
      boxes.map((region) => region.name),
      Object.keys(regions),
    );
    for (const { name, box } of boxes) {
      assert.ok(box.x >= GUTTER && box.x + box.w <= width - GUTTER, `${board}.${name}`);
      assert.ok(box.y >= GUTTER && box.y + box.h <= height - GUTTER, `${board}.${name}`);
    }
    for (const [i, a] of boxes.entries()) {
      for (const b of boxes.slice(i + 1)) {
        assert.ok(!overlap(a.box, b.box), `${board}: ${a.name} and ${b.name}`);
      }
    }
  }

  const strayed = structuredClone(LAYOUT.scene);
  strayed.regions = ["stage", "side"];
  strayed.objects.find((object) => object.name === "eq").region = "side";
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock: manualClock(FRAME),
    typeset: fixedTypeset(),
    theme: THEME,
    blocks: standInBlocks(),
  });
  const result = runtime.load({ scene_id: "layout", version: 1, data: strayed });
  assert.equal(result.outcome, "dropped");
  assert.equal(result.reason, "invalid");
  assert.equal(result.report, null);
});
