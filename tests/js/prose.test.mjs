import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { createGlyphCache } from "../../client/motion/glyphs.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";
import { classic } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const PROSE = read("./fixtures/scenes/prose.json");
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;

function mount() {
  const surface = recordingSurface();
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE, d3: D3 },
    blocks: BLOCKS,
  });
  return { surface, clock, runtime };
}

function scene() {
  return { scene_id: "prose", version: 1, data: PROSE.scene };
}

function fired(result) {
  assert.equal(result.outcome, "fired", JSON.stringify(result).slice(0, 400));
  return result;
}

function settle(clock, runtime) {
  let report = runtime.probe();
  for (let frames = 0; !report.settled; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    clock.advance(FRAME);
    report = runtime.probe();
  }
  return report;
}

function within(actual, expected, path) {
  if (typeof expected === "number" && typeof actual === "number") {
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

function glyphsOf(surface, owner) {
  return [...surface.records.keys()].filter((id) => id.startsWith(`${owner}:g:`));
}

test("show of each prose step equals playing up to it", () => {
  const { prose, glyphs } = PROSE.expected;
  const shown = mount();
  const played = mount();
  fired(shown.runtime.load(scene()));
  fired(played.runtime.load(scene()));
  for (let n = 1; n <= PROSE.scene.steps.length; n += 1) {
    fired(played.runtime.play(n));
    const end = settle(played.clock, played.runtime);
    const report = fired(shown.runtime.show(n)).report;
    within(end.dials, report.dials, `step ${n} dials`);
    within(end, report, `step ${n}`);
    shown.clock.advance(FRAME);
    const [line] = report.objects.filter((object) => object.name === prose);
    assert.equal(line.kind, "prose");
    assert.equal(line.visible, n >= 2);
    assert.ok(line.box.w > 0 && line.box.h > 0);
    assert.deepEqual(glyphsOf(shown.surface, prose), glyphsOf(played.surface, prose));
    assert.equal(glyphsOf(shown.surface, prose).length, n >= 2 ? glyphs : 0);
  }
});

test("a prose slot shows the dial at the endpoint, never a passing value", () => {
  const typeset = fixedTypeset();
  const asked = [];
  const glyphs = createGlyphCache((input) => {
    asked.push(input.label);
    return typeset(input);
  });
  const value = { kind: "live_text", parts: ["step size ", { name: "lr", owner: null }] };
  const object = { name: "stride", kind: "prose", settings: { value } };
  const box = { x: 10, y: 20, w: 300, h: 30 };
  const ctx = { theme: THEME, glyphs, values: { lr: 0.42 }, box };
  const passing = BLOCKS.prose.draw(object, { ...ctx, ends: { lr: 0.5 } });
  const settled = BLOCKS.prose.draw(object, ctx);
  assert.deepEqual(asked, ["step size 0.5", "step size 0.42"]);
  assert.equal(passing.records.length, "stepsize0.5".length);
  assert.equal(settled.records.length, "stepsize0.42".length);
  const missing = BLOCKS.prose.measure(object, { ...ctx, values: {} });
  assert.equal(asked.at(-1), "step size ?");
  assert.ok(missing.w > 0);
});
