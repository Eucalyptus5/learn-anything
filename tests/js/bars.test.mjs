import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";
import { classic } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const BARS = read("./fixtures/scenes/bars.json");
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

function loaded(data = BARS.scene) {
  const mounted = mount();
  fired(mounted.runtime.load({ scene_id: "bars", version: 1, data }));
  return mounted;
}

test("show of each bars step equals playing up to it, dials, bars and labels alike", () => {
  const shown = loaded();
  const played = loaded();
  for (let n = 1; n <= BARS.scene.steps.length; n += 1) {
    fired(played.runtime.play(n));
    const end = settle(played.clock, played.runtime);
    const report = fired(shown.runtime.show(n)).report;
    within(end.dials, report.dials, `step ${n} dials`);
    within(end, report, `step ${n}`);
    const bars = report.objects.filter((object) => object.kind === "bar");
    assert.deepEqual(bars.map((bar) => bar.name), BARS.expected.parts);
    assert.deepEqual(report.positions, { axes: {}, points: {}, segments: {}, curves: {} });
  }
});

test("each bar rises from one baseline to its height on the chart's scale", () => {
  const { runtime } = loaded();
  const report = fired(runtime.show(BARS.scene.steps.length)).report;
  const chart = report.objects.find((object) => object.name === "scores").box;
  const [cat, box] = report.objects.filter((object) => object.kind === "bar").map((bar) => bar.box);
  const baseline = cat.y + cat.h;
  assert.ok(Math.abs(box.y + box.h - baseline) <= TOLERANCE);
  assert.ok(Math.abs(box.h / cat.h - 1.9) <= 0.01, `${box.h} / ${cat.h}`);
  assert.ok(cat.x >= chart.x && box.x + box.w <= chart.x + chart.w);
  assert.ok(box.y >= chart.y && baseline <= chart.y + chart.h);
  assert.deepEqual(
    report.labels.map((label) => [label.owner, label.text]),
    [["scores", "attention scores"]],
  );
});

test("bars below zero hang from a baseline at the top of their scale", () => {
  const data = structuredClone(BARS.scene);
  const scores = data.objects.find((object) => object.name === "scores");
  scores.settings.items.items[0].items[1].value = -2;
  scores.settings.items.items[1].items[1].value = -0.5;
  scores.settings.range = { kind: "span", low: -2, high: 0 };
  const { runtime } = loaded(data);
  const report = fired(runtime.show(1)).report;
  const [old, recent] = report.objects.filter((object) => object.kind === "bar");
  assert.ok(Math.abs(old.box.y - recent.box.y) <= TOLERANCE);
  assert.ok(Math.abs(old.box.h / recent.box.h - 4) <= 0.01, `${old.box.h} / ${recent.box.h}`);
});

test("bars without a range scale from zero to the furthest bar", () => {
  const data = structuredClone(BARS.scene);
  delete data.objects.find((object) => object.name === "scores").settings.range;
  const { runtime } = loaded(data);
  const report = fired(runtime.show(1)).report;
  const chart = report.objects.find((object) => object.name === "scores").box;
  const tallest = report.objects.find((object) => object.name === "scores.box").box;
  const ranged = fired(loaded().runtime.show(1)).report;
  const before = ranged.objects.find((object) => object.name === "scores.box").box;
  assert.ok(tallest.h > before.h);
  assert.ok(tallest.y >= chart.y);
});

test("names too wide for their bars are drawn at a regular stride from the first", () => {
  const data = structuredClone(BARS.scene);
  const scores = data.objects.find((object) => object.name === "scores");
  scores.settings.items.items = Array.from({ length: 32 }, (_, n) => ({
    kind: "tuple",
    items: [
      { kind: "ref", name: `token${n}`, index: null },
      { kind: "number", value: n / 16 },
    ],
  }));
  const { runtime, surface, clock } = loaded(data);
  const report = fired(runtime.show(1)).report;
  clock.advance(FRAME);
  assert.equal(report.failed, null);
  assert.equal(report.objects.filter((object) => object.kind === "bar").length, 32);
  const named = [
    ...new Set(
      [...surface.records.keys()]
        .filter((id) => id.startsWith("scores:name:"))
        .map((id) => Number(id.split(":")[2])),
    ),
  ].sort((a, b) => a - b);
  const stride = named[1] - named[0];
  assert.ok(stride > 1, `${named.length} names drawn`);
  assert.deepEqual(
    named,
    Array.from({ length: Math.ceil(32 / stride) }, (_, n) => n * stride),
  );
});

test("each bar name and scale end reaches the labels as text, around its own ink", () => {
  const read = shownTexts({ scene: BARS.scene, name: "scores", theme: THEME });
  assert.equal(read.boxes.length, 4);
  assert.ok(read.glyphs > 0);
  assert.equal(read.stray, 0);
  for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
});

test("a bar named with underscores is labelled in words, its part keeping the name", () => {
  const data = structuredClone(BARS.scene);
  const scores = data.objects.find((object) => object.name === "scores");
  scores.settings.items.items[0].items[0].name = "four_dollars";
  const asked = [];
  const typeset = fixedTypeset();
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock: manualClock(FRAME),
    typeset: (input) => {
      if (Object.hasOwn(input, "label")) asked.push(input.label);
      return typeset(input);
    },
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE, d3: D3 },
    blocks: BLOCKS,
  });
  fired(runtime.load({ scene_id: "bars", version: 1, data }));
  const report = fired(runtime.show(1)).report;
  assert.ok(asked.includes("four dollars"), JSON.stringify(asked));
  assert.ok(asked.includes("box"), JSON.stringify(asked));
  assert.ok(!asked.some((label) => label.includes("_")), JSON.stringify(asked));
  const bars = report.objects.filter((object) => object.kind === "bar");
  assert.deepEqual(
    bars.map((bar) => bar.name),
    ["scores.four_dollars", "scores.box"],
  );
});
