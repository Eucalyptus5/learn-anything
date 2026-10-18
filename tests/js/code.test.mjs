import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { createGlyphCache } from "../../client/motion/glyphs.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";
import { classic, mathjax } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const CODE = read("./fixtures/scenes/code.json");
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const BOUND = { kind: "bound", id: "r1", source: "lines" };

function lettered() {
  const fixed = fixedTypeset();
  return (input) =>
    input !== null && typeof input === "object" && Object.hasOwn(input, "code")
      ? fixed({ label: input.code })
      : fixed(input);
}

function mount() {
  const surface = recordingSurface();
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: lettered(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE, d3: D3 },
    blocks: BLOCKS,
  });
  return { surface, clock, runtime };
}

function scene() {
  return { scene_id: "code", version: 1, data: CODE.scene };
}

function drawing(view) {
  const { code, region } = CODE.expected;
  const props = ["drawn", "opacity", "highlight"].map((prop) => `${code}.${prop}`);
  return { kind: "code", region, settings: { of: BOUND }, props, major: true, view };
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

test("show of each host step equals playing up to it with the code panel drawn live", () => {
  const { code, region, glyphs, view } = CODE.expected;
  const shown = mount();
  const played = mount();
  for (const { runtime } of [shown, played]) {
    fired(runtime.load(scene()));
    fired(runtime.draw({ [code]: drawing(view) }));
  }
  for (let n = 1; n <= CODE.scene.steps.length; n += 1) {
    fired(played.runtime.play(n));
    const end = settle(played.clock, played.runtime);
    const report = fired(shown.runtime.show(n)).report;
    within(end.dials, report.dials, `step ${n} dials`);
    within(end, report, `step ${n}`);
    shown.clock.advance(FRAME);
    const [panel] = report.objects.filter((object) => object.name === code);
    assert.equal(panel.kind, "code");
    assert.equal(panel.region, region);
    assert.equal(panel.visible, true);
    assert.deepEqual(glyphsOf(shown.surface, code), glyphsOf(played.surface, code));
    assert.equal(glyphsOf(shown.surface, code).length, glyphs);
  }
});

test("a code drawing is dropped unless its view is printable ASCII within the caps", () => {
  const { code, view } = CODE.expected;
  const { runtime } = mount();
  fired(runtime.load(scene()));
  const { view: _, ...bare } = drawing(view);
  const broken = [
    null,
    "reference",
    { ...view, lines: [...view.lines.slice(0, 2), "caf\u00e9 = 1"] },
    { ...view, lines: ["tab\there"] },
    { ...view, lines: [] },
    { ...view, lines: Array(41).fill("x") },
    { ...view, lines: ["x".repeat(121)] },
    { ...view, lines: [7] },
    { ...view, label: "" },
    { ...view, label: "x".repeat(41) },
    { ...view, label: "r\u00e9f" },
    { ...view, first: 0 },
    { ...view, first: 1.5 },
    { ...view, first: 1000000 },
    { label: view.label, lines: view.lines },
    { ...view, extra: 1 },
  ];
  assert.equal(runtime.draw({ [code]: bare }).reason, "invalid");
  for (const each of broken) {
    const result = runtime.draw({ [code]: drawing(each) });
    assert.equal(result.outcome, "dropped", JSON.stringify(each));
    assert.equal(result.reason, "invalid");
  }
  const edges = { label: "x".repeat(40), first: 999999, lines: ["", "  x", "~"] };
  fired(runtime.draw({ [code]: drawing(edges) }));
});

test("a prepared scene holding a code object is refused by load and by transition", () => {
  const { code, view } = CODE.expected;
  const panel = { ...drawing(view), name: code, pattern: null, line: 0 };
  delete panel.view;
  const data = { ...CODE.scene, objects: [...CODE.scene.objects, panel] };
  const holding = { scene_id: "holding", version: 1, data };
  const { runtime } = mount();
  const loaded = runtime.load(holding);
  assert.equal(loaded.outcome, "dropped", JSON.stringify(loaded).slice(0, 400));
  assert.equal(loaded.reason, "invalid");
  fired(runtime.load(scene()));
  const moved = runtime.transition(holding, []);
  assert.equal(moved.outcome, "dropped", JSON.stringify(moved).slice(0, 400));
  assert.equal(moved.reason, "invalid");
});

test("a code panel numbers its lines in a muted gutter only when first is given", () => {
  const glyphs = createGlyphCache(lettered());
  const box = { x: 0, y: 0, w: 2000, h: 2000 };
  const ctx = { theme: THEME, glyphs, values: {}, box };
  const view = { label: "reference", first: 98, lines: ["a = 1", "", "  b"] };
  const object = (shown) => ({ name: "c", kind: "code", settings: { of: BOUND }, view: shown });
  const numbered = BLOCKS.code.draw(object(view), ctx).records;
  const bare = BLOCKS.code.draw(object({ ...view, first: null }), ctx).records;
  const roles = (records) =>
    records.filter(({ record }) => record.kind === "glyph").map(({ record }) => record.role);
  const muted = (n) => Array(n).fill("muted");
  const primary = (n) => Array(n).fill("primary");
  assert.deepEqual(roles(bare), [...muted(9), ...primary(4)]);
  assert.deepEqual(roles(numbered), [
    ...muted(9),
    ...muted(2),
    ...primary(3),
    ...muted(2),
    ...muted(3),
    ...primary(1),
  ]);
  const panel = numbered.filter(({ record }) => record.kind === "stroke");
  assert.equal(panel.length, 1);
  assert.equal(panel[0].record.closed, true);
});

test("a code line keeps its indentation and typesets in the monospace face", async () => {
  const MathJax = await mathjax();
  await MathJax.mathml2svgPromise('<math><mi mathvariant="monospace">R</mi></math>');
  const typeset = createTypeset(MathJax);
  const flush = typeset({ code: "n = 1" });
  const indented = typeset({ code: "    n = 1" });
  const spread = typeset({ code: "n  =  1" });
  assert.equal(flush.glyphs.length, 3);
  assert.equal(indented.glyphs.length, 3);
  const advance = flush.width / 5;
  assert.ok(Math.abs(indented.width - 9 * advance) < 1, `${indented.width} ${advance}`);
  assert.ok(Math.abs(spread.width - 7 * advance) < 1, `${spread.width} ${advance}`);
  assert.ok(Math.abs(indented.glyphs[0].x - 4 * advance) < 1);
  assert.deepEqual(typeset({ code: "caf\u00e9" }), { error: "unsupported" });
  assert.equal(typeset({ code: "" }).glyphs.length, 0);
});
