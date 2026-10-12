import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createGlyphCache, glyphRecords } from "../../client/motion/glyphs.mjs";
import { children } from "../../client/motion/mathml.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import { fixedTypeset, manualClock, recordingSurface, standInBlocks } from "./doubles.mjs";
import { mathjax } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const SQUARES = read("./fixtures/scenes/squares.json");
const SWAPPED = read("./fixtures/scenes/squares_swapped.json");
const DOUBLING = read("./fixtures/scenes/doubling.json");

function counting(typeset) {
  const seen = [];
  const wrapped = (input) => {
    seen.push(input);
    return typeset(input);
  };
  return { wrapped, seen };
}

function mount(typeset) {
  const clock = manualClock(1000 / 30);
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock,
    typeset,
    theme: THEME,
    blocks: standInBlocks(),
  });
  return { clock, runtime };
}

function groups(tree) {
  const nodes = new Map();
  function walk(node) {
    nodes.set(`t${nodes.size}`, node);
    children(node).forEach(walk);
  }
  walk(tree);
  return nodes;
}

function trees(fixture) {
  return fixture.scene.objects.map((object) => [object.name, object.settings.value.tree]);
}

test("the engine accepts trees only", () => {
  const calls = [];
  const typeset = createTypeset({
    mathml2svg(mathml) {
      calls.push(mathml);
      throw new Error("never reached");
    },
    startup: { adaptor: {} },
  });
  for (const input of ["a^2", ["row"], null, 7, { label: 3 }, { tree: {} }, { kind: "lambda" }]) {
    assert.deepEqual(typeset(input), { error: "invalid" }, JSON.stringify(input));
  }
  assert.deepEqual(calls, []);

  const fixed = fixedTypeset();
  for (const input of ["a^2", ["row"], null]) assert.deepEqual(fixed(input), { error: "invalid" });

  const scene = structuredClone(SQUARES.scene);
  scene.objects[0].settings.value.tree = "a^2";
  const { runtime } = mount(fixedTypeset());
  const result = runtime.load({ scene_id: "squares", version: 1, data: scene });
  assert.equal(result.outcome, "dropped");
  assert.equal(result.reason, "invalid");
  assert.equal(result.report, null);
  const valid = runtime.load({ scene_id: "squares", version: 1, data: SQUARES.scene });
  assert.equal(valid.outcome, "fired");
});

test("each glyph carries the id of its innermost group", () => {
  const cache = createGlyphCache(fixedTypeset());
  for (const fixture of [SQUARES, SWAPPED]) {
    for (const [name, tree] of trees(fixture)) {
      const nodes = groups(tree);
      const placed = glyphRecords(cache.get(tree), {
        x: 0,
        y: 0,
        size: THEME.text.math,
        role: "primary",
        opacity: 1,
        reveal: 1,
      });
      for (const { record } of placed) {
        assert.ok(nodes.has(record.id), record.id);
        assert.deepEqual(children(nodes.get(record.id)), [], record.id);
      }
      assert.deepEqual(
        placed.map(({ record }) => record.id),
        fixture.expected.leaves[name],
      );
    }
  }
});

test("each distinct tree is typeset once across a load and every play", () => {
  const { wrapped, seen } = counting(fixedTypeset());
  const { clock, runtime } = mount(wrapped);
  const load = (version) => runtime.load({ scene_id: "doubling", version, data: DOUBLING.scene });
  assert.equal(load(1).outcome, "fired");
  for (const step of DOUBLING.scene.steps) {
    assert.equal(runtime.play(step.n).outcome, "fired");
    clock.advance(5000);
  }
  assert.equal(load(2).outcome, "fired");
  runtime.show(2);
  clock.advance(5000);
  const distinct = trees(DOUBLING).map(([, tree]) => JSON.stringify(tree));
  assert.equal(new Set(distinct).size, 2);
  assert.deepEqual(seen.map((input) => JSON.stringify(input)).sort(), distinct.sort());
});

test("a cache keys on canonical JSON and counts its calls", () => {
  const { wrapped, seen } = counting(fixedTypeset());
  const cache = createGlyphCache(wrapped);
  const first = cache.get({ kind: "atom", text: "a", role: "ident" });
  assert.equal(cache.get({ role: "ident", text: "a", kind: "atom" }), first);
  assert.deepEqual(cache.get("a"), { error: "invalid" });
  cache.get("a");
  cache.get({ label: "a" });
  assert.equal(cache.calls(), 3);
  assert.equal(seen.length, 3);
});

test("glyph records scale into their box and reveal a prefix in document order", () => {
  const result = {
    width: 2000,
    height: 800,
    depth: 200,
    glyphs: [
      { id: "t1", d: "M0 0H10", x: 0, y: -100 },
      { id: "t2", d: "M0 0H20", x: 500, y: 0 },
      { id: "t3", d: "M0 0H30", x: 1000, y: 100 },
    ],
  };
  const base = { x: 100, y: 50, size: 30, role: "accent", opacity: 0.5 };
  const all = glyphRecords(result, { ...base, reveal: 1 });
  assert.deepEqual(all[1], {
    id: "g:1",
    record: {
      kind: "glyph",
      id: "t2",
      d: "M0 0H20",
      x: 100 + 0.03 * 500,
      y: 50 + 0.03 * 800,
      scale: 0.03,
      role: "accent",
      opacity: 0.5,
    },
  });
  assert.deepEqual(
    glyphRecords(result, { ...base, reveal: 0.34 }).map(({ id }) => id),
    ["g:0", "g:1"],
  );
  assert.deepEqual(glyphRecords(result, { ...base, reveal: 0 }), []);
});

function across(placed) {
  const xs = placed.d.match(/-?[\d.]+/g).filter((_, i) => i % 2 === 0).map(Number);
  return [placed.x + Math.min(...xs), placed.x + Math.max(...xs)];
}

test("a leading space in a text run widens it by one space", async () => {
  const typeset = createTypeset(await mathjax());
  const run = (value) => ({ kind: "row", items: [{ kind: "text", text: value, style: "text" }] });
  const widened = typeset(run(" a")).width - typeset(run("a")).width;
  assert.ok(Math.abs(widened - 333) <= 2, String(widened));

  const gain = {
    kind: "row",
    items: [
      { kind: "text", text: "net change", style: "text" },
      { kind: "atom", text: "=", role: "op" },
      { kind: "atom", text: "9", role: "number" },
      { kind: "atom", text: "-", role: "op" },
      { kind: "atom", text: "6", role: "number" },
      { kind: "text", text: " cars per minute", style: "text" },
    ],
  };
  const ids = new Map([...groups(gain)].map(([id, node]) => [node, id]));
  const { glyphs } = typeset(gain);
  const six = glyphs.find((each) => each.id === ids.get(gain.items[4]));
  const c = glyphs.find((each) => each.id === ids.get(gain.items[5]));
  const between = across(c)[0] - across(six)[1];
  assert.ok(between >= 250, String(between));
});
