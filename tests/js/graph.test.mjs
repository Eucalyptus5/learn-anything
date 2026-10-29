import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { createGlyphCache } from "../../client/motion/glyphs.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import { manualClock, recordingSurface } from "./doubles.mjs";
import { classic, mathjax } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const VISIT = read("./fixtures/scenes/visit.json");
const DAGRE = classic("dagre.min.js", "dagre");
const TYPESET = createTypeset(await mathjax());
const FRAME = 1000 / 30;
const SETTLE = 6000;
const TOLERANCE = THEME.geometry.restore_tolerance;

const ref = (name) => ({ index: null, kind: "ref", name });
const text = (words) => ({ kind: "text", text: words, line: 1, column: 1 });

function grouped(left, right, pairs, names = null) {
  const settings = {
    left: { kind: "list", items: left.map(ref) },
    right: { kind: "list", items: right.map(ref) },
    edges: { kind: "list", items: pairs.map((pair) => ({ kind: "tuple", items: pair.map(ref) })) },
  };
  if (names !== null) settings.names = { kind: "tuple", items: names.map(text) };
  return settings;
}

function drawnAlone(settings) {
  const object = { name: "g", kind: "graph", settings };
  const kit = { theme: THEME, glyphs: createGlyphCache(TYPESET), libs: { dagre: DAGRE } };
  const { w, h } = BLOCKS.graph.measure(object, kit);
  const ctx = {
    ...kit,
    box: { x: 0, y: 0, w, h },
    values: { "g.visited": 0 },
    traces: { "g.visited": [[]] },
  };
  const drawn = BLOCKS.graph.draw(object, ctx);
  const records = new Map((drawn.records ?? []).map(({ id, record }) => [id, record]));
  return { w, h, drawn, records };
}

function rings(drawn) {
  return new Map(
    drawn.parts.map(({ name, box }) => [
      name.slice("g.".length),
      { at: [box.x + box.w / 2, box.y + box.h / 2], r: box.w / 2 },
    ]),
  );
}

function apart([px, py], [ax, ay], [bx, by]) {
  const [dx, dy] = [bx - ax, by - ay];
  const t = Math.min(Math.max(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0), 1);
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

function everyPair(left, right) {
  return left.flatMap((a) => right.map((b) => [a, b]));
}

const SIX = ["a1", "a2", "a3", "a4", "a5", "a6"];
const FIVE = ["b1", "b2", "b3", "b4", "b5"];
const DOMAIN = ["one", "two", "three"];
const CODOMAIN = ["red", "blue"];
const MAP = [
  ["one", "red"],
  ["two", "blue"],
  ["three", "blue"],
];

test("two groups stand as two columns in their listed order, the shorter centred on the longer", () => {
  const { drawn } = drawnAlone(grouped(DOMAIN, CODOMAIN, MAP));
  const at = rings(drawn);
  const xs = (group) => group.map((name) => at.get(name).at[0]);
  const ys = (group) => group.map((name) => at.get(name).at[1]);
  for (const group of [DOMAIN, CODOMAIN]) {
    for (const x of xs(group)) assert.ok(Math.abs(x - xs(group)[0]) <= 1e-9, `${group} x ${x}`);
    ys(group)
      .slice(1)
      .forEach((y, n) => assert.ok(y > ys(group)[n], `${group} order ${ys(group)}`));
  }
  assert.ok(xs(CODOMAIN)[0] > xs(DOMAIN)[0]);
  const middle = (values) => (Math.min(...values) + Math.max(...values)) / 2;
  assert.ok(Math.abs(middle(ys(DOMAIN)) - middle(ys(CODOMAIN))) <= 1e-9);
  const r = at.get("one").r;
  for (const ring of at.values()) assert.ok(Math.abs(ring.r - r) <= 1e-9);
});

test("an arrow runs from its left node's ring to its right node's ring, its head's tip on the far ring", () => {
  const { drawn, records } = drawnAlone(grouped(DOMAIN, CODOMAIN, MAP));
  const at = rings(drawn);
  MAP.forEach(([a, b], n) => {
    const shaft = records.get(`g:edge:${n}`);
    const head = records.get(`g:edge:${n}:head`);
    assert.equal(shaft.kind, "stroke");
    assert.equal(shaft.points.length, 2);
    assert.equal(head.kind, "fill");
    assert.equal(head.points.length, 3);
    const [from, to] = [at.get(a), at.get(b)];
    const start = Math.hypot(shaft.points[0][0] - from.at[0], shaft.points[0][1] - from.at[1]);
    assert.ok(Math.abs(start - from.r) <= 1e-6, `edge ${n} starts ${start} from ${a}`);
    const tip = Math.hypot(head.points[0][0] - to.at[0], head.points[0][1] - to.at[1]);
    assert.ok(Math.abs(tip - to.r) <= 1e-6, `edge ${n} tip ${tip} from ${b}`);
    const base = shaft.points[1];
    const reach = Math.hypot(base[0] - head.points[0][0], base[1] - head.points[0][1]);
    assert.ok(Math.abs(reach - THEME.spacing[1]) <= 1e-6, `edge ${n} head ${reach}`);
  });
});

test("no arrow comes within spacing[0] of a node it does not end on, the steepest included", () => {
  for (const [left, right] of [
    [SIX, FIVE],
    [["solo"], SIX],
    [SIX, ["solo"]],
  ]) {
    const pairs = everyPair(left, right);
    const { drawn, records } = drawnAlone(grouped(left, right, pairs));
    const at = rings(drawn);
    pairs.forEach(([a, b], n) => {
      const { points } = records.get(`g:edge:${n}`);
      for (const [name, ring] of at) {
        if (name === a || name === b) continue;
        const clear = apart(ring.at, ...points) - ring.r;
        assert.ok(clear >= THEME.spacing[0] - 1e-9, `${a}-${b} is ${clear} from ${name}`);
      }
    });
  }
});

test("group names are muted titles centred above their outlined columns, reported as marks", () => {
  const { drawn, records } = drawnAlone(grouped(DOMAIN, CODOMAIN, MAP, ["inputs", "colours"]));
  const at = rings(drawn);
  const { numerals } = drawn.positions.marks.g;
  assert.equal(numerals.length, DOMAIN.length + CODOMAIN.length + 2);
  const heads = numerals.slice(-2);
  [DOMAIN, CODOMAIN].forEach((group, k) => {
    const outline = records.get(`g:group:${k}`);
    assert.equal(outline.kind, "stroke");
    assert.equal(outline.closed, true);
    assert.equal(outline.role, "muted");
    const top = Math.min(...outline.points.map(([, y]) => y));
    const [lo, hi] = [0, 1].map((side) =>
      (side === 0 ? Math.min : Math.max)(...outline.points.map(([x]) => x)),
    );
    for (const name of group) {
      const { at: centre, r } = at.get(name);
      assert.ok(
        centre[0] - r >= lo - 1e-9 && centre[0] + r <= hi + 1e-9,
        `${name} leaves its column`,
      );
      assert.ok(centre[1] - r >= top, `${name} rises past its outline`);
    }
    const head = heads[k];
    assert.ok(
      head.y + head.h + THEME.spacing[2] <= top + 1e-9,
      `group ${k} name sits on its outline`,
    );
    const middle = head.x + head.w / 2;
    assert.ok(Math.abs(middle - at.get(group[0]).at[0]) <= 1e-6, `group ${k} name is off centre`);
    const glyphs = [...records].filter(([id]) => id.startsWith(`g:head:${k}:`));
    assert.ok(glyphs.length > 0);
    for (const [id, record] of glyphs) assert.equal(record.role, "muted", id);
  });
});

test("four rows of six-letter names, titled and captioned, fit the full board's stage at body size", () => {
  const settings = grouped(
    ["apple", "cherry", "lime", "banana"],
    ["red", "green", "yellow"],
    [
      ["apple", "red"],
      ["cherry", "red"],
      ["lime", "green"],
      ["banana", "yellow"],
    ],
    ["fruit", "colour"],
  );
  settings.label = text("colour of each fruit");
  const { w, h } = drawnAlone(settings);
  const area = THEME.boards.full.stage;
  const inset = THEME.spacing[1];
  assert.ok(h + 2 * inset <= area.h, `height ${h} overfills ${area.h}`);
  assert.ok(w + 2 * inset <= area.w, `width ${w} overfills ${area.w}`);
});

test("a graph of two groups whose edge runs from right to left is not drawn", () => {
  const { drawn } = drawnAlone(grouped(DOMAIN, CODOMAIN, [["red", "one"]]));
  assert.deepEqual(drawn, { error: "g could not be drawn" });
});

function groupedVisit() {
  const scene = structuredClone(VISIT.scene);
  const graph = scene.objects.find((object) => object.name === "g");
  graph.settings = grouped(
    ["home", "shop"],
    ["park", "school", "gym"],
    [
      ["home", "park"],
      ["shop", "park"],
      ["shop", "school"],
      ["home", "gym"],
    ],
    ["people", "places"],
  );
  return scene;
}

function mount(scene) {
  const clock = manualClock(FRAME);
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE },
  });
  const loaded = runtime.load({ scene_id: "groups", version: 1, data: scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded).slice(0, 400));
  assert.equal(loaded.report.failed, null, loaded.report.failed);
  clock.advance(FRAME);
  return { clock, surface, runtime };
}

function settled({ clock, runtime }, fired) {
  assert.equal(fired.outcome, "fired", JSON.stringify(fired).slice(0, 400));
  let report = runtime.probe();
  for (let frames = 0; !report.settled; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    clock.advance(FRAME);
    report = runtime.probe();
  }
  return report;
}

function within(actual, expected, path) {
  if (typeof expected === "number") {
    assert.equal(typeof actual, "number", path);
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

test("on two groups, show of each step restores what playing up to it leaves", () => {
  const steps = VISIT.scene.steps.length;
  for (let n = 1; n <= steps; n += 1) {
    const mounted = mount(groupedVisit());
    let played = null;
    for (let step = 1; step <= n; step += 1) {
      played = settled(mounted, mounted.runtime.play(step));
    }
    const fresh = mount(groupedVisit());
    const shown = fresh.runtime.show(n);
    assert.equal(shown.outcome, "fired", JSON.stringify(shown).slice(0, 400));
    fresh.clock.advance(FRAME);
    const restored = fresh.runtime.probe();
    within(restored.dials, played.dials, `step ${n} dials`);
    within(restored.positions, played.positions, `step ${n} positions`);
    within(restored.objects, played.objects, `step ${n} objects`);
  }
});

test("visit lights a node of either group and no other", () => {
  const mounted = mount(groupedVisit());
  const shown = mounted.runtime.show(VISIT.scene.steps.length);
  assert.equal(shown.outcome, "fired");
  mounted.clock.advance(FRAME);
  const lit = new Set(VISIT.expected.trace.at(-1));
  for (const node of ["home", "shop", "park", "school", "gym"]) {
    const { opacity } = mounted.surface.records.get(`g:visit:${node}`);
    assert.equal(opacity > 0, lit.has(node), `${node} at ${opacity}`);
  }
});
