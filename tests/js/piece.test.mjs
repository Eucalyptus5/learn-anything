import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { sample } from "../../client/motion/table.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";
import { classic } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const FRAME = 50;
const CODE = "(d) => { throw new Error('the runtime ran the piece'); }";
const SLACK = 1e-3;

function stroke(a) {
  return { kind: "stroke", role: "primary", points: [[0, 0], [4, a]] };
}

const TABLE = { dials: ["a"], grid: [[0, 1, 2]], frames: [[stroke(0)], [stroke(1)], [stroke(2)]] };

function prop(name, value) {
  return { name: `wave.${name}`, value, low: 0, high: 1, by: null, live: false, owner: "wave" };
}

function number(value) {
  return { kind: "number", value };
}

function wave(table) {
  return {
    format: "motion/1",
    board: "full",
    regions: ["stage"],
    keep: [],
    dials: [
      { name: "a", value: 0.5, low: 0, high: 2, by: null, live: true, owner: null },
      prop("drawn", 0),
      prop("opacity", 1),
      prop("highlight", 0),
    ],
    objects: [
      {
        name: "wave",
        kind: "custom",
        region: "stage",
        settings: {
          reads: { kind: "list", items: [{ kind: "ref", name: "a", index: null }] },
          size: { kind: "tuple", items: [number(4), number(2)] },
          code: { kind: "text", text: CODE, line: 2, column: 1 },
        },
        props: ["wave.drawn", "wave.opacity", "wave.highlight"],
        major: true,
        pattern: null,
        line: 2,
      },
    ],
    steps: [
      {
        n: 1,
        stages: [
          [
            {
              verb: "draw",
              family: "enter",
              targets: ["wave"],
              moves: [{ dial: "wave.drawn", to: 1 }],
              flourish: false,
              fit: "theme",
              duration_s: 0.9,
              ease: "enter",
              line: 3,
            },
          ],
        ],
      },
    ],
    snapshots: [
      { a: 0.5, "wave.drawn": 0, "wave.opacity": 1, "wave.highlight": 0 },
      { a: 0.5, "wave.drawn": 1, "wave.opacity": 1, "wave.highlight": 0 },
    ],
    experimental: true,
    custom: [{ kind: "custom", name: "wave", reads: ["a"], size: [4, 2], code: CODE, table }],
  };
}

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
  });
  return { surface, clock, runtime };
}

function loaded(runtime, table) {
  return runtime.load({ scene_id: "wave", version: 1, data: wave(table) });
}

function drawn(surface) {
  return [...surface.records].filter(([id]) => id.startsWith("wave:"));
}

function near(actual, expected) {
  actual.flat().forEach((value, i) => {
    assert.ok(Math.abs(value - expected.flat()[i]) <= SLACK, `${actual} against ${expected}`);
  });
}

test("a custom block draws only from its table", () => {
  const { surface, clock, runtime } = mount();
  assert.equal(loaded(runtime, TABLE).outcome, "fired");
  const shown = runtime.show(1);
  assert.equal(shown.outcome, "fired", JSON.stringify(shown));
  clock.advance(FRAME);
  const { box } = shown.report.objects.find((object) => object.name === "wave");
  const into = ([x, y]) => [box.x + (x * box.w) / 4, box.y + (y * box.h) / 2];

  for (const a of [0.5, 1.5]) {
    if (a !== 0.5) assert.equal(runtime.set("a", a).outcome, "fired");
    clock.advance(FRAME);
    const records = drawn(surface);
    assert.equal(records.length, 1, JSON.stringify(records));
    const [[, record]] = records;
    const [expected] = sample(TABLE, { a });
    assert.deepEqual(
      { ...record, points: null },
      {
        kind: "stroke",
        points: null,
        width: "regular",
        role: "primary",
        opacity: 1,
        progress: 1,
        closed: false,
      },
    );
    near(record.points, expected.points.map(into));
  }
  assert.ok(box.w / box.h > 1.99 && box.w / box.h < 2.01, JSON.stringify(box));
  const seen = JSON.stringify([[...surface.records], runtime.probe()]);
  assert.ok(!seen.includes(CODE));
  const source = readFileSync(new URL("../../client/motion/piece.mjs", import.meta.url), "utf8");
  assert.ok(!source.includes("code"));
});

test("a custom block without a table is invalid", () => {
  const { surface, runtime } = mount();
  const result = loaded(runtime, null);
  assert.equal(result.outcome, "dropped");
  assert.equal(result.reason, "invalid");
  assert.equal(result.report, null);
  assert.deepEqual(drawn(surface), []);
});

test("a table item of another kind is a runtime failure", () => {
  const { runtime } = mount();
  const glyph = { kind: "glyph", role: "primary", points: [[0, 0]] };
  const table = { dials: ["a"], grid: [[0, 2]], frames: [[glyph], [glyph]] };
  const result = loaded(runtime, table);
  assert.equal(result.outcome, "failed", JSON.stringify(result).slice(0, 400));
  assert.equal(result.reason, "runtime");
  assert.ok(result.report.failed.startsWith("runtime:"), result.report.failed);
});
