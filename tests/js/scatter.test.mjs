import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { DATA } from "../../client/motion/data.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { radius } from "../../client/motion/primitives.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/scatter.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const DOTS = FIXTURE.expected.dots;

function mount(data = FIXTURE.scene) {
  const clock = manualClock(FRAME);
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: {},
  });
  const loaded = runtime.load({ scene_id: "scatter", version: 1, data });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded).slice(0, 400));
  return { clock, runtime, surface };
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

function units({ origin, scale }, [x, y]) {
  return [(x - origin[0]) / scale[0], (origin[1] - y) / scale[1]];
}

function dots(surface, name) {
  return [...surface.records]
    .filter(([id]) => id.startsWith(`${name}:dot:`))
    .map(([id, record]) => ({ n: Number(id.split(":")[2]), record }))
    .sort((a, b) => a.n - b.n);
}

test("show of each scatter step equals playing up to it, dials, objects and labels alike", () => {
  const played = mount();
  for (let n = 1; n <= STEPS; n += 1) {
    const end = settled(played, played.runtime.play(n));
    const shown = mount().runtime.show(n);
    assert.equal(shown.outcome, "fired", JSON.stringify(shown).slice(0, 400));
    within(end.dials, shown.report.dials, `step ${n} dials`);
    within(end, shown.report, `step ${n}`);
    for (const name of Object.keys(DOTS)) {
      for (const table of ["points", "segments", "curves"]) {
        assert.ok(!Object.hasOwn(shown.report.positions[table], name), `${name} in ${table}`);
      }
    }
  }
});

test("each dot sits at its data coordinates in its axes, with the label beside the cloud", () => {
  const { clock, runtime, surface } = mount();
  const { report } = runtime.show(STEPS);
  clock.advance(FRAME);
  const frame = report.positions.axes.ax;
  for (const [name, expected] of Object.entries(DOTS)) {
    const drawn = dots(surface, name);
    assert.deepEqual(drawn.map(({ n }) => n), expected.map((_, n) => n));
    for (const { n, record } of drawn) {
      assert.equal(record.kind, "dot");
      assert.equal(record.size, "thin");
      assert.equal(record.opacity, 1);
      within(units(frame, record.at), expected[n], `${name} dot ${n}`);
    }
    const cloud = report.objects.find((object) => object.name === name);
    assert.ok(cloud.visible, name);
    const label = report.labels.find((each) => each.owner === name);
    assert.ok(label.box.x >= cloud.box.x + cloud.box.w, `${name}'s label is right of its dots`);
  }
});

test("draw brings the dots in from left to right whatever their order in items", () => {
  const data = structuredClone(FIXTURE.scene);
  const cloud = data.objects.find((object) => object.name === "data");
  cloud.settings.items.items.reverse();
  const mounted = mount(data);
  settled(mounted, mounted.runtime.play(1));
  const { clock, runtime, surface } = mounted;
  assert.equal(runtime.play(2).outcome, "fired");
  const counts = [];
  for (let frames = 0; !runtime.probe().settled; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    clock.advance(FRAME);
    const shown = dots(surface, "data").filter(({ record }) => record.opacity > 0);
    const xs = shown.map(({ record }) => record.at[0]).sort((a, b) => a - b);
    const all = dots(surface, "data").map(({ record }) => record.at[0]);
    assert.deepEqual(xs, all.sort((a, b) => a - b).slice(0, shown.length));
    counts.push(shown.length);
  }
  assert.ok(new Set(counts).size > 2, `counts ${counts}`);
  assert.deepEqual([...counts].sort((a, b) => a - b), counts);
  assert.equal(counts.at(-1), DOTS.data.length);
});

test("on a number line equal values stack upward one dot apart from the line", () => {
  const frame = { origin: [100, 80], scale: [10, 10] };
  const number = (value) => ({ kind: "number", value });
  const object = {
    name: "sample",
    kind: "scatter",
    settings: {
      on: { kind: "ref", name: "nl", index: null },
      items: { kind: "list", items: [5, 3, 5, 5].map(number) },
    },
  };
  const ctx = { theme: THEME, values: {}, positions: { axes: { nl: frame } } };
  const drawn = DATA.scatter.draw(object, ctx);
  const at = new Map(drawn.records.map(({ id, record }) => [id, record.at]));
  const pitch = 2 * radius("thin", THEME);
  assert.deepEqual(at.get("sample:dot:1"), [130, 80]);
  assert.deepEqual(
    [0, 2, 3].map((n) => at.get(`sample:dot:${n}`)),
    [
      [150, 80],
      [150, 80 - pitch],
      [150, 80 - 2 * pitch],
    ],
  );
  assert.deepEqual(drawn.positions, {});
});
