import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";

import { easer } from "../../client/motion/ease.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import {
  fixedMeasure,
  fixedTypeset,
  inkedBox,
  manualClock,
  recordingSurface,
  standInBlocks,
} from "./doubles.mjs";
import { classic } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const SCENES = new URL("./fixtures/scenes/", import.meta.url);
const FIXTURES = Object.fromEntries(
  readdirSync(SCENES)
    .filter((name) => name.endsWith(".json"))
    .sort()
    .map((name) => [name.slice(0, -".json".length), read(new URL(name, SCENES))]),
);
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const FRAME = 50;
const SETTLE = 10000;
const CHANGE = THEME.durations.change * 1000;
const RESULT_KEYS = ["outcome", "position", "reason", "report"];
const REPORT_KEYS = [
  "dials",
  "failed",
  "labels",
  "moved_labels",
  "objects",
  "positions",
  "progress",
  "regions",
  "settled",
  "smallest_text",
  "step",
];
const SIDES = new Set(["left", "right", "above", "below"]);
const TURN =
  FIXTURES.dials.scene.steps
    .flatMap((step) => step.stages.flat())
    .find((plan) => plan.verb === "turn").duration_s * 1000;
const EQ = FIXTURES.squares.scene.objects.find((object) => object.name === "eq");

function mount(blocks = undefined) {
  const surface = recordingSurface();
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE, d3: D3 },
    ...(blocks === undefined ? {} : { blocks }),
  });
  return { surface, clock, runtime };
}

function scene(name, version = 1) {
  return { scene_id: name, version, data: FIXTURES[name].scene };
}

function loaded(name) {
  const mounted = mount();
  fired(mounted.runtime.load(scene(name)));
  return mounted;
}

function addition(name, width = null) {
  const object = { ...structuredClone(EQ), name };
  if (width !== null) {
    const atom = { kind: "atom", role: "ident", text: "x" };
    object.settings.value.tree = { kind: "row", items: Array.from({ length: width }, () => atom) };
  }
  return { [name]: object };
}

function shaped(result) {
  assert.deepEqual(Object.keys(result).sort(), RESULT_KEYS);
  return result;
}

function fired(result) {
  shaped(result);
  assert.equal(result.outcome, "fired", JSON.stringify(result).slice(0, 400));
  assert.equal(result.reason, null);
  assertReport(result.report);
  return result;
}

function failed(result, reason) {
  shaped(result);
  assert.equal(result.outcome, "failed", JSON.stringify(result).slice(0, 400));
  assert.equal(result.reason, reason);
  assertReport(result.report);
  return result;
}

function dropped(result, reason) {
  shaped(result);
  assert.equal(result.outcome, "dropped", JSON.stringify(result).slice(0, 400));
  assert.equal(result.reason, reason);
  assert.equal(result.report, null);
  return result;
}

function finite(value, path) {
  assert.ok(Number.isFinite(value), `${path} is ${value}`);
  assert.equal(Math.round(value * 1000) / 1000, value, `${path} is not rounded: ${value}`);
}

function between(value, low, high, path) {
  finite(value, path);
  assert.ok(value >= low && value <= high, `${path} ${value} is outside ${low}..${high}`);
}

function keys(object, expected, path) {
  assert.ok(object !== null && typeof object === "object" && !Array.isArray(object), path);
  assert.deepEqual(Object.keys(object).sort(), [...expected].sort(), path);
}

function text(value, most, path) {
  assert.equal(typeof value, "string", path);
  assert.ok(value.length <= most, `${path} is longer than ${most}`);
}

function pair(value, path) {
  assert.ok(Array.isArray(value) && value.length === 2, path);
  value.forEach((each, i) => finite(each, `${path}[${i}]`));
}

function box(value, path) {
  keys(value, ["h", "w", "x", "y"], path);
  finite(value.x, `${path}.x`);
  finite(value.y, `${path}.y`);
  between(value.w, 0, Infinity, `${path}.w`);
  between(value.h, 0, Infinity, `${path}.h`);
}

function list(value, low, high, path) {
  assert.ok(Array.isArray(value), path);
  assert.ok(value.length >= low && value.length <= high, `${path} has ${value.length} items`);
  return value;
}

function assertReport(report) {
  keys(report, REPORT_KEYS, "report");
  assert.ok(Number.isInteger(report.step) && report.step >= 0, `step ${report.step}`);
  between(report.progress, 0, 1, "progress");
  assert.equal(typeof report.settled, "boolean");
  keys(report.dials, Object.keys(report.dials), "dials");
  for (const [name, value] of Object.entries(report.dials)) {
    if (!Array.isArray(value)) finite(value, `dials.${name}`);
    else if (value.every((each) => typeof each === "string")) continue;
    else value.forEach((each, i) => finite(each, `dials.${name}[${i}]`));
  }
  list(report.objects, 0, 160, "objects").forEach((object, i) => {
    const path = `objects[${i}]`;
    keys(object, ["box", "kind", "name", "opacity", "region", "visible"], path);
    for (const key of ["name", "kind", "region"]) text(object[key], Infinity, `${path}.${key}`);
    box(object.box, `${path}.box`);
    assert.equal(typeof object.visible, "boolean", path);
    between(object.opacity, 0, 1, `${path}.opacity`);
  });
  list(report.labels, 0, 160, "labels").forEach((label, i) => {
    const path = `labels[${i}]`;
    keys(label, ["box", "leader", "moved", "owner", "side", "size", "text"], path);
    text(label.owner, Infinity, `${path}.owner`);
    text(label.text, 400, `${path}.text`);
    finite(label.size, `${path}.size`);
    assert.ok(label.size > 0, `${path}.size`);
    box(label.box, `${path}.box`);
    assert.ok(SIDES.has(label.side), `${path}.side ${label.side}`);
    between(label.moved, 0, Infinity, `${path}.moved`);
    assert.equal(typeof label.leader, "boolean", path);
  });
  list(report.regions, 1, 3, "regions").forEach((region, i) => {
    const path = `regions[${i}]`;
    keys(region, ["box", "count", "crowding", "name"], path);
    text(region.name, Infinity, `${path}.name`);
    box(region.box, `${path}.box`);
    assert.ok(Number.isInteger(region.count) && region.count >= 0, `${path}.count`);
    between(region.crowding, 0, Infinity, `${path}.crowding`);
  });
  if (report.smallest_text !== null) between(report.smallest_text, 0, Infinity, "smallest_text");
  const owners = new Set(report.labels.map((label) => label.owner));
  list(report.moved_labels, 0, Infinity, "moved_labels").forEach((owner, i) => {
    text(owner, Infinity, `moved_labels[${i}]`);
    assert.ok(owners.has(owner), `moved_labels[${i}] ${owner} has no label`);
  });
  if (report.positions !== null) {
    const { axes, points, segments, curves } = report.positions;
    keys(report.positions, ["axes", "curves", "points", "segments"], "positions");
    for (const [name, frame] of Object.entries(axes)) {
      keys(frame, ["origin", "scale"], `axes.${name}`);
      pair(frame.origin, `axes.${name}.origin`);
      pair(frame.scale, `axes.${name}.scale`);
    }
    for (const [name, at] of Object.entries(points)) pair(at, `points.${name}`);
    for (const [name, ends] of Object.entries(segments)) {
      list(ends, 2, 2, `segments.${name}`).forEach((end, i) => pair(end, `segments.${name}[${i}]`));
    }
    for (const [name, curve] of Object.entries(curves)) {
      list(curve, 2, 64, `curves.${name}`).forEach((at, i) => pair(at, `curves.${name}[${i}]`));
    }
  }
  if (report.failed !== null) text(report.failed, 200, "failed");
}

function settle(clock, runtime) {
  let report = runtime.probe();
  for (let frames = 0; !report.settled; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    clock.advance(FRAME);
    report = runtime.probe();
  }
  assertReport(report);
  return report;
}

function held(surface, owner) {
  return [...surface.records.keys()].filter((id) => id.startsWith(`${owner}:`));
}

function inside(inner, outer) {
  return (
    inner.x >= outer.x &&
    inner.y >= outer.y &&
    inner.x + inner.w <= outer.x + outer.w &&
    inner.y + inner.h <= outer.y + outer.h
  );
}

function apart(a, b) {
  return a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y;
}

function named(report, name) {
  return report.objects.find((object) => object.name === name);
}

test("load reports every box, crowding, the smallest text, moved labels and positions", () => {
  const { runtime } = mount();
  const { report } = fired(runtime.load(scene("descent")));
  const placed = FIXTURES.descent.scene.objects
    .filter((object) => object.kind !== "iterate")
    .map((object) => object.name);
  assert.deepEqual(
    report.objects.map((object) => object.name),
    placed,
  );
  for (const object of report.objects) {
    assert.ok(inside(object.box, report.regions[0].box), `${object.name} is off its region`);
  }
  assert.deepEqual(report.labels, []);
  assert.deepEqual(
    report.regions.map((region) => region.name),
    ["stage"],
  );
  assert.deepEqual(report.regions[0].box, THEME.boards.full.stage);
  assert.equal(report.regions[0].count, placed.length);
  assert.ok(report.regions[0].crowding > 0 && report.regions[0].crowding <= 1);
  assert.ok(report.smallest_text >= THEME.stage.min_text, `${report.smallest_text}`);
  const written = fired(runtime.show(3)).report;
  assert.ok(written.labels.length > 0);
  for (const label of written.labels) assert.ok(placed.includes(label.owner), label.owner);
  assert.deepEqual(
    written.moved_labels,
    written.labels.filter((label) => label.leader).map((label) => label.owner),
  );
  assert.deepEqual(Object.keys(report.positions.axes), ["ax"]);
  assert.deepEqual(Object.keys(report.positions.curves), ["f"]);
  assert.deepEqual(Object.keys(report.positions.points), ["p"]);
  assert.deepEqual(Object.keys(report.positions.segments), ["t"]);
  assert.equal(report.failed, null);

  const blank = mount().runtime.probe();
  assertReport(blank);
  assert.equal(blank.positions, null);
});

test("show jumps to a snapshot with a full report", () => {
  const { runtime } = loaded("dials");
  const { snapshots } = FIXTURES.dials.expected;
  for (const n of [2, 0, 3]) {
    const { report } = fired(runtime.show(n));
    assert.equal(report.step, n);
    assert.equal(report.settled, true);
    assert.equal(report.progress, 1);
    for (const [name, value] of Object.entries(snapshots[n])) {
      assert.deepEqual(report.dials[name], value, name);
    }
  }
  dropped(runtime.show(99), "range");
});

test("play runs a step and fits a timing with a full report", () => {
  const { clause } = FIXTURES.motions.expected;
  const [write] = FIXTURES.motions.scene.steps[clause - 1].stages.flat();
  assert.equal(write.fit, "clause");
  const audio_ms = 1.5 * write.duration_s * 1000;
  const { clock, runtime } = loaded("motions");
  fired(runtime.show(clause - 1));
  const { report } = fired(runtime.play(clause, { audio_ms }));
  assert.equal(report.step, clause);
  assert.equal(report.settled, false);
  assert.ok(report.progress < 1);
  clock.advance(audio_ms - FRAME);
  assert.equal(runtime.probe().settled, false);
  clock.advance(FRAME);
  const end = runtime.probe();
  assertReport(end);
  assert.equal(end.settled, true);
  const shown = loaded("motions").runtime.show(clause).report;
  assert.deepEqual(end.dials, shown.dials);
  dropped(runtime.play(clause), "range");
  dropped(runtime.play(clause + 1, { audio_ms: -1 }), "invalid");
});

test("set moves a live dial, refusing a dial that is not live or a value out of range", () => {
  const { clock, runtime } = loaded("dials");
  const { report } = fired(runtime.set("lr", 0.5));
  assert.equal(report.settled, false);
  assert.equal(settle(clock, runtime).dials.lr, 0.5);
  const audio_ms = 1.5 * TURN;
  fired(runtime.set("lr", 0.25, { audio_ms }));
  clock.advance(audio_ms - FRAME);
  assert.equal(runtime.probe().settled, false);
  clock.advance(FRAME);
  assert.equal(settle(clock, runtime).dials.lr, 0.25);
  dropped(runtime.set("h", 1), "invalid");
  dropped(runtime.set("nope", 1), "invalid");
  dropped(runtime.set("lr", 5), "range");
  dropped(runtime.set("lr", -1), "range");
  assert.equal(runtime.probe().dials.lr, 0.25);
});

test("hand follows the book's ownership rules", () => {
  const { runtime } = loaded("dials");
  const { report } = fired(runtime.hand("lr"));
  assert.equal(report.dials.lr, 0.1);
  dropped(runtime.hand("lr"), "owned");
  dropped(runtime.hand("h"), "invalid");
  dropped(runtime.set("lr", 0.2), "owned");
  dropped(runtime.play(1), "owned");
  dropped(runtime.transition(scene("zoom"), []), "owned");
  fired(runtime.show(0));
  fired(runtime.take("lr"));
  fired(runtime.hand("lr"));
});

test("take leaves the dial at its last validated value", () => {
  const { clock, runtime } = loaded("dials");
  fired(runtime.set("lr", 0.3));
  settle(clock, runtime);
  dropped(runtime.take("lr"), "invalid");
  fired(runtime.hand("lr"));
  dropped(runtime.set("lr", 0.6), "owned");
  dropped(runtime.take("h"), "invalid");
  const { report } = fired(runtime.take("lr"));
  assert.equal(report.dials.lr, 0.3);
  assert.equal(report.settled, true);
  dropped(runtime.take("lr"), "invalid");
  fired(runtime.set("lr", 0.6));
  assert.equal(settle(clock, runtime).dials.lr, 0.6);
});

test("draw places an addition in free space and fails as layout when no region has room", () => {
  const blank = mount();
  const first = fired(blank.runtime.draw(addition("extra"))).report;
  const drawn = named(first, "extra");
  assert.equal(drawn.kind, "math");
  assert.equal(drawn.region, "stage");
  assert.equal(drawn.visible, true);
  assert.equal(drawn.opacity, 1);
  const stage = THEME.boards.full.stage;
  assert.equal(drawn.box.x, stage.x + THEME.spacing[1]);
  assert.equal(drawn.box.y, stage.y + THEME.spacing[1]);
  assert.equal(first.positions, null);

  const { clock, surface, runtime } = loaded("squares");
  fired(runtime.show(1));
  const { report } = fired(runtime.draw(addition("extra")));
  const [region] = report.regions;
  const eq = named(report, "eq");
  const extra = named(report, "extra");
  assert.ok(inside(extra.box, region.box));
  assert.ok(apart(extra.box, eq.box), JSON.stringify([extra.box, eq.box]));
  assert.equal(region.count, 2);
  assert.ok(region.crowding <= 1);
  clock.advance(FRAME);
  assert.ok(held(surface, "extra").length > 0);
  assert.ok(held(surface, "eq").length > 0);

  const wide = addition("extra", 40);
  assert.ok(named(fired(mount().runtime.draw(wide)).report, "extra").box.w > 0);
  const full = loaded("dials");
  fired(full.runtime.show(1));
  fired(full.runtime.draw(addition("small", 1)));
  full.clock.advance(FRAME);
  const before = [...full.surface.records.keys()];
  const refused = failed(full.runtime.draw(wide), "layout").report;
  assert.equal(refused.failed, "layout: no room for extra in stage");
  assert.equal(named(refused, "extra"), undefined);
  assert.equal(refused.dials.lr, FIXTURES.dials.expected.snapshots[1].lr);
  full.clock.advance(SETTLE);
  assert.deepEqual([...full.surface.records.keys()], before);
  assert.equal(named(full.runtime.probe(), "extra"), undefined);

  dropped(runtime.draw(addition("extra")), "invalid");
  dropped(runtime.draw(addition("eq")), "invalid");
  dropped(runtime.draw({ other: { kind: "nope" } }), "invalid");
  dropped(runtime.draw({ "bad name": { kind: "math" } }), "invalid");
  dropped(runtime.draw({ other: 3 }), "invalid");
  dropped(runtime.draw(null), "invalid");
  dropped(runtime.draw([]), "invalid");
  dropped(runtime.draw(addition("_extra")), "invalid");
  dropped(runtime.draw(addition("9extra")), "invalid");
});

test("draw takes the first region in board order with room and names every region when none has", () => {
  const data = structuredClone(FIXTURES.squares.scene);
  data.board = "compare";
  data.regions = ["left", "right"];
  data.objects[0].region = "left";
  const sizes = {
    math: { w: 400, h: 300, texts: [30] },
    containers: { w: 100, h: 100, texts: [30] },
    queue: { w: 300, h: 450, texts: [30] },
  };
  const { runtime } = mount(standInBlocks(fixedMeasure(sizes)));
  fired(runtime.load({ scene_id: "compare", version: 1, data }));
  const [left, right] = Object.values(THEME.boards.compare);
  const small = named(fired(runtime.draw({ small: { kind: "containers" } })).report, "small");
  assert.equal(small.region, "left");
  assert.ok(inside(small.box, left), JSON.stringify(small.box));
  const wide = fired(runtime.draw({ wide: { kind: "queue" } })).report;
  assert.equal(named(wide, "wide").region, "right");
  assert.deepEqual(named(wide, "wide").box, {
    x: right.x + THEME.spacing[1],
    y: right.y + THEME.spacing[1],
    w: 300,
    h: 450,
  });
  assert.deepEqual(
    wide.regions.map((region) => [region.name, region.count]),
    [
      ["left", 2],
      ["right", 1],
    ],
  );
  const roomy = mount(standInBlocks(fixedMeasure(sizes))).runtime;
  fired(roomy.load({ scene_id: "compare", version: 1, data }));
  assert.equal(named(fired(roomy.draw({ big: { kind: "math" } })).report, "big").region, "right");
  const refused = failed(runtime.draw({ big: { kind: "math" } }), "layout").report;
  assert.equal(refused.failed, "layout: no room for big in left, right");
  assert.equal(named(refused, "big"), undefined);
});

test("clear removes a live drawing and refuses an unknown id", () => {
  const { clock, surface, runtime } = loaded("squares");
  fired(runtime.draw(addition("extra")));
  clock.advance(FRAME);
  assert.ok(held(surface, "extra").length > 0);
  const { report } = fired(runtime.clear("extra"));
  assert.equal(named(report, "extra"), undefined);
  assert.equal(report.regions[0].count, 1);
  clock.advance(FRAME);
  assert.deepEqual(held(surface, "extra"), []);
  dropped(runtime.clear("extra"), "invalid");
  dropped(runtime.clear("eq"), "invalid");
  dropped(runtime.clear(3), "invalid");
});

function transitioned({ keep, step = null, fresh }) {
  const { clock, surface, runtime } = loaded("squares");
  const records = () => structuredClone(Object.fromEntries(surface.records));
  fired(runtime.show(1));
  clock.advance(FRAME);
  const before = held(surface, "eq");
  assert.ok(before.length > 0);
  const old = records();
  fired(runtime.command("attach", { epoch: 1 }));
  const { revision } = runtime.command("sync", {}).position;
  const args = { scene: scene("squares_swapped"), keep, ...(step === null ? {} : { step }) };
  const stamp = { epoch: 1, scene_id: "squares", revision };
  const result = fired(runtime.command("transition", args, stamp));
  assert.deepEqual(result.position, {
    scene_id: "squares_swapped",
    version: 1,
    step: step ?? 0,
    revision: revision + 1,
  });
  assert.equal(result.report.settled, false);
  assert.equal(result.report.progress, 0);
  const calls = surface.calls.length;
  clock.advance(CHANGE / 2);
  const middle = runtime.probe();
  assert.equal(middle.settled, false);
  assert.ok(middle.progress > 0 && middle.progress < 1, `${middle.progress}`);
  const during = [...surface.records.keys()];
  const mid = records();
  const end = settle(clock, runtime);
  const after = held(surface, "eq");
  assert.deepEqual(end, fresh);
  assert.equal(runtime.probe().step, step ?? 0);
  const final = records();
  return { before, during, after, calls: surface.calls.slice(calls), surface, old, mid, final };
}

test("a transition keeps the kept objects' surface ids and settles to a fresh load", () => {
  const swapped = loaded("squares_swapped");
  const atOne = fired(swapped.runtime.show(1)).report;
  const kept = transitioned({ keep: ["eq"], step: 1, fresh: atOne });
  const continuous = kept.before.filter((id) => kept.after.includes(id));
  assert.ok(continuous.length > 0);
  for (const id of continuous) {
    assert.ok(kept.during.includes(id), id);
    assert.ok(!kept.calls.some(([op, each]) => op === "drop" && each === id), id);
  }
  assert.ok(!kept.during.some((id) => id.startsWith("~")));
  const e = easer(THEME)("default", 0.5);
  assert.ok(e > 0 && e < 1);
  const olds = Object.values(kept.old).filter((record) => record.kind === "glyph");
  const near = (a, b) => Math.abs(a - b) <= 1e-6;
  let moving = 0;
  for (const id of continuous) {
    const [mid, end] = [kept.mid[id], kept.final[id]];
    assert.equal(end.kind, "glyph", id);
    const from = { x: (mid.x - e * end.x) / (1 - e), y: (mid.y - e * end.y) / (1 - e) };
    const source = olds.find((each) => near(each.x, from.x) && near(each.y, from.y));
    assert.ok(source !== undefined, `${id} at ${mid.x}, ${mid.y} is not on its way from a glyph`);
    if (near(source.x, end.x) && near(source.y, end.y)) continue;
    moving += 1;
    for (const axis of ["x", "y"].filter((each) => !near(source[each], end[each]))) {
      const [low, high] = [Math.min(source[axis], end[axis]), Math.max(source[axis], end[axis])];
      assert.ok(mid[axis] > low && mid[axis] < high, `${id} ${axis} ${mid[axis]} outside`);
    }
  }
  assert.ok(moving > 0, "no kept glyph was caught between its old and new places");

  const left = transitioned({ keep: [], step: 1, fresh: atOne });
  assert.ok(left.during.some((id) => id.startsWith("~eq:")));
  for (const id of left.before) assert.ok(left.during.includes(`~${id}`), id);
  assert.ok(![...left.surface.records.keys()].some((id) => id.startsWith("~")));

  const atZero = loaded("squares_swapped").runtime.show(0).report;
  transitioned({ keep: ["eq"], fresh: atZero });

  const { clock, surface, runtime } = loaded("squares");
  fired(runtime.show(1));
  fired(runtime.draw(addition("extra")));
  clock.advance(FRAME);
  const { report } = fired(runtime.transition(null, ["eq"]));
  assert.equal(report.settled, false);
  const blank = settle(clock, runtime);
  assert.deepEqual(blank.regions, [
    { name: "stage", box: THEME.boards.full.stage, count: 0, crowding: 0 },
  ]);
  assert.deepEqual(blank.dials, {});
  assert.deepEqual(blank.objects, []);
  assert.deepEqual(blank.labels, []);
  assert.equal(blank.positions, null);
  assert.deepEqual([...surface.records.keys()], []);

  dropped(runtime.transition(scene("squares"), "eq"), "invalid");
  dropped(runtime.transition(scene("squares"), [3]), "invalid");
  dropped(runtime.transition(scene("squares"), [], 2), "invalid");
});

test("a transition landing mid-change starts from what is drawn", () => {
  const { clock, surface, runtime } = loaded("squares");
  const glyphs = () => [...surface.records.values()].filter((record) => record.kind === "glyph");
  fired(runtime.show(1));
  clock.advance(FRAME);
  fired(runtime.transition(scene("squares_swapped"), ["eq"], 1));
  clock.advance(CHANGE / 2);
  const drawn = glyphs();
  assert.ok(drawn.length > 0);
  fired(runtime.transition(scene("squares"), ["eq"], 1));
  clock.advance(FRAME);
  const next = glyphs();
  for (const glyph of drawn) {
    const near = next.some(
      (each) => each.d === glyph.d && Math.hypot(each.x - glyph.x, each.y - glyph.y) <= 5,
    );
    assert.ok(near, `the glyph at ${glyph.x}, ${glyph.y} has nothing drawn near it`);
  }
});

// The fixture draws its graph and the queue below it in one step; this draws the queue a step
// later, so the graph shrinks to make room for it.
function rowLater() {
  const data = structuredClone(FIXTURES.bfs.scene);
  const draws = data.steps[0].stages.flat();
  data.steps = draws.map((plan, n) => ({ n: n + 1, stages: [[plan]] }));
  return data;
}

function stepped(data) {
  const mounted = mount();
  fired(mounted.runtime.load({ scene_id: "row", version: 1, data }));
  fired(mounted.runtime.show(1));
  mounted.clock.advance(FRAME);
  return mounted;
}

function pushed({ runtime }, data, version) {
  const keep = data.objects.map((object) => object.name);
  fired(runtime.transition({ scene_id: "row", version, data }, keep, 1));
  fired(runtime.play(2));
}

function places({ surface }, owner) {
  return Object.fromEntries(
    held(surface, owner).map((id) => {
      const record = surface.records.get(id);
      if (record.kind === "dot") return [id, [record.at]];
      if (record.kind !== "glyph") return [id, record.points];
      const { x, y, w, h } = inkedBox([record]);
      return [id, [[x, y], [x + w, y + h]]];
    }),
  );
}

function filmed(mounted, owner) {
  const frames = [];
  let report = mounted.runtime.probe();
  while (!report.settled) {
    assert.ok(frames.length < SETTLE / FRAME, "the motion never settled");
    mounted.clock.advance(FRAME);
    frames.push(places(mounted, owner));
    report = mounted.runtime.probe();
  }
  return frames;
}

function furthest(a, b) {
  return Math.max(...a.map(([x, y], i) => Math.hypot(x - b[i][0], y - b[i][1])));
}

test("a kept object under a play goes where the scene lays it", () => {
  const data = rowLater();
  const fresh = stepped(data);
  const start = places(fresh, "g");
  fired(fresh.runtime.play(2));
  const laid = filmed(fresh, "g");
  const ids = Object.keys(start);
  assert.ok(ids.some((id) => furthest(start[id], laid.at(-1)[id]) > 20), "the graph never moved");

  const kept = stepped(data);
  pushed(kept, data, 2);
  const drawn = filmed(kept, "g");
  assert.ok(drawn.length > laid.length);
  drawn.forEach((frame, n) => {
    const wanted = laid[Math.min(n, laid.length - 1)];
    assert.deepEqual(Object.keys(frame), ids);
    for (const id of ids) {
      const off = furthest(frame[id], wanted[id]);
      assert.ok(off <= 0.5, `${id} is ${off} from where frame ${n} lays it`);
    }
  });
});

test("a play that ends inside a change does not jump", () => {
  const data = rowLater();
  const fresh = stepped(data);
  const laid = [places(fresh, "g")];
  fired(fresh.runtime.play(2));
  laid.push(...filmed(fresh, "g"));

  const twice = stepped(data);
  const rest = places(twice, "g");
  pushed(twice, data, 2);
  twice.clock.advance(FRAME);
  const drawn = [places(twice, "g")];
  const ids = Object.keys(rest);
  pushed(twice, data, 3);
  drawn.push(...filmed(twice, "g"));
  assert.ok(drawn.length > laid.length);
  for (let n = 1; n < drawn.length; n += 1) {
    const [before, after] = [n - 1, n].map((at) => laid[Math.min(at, laid.length - 1)]);
    for (const id of ids) {
      const most = furthest(before[id], after[id]) + 0.5;
      const step = furthest(drawn[n - 1][id], drawn[n][id]);
      assert.ok(step <= most, `${id} moved ${step} into frame ${n}, over ${most}`);
    }
  }
  assert.ok(ids.some((id) => furthest(rest[id], drawn[0][id]) > 5), "the second push had no gap");
});

test("a row riding in keeps its label clear of it", () => {
  const { clock, runtime } = stepped(rowLater());
  fired(runtime.play(2));
  const gap = (report) => {
    const label = report.labels.find((each) => each.owner === "s_q");
    const { box: row } = named(report, "s_q");
    return label.box.y - (row.y + row.h);
  };
  clock.advance(FRAME);
  const riding = runtime.probe();
  const end = settle(clock, runtime);
  const [first, last] = [riding, end].map((report) => named(report, "s_q").box.h);
  assert.ok(first > last + 1, `the row rode in ${first} tall and ended ${last}`);
  assert.ok(Math.abs(gap(riding) - gap(end)) <= 0.01, `${gap(riding)} is not ${gap(end)}`);
});

test("a push landing as a row is drawn keeps the row in one piece", () => {
  const data = rowLater();
  const [visit] = FIXTURES.bfs.scene.steps[1].stages[0];
  const longer = { ...data, steps: [...data.steps, { n: 3, stages: [[visit]] }] };
  const whole = mount();
  fired(whole.runtime.load({ scene_id: "row", version: 1, data: longer }));
  fired(whole.runtime.show(3));
  whole.clock.advance(FRAME);
  const word = held(whole.surface, "s_q:label");

  for (const frames of [0, 1, 4]) {
    const mounted = stepped(data);
    const { clock, surface, runtime } = mounted;
    pushed(mounted, data, 2);
    clock.advance(frames * FRAME);
    const letters = held(surface, "s_q:label").length;
    const partly = letters > 0 && letters < word.length;
    assert.ok(frames === 0 || partly, `${letters} letters were drawn`);
    const keep = data.objects.map((object) => object.name);
    fired(runtime.transition({ scene_id: "row", version: 3, data: longer }, keep, 1));
    fired(runtime.show(2));
    fired(runtime.play(3));
    const heights = (owner) =>
      Object.values(places(mounted, owner)).flatMap((points) => points.map(([, y]) => y));
    for (let n = 0; !runtime.probe().settled; n += 1) {
      const at = `frame ${n} after a push at ${frames}`;
      assert.ok(n < SETTLE / FRAME, "the motion never settled");
      clock.advance(FRAME);
      const glyphs = word.map((id) => surface.records.get(id));
      const baselines = glyphs.map(({ y }) => y);
      const spread = Math.max(...baselines) - Math.min(...baselines);
      assert.ok(spread <= 0.5, `the label is spread over ${spread} at ${at}`);
      const ordered = glyphs.every(({ x }, i) => i === 0 || x > glyphs[i - 1].x);
      assert.ok(ordered, `the label is out of order at ${at}`);
      const [graph, row, label] = ["g", "s_q:item", "s_q:label"].map(heights);
      assert.ok(Math.min(...label) > Math.max(...row), `the label is over the row at ${at}`);
      assert.ok(Math.min(...row) > Math.max(...graph), `the row is over the graph at ${at}`);
    }
    assert.deepEqual([...surface.records], [...whole.surface.records]);
  }
});

test("a cut drops the scene at once and the next scene enters as on a fresh stage", () => {
  const { clock, surface, runtime } = loaded("squares");
  const checkpoints = [];
  runtime.onCheckpoint((checkpoint) => checkpoints.push(checkpoint.scene_id));
  fired(runtime.show(1));
  clock.advance(FRAME);
  fired(runtime.transition(scene("squares_swapped"), [], 1));
  clock.advance(CHANGE / 2);
  assert.ok([...surface.records.keys()].some((id) => id.startsWith("~")));
  const calls = surface.calls.length;
  const cut = fired(runtime.command("cut", {}));
  assert.deepEqual([...surface.records.keys()], []);
  assert.ok(surface.calls.slice(calls).every(([op]) => op === "drop"));
  assert.equal(cut.position.scene_id, null);
  assert.equal(cut.report.settled, true);
  assert.deepEqual(cut.report.objects, []);
  clock.advance(FRAME);
  assert.deepEqual([...surface.records.keys()], []);
  assert.equal(checkpoints.at(-1), null);

  const fresh = mount();
  const entered = (stage) => {
    const landed = fired(stage.runtime.transition(scene("squares"), [], 0));
    const played = fired(stage.runtime.play(1));
    stage.clock.advance(CHANGE / 2);
    const mid = structuredClone([...stage.surface.records]);
    const end = settle(stage.clock, stage.runtime);
    const final = [...stage.surface.records];
    return { landed: landed.report, played: played.report, mid, end, final };
  };
  const after = entered({ clock, surface, runtime });
  assert.ok(after.final.length > 0);
  assert.deepEqual(after, entered(fresh));
});

test("a probe mid-motion is unsettled and after it settled", () => {
  const { clock, runtime } = loaded("dials");
  fired(runtime.play(1));
  clock.advance(500);
  const middle = runtime.probe();
  assertReport(middle);
  assert.equal(middle.settled, false);
  assert.ok(middle.progress > 0 && middle.progress < 1, `${middle.progress}`);
  const end = settle(clock, runtime);
  assert.equal(end.progress, 1);
  assert.equal(end.settled, true);

  fired(runtime.transition(scene("zoom"), ["ax"]));
  clock.advance(CHANGE / 4);
  const changing = runtime.probe();
  assertReport(changing);
  assert.equal(changing.settled, false);
  assert.ok(changing.progress > 0 && changing.progress < 1);
  clock.advance(CHANGE);
  const changed = runtime.probe();
  assert.equal(changed.settled, true);
  assert.equal(changed.progress, 1);
});
