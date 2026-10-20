import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { createCheck } from "../../client/motion/check.mjs";
import { evaluate } from "../../client/motion/evaluate.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";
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
const EPOCH = 1;
const TOLERANCE = THEME.geometry.restore_tolerance;
// The domain scene's own step 1 crosses its edge on purpose, so it never plays to its end.
const UNPLAYABLE = new Set(["domain"]);
const { broken } = FIXTURES.domain.expected;
const { crowded } = FIXTURES.crowd.expected;

function mount({ blocks = BLOCKS, checker } = {}) {
  const surface = recordingSurface();
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE, d3: D3 },
    blocks,
    ...(checker === undefined ? {} : { checker }),
  });
  return { surface, clock, runtime };
}

function scene(name, data = FIXTURES[name].scene, version = 1) {
  return { scene_id: name, version, data };
}

function fired(result) {
  assert.equal(result.outcome, "fired", JSON.stringify(result).slice(0, 400));
  assert.equal(result.reason, null);
  return result;
}

function failed(result, reason) {
  assert.equal(result.outcome, "failed", JSON.stringify(result).slice(0, 400));
  assert.equal(result.reason, reason);
  assert.ok(result.report.failed.startsWith(`${reason}:`), result.report.failed);
  return result;
}

function dropped(result, reason) {
  assert.equal(result.outcome, "dropped", JSON.stringify(result).slice(0, 400));
  assert.equal(result.reason, reason);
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

function presents(surface) {
  return surface.calls.filter(([op]) => op === "present").length;
}

function puts(surface) {
  return surface.calls.filter(([op]) => op === "put").length;
}

function listen(runtime, surface) {
  const heard = [];
  runtime.onCheckpoint((checkpoint) => heard.push({ checkpoint, presents: presents(surface) }));
  return heard;
}

function positionOf({ scene_id, version, step, revision }) {
  return { scene_id, version, step, revision };
}

function shownRecords(surface) {
  return structuredClone(Object.fromEntries(surface.records));
}

function stamped(revision, name) {
  return { epoch: EPOCH, scene_id: name, revision };
}

test("show of a step equals playing up to it on a fresh runtime", () => {
  for (const [name, fixture] of Object.entries(FIXTURES)) {
    if (UNPLAYABLE.has(name)) continue;
    const shown = mount();
    const played = mount();
    fired(shown.runtime.load(scene(name)));
    fired(played.runtime.load(scene(name)));
    for (let n = 1; n <= fixture.scene.steps.length; n += 1) {
      fired(played.runtime.play(n));
      const end = settle(played.clock, played.runtime);
      const report = fired(shown.runtime.show(n)).report;
      within(end.dials, report.dials, `${name} ${n} dials`);
      within(end, report, `${name} ${n}`);
    }
  }
});

test("a set that breaks a dependent expression fails, restores and refuses stamps until sync", () => {
  const { clock, surface, runtime } = mount();
  fired(runtime.attach(EPOCH));
  fired(runtime.load(scene("domain")));
  clock.advance(FRAME);
  const held = shownRecords(surface);
  const heard = listen(runtime, surface);

  const stamp = stamped(0, "domain");
  const result = failed(runtime.command("set", { dial: "a", value: broken }, stamp), "runtime");
  const restored = { scene_id: "domain", version: 1, step: 0, revision: 0 };
  assert.deepEqual(result.position, restored);
  assert.equal(result.report.dials.a, 1);
  assert.equal(heard.length, 1);
  assert.deepEqual(positionOf(heard[0].checkpoint), restored);
  clock.advance(1000);
  assert.equal(heard.length, 1);
  assert.deepEqual(shownRecords(surface), held);
  assert.equal(runtime.probe().dials.a, 1);

  dropped(runtime.command("set", { dial: "a", value: 1.5 }, stamp), "stale_revision");
  dropped(runtime.command("show", { step: 1 }, stamp), "stale_revision");
  fired(runtime.sync());
  fired(runtime.command("set", { dial: "a", value: 1.5 }, stamp));
  settle(clock, runtime);
  clock.advance(FRAME);

  const newer = structuredClone(FIXTURES.domain.scene);
  newer.dials.find((dial) => dial.name === "a").value = broken;
  newer.snapshots = newer.snapshots.map((snapshot) => ({ ...snapshot, a: broken }));
  const before = heard.length;
  const late = failed(runtime.load(scene("domain", newer, 2)), "runtime");
  const reverted = { scene_id: "domain", version: 1, step: 0, revision: 2 };
  assert.deepEqual(late.position, reverted);
  assert.equal(late.report.dials.a, 1.5);
  assert.equal(heard.length, before + 1);
  assert.deepEqual(positionOf(heard.at(-1).checkpoint), reverted);
  clock.advance(1000);
  assert.equal(heard.length, before + 1);
});

test("a motion whose path crosses a domain edge fails before it fires", () => {
  const ends = mount();
  fired(ends.runtime.load(scene("domain")));
  assert.equal(fired(ends.runtime.show(1)).report.dials.a, -1);

  const { clock, surface, runtime } = mount();
  fired(runtime.load(scene("domain")));
  clock.advance(FRAME);
  const held = shownRecords(surface);
  const result = failed(runtime.play(1), "runtime");
  assert.equal(result.position.step, 0);
  assert.equal(result.report.dials.a, 1);
  assert.equal(result.report.dials["f.drawn"], 0);
  clock.advance(2000);
  const after = runtime.probe();
  assert.equal(after.step, 0);
  assert.equal(after.dials.a, 1);
  assert.equal(after.settled, true);
  assert.deepEqual(shownRecords(surface), held);
});

test("a play that skips steps samples its path from where the skipped steps leave it", () => {
  const valid = mount();
  fired(valid.runtime.load(scene("domain")));
  valid.clock.advance(FRAME);
  fired(valid.runtime.play(2));
  assert.equal(settle(valid.clock, valid.runtime).dials.a, -0.8);

  const { clock, surface, runtime } = mount();
  fired(runtime.load(scene("domain")));
  clock.advance(FRAME);
  const held = shownRecords(surface);
  const result = failed(runtime.play(3), "runtime");
  assert.equal(result.position.step, 0);
  assert.equal(result.report.dials.a, 1);
  clock.advance(2000);
  assert.equal(runtime.probe().dials.a, 1);
  assert.deepEqual(shownRecords(surface), held);
});

test("a set that shrinks text under the minimum fails as layout and changes nothing", () => {
  const blocks = {
    ...BLOCKS,
    queue: {
      ...BLOCKS.queue,
      measure(object, ctx) {
        const natural = BLOCKS.queue.measure(object, ctx);
        return { ...natural, w: natural.w * ctx.values.n };
      },
    },
  };
  const { clock, surface, runtime } = mount({ blocks });
  fired(runtime.load(scene("crowd")));
  fired(runtime.show(1));
  clock.advance(FRAME);
  const held = shownRecords(surface);
  assert.ok(Object.keys(held).some((id) => id.startsWith("q:")));
  const calls = puts(surface);

  const result = failed(runtime.set("n", crowded), "layout");
  assert.equal(result.report.dials.n, 1);
  assert.ok(result.report.smallest_text >= THEME.stage.min_text);
  clock.advance(1000);
  assert.deepEqual(shownRecords(surface), held);
  assert.equal(runtime.probe().dials.n, 1);
  const repainted = surface.calls.slice(calls).filter(([op]) => op === "put");
  assert.ok(repainted.every(([, id]) => Object.hasOwn(held, id)));
});

test("a frame sample failing after a fired report rolls back by itself", () => {
  const data = structuredClone(FIXTURES.dials.scene);
  for (const plan of data.steps.flatMap((step) => step.stages.flat())) plan.duration_s = 1;
  let clock = null;
  const checker = (deps) => {
    const real = createCheck(deps);
    return (values, command) =>
      command.op === "frame" && clock.now() === 500 ? "runtime" : real(values, command);
  };
  const mounted = mount({ checker });
  clock = mounted.clock;
  const { surface, runtime } = mounted;
  fired(runtime.attach(EPOCH));
  fired(runtime.load(scene("dials", data)));
  fired(runtime.show(1));
  clock.advance(FRAME);
  const held = shownRecords(surface);
  const heard = listen(runtime, surface);

  const play = fired(runtime.command("play", { step: 2 }, stamped(0, "dials")));
  assert.equal(play.position.revision, 1);
  clock.advance(500 - 2 * FRAME);
  assert.equal(runtime.probe().settled, false);
  assert.equal(heard.length, 0);
  clock.advance(FRAME);
  const restored = { scene_id: "dials", version: 1, step: 1, revision: 2 };
  const report = runtime.probe();
  assert.equal(report.settled, true);
  assert.equal(report.step, 1);
  assert.deepEqual(report.dials, FIXTURES.dials.scene.snapshots[1]);
  assert.deepEqual(shownRecords(surface), held);
  assert.equal(heard.length, 1);
  assert.deepEqual(positionOf(heard[0].checkpoint), restored);
  assert.equal(heard[0].presents, presents(surface));
  const still = surface.calls.length;
  clock.advance(1000);
  assert.equal(surface.calls.length, still);
  assert.equal(heard.length, 1);

  dropped(runtime.command("play", { step: 2 }, stamped(1, "dials")), "stale_revision");
  dropped(runtime.command("play", { step: 2 }, stamped(2, "dials")), "stale_revision");
  fired(runtime.sync());
  const again = fired(runtime.command("play", { step: 2 }, stamped(2, "dials")));
  assert.equal(again.position.revision, 3);
});

test("a paused runtime changes nothing and emits no checkpoint", () => {
  const { clock, surface, runtime } = mount();
  fired(runtime.load(scene("dials")));
  clock.advance(FRAME);
  const heard = listen(runtime, surface);
  fired(runtime.play(1));
  clock.advance(300);
  runtime.pause();
  const [calls, shown] = [puts(surface), presents(surface)];
  const frozen = runtime.probe();
  assert.equal(frozen.settled, false);
  clock.advance(5000);
  assert.equal(puts(surface), calls);
  assert.equal(presents(surface), shown);
  assert.equal(heard.length, 0);
  assert.deepEqual(runtime.probe(), frozen);
  runtime.resume();
  clock.advance(FRAME);
  const resumed = runtime.probe();
  assert.equal(resumed.settled, false);
  assert.ok(resumed.progress > frozen.progress);
  const plans = FIXTURES.dials.scene.steps[0].stages.flat();
  const shortest = Math.min(...plans.map((plan) => plan.duration_s * 1000));
  assert.ok(resumed.progress < frozen.progress + FRAME / shortest + 1e-9);
  assert.ok(presents(surface) > shown);
  const end = settle(clock, runtime);
  clock.advance(FRAME);
  assert.deepEqual(end.dials, FIXTURES.dials.scene.snapshots[1]);
  assert.equal(heard.length, 1);
});

test("the runtime emits exactly one checkpoint per settle", () => {
  const { clock, surface, runtime } = mount();
  fired(runtime.load(scene("dials")));
  clock.advance(FRAME);
  const heard = listen(runtime, surface);
  fired(runtime.play(1));
  clock.advance(1000);
  assert.equal(heard.length, 0);
  clock.advance(1000);
  assert.equal(heard.length, 1);
  const [{ checkpoint, presents: shown }] = heard;
  assert.equal(shown, presents(surface));
  assert.equal(checkpoint.step, 1);
  assert.deepEqual(checkpoint.dials, FIXTURES.dials.scene.snapshots[1]);
});

test("a point on axes is checked as a pair and fails with its evaluator's own code", () => {
  const num = (value) => ({ kind: "num", value });
  const pair = (...items) => ({ kind: "tuple", items });
  const span = { kind: "span", low: 0, high: 4 };
  const ax = { kind: "axes", name: "ax", settings: { x: span, y: span } };
  function judged(tree) {
    const on = { kind: "ref", name: "ax", index: null };
    const at = { kind: "expr", params: [], tree };
    const q = { kind: "point", name: "q", settings: { on, at } };
    const notes = [];
    const check = createCheck({
      compiled: { dials: {} },
      objects: { ax, q },
      theme: THEME,
      evaluate,
      layout: () => null,
      note: (line) => notes.push(line),
    });
    return { reason: check({}, { op: "frame" }), notes };
  }
  assert.deepEqual(judged(pair(num(1), num(2))), { reason: null, notes: [] });
  const division = { kind: "binary", left: num(1), op: "/", right: num(0) };
  const cases = [
    [num(1.5), "type"],
    [pair(num(1), num(2), num(3)), "type"],
    [pair(division, num(2)), "domain"],
    [pair({ kind: "name", id: "w" }, num(2)), "name"],
  ];
  for (const [tree, kind] of cases) {
    const { reason, notes } = judged(tree);
    assert.equal(reason, "runtime");
    assert.deepEqual(notes, [`runtime: q fails (${kind}) at the joint dial values`]);
  }
});

test("a pictogram fails with its evaluator's own code, and with icons past the crowd cap", () => {
  const num = (value) => ({ kind: "num", value });
  function judged(count, evaluator) {
    const group = { kind: "ref", name: "a", index: null };
    const items = { kind: "list", items: [{ kind: "tuple", items: [group, num(count)] }] };
    const counts = { kind: "expr", params: [], tree: num(count) };
    const c = { kind: "pictogram", name: "c", settings: { items, counts } };
    const notes = [];
    const check = createCheck({
      compiled: { dials: {} },
      objects: { c },
      theme: THEME,
      evaluate: evaluator,
      layout: () => null,
      note: (line) => notes.push(line),
    });
    return { reason: check({}, { op: "frame" }), notes };
  }
  assert.deepEqual(judged(100, evaluate), { reason: null, notes: [] });
  let calls = 0;
  const lapsing = (tree, env, budget) =>
    (calls += 1) === 2 ? { error: "budget" } : evaluate(tree, env, budget);
  for (const [count, evaluator, kind] of [
    [101, evaluate, "icons"],
    [2, lapsing, "budget"],
  ]) {
    const { reason, notes } = judged(count, evaluator);
    assert.equal(reason, "runtime");
    assert.deepEqual(notes, [`runtime: c fails (${kind}) at the joint dial values`]);
  }
});
