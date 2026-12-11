import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { compileScene } from "../../client/motion/compile.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import {
  APPLIES,
  EXTRA,
  morphBox,
  morphMath,
  morphScene,
  morphStroke,
  resample,
} from "../../client/motion/motions.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import { fixedTypeset, manualClock, recordingSurface, standInBlocks } from "./doubles.mjs";
import { classic, mathjax } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const CARDS = read("./fixtures/cards.json");
const MOTIONS = read("./fixtures/scenes/motions.json");
const GHOSTED = read("./fixtures/scenes/ghost.json");
const DESCENT = read("./fixtures/scenes/pattern_descent.json");
const SQUARES = read("./fixtures/scenes/squares.json");
const PATTERNS = ["pattern_descent", "pattern_search", "pattern_flows"];
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const TYPESET = createTypeset(await mathjax());
const FRAME = 1000 / 30;
const SETTLE = 10000;
const { joined, clause, pulse, turned } = MOTIONS.expected;

function plans(scene, n) {
  return scene.steps[n - 1].stages.flat();
}

function plan(scene, verb) {
  return scene.steps.flatMap((step) => step.stages.flat()).find((each) => each.verb === verb);
}

function mount({ real = false, frame = FRAME, data = MOTIONS.scene, scene_id = "motions" } = {}) {
  const surface = recordingSurface();
  const clock = manualClock(frame);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: real ? TYPESET : fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE, d3: D3 },
    ...(real ? {} : { blocks: standInBlocks() }),
  });
  const loaded = runtime.load({ scene_id, version: 1, data });
  return { surface, clock, runtime, loaded };
}

function fired(result) {
  assert.equal(result.outcome, "fired", JSON.stringify(result));
  assert.equal(result.reason, null);
  return result;
}

function close(actual, expected) {
  assert.ok(Math.abs(actual - expected) <= 1e-9, `${actual} is not ${expected}`);
}

function settle(clock, runtime, frame = FRAME, each = () => {}) {
  let report = runtime.probe();
  for (let frames = 0; !report.settled; frames += 1) {
    assert.ok(frames < SETTLE / frame, "the motion never settled");
    clock.advance(frame);
    each();
    report = runtime.probe();
  }
  return report;
}

function settlesAt(clock, runtime, frame, ms) {
  clock.advance(ms - frame);
  assert.equal(runtime.probe().settled, false, `settled before ${ms}`);
  clock.advance(frame);
  const report = runtime.probe();
  assert.equal(report.settled, true, `not settled at ${ms}`);
  return report;
}

function held(surface, owner) {
  return [...surface.records.keys()].filter((id) => id.startsWith(`${owner}:`));
}

function withoutStep(report) {
  const { step, ...rest } = report;
  return rest;
}

test("each motion applies only to the kinds its card lists", () => {
  const cards = Object.entries(CARDS.motions);
  assert.deepEqual(APPLIES, Object.fromEntries(cards.map(([verb, card]) => [verb, card.applies])));
  assert.deepEqual(EXTRA, Object.fromEntries(cards.map(([verb, card]) => [verb, card.extra])));
  assert.deepEqual(
    Object.fromEntries(Object.entries(BLOCKS).map(([kind, block]) => [kind, block.attach])),
    Object.fromEntries(Object.entries(CARDS.blocks).map(([kind, card]) => [kind, card.attach])),
  );
  fired(mount().loaded);
  const data = structuredClone(MOTIONS.scene);
  const pop = data.steps[joined - 1].stages[1].find((each) => each.verb === "pop");
  pop.targets = ["ax"];
  pop.moves = [{ dial: "ax.opacity", to: 1 }];
  const { loaded } = mount({ data });
  assert.equal(loaded.outcome, "dropped");
  assert.equal(loaded.reason, "invalid");
  assert.equal(loaded.report, null);
});

test("joined motions start together, later stages wait, and targets stagger", () => {
  const scene = { scene_id: "motions", version: 1, data: MOTIONS.scene };
  const { compiled } = compileScene(scene, THEME);
  const [[ax, f], [pop]] = MOTIONS.scene.steps[joined - 1].stages;
  assert.deepEqual([ax.verb, f.verb, pop.verb], ["draw", "draw", "pop"]);
  const delay = (dial) => compiled.steps[joined - 1].find((move) => move.dial === dial).delay_ms;
  assert.equal(delay("ax.drawn"), 0);
  assert.equal(delay("f.drawn"), 0);
  const first = Math.max(ax.duration_s, f.duration_s) * 1000;
  const lag = THEME.durations.stagger * pop.duration_s * 1000;
  assert.deepEqual(pop.targets, ["a", "b", "c"]);
  close(delay("a.opacity"), first);
  close(delay("b.opacity"), first + lag);
  close(delay("c.opacity"), first + 2 * lag);

  const frame = 4;
  const { clock, runtime } = mount({ frame });
  fired(runtime.play(joined));
  clock.advance(frame);
  const started = runtime.probe().dials;
  assert.ok(started["ax.drawn"] > 0 && started["f.drawn"] > 0);
  clock.advance(first + lag / 2 - frame);
  const between = runtime.probe().dials;
  assert.ok(between["a.opacity"] > 0);
  assert.equal(between["b.opacity"], 0);
  assert.equal(between["c.opacity"], 0);
  clock.advance(lag);
  const later = runtime.probe().dials;
  assert.ok(later["b.opacity"] > 0);
  assert.equal(later["c.opacity"], 0);
});

test("a clause motion fits the chunk's audio within the speed bounds and ends where it would have", () => {
  const [write] = plans(MOTIONS.scene, clause);
  assert.equal(write.fit, "clause");
  const D = write.duration_s * 1000;
  const frame = 50;
  const untimed = mount({ frame });
  fired(untimed.runtime.show(clause - 1));
  fired(untimed.runtime.play(clause));
  const expected = settlesAt(untimed.clock, untimed.runtime, frame, D);
  const { least, most } = THEME.speed;
  for (const [audio_ms, ms] of [
    [1.5 * D, 1.5 * D],
    [10 * D, D / least],
    [1, D / most],
  ]) {
    const { clock, runtime } = mount({ frame });
    fired(runtime.show(clause - 1));
    fired(runtime.play(clause, { audio_ms }));
    assert.deepEqual(settlesAt(clock, runtime, frame, ms), expected);
  }

  const turn = plan(MOTIONS.scene, "turn");
  assert.deepEqual(turn.targets, ["lr"]);
  assert.equal(turn.fit, "clause");
  const B = turn.duration_s * 1000;
  const base = mount({ frame });
  fired(base.runtime.set("lr", 0.5));
  const set = settlesAt(base.clock, base.runtime, frame, B);
  assert.equal(set.dials.lr, 0.5);
  for (const [audio_ms, ms] of [
    [1.5 * B, 1.5 * B],
    [10 * B, B / least],
    [1, B / most],
  ]) {
    const { clock, runtime } = mount({ frame });
    fired(runtime.set("lr", 0.5, { audio_ms }));
    assert.deepEqual(settlesAt(clock, runtime, frame, ms), set);
  }

  const [first, second] = MOTIONS.scene.steps[turned - 1].stages;
  assert.ok(first.includes(turn));
  const walk = second.find((each) => each.verb === "walk");
  assert.equal(walk.fit, "theme");
  const shifted = Math.max(1.5 * B, ...first.map((each) => each.duration_s * 1000));
  const stretched = mount({ frame });
  fired(stretched.runtime.show(turned - 1));
  fired(stretched.runtime.play(turned, { audio_ms: 1.5 * B }));
  stretched.clock.advance(shifted - frame);
  assert.equal(stretched.runtime.probe().dials.k, 0);
  stretched.clock.advance(2 * frame);
  assert.ok(stretched.runtime.probe().dials.k > 0);
  const end = shifted + Math.max(...second.map((each) => each.duration_s * 1000));
  stretched.clock.advance(end - shifted - 2 * frame);
  assert.equal(stretched.runtime.probe().settled, false);
  stretched.clock.advance(frame);
  const fitted = stretched.runtime.probe();
  assert.equal(fitted.settled, true);
  const plain = mount({ frame });
  fired(plain.runtime.show(turned - 1));
  fired(plain.runtime.play(turned));
  assert.deepEqual(settle(plain.clock, plain.runtime, frame), fitted);

  const { runtime } = mount();
  for (const timing of [{ audio_ms: -1 }, { audio_ms: "slow" }, {}]) {
    const result = runtime.play(1, timing);
    assert.equal(result.outcome, "dropped");
    assert.equal(result.reason, "invalid");
  }
});

function walked(timing, slot) {
  const frame = 50;
  const { clock, runtime, loaded } = mount({ real: true, frame, data: DESCENT.scene });
  fired(loaded);
  fired(runtime.show(2));
  const starts = runtime.probe();
  const xs = starts.dials.d_xs;
  const k = () => runtime.probe().dials.d_k;
  const along = [starts.positions.points.d_p[0]];
  fired(runtime.play(3, timing));
  for (let i = 1; i < xs.length; i += 1) {
    clock.advance(slot / 9);
    assert.ok(k() - (i - 1) < 0.05, `step ${i} leaves ${i - 1} gently`);
    clock.advance((slot * 7) / 9);
    assert.ok(k() > i - 0.05 && k() < i, `step ${i} settles into ${i}`);
    assert.equal(runtime.probe().settled, false);
    clock.advance(slot / 9);
    assert.equal(k(), i);
    along.push(runtime.probe().positions.points.d_p[0]);
  }
  const settled = runtime.probe();
  assert.equal(settled.settled, true);
  const scale = (along.at(-1) - along[0]) / (xs.at(-1) - xs[0]);
  along.forEach((x, i) => assert.ok(Math.abs(x - (along[0] + scale * (xs[i] - xs[0]))) < 0.5));
  return settled;
}

test("a walk eases each dial step in turn and rests on every iterate", () => {
  const walk = plan(DESCENT.scene, "walk");
  assert.deepEqual(walk.targets, ["d_k"]);
  assert.equal(walk.steps, 7);
  close(walk.duration_s, 7 * THEME.durations.step);
  walked(null, (walk.duration_s * 1000) / walk.steps);
});

test("a fitted walk keeps its steps and ends where the walk without timing ends", () => {
  const walk = plan(DESCENT.scene, "walk");
  assert.equal(walk.fit, "clause");
  const D = walk.duration_s * 1000;
  const expected = walked(null, D / walk.steps);
  const { least, most } = THEME.speed;
  for (const [audio_ms, ms] of [
    [1.5 * D, 1.5 * D],
    [10 * D, D / least],
    [1, D / most],
  ]) {
    assert.deepEqual(walked({ audio_ms }, ms / walk.steps), expected);
  }
});

test("a flourish ends where it started and emits no checkpoint", () => {
  const [swell] = plans(MOTIONS.scene, pulse);
  assert.equal(swell.verb, "pulse");
  assert.equal(swell.flourish, true);
  assert.deepEqual(swell.moves, []);
  const { surface, clock, runtime, loaded } = mount({ real: true });
  fired(loaded);
  fired(runtime.show(pulse - 1));
  clock.advance(FRAME);
  const before = structuredClone([...surface.records]);
  assert.ok(held(surface, "eq").length > 0);
  const checkpoints = [];
  runtime.onCheckpoint((checkpoint) => checkpoints.push(checkpoint));
  fired(runtime.play(pulse));
  assert.equal(runtime.probe().settled, false);
  clock.advance((swell.duration_s * 1000) / 2);
  assert.equal(checkpoints.length, 0);
  assert.equal(runtime.probe().settled, false);
  const swollen = held(surface, "eq").filter(
    (id) => JSON.stringify(surface.records.get(id)) !== JSON.stringify(new Map(before).get(id)),
  );
  assert.ok(swollen.length > 0);
  settle(clock, runtime, FRAME, () => {
    if (runtime.probe().settled) return;
    assert.equal(checkpoints.length, 0);
  });
  clock.advance(FRAME);
  assert.equal(checkpoints.length, 1);
  assert.equal(checkpoints[0].step, pulse);
  assert.deepEqual(structuredClone([...surface.records]), before);
});

test("enter motions end fully drawn and write reveals glyphs in order", () => {
  const { surface, clock, runtime, loaded } = mount({ real: true });
  fired(loaded);
  clock.advance(FRAME);
  fired(runtime.play(joined));
  settle(clock, runtime);
  clock.advance(FRAME);
  const strokes = [...surface.records].filter(
    ([id, record]) => record.kind === "stroke" && /^(ax|f):/.test(id),
  );
  assert.ok(strokes.length > 0);
  for (const [id, record] of strokes) assert.equal(record.progress, 1, id);
  const popped = runtime.probe().dials;
  for (const name of ["a", "b", "c"]) {
    assert.ok(held(surface, name).length > 0, name);
    assert.equal(popped[`${name}.opacity`], 1, name);
    for (const id of held(surface, name)) assert.equal(surface.records.get(id).opacity, 1, id);
  }

  const counts = [];
  fired(runtime.play(clause));
  settle(clock, runtime, FRAME, () => {
    const put = held(surface, "eq")
      .filter((id) => /^eq:g:\d+$/.test(id))
      .map((id) => Number(id.slice("eq:g:".length)))
      .sort((x, y) => x - y);
    assert.deepEqual(
      put,
      put.map((_, n) => n),
    );
    counts.push(put.length);
  });
  clock.advance(FRAME);
  const total = held(surface, "eq").filter((id) => /^eq:g:\d+$/.test(id)).length;
  assert.ok(total > 1);
  const tree = MOTIONS.scene.objects.find((object) => object.name === "eq").settings.value.tree;
  const order = TYPESET(tree).glyphs.map((glyph) => glyph.id);
  assert.deepEqual(
    order.map((_, n) => surface.records.get(`eq:g:${n}`)?.id),
    order,
  );
  assert.equal(total, order.length);
  assert.ok(counts.some((count) => count > 0 && count < total));
  assert.deepEqual(
    counts,
    [...counts].sort((x, y) => x - y),
  );

  fired(runtime.show(0));
  clock.advance(FRAME);
  for (const name of ["ax", "f", "a", "b", "c", "eq"]) assert.deepEqual(held(surface, name), []);
});

test("every first-slice pattern plays every step and each step changes the report", () => {
  for (const name of PATTERNS) {
    const fixture = read(`./fixtures/scenes/${name}.json`);
    const { clock, runtime, loaded } = mount({ real: true, data: fixture.scene, scene_id: name });
    fired(loaded);
    let previous = withoutStep(loaded.report);
    for (let n = 1; n <= fixture.scene.steps.length; n += 1) {
      fired(runtime.play(n));
      const report = settle(clock, runtime);
      assert.equal(report.failed, null, `${name} step ${n}`);
      assert.notDeepEqual(withoutStep(report), previous, `${name} step ${n}`);
      previous = withoutStep(report);
    }
  }
});

test("a ghost copy keeps its source's role at a clear opacity apart from the live object", () => {
  const { ghosted } = GHOSTED.expected;
  const [copy, turn] = plans(GHOSTED.scene, ghosted);
  assert.equal(copy.verb, "ghost");
  assert.equal(turn.verb, "turn");
  const { surface, clock, runtime, loaded } = mount({
    real: true,
    data: GHOSTED.scene,
    scene_id: "ghost",
  });
  fired(loaded);
  fired(runtime.show(ghosted - 1));
  clock.advance(FRAME);
  const live = surface.records.get("p:dot");
  assert.equal(live.role, "highlight");
  assert.deepEqual(held(surface, "p"), ["p:dot"]);

  fired(runtime.play(ghosted));
  clock.advance((copy.duration_s * 1000) / 2);
  const halfway = runtime.probe().dials["p.ghost"];
  assert.ok(halfway > 0 && halfway < 1, `${halfway}`);
  const fading = surface.records.get("p:ghost:0").opacity;
  assert.ok(Math.abs(fading - 0.6 * halfway) < 1e-3, `${fading} at ghost ${halfway}`);

  settle(clock, runtime);
  clock.advance(FRAME);
  const ghost = surface.records.get("p:ghost:0");
  const moved = surface.records.get("p:dot");
  assert.deepEqual(held(surface, "p").sort(), ["p:dot", "p:ghost:0"]);
  assert.equal(ghost.kind, "dot");
  assert.equal(ghost.role, live.role);
  assert.equal(ghost.size, live.size);
  assert.equal(ghost.opacity, 0.6);
  assert.equal(moved.opacity, 1);
  assert.deepEqual(ghost.at, live.at);
  assert.ok(moved.at[0] > ghost.at[0] + 100, `${moved.at} ${ghost.at}`);
});

test("transition morphs resample strokes, move matched terms and interpolate boxes", () => {
  assert.deepEqual(resample([[0, 0], [4, 0]], 5), [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]]);
  const line = { kind: "stroke", points: [[0, 0], [4, 0]], opacity: 1, progress: 1 };
  const bent = { ...line, points: [[0, 0], [2, 2], [4, 0]], opacity: 0 };
  const mid = morphStroke(line, bent, 0.5);
  assert.deepEqual(mid.points, [[0, 0], [2, 1], [4, 0]]);
  assert.equal(mid.opacity, 0.5);
  assert.deepEqual(morphStroke(line, bent, 1).points, bent.points);
  assert.deepEqual(morphBox({ x: 0, y: 0, w: 10, h: 10 }, { x: 10, y: 20, w: 30, h: 10 }, 0.5), {
    x: 5,
    y: 10,
    w: 20,
    h: 10,
  });

  const atom = (text) => ({ kind: "atom", text, role: "ident" });
  const from = { kind: "row", items: [atom("a"), atom("b")] };
  const to = { kind: "row", items: [atom("b"), atom("c")] };
  const glyph = (id, x) => ({ kind: "glyph", id, d: "M0 0", x, y: 0, scale: 1, opacity: 1 });
  const old = [
    { id: "eq:g:0", record: glyph("t1", 0) },
    { id: "eq:g:1", record: glyph("t2", 10) },
  ];
  const next = [
    { id: "eq:g:0", record: glyph("t1", 0) },
    { id: "eq:g:1", record: glyph("t2", 10) },
  ];
  const morphed = Object.fromEntries(
    morphMath({ tree: from, records: old }, { tree: to, records: next }, 0.25).map(
      ({ id, record }) => [id, record],
    ),
  );
  assert.deepEqual(Object.keys(morphed).sort(), ["eq:g:0", "eq:g:1", "~eq:g:0"]);
  assert.equal(morphed["eq:g:0"].x, 7.5);
  assert.equal(morphed["eq:g:0"].opacity, 1);
  assert.equal(morphed["~eq:g:0"].opacity, 0.75);
  assert.equal(morphed["eq:g:1"].opacity, 0.25);
});

test("outlines of one point count morph point for point", () => {
  const box = (w) => ({
    kind: "stroke",
    points: [
      [0, 0],
      [w, 0],
      [w, 1],
      [0, 1],
      [0, 0],
    ],
    opacity: 1,
    progress: 1,
  });
  assert.deepEqual(morphStroke(box(10), box(20), 0).points, box(10).points);
  assert.deepEqual(morphStroke(box(10), box(20), 0.5).points, box(15).points);
});

test("a kept record carries the gap it had, not the way its scene moves", () => {
  const still = { opacity: 1, progress: 1 };
  const dot = (x) => ({ kind: "dot", at: [x, 0], opacity: 1 });
  const stroke = (x) => ({ kind: "stroke", points: [[x, 0], [x, 8]], ...still });
  const fill = (x) => ({ kind: "fill", points: [[x, 0], [x, 8], [x + 8, 0]], opacity: 1 });
  const glyph = (x) => ({ kind: "glyph", d: "M0 0", x, y: 2 * x, scale: x, opacity: 1 });
  const morph = (from, to, t, base) => {
    const records = (record) => [{ id: "g:a", record }];
    const held = base === undefined ? {} : { base: records(base) };
    const change = { kept: new Set(["g"]), maths: new Map(), ...held };
    const [{ record }] = morphScene(records(from), records(to), t, change);
    return record;
  };
  for (const shape of [dot, stroke, fill, glyph]) {
    assert.deepEqual(morph(shape(0), shape(30), 0.5, shape(10)), shape(25), shape.name);
    assert.deepEqual(morph(shape(0), shape(30), 0.5), shape(15), shape.name);
    assert.deepEqual(morph(shape(0), shape(10), 0, shape(10)), shape(0), shape.name);
    assert.deepEqual(morph(shape(0), shape(30), 1, shape(10)), shape(30), shape.name);
  }

  const bent = { ...stroke(30), points: [[30, 0], [30, 4], [30, 8]], opacity: 0, progress: 0 };
  const mixed = morph(stroke(0), bent, 0.5, stroke(10));
  assert.deepEqual(mixed.points, [[25, 0], [25, 4], [25, 8]]);
  assert.equal(mixed.opacity, 0.5);
  assert.equal(mixed.progress, 0.5);

  assert.deepEqual(morph(dot(0), dot(30), 0.5, stroke(10)), dot(15));
  assert.deepEqual(morph(stroke(0), dot(30), 0.5, dot(10)), { ...dot(30), opacity: 0.5 });
});

test("an undrawn piece of a kept object rides with the drawn ones", () => {
  const dot = (x, y, opacity = 1) => ({ kind: "dot", at: [x, y], opacity });
  const glyph = (x, y, scale) => ({ kind: "glyph", d: "M0 0", x, y, scale, opacity: 1 });
  const line = (x, progress) => ({
    kind: "stroke",
    points: [[x, 0], [x, 8]],
    opacity: 1,
    progress,
  });
  const ids = (records) => Object.entries(records).map(([id, record]) => ({ id, record }));
  const ride = (from, to, t, id, base = to, maths = new Map()) => {
    const change = { kept: new Set(["r", "s", "eq"]), maths, base: ids(base) };
    return morphScene(ids(from), ids(to), t, change).find((each) => each.id === id).record;
  };

  const one = { "r:a:0": dot(10, 100), "r:a:1": dot(20, 100, 0.8) };
  const low = { "r:a:0": dot(0, 0) };
  assert.deepEqual(ride(low, one, 0, "r:a:1"), dot(10, 0, 0));
  assert.deepEqual(ride(low, one, 0.5, "r:a:1"), dot(15, 50, 0.4));
  assert.deepEqual(ride(low, one, 1, "r:a:1"), dot(20, 100, 0.8));
  const moved = { "r:a:0": dot(40, 100), "r:a:1": dot(50, 100) };
  assert.deepEqual(ride(low, moved, 0.5, "r:a:1", one).at, [45, 50]);

  const apart = { "r:a:0": dot(0, 0), "r:a:1": dot(20, 0) };
  const three = { "r:a:0": dot(50, 100), "r:a:1": dot(60, 100), "r:a:2": dot(70, 101) };
  assert.deepEqual(ride(apart, three, 0, "r:a:2").at, [40, 2]);

  const word = { "r:a:0": glyph(10, 100, 2), "r:a:1": glyph(14, 100, 2) };
  assert.deepEqual(ride({ "r:a:0": glyph(0, 0, 3) }, word, 0, "r:a:1"), {
    ...glyph(6, 0, 3),
    opacity: 0,
  });

  const two = { ...one, "r:b:0": dot(30, 100), "r:b:1": dot(40, 100) };
  const split = { ...low, "r:b:0": dot(30, 500) };
  assert.deepEqual(ride(split, two, 0, "r:a:1").at, [10, 0]);
  assert.deepEqual(ride(split, two, 0, "r:b:1").at, [40, 500]);
  assert.deepEqual(ride(low, two, 0, "r:b:1").at, [30, 0]);

  const beside = { ...one, "s:c": dot(5, 5), "~t:c": dot(6, 6), "t:c": dot(7, 7) };
  assert.deepEqual(ride(low, beside, 0, "s:c").at, [-5, -95]);
  for (const t of [0, 0.5, 1]) {
    assert.deepEqual(ride(low, beside, t, "t:c"), dot(7, 7, t));
    assert.deepEqual(ride({}, one, t, "r:a:0"), dot(10, 100, t));
  }

  const strokes = { "r:a:0": line(10, 1), "r:a:1": line(20, 0.4) };
  const ended = { "r:a:0": line(10, 1), "r:a:1": line(20, 1) };
  const drawing = ride({ "r:a:0": line(0, 1) }, strokes, 0.5, "r:a:1", ended);
  assert.deepEqual(drawing, { ...line(15, 0.4), opacity: 0.5 });

  const tree = { kind: "atom", role: "ident", text: "x" };
  const known = new Map([["eq", [tree, tree]]]);
  const sums = { ...one, "eq:g:0": glyph(3, 4, 1), "eq:bar": dot(8, 9) };
  assert.deepEqual(ride(low, sums, 0.5, "eq:bar", sums, known), dot(8, 9, 0.5));
});

test("a kept equation glides on from a frame caught partway through a change", () => {
  const atom = (text, role = "ident") => ({ kind: "atom", role, text });
  const power = (base, sup) => ({ kind: "scripts", base: atom(base), sub: null, sup: atom(sup) });
  const equation = (scene_id, items) => {
    const data = structuredClone(SQUARES.scene);
    data.objects[0].settings.value.tree = { kind: "row", items };
    return { scene_id, version: 1, data };
  };
  const start = equation("start", [atom("p"), atom("+", "op"), atom("q")]);
  const { surface, clock, runtime, loaded } = mount({ real: true, ...start });
  fired(loaded);
  const glyphs = () => [...surface.records.values()].filter((record) => record.kind === "glyph");
  fired(runtime.show(1));
  clock.advance(FRAME);
  const middle = equation("middle", [atom("p"), atom("=", "op"), power("x", "q")]);
  fired(runtime.transition(middle, ["eq"], 1));
  clock.advance((THEME.durations.change * 1000) / 2);
  const drawn = glyphs();
  assert.ok(drawn.some(({ opacity }) => opacity > 0.1 && opacity < 0.9));
  const last = equation("last", [power("x", "q"), atom("+", "op"), atom("p")]);
  fired(runtime.transition(last, ["eq"], 1));
  const calls = surface.calls.length;
  clock.advance(FRAME);
  const puts = surface.calls.slice(calls).flatMap(([op, id]) => (op === "put" ? [id] : []));
  assert.equal(new Set(puts).size, puts.length, `one frame put an id twice: ${puts}`);
  const next = glyphs();
  // Two typesettings of one glyph can round a baked-in offset differently in the last place.
  const numbers = (d) => d.match(/[A-Za-z]|-?[\d.]+/g);
  const outline = (a, b) => {
    const [ours, theirs] = [numbers(a), numbers(b)];
    return (
      ours.length === theirs.length &&
      ours.every((each, i) =>
        /[A-Za-z]/.test(each) ? each === theirs[i] : Math.abs(each - theirs[i]) <= 0.1,
      )
    );
  };
  const kin = (a, b) =>
    outline(a.d, b.d) &&
    Math.hypot(a.x - b.x, a.y - b.y) <= 0.5 &&
    Math.abs(a.opacity - b.opacity) <= 0.05;
  for (const glyph of drawn) {
    const after = next.some((each) => kin(each, glyph));
    assert.ok(after, `${glyph.id} at ${glyph.x}, ${glyph.y}, ${glyph.opacity} lost its place`);
  }
  for (const glyph of next.filter(({ opacity }) => opacity > 0.05)) {
    const before = drawn.some((each) => kin(each, glyph));
    assert.ok(before, `${glyph.id} at ${glyph.x}, ${glyph.y}, ${glyph.opacity} came from nothing`);
  }
});
