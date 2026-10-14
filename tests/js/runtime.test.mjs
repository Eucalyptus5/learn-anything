import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { liveClock } from "../../client/motion/clock.mjs";
import { easer } from "../../client/motion/ease.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import {
  creepingClock,
  fixedTypeset,
  manualClock,
  recordingSurface,
  standInBlocks,
} from "./doubles.mjs";
import { classic } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const DIALS = read("./fixtures/scenes/dials.json");
const DESCENT = read("./fixtures/scenes/descent.json");
const ZOOMED = read("./fixtures/scenes/zoomed.json");
const DAGRE = classic("dagre.min.js", "dagre");
const { snapshots } = DIALS.scene;
const FRAME = 1000 / 30;
const ease = easer(THEME);
const TURN = DIALS.scene.steps
  .flatMap((step) => step.stages.flat())
  .find((plan) => plan.verb === "turn");
const T = TURN.duration_s * 1000;
const MIDPOINT = 0.1 + 0.3 * ease(TURN.ease, 0.5);

function mount(theme = THEME) {
  const surface = recordingSurface();
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme,
    blocks: standInBlocks(),
  });
  return { surface, clock, runtime };
}

function loaded(data = DIALS.scene, theme = THEME) {
  const mounted = mount(theme);
  fired(mounted.runtime.load({ scene_id: "dials", version: 1, data }));
  return mounted;
}

function fired(result) {
  assert.equal(result.outcome, "fired", JSON.stringify(result));
  assert.equal(result.reason, null);
  return result;
}

function dropped(result, reason) {
  assert.equal(result.outcome, "dropped", JSON.stringify(result));
  assert.equal(result.reason, reason);
  assert.equal(result.report, null);
  return result;
}

function close(actual, expected) {
  assert.ok(Math.abs(actual - expected) <= 5e-4 + 1e-9, `${actual} is not ${expected}`);
}

function near(actual, expected) {
  assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort());
  for (const [name, want] of Object.entries(expected)) {
    const got = actual[name];
    if (!Array.isArray(want)) {
      close(got, want);
      continue;
    }
    assert.equal(got.length, want.length, name);
    want.forEach((w, i) => close(got[i], w));
  }
}

function presents(surface) {
  return surface.calls.filter(([op]) => op === "present").length;
}

function moved(n) {
  return new Set(
    DIALS.scene.steps[n - 1].stages.flat().flatMap((plan) => plan.moves.map((m) => m.dial)),
  );
}

test("a load fires at step zero and reports snapshot zero", () => {
  const { runtime } = mount();
  const result = fired(runtime.load({ scene_id: "dials", version: 1, data: DIALS.scene }));
  assert.deepEqual(result.position, { scene_id: "dials", version: 1, step: 0, revision: 0 });
  assert.deepEqual(result.report.dials, snapshots[0]);
  assert.equal(result.report.dials["ax.drawn"], 0);
  assert.equal(result.report.step, 0);
  assert.equal(result.report.settled, true);
  assert.equal(result.report.progress, 1);
  assert.equal(result.report.failed, null);
});

test("a play moves only its step's dials with the scene's easing", () => {
  const { clock, runtime } = loaded();
  fired(runtime.play(1));
  clock.advance(T / 2);
  const middle = runtime.probe();
  close(middle.dials.lr, MIDPOINT);
  assert.equal(middle.dials.h, 2);
  assert.deepEqual(middle.dials.p, [0, 0]);
  for (const name of Object.keys(snapshots[0]).filter((name) => !moved(1).has(name))) {
    assert.deepEqual(middle.dials[name], snapshots[0][name], name);
  }
  assert.equal(middle.settled, false);
  clock.advance(T);
  assert.deepEqual(runtime.probe().dials, snapshots[1]);
  fired(runtime.play(2));
  clock.advance(T + FRAME);
  const second = runtime.probe();
  assert.equal(second.settled, true);
  assert.equal(second.dials.lr, 0.4);
  assert.deepEqual(second.dials, snapshots[2]);
  fired(runtime.set("lr", 0.7));
  clock.advance(T + FRAME);
  fired(runtime.play(3));
  clock.advance(T + FRAME);
  assert.deepEqual(runtime.probe().dials, { ...snapshots[3], lr: 0.7 });
});

test("a set moves a live dial and refuses the rest", () => {
  const { clock, runtime } = loaded();
  fired(runtime.set("lr", 0.6));
  clock.advance(T / 2);
  const middle = runtime.probe();
  close(middle.dials.lr, 0.1 + 0.5 * ease(TURN.ease, 0.5));
  assert.equal(middle.settled, false);
  clock.advance(T / 2);
  const end = runtime.probe();
  assert.equal(end.dials.lr, 0.6);
  assert.equal(end.settled, true);
  dropped(runtime.set("h", 1), "invalid");
  dropped(runtime.set("lr", 1.5), "range");
  assert.equal(runtime.probe().dials.lr, 0.6);
});

test("show jumps to a snapshot and a probe agrees", () => {
  const { clock, runtime } = loaded();
  clock.advance(100);
  const shown = fired(runtime.show(3));
  assert.deepEqual(shown.report.dials, snapshots[3]);
  assert.equal(shown.report.step, 3);
  assert.deepEqual(runtime.probe(), shown.report);
});

test("pause freezes motion and resume continues from the same progress", () => {
  const { clock, surface, runtime } = loaded();
  fired(runtime.play(1));
  clock.advance(T / 4);
  runtime.pause();
  const before = presents(surface);
  const first = runtime.probe();
  clock.advance(5000);
  assert.deepEqual(runtime.probe(), first);
  assert.equal(presents(surface), before);
  runtime.resume();
  clock.advance(T / 4);
  const unpaused = loaded();
  fired(unpaused.runtime.play(1));
  unpaused.clock.advance(T / 2);
  close(runtime.probe().dials.lr, unpaused.runtime.probe().dials.lr);
  near(runtime.probe().dials, unpaused.runtime.probe().dials);
  assert.ok(presents(surface) > before);
});

test("present runs once per frame while motion runs and never while idle", () => {
  const { clock, surface, runtime } = loaded();
  fired(runtime.play(1));
  clock.advance(T + 200);
  let running = 0;
  while ((running + 1) * FRAME < T) running += 1;
  assert.equal(presents(surface), running + 1);
  const idle = presents(surface);
  clock.advance(1000);
  assert.equal(presents(surface), idle);
});

test("durations and easings come only from the data", () => {
  const slow = structuredClone(DIALS.scene);
  for (const plan of slow.steps.flatMap((step) => step.stages.flat())) plan.duration_s *= 2;
  const doubled = loaded(slow);
  fired(doubled.runtime.play(1));
  doubled.clock.advance(T / 2);
  assert.ok(Math.abs(doubled.runtime.probe().dials.lr - MIDPOINT) > 1e-3);
  doubled.clock.advance(T / 2);
  close(doubled.runtime.probe().dials.lr, MIDPOINT);

  const flat = structuredClone(THEME);
  flat.easings[TURN.ease] = [0, 0, 1, 1];
  const linear = loaded(DIALS.scene, flat);
  fired(linear.runtime.play(1));
  linear.clock.advance(T / 2);
  const lr = linear.runtime.probe().dials.lr;
  assert.ok(Math.abs(lr - MIDPOINT) > 1e-3);
  assert.ok(Math.abs(lr - 0.25) <= 1e-6);
});

test("a stamped command with a stale revision is dropped and draws nothing", () => {
  const { clock, surface, runtime } = mount();
  fired(runtime.attach(1));
  fired(runtime.load({ scene_id: "dials", version: 1, data: DIALS.scene }));
  clock.advance(1000);
  const calls = surface.calls.length;
  const stamp = { epoch: 1, scene_id: "dials", revision: 9 };
  dropped(runtime.command("play", { step: 1 }, stamp), "stale_revision");
  clock.advance(1000);
  assert.equal(surface.calls.length, calls);
  assert.deepEqual(runtime.probe().dials, snapshots[0]);
});

test("a settle presents once more and then checkpoints", () => {
  const { clock, surface, runtime } = loaded();
  const checkpoints = [];
  runtime.onCheckpoint((checkpoint) => checkpoints.push([presents(surface), checkpoint]));
  clock.advance(FRAME);
  assert.equal(checkpoints.length, 1);
  fired(runtime.play(1));
  clock.advance(T / 2);
  assert.equal(checkpoints.length, 1);
  clock.advance(T);
  assert.equal(checkpoints.length, 2);
  const [count, checkpoint] = checkpoints[1];
  assert.equal(count, presents(surface));
  assert.equal(checkpoint.step, 1);
  assert.deepEqual(checkpoint.dials, snapshots[1]);
});

test("a manual clock steps whole frames and carries the remainder", () => {
  const clock = manualClock(10);
  const frames = [];
  const stop = clock.onFrame((now) => frames.push(now));
  clock.advance(25);
  assert.deepEqual(frames, [10, 20]);
  assert.equal(clock.now(), 20);
  clock.advance(5);
  assert.deepEqual(frames, [10, 20, 30]);
  stop();
  clock.advance(100);
  assert.equal(frames.length, 3);
  assert.equal(clock.now(), 130);
});

test("tick and probe are refused on a live clock and an unknown op is invalid", () => {
  const win = {
    requestAnimationFrame: () => 0,
    cancelAnimationFrame: () => {},
    performance: { now: () => 0 },
  };
  const clock = liveClock(win);
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    blocks: standInBlocks(),
  });
  dropped(runtime.command("tick", { ms: 100 }, null), "invalid");
  dropped(runtime.command("probe", {}, null), "invalid");
  dropped(runtime.command("toString", {}, null), "invalid");
  dropped(runtime.command("eval", {}, null), "invalid");
  clock.stop();

  const manual = mount();
  fired(manual.runtime.load({ scene_id: "dials", version: 1, data: DIALS.scene }));
  fired(manual.runtime.play(1));
  const ticked = fired(manual.runtime.command("tick", { ms: T * 2 }, null));
  assert.deepEqual(ticked.report.dials, snapshots[1]);
  assert.deepEqual(fired(manual.runtime.command("probe", {}, null)).report, ticked.report);
});

function crept(scene_id, data) {
  const clock = creepingClock();
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE },
  });
  fired(runtime.load({ scene_id, version: 1, data }));
  return { clock, runtime };
}

function boxOf(report, name) {
  return report.objects.find((object) => object.name === name).box;
}

test("a play answers with a report when the clock moves inside the command", () => {
  const { clock, runtime } = crept("descent", DESCENT.scene);
  fired(runtime.show(1));
  clock.creep = true;
  const played = fired(runtime.play(2));
  assert.notEqual(played.report, null);
  assert.ok(played.report.progress < 1, JSON.stringify(played.report.progress));
});

test("a later play eases from the layout shown when it fired", () => {
  const { clock, runtime } = crept("zoomed", ZOOMED.scene);
  fired(runtime.play(1));
  clock.run(5000);
  fired(runtime.play(2));
  clock.run(5000);
  const zoomed = boxOf(fired(runtime.sync()).report, "g");
  clock.creep = true;
  const eased = boxOf(fired(runtime.play(3)).report, "g");
  for (const side of ["x", "y", "w", "h"]) {
    const off = `${side}: ${eased[side]} is not ${zoomed[side]}`;
    assert.ok(Math.abs(eased[side] - zoomed[side]) <= 1, off);
  }
});

test("a scheme command re-presents in the other colours and leaves the book as it was", () => {
  const { clock, surface, runtime } = loaded();
  const played = fired(runtime.play(1));
  clock.advance(T / 2);
  const before = runtime.probe();
  const calls = surface.calls.length;
  const changed = fired(runtime.command("scheme", { scheme: "dark" }, null));
  assert.deepEqual(surface.calls.slice(calls), [["scheme", "dark"], ["present"]]);
  assert.deepEqual(changed.position, played.position);
  assert.deepEqual(changed.report, before);
  assert.deepEqual(runtime.probe(), before);
  clock.advance(T);
  assert.deepEqual(runtime.probe().dials, snapshots[1]);
  assert.deepEqual(fired(runtime.command("sync", {}, null)).position, played.position);
});
