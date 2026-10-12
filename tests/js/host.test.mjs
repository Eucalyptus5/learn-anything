import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { liveClock } from "../../client/motion/clock.mjs";
import { mountRuntime } from "../../client/motion/host.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";
import { classic } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const DIALS = read("./fixtures/scenes/dials.json");
const SQUARES = read("./fixtures/scenes/squares.json");
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const FRAME = 50;
const SCENE = { scene_id: "dials", version: 1, data: DIALS.scene };
const ATOM = { kind: "atom", role: "ident", text: "x" };
const WIDE = { kind: "tex", tree: { kind: "row", items: Array.from({ length: 40 }, () => ATOM) } };
const EXTRA = {
  extra: { ...SQUARES.scene.objects[0], name: "extra", settings: { value: WIDE } },
};
const OPTIONS = { clock: "manual", theme: THEME, scheme: "light" };

function fakeWindow() {
  const cancelled = [];
  return {
    cancelled,
    requestAnimationFrame: () => 7,
    cancelAnimationFrame: (handle) => cancelled.push(handle),
    performance: { now: () => 0 },
  };
}

function doubles(clock = manualClock(FRAME)) {
  const made = {
    surface: recordingSurface(),
    clock,
    typeset: fixedTypeset(),
    libs: { d3: D3, dagre: DAGRE },
    canvas: {
      removed: false,
      remove() {
        this.removed = true;
      },
    },
  };
  const seen = [];
  const parts = async (container, options) => {
    seen.push([container, options]);
    return made;
  };
  return { made, seen, parts };
}

function presents(surface) {
  return surface.calls.filter(([op]) => op === "present").length;
}

test("command resolves to a fired or failed command's report and an error when dropped", async () => {
  const { seen, parts } = doubles();
  const container = {};
  const runtime = mountRuntime(container, OPTIONS, parts);
  const loading = runtime.command("load", { scene: SCENE });
  const showing = runtime.command("show", { step: 1 });
  assert.ok(loading instanceof Promise);
  const [loaded, shown] = await Promise.all([loading, showing]);
  assert.deepEqual(seen, [[container, OPTIONS]]);
  assert.equal(loaded.step, 0);
  assert.equal(loaded.failed, null);
  assert.equal(shown.step, 1);
  assert.deepEqual(await runtime.command("show", { step: 99 }), { error: "range" });
  assert.deepEqual(await runtime.command("nope", {}), { error: "invalid" });
  const refused = await runtime.command("draw", { additions: EXTRA });
  assert.equal(refused.failed, "layout: no room for extra in stage");
  assert.equal(refused.step, 1);
});

test("on a manual clock tick advances motion and probe resolves to the report", async () => {
  const { parts } = doubles();
  const runtime = mountRuntime({}, OPTIONS, parts);
  await runtime.command("load", { scene: SCENE });
  await runtime.command("play", { step: 1 });
  assert.equal(await runtime.tick(500), null);
  const middle = await runtime.probe();
  assert.equal(middle.settled, false);
  assert.ok(middle.progress > 0 && middle.progress < 1);
  assert.equal(await runtime.tick(5000), null);
  const end = await runtime.probe();
  assert.equal(end.settled, true);
  assert.equal(end.dials.lr, DIALS.expected.snapshots[1].lr);
});

test("on a live clock tick and probe are refused and change nothing", async () => {
  const win = fakeWindow();
  const { made, parts } = doubles(liveClock(win));
  const runtime = mountRuntime({}, { ...OPTIONS, clock: "live" }, parts);
  const loaded = await runtime.command("load", { scene: SCENE });
  const calls = made.surface.calls.length;
  assert.deepEqual(await runtime.tick(100), { error: "invalid" });
  assert.deepEqual(await runtime.probe(), { error: "invalid" });
  assert.equal(made.surface.calls.length, calls);
  assert.deepEqual(await runtime.command("show", { step: 0 }), loaded);
  await runtime.dispose();
});

test("dispose stops the clock's frames and removes the canvas", async () => {
  const { made, parts } = doubles();
  const runtime = mountRuntime({}, OPTIONS, parts);
  await runtime.command("load", { scene: SCENE });
  await runtime.command("play", { step: 1 });
  await runtime.tick(FRAME);
  const before = presents(made.surface);
  assert.ok(before > 0);
  assert.equal(await runtime.dispose(), undefined);
  made.clock.advance(5000);
  assert.equal(presents(made.surface), before);
  assert.equal(made.canvas.removed, true);

  const win = fakeWindow();
  const live = doubles(liveClock(win));
  await mountRuntime({}, { ...OPTIONS, clock: "live" }, live.parts).dispose();
  assert.deepEqual(win.cancelled, [7]);
  assert.equal(live.made.canvas.removed, true);
});

test("host.mjs touches no browser global at import", async () => {
  const touched = [];
  const names = ["window", "document", "devicePixelRatio", "MathJax", "requestAnimationFrame"];
  const saved = names.map((name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)]);
  for (const name of names) {
    Object.defineProperty(globalThis, name, {
      configurable: true,
      get() {
        touched.push(name);
        return undefined;
      },
    });
  }
  try {
    const fresh = await import(new URL("../../client/motion/host.mjs?fresh", import.meta.url));
    assert.equal(typeof fresh.mountRuntime, "function");
    assert.equal(typeof fresh.realParts, "function");
  } finally {
    for (const [name, descriptor] of saved) {
      if (descriptor === undefined) delete globalThis[name];
      else Object.defineProperty(globalThis, name, descriptor);
    }
  }
  assert.deepEqual(touched, []);
});
