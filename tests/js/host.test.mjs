import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";

import { liveClock } from "../../client/motion/clock.mjs";
import { mountRuntime, rangeLoader } from "../../client/motion/host.mjs";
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

function standInDocument() {
  const appended = [];
  return {
    appended,
    head: { append: (node) => appended.push(node) },
    createElement(tag) {
      const listeners = {};
      return {
        tag,
        addEventListener(type, callback) {
          listeners[type] = callback;
        },
        fire: (type) => listeners[type](),
      };
    },
  };
}

test("the range loader answers only the two vendored ranges, each by its literal path", async () => {
  const doc = standInDocument();
  const load = rangeLoader(doc);
  let answered = null;
  const pending = load("/root/mathjax/svg/dynamic/double-struck.js").then((value) => {
    answered = value;
  });
  assert.equal(doc.appended.length, 1);
  const [script] = doc.appended;
  assert.equal(script.tag, "script");
  assert.equal(script.src, "/vendor/mathjax/svg/dynamic/double-struck.js");
  assert.equal(script.async, false);
  await Promise.resolve();
  assert.equal(answered, null);
  script.fire("load");
  await pending;
  assert.deepEqual(answered, {});

  const second = load("[mathjax]/svg/dynamic/script.js");
  assert.equal(doc.appended[1].src, "/vendor/mathjax/svg/dynamic/script.js");
  doc.appended[1].fire("load");
  assert.deepEqual(await second, {});

  for (const path of [
    "/root/mathjax/output/svg/fonts/tex.js",
    "svg/dynamic/script.js.map",
    "https://example.com/svg/dynamic/script.jsx",
    "",
  ]) {
    await assert.rejects(load(path), /is not a vendored range/, path);
  }
  assert.equal(doc.appended.length, 2);

  const failing = load("svg/dynamic/script.js");
  doc.appended[2].fire("error");
  await assert.rejects(failing, /did not load/);
});

test("host.mjs and its imports touch no browser global at import", () => {
  const names = ["window", "document", "devicePixelRatio", "MathJax", "requestAnimationFrame"];
  const host = new URL("../../client/motion/host.mjs", import.meta.url).href;
  const source = `
    const touched = [];
    for (const name of ${JSON.stringify(names)}) {
      Object.defineProperty(globalThis, name, {
        configurable: true,
        get() {
          touched.push(name);
          return undefined;
        },
      });
    }
    const host = await import(${JSON.stringify(host)});
    console.log(JSON.stringify({ touched, exports: Object.keys(host).sort() }));
  `;
  const output = execFileSync(process.execPath, ["--input-type=module", "-e", source], {
    encoding: "utf8",
  });
  assert.deepEqual(JSON.parse(output), {
    touched: [],
    exports: ["mountRuntime", "rangeLoader", "realParts"],
  });
});
