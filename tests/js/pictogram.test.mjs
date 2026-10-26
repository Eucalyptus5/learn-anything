import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/pictogram.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { icons: ICONS } = FIXTURE.expected;
const ROLES = ["accent", "primary", "warning", "muted"];

function mount(scene = FIXTURE.scene, labels = createLabelSolver({ theme: THEME })) {
  const clock = manualClock(FRAME);
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels,
    libs: {},
  });
  const loaded = runtime.load({ scene_id: "pictogram", version: 1, data: scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded).slice(0, 400));
  return { clock, runtime, surface };
}

function settled({ clock, runtime }, fired, frame = () => {}) {
  assert.equal(fired.outcome, "fired", JSON.stringify(fired).slice(0, 400));
  let report = runtime.probe();
  for (let frames = 0; !report.settled; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    clock.advance(FRAME);
    report = runtime.probe();
    frame();
  }
  return report;
}

function playedTo(n, scene = FIXTURE.scene) {
  const mounted = mount(scene);
  let report = null;
  for (let step = 1; step <= n; step += 1) report = settled(mounted, mounted.runtime.play(step));
  return { ...report, surface: mounted.surface };
}

function shownAt(n, scene = FIXTURE.scene) {
  const { clock, runtime, surface } = mount(scene);
  const shown = runtime.show(n);
  assert.equal(shown.outcome, "fired", JSON.stringify(shown).slice(0, 400));
  clock.advance(FRAME);
  return { ...shown.report, surface };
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

// Icons by their place in the grid, each with the records drawn for it.
function iconsOf(surface, name) {
  const icons = new Map();
  for (const [id, record] of surface.records) {
    const found = id.match(new RegExp(`^${name}:icon:(\\d+):`));
    if (found === null) continue;
    const at = Number(found[1]);
    icons.set(at, [...(icons.get(at) ?? []), record]);
  }
  return icons;
}

function whole(icons, size) {
  for (const [at, records] of icons) {
    assert.equal(records.length, size, `icon ${at} is drawn in part`);
    for (const record of records) {
      assert.ok(record.opacity > 0, `icon ${at} is faded out`);
      if (record.kind === "stroke") assert.equal(record.progress, 1, `icon ${at} is half drawn`);
    }
  }
}

// The jar of the card's walk: one group whose count is a dial k from 3 to 5, walked in step 2.
function walkedJar() {
  const scene = structuredClone(FIXTURE.scene);
  const crowd = scene.objects.find((object) => object.name === "crowd");
  const k = { kind: "ref", name: "k", index: null };
  const coins = { kind: "tuple", items: [{ kind: "ref", name: "coins", index: null }, k] };
  crowd.settings = {
    items: { kind: "list", items: [coins] },
    icon: { ...crowd.settings.icon, text: "coin" },
    counts: { kind: "expr", tree: { kind: "name", id: "k" }, params: [] },
  };
  scene.objects = [crowd];
  const dial = { name: "k", value: 3, low: 3, high: 5, by: 1, live: false, owner: null };
  scene.dials = [dial, ...scene.dials.filter((each) => each.owner === "crowd")];
  const walk = {
    verb: "walk",
    family: "change",
    targets: ["k"],
    moves: [{ dial: "k", to: 5 }],
    flourish: false,
    fit: "theme",
    duration_s: 1.8,
    ease: "standard",
    steps: 2,
    line: 4,
  };
  scene.steps = [scene.steps[0], { n: 2, stages: [[walk]] }];
  const at = (k, drawn) => ({ k, "crowd.drawn": drawn, "crowd.opacity": 1, "crowd.highlight": 0 });
  scene.snapshots = [at(3, 0), at(3, 1), at(5, 1)];
  return scene;
}

test("show of each step restores what playing up to it leaves", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const shown = shownAt(n);
    within(shown.dials, played.dials, `step ${n} dials`);
    within(shown.positions, played.positions, `step ${n} positions`);
    within(shown.objects, played.objects, `step ${n} objects`);
    within(shown.labels, played.labels, `step ${n} labels`);
  }
});

test("a group's count change adds or removes whole icons", () => {
  const scene = walkedJar();
  for (const [n, count] of [
    [1, 3],
    [2, 5],
  ]) {
    for (const report of [shownAt(n, scene), playedTo(n, scene)]) {
      const icons = iconsOf(report.surface, "crowd");
      assert.deepEqual([...icons.keys()].sort(), [...Array(count).keys()], `step ${n}`);
      whole(icons, 2);
    }
  }
  const mounted = mount(scene);
  settled(mounted, mounted.runtime.play(1));
  const seen = new Set();
  settled(mounted, mounted.runtime.play(2), () => {
    const icons = iconsOf(mounted.surface, "crowd");
    seen.add(icons.size);
    whole(icons, 2);
  });
  assert.deepEqual([...seen].sort(), [3, 4, 5]);
});

test("groups fill one grid row by row in item order, each its own colour and part", () => {
  for (const report of [shownAt(STEPS), playedTo(STEPS)]) {
    for (const [name, groups] of Object.entries(ICONS)) {
      const icons = iconsOf(report.surface, name);
      const counts = groups.map(([, count]) => count);
      assert.equal(icons.size, counts.reduce((sum, count) => sum + count, 0));
      whole(icons, 3);
      const parts = report.objects.filter((object) => object.name.startsWith(`${name}.`));
      assert.deepEqual(
        parts.map((part) => [part.name, part.kind]),
        groups.map(([group]) => [`${name}.${group}`, "group"]),
      );
      let first = 0;
      groups.forEach(([group], g) => {
        const own = [...icons.keys()].filter((at) => icons.get(at)[0].role === ROLES[g]);
        const expected = [...Array(counts[g]).keys()].map((at) => first + at);
        assert.deepEqual(own.sort((a, b) => a - b), expected, group);
        first += counts[g];
      });
      const [owner] = report.objects.filter((object) => object.name === name);
      for (const part of parts) {
        assert.ok(part.box.x >= owner.box.x - TOLERANCE, `${part.name} left`);
        assert.ok(part.box.y >= owner.box.y - TOLERANCE, `${part.name} top`);
        assert.ok(part.box.x + part.box.w <= owner.box.x + owner.box.w + TOLERANCE, part.name);
        assert.ok(part.box.y + part.box.h <= owner.box.y + owner.box.h + TOLERANCE, part.name);
      }
    }
  }
});

test("draw brings the icons in one by one in reading order", () => {
  const mounted = mount();
  const shown = [];
  settled(mounted, mounted.runtime.play(1), () => {
    const icons = iconsOf(mounted.surface, "crowd");
    shown.push(icons.size);
    assert.deepEqual([...icons.keys()].sort((a, b) => a - b), [...Array(icons.size).keys()]);
  });
  assert.ok(shown.every((size, n) => n === 0 || size >= shown[n - 1]), shown.join());
  assert.ok(new Set(shown).size > 2, shown.join());
  assert.equal(shown.at(-1), 100);
});

function inkedBox(records) {
  const points = [];
  for (const { x, y, scale, d } of records) {
    let at = [0, 0];
    for (const [, command, args] of d.matchAll(/([MLHV])([^MLHVZ]*)/g)) {
      const [a, b] = args.trim().split(/[\s,]+/).map(Number);
      if (command === "H") at = [a, at[1]];
      else if (command === "V") at = [at[0], a];
      else at = [a, b];
      points.push([x + scale * at[0], y + scale * at[1]]);
    }
  }
  const [xs, ys] = [points.map(([x]) => x), points.map(([, y]) => y)];
  const [left, top] = [Math.min(...xs), Math.min(...ys)];
  return { x: left, y: top, w: Math.max(...xs) - left, h: Math.max(...ys) - top };
}

test("each legend entry reaches the labels as text, around its own words", () => {
  const solver = createLabelSolver({ theme: THEME });
  let texts = null;
  const labels = {
    calls: solver.calls,
    solve(items, obstacles, lines) {
      texts = obstacles.filter(({ name }) => name.startsWith("crowd."));
      return solver.solve(items, obstacles, lines);
    },
  };
  const { clock, runtime, surface } = mount(FIXTURE.scene, labels);
  runtime.show(STEPS);
  clock.advance(FRAME);
  const words = new Map();
  for (const [id, record] of surface.records) {
    const found = id.match(/^crowd:caption:(\d+):/);
    if (found !== null) words.set(found[1], [...(words.get(found[1]) ?? []), record]);
  }
  assert.equal(words.size, 3);
  assert.equal(texts.length, words.size);
  [...words.values()].forEach((records, n) => {
    const ink = inkedBox(records);
    const { box, keep } = texts[n];
    assert.equal(keep, "text");
    within(box, ink, `entry ${n}`);
  });
});
