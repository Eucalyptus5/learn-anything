import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, inkedBox, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const VENN = read("./fixtures/scenes/venn.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const GAP = THEME.spacing[0];
const HALF = THEME.widths.regular / 2;
// A probe reports each dial rounded to three places.
const ROUNDED = 1e-3;

function mount(frame) {
  const surface = recordingSurface();
  const clock = manualClock(frame);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: {},
    blocks: BLOCKS,
  });
  return { surface, clock, runtime };
}

function fired(result) {
  assert.equal(result.outcome, "fired", JSON.stringify(result).slice(0, 400));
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

function loaded(data = VENN.scene, frame = FRAME) {
  const mounted = mount(frame);
  fired(mounted.runtime.load({ scene_id: "venn", version: 1, data }));
  return mounted;
}

function ref(name) {
  return { index: null, kind: "ref", name };
}

// The fixture with a third set, birds, and every region the three sets make.
function threeSets() {
  const data = structuredClone(VENN.scene);
  const pets = data.objects.find((object) => object.name === "pets");
  pets.settings.nodes.items.push(ref("birds"));
  const regions = [["cats"], ["dogs"], ["birds"], ["cats", "dogs"], ["cats", "birds"]];
  regions.push(["dogs", "birds"], ["cats", "dogs", "birds"]);
  pets.settings.items.items = regions.map((members, n) => ({
    kind: "tuple",
    items: [
      members.length === 1 ? ref(members[0]) : { kind: "tuple", items: members.map(ref) },
      { kind: "number", value: n + 1 },
    ],
  }));
  const sets = ["cats", "dogs", "birds"];
  return { data, members: regions.map((each) => each.map((set) => sets.indexOf(set))) };
}

function circles(surface) {
  return [...surface.records.entries()]
    .filter(([id]) => /^pets:ring:\d+$/.test(id))
    .sort(([a], [b]) => Number(a.split(":")[2]) - Number(b.split(":")[2]))
    .map(([, record]) => {
      const xs = record.points.map(([x]) => x);
      const ys = record.points.map(([, y]) => y);
      const centre = [
        (Math.min(...xs) + Math.max(...xs)) / 2,
        (Math.min(...ys) + Math.max(...ys)) / 2,
      ];
      return { centre, r: (Math.max(...xs) - Math.min(...xs)) / 2, record };
    });
}

function glyphs(surface, prefix) {
  return [...surface.records.entries()]
    .filter(([id, record]) => id.startsWith(prefix) && record.kind === "glyph")
    .filter(([, record]) => record.opacity > 0)
    .map(([, record]) => record);
}

// Every corner and edge middle of a text's ink lies inside exactly its own circles, at least the
// gap clear of each rim's ink.
function holdsExactly(box, rings, members) {
  for (const sx of [0, 0.5, 1]) {
    for (const sy of [0, 0.5, 1]) {
      const at = [box.x + sx * box.w, box.y + sy * box.h];
      rings.forEach(({ centre, r }, i) => {
        const distance = Math.hypot(at[0] - centre[0], at[1] - centre[1]);
        if (members.includes(i)) assert.ok(distance <= r - HALF - GAP, `${at} in circle ${i}`);
        else assert.ok(distance >= r + HALF + GAP, `${at} outside circle ${i}`);
      });
    }
  }
}

test("show of each venn step equals playing up to it, dials and positions alike", () => {
  const shown = loaded();
  const played = loaded();
  for (let n = 1; n <= VENN.scene.steps.length; n += 1) {
    fired(played.runtime.play(n));
    const end = settle(played.clock, played.runtime);
    const report = fired(shown.runtime.show(n)).report;
    within(end.dials, report.dials, `step ${n} dials`);
    within(end, report, `step ${n}`);
  }
});

test("two sets are equal circles side by side, one radius apart, each in its own colour", () => {
  const { runtime, surface, clock } = loaded();
  const report = fired(runtime.show(VENN.scene.steps.length)).report;
  clock.advance(FRAME);
  assert.equal(report.failed, null);
  const rings = circles(surface);
  assert.equal(rings.length, VENN.expected.sets.length);
  const [left, right] = rings;
  assert.ok(Math.abs(left.r - right.r) <= 1e-6);
  assert.ok(Math.abs(left.centre[1] - right.centre[1]) <= 1e-6);
  assert.ok(Math.abs(right.centre[0] - left.centre[0] - left.r) <= 1e-6);
  assert.notEqual(left.record.role, right.record.role);
  rings.forEach(({ record }, i) => {
    assert.equal(surface.records.get(`pets:shade:${i}`).role, record.role);
  });
  assert.deepEqual(
    report.labels.map((label) => [label.owner, label.text]),
    [["pets", VENN.expected.labels.pets]],
  );
});

test("each region's text lies inside exactly the circles that make the region", () => {
  const { runtime, surface, clock } = loaded();
  fired(runtime.show(VENN.scene.steps.length));
  clock.advance(FRAME);
  const rings = circles(surface);
  VENN.expected.members.forEach((members, j) => {
    const ink = glyphs(surface, `pets:text:${j}:`);
    assert.equal(ink.length, VENN.expected.texts[j].replace(/ /g, "").length, `text ${j}`);
    holdsExactly(inkedBox(ink), rings, members);
  });
});

test("three sets sit two above and one below, and each of the seven regions holds its text", () => {
  const { data, members } = threeSets();
  const { runtime, surface, clock } = loaded(data);
  assert.equal(fired(runtime.show(1)).report.failed, null);
  clock.advance(FRAME);
  const rings = circles(surface);
  assert.equal(rings.length, 3);
  const [a, b, c] = rings;
  for (const [p, q] of [[a, b], [b, c], [a, c]]) {
    const apart = Math.hypot(p.centre[0] - q.centre[0], p.centre[1] - q.centre[1]);
    assert.ok(Math.abs(apart - a.r) <= 1e-6, `${apart} apart`);
  }
  assert.ok(Math.abs(a.centre[1] - b.centre[1]) <= 1e-6);
  assert.ok(c.centre[1] > a.centre[1]);
  assert.equal(new Set(rings.map(({ record }) => record.role)).size, 3);
  members.forEach((own, j) => {
    holdsExactly(inkedBox(glyphs(surface, `pets:text:${j}:`)), rings, own);
  });
});

test("draw strokes each circle in turn with its name, then writes the region texts", () => {
  const { runtime, surface, clock } = loaded();
  fired(runtime.play(1));
  let seen = 0;
  for (let report = runtime.probe(); !report.settled; report = runtime.probe()) {
    clock.advance(FRAME);
    const drawn = runtime.probe().dials["pets.drawn"];
    if (!(drawn > ROUNDED && drawn < 1 - ROUNDED)) continue;
    seen += 1;
    const progress = circles(surface).map(({ record }) => record.progress);
    if (progress.length === 2 && progress[1] > 0) assert.ok(progress[0] >= 1 - 1e-9, `${progress}`);
    progress.forEach((done, i) => {
      if (done >= 1 - ROUNDED) return;
      assert.equal(glyphs(surface, `pets:name:${i}:`).length, 0, `name ${i} at drawn ${drawn}`);
    });
    const closed = progress.length === 2 && progress.every((done) => done >= 1 - 1e-9);
    if (!closed) assert.equal(glyphs(surface, "pets:text:").length, 0, `texts at drawn ${drawn}`);
  }
  assert.ok(seen >= 3, `${seen} frames mid-draw`);
  VENN.expected.sets.forEach((set, i) => {
    assert.equal(glyphs(surface, `pets:name:${i}:`).length, set.length);
  });
});

// The enter ease front-loads the drawn dial, so a circle given an even share of it would close in
// a few frames at the start; a recorder that drops one of them shows the draw jump.
test("each circle strokes over an eighth of the eased draw, its shade light at first", () => {
  const frames = Math.round(THEME.durations.enter * 60);
  for (const data of [VENN.scene, threeSets().data]) {
    const { runtime, surface, clock } = loaded(data, 1000 / 60);
    fired(runtime.play(1));
    const drawing = new Map();
    let first = null;
    for (let n = 0; n < frames + 10; n += 1) {
      clock.advance(1000 / 60);
      const rings = circles(surface);
      first ??= rings.length > 0 ? surface.records.get("pets:shade:0").opacity : null;
      rings.forEach(({ record }, i) => {
        const open = record.progress > 1e-9 && record.progress < 1 - 1e-9;
        if (open) drawing.set(i, (drawing.get(i) ?? 0) + 1);
      });
    }
    const count = data.objects.find(({ name }) => name === "pets").settings.nodes.items.length;
    for (let i = 0; i < count; i += 1) {
      const span = drawing.get(i) ?? 0;
      assert.ok(span >= frames / 8, `circle ${i} drew over ${span} frames`);
    }
    assert.ok(first !== null && first < 0.01, `first shade ${first}`);
  }
});

// A step's first painted frame can land three frames into the draw, where the eased dial already
// reads about a fifth, so the first circle must still be at its start there and then grow evenly.
test("the first circle starts from nothing a few frames in and strokes at an even pace", () => {
  const late = 3;
  const { runtime, surface, clock } = loaded(VENN.scene, 1000 / 60);
  fired(runtime.play(1));
  const progress = [];
  for (let n = 0; n < Math.round(THEME.durations.enter * 60); n += 1) {
    clock.advance(1000 / 60);
    const rings = circles(surface);
    progress.push(rings.length > 0 ? rings[0].record.progress : 0);
  }
  assert.ok(progress[late - 1] <= 1e-9, `first circle at ${progress[late - 1]} on frame ${late}`);
  const open = progress.findIndex((done) => done > 1e-9);
  const closed = progress.findIndex((done) => done >= 1 - 1e-9);
  const steps = progress.slice(open + 1, closed).map((done, k) => done - progress[open + k]);
  assert.ok(steps.length >= 8, `${steps.length} frames of stroke`);
  assert.ok(Math.max(...steps) <= 1.5 * Math.min(...steps), `steps ${steps}`);
});

test("each set name and region text reaches the labels as text, around its own ink", () => {
  const texts = shownTexts({ scene: VENN.scene, name: "pets", theme: THEME });
  assert.equal(texts.boxes.length, VENN.expected.sets.length + VENN.expected.texts.length);
  assert.ok(texts.glyphs > 0);
  assert.equal(texts.stray, 0);
  for (const off of texts.off) assert.ok(off <= 1e-6, `${off}`);
});

test("each set name sits outside every circle", () => {
  const { runtime, surface, clock } = loaded(threeSets().data);
  fired(runtime.show(1));
  clock.advance(FRAME);
  const rings = circles(surface);
  for (let i = 0; i < rings.length; i += 1) {
    const box = inkedBox(glyphs(surface, `pets:name:${i}:`));
    for (const { centre, r } of rings) {
      const nearest = [
        Math.min(Math.max(centre[0], box.x), box.x + box.w),
        Math.min(Math.max(centre[1], box.y), box.y + box.h),
      ];
      assert.ok(Math.hypot(nearest[0] - centre[0], nearest[1] - centre[1]) > r + HALF, `name ${i}`);
    }
  }
});
