import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { DESCENT } from "../../client/motion/descent.mjs";
import { createGlyphCache } from "../../client/motion/glyphs.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";
import { classic } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/box.json");
const SEATS = read("./fixtures/scenes/box_seats.json");
const BILL = read("./fixtures/scenes/box_bill.json");
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { boxes: BOXES, captions: CAPTIONS } = FIXTURE.expected;
const [NAME] = Object.keys(BOXES);
const DRAWN =
  FIXTURE.scene.steps.findIndex(({ stages }) =>
    stages.flat().some(({ targets }) => targets.includes(NAME)),
  ) + 1;

function mount(scene = FIXTURE.scene) {
  const clock = manualClock(FRAME);
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE, d3: D3 },
  });
  const loaded = runtime.load({ scene_id: "box", version: 1, data: scene });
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

function playedTo(n, scene = FIXTURE.scene) {
  const mounted = mount(scene);
  let report = null;
  for (let step = 1; step <= n; step += 1) report = settled(mounted, mounted.runtime.play(step));
  return { ...report, surface: mounted.surface };
}

function shownAt(n) {
  const { clock, runtime, surface } = mount();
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

function bounds(points) {
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const [x, y] = [Math.min(...xs), Math.min(...ys)];
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

function boxOf(report, name) {
  return report.objects.find((object) => object.name === name).box;
}

function overlaps(a, b) {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

// How far each member box lies inside the frame, on the side nearest each edge.
function clearance(frame, members) {
  return {
    left: Math.min(...members.map((box) => box.x - frame.x)),
    top: Math.min(...members.map((box) => box.y - frame.y)),
    right: Math.min(...members.map((box) => frame.x + frame.w - (box.x + box.w))),
    bottom: Math.min(...members.map((box) => frame.y + frame.h - (box.y + box.h))),
  };
}

function union(boxes) {
  return bounds(boxes.flatMap(({ x, y, w, h }) => [[x, y], [x + w, y + h]]));
}

function zoomOf(report, name) {
  const [glyph] = [...report.surface.records].filter(([id]) => id.startsWith(`${name}:g:`));
  return (glyph[1].scale * 1000) / THEME.text.body;
}

test("show of each step restores what playing up to it leaves", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const shown = shownAt(n);
    within(shown.dials, played.dials, `step ${n} dials`);
    within(shown.positions, played.positions, `step ${n} positions`);
    within(shown.objects, played.objects, `step ${n} objects`);
    within(shown.labels, played.labels, `step ${n} labels`);
    for (const name of Object.keys(BOXES)) {
      const frame = played.positions.curves[name];
      assert.ok(frame !== undefined, `step ${n}: ${name}'s frame is reported`);
      within(shown.positions.curves[name], frame, `step ${n} ${name}'s frame`);
      within(boxOf(shown, `${name}.caption`), boxOf(played, `${name}.caption`), `step ${n}`);
    }
  }
});

test("a box's frame curve rings the parts it names one spacing step clear", () => {
  const report = playedTo(STEPS);
  for (const [name, parts] of Object.entries(BOXES)) {
    const points = report.positions.curves[name];
    assert.equal(points.length, 5);
    assert.deepEqual(points[0], points[4], `${name}'s frame closes on its first corner`);
    const frame = bounds(points);
    assert.deepEqual(points[0], [frame.x, frame.y], `${name}'s frame starts top left`);
    within(boxOf(report, name), frame, `${name}'s reported box`);
    const pad = THEME.spacing[2] * zoomOf(report, name);
    const gaps = clearance(frame, parts.map((part) => boxOf(report, part)));
    for (const [side, gap] of Object.entries(gaps)) {
      assert.ok(Math.abs(gap - pad) <= TOLERANCE, `${name}'s ${side} gap ${gap} is not ${pad}`);
    }
    assert.ok(!report.labels.some(({ owner }) => owner === name), `${name} has no solved label`);
    const caption = report.objects.find((object) => object.name === `${name}.caption`);
    assert.equal(caption.kind, "caption");
    assert.equal(caption.visible, true);
    assert.ok(!overlaps(caption.box, frame), `${name}'s caption sits outside its frame`);
    const glyphs = [...report.surface.records].filter(([id]) => id.startsWith(`${name}:g:`));
    assert.equal(glyphs.length, CAPTIONS[name].replaceAll(" ", "").length);
    const unnamed = report.objects.filter(
      ({ name: part }) => part.startsWith("g.") && !parts.includes(part),
    );
    for (const other of unnamed) {
      assert.ok(!overlaps(other.box, frame), `${name} takes in ${other.name}`);
    }
  }
  const undrawn = playedTo(DRAWN - 1);
  assert.equal(undrawn.objects.find((object) => object.name === NAME).visible, false);
  assert.equal(undrawn.surface.records.has(`${NAME}:frame`), false, "an undrawn box shows nothing");
});

test("a box around array cells ends on the walls of its run", () => {
  const report = playedTo(SEATS.scene.steps.length, SEATS.scene);
  const [[name, run]] = Object.entries(SEATS.expected.boxes);
  const frame = bounds(report.positions.curves[name]);
  const cells = run.map((part) => boxOf(report, part));
  const left = Math.min(...cells.map(({ x }) => x));
  const right = Math.max(...cells.map(({ x, w }) => x + w));
  assert.ok(Math.abs(frame.x - left) <= 1, `${name}'s left end ${frame.x} is not ${left}`);
  const end = frame.x + frame.w;
  assert.ok(Math.abs(end - right) <= 1, `${name}'s right end ${end} is not ${right}`);
  const pad = THEME.spacing[2] * zoomOf(report, name);
  const { top, bottom } = clearance(frame, cells);
  for (const [side, gap] of Object.entries({ top, bottom })) {
    assert.ok(Math.abs(gap - pad) <= TOLERANCE, `${name}'s ${side} gap ${gap} is not ${pad}`);
  }
  const inside = { x: frame.x + 1, y: frame.y + 1, w: frame.w - 2, h: frame.h - 2 };
  const others = report.objects.filter(
    ({ name: part, kind }) => kind === "cell" && !run.includes(part),
  );
  assert.equal(others.length, 4);
  for (const other of others) {
    assert.ok(!overlaps(other.box, inside), `${name} takes in ${other.name}`);
  }
});

test("a box keeps room for its caption in a filled region", () => {
  const report = playedTo(BILL.scene.steps.length, BILL.scene);
  const [[name, members]] = Object.entries(BILL.expected.boxes);
  const area = report.regions.find((region) => region.name === "stage").box;
  const filled = union(members.map((member) => boxOf(report, member)));
  assert.ok(filled.h > area.h / 2, `the lines fill ${filled.h} of ${area.h}`);
  const caption = boxOf(report, `${name}.caption`);
  assert.ok(caption.y >= area.y, `${name}'s caption top ${caption.y} is above ${area.y}`);
  assert.ok(caption.x >= area.x && caption.x + caption.w <= area.x + area.w);
  assert.ok(caption.y + caption.h <= area.y + area.h);
  const frame = bounds(report.positions.curves[name]);
  assert.ok(caption.y + caption.h <= frame.y, `${name}'s caption sits above its frame`);
});

const LINES = [
  { name: "newton", box: { x: 400, y: 300, w: 180, h: 40 } },
  { name: "spring", box: { x: 380, y: 364, w: 220, h: 40 } },
];

function math(name) {
  return { name, kind: "math", region: "side", settings: {} };
}

function boxing(settings, zoom, kept = LINES, extra = []) {
  const glyphs = createGlyphCache(fixedTypeset());
  const object = {
    name: "same",
    kind: "box",
    region: "side",
    settings: {
      of: { kind: "list", items: LINES.map(({ name }) => ({ kind: "ref", name, index: null })) },
      ...settings,
    },
  };
  const objects = new Map([...kept.map(({ name }) => [name, math(name)]), ...extra]);
  objects.set(object.name, object);
  const ctx = {
    theme: THEME,
    glyphs,
    objects,
    boxes: new Map(kept.map(({ name, box }) => [name, box])),
    zooms: new Map([...objects.keys()].map((name) => [name, zoom])),
    zoom,
    areas: new Map([["side", { x: 0, y: 0, w: 1600, h: 900 }]]),
    kept: new Map(kept.map(({ name, box, caption }) => [name, { region: "side", box, caption }])),
    values: {},
    env: {},
    positions: { axes: {}, points: {}, segments: {}, curves: {} },
  };
  const drawn = DESCENT.box.draw(object, ctx);
  const records = new Map(drawn.records.map(({ id, record }) => [id, record]));
  const caption = (drawn.parts ?? []).find((part) => part.name === "same.caption");
  return { frame: bounds(records.get("same:frame").points), caption, records };
}

test("a box clears its members by one spacing step", () => {
  for (const zoom of [1, 2]) {
    const { frame, records } = boxing({}, zoom);
    const pad = THEME.spacing[2] * zoom;
    const gaps = clearance(frame, LINES.map(({ box }) => box));
    for (const [side, gap] of Object.entries(gaps)) {
      assert.ok(gap >= pad - 1e-9, `zoom ${zoom}: the ${side} gap ${gap} is under ${pad}`);
    }
    const stroke = records.get("same:frame");
    assert.equal(stroke.width, "thin");
    assert.equal(stroke.role, "primary");
    assert.equal(stroke.closed, true);
  }
  const roomy = LINES.map((line, n) =>
    n === 1 ? { ...line, caption: { x: 360, y: 404, w: 260, h: 38 } } : line,
  );
  const { frame } = boxing({}, 1, roomy);
  assert.equal(frame.y + frame.h, 404 + 38 + THEME.spacing[2], "a member's caption room is inside");
  assert.equal(frame.x, 360 - THEME.spacing[2]);
});

test("a caption sits above its frame's left edge, then below, right and left", () => {
  const label = { label: { kind: "text", text: "one force" } };
  for (const zoom of [1, 2]) {
    const { frame, caption } = boxing(label, zoom);
    assert.equal(caption.kind, "caption");
    assert.equal(caption.box.x, frame.x);
    assert.equal(caption.box.y + caption.box.h, frame.y - THEME.spacing[0] * zoom);
    assert.equal(caption.box.h, THEME.text.body * zoom);
  }
  const roof = { name: "roof", box: { x: 300, y: 200, w: 500, h: 40 } };
  const below = boxing(label, 1, [...LINES, roof]);
  assert.equal(below.caption.box.y, below.frame.y + below.frame.h + THEME.spacing[0]);
  const floor = { name: "floor", box: { x: 300, y: 450, w: 400, h: 40 } };
  const right = boxing(label, 1, [...LINES, roof, floor]);
  assert.equal(right.caption.box.x, right.frame.x + right.frame.w + THEME.spacing[0]);
  assert.equal(right.caption.box.y, right.frame.y);
  const wall = { name: "wall", box: { x: 640, y: 250, w: 200, h: 200 } };
  const left = boxing(label, 1, [...LINES, roof, floor, wall]);
  assert.equal(left.caption.box.x + left.caption.box.w, left.frame.x - THEME.spacing[0]);
  const post = { name: "post", box: { x: 100, y: 250, w: 200, h: 200 } };
  const kept = boxing(label, 1, [...LINES, roof, floor, wall, post]);
  assert.equal(kept.caption.box.y + kept.caption.box.h, kept.frame.y - THEME.spacing[0]);
});

test("a caption keeps clear of another box's frame", () => {
  const label = { label: { kind: "text", text: "one force" } };
  const other = {
    name: "first",
    kind: "box",
    region: "side",
    settings: {
      of: { kind: "list", items: [{ kind: "ref", name: "top", index: null }] },
      label: { kind: "text", text: "top" },
    },
  };
  const top = { name: "top", box: { x: 400, y: 180, w: 180, h: 40 } };
  const alone = boxing(label, 1, LINES);
  const { frame, caption } = boxing(label, 1, [top, ...LINES], [["first", other]]);
  assert.ok(alone.caption.box.y < alone.frame.y, "alone, the caption sits above");
  assert.equal(caption.box.y, frame.y + frame.h + THEME.spacing[0], "the caption takes below");
});

test("draw strokes the frame from its top-left corner, then writes the caption", () => {
  const mounted = mount();
  for (let step = 1; step < DRAWN; step += 1) settled(mounted, mounted.runtime.play(step));
  const fired = mounted.runtime.play(DRAWN);
  assert.equal(fired.outcome, "fired", JSON.stringify(fired).slice(0, 400));
  const total = CAPTIONS[NAME].replaceAll(" ", "").length;
  let [stroking, writing] = [0, 0];
  for (let frames = 0; ; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    mounted.clock.advance(FRAME);
    const report = mounted.runtime.probe();
    if (report.settled) break;
    const drawn = report.dials[`${NAME}.drawn`];
    if (drawn <= 0 || drawn >= 1) continue;
    const { records } = mounted.surface;
    const frame = records.get(`${NAME}:frame`);
    const glyphs = [...records]
      .filter(([id]) => id.startsWith(`${NAME}:g:`))
      .filter(([, record]) => record.opacity > 0).length;
    const corner = bounds(frame.points);
    assert.deepEqual(frame.points[0], [corner.x, corner.y], "the stroke starts top left");
    if (frame.progress < 1 - 1e-9) {
      assert.equal(glyphs, 0, "the caption waits for the frame");
      stroking += 1;
    } else if (glyphs > 0 && glyphs < total) writing += 1;
  }
  assert.ok(stroking > 0 && writing > 0, `stroked ${stroking}, written ${writing}`);
});

test("a box strokes in its colour role, and highlight thickens and brightens it", () => {
  const { records } = boxing({ color: { kind: "ref", name: "accent", index: null } }, 1);
  assert.equal(records.get("same:frame").role, "accent");
  const scene = structuredClone(FIXTURE.scene);
  scene.steps[DRAWN - 1].stages[0][0].moves.push({ dial: `${NAME}.highlight`, to: 1 });
  for (const snapshot of scene.snapshots.slice(DRAWN)) snapshot[`${NAME}.highlight`] = 1;
  const { clock, runtime, surface } = mount(scene);
  const shown = runtime.show(DRAWN);
  assert.equal(shown.outcome, "fired", JSON.stringify(shown).slice(0, 400));
  clock.advance(FRAME);
  const frame = surface.records.get(`${NAME}:frame`);
  const lit = surface.records.get(`${NAME}:highlight:0`);
  assert.equal(frame.width, "thin");
  assert.equal(lit.width, "regular");
  assert.equal(lit.role, "highlight");
  assert.deepEqual(lit.points, frame.points);
});

test("a box's caption reaches the labels as text, around its own ink", () => {
  const scene = structuredClone(FIXTURE.scene);
  // A caption on the graph gives the labels something to solve, so the box's caption is read.
  scene.objects.find((object) => object.name === "g").settings.label = { kind: "text", text: "g" };
  const read = shownTexts({ scene: scene, name: "s_side", theme: THEME, libs: { dagre: DAGRE, d3: D3 } });
  assert.equal(read.boxes.length, 1);
  assert.ok(read.glyphs > 0);
  assert.equal(read.stray, 0);
  for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
});
