import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { DESCENT } from "../../client/motion/descent.mjs";
import { createGlyphCache } from "../../client/motion/glyphs.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { STRUCTURES } from "../../client/motion/structures.mjs";
import { fixedTypeset, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/callout.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { aims: AIMS, notes: NOTES } = FIXTURE.expected;
const [NAME] = Object.keys(AIMS);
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
    libs: {},
  });
  const loaded = runtime.load({ scene_id: "callout", version: 1, data: scene });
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

function framed(surface, name) {
  const xs = surface.records.get(`${name}:frame`).points.map(([x]) => x);
  const ys = surface.records.get(`${name}:frame`).points.map(([, y]) => y);
  const [x, y] = [Math.min(...xs), Math.min(...ys)];
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

function onEdge([x, y], box, path) {
  const right = box.x + box.w;
  const bottom = box.y + box.h;
  const inside = x >= box.x - TOLERANCE && x <= right + TOLERANCE;
  const between = y >= box.y - TOLERANCE && y <= bottom + TOLERANCE;
  const edge = [box.x - x, x - right, box.y - y, y - bottom].some(
    (gap) => Math.abs(gap) <= TOLERANCE,
  );
  assert.ok(inside && between && edge, `${path}: ${x}, ${y} is not on the edge of its target`);
}

function boxOf(report, name) {
  return report.objects.find((object) => object.name === name).box;
}

function calledOut(path, change) {
  const { scene } = read(path);
  const note = structuredClone(FIXTURE.scene.objects.find((object) => object.name === NAME));
  delete note.settings.at;
  change(scene, note.settings);
  scene.objects.push(note);
  const drawn = { [`${NAME}.drawn`]: 1, [`${NAME}.opacity`]: 1, [`${NAME}.highlight`]: 0 };
  for (const dial of FIXTURE.scene.dials.filter(({ owner }) => owner === NAME)) {
    scene.dials.push({ ...dial, value: drawn[dial.name] });
  }
  for (const snapshot of scene.snapshots) Object.assign(snapshot, drawn);
  return scene;
}

function aimedAt(change) {
  const scene = structuredClone(FIXTURE.scene);
  change(scene.objects.find((object) => object.name === NAME).settings);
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
    for (const name of Object.keys(AIMS)) {
      const note = played.objects.find((object) => object.name === `${name}.note`);
      const arrow = played.positions.segments[`${name}.arrow`];
      assert.ok(note !== undefined && arrow !== undefined, `step ${n}: ${name}'s note is reported`);
      within(boxOf(shown, `${name}.note`), note.box, `step ${n} ${name}'s note`);
      within(shown.positions.segments[`${name}.arrow`], arrow, `step ${n} ${name}'s arrow`);
    }
  }
});

test("the report carries the note's box and its arrow from tail to tip", () => {
  const report = playedTo(STEPS);
  for (const name of Object.keys(AIMS)) {
    const note = report.objects.find((object) => object.name === `${name}.note`);
    assert.equal(note.kind, "note");
    assert.equal(note.region, "stage");
    assert.equal(note.visible, true);
    within(note.box, framed(report.surface, name), `${name}'s note box`);
    const [tip] = report.surface.records.get(`${name}:arrow:head`).points;
    const [tail] = report.surface.records.get(`${name}:arrow:shaft`).points;
    within(report.positions.segments[`${name}.arrow`], [tail, tip], `${name}'s arrow`);
  }
  const undrawn = playedTo(DRAWN - 1).objects.find((object) => object.name === `${NAME}.note`);
  assert.equal(undrawn.visible, false, "an undrawn note is reported unseen");
});

test("a callout's arrow runs from its note to the part it names", () => {
  for (const report of [playedTo(STEPS), shownAt(STEPS)]) {
    for (const [name, part] of Object.entries(AIMS)) {
      const target = boxOf(report, part);
      const note = framed(report.surface, name);
      const [tip] = report.surface.records.get(`${name}:arrow:head`).points;
      const [tail] = report.surface.records.get(`${name}:arrow:shaft`).points;
      onEdge(tip, target, `${name}'s tip`);
      onEdge(tail, note, `${name}'s tail`);
      assert.ok(note.y + note.h < target.y, `${name}'s note sits above ${part}`);
      const glyphs = [...report.surface.records.keys()].filter((id) => id.startsWith(`${name}:g:`));
      assert.equal(glyphs.length, NOTES[name].replaceAll(" ", "").length);
    }
  }
});

test("without at the arrow lands on the whole target, and at moves it to another part", () => {
  const whole = playedTo(STEPS, aimedAt((settings) => delete settings.at));
  const [tip] = whole.surface.records.get(`${NAME}:arrow:head`).points;
  onEdge(tip, boxOf(whole, "buckets"), "the whole array");
  const other = playedTo(STEPS, aimedAt((settings) => Object.assign(settings.at, { text: "2" })));
  const [aimed] = other.surface.records.get(`${NAME}:arrow:head`).points;
  onEdge(aimed, boxOf(other, "buckets.2"), "cell 2");
});

// The callout drawn alone against its array, laid at the given zoom, so a zoom the camera would
// only reach by chance can be set exactly.
function zoomedNote(zoom, change) {
  const glyphs = createGlyphCache(fixedTypeset());
  const objects = new Map(FIXTURE.scene.objects.map((object) => [object.name, object]));
  const array = objects.get("buckets");
  const note = structuredClone(objects.get(NAME));
  change(note.settings);
  const measured = STRUCTURES.array.measure(array, { theme: THEME, glyphs });
  const box = { x: 300, y: 900, w: measured.w * zoom, h: measured.h * zoom };
  const ctx = {
    theme: THEME,
    glyphs,
    objects: new Map([
      ["buckets", array],
      [NAME, note],
    ]),
    boxes: new Map([["buckets", box]]),
    zooms: new Map([
      ["buckets", zoom],
      [NAME, zoom],
    ]),
    zoom,
    areas: new Map([["stage", { x: 0, y: 0, w: 4000, h: 2000 }]]),
    kept: new Map([["buckets", { region: "stage", box }]]),
    values: {},
    env: {},
    positions: { axes: {}, points: {}, segments: {}, curves: {} },
  };
  const drawn = DESCENT.callout.draw(note, ctx);
  const records = new Map(drawn.records.map(({ id, record }) => [id, record]));
  const cells = STRUCTURES.array.draw(array, { ...ctx, box }).parts.map((part) => part.box);
  const [tip] = records.get(`${NAME}:arrow:head`).points;
  within(drawn.positions.segments[`${NAME}.arrow`][1], tip, `the reported tip at ${zoom}`);
  return { tip, cells, box };
}

function clearOfCorners(tip, cells, zoom, path) {
  const room = THEME.spacing[0] * zoom;
  for (const cell of cells) {
    for (const x of [cell.x, cell.x + cell.w]) {
      for (const y of [cell.y, cell.y + cell.h]) {
        const apart = Math.hypot(tip[0] - x, tip[1] - y);
        assert.ok(apart >= room - TOLERANCE, `${path}: ${tip} is ${apart} from ${x}, ${y}`);
      }
    }
  }
}

test("a callout with no at aims clear of every divider", () => {
  for (const zoom of [1, 2.3]) {
    const { tip, cells, box } = zoomedNote(zoom, (settings) => delete settings.at);
    assert.equal(cells.length, 8);
    onEdge(tip, box, `the whole array at ${zoom}`);
    clearOfCorners(tip, cells, zoom, `zoom ${zoom}`);
    const aimed = zoomedNote(zoom, () => {});
    const cell = aimed.cells[5];
    const [x, y] = aimed.tip;
    const held = [x - cell.x, cell.x + cell.w - x, y - cell.y, cell.y + cell.h - y];
    assert.ok(held.every((gap) => gap >= -TOLERANCE), `at 5 at ${zoom}: ${aimed.tip}`);
  }
  const played = playedTo(STEPS, aimedAt((settings) => delete settings.at));
  const [glyph] = [...played.surface.records].filter(([id]) => id.startsWith(`${NAME}:g:`));
  const zoom = (glyph[1].scale * 1000) / THEME.text.body;
  const cells = Array.from({ length: 8 }, (_, n) => boxOf(played, `buckets.${n}`));
  const [tip] = played.surface.records.get(`${NAME}:arrow:head`).points;
  clearOfCorners(tip, cells, zoom, `the played scene at zoom ${zoom}`);
});

test("a note on a bar's left sits in the room kept left of its bars", () => {
  const scene = calledOut("./fixtures/scenes/bars.json", (_, settings) => {
    settings.on.name = "scores";
    settings.at = { column: 1, kind: "text", line: 4, text: "cat" };
    settings.side.name = "left";
    settings.value.text = "lower score";
  });
  const report = playedTo(scene.steps.length, scene);
  const note = framed(report.surface, NAME);
  const target = boxOf(report, "scores.cat");
  const region = report.regions.find(({ name }) => name === "stage").box;
  assert.ok(note.x >= region.x - TOLERANCE, "the note stays inside its region");
  assert.ok(note.x + note.w <= boxOf(report, "scores").x, "the note sits left of the bars");
  const [tip] = report.surface.records.get(`${NAME}:arrow:head`).points;
  onEdge(tip, target, "cat");
});

test("draw strokes the arrow from the note toward its target and writes the note", () => {
  const mounted = mount();
  for (let step = 1; step < DRAWN; step += 1) settled(mounted, mounted.runtime.play(step));
  const framedEarly = mounted.surface.records.has(`${NAME}:frame`);
  assert.equal(framedEarly, false, "an undrawn note shows nothing");
  const fired = mounted.runtime.play(DRAWN);
  assert.equal(fired.outcome, "fired", JSON.stringify(fired).slice(0, 400));
  const total = NOTES[NAME].replaceAll(" ", "").length;
  let partway = 0;
  for (let frames = 0; ; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    mounted.clock.advance(FRAME);
    const report = mounted.runtime.probe();
    if (report.settled) break;
    const drawn = report.dials[`${NAME}.drawn`];
    if (drawn <= 0 || drawn >= 1) continue;
    const { records } = mounted.surface;
    const shaft = records.get(`${NAME}:arrow:shaft`);
    const [tail, base] = shaft.points;
    const glyphs = [...records.keys()].filter((id) => id.startsWith(`${NAME}:g:`)).length;
    within(shaft.progress, drawn, "the shaft is stroked as far as the callout is drawn");
    const reached = [0, 1].map((k) => tail[k] + (base[k] - tail[k]) * shaft.progress);
    const [, [bx1, by1], [bx2, by2]] = records.get(`${NAME}:arrow:head`).points;
    within([(bx1 + bx2) / 2, (by1 + by2) / 2], reached, "the head rides the shaft's drawn end");
    if (glyphs > 0 && glyphs < total) partway += 1;
  }
  assert.ok(partway > 0, "the note was never seen part written");
});

test("x strokes the stretch of a number line and the arrow lands on it", () => {
  const scene = calledOut("./fixtures/scenes/number_line.json", (scene, settings) => {
    scene.objects.find((object) => object.name === "nl").settings.x = {
      kind: "span",
      low: 0,
      high: 14,
    };
    settings.on.name = "nl";
    settings.x = { kind: "span", low: 9, high: 14 };
    settings.side.name = "below";
  });
  const report = playedTo(scene.steps.length, scene);
  const { origin, scale } = report.positions.axes.nl;
  const [low, high] = [9, 14].map((x) => [origin[0] + scale[0] * x, origin[1]]);
  within(report.surface.records.get(`${NAME}:span`).points, [low, high], "the span stroke");
  const [tip] = report.surface.records.get(`${NAME}:arrow:head`).points;
  const half = THEME.spacing[0] / 2 + TOLERANCE;
  assert.ok(tip[0] >= low[0] - TOLERANCE && tip[0] <= high[0] + TOLERANCE, `tip x ${tip[0]}`);
  assert.ok(Math.abs(tip[1] - low[1]) <= half, `tip y ${tip[1]} is off the stretch`);
});

test("at on a pipeline stage aims the arrow at that stage's box", () => {
  for (const stage of ["sender", "bottleneck", "receiver"]) {
    const scene = calledOut("./fixtures/scenes/pipeline.json", (_, settings) => {
      settings.on.name = "link";
      settings.at = { column: 1, kind: "text", line: 4, text: stage };
    });
    const report = playedTo(scene.steps.length, scene);
    const [tip] = report.surface.records.get(`${NAME}:arrow:head`).points;
    onEdge(tip, boxOf(report, `link.${stage}`), stage);
  }
});

test("a note's text reaches the labels as text, around its own ink", () => {
  const read = shownTexts({ scene: FIXTURE.scene, name: "hash", theme: THEME });
  assert.equal(read.boxes.length, 1);
  assert.ok(read.glyphs > 0);
  assert.equal(read.stray, 0);
  for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
});
