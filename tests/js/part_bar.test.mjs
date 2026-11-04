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
const TAPE = read("./fixtures/scenes/part_bar.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const GAP = THEME.spacing[0];
const ROUNDED = 1e-3;

function mount(frame, typeset = fixedTypeset()) {
  const surface = recordingSurface();
  const clock = manualClock(frame);
  const runtime = createRuntime({
    surface,
    clock,
    typeset,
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

function loaded(data = TAPE.scene, frame = FRAME) {
  const mounted = mount(frame);
  fired(mounted.runtime.load({ scene_id: "part_bar", version: 1, data }));
  return mounted;
}

function shown(data = TAPE.scene) {
  const mounted = loaded(data);
  assert.equal(fired(mounted.runtime.show(data.steps.length)).report.failed, null);
  mounted.clock.advance(FRAME);
  return mounted.surface;
}

function ref(name) {
  return { index: null, kind: "ref", name };
}

function part(name, value, over) {
  const items = [ref(name), { kind: "number", value }];
  if (over !== undefined) items.push({ kind: "text", text: over, line: 2, column: 1 });
  return { kind: "tuple", items };
}

function list(items) {
  return { kind: "list", items };
}

// The fixture's bar with other items, as a scene of its own.
function retaped(items) {
  const data = structuredClone(TAPE.scene);
  data.objects.find((object) => object.name === "trip").settings.items = list(items);
  return data;
}

function stacked(rows) {
  return retaped(rows.map(([bar, parts]) => ({ kind: "tuple", items: [ref(bar), list(parts)] })));
}

function span(record) {
  const xs = record.points.map(([x]) => x);
  const ys = record.points.map(([, y]) => y);
  const [left, top] = [Math.min(...xs), Math.min(...ys)];
  return { x: left, y: top, w: Math.max(...xs) - left, h: Math.max(...ys) - top };
}

function cells(surface, row = 0) {
  return [...surface.records.entries()]
    .filter(([id]) => new RegExp(`^trip:fill:${row}:\\d+$`).test(id))
    .sort(([a], [b]) => Number(a.split(":")[3]) - Number(b.split(":")[3]))
    .map(([, record]) => ({ ...span(record), role: record.role, opacity: record.opacity }));
}

function glyphs(surface, prefix) {
  return [...surface.records.entries()]
    .filter(([id, record]) => id.startsWith(prefix) && record.kind === "glyph")
    .filter(([, record]) => record.opacity > 0)
    .map(([, record]) => record);
}

function inside(inner, outer, slack = 1e-6) {
  return (
    inner.x >= outer.x - slack &&
    inner.y >= outer.y - slack &&
    inner.x + inner.w <= outer.x + outer.w + slack &&
    inner.y + inner.h <= outer.y + outer.h + slack
  );
}

test("show of each part_bar step equals playing up to it, dials and positions alike", () => {
  const shownTape = loaded();
  const played = loaded();
  for (let n = 1; n <= TAPE.scene.steps.length; n += 1) {
    fired(played.runtime.play(n));
    const end = settle(played.clock, played.runtime);
    const report = fired(shownTape.runtime.show(n)).report;
    within(end.dials, report.dials, `step ${n} dials`);
    within(end, report, `step ${n}`);
  }
});

test("the parts tile one bar from one edge, each as wide as its value, its text inside", () => {
  const surface = shown();
  const tiles = cells(surface);
  assert.equal(tiles.length, TAPE.expected.parts.length);
  const unit = tiles[0].w / 12;
  [12, 10, 8].forEach((value, c) => {
    assert.ok(Math.abs(tiles[c].w - value * unit) <= 1e-6, `part ${c} is ${tiles[c].w} wide`);
    if (c > 0) assert.ok(Math.abs(tiles[c].x - tiles[c - 1].x - tiles[c - 1].w) <= 1e-6);
    assert.equal(tiles[c].y, tiles[0].y);
    assert.equal(tiles[c].h, tiles[0].h);
  });
  assert.equal(new Set(tiles.map(({ role }) => role)).size, 3);
  TAPE.expected.parts.forEach((name, c) => {
    const ink = inkedBox(glyphs(surface, `trip:name:0:${c}:`));
    const room = { x: tiles[c].x + GAP, y: tiles[c].y, w: tiles[c].w - 2 * GAP, h: tiles[c].h };
    assert.ok(inside(ink, room), `${name} leaves its part`);
    const value = glyphs(surface, `trip:value:0:${c}:`);
    if (TAPE.expected.values[c] === null) {
      assert.equal(value.length, 0, `part ${c} writes its value`);
      return;
    }
    assert.equal(value.length, TAPE.expected.values[c].length);
    assert.ok(inkedBox(value).y > ink.y + ink.h, `${name}'s value sits under its name`);
    assert.ok(inside(inkedBox(value), tiles[c]));
  });
});

test("an unknown's text sits over a brace above its part, the whole's brace under the bar", () => {
  const surface = shown();
  const tiles = cells(surface);
  const top = tiles[0].y;
  const bottom = top + tiles[0].h;
  TAPE.expected.over.forEach((over, c) => {
    const brace = surface.records.get(`trip:over:0:${c}`);
    if (over === null) {
      assert.equal(brace, undefined);
      return;
    }
    const arc = span(brace);
    assert.ok(arc.y + arc.h <= top - GAP + 1e-6, `brace ${c} reaches into the bar`);
    assert.ok(arc.x >= tiles[c].x && arc.x + arc.w <= tiles[c].x + tiles[c].w + 1e-6);
    const ask = inkedBox(glyphs(surface, `trip:ask:0:${c}:`));
    assert.ok(ask.y + ask.h <= arc.y + 1e-6, "the unknown's text is not over its brace");
  });
  const whole = span(surface.records.get("trip:whole"));
  assert.ok(whole.y >= bottom + GAP - 1e-6);
  assert.ok(Math.abs(whole.x - tiles[0].x) <= 1e-6);
  const right = tiles.at(-1).x + tiles.at(-1).w;
  assert.ok(Math.abs(whole.x + whole.w - right) <= 1e-6);
  const of = glyphs(surface, "trip:of:");
  assert.equal(of.length, TAPE.expected.whole.replace(/ /g, "").length);
  assert.ok(inkedBox(of).y >= whole.y + whole.h);
});

test("parts that share a name share a colour and one name, inner dividers under it", () => {
  const eaten = [8, 8, 8].map((value) => part("eaten", value));
  const left = [8, 8].map((value) => part("left", value));
  const surface = shown(retaped([...eaten, ...left]));
  const tiles = cells(surface);
  const [eatenRole, leftRole] = [tiles[0].role, tiles[3].role];
  assert.notEqual(eatenRole, leftRole);
  assert.deepEqual(
    tiles.map(({ role }) => role),
    [eatenRole, eatenRole, eatenRole, leftRole, leftRole],
  );
  assert.equal(glyphs(surface, "trip:name:0:2:").length, 0);
  const names = [0, 1].map((k) => inkedBox(glyphs(surface, `trip:name:0:${k}:`)));
  for (const c of [1, 2, 4]) {
    const divider = span(surface.records.get(`trip:divide:0:${c}`));
    const name = names[c < 3 ? 0 : 1];
    assert.ok(divider.y > name.y + name.h, `divider ${c} runs through the name`);
  }
  const outer = span(surface.records.get("trip:divide:0:3"));
  assert.ok(Math.abs(outer.y - tiles[3].y) <= 1e-6, "the runs are not divided full height");
  for (let c = 0; c < 5; c += 1) {
    assert.ok(inside(inkedBox(glyphs(surface, `trip:value:0:${c}:`)), tiles[c]));
  }
});

test("stacked bars share one scale and left edge, named left of it, the whole beside", () => {
  const data = stacked([
    ["Ann", [part("unit", 12)]],
    ["Sam", [part("unit", 12), part("unit", 12), part("unit", 12)]],
  ]);
  const surface = shown(data);
  const [ann, sam] = [cells(surface, 0), cells(surface, 1)];
  assert.ok(Math.abs(ann[0].x - sam[0].x) <= 1e-6);
  const length = (row) => row.at(-1).x + row.at(-1).w - row[0].x;
  assert.ok(Math.abs(length(sam) - 3 * length(ann)) <= 1e-6);
  assert.ok(sam[0].y >= ann[0].y + ann[0].h + GAP);
  assert.equal(ann[0].role, sam[0].role);
  for (const r of [0, 1]) {
    const title = inkedBox(glyphs(surface, `trip:bar:${r}:`));
    assert.ok(title.x + title.w <= ann[0].x - GAP);
  }
  const whole = span(surface.records.get("trip:whole"));
  assert.ok(whole.x >= sam[0].x + length(sam) + GAP - 1e-6);
  assert.ok(Math.abs(whole.y - ann[0].y) <= 1e-6);
  assert.ok(Math.abs(whole.y + whole.h - sam[0].y - sam[0].h) <= 1e-6);
  assert.ok(inkedBox(glyphs(surface, "trip:of:")).x >= whole.x + whole.w);
});

test("draw sweeps the bar in from the left, then strokes the braces and writes their texts", () => {
  const { runtime, surface, clock } = loaded(TAPE.scene, 1000 / 60);
  fired(runtime.play(1));
  let seen = 0;
  const early = [];
  for (let report = runtime.probe(); !report.settled; report = runtime.probe()) {
    clock.advance(1000 / 60);
    const drawn = runtime.probe().dials["trip.drawn"];
    const top = surface.records.get("trip:top:0");
    early.push(top === undefined ? 0 : top.progress);
    if (!(drawn > ROUNDED && drawn < 1 - ROUNDED)) continue;
    seen += 1;
    const tiles = cells(surface);
    const shaded = tiles.filter(({ opacity }) => opacity > 0);
    const sweep = Math.max(-Infinity, ...shaded.map(({ x, w }) => x + w));
    tiles.forEach(({ x, w, opacity }, c) => {
      const value = glyphs(surface, `trip:value:0:${c}:`);
      if (value.length > 0) assert.ok(opacity > 0 && sweep >= x + w / 2 - 1e-6, `value ${c} early`);
    });
    const whole = surface.records.get("trip:whole");
    if (whole !== undefined && whole.progress > 0) {
      assert.ok(top.progress >= 1 - 1e-9, `the whole's brace before the bar at ${drawn}`);
    }
    if (glyphs(surface, "trip:of:").length > 0) assert.ok(whole.progress >= 1 - 1e-9);
  }
  assert.ok(seen >= 8, `${seen} frames mid-draw`);
  assert.ok(early[2] <= 1e-9, `the bar had begun on frame 3 at ${early[2]}`);
});

// The labels see the texts only when there is a label to place, so the bar takes a caption.
test("each name, value and brace text reaches the labels as text, around its own ink", () => {
  const scene = structuredClone(TAPE.scene);
  const trip = scene.objects.find((object) => object.name === "trip");
  trip.settings.label = { kind: "text", text: "how pupils travel", line: 2, column: 1 };
  const texts = shownTexts({ scene, name: "trip", theme: THEME });
  const values = TAPE.expected.values.filter((value) => value !== null).length;
  const over = TAPE.expected.over.filter((value) => value !== null).length;
  assert.equal(texts.boxes.length, TAPE.expected.parts.length + values + over + 1);
  assert.ok(texts.glyphs > 0);
  assert.equal(texts.stray, 0);
  for (const off of texts.off) assert.ok(off <= 1e-6, `${off}`);
});

test("a part named with underscores is written in words, its run keeping the name", () => {
  const fixed = fixedTypeset();
  const asked = [];
  const typeset = (input) => {
    asked.push(input.label);
    return fixed(input);
  };
  const { clock, runtime, surface } = mount(FRAME, typeset);
  const data = retaped([part("will_pay", 30), part("will_pass", 90)]);
  fired(runtime.load({ scene_id: "part_bar", version: 1, data }));
  assert.equal(fired(runtime.show(data.steps.length)).report.failed, null);
  clock.advance(FRAME);
  assert.ok(asked.includes("will pay"), asked.join());
  assert.ok(asked.includes("will pass"), asked.join());
  assert.ok(!asked.some((text) => text?.includes("_")), asked.join());
  const tiles = cells(surface);
  assert.notEqual(tiles[0].role, tiles[1].role);
  assert.equal(glyphs(surface, "trip:name:0:0:").length, "willpay".length);
});
