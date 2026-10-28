import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { partial } from "../../client/motion/primitives.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { phraseLines, STRUCTURES } from "../../client/motion/structures.mjs";
import { fixedTypeset, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/timeline.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { dates: DATES, labels: LABELS } = FIXTURE.expected;
const EM = 1000;
const ADVANCE = 0.6;
const BOX = { x: 64, y: 100, w: 1472, h: 300 };

function mount(scene, frame = FRAME) {
  const clock = manualClock(frame);
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: {},
  });
  const loaded = runtime.load({ scene_id: "timeline", version: 1, data: scene });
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

function events(pairs) {
  return {
    items: {
      kind: "list",
      items: pairs.map(([date, text]) => ({
        kind: "tuple",
        items: [
          { kind: "number", value: date },
          { kind: "text", text, line: 1, column: 1 },
        ],
      })),
    },
  };
}

function drawn(settings, box = BOX, values = { "t.drawn": 1 }) {
  const object = { name: "t", kind: "timeline", region: "stage", settings };
  const typeset = fixedTypeset();
  const ctx = { theme: THEME, zoom: 1, values, env: {}, box, glyphs: { get: typeset } };
  const result = STRUCTURES.timeline.draw(object, ctx);
  assert.ok(!Object.hasOwn(result, "error"), JSON.stringify(result));
  return { ...result, records: new Map(result.records.map(({ id, record }) => [id, record])) };
}

function glyphBox(record) {
  return {
    x: record.x,
    y: record.y - record.scale * EM,
    w: record.scale * ADVANCE * EM,
    h: record.scale * EM,
  };
}

function union(boxes) {
  const left = Math.min(...boxes.map(({ x }) => x));
  const top = Math.min(...boxes.map(({ y }) => y));
  const right = Math.max(...boxes.map(({ x, w }) => x + w));
  const bottom = Math.max(...boxes.map(({ y, h }) => y + h));
  return { x: left, y: top, w: right - left, h: bottom - top };
}

function captionOf(records, i) {
  const glyphs = [...records].filter(([id]) => id.startsWith(`t:event:${i}:`));
  return union(glyphs.map(([, record]) => glyphBox(record)));
}

function apart(a, b) {
  return a.x + a.w <= b.x + 1e-9 || b.x + b.w <= a.x + 1e-9;
}

const HISTORY = [
  [1947, "the transistor"],
  [1948, "first stored program runs"],
  [1949, "a magnetic drum memory"],
  [1950, "the first sold computer"],
  [1951, "a chess program"],
  [1958, "the integrated circuit"],
  [1964, "one family of machines"],
  [1971, "the microprocessor"],
];

test("show of each step restores what playing up to it leaves", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const restored = shownAt(n);
    within(restored.dials, played.dials, `step ${n} dials`);
    within(restored.positions, played.positions, `step ${n} positions`);
    within(restored.objects, played.objects, `step ${n} objects`);
    within(restored.labels, played.labels, `step ${n} labels`);
  }
});

test("the fixture's marks stand on one line as far apart as their dates", () => {
  for (const [name, dates] of Object.entries(DATES)) {
    const report = playedTo(STEPS);
    const marks = dates.map((_, i) => report.surface.records.get(`${name}:mark:${i}`));
    assert.ok(marks.every((mark) => mark.opacity === 1), `${name} shows every mark`);
    const ys = marks.map(({ at }) => at[1]);
    assert.ok(ys.every((y) => Math.abs(y - ys[0]) <= 1e-9), `${name}'s marks share one line`);
    const xs = marks.map(({ at }) => at[0]);
    const [first, last] = [dates[0], dates.at(-1)];
    dates.forEach((date, i) => {
      const share = (xs[i] - xs[0]) / (xs.at(-1) - xs[0]);
      assert.ok(Math.abs(share - (date - first) / (last - first)) <= 1e-9, `${name} at ${date}`);
    });
    const label = report.labels.find(({ owner }) => owner === name);
    assert.equal(label.text, LABELS[name]);
    const box = report.objects.find((each) => each.name === name).box;
    assert.ok(label.box.y >= box.y + box.h - 1e-9, `${name}'s label sits below its captions`);
  }
});

test("captions take turns above and below the line and never touch within a row", () => {
  const { records } = drawn(events(HISTORY));
  const line = records.get("t:mark:0").at[1];
  const captions = HISTORY.map((_, i) => captionOf(records, i));
  captions.forEach((caption, i) => {
    if (i % 2 === 0) assert.ok(caption.y + caption.h < line, `caption ${i} sits above`);
    else assert.ok(caption.y > line, `caption ${i} sits below`);
  });
  for (const side of [0, 1]) {
    const row = captions.filter((_, i) => i % 2 === side);
    row.slice(1).forEach((caption, k) => {
      const gap = caption.x - (row[k].x + row[k].w);
      assert.ok(gap >= THEME.spacing[2] - 1e-6, `row ${side}: captions ${k} and ${k + 1} ${gap}`);
    });
  }
});

test("each stem runs from its mark to its caption and no two stems cross", () => {
  const { records } = drawn(events(HISTORY));
  const stems = HISTORY.map((_, i) => records.get(`t:stem:${i}`).points);
  HISTORY.forEach((_, i) => {
    const [[x0, y0], [x1, y1]] = stems[i];
    assert.deepEqual([x0, y0], records.get(`t:mark:${i}`).at);
    const caption = captionOf(records, i);
    assert.ok(x1 >= caption.x - 1e-9 && x1 <= caption.x + caption.w + 1e-9, `stem ${i} foot`);
    const edge = i % 2 === 0 ? caption.y + caption.h : caption.y;
    assert.ok(Math.abs(Math.abs(y1 - edge) - THEME.spacing[0]) <= 1e-6, `stem ${i} stops short`);
  });
  for (const side of [0, 1]) {
    const row = stems.filter((_, i) => i % 2 === side);
    row.slice(1).forEach((stem, k) => {
      assert.ok(stem[0][0] > row[k][0][0] && stem[1][0] > row[k][1][0], `stems ${k} cross`);
    });
  }
});

test("every stroke, mark and glyph stays inside the box, a narrow one writing smaller", () => {
  const narrow = { x: 1080, y: 64, w: 456, h: 300 };
  for (const box of [BOX, narrow]) {
    const { records } = drawn(events(HISTORY), box);
    const glyphs = [...records.values()].filter((record) => record.kind === "glyph");
    const small = THEME.text.small / EM;
    if (box === narrow) assert.ok(glyphs.every(({ scale }) => scale < small), "narrow shrinks");
    else assert.ok(glyphs.every(({ scale }) => scale === small), "the stage keeps small text");
    for (const [id, record] of records) {
      const corners =
        record.kind === "glyph"
          ? [
              [glyphBox(record).x, glyphBox(record).y],
              [glyphBox(record).x + glyphBox(record).w, record.y],
            ]
          : record.kind === "dot"
            ? [record.at]
            : record.points;
      const reach = record.kind === "stroke" ? THEME.widths[record.width] / 2 : 0;
      for (const [x, y] of corners) {
        const inside =
          x >= box.x - reach - 1e-9 &&
          x <= box.x + box.w + reach + 1e-9 &&
          y >= box.y - 1e-9 &&
          y <= box.y + box.h + 1e-9;
        assert.ok(inside, `${id} at (${x}, ${y}) leaves ${JSON.stringify(box)}`);
      }
    }
    const captions = HISTORY.map((_, i) => captionOf(records, i));
    for (const side of [0, 1]) {
      const row = captions.filter((_, i) => i % 2 === side);
      row.slice(1).forEach((caption, k) => assert.ok(apart(row[k], caption), `${side} ${k}`));
    }
  }
});

test("the date is written over its phrase, and a long phrase breaks at its middle space", () => {
  assert.deepEqual(phraseLines("the transistor"), ["the transistor"]);
  assert.deepEqual(phraseLines("first stored program runs"), ["first stored", "program runs"]);
  const tied = phraseLines("Archduke is shot in Sarajevo");
  assert.deepEqual(tied, ["Archduke is", "shot in Sarajevo"]);
  assert.deepEqual(phraseLines("abcdefghijklmnopqrstu"), ["abcdefghijklmnopqrstu"]);
  const { records } = drawn(events([[-776, "first Olympic Games"], [2.5, "a"]]));
  const lines = (i) =>
    [0, 1, 2]
      .map((n) => [...records].filter(([id]) => id.startsWith(`t:event:${i}:${n}:`)))
      .filter((glyphs) => glyphs.length > 0);
  const first = lines(0);
  assert.deepEqual(
    first.map((glyphs) => glyphs.length),
    ["-776".length, "first".length, "Olympic".length + "Games".length],
  );
  assert.ok(first[0].every(([, record]) => record.role === "accent"));
  assert.ok(first.slice(1).flat().every(([, record]) => record.role === "primary"));
  const tops = first.map((glyphs) => glyphs[0][1].y);
  assert.ok(tops[0] < tops[1] && tops[1] < tops[2], "the date is the top line");
  assert.deepEqual(
    lines(1).map((glyphs) => glyphs.length),
    ["2.5".length, 1],
  );
});

// Sampled through the runtime, whose dressed() would hold back glyphs past ceil(drawn * glyphs).
test("draw strokes the line from the first date and brings each event in when reached", () => {
  const scene = structuredClone(FIXTURE.scene);
  scene.steps = scene.steps.slice(0, 1);
  scene.snapshots = scene.snapshots.slice(0, 2);
  const { clock, runtime, surface } = mount(scene, 2);
  const fired = runtime.play(1);
  assert.equal(fired.outcome, "fired", JSON.stringify(fired).slice(0, 400));
  const count = DATES.history.length;
  const seenAt = new Array(count).fill(null);
  let partway = 0;
  for (let frames = 0; ; frames += 1) {
    assert.ok(frames < SETTLE / 2, "the motion never settled");
    clock.advance(2);
    const report = runtime.probe();
    if (report.settled) break;
    const drawnNow = report.dials["history.drawn"];
    if (drawnNow <= 0 || drawnNow >= 1) continue;
    partway += 1;
    const line = surface.records.get("history:line");
    const y = line.points[0][1];
    const tip = Math.max(...partial(line.points, line.progress).map(([x]) => x));
    for (let i = 0; i < count; i += 1) {
      const mark = surface.records.get(`history:mark:${i}`);
      const glyphs = [...surface.records].filter(
        ([id, record]) => id.startsWith(`history:event:${i}:`) && record.opacity > 0,
      );
      assert.equal(mark.at[1], y);
      if (mark.opacity === 0) {
        assert.equal(glyphs.length, 0, `event ${i} writes before its mark at ${drawnNow}`);
        assert.ok(mark.at[0] >= tip - 1e-6, `the line runs past event ${i} to ${tip}`);
        continue;
      }
      assert.ok(mark.at[0] <= tip + 1e-6, `event ${i} shows before the line reaches it`);
      const stem = surface.records.get(`history:stem:${i}`);
      assert.ok(Math.abs(stem.progress - 1) <= 1e-9, `event ${i}'s stem is whole`);
      const total = [...surface.records.keys()].filter((id) =>
        id.startsWith(`history:event:${i}:`),
      ).length;
      assert.ok(glyphs.length === total && total > 0, `event ${i} is written whole`);
      seenAt[i] ??= drawnNow;
    }
  }
  assert.ok(partway > 0);
  assert.ok(seenAt.every((at) => at !== null), `events came in at ${seenAt}`);
  seenAt.slice(1).forEach((at, i) => assert.ok(at >= seenAt[i], "events come in by date"));
  for (let i = 0; i < count; i += 1) {
    assert.equal(surface.records.get(`history:mark:${i}`).opacity, 1);
  }
});

test("each caption line reaches the labels as text, around its own ink", () => {
  const ink = shownTexts({ scene: FIXTURE.scene, name: "history", theme: THEME });
  const lines = FIXTURE.scene.objects[0].settings.items.items.reduce(
    (sum, { items: [, what] }) => sum + 1 + phraseLines(what.text).length,
    0,
  );
  assert.equal(ink.boxes.length, lines);
  assert.ok(ink.glyphs > 0);
  assert.equal(ink.stray, 0);
  for (const off of ink.off) assert.ok(off <= 1e-6, `${off}`);
});
