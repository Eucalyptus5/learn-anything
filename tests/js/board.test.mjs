import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { LIMITS, checkParts, checkPicture, layoutPicture } from "../../client/motion/board.mjs";
import { createGlyphCache } from "../../client/motion/glyphs.mjs";
import { checkRecord } from "../../client/motion/primitives.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import { fixedTypeset } from "./doubles.mjs";
import { mathjax } from "./vendor.mjs";

const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
const STATES = read("./fixtures/direct_states.json");
const THEME = read("../../tutor/motion/theme.json");
const BY_NAME = Object.fromEntries(STATES.map((state) => [state.name, state]));
const ARRAY = BY_NAME["limits-array"].picture;
const TABLE = BY_NAME["limits-table"].picture;
const CHAIN = BY_NAME["limits-chain"].picture;
const TWELVE = BY_NAME["limits-outline"].parts;

const LIMIT_STATES = ["limits-array", "limits-table", "limits-chain"];
const TOLERANCE = THEME.geometry.tolerance;
const WHOLE = { x: 0, y: 0, w: THEME.stage.width, h: THEME.stage.height };

const fixed = createGlyphCache(fixedTypeset());
let cache = null;
async function real() {
  cache ??= createGlyphCache(createTypeset(await mathjax()));
  return cache;
}

// A glyph named for the line it was typeset in lets a layout's records give its lines back.
const labelled = createGlyphCache((input) => {
  const result = fixedTypeset()(input);
  return { ...result, glyphs: result.glyphs.map((glyph) => ({ ...glyph, id: input.label })) };
});

function laid(picture, glyphs) {
  return layoutPicture(picture, { theme: THEME, glyphs });
}

function past(inner, outer) {
  return Math.max(
    outer.x - inner.x,
    outer.y - inner.y,
    inner.x + inner.w - (outer.x + outer.w),
    inner.y + inner.h - (outer.y + outer.h),
  );
}

function shared(a, b) {
  return Math.min(
    Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x),
    Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y),
  );
}

function faults({ boxes }) {
  const found = [];
  for (const [i, { name, box, ink }] of boxes.entries()) {
    if (ink !== null && past(ink, box) > TOLERANCE) {
      found.push(`${name} has ink ${past(ink, box).toFixed(1)} past its box`);
    }
    if (past(box, WHOLE) > TOLERANCE) {
      found.push(`${name} is ${past(box, WHOLE).toFixed(1)} past the stage`);
    }
    for (const other of boxes.slice(i + 1)) {
      if (shared(box, other.box) > TOLERANCE) found.push(`${name} overlaps ${other.name}`);
    }
  }
  return found;
}

function middle(boxes) {
  const left = Math.min(...boxes.map(({ box }) => box.x));
  const top = Math.min(...boxes.map(({ box }) => box.y));
  const right = Math.max(...boxes.map(({ box }) => box.x + box.w));
  const bottom = Math.max(...boxes.map(({ box }) => box.y + box.h));
  return [(left + right) / 2, (top + bottom) / 2];
}

function named(layout, pattern) {
  return layout.boxes.filter(({ name }) => pattern.test(name));
}

function wide(value) {
  if (typeof value === "string") return value.replace(/[A-Za-z0-9]/g, "W");
  if (Array.isArray(value)) return value.map(wide);
  if (value === null || typeof value !== "object") return value;
  return Object.fromEntries(
    Object.entries(value).map(([key, each]) => [key, key === "kind" ? each : wide(each)]),
  );
}

function colored(layout, role) {
  return layout.records.map(({ record }) => record).filter((record) => record.role === role);
}

function extent(record) {
  const xs = record.points.map(([x]) => x);
  const ys = record.points.map(([, y]) => y);
  return {
    x: Math.min(...xs),
    y: Math.min(...ys),
    w: Math.max(...xs) - Math.min(...xs),
    h: Math.max(...ys) - Math.min(...ys),
  };
}

function covers(record, box) {
  return past(box, extent(record)) <= TOLERANCE;
}

function ringed(layout) {
  const rings = colored(layout, "accent").filter(
    (record) => record.kind === "stroke" && record.closed && record.width === "bold",
  );
  assert.equal(rings.length, 1);
  return rings[0];
}

// How far ink stays, left and right, from the inner edge of a stroke drawn on a rect.
function clear(ink, rect, width) {
  const half = THEME.widths[width] / 2;
  return Math.min(ink.x - (rect.x + half), rect.x + rect.w - half - (ink.x + ink.w));
}

// A column with room to spare is as wide as its widest cell and the padding every cell has.
function padding() {
  const spare = { kind: "table", header: ["a", "b"], rows: [["W".repeat(8), "b"]], mark: null };
  const layout = laid(spare, fixed);
  const { box, ink } = layout.boxes.find(({ name }) => name === "row 1 cell 1");
  return (box.w - ink.w) / layout.size;
}

function wrapped(layout, name) {
  const { box } = layout.boxes.find((each) => each.name === name);
  const rows = new Map();
  for (const { record } of layout.records) {
    if (record.kind !== "glyph") continue;
    if (past({ x: record.x, y: record.y, w: 0, h: 0 }, box) < 0) rows.set(record.y, record);
  }
  const room = box.w - padding() * layout.size;
  const lines = [...rows.values()].map(({ id }) => id);
  const [{ scale }] = rows.values();
  const fits = (line) => labelled.get({ label: line }).width * scale <= room;
  return { lines, fits };
}

function refused(check, cases) {
  return Object.entries(cases)
    .filter(([, value]) => check(value) !== false)
    .map(([name]) => name);
}

test("checkPicture accepts each state", () => {
  assert.equal(STATES.length, 8);
  for (const state of STATES) assert.equal(checkPicture(state.picture), true, state.name);
  assert.equal(checkPicture(null), true);
  assert.deepEqual(
    [ARRAY.cells.length, TABLE.header.length, TABLE.rows.length, CHAIN.steps.length],
    [
      LIMITS.ARRAY_CELLS_MAX,
      LIMITS.TABLE_COLUMNS_MAX,
      LIMITS.TABLE_ROWS_MAX,
      LIMITS.CHAIN_STEPS_MAX,
    ],
  );
  assert.equal(checkPicture({ ...CHAIN, steps: ["x".repeat(90)], mark: 1 }), true);
  assert.equal(checkPicture({ ...TABLE, rows: [], mark: null }), true);
});

test("checkParts accepts each state", () => {
  for (const state of STATES) assert.equal(checkParts(state.parts), true, state.name);
  assert.equal(TWELVE.length, LIMITS.OUTLINE_PARTS_MAX);
  assert.equal(TWELVE[0].name.length, LIMITS.OUTLINE_PART_NAME_CHARS_MAX);
  assert.equal(checkParts([]), true);
  assert.equal(checkParts([{ n: 1, name: "which moves", group: null, state: "here" }]), true);
});

test("checkPicture refuses what is not a picture", () => {
  const cells = ARRAY.cells;
  assert.deepEqual(
    refused(checkPicture, {
      "an unknown kind": { ...CHAIN, kind: "graph" },
      "an extra key": { ...ARRAY, colour: "red" },
      "a missing key": { kind: "array", cells, arrows: [] },
      "a cell that is a number": { ...ARRAY, cells: [7, ...cells.slice(1)] },
      "17 cells": { ...ARRAY, cells: [...cells, "7"] },
      "no cells": { ...ARRAY, cells: [], arrows: [], mark: null },
      "a cell of 7 characters": { ...ARRAY, cells: ["1000003", ...cells.slice(1)] },
      "an arrow at cell 0": { ...ARRAY, arrows: [{ label: "left", cell: 0 }] },
      "an arrow past the last cell": { ...ARRAY, arrows: [{ label: "left", cell: 17 }] },
      "an arrow with an extra key": { ...ARRAY, arrows: [{ label: "left", cell: 1, tip: 2 }] },
      "four arrows": { ...ARRAY, arrows: [1, 2, 3, 4].map((cell) => ({ label: "a", cell })) },
      "an arrow label of 11 characters": {
        ...ARRAY,
        arrows: [{ label: "x".repeat(11), cell: 1 }],
      },
      "a row shorter than the header": { ...TABLE, rows: [TABLE.rows[0].slice(1)], mark: null },
      "a header of one column": { ...TABLE, header: ["step"], rows: [], mark: null },
      "a header of 7 columns": {
        ...TABLE,
        header: Array.from({ length: LIMITS.TABLE_COLUMNS_MAX + 1 }, () => "step"),
        rows: [],
        mark: null,
      },
      "a header cell of 15 characters": {
        ...TABLE,
        header: ["x".repeat(LIMITS.TABLE_HEADER_CELL_CHARS_MAX + 1), ...TABLE.header.slice(1)],
      },
      "a row cell of 29 characters": {
        ...TABLE,
        rows: [
          ["x".repeat(LIMITS.TABLE_ROW_CELL_CHARS_MAX + 1), ...TABLE.rows[0].slice(1)],
          ...TABLE.rows.slice(1),
        ],
      },
      "nine rows": { ...TABLE, rows: [...TABLE.rows, TABLE.rows[0]] },
      "a row that is a string": { ...TABLE, rows: ["a, b, c, d, e, f"], mark: null },
      "a step of 91 characters": { ...CHAIN, steps: ["x".repeat(91)], mark: null },
      "seven steps": { ...CHAIN, steps: [...CHAIN.steps, "one more"] },
      "a string holding a newline": { ...CHAIN, steps: ["first\nsecond"], mark: null },
      "a string holding an accent": { ...ARRAY, cells: ["caf\u00e9", ...cells.slice(1)] },
      "an empty string": { ...CHAIN, steps: [""], mark: null },
      "a list with a hole": { ...CHAIN, steps: structuredClone([, "second"]), mark: null },
      "a kind in a list": { ...CHAIN, kind: ["chain"] },
      "a mark past the last item": { ...CHAIN, mark: CHAIN.steps.length + 1 },
      "a mark on a table with no rows": { ...TABLE, rows: [], mark: 1 },
      "a mark of 0": { ...ARRAY, mark: 0 },
      "a mark that is a string": { ...ARRAY, mark: "9" },
      "a list": [ARRAY],
      "a string": "array",
      "nothing at all": undefined,
    }),
    [],
  );
});

test("checkParts refuses what is not an outline", () => {
  const rest = TWELVE.slice(1);
  assert.deepEqual(
    refused(checkParts, {
      "13 parts": [...TWELVE, { ...TWELVE[11], n: 13 }],
      "a state done": [{ ...TWELVE[0], state: "done" }, ...rest],
      "n out of order": [TWELVE[1], TWELVE[0], ...TWELVE.slice(2)],
      "n starting at 0": TWELVE.map((part) => ({ ...part, n: part.n - 1 })),
      "a name of 49 characters": [{ ...TWELVE[0], name: "x".repeat(49) }, ...rest],
      "a group that is a number": [{ ...TWELVE[0], group: 7 }],
      "a group of 33 characters": [
        { ...TWELVE[0], group: "g".repeat(LIMITS.OUTLINE_GROUP_NAME_CHARS_MAX + 1) },
      ],
      "five groups": TWELVE.map((part) => ({
        ...part,
        group: `group ${Math.ceil(part.n / 2.5)}`,
      })),
      "a name holding a tab": [{ ...TWELVE[0], name: "which\tmoves" }, ...rest],
      "an extra key": [{ ...TWELVE[0], note: "x" }, ...rest],
      "a missing group": [{ n: 1, name: "which moves", state: "here" }],
      "a part that is a list": [["which moves"]],
      "a list with a hole": structuredClone([, TWELVE[1]]),
      "an object": { parts: TWELVE },
      "null": null,
    }),
    [],
  );
});

test("every state fits with real glyphs", async () => {
  const glyphs = await real();
  for (const state of STATES) {
    const layout = laid(state.picture, glyphs);
    assert.deepEqual(faults(layout), [], state.name);
    assert.deepEqual(
      layout.records.filter(({ record }) => checkRecord(record, THEME) !== null),
      [],
      state.name,
    );
    assert.equal(
      layout.records.every(({ id }) => id.startsWith("board:")),
      true,
      state.name,
    );
    assert.equal(new Set(layout.records.map(({ id }) => id)).size, layout.records.length);
    if (state.picture === null) continue;
    assert.ok(layout.records.length > 0, state.name);
    const [x, y] = middle(state.picture.kind === "array" ? named(layout, /^cell/) : layout.boxes);
    assert.ok(Math.abs(x - WHOLE.w / 2) < 1e-6, `${state.name} is centred on ${x}`);
    if (state.picture.kind !== "array") {
      assert.ok(Math.abs(y - WHOLE.h / 2) < 1e-6, `${state.name} is centred on ${y}`);
    }
  }
});

test("the limits keep their smallest sizes", async () => {
  const glyphs = await real();
  const sizes = LIMIT_STATES.map((name) => laid(BY_NAME[name].picture, glyphs).size);
  assert.ok(sizes[0] >= 18, `array ${sizes[0]}`);
  assert.ok(sizes[1] >= 21, `table ${sizes[1]}`);
  assert.ok(sizes[2] >= 25, `chain ${sizes[2]}`);
});

test("the widest letters still fit", async () => {
  const glyphs = await real();
  for (const name of LIMIT_STATES) {
    const picture = wide(BY_NAME[name].picture);
    assert.equal(checkPicture(picture), true, name);
    assert.deepEqual(faults(laid(picture, glyphs)), [], name);
  }
  assert.equal(wide(ARRAY).cells[0], "WWWWWW");
});

test("an array has a box per cell and per arrow label", async () => {
  const layout = laid(BY_NAME.open.picture, await real());
  assert.deepEqual(
    layout.boxes.map(({ name }) => name).sort(),
    ["arrow label 1", "arrow label 2", "cell 1", "cell 2", "cell 3", "cell 4", "cell 5", "cell 6"],
  );
  const cells = [1, 2, 3, 4, 5, 6].map(
    (n) => layout.boxes.find(({ name }) => name === `cell ${n}`).box,
  );
  for (const [i, box] of cells.entries()) {
    assert.ok(Math.abs(box.w - cells[0].w) < 1e-9 && Math.abs(box.h - cells[0].h) < 1e-9);
    assert.ok(Math.abs(box.y - cells[0].y) < 1e-9);
    assert.ok(Math.abs(box.x - (cells[0].x + i * cells[0].w)) < 1e-9, `cell ${i + 1}`);
  }
  for (const label of named(layout, /^arrow label/)) {
    assert.ok(label.box.y >= cells[0].y + cells[0].h, label.name);
  }
  assert.deepEqual(Object.keys(layout).sort(), ["boxes", "records", "size"]);
  for (const each of layout.boxes) {
    assert.deepEqual(Object.keys(each).sort(), ["box", "ink", "name"]);
    assert.deepEqual(Object.keys(each.box).sort(), ["h", "w", "x", "y"]);
    assert.deepEqual(Object.keys(each.ink).sort(), ["h", "w", "x", "y"]);
  }
});

test("arrows that share a cell do not cross their labels", async () => {
  const glyphs = await real();
  const labels = (layout) =>
    [1, 2, 3].map((n) => layout.boxes.find(({ name }) => name === `arrow label ${n}`).box);
  assert.deepEqual(
    ARRAY.arrows.map(({ cell }) => cell),
    [8, 9, 10],
  );
  for (const cells of [
    [8, 9, 10],
    [9, 9, 9],
    [1, 1, 2],
    [16, 16, 16],
  ]) {
    const arrows = ARRAY.arrows.map((arrow, i) => ({ ...arrow, cell: cells[i] }));
    const layout = laid({ ...ARRAY, arrows }, glyphs);
    const [first, second, third] = labels(layout);
    assert.ok(first.x + first.w <= second.x, `${cells}: 1 before 2`);
    assert.ok(second.x + second.w <= third.x, `${cells}: 2 before 3`);
    assert.deepEqual(faults(layout), [], String(cells));
  }
  const swapped = [ARRAY.arrows[2], ARRAY.arrows[1], ARRAY.arrows[0]];
  const [right, middle, left] = labels(laid({ ...ARRAY, arrows: swapped }, glyphs));
  assert.ok(left.x + left.w <= middle.x && middle.x + middle.w <= right.x);
});

test("a marked item carries the accent", async () => {
  const glyphs = await real();
  const climbed = BY_NAME.climbed.picture;
  const layout = laid(climbed, glyphs);
  const tints = colored(layout, "accent").filter(
    (record) => record.kind === "fill" && record.opacity === 0.12,
  );
  assert.equal(tints.length, 1);
  const row = (n) => named(layout, new RegExp(`^row ${n} cell`)).map(({ box }) => box);
  assert.equal(climbed.mark, 2);
  assert.equal(row(2).every((box) => covers(tints[0], box)), true);
  assert.equal(row(1).some((box) => covers(tints[0], box)), false);
  assert.equal(row(3).some((box) => covers(tints[0], box)), false);
  assert.deepEqual(colored(laid({ ...climbed, mark: null }, glyphs), "accent"), []);
  assert.equal(colored(laid({ ...ARRAY, mark: null, arrows: [] }, glyphs), "accent").length, 0);
  assert.ok(colored(laid({ ...ARRAY, arrows: [] }, glyphs), "accent").length > 0);
});

test("a marked cell's ring sits on the cell's edge", async () => {
  const layout = laid(ARRAY, await real());
  const records = layout.records.map(({ record }) => record);
  const ring = ringed(layout);
  const { box } = layout.boxes.find(({ name }) => name === `cell ${ARRAY.mark}`);
  const rect = extent(ring);
  assert.equal(ring.points.length, 4);
  for (const key of ["x", "y", "w", "h"]) {
    assert.ok(Math.abs(rect[key] - box[key]) < 1e-9, `${key} is ${rect[key]}, not ${box[key]}`);
  }
  const border = records.findLastIndex(
    (record) => record.kind === "stroke" && record.role === "primary",
  );
  assert.ok(border >= 0 && records.indexOf(ring) > border);
});

test("a marked cell's number keeps clear of its ring", async () => {
  const glyphs = await real();
  for (const picture of [ARRAY, wide(ARRAY)]) {
    const unmarked = named(laid({ ...picture, mark: null }, glyphs), /^cell/);
    assert.equal(unmarked.length, LIMITS.ARRAY_CELLS_MAX);
    for (const [i, { name, box, ink }] of unmarked.entries()) {
      const layout = laid({ ...picture, mark: i + 1 }, glyphs);
      const marked = layout.boxes.find((each) => each.name === name);
      const gap = clear(marked.ink, extent(ringed(layout)), "bold");
      const usual = clear(ink, box, "regular");
      assert.ok(
        gap >= usual / 2 && gap >= 3,
        `${name} of ${picture.cells[i]} keeps ${gap} from its ring and ${usual} unmarked`,
      );
    }
  }
});

test("a table grows by a row without moving its header", async () => {
  const glyphs = await real();
  const climbed = BY_NAME.climbed.picture;
  const header = (rows, mark) =>
    named(laid({ ...climbed, rows, mark }, glyphs), /^header/).map(({ name, box }) => [
      name,
      box.x,
      box.w,
    ]);
  const three = header(climbed.rows, 2);
  assert.deepEqual(
    three.map(([name]) => name),
    ["header 1", "header 2", "header 3", "header 4", "header 5"],
  );
  assert.deepEqual(header([climbed.rows[1]], 1), three);
  assert.deepEqual(header(climbed.rows.slice(0, 2), 2), three);
});

test("a long cell wraps between words", () => {
  const long = "the two add up to just 10997";
  assert.equal(long.length, LIMITS.TABLE_ROW_CELL_CHARS_MAX);
  const picture = {
    kind: "table",
    header: ["a", "b", "c", "d", "e", "f"],
    rows: [[long, long, long, long, long, "one"]],
    mark: null,
  };
  const layout = laid(picture, fixed);
  const box = (c) => layout.boxes.find(({ name }) => name === `row 1 cell ${c}`);
  assert.ok(box(1).ink.h > 1.5 * box(6).ink.h, `${box(1).ink.h} against ${box(6).ink.h}`);
  assert.ok(box(1).box.h > 1.5 * layout.boxes.find(({ name }) => name === "header 1").box.h);
  assert.deepEqual(faults(layout), []);
  const glyphs = layout.records.filter(({ record }) => record.kind === "glyph");
  assert.equal(glyphs.length, 6 + 5 * long.replaceAll(" ", "").length + 3);
  const unbroken = { ...picture, rows: [["W".repeat(28), ...picture.rows[0].slice(1)]] };
  assert.deepEqual(faults(laid(unbroken, fixed)), []);
  const short = "just 10997 the two add up to";
  assert.equal(short.length, long.length);
  for (const text of [long, short]) {
    const rows = [[text, ...picture.rows[0].slice(1)]];
    const { lines, fits } = wrapped(laid({ ...picture, rows }, labelled), "row 1 cell 1");
    assert.equal(lines.join(" "), text);
    for (const [n, line] of lines.entries()) {
      assert.equal(fits(line), true, line);
      if (n === 0) continue;
      const more = `${lines[n - 1]} ${line.split(" ")[0]}`;
      assert.equal(fits(more), false, `"${more}" would have fitted`);
    }
    if (text === long) continue;
    const part = lines.some((line, n) => n > 0 && fits(`${lines[n - 1]} ${line[0]}`));
    assert.equal(part, true, `no line of ${lines.join("|")} had room for part of the next word`);
  }
});

test("a word wider than its line breaks at the character that would overflow", () => {
  const word = "W".repeat(26);
  const other = "the two add up to just 10997";
  const picture = {
    kind: "table",
    header: ["a", "b", "c", "d", "e", "f"],
    rows: [[word, other, other, other, other, "one"]],
    mark: null,
  };
  const layout = laid(picture, labelled);
  const { lines, fits } = wrapped(layout, "row 1 cell 1");
  assert.equal(lines.join(""), word);
  assert.ok(lines.length > 2 && lines.at(-1).length < lines[0].length, lines.join("|"));
  for (const [n, line] of lines.entries()) {
    assert.equal(fits(line), true, line);
    if (n > 0) assert.equal(fits(lines[n - 1] + line[0]), false, `line ${n} had room`);
  }
  assert.deepEqual(faults(layout), []);
});

test("a table's border is rounded", () => {
  const layout = laid(BY_NAME.climbed.picture, fixed);
  const borders = layout.records
    .map(({ record }) => record)
    .filter((record) => record.kind === "stroke" && record.closed);
  assert.equal(borders.length, 1);
  const [border] = borders;
  assert.deepEqual([border.width, border.role, border.opacity], ["regular", "primary", 1]);
  const xs = layout.boxes.flatMap(({ box }) => [box.x, box.x + box.w]);
  const ys = layout.boxes.flatMap(({ box }) => [box.y, box.y + box.h]);
  const [left, right] = [Math.min(...xs), Math.max(...xs)];
  const [top, bottom] = [Math.min(...ys), Math.max(...ys)];
  assert.equal(covers(border, { x: left, y: top, w: right - left, h: bottom - top }), true);
  const radius = 6;
  const turned = new Set();
  for (const [x, y] of border.points) {
    const dx = Math.max(left + radius - x, 0, x - (right - radius));
    const dy = Math.max(top + radius - y, 0, y - (bottom - radius));
    const out = Math.hypot(dx, dy);
    assert.ok(
      Math.abs(out - radius) < 1e-9,
      `${x}, ${y} is ${out} from the table drawn in by ${radius}`,
    );
    if (dx > 0 && dy > 0) turned.add(`${x < left + radius} ${y < top + radius}`);
  }
  assert.equal(turned.size, 4);
});

test("a chain numbers its steps from one", async () => {
  const glyphs = await real();
  const chain = BY_NAME.chain.picture;
  const layout = laid(chain, glyphs);
  assert.deepEqual(
    layout.boxes.map(({ name }) => name),
    ["step 1", "step 2", "step 3", "step 4"],
  );
  for (const [i, { box }] of layout.boxes.entries()) {
    if (i > 0) assert.ok(box.y >= layout.boxes[i - 1].box.y + layout.boxes[i - 1].box.h);
  }
  const rings = layout.records
    .map(({ record }) => record)
    .filter((record) => record.kind === "stroke" && record.closed);
  assert.deepEqual(
    rings.map(({ role }) => role),
    ["muted", "accent", "muted", "muted"],
  );
  assert.equal(chain.mark, 2);
  const records = layout.records.map(({ record }) => record);
  for (const [i, ring] of rings.entries()) {
    const number = records[records.indexOf(ring) + 1];
    assert.equal(number.d, glyphs.get({ label: String(i + 1) }).glyphs[0].d, `step ${i + 1}`);
    assert.equal(number.role, ring.role);
  }
  const bands = colored(layout, "accent").filter((record) => record.kind === "fill");
  assert.equal(bands.length, 1);
  assert.equal(bands[0].opacity, 0.12);
  assert.equal(covers(bands[0], layout.boxes[1].box), true);
  assert.deepEqual(colored(laid({ ...chain, mark: null }, glyphs), "accent"), []);
});

test("null lays out nothing", () => {
  assert.deepEqual(laid(null, fixed), { records: [], boxes: [], size: null });
});

test("layout is the same twice", async () => {
  const glyphs = await real();
  for (const state of STATES) {
    assert.deepEqual(laid(state.picture, glyphs), laid(state.picture, glyphs), state.name);
    assert.deepEqual(
      laid(state.picture, glyphs),
      laid(structuredClone(state.picture), createGlyphCache(createTypeset(await mathjax()))),
      state.name,
    );
  }
});

test("picture text becomes glyph outlines and never markup", async () => {
  const steps = ["<b>&\"'</b>", "<img src=x onerror=alert(1)>"];
  const layout = laid({ kind: "chain", steps, mark: 1 }, await real());
  assert.deepEqual(faults(layout), []);
  for (const { record } of layout.records) {
    assert.equal(checkRecord(record, THEME), null);
    if (record.kind === "glyph") assert.match(record.d, /^[MLCZ0-9 .-]+$/);
  }
  assert.equal(JSON.stringify(layout).includes("img"), false);
});

test("text with nowhere to break still fits", async () => {
  const glyphs = await real();
  const w = (count) => "W".repeat(count);
  const last = LIMITS.ARRAY_CELLS_MAX;
  const label = w(LIMITS.ARRAY_ARROW_LABEL_CHARS_MAX);
  const crowded = (cell) => ({
    kind: "array",
    cells: Array.from({ length: last }, () => w(LIMITS.ARRAY_CELL_CHARS_MAX)),
    arrows: [cell, cell, cell].map((at) => ({ label, cell: at })),
    mark: cell,
  });
  const row = Array.from({ length: LIMITS.TABLE_COLUMNS_MAX }, () =>
    w(LIMITS.TABLE_ROW_CELL_CHARS_MAX),
  );
  const cases = {
    "three arrows on the first cell": crowded(1),
    "three arrows on the last cell": crowded(last),
    "a table of unbroken cells": {
      kind: "table",
      header: row.map(() => w(LIMITS.TABLE_HEADER_CELL_CHARS_MAX)),
      rows: Array.from({ length: LIMITS.TABLE_ROWS_MAX }, () => row),
      mark: LIMITS.TABLE_ROWS_MAX,
    },
    "one wide column": {
      kind: "table",
      header: ["a", "b", "c"],
      rows: [["1", "2", row[0]]],
      mark: null,
    },
    "a chain of unbroken steps": {
      kind: "chain",
      steps: Array.from({ length: LIMITS.CHAIN_STEPS_MAX }, () => w(LIMITS.CHAIN_STEP_CHARS_MAX)),
      mark: 1,
    },
    "steps of three long words": {
      kind: "chain",
      steps: Array.from({ length: LIMITS.CHAIN_STEPS_MAX }, () => `${w(30)} ${w(30)} ${w(28)}`),
      mark: null,
    },
    "letters that overhang": {
      kind: "array",
      cells: ["jjjjjj", "ffffff"],
      arrows: [
        { label: "jjjjjfffff", cell: 1 },
        { label: "half", cell: 2 },
      ],
      mark: null,
    },
    "every mark of punctuation": {
      kind: "chain",
      steps: ["{[(|/\\$@#%^&*_+=~`'\")]} <b> j f g y Q"],
      mark: 1,
    },
    "cells of spaces": { kind: "table", header: [" ", "  "], rows: [[" ", "a"]], mark: 1 },
    "a header alone": { kind: "table", header: ["a", "b"], rows: [], mark: null },
    "no steps": { kind: "chain", steps: [], mark: null },
  };
  for (const [name, picture] of Object.entries(cases)) {
    assert.equal(checkPicture(picture), true, name);
    for (const cache of [glyphs, fixed]) {
      const layout = laid(picture, cache);
      assert.deepEqual(faults(layout), [], name);
      assert.deepEqual(
        layout.records.filter(({ record }) => checkRecord(record, THEME) !== null),
        [],
        name,
      );
    }
  }
  const blank = laid(cases["cells of spaces"], glyphs).boxes.map(({ name, ink }) => [
    name,
    ink === null,
  ]);
  assert.deepEqual(blank, [
    ["header 1", true],
    ["header 2", true],
    ["row 1 cell 1", true],
    ["row 1 cell 2", false],
  ]);
  assert.deepEqual(laid(cases["no steps"], glyphs), { records: [], boxes: [], size: 46 });
  assert.equal(laid(cases["a table of unbroken cells"], glyphs).size, 21);
  assert.equal(laid(cases["a chain of unbroken steps"], glyphs).size, 25);
  assert.equal(laid(crowded(1), glyphs).size, 18);
});
