import { createGlyphCache, glyphRecords } from "./glyphs.mjs";
import { SurfaceFailure } from "./surface.mjs";

export const ENTRY_MS = 400;

export const LIMITS = Object.freeze({
  OUTLINE_PARTS_MIN: 3,
  OUTLINE_PARTS_FIRST_MAX: 10,
  OUTLINE_PARTS_MAX: 12,
  OUTLINE_GROUPS_MAX: 4,
  OUTLINE_PART_NAME_CHARS_MAX: 48,
  OUTLINE_GROUP_NAME_CHARS_MAX: 32,
  ARRAY_CELLS_MIN: 1,
  ARRAY_CELLS_MAX: 16,
  ARRAY_CELL_CHARS_MAX: 6,
  ARRAY_ARROWS_MAX: 3,
  ARRAY_ARROW_LABEL_CHARS_MAX: 10,
  TABLE_COLUMNS_MIN: 2,
  TABLE_COLUMNS_MAX: 6,
  TABLE_HEADER_CELL_CHARS_MAX: 14,
  TABLE_ROW_CELL_CHARS_MAX: 28,
  TABLE_ROWS_MAX: 8,
  CHAIN_STEPS_MAX: 6,
  CHAIN_STEP_CHARS_MAX: 90,
});

const PLAIN = /^[\x20-\x7e]+$/;
const STATES = ["left", "here", "passed"];

function keyed(value, expected) {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  return (
    Object.keys(value).length === expected.length &&
    expected.every((key) => Object.hasOwn(value, key))
  );
}

function text(value, cap) {
  return typeof value === "string" && value.length <= cap && PLAIN.test(value);
}

// every() passes over a hole, and a list that crossed postMessage can hold one
function listOf(value, min, max, fits) {
  if (!Array.isArray(value) || value.length < min || value.length > max) return false;
  for (let i = 0; i < value.length; i += 1) {
    if (!fits(value[i], i)) return false;
  }
  return true;
}

function within(value, count) {
  return Number.isInteger(value) && value >= 1 && value <= count;
}

function marks(mark, count) {
  return mark === null || within(mark, count);
}

function part(value, i) {
  return (
    keyed(value, ["n", "name", "group", "state"]) &&
    value.n === i + 1 &&
    text(value.name, LIMITS.OUTLINE_PART_NAME_CHARS_MAX) &&
    (value.group === null || text(value.group, LIMITS.OUTLINE_GROUP_NAME_CHARS_MAX)) &&
    STATES.includes(value.state)
  );
}

export function checkParts(value) {
  if (!listOf(value, 0, LIMITS.OUTLINE_PARTS_MAX, part)) return false;
  const groups = value.filter((one, i) => i === 0 || one.group !== value[i - 1].group);
  return groups.length <= LIMITS.OUTLINE_GROUPS_MAX;
}

function array(picture) {
  return (
    keyed(picture, ["kind", "cells", "arrows", "mark"]) &&
    listOf(picture.cells, LIMITS.ARRAY_CELLS_MIN, LIMITS.ARRAY_CELLS_MAX, (cell) =>
      text(cell, LIMITS.ARRAY_CELL_CHARS_MAX),
    ) &&
    listOf(
      picture.arrows,
      0,
      LIMITS.ARRAY_ARROWS_MAX,
      (arrow) =>
        keyed(arrow, ["label", "cell"]) &&
        text(arrow.label, LIMITS.ARRAY_ARROW_LABEL_CHARS_MAX) &&
        within(arrow.cell, picture.cells.length),
    ) &&
    marks(picture.mark, picture.cells.length)
  );
}

function table(picture) {
  return (
    keyed(picture, ["kind", "header", "rows", "mark"]) &&
    listOf(picture.header, LIMITS.TABLE_COLUMNS_MIN, LIMITS.TABLE_COLUMNS_MAX, (cell) =>
      text(cell, LIMITS.TABLE_HEADER_CELL_CHARS_MAX),
    ) &&
    listOf(picture.rows, 0, LIMITS.TABLE_ROWS_MAX, (row) =>
      listOf(row, picture.header.length, picture.header.length, (cell) =>
        text(cell, LIMITS.TABLE_ROW_CELL_CHARS_MAX),
      ),
    ) &&
    marks(picture.mark, picture.rows.length)
  );
}

function chain(picture) {
  return (
    keyed(picture, ["kind", "steps", "mark"]) &&
    listOf(picture.steps, 0, LIMITS.CHAIN_STEPS_MAX, (step) =>
      text(step, LIMITS.CHAIN_STEP_CHARS_MAX),
    ) &&
    marks(picture.mark, picture.steps.length)
  );
}

export function checkPicture(value) {
  if (value === null) return true;
  switch (value?.kind) {
    case "array":
      return array(value);
    case "table":
      return table(value);
    case "chain":
      return chain(value);
    default:
      return false;
  }
}

const EM = 1000;
// What belongs to no one cell, row or step enters only when the whole picture does.
const REST = "rest";
// A line's baseline sits this far under its middle, which centres a capital or a digit on it.
const BASELINE = 0.34;
// A glyph may reach this far past its advance, as an f does to the right and a j to the left.
const OVERHANG = 0.06;
// A column as wide as its widest cell holds that cell on one line whatever the rounding.
const SLACK = 1e-6;
const SQUEEZE = 0.95;
const TINT = 0.12;
const GROUND = 0.05;
const RULE = 0.4;
const WIDE = 1440;
const TALL = 820;
const ROUND = 24;
const CELL = { side: 132, pad: 18, least: 18, fill: 0.46, under: 3 };
const ARROW = {
  sizes: [36, 30],
  roomy: 8,
  drop: 112,
  leading: 1.3,
  tip: 16,
  tail: 8,
  head: 20,
  wing: 9,
  seat: 4,
  turn: 0.32,
  fan: 30,
  gap: 30,
  edge: 40,
  under: 2,
};
const TABLE = {
  sizes: [44, 38, 33, 29, 26, 23, 21],
  leading: 1.25,
  least: 3.2,
  side: 0.7,
  top: 0.34,
  bottom: 0.3,
  corner: 6,
};
const CHAIN = {
  sizes: [46, 41, 36, 32, 28, 25],
  wide: 1320,
  leading: 1.34,
  gap: 0.3,
  top: 0.32,
  bottom: 0.36,
  left: 0.5,
  right: 0.7,
  column: 1.7,
  gutter: 0.7,
  number: 0.62,
  ring: 2.2,
  corner: 0.5,
};

function sum(values) {
  return values.reduce((total, value) => total + value, 0);
}

function rect(x, y, w, h) {
  return [
    [x, y],
    [x + w, y],
    [x + w, y + h],
    [x, y + h],
  ];
}

function arc([cx, cy], r, from, to) {
  return Array.from({ length: ROUND + 1 }, (_, n) => {
    const angle = from + ((to - from) * n) / ROUND;
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
  });
}

function rounded(x, y, w, h, r) {
  const quarter = Math.PI / 2;
  return [
    ...arc([x + w - r, y + r], r, -quarter, 0),
    ...arc([x + w - r, y + h - r], r, 0, quarter),
    ...arc([x + r, y + h - r], r, quarter, 2 * quarter),
    ...arc([x + r, y + r], r, 2 * quarter, 3 * quarter),
  ];
}

function reach({ record }) {
  if (record.kind !== "glyph") return record.points;
  const points = [];
  let at = [0, 0];
  for (const [, letter, numbers] of record.d.matchAll(/([A-Za-z])([^A-Za-z]*)/g)) {
    const values = (numbers.match(/-?[\d.]+/g) ?? []).map(Number);
    const pairs = [];
    if (letter === "H") pairs.push([values[0], at[1]]);
    else if (letter === "V") pairs.push([at[0], values[0]]);
    else for (let i = 0; i < values.length; i += 2) pairs.push([values[i], values[i + 1]]);
    for (const pair of pairs) {
      at = pair;
      points.push([record.x + record.scale * pair[0], record.y + record.scale * pair[1]]);
    }
  }
  return points;
}

// A curve lies inside its control points, so their extent holds every glyph's ink.
function inked(records) {
  const points = records.flatMap(reach);
  if (points.length === 0) return null;
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const [left, top] = [Math.min(...xs), Math.min(...ys)];
  return { x: left, y: top, w: Math.max(...xs) - left, h: Math.max(...ys) - top };
}

function words(text) {
  return text.split(" ").filter((word) => word !== "");
}

function createSheet(glyphs, revealed) {
  const records = [];
  const boxes = [];
  let shown = revealed(REST);

  function put(record) {
    records.push({ id: `board:${records.length}`, record });
  }

  function span(label, size) {
    return (glyphs.get({ label }).width * size) / EM;
  }

  return {
    records,
    boxes,
    span,
    enter(key) {
      shown = revealed(key);
    },
    fill(points, role, opacity) {
      put({ kind: "fill", points, role, opacity: opacity * shown });
    },
    stroke(points, width, role, { opacity = 1, closed = false } = {}) {
      put({ kind: "stroke", points, width, role, opacity, progress: shown, closed });
    },
    line(label, { x, middle, size, role, align }) {
      const result = glyphs.get({ label });
      const at = {
        x: x - (align * result.width * size) / EM,
        y: middle + BASELINE * size - (result.height * size) / EM,
      };
      const placed = glyphRecords(result, { ...at, size, role, opacity: shown, reveal: shown });
      for (const { record } of placed) put(record);
    },
    wrap(text, room, size) {
      const fits = (line) => span(line, size) <= room + SLACK;
      const lines = [];
      let line = "";
      for (const word of words(text)) {
        const joined = line === "" ? word : `${line} ${word}`;
        if (fits(joined)) {
          line = joined;
          continue;
        }
        if (line !== "") lines.push(line);
        line = word;
        while (!fits(line)) {
          let cut = 1;
          while (fits(line.slice(0, cut + 1))) cut += 1;
          lines.push(line.slice(0, cut));
          line = line.slice(cut);
        }
      }
      if (line !== "") lines.push(line);
      return lines;
    },
    box(name, box, from) {
      boxes.push({ name, box, ink: inked(records.slice(from)) });
    },
    done: (size) => ({ records, boxes, size }),
  };
}

// Each label as near its arrow's tip as its neighbours and the edges allow.
function spread(wanted, widths, low, high, gap) {
  const apart = (i, j) => (widths[i] + widths[j]) / 2 + gap;
  const last = wanted.length - 1;
  const first = low + widths[0] / 2;
  const final = high - widths[last] / 2;
  const right = wanted.slice();
  for (let i = 0; i <= last; i += 1) {
    right[i] = Math.max(right[i], i === 0 ? first : right[i - 1] + apart(i - 1, i));
  }
  for (let i = last; i >= 0; i -= 1) {
    right[i] = Math.min(right[i], i === last ? final : right[i + 1] - apart(i, i + 1));
  }
  const left = wanted.slice();
  for (let i = last; i >= 0; i -= 1) {
    left[i] = Math.min(left[i], i === last ? final : left[i + 1] - apart(i, i + 1));
  }
  for (let i = 0; i <= last; i += 1) {
    left[i] = Math.max(left[i], i === 0 ? first : left[i - 1] + apart(i - 1, i));
  }
  return wanted.map((_, i) => (left[i] + right[i]) / 2);
}

function drawArray(picture, { theme, glyphs, revealed }) {
  const sheet = createSheet(glyphs, revealed);
  const count = picture.cells.length;
  const side = Math.min(CELL.side, WIDE / count);
  const cells = picture.cells.map((cell) => words(cell).join(" "));
  const room = side - CELL.pad;
  const widest = Math.max(...cells.map((cell) => sheet.span(cell, 1)));
  const size = Math.max(CELL.least, Math.min(CELL.fill * side, room / widest));
  const labelSize = ARROW.sizes[count > ARROW.roomy ? 1 : 0];
  const arrows = picture.arrows
    .map((arrow, i) => ({ cell: arrow.cell, label: words(arrow.label).join(" "), i }))
    .sort((a, b) => a.cell - b.cell || a.i - b.i);
  const label = ARROW.leading * labelSize;
  const below = arrows.length > 0 ? ARROW.drop + label + ARROW.under : CELL.under;
  const left = (theme.stage.width - count * side) / 2;
  const top = (theme.stage.height - side - below) / 2;
  const bottom = top + side;

  if (picture.mark !== null) {
    sheet.fill(rect(left + (picture.mark - 1) * side, top, side, side), "accent", TINT);
  }
  for (let i = 1; i < count; i += 1) {
    const x = left + i * side;
    sheet.enter(i + 1);
    sheet.stroke(
      [
        [x, top],
        [x, bottom],
      ],
      "regular",
      "primary",
    );
  }
  sheet.enter(REST);
  sheet.stroke(rect(left, top, count * side, side), "regular", "primary", { closed: true });
  if (picture.mark !== null) {
    const ring = rect(left + (picture.mark - 1) * side, top, side, side);
    sheet.stroke(ring, "bold", "accent", { closed: true });
  }
  for (const [i, cell] of cells.entries()) {
    const from = sheet.records.length;
    const own = Math.min(size, room / sheet.span(cell, 1));
    const at = { x: left + (i + 0.5) * side, middle: top + side / 2 };
    sheet.enter(i + 1);
    sheet.line(cell, { ...at, size: own, role: "primary", align: 0.5 });
    sheet.box(`cell ${i + 1}`, { x: left + i * side, y: top, w: side, h: side }, from);
  }
  sheet.enter(REST);

  const slack = 2 * OVERHANG * labelSize;
  const widths = arrows.map(({ label }) => sheet.span(label, labelSize) + slack);
  const tips = arrows.map((arrow) => {
    const sharing = arrows.filter((other) => other.cell === arrow.cell);
    const turn = sharing.indexOf(arrow) - (sharing.length - 1) / 2;
    return left + (arrow.cell - 0.5) * side + turn * Math.min(ARROW.turn * side, ARROW.fan);
  });
  const xs = spread(tips, widths, ARROW.edge, theme.stage.width - ARROW.edge, ARROW.gap);
  for (const [i, arrow] of arrows.entries()) {
    const tail = [xs[i], bottom + ARROW.drop - ARROW.tail];
    const tip = [tips[i], bottom + ARROW.tip];
    const length = Math.hypot(tip[0] - tail[0], tip[1] - tail[1]);
    const along = [(tip[0] - tail[0]) / length, (tip[1] - tail[1]) / length];
    const base = [tip[0] - along[0] * ARROW.head, tip[1] - along[1] * ARROW.head];
    const wing = [-along[1] * ARROW.wing, along[0] * ARROW.wing];
    const seat = [base[0] + along[0] * ARROW.seat, base[1] + along[1] * ARROW.seat];
    sheet.stroke([tail, seat], "regular", "accent");
    sheet.fill(
      [tip, [base[0] + wing[0], base[1] + wing[1]], [base[0] - wing[0], base[1] - wing[1]]],
      "accent",
      1,
    );
    const from = sheet.records.length;
    const at = { x: xs[i], middle: bottom + ARROW.drop + label / 2 };
    sheet.line(arrow.label, { ...at, size: labelSize, role: "primary", align: 0.5 });
    const box = { x: xs[i] - widths[i] / 2, y: bottom + ARROW.drop, w: widths[i], h: label };
    sheet.box(`arrow label ${arrow.i + 1}`, box, from);
  }
  return sheet.done(size);
}

// What is over an equal share gives way in proportion, so the whole comes to exactly the room.
function narrowed(sizes, room) {
  if (sum(sizes) <= room) return sizes;
  const share = room / sizes.length;
  const spare = room - sum(sizes.map((size) => Math.min(size, share)));
  const over = sum(sizes.map((size) => Math.max(0, size - share)));
  return sizes.map((size) => (size > share ? share + ((size - share) * spare) / over : size));
}

function tabled(sheet, grid, size) {
  const pad = 2 * TABLE.side * size;
  const natural = grid[0].map((_, c) => {
    const widest = Math.max(...grid.map((row) => sheet.span(words(row[c]).join(" "), size)));
    return Math.max(TABLE.least * size, widest + pad);
  });
  const widths = narrowed(natural, WIDE);
  const cells = grid.map((row) => row.map((text, c) => sheet.wrap(text, widths[c] - pad, size)));
  const heights = cells.map((row) => {
    const lines = Math.max(1, ...row.map((each) => each.length));
    return (lines * TABLE.leading + TABLE.top + TABLE.bottom) * size;
  });
  return { size, widths, cells, heights };
}

function drawTable(picture, { theme, glyphs, revealed }) {
  const sheet = createSheet(glyphs, revealed);
  const grid = [picture.header, ...picture.rows];
  let plan = null;
  for (const size of TABLE.sizes) {
    plan = tabled(sheet, grid, size);
    if (sum(plan.heights) <= TALL) break;
  }
  const { size, widths, cells } = plan;
  // At the smallest size a table still too tall holds its rows to the height it may have, and
  // each text that passes its cell is scaled down alone below.
  const heights = narrowed(plan.heights, TALL);
  const [wide, tall] = [sum(widths), sum(heights)];
  const left = (theme.stage.width - wide) / 2;
  const top = (theme.stage.height - tall) / 2;
  const xs = widths.map((_, c) => left + sum(widths.slice(0, c)));
  const ys = heights.map((_, r) => top + sum(heights.slice(0, r)));
  const across = (y) => [
    [left, y],
    [left + wide, y],
  ];

  sheet.enter(0);
  sheet.fill(rect(left, top, wide, heights[0]), "primary", GROUND);
  sheet.enter(REST);
  if (picture.mark !== null) {
    sheet.fill(rect(left, ys[picture.mark], wide, heights[picture.mark]), "accent", TINT);
  }
  for (let r = 1; r < ys.length; r += 1) {
    sheet.enter(r);
    sheet.stroke(across(ys[r]), "thin", "primary", { opacity: RULE });
  }
  sheet.enter(REST);
  for (const x of xs.slice(1)) {
    sheet.stroke(
      [
        [x, top],
        [x, top + tall],
      ],
      "thin",
      "primary",
      { opacity: RULE },
    );
  }
  if (picture.mark !== null) {
    const inset = theme.widths.regular / 2;
    sheet.stroke(across(ys[picture.mark] + inset), "regular", "accent");
    sheet.stroke(across(ys[picture.mark] + heights[picture.mark] - inset), "regular", "accent");
  }
  const border = rounded(left, top, wide, tall, TABLE.corner);
  sheet.stroke(border, "regular", "primary", { closed: true });
  for (const [r, row] of cells.entries()) {
    const room = heights[r] - (TABLE.top + TABLE.bottom) * size;
    sheet.enter(r);
    for (const [c, wrapped] of row.entries()) {
      const from = sheet.records.length;
      let own = size;
      let lines = wrapped;
      while (lines.length * TABLE.leading * own > room + SLACK) {
        own *= SQUEEZE;
        lines = sheet.wrap(grid[r][c], widths[c] - 2 * TABLE.side * size, own);
      }
      for (const [n, line] of lines.entries()) {
        const middle = ys[r] + TABLE.top * size + (n + 0.5) * TABLE.leading * own;
        const at = { x: xs[c] + widths[c] / 2, middle, size: own };
        sheet.line(line, { ...at, role: r === 0 ? "muted" : "primary", align: 0.5 });
      }
      const name = r === 0 ? `header ${c + 1}` : `row ${r} cell ${c + 1}`;
      sheet.box(name, { x: xs[c], y: ys[r], w: widths[c], h: heights[r] }, from);
    }
  }
  return sheet.done(size);
}

function chained(sheet, steps, size) {
  const room = CHAIN.wide - (CHAIN.left + CHAIN.column + CHAIN.gutter + CHAIN.right) * size;
  const lines = steps.map((step) => sheet.wrap(step, room, size));
  const heights = lines.map((each) => {
    const inside = Math.max(each.length * CHAIN.leading, CHAIN.ring * CHAIN.number);
    return (inside + CHAIN.top + CHAIN.bottom) * size;
  });
  const tall = sum(heights) + Math.max(0, steps.length - 1) * CHAIN.gap * size;
  return { size, lines, heights, tall };
}

function drawChain(picture, { theme, glyphs, revealed }) {
  const sheet = createSheet(glyphs, revealed);
  let plan = null;
  for (const size of CHAIN.sizes) {
    plan = chained(sheet, picture.steps, size);
    if (plan.tall <= TALL) break;
  }
  const { size, lines, heights, tall } = plan;
  const left = (theme.stage.width - CHAIN.wide) / 2;
  const r = (CHAIN.ring * CHAIN.number * size) / 2;
  let top = (theme.stage.height - tall) / 2;
  for (const [i, step] of lines.entries()) {
    const role = picture.mark === i + 1 ? "accent" : "muted";
    if (picture.mark === i + 1) {
      const band = rounded(left, top, CHAIN.wide, heights[i], CHAIN.corner * size);
      sheet.enter(REST);
      sheet.fill(band, "accent", TINT);
    }
    sheet.enter(i + 1);
    const from = sheet.records.length;
    const centre = [left + CHAIN.left * size + r, top + CHAIN.top * size + r];
    const ring = arc(centre, r - theme.widths.thin / 2, 0, 2 * Math.PI).slice(1);
    sheet.stroke(ring, "thin", role, { closed: true });
    const number = { x: centre[0], middle: centre[1], size: CHAIN.number * size };
    sheet.line(String(i + 1), { ...number, role, align: 0.5 });
    const x = left + (CHAIN.left + CHAIN.column + CHAIN.gutter) * size;
    for (const [n, line] of step.entries()) {
      const middle = top + (CHAIN.top + (n + 0.5) * CHAIN.leading) * size;
      sheet.line(line, { x, middle, size, role: "primary", align: 0 });
    }
    sheet.box(`step ${i + 1}`, { x: left, y: top, w: CHAIN.wide, h: heights[i] }, from);
    top += heights[i] + CHAIN.gap * size;
  }
  return sheet.done(size);
}

const DRAW = { array: drawArray, table: drawTable, chain: drawChain };

function items(picture) {
  if (picture === null) return new Map();
  if (picture.kind === "table") {
    return new Map([picture.header, ...picture.rows].map((row, r) => [r, JSON.stringify(row)]));
  }
  const texts = picture.kind === "array" ? picture.cells : picture.steps;
  return new Map(texts.map((text, i) => [i + 1, text]));
}

// Cells and steps count from 1 as a mark does; a table's header is its row 0.
export function entering(before, after) {
  const held = before?.kind === after?.kind ? items(before) : new Map();
  return [...items(after)]
    .filter(([index, item]) => held.get(index) !== item)
    .map(([index]) => index);
}

export function layoutPicture(picture, { theme, glyphs, fresh = [], progress = 1 }) {
  if (picture === null) return { records: [], boxes: [], size: null };
  const whole = fresh.length === items(picture).size;
  const revealed = (key) => ((key === REST ? whole : fresh.includes(key)) ? progress : 1);
  return DRAW[picture.kind](picture, { theme, glyphs, revealed });
}

export function createEntry({ surface, theme, typeset, clock }) {
  const starts = new Map();
  let held = [];
  let showing = null;
  let glyphs = null;
  let stop = null;

  function put(records) {
    for (const id of held) surface.drop(id);
    held = [];
    for (const { id, record } of records) {
      surface.put(id, record);
      held.push(id);
    }
  }

  function halt() {
    starts.clear();
    stop?.();
    stop = null;
  }

  function frame(now) {
    for (const [key, start] of starts) if (now - start >= ENTRY_MS) starts.delete(key);
    if (starts.size === 0) halt();
    const revealed = (key) => (starts.has(key) ? (now - starts.get(key)) / ENTRY_MS : 1);
    put(DRAW[showing.kind](showing, { theme, glyphs, revealed }).records);
    surface.present();
  }

  return (picture, settle = false) => {
    // The cache lives for one picture, so a lesson's pictures do not pile up in the frame.
    const cache = createGlyphCache(typeset);
    const { records, size } = layoutPicture(picture, { theme, glyphs: cache });
    try {
      put(records);
    } catch (error) {
      if (!(error instanceof SurfaceFailure)) throw error;
      put([]);
      halt();
      showing = null;
      surface.present();
      return { ok: false, reason: "surface" };
    }
    const now = clock.now();
    if (settle || picture === null) {
      starts.clear();
    } else {
      const indices = items(picture);
      const fresh = entering(showing, picture);
      for (const key of starts.keys()) if (key !== REST && !indices.has(key)) starts.delete(key);
      for (const index of fresh) starts.set(index, now);
      if (fresh.length === indices.size) starts.set(REST, now);
    }
    showing = picture;
    glyphs = cache;
    if (starts.size === 0) {
      halt();
      surface.present();
    } else {
      stop ??= clock.onFrame(frame);
      frame(now);
    }
    return { ok: true, kind: picture === null ? null : picture.kind, size };
  };
}
