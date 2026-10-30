import { curly, DATA } from "./data.mjs";
import { glyphRecords } from "./glyphs.mjs";
import { chain, crosses, leaderLine, PREFERRED_SIDE, rendered, TITLES } from "./labels.mjs";
import { radius } from "./primitives.mjs";
import { inkBox, rounded, STRUCTURES, textMarks } from "./structures.mjs";
import { SYSTEMS } from "./systems.mjs";

const EM = 1000;
const STRETCH_CAP = 2;
const NICE = [1, 2, 5];
const TICKS = [4, 8];
const DIGITS = 3;
const CURVE_POINTS = 64;
const TANGENT = 0.35;
const WHOLE = { low: 0, high: 1 };
const FILL = 0.35;
const FAINT = 0.4;
const STROKED = 0.5;
// A grid line's stretch shorter than this, in stage pixels, would show as a stray dot between
// two texts, so it is dropped.
const GRID_PIECE = 1;
const ROUND = 32;
const FIELD_REACH = 0.9;
const FIELD_SLACK = 1e-9;
const GRAPH_ASPECT = 16 / 9;
const WAVE_ROWS = 5;
const WAVE_DOTS = 10;
const WAVE_ROW_MOST = 48;
const MARK_FADE = 8;
const LAMBDA = { kind: "row", items: [{ kind: "symbol", name: "lambda" }] };
const AMPLITUDE = { kind: "row", items: [{ kind: "atom", text: "A", role: "ident" }] };
const CURVE_ROLES = ["accent", "highlight", "warning", "primary"];
// The math axis of the vendored font, where a minus sign sits, as a share of the text size: a
// legend's stroke drawn there runs through the middle of its label's lower-case letters.
const MATH_AXIS = 0.25;
const EXPONENT = /(\S)\^(\{([^{}]+)\}|-?\d+(?:\.\d+)?|[A-Za-z])/g;

function empty(extra = {}) {
  return { records: [], positions: {}, labels: [], dials: {}, ...extra };
}

function failed(object) {
  return { error: `${object.name} could not be evaluated` };
}

function role(object, fallback) {
  return Object.hasOwn(object.settings, "color") ? object.settings.color.name : fallback;
}

function number(tree, env, ctx) {
  const value = ctx.evaluate(tree, env, new ctx.Budget(ctx.theme.caps.work));
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function stage({ origin, scale }, [x, y]) {
  return [origin[0] + scale[0] * x, origin[1] - scale[1] * y];
}

function stroke(points, width, color) {
  return { kind: "stroke", points, width, role: color, opacity: 1, progress: 1, closed: false };
}

function lettering(result, prefix, at, size, color, from = 0) {
  return glyphRecords(result, { ...at, size, role: color, opacity: 1, reveal: 1 }).map(
    ({ record }, n) => ({ id: `${prefix}:${from + n}`, record }),
  );
}

function ticks(low, high, least = 0) {
  const magnitude = 10 ** Math.floor(Math.log10(high - low));
  const steps = [magnitude / 10, magnitude, magnitude * 10]
    .flatMap((base) => NICE.map((nice) => base * nice))
    .filter((step) => step >= least);
  const values = (step) => {
    const first = Math.ceil(low / step - 1e-9);
    const last = Math.floor(high / step + 1e-9);
    return Array.from({ length: Math.max(0, last - first + 1) }, (_, i) => (first + i) * step);
  };
  const [fewest, most] = TICKS;
  const fitting = steps.find((step) => {
    const count = values(step).length;
    return count >= fewest && count <= most;
  });
  return values(fitting ?? steps.find((step) => values(step).length <= most));
}

function crossing(span) {
  return span.low <= 0 && span.high >= 0 ? 0 : span.low;
}

function framing({ x, y }) {
  const ratio = (x.high - x.low) / (y.high - y.low);
  return Math.min(Math.max(ratio, 1 / STRETCH_CAP), STRETCH_CAP);
}

// Each curve, vector and projection on the axes is drawn once more here, in the frame just set,
// whether or not it is shown yet, so a number keeps its place while a stroke is drawn in. A
// projection is on the axes its source is drawn on.
function traced(name, frame, ctx) {
  const strokes = [];
  for (const object of ctx.objects.values()) {
    if (!Object.hasOwn(TRACED, object.kind)) continue;
    const of = Object.hasOwn(object.settings, "of")
      ? ctx.objects.get(object.settings.of.name)
      : object;
    const on = object.kind === "projection" ? host(of, ctx).name : of.settings.on.name;
    if (on !== name) continue;
    const positions = { ...ctx.positions, axes: { ...ctx.positions.axes, [name]: frame } };
    const drawn = TRACED[object.kind].draw(object, { ...ctx, positions });
    if (Object.hasOwn(drawn, "error")) continue;
    for (const { record } of drawn.records) {
      if (record.kind === "stroke") strokes.push(record.points);
    }
  }
  return strokes;
}

function plain(text) {
  return { kind: "text", style: "text", text };
}

// A caret in a curve's label raises what follows, a braced group, a run of digits or one letter,
// as an exponent on the one character before it, so "y = x^2" reads as it is written by hand.
export function raised(text) {
  const items = [];
  let from = 0;
  for (const match of text.matchAll(EXPONENT)) {
    if (match.index > from) items.push(plain(text.slice(from, match.index)));
    items.push({ kind: "scripts", base: plain(match[1]), sup: plain(match[3] ?? match[2]) });
    from = match.index + match[0].length;
  }
  if (items.length === 0) return { label: text };
  if (from < text.length) items.push(plain(text.slice(from)));
  return { kind: "row", items };
}

// The labelled plots on named axes, in declaration order, are the rows of the axes' one legend.
function legendRows(name, ctx, size) {
  const rows = [];
  for (const each of ctx.objects.values()) {
    if (each.kind !== "plot" || each.settings.on.name !== name) continue;
    if (!Object.hasOwn(each.settings, "label")) continue;
    const input = raised(rendered(each.settings.label, {}, ctx.ends ?? ctx.values));
    const result = ctx.glyphs.get(input);
    if (Object.hasOwn(result, "error")) return null;
    const [w, h] = [(result.width * size) / EM, ((result.height + result.depth) * size) / EM];
    rows.push({ owner: each.name, result, w, h });
  }
  return rows;
}

// The stretches of a grid line from low to high that no text box, grown by pad, lies across.
function cut(at, low, high, texts, across, pad) {
  const [lead, size, along, length] = across === "x" ? ["x", "w", "y", "h"] : ["y", "h", "x", "w"];
  const blocked = texts
    .filter((box) => at > box[lead] - pad && at < box[lead] + box[size] + pad)
    .map((box) => [box[along] - pad, box[along] + box[length] + pad])
    .sort((a, b) => a[0] - b[0]);
  const pieces = [];
  let from = low;
  for (const [start, end] of blocked) {
    if (start > from) pieces.push([from, Math.min(start, high)]);
    from = Math.max(from, end);
    if (from >= high) break;
  }
  if (from < high) pieces.push([from, high]);
  return pieces.filter(([a, b]) => b - a > GRID_PIECE);
}

// Named axes are a graph of what sits on them: they fill their box, x and y each with a unit of
// its own, number every tick, rule a faint grid line at each, and write their names past the
// ends of the axis lines, outside the frame, where no curve can cross them. The axis lines take
// the first half of draw and the grid the rest, as a plane's do.
function graphed(object, ctx) {
  const { x, y, names } = object.settings;
  const { box, theme } = ctx;
  const name = object.name;
  const [tick, inset] = theme.spacing;
  const size = theme.text.small * ctx.zoom;
  const scale = size / EM;
  const [x0, y0] = [crossing(x), crossing(y)];
  const origin = x0 === 0 && y0 === 0;
  const measured = (text) => {
    const result = ctx.glyphs.get({ label: text });
    if (Object.hasOwn(result, "error")) return null;
    return { result, w: result.width * scale, h: (result.height + result.depth) * scale };
  };
  const numbers = [];
  for (const [axis, span] of [
    ["x", x],
    ["y", y],
  ]) {
    for (const value of ticks(span.low, span.high)) {
      if (origin && value === 0) continue;
      const text = measured(String(Number(value.toPrecision(DIGITS))));
      if (text === null) return failed(object);
      numbers.push({ part: `${axis}number`, axis, value, ...text });
    }
  }
  if (origin) {
    const text = measured("0");
    if (text === null) return failed(object);
    numbers.unshift({ part: "origin", axis: "origin", value: 0, ...text });
  }
  const [across, up] = names.items.map((item) => measured(item.text));
  if (across === null || up === null) return failed(object);
  const keySize = theme.text.body * ctx.zoom;
  const rows = legendRows(name, ctx, keySize);
  if (rows === null) return failed(object);
  const swatch = 2 * inset;
  const keyW = rows.length === 0 ? 0 : swatch + tick + Math.max(...rows.map(({ w }) => w));
  const keyH = rows.reduce((sum, { h }) => sum + h, 0) + tick * Math.max(0, rows.length - 1);
  const widest = (axis) =>
    Math.max(0, ...numbers.filter((number) => number.axis !== axis).map(({ w }) => w));
  const tallest = Math.max(0, ...numbers.map(({ h }) => h));
  const half = Math.max(0, ...numbers.filter(({ axis }) => axis === "x").map(({ w }) => w / 2));
  const left = x0 === x.low ? inset + widest("x") + tick : Math.max(inset, half);
  const right = inset + half + tick + Math.max(across.w, keyW);
  const top = inset + up.h + tick + tallest / 2;
  const bottom = y0 === y.low ? inset + tallest + tick : Math.max(inset, tallest / 2);
  const [roomW, roomH] = [box.w - left - right, box.h - top - bottom];
  if (roomW <= 0 || roomH <= 0) return failed(object);
  const [xr, yr] = [x.high - x.low, y.high - y.low];
  const [sx, sy] = [roomW / xr, roomH / yr];
  const frame = {
    origin: [box.x + left - sx * x.low, box.y + top + sy * y.high],
    scale: [sx, sy],
  };
  const drawn = ctx.values[`${name}.drawn`] ?? 1;
  const share = (from, to) =>
    drawn > 0 ? Math.min(Math.max((drawn - from) / (to - from), 0), 1) / drawn : 0;
  const ruled = share(0, STROKED);
  const gridded = share(STROKED, 1);
  const line = (points, width, opacity, progress) => ({
    ...stroke(points, width, "muted"),
    opacity,
    progress,
  });
  const [ax, ay] = stage(frame, [x0, y0]);
  const [frameL, frameT] = stage(frame, [x.low, y.high]);
  const [frameR, frameB] = stage(frame, [x.high, y.low]);
  const records = [
    { id: `${name}:xaxis`, record: line([[frameL, ay], [frameR, ay]], "thin", 1, ruled) },
    { id: `${name}:yaxis`, record: line([[ax, frameB], [ax, frameT]], "thin", 1, ruled) },
  ];
  const xs = ticks(x.low, x.high).map((value) => [value, stage(frame, [value, y0])[0]]);
  const ys = ticks(y.low, y.high).map((value) => [value, stage(frame, [x0, value])[1]]);
  xs.forEach(([, at], n) => {
    const points = [
      [at, ay - tick / 2],
      [at, ay + tick / 2],
    ];
    records.push({ id: `${name}:xtick:${n}`, record: line(points, "thin", 1, ruled) });
  });
  ys.forEach(([, at], n) => {
    const points = [
      [ax - tick / 2, at],
      [ax + tick / 2, at],
    ];
    records.push({ id: `${name}:ytick:${n}`, record: line(points, "thin", 1, ruled) });
  });
  const lines = [
    { x: frameL, y: ay - tick / 2, w: frameR - frameL, h: tick },
    { x: ax - tick / 2, y: frameT, w: tick, h: frameB - frameT },
  ];
  const spots = ({ axis, value, w, h }) => {
    if (axis === "origin") {
      return [
        [ax - tick - w, ay + tick],
        [ax + tick, ay + tick],
        [ax - tick - w, ay - tick - h],
        [ax + tick, ay - tick - h],
      ];
    }
    // A number a curve runs through tries its other side of the axis, then each side slid half
    // its own size along the axis, so it still reads as its tick's.
    if (axis === "x") {
      const [at] = stage(frame, [value, y0]);
      const middle = value === x0 ? ax + tick : at - w / 2;
      const slide = w / 2 + tick / 2;
      return [0, -slide, slide].flatMap((nudge) => [
        [middle + nudge, ay + tick],
        [middle + nudge, ay - tick - h],
      ]);
    }
    const [, at] = stage(frame, [x0, value]);
    const level = value === y0 ? ay - tick - h : at - h / 2;
    const slide = h / 2 + tick / 2;
    return [0, -slide, slide].flatMap((nudge) => [
      [ax - tick - w, level + nudge],
      [ax + tick, level + nudge],
    ]);
  };
  const strokes = traced(name, frame, ctx);
  const clear = theme.widths.regular / 2;
  const crossed = ({ x: at, y: level, w, h }) => {
    const grown = { x: at - clear, y: level - clear, w: w + 2 * clear, h: h + 2 * clear };
    return strokes.some((points) =>
      points.slice(1).some((point, n) => crosses([points[n], point], grown)),
    );
  };
  // The legend stands in a column of its own right of the frame, its rows' strokes and labels
  // each starting on one edge, level with the top of the frame, or with its foot when the x name
  // would sit among its rows.
  const xname = { x: frameR + half + tick, y: ay - across.h / 2, w: across.w, h: across.h };
  const among = (top) => top < xname.y + xname.h + tick && top + keyH + tick > xname.y;
  let rowTop = among(frameT) ? frameB - keyH : frameT;
  const keys = {};
  const keyBoxes = [];
  for (const { owner, result, w, h } of rows) {
    const axis = rowTop + (result.height * keySize) / EM - MATH_AXIS * keySize;
    const swatchLine = [
      [xname.x, axis],
      [xname.x + swatch, axis],
    ];
    const at = { x: xname.x + swatch + tick, y: rowTop };
    keys[owner] = { swatch: swatchLine, at, result, w, h, size: keySize };
    keyBoxes.push({ x: xname.x, y: rowTop, w: keyW, h });
    rowTop += h + tick;
  }
  const kept = [];
  for (const number of numbers) {
    const free = (at) => {
      const grown = { x: at.x - tick, y: at.y - tick, w: at.w + 2 * tick, h: at.h + 2 * tick };
      return (
        !lines.some((each) => overlaps(at, each)) &&
        !keyBoxes.some((each) => overlaps(grown, each)) &&
        !kept.some((other) => overlaps(grown, other.box)) &&
        !crossed(at)
      );
    };
    const { w, h } = number;
    const boxes = spots(number).map(([at, level]) => ({ x: at, y: level, w, h }));
    const found = boxes.find(free);
    if (found !== undefined) kept.push({ ...number, box: found });
  }
  const written = [
    {
      part: "xname",
      ...across,
      box: xname,
    },
    {
      part: "yname",
      ...up,
      box: {
        x: Math.min(Math.max(ax - up.w / 2, box.x), box.x + box.w - up.w),
        y: frameT - tallest / 2 - tick - up.h,
        w: up.w,
        h: up.h,
      },
    },
  ];
  const texts = [...kept, ...written].map((each) => each.box);
  const pad = tick;
  let grid = 0;
  for (const [value, at] of xs) {
    if (value === x0) continue;
    for (const [from, to] of cut(at, frameT, frameB, texts, "x", pad)) {
      const record = line([[at, from], [at, to]], "thin", FAINT, gridded);
      records.push({ id: `${name}:xgrid:${grid}`, record });
      lines.push({ x: at - theme.widths.thin / 2, y: from, w: theme.widths.thin, h: to - from });
      grid += 1;
    }
  }
  grid = 0;
  for (const [value, at] of ys) {
    if (value === y0) continue;
    for (const [from, to] of cut(at, frameL, frameR, texts, "y", pad)) {
      const record = line([[from, at], [to, at]], "thin", FAINT, gridded);
      records.push({ id: `${name}:ygrid:${grid}`, record });
      lines.push({ x: from, y: at - theme.widths.thin / 2, w: to - from, h: theme.widths.thin });
      grid += 1;
    }
  }
  const counts = {};
  for (const { part, result, box: at } of kept) {
    const made = lettering(result, `${name}:${part}`, at, size, "muted", counts[part] ?? 0);
    records.push(...made);
    counts[part] = (counts[part] ?? 0) + made.length;
  }
  for (const { part, result, box: at } of written) {
    records.push(...lettering(result, `${name}:${part}`, at, size, "primary"));
  }
  const marks = { [name]: { lines, numerals: texts } };
  const legends = { [name]: keys };
  return empty({ records, positions: { axes: { [name]: frame }, marks, legends } });
}

const axes = {
  attach: null,
  measure: (object, ctx) => ({
    w: 0,
    h: 0,
    texts: [ctx.theme.text.small],
    aspect: Object.hasOwn(object.settings, "names") ? GRAPH_ASPECT : framing(object.settings),
  }),
  draw(object, ctx) {
    if (Object.hasOwn(object.settings, "names")) return graphed(object, ctx);
    const { x, y } = object.settings;
    const { box, theme } = ctx;
    const [tick, inset] = theme.spacing;
    const [xr, yr] = [x.high - x.low, y.high - y.low];
    const aspect = framing(object.settings);
    const w = Math.min(box.w - 2 * inset, (box.h - 2 * inset) * aspect);
    const sx = w / xr;
    // Within the cap aspect is the range ratio itself, so the factor below is exactly 1 and sy is
    // sx to the bit; past the cap it stretches y just enough to hold the frame at the cap.
    const sy = sx * ((xr / yr) / aspect);
    const h = sy * yr;
    const frame = {
      origin: [box.x + (box.w - w) / 2 - sx * x.low, box.y + (box.h + h) / 2 + sy * y.low],
      scale: [sx, sy],
    };
    const [x0, y0] = [crossing(x), crossing(y)];
    const name = object.name;
    const line = (from, to) => stroke([stage(frame, from), stage(frame, to)], "thin", "muted");
    const records = [
      { id: `${name}:xaxis`, record: line([x.low, y0], [x.high, y0]) },
      { id: `${name}:yaxis`, record: line([x0, y.low], [x0, y.high]) },
    ];
    const [ax, ay] = stage(frame, [x0, y0]);
    ticks(x.low, x.high).forEach((value, n) => {
      const [at] = stage(frame, [value, y0]);
      const points = [
        [at, ay - tick / 2],
        [at, ay + tick / 2],
      ];
      records.push({ id: `${name}:xtick:${n}`, record: stroke(points, "thin", "muted") });
    });
    ticks(y.low, y.high).forEach((value, n) => {
      const [, at] = stage(frame, [x0, value]);
      const points = [
        [ax - tick / 2, at],
        [ax + tick / 2, at],
      ];
      records.push({ id: `${name}:ytick:${n}`, record: stroke(points, "thin", "muted") });
    });
    const size = theme.text.small * ctx.zoom;
    const scale = size / EM;
    const origin = [x.low, x.high].includes(0) && [y.low, y.high].includes(0);
    const [left, right] = [stage(frame, [x.low, y0])[0], stage(frame, [x.high, y0])[0]];
    const [bottom, top] = [stage(frame, [x0, y.low])[1], stage(frame, [x0, y.high])[1]];
    const flank = (h) => [ay - tick - h, ay + tick];
    const beside = (w) => [ax + tick, ax - tick - w];
    const spots = (sides, levels) =>
      [0, tick].flatMap((nudge) =>
        sides(nudge).flatMap((side) => levels(nudge).map((level) => [side, level])),
      );
    // Each number lists its spots, its own side first and then the same spots nudged a tick along
    // its axis; it takes the first that touches no axis line, clears every other number by a tick
    // on each side and touches no stroke traced on the axes, and is left out when every spot is
    // taken.
    const ends = [
      ["xlow", x.low, (w, h) => spots((nudge) => [left + nudge], () => flank(h))],
      ["xhigh", x.high, (w, h) => spots((nudge) => [right - w - nudge], () => flank(h))],
      ["ylow", y.low, (w, h) => spots(() => beside(w), (nudge) => [bottom - tick - h - nudge])],
      ["yhigh", y.high, (w) => spots(() => beside(w), (nudge) => [top + nudge])],
    ].filter(([, value]) => !(origin && value === 0));
    if (origin) {
      const across = x0 === x.low ? beside : (w) => beside(w).reverse();
      const down = y0 === y.low ? flank : (h) => flank(h).reverse();
      ends.push([
        "origin",
        0,
        (w, h) => down(h).flatMap((level) => across(w).map((side) => [side, level])),
      ]);
    }
    const lines = [
      { x: left, y: ay - tick / 2, w: right - left, h: tick },
      { x: ax - tick / 2, y: top, w: tick, h: bottom - top },
    ];
    const strokes = traced(name, frame, ctx);
    const clear = theme.widths.regular / 2;
    const crossed = ({ x: at, y: level, w, h }) => {
      const grown = { x: at - clear, y: level - clear, w: w + 2 * clear, h: h + 2 * clear };
      return strokes.some((points) =>
        points.slice(1).some((point, n) => crosses([points[n], point], grown)),
      );
    };
    const labels = [];
    for (const [part, value, place] of ends) {
      const result = ctx.glyphs.get({ label: String(Number(value.toPrecision(DIGITS))) });
      if (Object.hasOwn(result, "error")) return failed(object);
      const [w, h] = [result.width * scale, (result.height + result.depth) * scale];
      const boxes = place(w, h).map(([at, level]) => ({ x: at, y: level, w, h }));
      labels.push({ part, result, boxes, box: null });
    }
    const placing = [
      ...labels.filter(({ part }) => part.startsWith("y")),
      ...labels.filter(({ part }) => !part.startsWith("y")),
    ];
    for (const label of placing) {
      const taken = placing.filter((other) => other.box !== null).map((other) => other.box);
      const free = (box) => {
        const { x: at, y: level, w, h } = box;
        const grown = { x: at - tick, y: level - tick, w: w + 2 * tick, h: h + 2 * tick };
        return (
          !lines.some((line) => overlaps(box, line)) &&
          !taken.some((other) => overlaps(grown, other))
        );
      };
      label.box = label.boxes.find((box) => free(box) && !crossed(box)) ?? null;
    }
    const kept = labels.filter(({ box }) => box !== null);
    for (const { part, result, box } of kept) {
      records.push(...lettering(result, `${name}:${part}`, box, size, "muted"));
    }
    const marks = { [name]: { lines, numerals: kept.map(({ box }) => box) } };
    return empty({ records, positions: { axes: { [name]: frame }, marks } });
  },
};

// The numbers hang a tick under the line, which sits at the middle of the box, so the box is two
// ticks and two numbers tall at any width and a caption below sits a label gap under the numbers.
// A short line numbers every second or fifth tick, else its two ends, else its first, whichever
// first keeps its numbers spacing[1] apart at the region's zoom; a step that would number fewer
// than two ticks is passed over.
const number_line = {
  attach: null,
  measure(object, ctx) {
    const { x } = object.settings;
    const { theme } = ctx;
    const heights = ticks(x.low, x.high)
      .map((value) => numeral(value, ctx))
      .filter((result) => !Object.hasOwn(result, "error"))
      .map((result) => ((result.height + result.depth) * theme.text.small) / EM);
    const tall = 2 * (theme.spacing[0] + Math.max(0, ...heights));
    return { w: 0, h: 0, texts: [theme.text.small], tall };
  },
  draw(object, ctx) {
    const { x } = object.settings;
    const { box, theme } = ctx;
    const [tick, inset] = theme.spacing;
    const scale = (box.w - 2 * inset) / (x.high - x.low);
    const y = box.y + box.h / 2;
    const frame = { origin: [box.x + inset - scale * x.low, y], scale: [scale, scale] };
    const name = object.name;
    const ends = [stage(frame, [x.low, 0]), stage(frame, [x.high, 0])];
    const [[left], [right]] = ends;
    const records = [{ id: `${name}:line`, record: stroke(ends, "thin", "muted") }];
    const size = theme.text.small * ctx.zoom;
    const values = ticks(x.low, x.high);
    const numbers = [];
    for (const [n, value] of values.entries()) {
      const [at] = stage(frame, [value, 0]);
      const points = [
        [at, y - tick / 2],
        [at, y + tick / 2],
      ];
      records.push({ id: `${name}:tick:${n}`, record: stroke(points, "thin", "muted") });
      const result = numeral(value, ctx);
      if (Object.hasOwn(result, "error")) return failed(object);
      const [w, h] = [(result.width * size) / EM, ((result.height + result.depth) * size) / EM];
      numbers.push({ n, value, result, box: { x: at - w / 2, y: y + tick, w, h } });
    }
    const apart = inset * ctx.zoom;
    const roomy = (kept) =>
      kept.slice(1).every(({ box: next }, n) => next.x - (kept[n].box.x + kept[n].box.w) >= apart);
    const whole = (value, step) => Math.abs(value / step - Math.round(value / step)) < 1e-6;
    const step = values[1] - values[0];
    const spread = NICE.map((nice) => numbers.filter(({ value }) => whole(value, step * nice)));
    const tried = [...spread.filter((each) => each.length >= 2), [numbers[0], numbers.at(-1)]];
    const kept = tried.find(roomy) ?? [numbers[0]];
    for (const { n, result, box: at } of kept) {
      records.push(...lettering(result, `${name}:number:${n}`, at, size, "muted"));
    }
    const lines = [{ x: left, y: y - tick / 2, w: right - left, h: tick }];
    const marks = { [name]: { lines, numerals: kept.map(({ box: at }) => at) } };
    return empty({ records, positions: { axes: { [name]: frame }, marks } });
  },
};

function numeral(value, ctx) {
  return ctx.glyphs.get({ label: String(Number(value.toPrecision(DIGITS))) });
}

// A grid line at every whole unit and one scale on both axes, so a unit square draws square; the
// numbers stand beside the axis lines, and a margin is kept for them where an axis runs along the
// low edge. dressed() scales each stroke's progress by the drawn dial, so the axes take the first
// part of draw and the grid the rest.
const plane = {
  attach: null,
  measure(object, ctx) {
    const { x, y } = object.settings;
    const aspect = (x.high - x.low) / (y.high - y.low);
    return { w: 0, h: 0, texts: [ctx.theme.text.small], aspect };
  },
  draw(object, ctx) {
    const { x, y } = object.settings;
    const { box, theme } = ctx;
    const name = object.name;
    const [tick, inset] = theme.spacing;
    const size = theme.text.small * ctx.zoom;
    const [x0, y0] = [crossing(x), crossing(y)];
    const origin = x0 === 0 && y0 === 0;
    const numbers = [];
    for (const [axis, span] of [
      ["x", x],
      ["y", y],
    ]) {
      for (const [n, value] of ticks(span.low, span.high, 1).entries()) {
        if (origin && value === 0) continue;
        const result = numeral(value, ctx);
        if (Object.hasOwn(result, "error")) return failed(object);
        numbers.push({ part: `${axis}number:${n}`, axis, value, result });
      }
    }
    if (origin) {
      const result = numeral(0, ctx);
      if (Object.hasOwn(result, "error")) return failed(object);
      numbers.push({ part: "origin", axis: "origin", value: 0, result });
    }
    for (const number of numbers) {
      number.w = (number.result.width * size) / EM;
      number.h = ((number.result.height + number.result.depth) * size) / EM;
    }
    const widest = (kept) => Math.max(0, ...numbers.filter(kept).map(({ w }) => w));
    const tallest = Math.max(0, ...numbers.map(({ h }) => h));
    const [half, high] = [widest(({ axis }) => axis === "x") / 2, Math.max(inset, tallest / 2)];
    const left =
      x0 === x.low ? inset + widest(({ axis }) => axis !== "x") + tick : Math.max(inset, half);
    const right = Math.max(inset, half);
    const bottom = y0 === y.low ? inset + tallest + tick : high;
    const [roomW, roomH] = [box.w - left - right, box.h - bottom - high];
    const unit = Math.max(0, Math.min(roomW / (x.high - x.low), roomH / (y.high - y.low)));
    const gx = box.x + left + (roomW - unit * (x.high - x.low)) / 2;
    const gy = box.y + high + (roomH - unit * (y.high - y.low)) / 2;
    const frame = { origin: [gx - unit * x.low, gy + unit * y.high], scale: [unit, unit] };
    const drawn = ctx.values[`${name}.drawn`] ?? 1;
    const share = (from, to) =>
      drawn > 0 ? Math.min(Math.max((drawn - from) / (to - from), 0), 1) / drawn : 0;
    const line = (from, to, width, opacity, progress) => ({
      ...stroke([stage(frame, from), stage(frame, to)], width, "muted"),
      opacity,
      progress,
    });
    const axes = share(0, STROKED);
    const records = [
      { id: `${name}:xaxis`, record: line([x.low, y0], [x.high, y0], "regular", 1, axes) },
      { id: `${name}:yaxis`, record: line([x0, y.low], [x0, y.high], "regular", 1, axes) },
    ];
    const grid = share(STROKED, 1);
    for (let n = 0, at = x.low; at <= x.high; n += 1, at += 1) {
      if (at === x0) continue;
      const record = line([at, y.low], [at, y.high], "thin", FAINT, grid);
      records.push({ id: `${name}:xgrid:${n}`, record });
    }
    for (let n = 0, at = y.low; at <= y.high; n += 1, at += 1) {
      if (at === y0) continue;
      const record = line([x.low, at], [x.high, at], "thin", FAINT, grid);
      records.push({ id: `${name}:ygrid:${n}`, record });
    }
    const [ax, ay] = stage(frame, [x0, y0]);
    const texts = [];
    for (const { part, axis, value, result, w, h } of numbers) {
      let at = { x: ax - tick - w, y: ay + tick };
      if (axis === "x") at = { x: stage(frame, [value, y0])[0] - w / 2, y: ay + tick };
      if (axis === "y") at = { x: ax - tick - w, y: stage(frame, [x0, value])[1] - h / 2 };
      records.push(...lettering(result, `${name}:${part}`, at, size, "muted"));
      texts.push(inkBox(result, { ...at, size }));
    }
    const positions = { axes: { [name]: frame }, marks: textMarks(name, texts) };
    return empty({ records, positions });
  },
};

function resampled(points, count = CURVE_POINTS) {
  if (points.length <= count) return points;
  return Array.from(
    { length: count },
    (_, i) => points[Math.round((i * (points.length - 1)) / (count - 1))],
  );
}

// On named axes each curve left uncoloured takes the next theme colour no other curve there was
// given, in declaration order, so curves sharing a graph are told apart, and its label is written
// in its colour; elsewhere a curve is primary and its label unchanged.
function curveRole(object, objects) {
  const on = object.settings.on.name;
  if (!Object.hasOwn(objects.get(on).settings, "names")) return null;
  if (Object.hasOwn(object.settings, "color")) return object.settings.color.name;
  const plots = [...objects.values()].filter(
    (each) => each.kind === "plot" && each.settings.on.name === on,
  );
  const given = new Set(
    plots
      .filter((each) => Object.hasOwn(each.settings, "color"))
      .map((each) => each.settings.color.name),
  );
  const free = CURVE_ROLES.filter((each) => !given.has(each));
  const uncoloured = plots.filter((each) => !Object.hasOwn(each.settings, "color"));
  return free.length === 0 ? "primary" : free[uncoloured.indexOf(object) % free.length];
}

const plot = {
  attach: null,
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const on = object.settings.on.name;
    const frame = ctx.positions.axes[on];
    const range = ctx.objects.get(on).settings;
    const span = Object.hasOwn(object.settings, "x") ? object.settings.x : range.x;
    const samples = ctx.theme.caps.curve_samples;
    const pieces = [[]];
    for (let i = 0; i < samples; i += 1) {
      const x = span.low + ((span.high - span.low) * i) / (samples - 1);
      const y = number(object.settings.value.tree, { ...ctx.env, x }, ctx);
      if (y === null) return failed(object);
      const inside = x >= range.x.low && x <= range.x.high && y >= range.y.low && y <= range.y.high;
      if (inside) pieces.at(-1).push(stage(frame, [x, y]));
      else if (pieces.at(-1).length > 0) pieces.push([]);
    }
    const drawn = pieces.filter((piece) => piece.length >= 2);
    const color = curveRole(object, ctx.objects) ?? role(object, "primary");
    const records = drawn.map((points, n) => ({
      id: `${object.name}:curve:${n}`,
      record: stroke(points, "regular", color),
    }));
    const curve = resampled(drawn.flat());
    const curves = curve.length >= 2 ? { [object.name]: curve } : {};
    // Named axes publish the legend row of each labelled plot on them once they are drawn; the
    // curve traced while they draw has none yet.
    const key = ctx.positions.legends?.[on]?.[object.name];
    if (key === undefined) return empty({ records, positions: { curves } });
    const { result, w, h } = key;
    const swatch = stroke(key.swatch, "regular", color);
    records.push({ id: `${object.name}:legend:swatch`, record: swatch });
    records.push(...lettering(result, `${object.name}:legend`, key.at, key.size, color));
    const [[left]] = key.swatch;
    const row = { x: left, y: key.at.y, w: key.at.x + w - left, h };
    const marks = { [object.name]: { lines: [], numerals: [row] } };
    return empty({ records, positions: { curves, marks } });
  },
};

// Unlike a plot, the curve is never clipped: the check refuses a curve that leaves its axes at its probed dial values.
const parametric_curve = {
  attach: null,
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const { value, on, range } = object.settings;
    const frame = ctx.positions.axes[on.name];
    const { low, high } = range ?? WHOLE;
    const samples = ctx.theme.caps.curve_samples;
    const points = [];
    for (let i = 0; i < samples; i += 1) {
      const t = low + ((high - low) * i) / (samples - 1);
      const at = pair(value.tree, { ...ctx.env, t }, ctx);
      if (at === null) return failed(object);
      points.push(stage(frame, at));
    }
    return empty({
      records: [
        {
          id: `${object.name}:curve`,
          record: stroke(points, "regular", role(object, "primary")),
        },
      ],
      positions: { curves: { [object.name]: resampled(points) } },
    });
  },
};

// A crossing is keyed by the grid edge it lies on, so the two cells sharing an edge meet at one
// point and chain through it.
function edgePoint(grid, level, key) {
  const [kind, i, j] = key.split(":");
  const [a, b] = [Number(i), Number(j)];
  const [u, v] = [grid.at(a, b), kind === "h" ? grid.at(a + 1, b) : grid.at(a, b + 1)];
  const t = (level - u) / (v - u);
  return kind === "h" ? grid.point(a + t, b) : grid.point(a, b + t);
}

// Marching squares: a cell's edges run bottom, right, top, left from its low corner, and a saddle
// cell, whose corners alternate above and below the level, is split by the mean of its corners.
function segments(grid, level) {
  const found = [];
  const corners = ["bottom", "right", "top", "left"];
  for (let j = 0; j + 1 < grid.side; j += 1) {
    for (let i = 0; i + 1 < grid.side; i += 1) {
      const values = [grid.at(i, j), grid.at(i + 1, j), grid.at(i + 1, j + 1), grid.at(i, j + 1)];
      if (values.includes(null)) continue;
      const above = values.map((value) => value >= level);
      const edges = {
        bottom: `h:${i}:${j}`,
        right: `v:${i + 1}:${j}`,
        top: `h:${i}:${j + 1}`,
        left: `v:${i}:${j}`,
      };
      const crossed = corners.filter((_, n) => above[n] !== above[(n + 1) % 4]);
      if (crossed.length === 2) {
        found.push(crossed.map((edge) => edges[edge]));
        continue;
      }
      if (crossed.length !== 4) continue;
      const centre = values.reduce((sum, value) => sum + value, 0) / 4 >= level;
      for (let n = 0; n < 4; n += 1) {
        if (above[n] !== centre) found.push([edges[corners[(n + 3) % 4]], edges[corners[n]]]);
      }
    }
  }
  return found;
}

function chained(pairs) {
  const links = new Map();
  for (const [a, b] of pairs) {
    for (const [from, to] of [
      [a, b],
      [b, a],
    ]) {
      if (!links.has(from)) links.set(from, []);
      links.get(from).push(to);
    }
  }
  const visited = new Set();
  const walk = (start) => {
    const keys = [start];
    visited.add(start);
    for (let at = start; ; ) {
      const next = links.get(at).find((key) => !visited.has(key));
      if (next === undefined) break;
      keys.push(next);
      visited.add(next);
      at = next;
    }
    if (links.get(keys.at(-1)).includes(start) && keys.length > 2) keys.push(start);
    return keys;
  };
  const ends = [...links.keys()].filter((key) => links.get(key).length === 1);
  const lines = [];
  for (const key of [...ends, ...links.keys()]) {
    if (!visited.has(key)) lines.push(walk(key));
  }
  return lines;
}

function sampled(object, range, ctx) {
  const side = ctx.theme.caps.surface_samples + 1;
  const { x, y } = range;
  const point = (i, j) => [
    x.low + ((x.high - x.low) * i) / (side - 1),
    y.low + ((y.high - y.low) * j) / (side - 1),
  ];
  const values = [];
  for (let j = 0; j < side; j += 1) {
    for (let i = 0; i < side; i += 1) {
      const [px, py] = point(i, j);
      values.push(number(object.settings.value.tree, { ...ctx.env, x: px, y: py }, ctx));
    }
  }
  return { side, point, at: (i, j) => values[j * side + i] };
}

function longest(lines) {
  return lines.reduce((best, line) => (line.length > best.length ? line : best), []);
}

// One stroke per line in the axes frame. dressed() scales each stroke's progress by the drawn dial,
// so each level's share of the reveal is divided by it here, and the levels draw in listed order.
const contour_plot = {
  attach: null,
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const on = object.settings.on.name;
    const frame = ctx.positions.axes[on];
    const grid = sampled(object, ctx.objects.get(on).settings, ctx);
    const levels = object.settings.level.items.map((item) => item.value);
    const lines = levels.map((level) =>
      chained(segments(grid, level)).map((keys) =>
        keys.map((key) => stage(frame, edgePoint(grid, level, key))),
      ),
    );
    const curves = {};
    for (const [n, each] of lines.entries()) {
      const line = longest(each);
      if (line.length >= 2) curves[`${object.name}.${n}`] = resampled(line);
    }
    const drawn = ctx.values[`${object.name}.drawn`] ?? 1;
    const share = (n) =>
      drawn > 0 ? Math.min(Math.max(drawn * levels.length - n, 0), 1) / drawn : 0;
    const color = role(object, "primary");
    const records = lines.flatMap((each, n) =>
      each.map((points, k) => ({
        id: `${object.name}:line:${n}:${k}`,
        record: { ...stroke(points, "regular", color), progress: share(n) },
      })),
    );
    return empty({ records, positions: { curves } });
  },
};

function fieldCentres({ low, high }, by) {
  const count = Math.floor((high - low) / by + FIELD_SLACK);
  const start = low + (high - low - count * by) / 2;
  return Array.from({ length: count }, (_, i) => start + (i + 0.5) * by);
}

function fieldReads(tree, objects, found = new Set()) {
  if (Array.isArray(tree)) {
    for (const item of tree) fieldReads(item, objects, found);
  } else if (tree !== null && typeof tree === "object") {
    if (tree.kind !== "name") {
      for (const value of Object.values(tree)) fieldReads(value, objects, found);
    } else if (!found.has(tree.id)) {
      found.add(tree.id);
      const inner = objects.get(tree.id);
      if (inner?.kind === "iterate") {
        const { next, count } = inner.settings;
        if (count.kind === "ref") found.add(count.name);
        fieldReads(next.tree, objects, found);
      }
    }
  }
  return found;
}

const STRONGEST = new WeakMap();

// The strongest arrow over the settings the check probes, each dial the field reads at its low,
// middle and high with the others at their start, is found once per scene, so a dial turned later
// lengthens or shortens every arrow against one scale.
function strongest(object, xs, ys, ctx) {
  if (STRONGEST.has(object)) return STRONGEST.get(object);
  const start = Object.fromEntries(
    Object.entries(ctx.dials)
      .filter(([name]) => !name.includes(".") && !Object.hasOwn(ctx.traces, name))
      .map(([name, dial]) => [name, dial.value]),
  );
  const tree = object.settings.value.tree;
  const read = [...fieldReads(tree, ctx.objects)].filter((name) => Object.hasOwn(start, name));
  const settings = read.flatMap((name) => {
    const { low, high, value } = ctx.dials[name];
    return [low, (low + high) / 2, high].map((level) => ({
      ...start,
      [name]: Array.isArray(value) ? value.map(() => level) : level,
    }));
  });
  let most = 0;
  for (const env of settings.length > 0 ? settings : [start]) {
    for (const inner of ctx.objects.values()) {
      if (inner.kind === "iterate") env[inner.name] = iterate.env(inner, { ...ctx, env });
    }
    for (const y of ys) {
      for (const x of xs) {
        const value = pair(tree, { ...env, x, y }, ctx);
        if (value !== null) most = Math.max(most, Math.hypot(...value));
      }
    }
  }
  STRONGEST.set(object, most);
  return most;
}

// Each arrow is centred on its square, the strongest FIELD_REACH of a step long in the axes' units
// and the rest in proportion; one longer than that at a setting the probe missed is cut to it along
// its own direction. A square whose pair is zero or fails to evaluate has no arrow.
const vector_field = {
  attach: null,
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const { on, by } = object.settings;
    const frame = ctx.positions.axes[on.name];
    const range = ctx.objects.get(on.name).settings;
    const step = by.value;
    const [xs, ys] = [fieldCentres(range.x, step), fieldCentres(range.y, step)];
    const reach = FIELD_REACH * step;
    const scale = reach / strongest(object, xs, ys, ctx);
    const drawn = ctx.values[`${object.name}.drawn`] ?? 1;
    const color = role(object, "primary");
    const records = [];
    const segments = {};
    for (const [j, y] of ys.entries()) {
      for (const [i, x] of xs.entries()) {
        const value = pair(object.settings.value.tree, { ...ctx.env, x, y }, ctx);
        if (value === null || (value[0] === 0 && value[1] === 0)) continue;
        const length = Math.hypot(...value) * scale;
        const [u, v] = value.map((part) => (part * scale * Math.min(1, reach / length)) / 2);
        const [tail, tip] = [stage(frame, [x - u, y - v]), stage(frame, [x + u, y + v])];
        const k = j * xs.length + i;
        records.push(...arrow(`${object.name}:arrow:${k}`, tail, tip, drawn, color, ctx.theme));
        segments[`${object.name}.${k}`] = [tail, tip];
      }
    }
    const [low, high] = [
      stage(frame, [xs[0] - step / 2, ys[0] - step / 2]),
      stage(frame, [xs.at(-1) + step / 2, ys.at(-1) + step / 2]),
    ];
    const place = { x: low[0], y: high[1], w: high[0] - low[0], h: low[1] - high[1] };
    return empty({ records, positions: { segments, places: { [object.name]: place } } });
  },
};

function given(setting, ctx, fallback) {
  if (setting === undefined) return fallback;
  return setting.kind === "ref" ? ctx.values[setting.name] : setting.value;
}

function waveForm(object) {
  return object.settings.value?.text ?? "transverse";
}

function waveOf(object, ctx) {
  const { settings } = object;
  return {
    form: waveForm(object),
    amplitude: given(settings.amplitude, ctx),
    wavelength: given(settings.wavelength, ctx),
    rate: given(settings.rate, ctx, 1),
    time: given(settings.at, ctx, 0),
    damping: given(settings.damping, ctx, 0),
    low: ctx.objects.get(settings.on.name).settings.x.low,
  };
}

function settled(wave) {
  const { amplitude, wavelength, rate, time, damping } = wave;
  return [amplitude, wavelength, rate, time, damping].every(Number.isFinite) && wavelength > 0;
}

// A travelling wave's phase counts from x = 0 and a standing wave's from the left end it is fixed
// at, so a standing wave's nodes sit on both ends of its range.
function displacement(wave, x) {
  const { amplitude, wavelength, rate, time, damping, low } = wave;
  if (wave.form === "standing") {
    const swing = Math.cos((2 * Math.PI * rate * time) / wavelength);
    return amplitude * Math.sin((2 * Math.PI * (x - low)) / wavelength) * swing;
  }
  const fade = Math.exp(-damping * (x - low));
  return amplitude * fade * Math.sin((2 * Math.PI * (x - rate * time)) / wavelength);
}

function marksWave(object, ctx) {
  const on = object.settings.on.name;
  const first = [...ctx.objects.values()].find(
    (each) =>
      each.kind === "wave" &&
      each.settings.on.name === on &&
      each.settings.from === undefined &&
      waveForm(each) !== "standing",
  );
  return first?.name === object.name;
}

// The marks start from a crest, or on a longitudinal wave a compression, kept within half a
// wavelength of the place a crest stands at time 0 nearest the middle of the x range; they fade
// out over the last eighth of a wavelength before the next crest takes them, so a travelling
// wave never shows them jump.
function markedSpan(wave, x) {
  const { wavelength } = wave;
  const offset = wavelength / (wave.form === "longitudinal" ? 2 : 4);
  const from = wave.rate * wave.time + offset;
  const middle = (x.low + x.high) / 2 - wavelength / 2;
  const centre = offset + Math.round((middle - offset) / wavelength) * wavelength;
  const start = from + Math.round((centre - from) / wavelength) * wavelength;
  const left = (wavelength / 2 - Math.abs(start - centre)) / (wavelength / MARK_FADE);
  const shown = Math.min(1, Math.max(0, left));
  if (shown === 0 || start < x.low || start + wavelength > x.high) return null;
  return { start, end: start + wavelength, shown };
}

function boxOf(points) {
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const [x, y] = [Math.min(...xs), Math.min(...ys)];
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

// One mark is a curly brace from a to b bowing out, with its letter set beside the brace's tip.
function waveMark(prefix, [a, b], out, letter, shown, ctx) {
  const [gap, depth] = ctx.theme.spacing;
  const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
  if (length === 0) return null;
  const points = curly(a, b, out, depth);
  const r = Math.min(depth / 2, length / 8);
  const result = ctx.glyphs.get(letter);
  if (Object.hasOwn(result, "error")) return null;
  const size = ctx.theme.text.math;
  const [w, h] = [(result.width * size) / EM, ((result.height + result.depth) * size) / EM];
  const tip = [0, 1].map((axis) => (a[axis] + b[axis]) / 2 + out[axis] * (2 * r + gap));
  const at = {
    x: out[0] === 0 ? tip[0] - w / 2 : tip[0],
    y: out[1] === 0 ? tip[1] - h / 2 : tip[1] - h,
  };
  const brace = { ...stroke(points, "regular", "primary"), opacity: shown };
  const records = [
    { id: `${prefix}:brace`, record: brace },
    ...lettering(result, prefix, at, size, "primary").map(({ id, record }) => ({
      id,
      record: { ...record, opacity: shown },
    })),
  ];
  return { records, line: boxOf(points), text: { ...at, w, h } };
}

function waveMarks(name, frame, wave, span, top, ctx) {
  const clear = radius("regular", ctx.theme) + ctx.theme.spacing[0];
  const [a, b] = [span.start, span.end].map((x) => stage(frame, [x, 0]));
  const ends = [a, b].map(([x]) => [x, top - clear]);
  const marks = [waveMark(`${name}:wavelength`, ends, [0, -1], LAMBDA, span.shown, ctx)];
  if (wave.form === "transverse") {
    const crest = stage(frame, [span.start, displacement(wave, span.start)]);
    marks.push(waveMark(`${name}:amplitude`, [a, crest], [1, 0], AMPLITUDE, span.shown, ctx));
  }
  const made = marks.filter((mark) => mark !== null);
  return {
    records: made.flatMap((mark) => mark.records),
    marks: { [name]: { lines: made.map((mark) => mark.line), numerals: made.map((m) => m.text) } },
  };
}

// The dots stand in rows below a free band at the top, where the wavelength's mark goes; their
// rest places keep an amplitude clear of each end, so no dot ever leaves the x range.
function longitudinal(object, wave, frame, range, color, drawn, ctx) {
  const { x, y } = range;
  const [from, to] = [x.low + wave.amplitude, x.high - wave.amplitude];
  const spacing = Math.max(wave.wavelength / WAVE_DOTS, (to - from) / (WAVE_ROW_MOST - 1));
  const count = Math.floor((to - from) / spacing + FIELD_SLACK) + 1;
  const start = from + (to - from - (count - 1) * spacing) / 2;
  const slot = (y.high - y.low) / (WAVE_ROWS + 1);
  const rows = Array.from({ length: WAVE_ROWS }, (_, j) => y.low + (j + 0.5) * slot);
  const shown = Math.min(count, Math.ceil(drawn * count - FIELD_SLACK));
  const records = [];
  for (const [j, height] of rows.entries()) {
    for (let i = 0; i < shown; i += 1) {
      const rest = start + i * spacing;
      const at = stage(frame, [rest + displacement(wave, rest), height]);
      const record = { kind: "dot", at, size: "thin", role: color, opacity: 1 };
      records.push({ id: `${object.name}:dot:${j}:${i}`, record });
    }
  }
  const [low, high] = [stage(frame, [x.low, y.low]), stage(frame, [x.high, rows.at(-1)])];
  const lift = radius("thin", ctx.theme);
  const place = { x: low[0], y: high[1] - lift, w: high[0] - low[0], h: low[1] - high[1] + lift };
  const positions = { places: { [object.name]: place } };
  const span = marksWave(object, ctx) ? markedSpan(wave, x) : null;
  if (span === null) return empty({ records, positions });
  const marked = waveMarks(object.name, frame, wave, span, high[1] - lift, ctx);
  records.push(...marked.records);
  return empty({ records, positions: { ...positions, marks: marked.marks } });
}

const wave = {
  attach: null,
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const on = object.settings.on.name;
    const frame = ctx.positions.axes[on];
    const range = ctx.objects.get(on).settings;
    const color = role(object, "accent");
    const sum = object.settings.from;
    const parts = sum === undefined ? [object] : sum.items.map((item) => ctx.objects.get(item.name));
    const waves = parts.map((part) => waveOf(part, ctx));
    if (!waves.every(settled)) return failed(object);
    const drawn = ctx.values[`${object.name}.drawn`] ?? 1;
    const [own] = waves;
    if (sum === undefined && own.form === "longitudinal") {
      return longitudinal(object, own, frame, range, color, drawn, ctx);
    }
    const height = (x) => waves.reduce((total, each) => total + displacement(each, x), 0);
    const samples = ctx.theme.caps.curve_samples;
    const { low, high } = range.x;
    const xs = Array.from({ length: samples }, (_, i) => low + ((high - low) * i) / (samples - 1));
    const points = xs.map((x) => stage(frame, [x, height(x)]));
    const records = [{ id: `${object.name}:curve`, record: stroke(points, "regular", color) }];
    const positions = { curves: { [object.name]: resampled(points) } };
    if (sum === undefined && own.form === "standing") {
      const still = { ...own, time: 0 };
      for (const [n, sign] of [1, -1].entries()) {
        const edge = xs.map((x) => stage(frame, [x, sign * displacement(still, x)]));
        const record = { ...stroke(edge, "thin", "muted"), opacity: FAINT };
        records.push({ id: `${object.name}:extreme:${n}`, record });
      }
      const halves = Math.round((2 * (high - low)) / own.wavelength);
      for (let k = 0; k <= halves && k <= drawn * halves + FIELD_SLACK; k += 1) {
        const at = stage(frame, [low + (k * own.wavelength) / 2, 0]);
        const record = { kind: "dot", at, size: "regular", role: "highlight", opacity: 1 };
        records.push({ id: `${object.name}:node:${k}`, record });
      }
    }
    const span = sum === undefined && marksWave(object, ctx) ? markedSpan(own, range.x) : null;
    if (span === null) return empty({ records, positions });
    const top = Math.max(height(span.start), height(span.end));
    const marked = waveMarks(object.name, frame, own, span, stage(frame, [0, top])[1], ctx);
    records.push(...marked.records);
    return empty({ records, positions: { ...positions, marks: marked.marks } });
  },
};

export function tangentStep(x) {
  return 1e-4 * Math.max(1, Math.abs(x));
}

function onCurve(plotted, x, ctx) {
  return number(plotted.settings.value.tree, { ...ctx.env, x }, ctx);
}

function pair(tree, env, ctx) {
  const value = ctx.evaluate(tree, env, new ctx.Budget(ctx.theme.caps.work));
  return Array.isArray(value) && value.length === 2 ? value : null;
}

function placement(object, ctx) {
  const on = ctx.objects.get(object.settings.on.name);
  if (on.kind === "axes") {
    const at = pair(object.settings.at.tree, ctx.env, ctx);
    return at === null ? null : { frame: ctx.positions.axes[on.name], at };
  }
  const x = number(object.settings.at.tree, ctx.env, ctx);
  const y = x === null ? null : onCurve(on, x, ctx);
  return y === null ? null : { frame: ctx.positions.axes[on.settings.on.name], at: [x, y] };
}

const point = {
  attach: "on",
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const placed = placement(object, ctx);
    if (placed === null) return failed(object);
    const [x, y] = placed.at;
    const at = stage(placed.frame, placed.at);
    const record = { kind: "dot", at, size: "regular", role: role(object, "accent"), opacity: 1 };
    return empty({
      records: [{ id: `${object.name}:dot`, record }],
      positions: { points: { [object.name]: at } },
      dials: { [`${object.name}.x`]: x, [`${object.name}.y`]: y },
    });
  },
};

// A body stands on its base: on a number line upright above the line, on a plot turned so its base
// lies along the curve's stage-pixel tangent, above the curve on screen; on axes it is held upright
// around its pair. turn runs along the base and up points away from what it rests on.
function resting(object, ctx) {
  const on = ctx.objects.get(object.settings.on.name);
  const size = ctx.theme.spacing[3] * ctx.zoom;
  if (on.kind === "number_line") {
    const x = number(object.settings.at.tree, ctx.env, ctx);
    if (x === null) return null;
    const base = stage(ctx.positions.axes[on.name], [x, 0]);
    return { base, turn: [1, 0], size, dials: { [`${object.name}.x`]: x } };
  }
  const placed = placement(object, ctx);
  if (placed === null) return null;
  const [x, y] = placed.at;
  const dials = { [`${object.name}.x`]: x, [`${object.name}.y`]: y };
  const at = stage(placed.frame, placed.at);
  if (on.kind === "axes") {
    return { base: [at[0], at[1] + size / 2], turn: [1, 0], size, dials };
  }
  const h = tangentStep(x);
  const [down, up] = [x - h, x + h].map((each) => onCurve(on, each, ctx));
  if (down === null || up === null) return null;
  const [a, b] = [stage(placed.frame, [x - h, down]), stage(placed.frame, [x + h, up])];
  const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
  return { base: at, turn: [(b[0] - a[0]) / length, (b[1] - a[1]) / length], size, dials };
}

function outline(shape, { base, turn, size }) {
  const up = [turn[1], -turn[0]];
  const r = size / 2;
  const centre = [base[0] + r * up[0], base[1] + r * up[1]];
  const point = (along, over) => [
    centre[0] + along * turn[0] + over * up[0],
    centre[1] + along * turn[1] + over * up[1],
  ];
  if (shape === "ball") {
    const angles = Array.from({ length: ROUND }, (_, k) => (2 * Math.PI * k) / ROUND);
    return {
      centre,
      corners: angles.map((angle) => point(r * Math.sin(angle), -r * Math.cos(angle))),
    };
  }
  return { centre, corners: [point(-r, -r), point(r, -r), point(r, r), point(-r, r)] };
}

const body = {
  attach: "on",
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const rest = resting(object, ctx);
    if (rest === null) return failed(object);
    const shape = object.settings.value?.text ?? "block";
    const { centre, corners } = outline(shape, rest);
    if (!corners.flat().every(Number.isFinite)) return failed(object);
    const color = role(object, "accent");
    const name = object.name;
    const xs = corners.map(([x]) => x);
    const ys = corners.map(([, y]) => y);
    const [left, top] = [Math.min(...xs), Math.min(...ys)];
    const drawn = { x: left, y: top, w: Math.max(...xs) - left, h: Math.max(...ys) - top };
    return empty({
      records: [
        { id: `${name}:fill`, record: { kind: "fill", points: corners, role: color, opacity: 1 } },
        { id: `${name}:edge`, record: { ...stroke(corners, "regular", color), closed: true } },
      ],
      positions: {
        points: { [name]: centre },
        marks: { [name]: { lines: [drawn], numerals: [] } },
      },
      dials: rest.dials,
    });
  },
};

function reach(at, direction, box) {
  let most = Infinity;
  for (const axis of [0, 1]) {
    const step = Math.abs(direction[axis]);
    if (step === 0) continue;
    const [low, high] = axis === 0 ? [box.x, box.x + box.w] : [box.y, box.y + box.h];
    most = Math.min(most, (at[axis] - low) / step, (high - at[axis]) / step);
  }
  return Math.max(0, most);
}

const tangent = {
  attach: "of",
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const plotted = ctx.objects.get(object.settings.of.name);
    const touching = ctx.objects.get(object.settings.at.name);
    const on = plotted.settings.on.name;
    const x = number(touching.settings.at.tree, ctx.env, ctx);
    if (x === null) return failed(object);
    const h = tangentStep(x);
    const [y, up, down] = [x, x + h, x - h].map((each) => onCurve(plotted, each, ctx));
    if ([y, up, down].includes(null)) return failed(object);
    const slope = (up - down) / (2 * h);
    const frame = ctx.positions.axes[on];
    const at = stage(frame, [x, y]);
    const [dx, dy] = [frame.scale[0], -frame.scale[1] * slope];
    const length = Math.hypot(dx, dy);
    const direction = [dx / length, dy / length];
    const box = ctx.boxes.get(on);
    const r = Math.min((TANGENT * box.w) / 2, reach(at, direction, box));
    const ends = [-r, r].map((t) => [at[0] + t * direction[0], at[1] + t * direction[1]]);
    if (!ends.flat().every(Number.isFinite)) return failed(object);
    return empty({
      records: [
        { id: `${object.name}:line`, record: stroke(ends, "regular", role(object, "accent")) },
      ],
      positions: { segments: { [object.name]: ends } },
      dials: { [`${object.name}.slope`]: slope },
    });
  },
};

function under(plotted, from, to, ctx) {
  const samples = ctx.theme.caps.curve_samples;
  const points = [];
  for (let i = 0; i < samples; i += 1) {
    const x = from + ((to - from) * i) / (samples - 1);
    const y = onCurve(plotted, x, ctx);
    if (y === null) return null;
    points.push([x, y]);
  }
  return points;
}

// The outline closes along y = 0, so the highlight runs round the whole region and the label's
// box holds all of it; draw clips the fill at its drawn share of the way from from to to.
const area_under = {
  attach: "of",
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const plotted = ctx.objects.get(object.settings.of.name);
    const on = plotted.settings.on.name;
    const [from, to] = ["from", "to"].map((key) => number(object.settings[key].tree, ctx.env, ctx));
    if (from === null || to === null) return failed(object);
    const drawn = ctx.values[`${object.name}.drawn`] ?? 1;
    const curve = under(plotted, from, to, ctx);
    const swept = under(plotted, from, from + drawn * (to - from), ctx);
    if (curve === null || swept === null) return failed(object);
    let area = 0;
    for (let i = 1; i < curve.length; i += 1) {
      area += ((curve[i][0] - curve[i - 1][0]) * (curve[i][1] + curve[i - 1][1])) / 2;
    }
    const { x, y } = ctx.objects.get(on).settings;
    const frame = ctx.positions.axes[on];
    const cut = (value, { low, high }) => Math.min(Math.max(value, low), high);
    const boxed = ([at, height]) => stage(frame, [cut(at, x), cut(height, y)]);
    const foot = (at) => boxed([at, 0]);
    const edge = curve.map(boxed);
    const color = role(object, "accent");
    const fill = [...swept.map(boxed), foot(swept.at(-1)[0]), foot(from)];
    const feet = [foot(to), foot(from)];
    const outline = [foot(from), ...resampled(edge, CURVE_POINTS - 1 - feet.length), ...feet];
    return empty({
      records: [
        {
          id: `${object.name}:fill`,
          record: { kind: "fill", points: fill, role: color, opacity: FILL },
        },
        {
          id: `${object.name}:edge`,
          record: stroke([foot(from), ...edge, ...feet], "thin", color),
        },
      ],
      positions: { curves: { [object.name]: outline } },
      dials: { [`${object.name}.area`]: area },
    });
  },
};

const ORIGIN = { items: [{ value: 0 }, { value: 0 }] };

function ends(vector) {
  return ["from", "to"].map((key) =>
    (vector.settings[key] ?? ORIGIN).items.map((item) => item.value),
  );
}

// The shaft's stroke grows with drawn as it is dressed, so the head rides its drawn end.
function arrow(prefix, tail, tip, drawn, color, theme) {
  const length = Math.hypot(tip[0] - tail[0], tip[1] - tail[1]);
  const [ux, uy] = [(tip[0] - tail[0]) / length, (tip[1] - tail[1]) / length];
  const head = Math.min(theme.spacing[1], length / 2);
  const base = [tip[0] - ux * head, tip[1] - uy * head];
  const [nx, ny] = [(-uy * head) / 2, (ux * head) / 2];
  const [ex, ey] = [tail[0] + (base[0] - tail[0]) * drawn, tail[1] + (base[1] - tail[1]) * drawn];
  const corners = [
    [ex + ux * head, ey + uy * head],
    [ex + nx, ey + ny],
    [ex - nx, ey - ny],
  ];
  return [
    { id: `${prefix}:shaft`, record: stroke([tail, base], "regular", color) },
    { id: `${prefix}:head`, record: { kind: "fill", points: corners, role: color, opacity: 1 } },
  ];
}

const vector = {
  attach: "on",
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const frame = ctx.positions.axes[object.settings.on.name];
    const [tail, tip] = ends(object).map((point) => stage(frame, point));
    if (Math.hypot(tip[0] - tail[0], tip[1] - tail[1]) === 0) return failed(object);
    const drawn = ctx.values[`${object.name}.drawn`] ?? 1;
    return empty({
      records: arrow(object.name, tail, tip, drawn, role(object, "primary"), ctx.theme),
      positions: { segments: { [object.name]: [tail, tip] } },
    });
  },
};

function host(object, ctx) {
  const on = ctx.objects.get(object.settings.on.name);
  return on.kind === "axes" ? on : ctx.objects.get(on.settings.on.name);
}

function foot(at, [tail, tip]) {
  const [dx, dy] = [tip[0] - tail[0], tip[1] - tail[1]];
  const share = ((at[0] - tail[0]) * dx + (at[1] - tail[1]) * dy) / (dx * dx + dy * dy);
  return [tail[0] + share * dx, tail[1] + share * dy];
}

// dressed() scales each stroke's progress by the drawn dial, so each dash's share of the reveal
// from the start to the foot is divided by it here; the dot at the foot fades in as it is drawn.
const projection = {
  attach: "of",
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const { of, on, side } = object.settings;
    const source = ctx.objects.get(of.name);
    const axes = host(source, ctx);
    const frame = ctx.positions.axes[axes.name];
    const placed = source.kind === "vector" ? { at: ends(source)[1] } : placement(source, ctx);
    if (placed === null) return failed(object);
    const from = placed.at;
    const { x, y } = axes.settings;
    const [x0, y0] = [crossing(x), crossing(y)];
    const axis = side?.name === "left" ? [[x0, 0], [x0, 1]] : [[0, y0], [1, y0]];
    const line = on === undefined ? axis : ends(ctx.objects.get(on.name));
    const at = foot(from, line);
    const [start, end] = [from, at].map((point) => stage(frame, point));
    const color = role(object, "muted");
    const drawn = ctx.values[`${object.name}.drawn`] ?? 1;
    const [dash] = ctx.theme.spacing;
    const length = Math.hypot(end[0] - start[0], end[1] - start[1]);
    const toward =
      length === 0 ? [0, 0] : [(start[0] - end[0]) / length, (start[1] - end[1]) / length];
    const along = (t) => [end[0] + toward[0] * (length - t), end[1] + toward[1] * (length - t)];
    const records = [];
    for (let n = 0; 2 * n * dash < length; n += 1) {
      const [low, high] = [2 * n * dash, Math.min((2 * n + 1) * dash, length)];
      const reached = Math.min(Math.max((drawn * length - low) / (high - low), 0), 1);
      const share = drawn > 0 ? reached / drawn : 0;
      records.push({
        id: `${object.name}:dash:${n}`,
        record: { ...stroke([along(low), along(high)], "thin", color), progress: share },
      });
    }
    if (on !== undefined && length > 0) {
      const [tail, tip] = line.map((point) => stage(frame, point));
      const span = Math.hypot(tip[0] - tail[0], tip[1] - tail[1]);
      const middle = [(tail[0] + tip[0]) / 2 - end[0], (tail[1] + tip[1]) / 2 - end[1]];
      const sign = middle[0] * (tip[0] - tail[0]) + middle[1] * (tip[1] - tail[1]) < 0 ? -1 : 1;
      const u = [(sign * (tip[0] - tail[0])) / span, (sign * (tip[1] - tail[1])) / span];
      const r = Math.min(ctx.theme.spacing[1], length);
      const corner = (a, b) => [0, 1].map((k) => end[k] + toward[k] * a + u[k] * b);
      records.push({
        id: `${object.name}:square`,
        record: stroke([corner(r, 0), corner(r, r), corner(0, r)], "thin", color),
      });
    }
    if (source.kind === "vector") {
      const [tail, tip] = ends(source).map((point) => stage(frame, foot(point, line)));
      if (Math.hypot(tip[0] - tail[0], tip[1] - tail[1]) > 0) {
        records.push(...arrow(`${object.name}:shadow`, tail, tip, drawn, color, ctx.theme));
      }
    }
    const dot = { kind: "dot", at: end, size: "thin", role: color, opacity: drawn };
    records.push({ id: `${object.name}:foot`, record: dot });
    return empty({
      records,
      positions: { segments: { [object.name]: [start, end] }, points: { [object.name]: end } },
      dials: {
        [`${object.name}.x`]: at[0],
        [`${object.name}.y`]: at[1],
        [`${object.name}.length`]: Math.hypot(from[0] - at[0], from[1] - at[1]),
      },
    });
  },
};

const BOWS = { below: [0, 1], above: [0, -1], left: [-1, 0], right: [1, 0] };
const TIES = { left: "below", right: "below", above: "right", below: "right" };
const SQUARE = 1e-9;
const brace = {
  attach: "between",
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const ends = object.settings.between.items.map((item) =>
      placement(ctx.objects.get(item.name), ctx),
    );
    if (ends.includes(null)) return failed(object);
    const [from, to] = ends.map(({ at }) => at);
    const dials = { [`${object.name}.length`]: Math.hypot(to[0] - from[0], to[1] - from[1]) };
    const [a, b] = ends.map(({ frame, at }) => stage(frame, at));
    const span = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (span === 0) return empty({ dials });
    const side = Object.hasOwn(object.settings, "side") ? object.settings.side.name : "below";
    const normal = [(a[1] - b[1]) / span, (b[0] - a[0]) / span];
    const lean = (toward) => normal[0] * toward[0] + normal[1] * toward[1];
    const toward = Math.abs(lean(BOWS[side])) < SQUARE ? BOWS[TIES[side]] : BOWS[side];
    const out = lean(toward) < 0 ? [-normal[0], -normal[1]] : normal;
    const [gap, depth] = ctx.theme.spacing;
    const clear = radius("regular", ctx.theme) + gap;
    const [start, end] = [a, b].map((point) =>
      [0, 1].map((axis) => point[axis] + out[axis] * clear),
    );
    const points = curly(start, end, out, depth);
    return empty({
      records: [
        { id: `${object.name}:brace`, record: stroke(points, "regular", role(object, "primary")) },
      ],
      positions: { curves: { [object.name]: points } },
      dials,
    });
  },
};

const SIDES = ["above", "below", "right", "left"];
const PARTED = {
  bars: DATA.bars,
  pipeline: SYSTEMS.pipeline,
  graph: STRUCTURES.graph,
  array: STRUCTURES.array,
  pictogram: DATA.pictogram,
};

// The target is drawn again only to read its part boxes, so the note aims at the very box the
// target drew, whatever it measures.
function aimed(object, target, ctx) {
  const whole = ctx.boxes.get(target.name);
  const { at, x } = object.settings;
  if (x !== undefined) {
    const frame = ctx.positions.axes[target.name];
    const [[low, y], [high]] = [x.low, x.high].map((value) => stage(frame, [value, 0]));
    const [tick] = ctx.theme.spacing;
    return { x: low, y: y - tick / 2, w: high - low, h: tick };
  }
  if (at === undefined) return whole;
  const drawn = PARTED[target.kind].draw(target, { ...ctx, box: whole });
  if (Object.hasOwn(drawn, "error")) return null;
  const part = drawn.parts.find(({ name }) => name === `${target.name}.${at.text}`);
  return part === undefined ? null : part.box;
}

// Without at or x, the whole target's point nearest the note can sit on a divider. The tip slides
// along that edge to the middle of the nearest stretch between neighbouring part sides, read along
// the edge, that is two spacing[0] long at the zoom, so it keeps that far from every part's corner.
function cleared(tip, object, target, ctx) {
  const { at, x } = object.settings;
  if (at !== undefined || x !== undefined || !Object.hasOwn(PARTED, target.kind)) return tip;
  const whole = ctx.boxes.get(target.name);
  const across = tip[1] === whole.y || tip[1] === whole.y + whole.h;
  if (!across && tip[0] !== whole.x && tip[0] !== whole.x + whole.w) return tip;
  const [axis, start, size] = across ? [0, "x", "w"] : [1, "y", "h"];
  const { parts } = PARTED[target.kind].draw(target, { ...ctx, box: whole });
  const sides = [whole, ...parts.map((part) => part.box)]
    .flatMap((box) => [box[start], box[start] + box[size]])
    .sort((a, b) => a - b);
  const room = ctx.theme.spacing[0] * ctx.zoom;
  const stretches = sides
    .slice(1)
    .map((high, n) => [sides[n], high])
    .filter(([low, high]) => high - low >= 2 * room);
  const off = ([low, high]) => Math.max(low - tip[axis], tip[axis] - high, 0);
  const nearest = stretches.reduce(
    (best, each) => (best === null || off(each) < off(best) ? each : best),
    null,
  );
  if (nearest === null) return tip;
  const middle = (nearest[0] + nearest[1]) / 2;
  return axis === 0 ? [middle, tip[1]] : [tip[0], middle];
}

function slid(at, size, low, span) {
  const start = low + span / 2 - Math.max(span, size) / 2;
  return Math.min(Math.max(at - size / 2, start), start + Math.max(span, size) - size);
}

// The note sits in the room layout keeps past its whole target, past the caption room below,
// centred on the part it names and slid along the target only as far as that room reaches.
function beside(anchor, whole, below, side, w, h, reach) {
  if (side === "left" || side === "right") {
    const y = slid(anchor.y + anchor.h / 2, h, whole.y, whole.h);
    return { x: side === "left" ? whole.x - reach - w : whole.x + whole.w + reach, y, w, h };
  }
  const x = slid(anchor.x + anchor.w / 2, w, whole.x, whole.w);
  const y = side === "above" ? whole.y - reach - h : whole.y + whole.h + below + reach;
  return { x, y, w, h };
}

function overlaps(a, b) {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

function inside(at, size, low, room) {
  return size > room ? low : Math.min(Math.max(at, low), low + room - size);
}

// A note takes the first side, its own first, where it sits on neither its target nor anything
// else its region holds: a member, a member's caption room or an earlier note. With none clear it
// keeps its own side.
function placedNote(object, ctx, earlier) {
  const { theme } = ctx;
  const target = ctx.objects.get(object.settings.on.name);
  const anchor = aimed(object, target, ctx);
  // A slot shows the dial value at the endpoint the frame is heading to, so a turning dial never
  // typesets the values it passes through.
  const text = rendered(object.settings.value, {}, ctx.ends ?? ctx.values);
  const result = ctx.glyphs.get({ label: text });
  if (anchor === null || Object.hasOwn(result, "error")) return null;
  const [pad, , , reach] = theme.spacing;
  const size = theme.text.body * (ctx.zooms.get(object.name) ?? 1);
  const w = (result.width * size) / EM + 2 * pad;
  const h = ((result.height + result.depth) * size) / EM + 2 * pad;
  const whole = ctx.boxes.get(target.name);
  const below = ctx.kept.get(target.name)?.caption?.h ?? 0;
  const side = Object.hasOwn(object.settings, "side")
    ? object.settings.side.name
    : PREFERRED_SIDE.callout;
  const bound = ctx.areas.get(object.region);
  const skipped = new Set(chain(ctx.objects, target.name));
  const taken = [whole, ...earlier];
  for (const [name, { region, box, caption }] of ctx.kept) {
    if (region !== object.region || skipped.has(name)) continue;
    taken.push(box, ...(caption === undefined ? [] : [caption]));
  }
  const notes = [side, ...SIDES.filter((each) => each !== side)].map((each) => {
    const start = beside(anchor, whole, below, each, w, h, reach);
    const x = inside(start.x, w, bound.x, bound.w);
    return { x, y: inside(start.y, h, bound.y, bound.h), w, h };
  });
  const note = notes.find((each) => !taken.some((box) => overlaps(each, box))) ?? notes[0];
  return { anchor, note, result, size };
}

function earlierNotes(ctx, region, last = null) {
  const earlier = [];
  for (const each of ctx.objects.values()) {
    if (each === last) break;
    if (each.kind !== "callout" || each.region !== region) continue;
    const before = placedNote(each, ctx, earlier);
    if (before !== null) earlier.push(before.note);
  }
  return earlier;
}

const callout = {
  attach: "on",
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const earlier = earlierNotes(ctx, object.region, object);
    const spot = placedNote(object, ctx, earlier);
    if (spot === null) return failed(object);
    const { anchor, note, result, size } = spot;
    const [pad] = ctx.theme.spacing;
    const color = role(object, "primary");
    const frame = rounded(note.x, note.y, note.w, note.h, pad);
    const at = { x: note.x + pad, y: note.y + pad };
    const records = [
      { id: `${object.name}:frame`, record: { ...stroke(frame, "thin", color), closed: true } },
      ...lettering(result, `${object.name}:g`, at, size, color),
    ];
    const marks = textMarks(object.name, [inkBox(result, { ...at, size })]);
    if (object.settings.x !== undefined) {
      const y = anchor.y + anchor.h / 2;
      const span = [
        [anchor.x, y],
        [anchor.x + anchor.w, y],
      ];
      records.push({ id: `${object.name}:span`, record: stroke(span, "regular", color) });
    }
    const parts = [{ name: `${object.name}.note`, kind: "note", box: note }];
    const target = ctx.objects.get(object.settings.on.name);
    const tip = cleared(leaderLine(anchor, note)[0], object, target, ctx);
    const [, tail] = leaderLine({ x: tip[0], y: tip[1], w: 0, h: 0 }, note);
    if (Math.hypot(tip[0] - tail[0], tip[1] - tail[1]) === 0) {
      return empty({ records, parts, positions: { marks } });
    }
    const drawn = ctx.values[`${object.name}.drawn`] ?? 1;
    records.push(...arrow(`${object.name}:arrow`, tail, tip, drawn, color, ctx.theme));
    // A line under the callout's own name would make labels treat its box as no obstacle, so the
    // arrow goes under a part name.
    const segments = { [`${object.name}.arrow`]: [tail, tip] };
    return empty({ records, parts, positions: { segments, marks } });
  },
};

function union(boxes) {
  const left = Math.min(...boxes.map(({ x }) => x));
  const top = Math.min(...boxes.map(({ y }) => y));
  const right = Math.max(...boxes.map(({ x, w }) => x + w));
  return { x: left, y: top, w: right - left, h: Math.max(...boxes.map(({ y, h }) => y + h)) - top };
}

// A box rings its members' laid boxes, each with the caption room kept under it, or the boxes of
// the parts it names, read by drawing the target again as a callout's aim is, grown on every side
// by spacing[2] at its zoom. Array cells abut, so a run of them is grown only across the row and
// its ends sit on the run's outer walls, clear of the neighbouring cells. Its caption keeps clear
// of the region's other laid boxes and caption rooms and, for parts, of the target's parts and the
// band a titled target keeps over them.
function ringed(object, ctx) {
  const names = object.settings.of.items.map((item) => item.name);
  const { at } = object.settings;
  const others = [...ctx.kept]
    .filter(([name, { region }]) => region === object.region && !names.includes(name))
    .map(([, { box }]) => box);
  const rooms = [...ctx.kept.values()]
    .filter(({ region, caption }) => region === object.region && caption !== undefined)
    .map(({ caption }) => caption);
  let boxes = names.flatMap((name) => {
    const { box, caption } = ctx.kept.get(name);
    return caption === undefined ? [box] : [box, caption];
  });
  const taken = [...others, ...rooms];
  if (at !== undefined) {
    const target = ctx.objects.get(names[0]);
    const whole = ctx.boxes.get(target.name);
    const drawn = PARTED[target.kind].draw(target, { ...ctx, box: whole });
    if (Object.hasOwn(drawn, "error")) return null;
    const wanted = new Set(at.items.map((item) => `${target.name}.${item.text ?? item.name}`));
    boxes = drawn.parts.filter(({ name }) => wanted.has(name)).map(({ box }) => box);
    taken.push(...drawn.parts.map(({ box }) => box));
    if (Object.hasOwn(TITLES, target.kind) && target.settings.label !== undefined) {
      const top = Math.min(...drawn.parts.map(({ box }) => box.y));
      taken.push({ ...whole, h: top - whole.y });
    }
  }
  const pad = ctx.theme.spacing[2] * (ctx.zooms.get(object.name) ?? 1);
  const along = at !== undefined && ctx.objects.get(names[0]).kind === "array" ? 0 : pad;
  const inner = union(boxes);
  const frame = {
    x: inner.x - along,
    y: inner.y - pad,
    w: inner.w + 2 * along,
    h: inner.h + 2 * pad,
  };
  return { frame, taken };
}

// The caption takes the first side, in the callout's order, where it stays inside its region and
// sits on nothing taken. With none clear it keeps above. A nested frame's caption keeps outside
// the frames around it, from its own frame's corner, so it sits on none of their lines.
function captioned(object, ctx, frame, taken, reach = frame) {
  const { label } = object.settings;
  if (label === undefined) return { caption: null };
  const result = ctx.glyphs.get({ label: rendered(label, {}, ctx.ends ?? ctx.values) });
  if (Object.hasOwn(result, "error")) return null;
  const zoom = ctx.zooms.get(object.name) ?? 1;
  const size = ctx.theme.text.body * zoom;
  const [w, h] = [(result.width * size) / EM, ((result.height + result.depth) * size) / EM];
  const gap = ctx.theme.spacing[0] * zoom;
  const spots = {
    above: { x: frame.x, y: reach.y - gap - h, w, h },
    below: { x: frame.x, y: reach.y + reach.h + gap, w, h },
    right: { x: reach.x + reach.w + gap, y: frame.y, w, h },
    left: { x: reach.x - gap - w, y: frame.y, w, h },
  };
  const bound = ctx.areas.get(object.region);
  const clear = (spot) =>
    spot.x >= bound.x &&
    spot.y >= bound.y &&
    spot.x + spot.w <= bound.x + bound.w &&
    spot.y + spot.h <= bound.y + bound.h &&
    !taken.some((box) => overlaps(spot, box));
  const side = SIDES.find((each) => clear(spots[each])) ?? "above";
  return { caption: spots[side], result, size };
}

// Boxes ringed alike share lines: a run of cells inside a box around its array keeps that box's
// top and bottom, and two runs ending on one cell keep its wall, so the later frame strokes over
// the earlier one. Each side a frame shares with a frame that encloses it steps inward a step per
// such frame, the step cut so the deepest share stays inside spacing[2]. A ring's reach is its
// frame with every frame enclosing it, which its caption keeps outside.
function stepped(boxes, rings, ctx) {
  const { tolerance } = ctx.theme.geometry;
  const near = (a, b) => Math.abs(a - b) <= tolerance;
  const edges = ({ x, y, w, h }) => [y, x + w, y + h, x];
  const frames = rings.map(({ frame }) => edges(frame));
  const outward = [-1, 1, 1, -1];
  const encloses = (k, n) => {
    const [outer, inner] = [frames[k], frames[n]];
    const around = outer.every((edge, side) => (edge - inner[side]) * outward[side] >= -tolerance);
    return around && (k < n || !outer.every((edge, side) => near(edge, inner[side])));
  };
  const shares = frames.map((own, n) =>
    own.map((edge, side) =>
      frames.filter((other, k) => k !== n && encloses(k, n) && near(other[side], edge)).length,
    ),
  );
  const deepest = Math.max(0, ...shares.flat());
  const moved = rings.map((ring, n) => {
    const zoom = ctx.zooms.get(boxes[n].name) ?? 1;
    const step = Math.min(ctx.theme.spacing[0], ctx.theme.spacing[2] / (deepest + 1)) * zoom;
    const [top, right, bottom, left] = shares[n].map((count) => count * step);
    const { x, y, w, h } = ring.frame;
    const frame = { x: x + left, y: y + top, w: w - left - right, h: h - top - bottom };
    return { ...ring, frame };
  });
  return moved.map((ring, n) => {
    const around = moved.filter((_, k) => k !== n && encloses(k, n)).map(({ frame }) => frame);
    return { ...ring, reach: union([ring.frame, ...around]) };
  });
}

// Every box of a region is ringed first, so a caption keeps clear of each other frame, and a
// caption is placed after the captions of the boxes declared before it and the region's notes.
function placedBoxes(ctx, region) {
  const boxes = [...ctx.objects.values()].filter(
    (each) => each.kind === "box" && each.region === region,
  );
  const ringing = boxes.map((each) => ringed(each, ctx));
  if (ringing.includes(null)) return null;
  const rings = stepped(boxes, ringing, ctx);
  const notes = earlierNotes(ctx, region);
  const placed = new Map();
  const captions = [];
  for (const [n, each] of boxes.entries()) {
    const frames = rings.filter((_, k) => k !== n).map(({ frame }) => frame);
    const taken = [...rings[n].taken, ...notes, ...frames, ...captions];
    const spot = captioned(each, ctx, rings[n].frame, taken, rings[n].reach);
    if (spot === null) return null;
    placed.set(each.name, { frame: rings[n].frame, ...spot });
    if (spot.caption !== null) captions.push(spot.caption);
  }
  return placed;
}

const box = {
  attach: "of",
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const placed = placedBoxes(ctx, object.region);
    if (placed === null) return failed(object);
    const spot = placed.get(object.name);
    const { frame, caption } = spot;
    const { x, y, w, h } = frame;
    const corners = [
      [x, y],
      [x + w, y],
      [x + w, y + h],
      [x, y + h],
    ];
    const color = role(object, "primary");
    // dressed() scales the frame's progress by the drawn dial, so the frame's share is divided by
    // it here; the caption's glyphs show only once the frame is round.
    const drawn = ctx.values[`${object.name}.drawn`] ?? 1;
    const stroked = drawn > 0 ? Math.min(drawn / STROKED, 1) / drawn : 0;
    const ring = { ...stroke(corners, "thin", color), closed: true, progress: stroked };
    const records = [{ id: `${object.name}:frame`, record: ring }];
    const positions = { curves: { [object.name]: [...corners, corners[0]] } };
    if (caption === null) return empty({ records, positions });
    const glyphs = lettering(spot.result, `${object.name}:g`, caption, spot.size, color);
    const written = Math.min(Math.max((drawn - STROKED) / (1 - STROKED), 0), 1);
    const shown = Math.ceil(written * glyphs.length - 1e-9);
    for (const [n, { id, record }] of glyphs.entries()) {
      records.push({ id, record: { ...record, opacity: n < shown ? 1 : 0 } });
    }
    const parts = [{ name: `${object.name}.caption`, kind: "caption", box: caption }];
    const marks = textMarks(object.name, [inkBox(spot.result, { ...caption, size: spot.size })]);
    return empty({ records, parts, positions: { ...positions, marks } });
  },
};

const label = {
  attach: "on",
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const result = ctx.glyphs.get({ label: object.settings.value.text });
    if (Object.hasOwn(result, "error")) return failed(object);
    const at = { x: ctx.box.x, y: ctx.box.y };
    const color = role(object, "primary");
    const size = ctx.theme.text.body * ctx.zoom;
    const records = lettering(result, `${object.name}:g`, at, size, color);
    return empty({ records });
  },
};

const iterate = {
  attach: null,
  measure: () => ({ w: 0, h: 0, texts: [] }),
  env(object, ctx) {
    const { from, next, count } = object.settings;
    const budget = new ctx.Budget(ctx.theme.caps.work);
    const list = ctx.iterate(from.value, next.tree, count.value, ctx.env, budget, next.params[0]);
    return Array.isArray(list) && list.every(Number.isFinite) ? list : null;
  },
  draw: (object, ctx) => empty({ dials: { [object.name]: [...ctx.env[object.name]] } }),
};

const dial = {
  attach: null,
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw: () => empty(),
};

const math = {
  attach: null,
  measure(object, ctx) {
    const result = ctx.glyphs.get(object.settings.value.tree);
    const size = ctx.theme.text.math;
    if (Object.hasOwn(result, "error")) return { w: 0, h: 0, texts: [size] };
    const scale = size / EM;
    return { w: result.width * scale, h: (result.height + result.depth) * scale, texts: [size] };
  },
  draw(object, ctx) {
    const result = ctx.glyphs.get(object.settings.value.tree);
    if (Object.hasOwn(result, "error")) return failed(object);
    const { box } = ctx;
    const scale = Math.min(box.w / result.width, box.h / (result.height + result.depth));
    const at = { x: box.x, y: box.y };
    const records = lettering(result, `${object.name}:g`, at, scale * EM, role(object, "primary"));
    return empty({ records });
  },
};

const TRACED = {
  plot,
  parametric_curve,
  area_under,
  contour_plot,
  vector_field,
  wave,
  vector,
  projection,
};

export const DESCENT = {
  axes,
  number_line,
  plane,
  plot,
  parametric_curve,
  contour_plot,
  vector_field,
  wave,
  point,
  body,
  tangent,
  area_under,
  vector,
  projection,
  brace,
  callout,
  box,
  label,
  iterate,
  dial,
  math,
};
