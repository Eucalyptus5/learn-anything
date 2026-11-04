import { drawnName, glyphRecords } from "./glyphs.mjs";
import { radius } from "./primitives.mjs";
import { inkBox, textMarks } from "./structures.mjs";

const EM = 1000;
const ASPECT = 16 / 10;
const DIGITS = 3;
const BAR = 0.6;
const FILL = 0.35;
const DOT = "thin";
const CROWD = 100;
const COLUMNS = 10;
const CAPTION_ROWS = 1.5;
const ICON = 0.42;
const ROUND = 16;
const GROUPS = ["accent", "primary", "warning", "muted"];
const SWEEP = (2 * Math.PI) / 3;
const TICKS = 10;
const TICK = 0.08;
const END_TICK = 0.16;
const NEEDLE = 0.78;
const HUB = 0.06;
const FACED = 0.5;
const WRITTEN = 0.7;
const ENDS = 6;
const SHADE = 0.5;
const FIT = 40;
const SLANT = 2;
const NUCLEUS = 0.3;
const HOLE_ROOM = 1.6;
const BALL = 0.09;
const PITCH = 2.15;
const ELECTRON = 0.035;
const LATTICE = 40;
const CORE_MOST = 0.5;
const PACKED = 0.4;
const SHELLED = 0.7;
const STAGGER = Math.PI / 5;
const KEY_SHARE = 0.08;
const BISECT = 40;
const PARTICLES = ["warning", "muted", "accent"];

function failed(object) {
  return { error: `${object.name} could not be drawn` };
}

function stage({ origin, scale }, [x, y]) {
  return [origin[0] + scale[0] * x, origin[1] - scale[1] * y];
}

function stroke(points, width, role) {
  return { kind: "stroke", points, width, role, opacity: 1, progress: 1, closed: false };
}

function lettering(result, prefix, x, y, size, role) {
  return glyphRecords(result, { x, y, size, role, opacity: 1, reveal: 1 }).map(
    ({ record }, n) => ({ id: `${prefix}:${n}`, record }),
  );
}

function written(value) {
  return String(Number(value.toPrecision(DIGITS)));
}

function scale(heights, range) {
  if (range !== undefined) return [range.low, range.high];
  const [low, high] = [Math.min(0, ...heights), Math.max(0, ...heights)];
  return low === high ? [0, 1] : [low, high];
}

// Each bar or bin is outlined by two strokes that start on the baseline and meet at the middle of
// its top, so drawing it raises both sides from the baseline at once.
function column(name, i, [left, right], base, reach) {
  const middle = (left + right) / 2;
  const corners = [
    [left, base],
    [right, base],
    [right, reach],
    [left, reach],
  ];
  const fill = {
    id: `${name}:fill:${i}`,
    record: { kind: "fill", points: corners, role: "accent", opacity: FILL },
  };
  const rises = [left, right].map((side, n) => ({
    id: `${name}:rise:${i}:${n}`,
    record: stroke(
      [
        [side, base],
        [side, reach],
        [middle, reach],
      ],
      "regular",
      "primary",
    ),
  }));
  const box = { x: left, y: Math.min(base, reach), w: right - left, h: Math.abs(base - reach) };
  return { fill, rises, box };
}

function ruler(name, plot, base, at, ends, size, gap) {
  const lines = [
    {
      id: `${name}:baseline`,
      record: stroke(
        [
          [plot.x, base],
          [plot.x + plot.w, base],
        ],
        "regular",
        "muted",
      ),
    },
    {
      id: `${name}:scale`,
      record: stroke(
        [
          [plot.x, at(ends[0][1])],
          [plot.x, at(ends[1][1])],
        ],
        "thin",
        "muted",
      ),
    },
  ];
  const em = size / EM;
  const texts = [];
  const glyphs = ends.flatMap(([part, value, result]) => {
    const x = plot.x - gap - result.width * em;
    const y = at(value) - ((result.height + result.depth) * em) / 2;
    texts.push(inkBox(result, { x, y, size }));
    return lettering(result, `${name}:${part}`, x, y, size, "muted");
  });
  return { lines, glyphs, texts };
}

const BEND = 6;

function bend(from, control, to) {
  return Array.from({ length: BEND }, (_, i) => {
    const t = (i + 1) / BEND;
    return [0, 1].map(
      (axis) => (1 - t) ** 2 * from[axis] + 2 * (1 - t) * t * control[axis] + t ** 2 * to[axis],
    );
  });
}

export function curly(start, end, out, depth) {
  const length = Math.hypot(end[0] - start[0], end[1] - start[1]);
  const along = [(end[0] - start[0]) / length, (end[1] - start[1]) / length];
  const r = Math.min(depth / 2, length / 8);
  const at = (s, h) => [0, 1].map((axis) => start[axis] + along[axis] * s + out[axis] * h);
  const half = length / 2;
  return [
    at(0, 0),
    ...bend(at(0, 0), at(0, r), at(r, r)),
    at(half - r, r),
    ...bend(at(half - r, r), at(half, r), at(half, 2 * r)),
    ...bend(at(half, 2 * r), at(half, r), at(half + r, r)),
    at(length - r, r),
    ...bend(at(length - r, r), at(length, r), at(length, 0)),
  ];
}

const bars = {
  attach: null,
  measure: (object, ctx) => ({ w: 0, h: 0, texts: [ctx.theme.text.small], aspect: ASPECT }),
  draw(object, ctx) {
    const { box, theme } = ctx;
    const name = object.name;
    const pairs = object.settings.items.items.map(({ items: [bar, height] }) => ({
      bar: bar.name,
      height: height.value,
    }));
    const [low, high] = scale(pairs.map(({ height }) => height), object.settings.range);
    const words = pairs.map(({ bar }) => drawnName(bar));
    const texts = [...words, written(low), written(high)].map((text) =>
      ctx.glyphs.get({ label: text }),
    );
    if (texts.some((result) => Object.hasOwn(result, "error"))) return failed(object);
    const names = texts.slice(0, pairs.length);
    const [lowText, highText] = texts.slice(pairs.length);
    const size = theme.text.small * ctx.zoom;
    const em = size / EM;
    const gap = theme.spacing[0];
    const tall = (result) => (result.height + result.depth) * em;
    const gutter = Math.max(lowText.width, highText.width) * em + gap;
    const top = box.y + tall(highText) / 2;
    const bottom = box.y + box.h - Math.max(...names.map(tall)) - gap;
    const plot = { x: box.x + gutter, y: top, w: box.w - gutter, h: bottom - top };
    if (plot.w <= 0 || plot.h <= 0) return failed(object);
    const at = (value) => plot.y + (plot.h * (high - value)) / (high - low);
    const base = at(0);
    const slot = plot.w / pairs.length;
    const wide = Math.min(slot * BAR, 2 * theme.spacing[4]);
    const every = Math.ceil((Math.max(...names.map((result) => result.width)) * em + gap) / slot);
    const fills = [];
    const rises = [];
    const glyphs = [];
    const inked = [];
    const parts = [];
    pairs.forEach(({ bar, height }, i) => {
      const middle = plot.x + slot * (i + 0.5);
      const drawn = column(name, i, [middle - wide / 2, middle + wide / 2], base, at(height));
      fills.push(drawn.fill);
      rises.push(...drawn.rises);
      if (i % every === 0) {
        const x = middle - (names[i].width * em) / 2;
        glyphs.push(...lettering(names[i], `${name}:name:${i}`, x, bottom + gap, size, "primary"));
        inked.push(inkBox(names[i], { x, y: bottom + gap, size }));
      }
      parts.push({ name: `${name}.${bar}`, kind: "bar", box: drawn.box });
    });
    const ends = [
      ["low", low, lowText],
      ["high", high, highText],
    ];
    const ruled = ruler(name, plot, base, at, ends, size, gap);
    glyphs.push(...ruled.glyphs);
    return {
      records: [...fills, ...rises, ...ruled.lines, ...glyphs],
      positions: { marks: textMarks(name, [...inked, ...ruled.texts]) },
      labels: [],
      dials: {},
      parts,
    };
  },
};

// Bins share their edges, so they touch; the x range's ends are written beneath the baseline, its
// low from the first bin's left edge and its high up to the last bin's right edge, clear of the
// count scale's ends to the left.
const histogram = {
  attach: null,
  measure: (object, ctx) => ({ w: 0, h: 0, texts: [ctx.theme.text.small], aspect: ASPECT }),
  draw(object, ctx) {
    const { box, theme } = ctx;
    const { name, settings } = object;
    const counts = settings.items.items.map((item) => item.value);
    const [low, high] = scale(counts, settings.range);
    const texts = [settings.x.low, settings.x.high, low, high].map((value) =>
      ctx.glyphs.get({ label: written(value) }),
    );
    if (texts.some((result) => Object.hasOwn(result, "error"))) return failed(object);
    const [fromText, toText, lowText, highText] = texts;
    const size = theme.text.small * ctx.zoom;
    const em = size / EM;
    const gap = theme.spacing[0];
    const tall = (result) => (result.height + result.depth) * em;
    const gutter = Math.max(lowText.width, highText.width) * em + gap;
    const top = box.y + tall(highText) / 2;
    const bottom = box.y + box.h - Math.max(tall(fromText), tall(toText)) - gap;
    const plot = { x: box.x + gutter, y: top, w: box.w - gutter, h: bottom - top };
    if (plot.w <= 0 || plot.h <= 0) return failed(object);
    const at = (value) => plot.y + (plot.h * (high - value)) / (high - low);
    const base = at(0);
    const wide = plot.w / counts.length;
    const fills = [];
    const rises = [];
    const parts = [];
    counts.forEach((count, i) => {
      const edges = [plot.x + wide * i, plot.x + wide * (i + 1)];
      const drawn = column(name, i, edges, base, at(count));
      fills.push(drawn.fill);
      rises.push(...drawn.rises);
      parts.push({ name: `${name}.bin${i + 1}`, kind: "bin", box: drawn.box });
    });
    const ends = [
      ["low", low, lowText],
      ["high", high, highText],
    ];
    const ruled = ruler(name, plot, base, at, ends, size, gap);
    const right = plot.x + plot.w - toText.width * em;
    const glyphs = [
      ...lettering(fromText, `${name}:from`, plot.x, base + gap, size, "primary"),
      ...lettering(toText, `${name}:to`, right, base + gap, size, "primary"),
      ...ruled.glyphs,
    ];
    const inked = [
      inkBox(fromText, { x: plot.x, y: base + gap, size }),
      inkBox(toText, { x: right, y: base + gap, size }),
      ...ruled.texts,
    ];
    return {
      records: [...fills, ...rises, ...ruled.lines, ...glyphs],
      positions: { marks: textMarks(name, inked) },
      labels: [],
      dials: {},
      parts,
    };
  },
};

// Every dot is drawn at every drawn value, those not yet shown at zero opacity, so the box the
// cloud reports holds still while draw brings them in by x; a highlight recolours each dot,
// since dressed() lights only strokes.
const scatter = {
  attach: "on",
  measure: () => ({ w: 0, h: 0, texts: [] }),
  draw(object, ctx) {
    const { name, settings } = object;
    const frame = ctx.positions.axes[settings.on.name];
    const pitch = 2 * radius(DOT, ctx.theme);
    const stacks = new Map();
    const dots = settings.items.items.map((item, n) => {
      if (item.kind === "tuple") {
        const at = item.items.map((each) => each.value);
        return { n, x: at[0], at: stage(frame, at) };
      }
      const height = stacks.get(item.value) ?? 0;
      stacks.set(item.value, height + 1);
      const [x, y] = stage(frame, [item.value, 0]);
      return { n, x: item.value, at: [x, y - height * pitch] };
    });
    const drawn = ctx.values[`${name}.drawn`] ?? 1;
    const highlight = ctx.values[`${name}.highlight`] ?? 0;
    const shown = Math.ceil(drawn * dots.length - 1e-9);
    const role = Object.hasOwn(settings, "color") ? settings.color.name : "accent";
    const records = [];
    [...dots]
      .sort((a, b) => a.x - b.x || a.n - b.n)
      .forEach(({ n, at }, order) => {
        const dot = { kind: "dot", at, size: DOT, role, opacity: order < shown ? 1 : 0 };
        records.push({ id: `${name}:dot:${n}`, record: dot });
        if (highlight > 0) {
          const lit = { ...dot, role: "highlight", opacity: dot.opacity * highlight };
          records.push({ id: `${name}:lit:${n}`, record: lit });
        }
      });
    return { records, positions: {}, labels: [], dials: {} };
  },
};

function arc([x, y], r, from, to, n) {
  return Array.from({ length: n }, (_, i) => {
    const angle = from + ((to - from) * i) / (n - 1);
    return [x + r * Math.cos(angle), y + r * Math.sin(angle)];
  });
}

function circle(at, r) {
  return arc(at, r, 0, 2 * Math.PI, ROUND + 1).slice(1);
}

function fill(points, role, opacity = 1) {
  return { kind: "fill", points, role, opacity };
}

function outline(points, width, role) {
  return { ...stroke(points, width, role), closed: true };
}

// Each icon is centred on its cell and reaches r from its centre; its last closed stroke is what a
// highlight brightens, since dressed() lights only strokes.
const ICONS = {
  dot: ([x, y], r, role) => {
    const disc = circle([x, y], 0.6 * r);
    return [fill(disc, role), outline(disc, "thin", role)];
  },
  square: ([x, y], r, role) => {
    const s = 0.65 * r;
    const corners = [
      [x - s, y - s],
      [x + s, y - s],
      [x + s, y + s],
      [x - s, y + s],
    ];
    return [fill(corners, role), outline(corners, "thin", role)];
  },
  person: ([x, y], r, role) => {
    const shoulders = arc([x, y + 0.3 * r], 0.6 * r, Math.PI, 2 * Math.PI, ROUND / 2 + 1);
    const body = [[x - 0.6 * r, y + 0.95 * r], ...shoulders, [x + 0.6 * r, y + 0.95 * r]];
    return [
      fill(circle([x, y - 0.65 * r], 0.27 * r), role),
      fill(body, role),
      outline(body, "thin", role),
    ];
  },
  coin: ([x, y], r, role) => {
    const disc = circle([x, y], 0.75 * r);
    return [fill(disc, role, FILL), outline(disc, "regular", role)];
  },
  apple: ([x, y], r, role) => {
    const body = circle([x, y + 0.15 * r], 0.65 * r);
    const leaf = [
      [x, y - 0.45 * r],
      [x + 0.15 * r, y - 0.95 * r],
      [x + 0.45 * r, y - 0.85 * r],
      [x + 0.2 * r, y - 0.55 * r],
    ];
    return [fill(body, role), fill(leaf, role), outline(body, "thin", role)];
  },
};

function counted(object, env, ctx) {
  return ctx.evaluate(object.settings.counts.tree, env, new ctx.Budget(ctx.theme.caps.work));
}

// A count between whole steps of its dial shows the whole icons it holds, never a part icon.
export function tally(object, value) {
  const groups = object.settings.items.items.map(({ items: [group] }) => group.name);
  const counts = groups.length === 1 ? [value] : value;
  if (!Array.isArray(counts) || !counts.every((count) => Number.isFinite(count) && count >= 0)) {
    return null;
  }
  const by = Object.hasOwn(object.settings, "by") ? object.settings.by.value : 1;
  const icons = counts.map((count) => Math.floor(count / by));
  const total = icons.reduce((sum, each) => sum + each, 0);
  return total > CROWD ? null : { groups, counts, icons, total, by };
}

function countText(count) {
  return Number.isInteger(count) ? String(count) : written(count);
}

// The box is measured for the most icons the count takes at its free dials' start values and at
// each one's ends, so it holds still while a dial turns; a crowd the samples missed shrinks its
// icons to fit.
const pictogram = {
  attach: null,
  measure(object, ctx) {
    const free = Object.entries(ctx.dials).filter(
      ([name]) => !name.includes(".") && !Object.hasOwn(ctx.traces, name),
    );
    const start = Object.fromEntries(free.map(([name, dial]) => [name, dial.value]));
    const envs = [
      start,
      ...free.flatMap(([name, dial]) => [
        { ...start, [name]: dial.low },
        { ...start, [name]: dial.high },
      ]),
    ];
    const totals = envs
      .map((env) => tally(object, counted(object, env, ctx)))
      .filter((each) => each !== null)
      .map(({ total }) => total);
    const rows = Math.max(1, Math.ceil(Math.max(0, ...totals) / COLUMNS));
    return {
      w: 0,
      h: 0,
      texts: [ctx.theme.text.small],
      aspect: COLUMNS / (rows + CAPTION_ROWS),
    };
  },
  draw(object, ctx) {
    const { box, theme } = ctx;
    const { name, settings } = object;
    const now = tally(object, counted(object, ctx.env, ctx));
    if (now === null) return failed(object);
    const ends = Object.fromEntries(
      Object.entries(ctx.ends ?? {}).filter(([dial]) => !dial.includes(".")),
    );
    const heading = tally(object, counted(object, { ...ctx.env, ...ends }, ctx)) ?? now;
    const texts = heading.groups.map(
      (group, g) => `${drawnName(group)} ${countText(heading.counts[g])}`,
    );
    if (heading.by > 1) texts.push(`each = ${heading.by}`);
    const results = texts.map((text) => ctx.glyphs.get({ label: text }));
    if (results.some((result) => Object.hasOwn(result, "error"))) return failed(object);
    const size = theme.text.small * ctx.zoom;
    const em = size / EM;
    const gap = theme.spacing[0];
    const space = theme.spacing[1] * ctx.zoom;
    const tall = Math.max(...results.map((result) => (result.height + result.depth) * em));
    const lines = [[]];
    let reach = 0;
    results.forEach((result, n) => {
      const wide = result.width * em;
      if (lines.at(-1).length > 0 && reach + space + wide > box.w) {
        lines.push([]);
        reach = 0;
      }
      reach += (lines.at(-1).length > 0 ? space : 0) + wide;
      lines.at(-1).push(n);
    });
    const caption = lines.length * tall + (lines.length - 1) * gap;
    const rows = Math.max(1, Math.ceil(now.total / COLUMNS));
    const pitch = Math.min(box.w / COLUMNS, (box.h - caption - gap) / rows);
    if (pitch <= 0) return failed(object);
    const left = box.x + (box.w - COLUMNS * pitch) / 2;
    const r = ICON * pitch;
    const centre = (at) => [
      left + ((at % COLUMNS) + 0.5) * pitch,
      box.y + (Math.floor(at / COLUMNS) + 0.5) * pitch,
    ];
    const shown = Math.floor((ctx.values[`${name}.drawn`] ?? 1) * now.total + 1e-9);
    const kind = Object.hasOwn(settings, "icon") ? settings.icon.text : "dot";
    const records = [];
    const parts = [];
    let first = 0;
    now.icons.forEach((count, g) => {
      const cells = Array.from({ length: count }, (_, n) => centre(first + n));
      cells.slice(0, Math.max(0, shown - first)).forEach((at, n) => {
        ICONS[kind](at, r, GROUPS[g]).forEach((record, part) => {
          records.push({ id: `${name}:icon:${first + n}:${part}`, record });
        });
      });
      // A group with no icons reports an empty box where its first icon would sit, so a callout
      // naming it still has a place to aim.
      const [x, y] = centre(first);
      const xs = cells.map(([each]) => each);
      const ys = cells.map(([, each]) => each);
      const extent =
        count === 0
          ? { x, y, w: 0, h: 0 }
          : {
              x: Math.min(...xs) - r,
              y: Math.min(...ys) - r,
              w: Math.max(...xs) - Math.min(...xs) + 2 * r,
              h: Math.max(...ys) - Math.min(...ys) + 2 * r,
            };
      parts.push({ name: `${name}.${now.groups[g]}`, kind: "group", box: extent });
      first += count;
    });
    const legend = [];
    let y = box.y + box.h - caption;
    for (const line of lines) {
      let x = box.x;
      for (const n of line) {
        const role = n < heading.groups.length ? GROUPS[n] : "muted";
        records.push(...lettering(results[n], `${name}:caption:${n}`, x, y, size, role));
        legend.push(inkBox(results[n], { x, y, size }));
        x += results[n].width * em + space;
      }
      y += tall + gap;
    }
    const positions = { marks: textMarks(name, legend) };
    return { records, positions, labels: [], dials: {}, parts };
  },
};

// Each band's top edge is as wide as its share of the first count and its lower edge meets the
// band below, so the bands taper into one funnel; the last band keeps its width as a spout. The
// silhouette is two strokes from the middle of the rim down to the middle of the spout's foot, and
// each inner divider two strokes spreading out from the axis. A stage's name and count sit centred
// inside its band when the band is wide enough across the rows the words fill; a band too narrow
// has them just past its slanted right edge, and the funnel narrows until those stay in the box.
// The box's foot is left empty so the caption below stays clear of the spout.
const funnel = {
  attach: null,
  measure: (object, ctx) => ({ w: 0, h: 0, texts: [ctx.theme.text.small], aspect: ASPECT }),
  draw(object, ctx) {
    const { box, theme } = ctx;
    const name = object.name;
    const stages = object.settings.items.items.map(({ items: [stage, count] }) => ({
      stage: stage.name,
      count: count.value,
    }));
    const texts = stages.map(({ stage, count }) =>
      ctx.glyphs.get({ label: `${drawnName(stage)} ${countText(count)}` }),
    );
    if (texts.some((result) => Object.hasOwn(result, "error"))) return failed(object);
    const size = theme.text.small * ctx.zoom;
    const em = size / EM;
    const space = theme.spacing[1] * ctx.zoom;
    const band = (box.h - theme.spacing[2] * ctx.zoom) / stages.length;
    if (band <= 0) return failed(object);
    const first = stages[0].count;
    const shares = stages.map(({ count }) => count / first);
    const reach = stages.map((_, i) => [shares[i], shares[Math.min(i + 1, stages.length - 1)]]);
    const lettered = texts.map((result, i) => {
      const w = result.width * em;
      const h = (result.height + result.depth) * em;
      const [upper, lower] = reach[i];
      const at = (along) => upper + (lower - upper) * Math.min(1, Math.max(0, along));
      return { result, w, h, top: at((band - h) / 2 / band), narrow: at((band + h) / 2 / band) };
    });
    let wide = box.w;
    let beside = [];
    for (let round = 0; round <= stages.length; round += 1) {
      const outside = lettered.filter(({ w, narrow }) => wide * narrow < w + 2 * space);
      if (outside.length === beside.length) break;
      beside = outside;
      wide = Math.min(box.w, ...beside.map(({ w, top }) => (2 * (box.w - space - w)) / (1 + top)));
    }
    if (wide <= 0) return failed(object);
    const axis = box.x + wide / 2;
    const tops = stages.map((_, i) => box.y + i * band);
    const foot = box.y + stages.length * band;
    const fills = [];
    const dividers = [];
    const glyphs = [];
    const inked = [];
    const parts = [];
    stages.forEach(({ stage }, i) => {
      const [upper, lower] = reach[i].map((share) => (wide * share) / 2);
      const top = tops[i];
      const bottom = top + band;
      const corners = [
        [axis - upper, top],
        [axis + upper, top],
        [axis + lower, bottom],
        [axis - lower, bottom],
      ];
      fills.push({ id: `${name}:fill:${i}`, record: fill(corners, "accent", FILL) });
      if (i > 0) {
        [-1, 1].forEach((side, n) => {
          const points = [
            [axis, top],
            [axis + side * upper, top],
          ];
          const record = stroke(points, "thin", "primary");
          dividers.push({ id: `${name}:divide:${i}:${n}`, record });
        });
      }
      const label = lettered[i];
      const { result, w, h } = label;
      const x = beside.includes(label) ? axis + (wide * label.top) / 2 + space : axis - w / 2;
      const y = (top + bottom) / 2 - h / 2;
      glyphs.push(...lettering(result, `${name}:stage:${i}`, x, y, size, "primary"));
      inked.push(inkBox(result, { x, y, size }));
      const extent = { x: axis - upper, y: top, w: 2 * upper, h: band };
      parts.push({ name: `${name}.${stage}`, kind: "stage", box: extent });
    });
    const outlines = [-1, 1].map((side, n) => {
      const edge = stages.flatMap((_, i) => [
        [axis + (side * wide * reach[i][0]) / 2, tops[i]],
        ...(i + 1 < stages.length ? [] : [[axis + (side * wide * reach[i][1]) / 2, foot]]),
      ]);
      const points = [[axis, box.y], ...edge, [axis, foot]];
      return { id: `${name}:outline:${n}`, record: stroke(points, "regular", "primary") };
    });
    return {
      records: [...fills, ...dividers, ...outlines, ...glyphs],
      positions: { marks: textMarks(name, inked) },
      labels: [],
      dials: {},
      parts,
    };
  },
};

function aim([x, y], r, turn) {
  return [x + r * Math.sin(turn), y - r * Math.cos(turn)];
}

function between(drawn, from, to) {
  return Math.min(Math.max((drawn - from) / (to - from), 0), 1);
}

// Turns run clockwise from straight up, so the range's low sits at the lower left and its high at
// the lower right with the gap between them opening downward. dressed() scales each stroke's
// progress and each fill's opacity by the drawn dial, so each share here is divided by it. It also
// keeps only the first ceil(drawn * glyphs) glyphs, so the end numbers cannot finish before drawn
// passes (glyphs - 1) / glyphs and the needle waits for that: the face and ticks stroke in, the
// end numbers are written, then the needle swings up from the low end to the reading.
const gauge = {
  attach: null,
  measure: (object, ctx) => ({ w: 0, h: 0, texts: [ctx.theme.text.small], aspect: 1 }),
  draw(object, ctx) {
    const { box, theme } = ctx;
    const { name, settings } = object;
    const { low, high } = settings.range;
    const { reads } = settings;
    const value = reads.kind === "ref" ? ctx.values[reads.name] : reads.value;
    if (typeof value !== "number" || !Number.isFinite(value)) return failed(object);
    const texts = [low, high].map((end) =>
      ctx.glyphs.get({ label: String(Number(end.toPrecision(ENDS))) }),
    );
    if (texts.some((result) => Object.hasOwn(result, "error"))) return failed(object);
    const size = theme.text.small * ctx.zoom;
    const em = size / EM;
    const gap = theme.spacing[0];
    const inset = theme.widths.regular / 2;
    const wide = Math.max(...texts.map((result) => result.width * em));
    const tall = Math.max(...texts.map((result) => (result.height + result.depth) * em));
    const side = Math.sin(SWEEP);
    const drop = -Math.cos(SWEEP);
    const r = Math.min(
      box.w / 2 - inset,
      (box.w / 2 - wide / 2) / side,
      (box.h - 2 * inset - gap - tall) / (1 + drop),
    );
    if (!(r > 0)) return failed(object);
    const reach = 2 * inset + (1 + drop) * r + gap + tall;
    const centre = [box.x + box.w / 2, box.y + (box.h - reach) / 2 + inset + r];
    const drawn = ctx.values[`${name}.drawn`] ?? 1;
    const faced = drawn > 0 ? between(drawn, 0, FACED) / drawn : 0;
    const steps = ROUND * 3;
    const rim = Array.from({ length: steps + 1 }, (_, i) =>
      aim(centre, r, -SWEEP + (2 * SWEEP * i) / steps),
    );
    const face = { ...stroke(rim, "regular", "primary"), progress: faced };
    const records = [{ id: `${name}:face`, record: face }];
    for (let k = 0; k <= TICKS; k += 1) {
      const turn = -SWEEP + (2 * SWEEP * k) / TICKS;
      const end = k === 0 || k === TICKS;
      const inner = r * (1 - (end ? END_TICK : TICK));
      const points = [aim(centre, r, turn), aim(centre, inner, turn)];
      const tick = stroke(points, end ? "regular" : "thin", end ? "primary" : "muted");
      records.push({ id: `${name}:tick:${k}`, record: { ...tick, progress: faced } });
    }
    const ends = texts.map((result, n) => {
      const [x, y] = aim(centre, r, n === 0 ? -SWEEP : SWEEP);
      return inkBox(result, { x: x - (result.width * em) / 2, y: y + inset + gap, size });
    });
    const glyphs = texts.flatMap((result, n) => {
      const prefix = `${name}:${n === 0 ? "low" : "high"}`;
      return lettering(result, prefix, ends[n].x, ends[n].y, size, "muted");
    });
    const written = Math.max(WRITTEN, (glyphs.length - 1) / glyphs.length);
    const shown = Math.ceil(between(drawn, FACED, written) * glyphs.length - 1e-9);
    glyphs.forEach(({ id, record }, n) => {
      records.push({ id, record: { ...record, opacity: n < shown ? 1 : 0 } });
    });
    const swung = drawn > written ? 1 / drawn : 0;
    const reading = (2 * SWEEP * (value - low)) / (high - low);
    const pointing = -SWEEP + reading * between(drawn, written, 1);
    const needle = stroke([centre, aim(centre, NEEDLE * r, pointing)], "regular", "accent");
    records.push(
      { id: `${name}:needle`, record: { ...needle, progress: swung } },
      { id: `${name}:hub`, record: fill(circle(centre, HUB * r), "accent", swung) },
    );
    return { records, positions: { marks: textMarks(name, ends) }, labels: [], dials: {} };
  },
};

function clamp(value) {
  return Math.min(Math.max(value, -1), 1);
}

// Each name sits beside its slice's middle just outside the rim: a name at the side of the circle
// starts or ends there, one at the top or the bottom is centred on it, and one between slides
// smoothly from the one to the other, so no name reaches back over the circle.
function named(r, gap, slices) {
  return slices.map(({ middle, w, h }) => {
    const [dx, dy] = [Math.sin(middle), -Math.cos(middle)];
    return {
      x: (r + gap) * dx + (w * (clamp(SLANT * dx) - 1)) / 2,
      y: (r + gap) * dy + (h * (clamp(SLANT * dy) - 1)) / 2,
      w,
      h,
    };
  });
}

function reach(r, inset, boxes) {
  const xs = [-r - inset, r + inset, ...boxes.flatMap(({ x, w }) => [x, x + w])];
  const ys = [-r - inset, r + inset, ...boxes.flatMap(({ y, h }) => [y, y + h])];
  const [left, top] = [Math.min(...xs), Math.min(...ys)];
  return { x: left, y: top, w: Math.max(...xs) - left, h: Math.max(...ys) - top };
}

// A slice is shaded in the next colour along; with one slice past a multiple of the colours the
// last would wear the first's colour beside it, so it takes the second's instead.
function shade(i, count) {
  if (count > 1 && i === count - 1 && i % GROUPS.length === 0) return GROUPS[1];
  return GROUPS[i % GROUPS.length];
}

// Turns run clockwise from straight up. dressed() scales each stroke's progress and each fill's
// opacity by the drawn dial, so the rim, drawn whole, sweeps round with it; each slice's shading
// and the line that opens it are cut to the swept turn and divided by drawn, and a name waits
// until the sweep passes the middle of its slice.
const pie = {
  attach: null,
  measure: (object, ctx) => ({ w: 0, h: 0, texts: [ctx.theme.text.small], aspect: 3 / 2 }),
  draw(object, ctx) {
    const { box, theme } = ctx;
    const name = object.name;
    const pairs = object.settings.items.items.map(({ items: [slice, value] }) => ({
      slice: slice.name,
      value: value.value,
    }));
    const total = pairs.reduce((sum, { value }) => sum + value, 0);
    if (!(total > 0) || pairs.some(({ value }) => !(value > 0))) return failed(object);
    const texts = pairs.map(({ slice }) => ctx.glyphs.get({ label: drawnName(slice) }));
    if (texts.some((result) => Object.hasOwn(result, "error"))) return failed(object);
    const size = theme.text.small * ctx.zoom;
    const em = size / EM;
    const gap = theme.spacing[0];
    const inset = theme.widths.regular / 2;
    let before = 0;
    const slices = pairs.map(({ value }, i) => {
      const from = (2 * Math.PI * before) / total;
      before += value;
      const to = (2 * Math.PI * before) / total;
      const result = texts[i];
      const h = (result.height + result.depth) * em;
      return { from, to, middle: (from + to) / 2, w: result.width * em, h };
    });
    const fits = (r) => {
      const whole = reach(r, inset, named(r, gap, slices));
      return whole.w <= box.w && whole.h <= box.h;
    };
    let [low, high] = [0, Math.min(box.w, box.h) / 2];
    for (let n = 0; n < FIT; n += 1) {
      const mid = (low + high) / 2;
      if (fits(mid)) low = mid;
      else high = mid;
    }
    const r = low;
    if (!(r > gap)) return failed(object);
    const boxes = named(r, gap, slices);
    const whole = reach(r, inset, boxes);
    const centre = [
      box.x + (box.w - whole.w) / 2 - whole.x,
      box.y + (box.h - whole.h) / 2 - whole.y,
    ];
    const drawn = ctx.values[`${name}.drawn`] ?? 1;
    const share = drawn > 0 ? 1 / drawn : 0;
    const swept = 2 * Math.PI * drawn;
    const round = ROUND * 4;
    const records = [];
    slices.forEach(({ from, to }, i) => {
      const end = Math.min(to, swept);
      if (end <= from) return;
      const n = Math.max(2, Math.ceil((round * (end - from)) / (2 * Math.PI)) + 1);
      const curve = Array.from({ length: n }, (_, k) =>
        aim(centre, r, from + ((end - from) * k) / (n - 1)),
      );
      const shaded = fill([centre, ...curve], shade(i, slices.length), SHADE * share);
      records.push({ id: `${name}:slice:${i}`, record: shaded });
    });
    const rim = Array.from({ length: round + 1 }, (_, k) =>
      aim(centre, r, (2 * Math.PI * k) / round),
    );
    records.push({ id: `${name}:rim`, record: stroke(rim, "regular", "primary") });
    if (slices.length > 1) {
      slices.forEach(({ from }, i) => {
        const edge = stroke([centre, aim(centre, r, from)], "regular", "primary");
        const opened = swept >= from ? share : 0;
        records.push({ id: `${name}:edge:${i}`, record: { ...edge, progress: opened } });
      });
    }
    const inked = [];
    slices.forEach(({ middle }, i) => {
      const x = centre[0] + boxes[i].x;
      const y = centre[1] + boxes[i].y;
      inked.push(inkBox(texts[i], { x, y, size }));
      const shown = swept >= middle - 1e-9 ? 1 : 0;
      lettering(texts[i], `${name}:name:${i}`, x, y, size, "primary").forEach(({ id, record }) => {
        records.push({ id, record: { ...record, opacity: record.opacity * shown } });
      });
    });
    return { records, positions: { marks: textMarks(name, inked) }, labels: [], dials: {} };
  },
};

// Circles of radius 1 with centres one radius apart, each name's bearing clockwise from straight
// up, and the spot each region's text is centred on, keyed by the bits of the sets that cover it.
// Three sets keep that spacing on a triangle, two above and one below. A part two of them share
// is a slanted sliver, so its text sits where the sliver is widest across rather than at its
// middle; the rest sit at the point farthest from every edge.
const VENNS = {
  2: {
    centres: [
      [-0.5, 0],
      [0.5, 0],
    ],
    names: [-Math.PI / 4, Math.PI / 4],
    spots: { 1: [-1, 0], 2: [1, 0], 3: [0, 0] },
  },
  3: {
    centres: [
      [-0.5, -0.5 / Math.sqrt(3)],
      [0.5, -0.5 / Math.sqrt(3)],
      [0, 1 / Math.sqrt(3)],
    ],
    names: [-Math.PI / 3, Math.PI / 3, Math.PI],
    spots: {
      1: [-0.955, -0.55],
      2: [0.955, -0.55],
      4: [0, 1.1],
      3: [0, -0.6],
      5: [-0.6, 0.5],
      6: [0.6, 0.5],
      7: [0, 0],
    },
  },
};
const HUES = ["accent", "warning", "primary"];
const VEIL = 0.18;
const LEAD = 0.06;
const RINGED = 0.75;

function held(value) {
  return value.kind === "text" ? value.text : String(value.value);
}

// The share of the draw's time at which the drawn dial, rising on the enter ease, reads drawn.
export function elapsed(theme, drawn) {
  const [x1, y1, x2, y2] = theme.easings.enter;
  const bezier = (a, b, s) => 3 * (1 - s) ** 2 * s * a + 3 * (1 - s) * s * s * b + s ** 3;
  let [low, high] = [0, 1];
  for (let n = 0; n < FIT; n += 1) {
    const mid = (low + high) / 2;
    if (bezier(y1, y2, mid) < drawn) low = mid;
    else high = mid;
  }
  return bezier(x1, x2, (low + high) / 2);
}

// dressed() scales each stroke's progress and each fill's opacity by the drawn dial, so each
// circle's share is divided by it. The drawn dial rises on the enter ease, which covers about its
// first fifth in the first twentieth of the draw's time, and a step's first painted frame lands
// about that late, so the circles are paced by the draw's time rather than by the dial: none
// starts before LEAD of it, then each strokes over an equal span of it until RINGED, its shade
// deepening with the square of its stroke. Each name waits for its circle to close. The block is
// paced: over the rest of the time it writes the region texts glyph by glyph in the order items
// lists them, which dressed() would otherwise ration across the names and texts together.
const venn = {
  attach: null,
  paced: true,
  measure: (object, ctx) => ({
    w: 0,
    h: 0,
    texts: [ctx.theme.text.small],
    aspect: object.settings.nodes.items.length === 3 ? 6 / 5 : 7 / 4,
  }),
  draw(object, ctx) {
    const { box, theme } = ctx;
    const name = object.name;
    const sets = object.settings.nodes.items.map((item) => item.name);
    const layout = VENNS[sets.length];
    if (layout === undefined) return failed(object);
    const regions = object.settings.items.items.map(({ items: [key, value] }) => {
      const members = key.kind === "tuple" ? key.items.map((item) => item.name) : [key.name];
      const bits = members.reduce((sum, member) => sum | (1 << sets.indexOf(member)), 0);
      return { spot: layout.spots[bits], text: held(value) };
    });
    if (regions.some(({ spot }) => spot === undefined)) return failed(object);
    const titles = sets.map((set) => ctx.glyphs.get({ label: drawnName(set) }));
    const texts = regions.map(({ text }) => ctx.glyphs.get({ label: text }));
    if ([...titles, ...texts].some((result) => Object.hasOwn(result, "error"))) {
      return failed(object);
    }
    const size = theme.text.small * ctx.zoom;
    const em = size / EM;
    const gap = theme.spacing[0];
    const inset = theme.widths.regular / 2;
    const extent = (result) => ({ w: result.width * em, h: (result.height + result.depth) * em });
    const tags = (r) =>
      titles.map((result, i) => {
        const [cx, cy] = layout.centres[i];
        const [{ x, y, w, h }] = named(r, gap, [{ middle: layout.names[i], ...extent(result) }]);
        return { x: x + cx * r, y: y + cy * r, w, h };
      });
    const spread = (r) => {
      const rings = layout.centres.map(([cx, cy]) => {
        const reach = r + inset;
        return { x: cx * r - reach, y: cy * r - reach, w: 2 * reach, h: 2 * reach };
      });
      const boxes = [...rings, ...tags(r)];
      const left = Math.min(...boxes.map(({ x }) => x));
      const top = Math.min(...boxes.map(({ y }) => y));
      const right = Math.max(...boxes.map(({ x, w }) => x + w));
      const bottom = Math.max(...boxes.map(({ y, h }) => y + h));
      return { x: left, y: top, w: right - left, h: bottom - top };
    };
    let [low, high] = [0, Math.min(box.w, box.h) / 2];
    for (let n = 0; n < FIT; n += 1) {
      const mid = (low + high) / 2;
      const whole = spread(mid);
      if (whole.w <= box.w && whole.h <= box.h) low = mid;
      else high = mid;
    }
    const r = low;
    if (!(r > gap)) return failed(object);
    const whole = spread(r);
    const origin = [
      box.x + (box.w - whole.w) / 2 - whole.x,
      box.y + (box.h - whole.h) / 2 - whole.y,
    ];
    const drawn = ctx.values[`${name}.drawn`] ?? 1;
    const time = elapsed(theme, drawn);
    const span = (RINGED - LEAD) / sets.length;
    const ringed = (i) => between(time, LEAD + i * span, LEAD + (i + 1) * span);
    const share = (i) => (drawn > 0 ? ringed(i) / drawn : 0);
    const shaded = (i) => (drawn > 0 ? ringed(i) ** 2 / drawn : 0);
    const round = ROUND * 4;
    const rings = layout.centres.map(([cx, cy]) => {
      const at = [origin[0] + cx * r, origin[1] + cy * r];
      return Array.from({ length: round + 1 }, (_, k) => aim(at, r, (2 * Math.PI * k) / round));
    });
    const records = rings.map((points, i) => ({
      id: `${name}:shade:${i}`,
      record: fill(points, HUES[i], VEIL * shaded(i)),
    }));
    rings.forEach((points, i) => {
      const ring = stroke(points, "regular", HUES[i]);
      records.push({ id: `${name}:ring:${i}`, record: { ...ring, progress: share(i) } });
    });
    const inked = [];
    const write = (result, prefix, left, top, role, shown) => {
      inked.push(inkBox(result, { x: left, y: top, size }));
      lettering(result, prefix, left, top, size, role).forEach(({ id, record }) => {
        records.push({ id, record: { ...record, opacity: record.opacity * shown } });
      });
    };
    tags(r).forEach(({ x, y }, i) => {
      const shown = ringed(i) >= 1 ? 1 : 0;
      write(titles[i], `${name}:name:${i}`, origin[0] + x, origin[1] + y, HUES[i], shown);
    });
    const before = records.length;
    regions.forEach(({ spot: [sx, sy] }, j) => {
      const { w, h } = extent(texts[j]);
      const [left, top] = [origin[0] + sx * r - w / 2, origin[1] + sy * r - h / 2];
      write(texts[j], `${name}:text:${j}`, left, top, "primary", 1);
    });
    const writing = between(time, RINGED, 1);
    const kept = before + Math.ceil(writing * (records.length - before) - 1e-9);
    const paced = records.map(({ id, record }, n) =>
      n < kept ? { id, record } : { id, record: { ...record, opacity: 0 } },
    );
    return { records: paced, positions: { marks: textMarks(name, inked) }, labels: [], dials: {} };
  },
};

const PANS = ["left", "right"];
const PILE = 4;
const PAN_BOXES = 12;
const TILT = Math.PI / 12;
const SWAY = 6;
const SPACE = 0.12;
const LIP = 0.25;
const RIM = 0.35;
const POST = 0.5;
const REACH = 1;
const STAND = 1.6;
const FOOT = 0.9;
const PLATE = 1.5;
const PIVOT = 0.12;
const LIFT = 0.8;
const BOXED = 0.18;
const STOOD = 0.3;
const BEAMED = 0.45;
const PANNED = 0.6;
const STAND_SHADE = 0.3;
const WHOLE = 1e-6;
const MEASURED = 2.5;

function listed(value, kinds) {
  return kinds === 1 ? [value] : value;
}

// Each pan's counts, weights, boxes and total weight, or null when a count or a weight is not a
// number from 0 or a pan holds more boxes than it may. A box part way off its pan still counts.
export function loads(object, read) {
  const pans = PANS.map((pan) => {
    const kinds = object.settings[pan].items.length;
    const counts = listed(read(object.settings[`${pan}_counts`].tree), kinds);
    const weights = listed(read(object.settings[`${pan}_weights`].tree), kinds);
    const numbers = (each) =>
      Array.isArray(each) &&
      each.length === kinds &&
      each.every((value) => typeof value === "number" && Number.isFinite(value) && value >= 0);
    if (!numbers(counts) || !numbers(weights)) return null;
    const boxes = counts.reduce((sum, count) => sum + Math.ceil(count - WHOLE), 0);
    const weight = counts.reduce((sum, count, i) => sum + count * weights[i], 0);
    return { counts, weights, boxes, weight };
  });
  return pans.some((pan) => pan === null || pan.boxes > PAN_BOXES) ? null : pans;
}

// The beam tips toward the heavier pan, further the larger the heavier one's share, up to TILT;
// a positive turn puts the left pan down.
export function tipped([left, right]) {
  const total = left.weight + right.weight;
  return total > 0 ? TILT * Math.tanh((SWAY * (left.weight - right.weight)) / total) : 0;
}

function weighing(object, ctx, env) {
  return loads(object, (tree) => ctx.evaluate(tree, env, new ctx.Budget(ctx.theme.caps.work)));
}

// The most boxes each kind holds at the free dials' start values and at each one's ends, and now,
// so the piles keep their places while a dial turns.
function most(object, ctx) {
  const free = Object.entries(ctx.dials ?? {}).filter(
    ([name]) => !name.includes(".") && !Object.hasOwn(ctx.traces ?? {}, name),
  );
  const start = Object.fromEntries(free.map(([name, dial]) => [name, dial.value]));
  const envs = [
    { ...start, ...(ctx.env ?? {}) },
    ...free.flatMap(([name, dial]) => [
      { ...start, [name]: dial.low },
      { ...start, [name]: dial.high },
    ]),
  ];
  const tops = PANS.map((pan) => object.settings[pan].items.map(() => 0));
  for (const env of envs) {
    const pans = weighing(object, ctx, env);
    if (pans === null) continue;
    pans.forEach(({ counts }, p) => {
      counts.forEach((count, i) => {
        tops[p][i] = Math.max(tops[p][i], Math.ceil(count - WHOLE));
      });
    });
  }
  return tops;
}

function boxText(item) {
  const [what] = item.items;
  return what.kind === "number" ? String(what.value) : drawnName(what.name);
}

// Lengths are in box heights u, measured from the pivot with y down. Each kind of box keeps
// columns for the most it holds, filled bottom up, so a box lifted off the top of its pile moves
// no other.
function rigged(object, ctx, tops, u) {
  const { theme } = ctx;
  const size = theme.text.body * ctx.zoom;
  const em = size / EM;
  const pad = theme.spacing[0];
  const g = SPACE * u;
  const pans = PANS.map((pan, p) => {
    const piles = object.settings[pan].items.map((item, i) => {
      const result = ctx.glyphs.get({ label: boxText(item) });
      const w = Math.max(u, result.width * em + 2 * pad);
      const columns = Math.ceil(tops[p][i] / PILE);
      return { result, w, columns, reach: columns * w + Math.max(0, columns - 1) * g };
    });
    const used = piles.filter(({ columns }) => columns > 0);
    const inner = used.reduce((sum, { reach }) => sum + reach, 0) + 2 * g * (used.length - 1);
    return { piles, inner: Math.max(0, inner) };
  });
  const width = Math.max(u, ...pans.map(({ inner }) => inner)) + 2 * RIM * u;
  const rows = Math.min(PILE, Math.max(1, ...tops.flat()));
  const arm = width / 2 + REACH * u;
  const rise = arm * Math.sin(TILT) + POST * u + rows * (u + g) + theme.widths.regular;
  const fall = Math.max(STAND * u, arm * Math.sin(TILT)) + theme.widths.regular;
  const half = arm + width / 2 + theme.widths.regular;
  const extent = { x: -half, y: -rise, w: 2 * half, h: rise + fall };
  return { pans, width, arm, g, size, em, extent };
}

// dressed() scales each stroke's progress and each fill's opacity by the drawn dial, so each share
// here is divided by it. As the venn is, the block is paced by the draw's time rather than the
// eased dial: the stand, then the beam, then the pans, then the boxes one by one, left pan first,
// each box's number or name written once its outline closes.
const balance = {
  attach: null,
  paced: true,
  measure(object, ctx) {
    const tops = most(object, { ...ctx, env: {} });
    const { extent } = rigged(object, { ...ctx, zoom: 1 }, tops, MEASURED * ctx.theme.text.body);
    return { w: 0, h: 0, texts: [ctx.theme.text.body], aspect: extent.w / extent.h };
  },
  draw(object, ctx) {
    const { box, theme } = ctx;
    const name = object.name;
    const now = weighing(object, ctx, ctx.env);
    if (now === null) return failed(object);
    const tops = most(object, ctx);
    const labels = PANS.flatMap((pan) => object.settings[pan].items.map(boxText));
    if (labels.some((label) => Object.hasOwn(ctx.glyphs.get({ label }), "error"))) {
      return failed(object);
    }
    let [low, high] = [0, box.h];
    for (let n = 0; n < FIT; n += 1) {
      const mid = (low + high) / 2;
      const { extent } = rigged(object, ctx, tops, mid);
      if (extent.w <= box.w && extent.h <= box.h) low = mid;
      else high = mid;
    }
    const u = low;
    const rig = rigged(object, ctx, tops, u);
    const pad = theme.spacing[0];
    const tall = Math.max(
      ...rig.pans.flatMap(({ piles }) => piles.map(({ result }) => result.height + result.depth)),
    );
    if (!(u >= tall * rig.em + 2 * pad)) return failed(object);
    const { extent, arm, width, g, size, em } = rig;
    const origin = [
      box.x + (box.w - extent.w) / 2 - extent.x,
      box.y + (box.h - extent.h) / 2 - extent.y,
    ];
    const at = ([x, y]) => [origin[0] + x, origin[1] + y];
    const drawn = ctx.values[`${name}.drawn`] ?? 1;
    const time = drawn >= 1 ? 1 : elapsed(theme, drawn);
    const share = (from, to) => (drawn > 0 ? between(time, from, to) / drawn : 0);
    const records = [];
    const stand = [
      [-FOOT * u, STAND * u],
      [0, 0],
      [FOOT * u, STAND * u],
    ].map(at);
    const stood = share(LEAD, STOOD);
    records.push(
      { id: `${name}:stand:shade`, record: fill(stand, "muted", STAND_SHADE * stood) },
      { id: `${name}:stand`, record: { ...stroke(stand, "regular", "primary"), progress: stood } },
    );
    const plate = [at([-PLATE * u, STAND * u]), at([PLATE * u, STAND * u])];
    records.push({
      id: `${name}:plate`,
      record: { ...stroke(plate, "regular", "primary"), progress: stood },
    });
    const turn = tipped(now);
    const ends = [
      [-arm * Math.cos(turn), arm * Math.sin(turn)],
      [arm * Math.cos(turn), -arm * Math.sin(turn)],
    ];
    const beamed = share(STOOD, BEAMED);
    const bar = { ...stroke(ends.map(at), "bold", "primary"), progress: beamed };
    records.push(
      { id: `${name}:beam`, record: bar },
      { id: `${name}:pivot`, record: fill(circle(at([0, 0]), PIVOT * u), "primary", beamed) },
    );
    const panned = share(BEAMED, PANNED);
    const floors = ends.map(([x, y]) => [x, y - POST * u]);
    floors.forEach(([x, y], p) => {
      const post = [at(ends[p]), at([x, y])];
      const dish = [
        [x - width / 2, y - LIP * u],
        [x - width / 2 + LIP * u, y],
        [x + width / 2 - LIP * u, y],
        [x + width / 2, y - LIP * u],
      ].map(at);
      const shaft = { ...stroke(post, "regular", "primary"), progress: panned };
      const tray = { ...stroke(dish, "regular", "primary"), progress: panned };
      records.push(
        { id: `${name}:post:${p}`, record: shaft },
        { id: `${name}:pan:${p}`, record: tray },
      );
    });
    const placed = [];
    rig.pans.forEach(({ piles, inner }, p) => {
      const [fx, fy] = floors[p];
      let left = fx - inner / 2;
      piles.forEach((pile, i) => {
        const count = now[p].counts[i];
        const whole = Math.floor(count + WHOLE);
        const part = count - whole > WHOLE ? count - whole : 0;
        const [what] = object.settings[PANS[p]].items[i].items;
        const role = what.kind === "number" ? "primary" : "accent";
        for (let j = 0; j < whole + (part > 0 ? 1 : 0); j += 1) {
          const shown = j < whole ? 1 : part;
          const x = left + Math.floor(j / PILE) * (pile.w + g);
          const lifted = (1 - shown) * LIFT * u;
          const bottom = fy - theme.widths.regular - (j % PILE) * (u + g) - lifted;
          placed.push({ p, i, j, x, y: bottom - u, w: pile.w, shown, role, result: pile.result });
        }
        if (pile.columns > 0) left += pile.reach + 2 * g;
      });
    });
    const span = (1 - PANNED) / Math.max(1, placed.length);
    const inked = [];
    placed.forEach(({ p, i, j, x, y, w, shown, role, result }, n) => {
      const corners = [
        [x, y],
        [x + w, y],
        [x + w, y + u],
        [x, y + u],
      ].map(at);
      const set = between(time, PANNED + n * span, PANNED + (n + 1) * span);
      const id = `${name}:box:${p}:${i}:${j}`;
      const outline = { ...stroke(corners, "regular", role), closed: true, opacity: shown };
      const filled = set >= 1 && drawn > 0 ? (BOXED * shown) / drawn : 0;
      records.push(
        { id: `${id}:fill`, record: fill(corners, role, filled) },
        { id: `${id}:edge`, record: { ...outline, progress: drawn > 0 ? set / drawn : 0 } },
      );
      const tw = result.width * em;
      const th = (result.height + result.depth) * em;
      const [cx, cy] = at([x + w / 2, y + u / 2]);
      const [tx, ty] = [cx - tw / 2, cy - th / 2];
      inked.push(inkBox(result, { x: tx, y: ty, size }));
      lettering(result, `${id}:text`, tx, ty, size, "primary").forEach(({ id: glyph, record }) => {
        records.push({ id: glyph, record: { ...record, opacity: set >= 1 ? shown : 0 } });
      });
    });
    return { records, positions: { marks: textMarks(name, inked) }, labels: [], dials: {} };
  },
};

const TAPE_HUES = ["accent", "warning", "primary", "muted"];
const TAPE_FILL = 0.35;
const SWEPT = 0.7;
const BRACED = 0.9;

// Parts given bare are one bar with no name; stacked bars are pairs of a name and their parts.
// Consecutive parts that share a name are one run, its name written once across it.
function tape(object, ctx, size) {
  const { theme } = ctx;
  const em = size / EM;
  const [gap, depth, apart] = theme.spacing;
  const get = (text) => ctx.glyphs.get({ label: text });
  const items = object.settings.items.items;
  const stacked = items[0].items[1].kind === "list";
  const given = stacked
    ? items.map(({ items: [bar, parts] }) => ({ bar: bar.name, parts: parts.items }))
    : [{ bar: null, parts: items }];
  const rows = given.map(({ bar, parts }) => {
    const runs = [];
    const cells = parts.map(({ items: [part, value, over] }, i) => {
      const last = runs.at(-1);
      if (last !== undefined && last.part === part.name) last.to = i + 1;
      else runs.push({ part: part.name, from: i, to: i + 1, title: get(drawnName(part.name)) });
      return {
        part: part.name,
        value: value.value,
        written: over === undefined ? get(String(value.value)) : null,
        over: over === undefined ? null : get(over.text),
      };
    });
    const total = cells.reduce((sum, { value }) => sum + value, 0);
    return { title: bar === null ? null : get(drawnName(bar)), runs, cells, total };
  });
  const whole = object.settings.of === undefined ? null : get(object.settings.of.text);
  const results = [
    whole,
    ...rows.flatMap(({ title, runs, cells }) => [
      title,
      ...runs.map((run) => run.title),
      ...cells.flatMap((cell) => [cell.written, cell.over]),
    ]),
  ].filter((result) => result !== null);
  if (results.some((result) => Object.hasOwn(result, "error"))) return null;
  const line = Math.max(...results.map((result) => (result.height + result.depth) * em));
  const deep = 2 * line + 3 * gap;
  const braced = 2 * gap + depth + line;
  let y = 0;
  rows.forEach((row, r) => {
    if (r > 0) y += apart;
    if (row.cells.some((cell) => cell.over !== null)) y += braced;
    row.top = y;
    y += deep;
  });
  const under = whole !== null && rows.length === 1;
  const titles = rows.filter((row) => row.title !== null).map((row) => row.title.width * em);
  return {
    rows,
    whole,
    line,
    deep,
    em,
    h: y + (under ? braced : 0),
    gutter: titles.length === 0 ? 0 : Math.max(...titles) + apart,
    beside: whole !== null && !under ? 2 * gap + depth + whole.width * em : 0,
  };
}

// The bars are swept in from the shared left edge over the draw's time, as venn paces its circles
// rather than by the eased drawn dial: an edge, a shade or a divider shows as the sweep reaches
// it, a name or value once the sweep passes its middle. The braces then stroke in and their texts
// are written last. dressed() scales each stroke's progress and each fill's opacity by the drawn
// dial, so each share here is divided by it.
const part_bar = {
  attach: null,
  paced: true,
  measure(object, ctx) {
    const small = ctx.theme.text.small;
    const laid = tape(object, ctx, small);
    return { w: 0, h: 0, texts: [small], tall: laid === null ? 0 : laid.h };
  },
  draw(object, ctx) {
    const { box, theme } = ctx;
    const name = object.name;
    const size = theme.text.small * ctx.zoom;
    const laid = tape(object, ctx, size);
    if (laid === null) return failed(object);
    const { rows, whole, line, deep, em, gutter, beside } = laid;
    const [gap, depth, apart] = theme.spacing;
    const longest = Math.max(...rows.map(({ total }) => total));
    const left = box.x + gutter;
    const scale = (box.w - gutter - beside) / longest;
    if (!(scale > 0)) return failed(object);
    const top = box.y + (box.h - laid.h) / 2;
    const drawn = ctx.values[`${name}.drawn`] ?? 1;
    const time = drawn >= 1 ? 1 : elapsed(theme, drawn);
    const sweep = left + longest * scale * between(time, LEAD, SWEPT);
    const begun = time > LEAD ? 1 : 0;
    const braces = between(time, SWEPT, BRACED);
    const ended = time >= BRACED ? 1 : 0;
    const per = (share) => (drawn > 0 ? share / drawn : 0);
    const reached = (x) => (begun === 1 && sweep >= x - 1e-9 ? 1 : 0);
    const hues = [...new Set(rows.flatMap(({ cells }) => cells.map(({ part }) => part)))];
    const hue = (part) => TAPE_HUES[hues.indexOf(part) % TAPE_HUES.length];
    const fills = [];
    const lines = [];
    const glyphs = [];
    const inked = [];
    const tall = (result) => (result.height + result.depth) * em;
    const write = (result, prefix, x, y, shown) => {
      inked.push(inkBox(result, { x, y, size }));
      lettering(result, prefix, x, y, size, "primary").forEach(({ id, record }) => {
        glyphs.push({ id, record: { ...record, opacity: record.opacity * shown } });
      });
    };
    const centred = (result, x, y) => [x - (result.width * em) / 2, y + (line - tall(result)) / 2];
    rows.forEach((row, r) => {
      const y0 = top + row.top;
      const y1 = y0 + deep;
      const named = y0 + gap;
      const valued = y0 + 2 * gap + line;
      const edges = [left];
      row.cells.forEach(({ value }) => edges.push(edges.at(-1) + value * scale));
      const right = edges.at(-1);
      row.cells.forEach((cell, c) => {
        const [from, to] = [edges[c], edges[c + 1]];
        const reach = Math.min(to, Math.max(from, sweep));
        const corners = [
          [from, y0],
          [reach > from ? reach : to, y0],
          [reach > from ? reach : to, y1],
          [from, y1],
        ];
        const shade = reach > from && begun === 1 ? per(TAPE_FILL) : 0;
        fills.push({
          id: `${name}:fill:${r}:${c}`,
          record: { kind: "fill", points: corners, role: hue(cell.part), opacity: shade },
        });
        if (cell.written !== null) {
          const [x, y] = centred(cell.written, (from + to) / 2, valued);
          write(cell.written, `${name}:value:${r}:${c}`, x, y, reached((from + to) / 2));
        }
      });
      const along = begun * between(sweep, left, right);
      for (const [edge, y] of [
        ["top", y0],
        ["bottom", y1],
      ]) {
        const record = stroke(
          [
            [left, y],
            [right, y],
          ],
          "regular",
          "primary",
        );
        lines.push({ id: `${name}:${edge}:${r}`, record: { ...record, progress: per(along) } });
      }
      for (const [end, x] of [
        ["start", left],
        ["end", right],
      ]) {
        const record = stroke(
          [
            [x, y0],
            [x, y1],
          ],
          "regular",
          "primary",
        );
        lines.push({ id: `${name}:${end}:${r}`, record: { ...record, progress: per(reached(x)) } });
      }
      const starts = new Set(row.runs.map((each) => each.from));
      for (let c = 1; c < row.cells.length; c += 1) {
        const x = edges[c];
        const from = starts.has(c) ? y0 : valued - gap / 2;
        const record = stroke(
          [
            [x, from],
            [x, y1],
          ],
          "regular",
          "primary",
        );
        const progress = per(reached(x));
        lines.push({ id: `${name}:divide:${r}:${c}`, record: { ...record, progress } });
      }
      row.runs.forEach((each, k) => {
        const middle = (edges[each.from] + edges[each.to]) / 2;
        const [x, y] = centred(each.title, middle, named);
        write(each.title, `${name}:name:${r}:${k}`, x, y, reached(middle));
      });
      if (row.title !== null) {
        const x = left - apart - row.title.width * em;
        write(row.title, `${name}:bar:${r}`, x, y0 + (deep - tall(row.title)) / 2, begun);
      }
      row.cells.forEach((cell, c) => {
        if (cell.over === null) return;
        const [from, to] = [edges[c] + gap / 2, edges[c + 1] - gap / 2];
        const points = curly([from, y0 - gap], [to, y0 - gap], [0, -1], depth);
        const record = stroke(points, "regular", "primary");
        lines.push({ id: `${name}:over:${r}:${c}`, record: { ...record, progress: per(braces) } });
        const w = cell.over.width * em;
        const x = Math.min(Math.max((from + to) / 2 - w / 2, left), right - w);
        const y = y0 - 2 * gap - depth - line + (line - tall(cell.over)) / 2;
        write(cell.over, `${name}:ask:${r}:${c}`, x, y, ended);
      });
    });
    if (whole !== null) {
      const first = top + rows[0].top;
      const last = top + rows.at(-1).top + deep;
      const spans = rows.length === 1;
      const end = left + rows[0].total * scale;
      const [start, finish, out] = spans
        ? [[left, last + gap], [end, last + gap], [0, 1]]
        : [[left + longest * scale + gap, first], [left + longest * scale + gap, last], [1, 0]];
      const record = stroke(curly(start, finish, out, depth), "regular", "primary");
      lines.push({ id: `${name}:whole`, record: { ...record, progress: per(braces) } });
      const [x, y] = spans
        ? centred(whole, (left + end) / 2, last + 2 * gap + depth)
        : [start[0] + depth + gap, (first + last) / 2 - tall(whole) / 2];
      write(whole, `${name}:of`, x, y, ended);
    }
    return {
      records: [...fills, ...lines, ...glyphs],
      positions: { marks: textMarks(name, inked) },
      labels: [],
      dials: {},
    };
  },
};

// Hex lattice sites in nucleon pitches, nearest the middle first and, at one distance, clockwise
// from straight up, so a nucleus always packs the same way.
const SITES = (() => {
  const sites = [];
  for (let j = -LATTICE; j <= LATTICE; j += 1) {
    for (let i = -LATTICE; i <= LATTICE; i += 1) {
      const [x, y] = [i + j / 2, (j * Math.sqrt(3)) / 2];
      const d = Math.hypot(x, y);
      if (d > LATTICE / 2) continue;
      const turn = (Math.atan2(x, -y) + 2 * Math.PI) % (2 * Math.PI);
      sites.push({ x, y, d: Math.round(d * 1e6) / 1e6, turn: Math.round(turn * 1e6) / 1e6 });
    }
  }
  return sites.sort((a, b) => a.d - b.d || a.turn - b.turn);
})();

// The first n sites whose balls of radius b keep clear of a hole of radius hole round the middle.
function packed(n, b, hole) {
  const pitch = PITCH * b;
  const kept = SITES.filter(({ d }) => hole <= 0 || d * pitch - b >= hole).slice(0, n);
  const reach = kept.length < n ? Infinity : Math.max(0, ...kept.map(({ d }) => d)) * pitch + b;
  return { sites: kept.map(({ x, y }) => [x * pitch, y * pitch]), reach };
}

// The largest ball radius, at most the cap, whose packing reaches no further than room.
function nucleus(n, room, cap, hole) {
  if (packed(n, cap, hole).reach <= room) return { b: cap, ...packed(n, cap, hole) };
  let [low, high] = [0, cap];
  for (let k = 0; k < BISECT; k += 1) {
    const middle = (low + high) / 2;
    if (packed(n, middle, hole).reach <= room) low = middle;
    else high = middle;
  }
  return { b: low, ...packed(n, low, hole) };
}

// Protons go to the sites whose share of the protons ticks over, so the two kinds mix evenly from
// the middle out whatever their counts.
function proton(i, protons, n) {
  return Math.floor(((i + 1) * protons) / n) > Math.floor((i * protons) / n);
}

function plural(count, word) {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}

// The rings are spaced evenly from the nucleus to the outermost, which is the same size whatever
// the counts. dressed() scales each stroke's progress and each fill's opacity by the drawn dial, so
// a ball or electron already in divides by it: the nucleus packs ball by ball, the rings stroke in,
// then the electrons come in shell by shell from the inside.
const atom = {
  attach: null,
  measure: (object, ctx) => ({
    w: 0,
    h: 0,
    texts: [ctx.theme.text.small, ctx.theme.text.body],
    aspect: 1 / (1 + KEY_SHARE),
  }),
  draw(object, ctx) {
    const { box, theme } = ctx;
    const { name, settings } = object;
    const protons = settings.protons.value;
    const neutrons = settings.neutrons.value;
    const shells = settings.shells.items.map(({ value }) => value);
    const electrons = shells.reduce((sum, each) => sum + each, 0);
    const texts = [
      plural(protons, "proton"),
      plural(neutrons, "neutron"),
      plural(electrons, "electron"),
    ];
    const symbol = settings.value?.text ?? null;
    const results = texts.map((text) => ctx.glyphs.get({ label: text }));
    const written = symbol === null ? null : ctx.glyphs.get({ label: symbol });
    if ([...results, written ?? {}].some((result) => Object.hasOwn(result, "error"))) {
      return failed(object);
    }
    const size = theme.text.small * ctx.zoom;
    const em = size / EM;
    const gap = theme.spacing[0] * ctx.zoom;
    const space = theme.spacing[1] * ctx.zoom;
    const tall = Math.max(...results.map((result) => (result.height + result.depth) * em));
    const lines = [[]];
    let reach = 0;
    results.forEach((result, n) => {
      const wide = result.width * em;
      if (lines.at(-1).length > 0 && reach + space + wide > box.w) {
        lines.push([]);
        reach = 0;
      }
      reach += (lines.at(-1).length > 0 ? space : 0) + wide;
      lines.at(-1).push(n);
    });
    const key = lines.length * tall + (lines.length - 1) * gap;
    const across = Math.min(box.w, box.h - key - gap);
    const e = ELECTRON * (across / 2);
    const outer = across / 2 - e - theme.widths.thin / 2;
    if (!(outer > 0)) return failed(object);
    const top = box.y + (box.h - across - gap - key) / 2;
    const [cx, cy] = [box.x + box.w / 2, top + across / 2];
    // A symbol too big for a small atom's nucleus is written smaller, so its hole always fits.
    const body = theme.text.body * ctx.zoom;
    const span =
      written === null ? 0 : Math.hypot(written.width, written.height + written.depth) / EM / 2;
    const sized =
      written === null ? body : Math.min(body, ((CORE_MOST * outer) / HOLE_ROOM - gap) / span);
    const inked =
      written === null
        ? null
        : inkBox(written, {
            x: cx - (written.width * sized) / EM / 2,
            y: cy - ((written.height + written.depth) * sized) / EM / 2,
            size: sized,
          });
    const hole = inked === null ? 0 : Math.hypot(inked.w / 2, inked.h / 2) + gap;
    const room = Math.min(Math.max(NUCLEUS * outer, HOLE_ROOM * hole), CORE_MOST * outer);
    const { b, sites, reach: core } = nucleus(protons + neutrons, room, BALL * outer, hole);
    if (!(b > 0) || core >= outer) return failed(object);
    const drawn = ctx.values[`${name}.drawn`] ?? 1;
    const whole = drawn > 0 ? 1 / drawn : 0;
    const balls = Math.floor(between(drawn, 0, PACKED) * sites.length + 1e-9);
    const ringed = drawn > 0 ? between(drawn, PACKED, SHELLED) / drawn : 0;
    const placed = Math.floor(between(drawn, SHELLED, 1) * electrons + 1e-9);
    const records = [];
    const radii = shells.map((_, k) => core + ((outer - core) * (k + 1)) / shells.length);
    radii.forEach((r, k) => {
      const ring = arc([cx, cy], r, -Math.PI / 2, (3 * Math.PI) / 2, ROUND * 6 + 1);
      records.push({
        id: `${name}:shell:${k}`,
        record: { ...stroke(ring, "thin", "primary"), progress: ringed },
      });
    });
    sites.slice(0, balls).forEach(([x, y], i) => {
      const role = proton(i, protons, sites.length) ? PARTICLES[0] : PARTICLES[1];
      const disc = circle([cx + x, cy + y], b);
      records.push(
        { id: `${name}:nucleon:${i}:0`, record: fill(disc, role, whole) },
        {
          id: `${name}:nucleon:${i}:1`,
          record: { ...outline(disc, "thin", role), progress: whole },
        },
      );
    });
    let first = 0;
    shells.forEach((count, k) => {
      for (let j = 0; j < count && first + j < placed; j += 1) {
        const turn = -Math.PI / 2 + k * STAGGER + (2 * Math.PI * j) / count;
        const at = [cx + radii[k] * Math.cos(turn), cy + radii[k] * Math.sin(turn)];
        const disc = circle(at, e);
        records.push(
          { id: `${name}:electron:${k}:${j}:0`, record: fill(disc, PARTICLES[2], whole) },
          {
            id: `${name}:electron:${k}:${j}:1`,
            record: { ...outline(disc, "thin", PARTICLES[2]), progress: whole },
          },
        );
      }
      first += count;
    });
    const boxes = [];
    if (inked !== null) {
      records.push(...lettering(written, `${name}:symbol`, inked.x, inked.y, sized, "primary"));
      boxes.push(inked);
    }
    let y = top + across + gap;
    for (const line of lines) {
      const wide = line.reduce((sum, n) => sum + results[n].width * em, 0);
      let x = cx - (wide + (line.length - 1) * space) / 2;
      for (const n of line) {
        records.push(...lettering(results[n], `${name}:key:${n}`, x, y, size, PARTICLES[n]));
        boxes.push(inkBox(results[n], { x, y, size }));
        x += results[n].width * em + space;
      }
      y += tall + gap;
    }
    return { records, positions: { marks: textMarks(name, boxes) }, labels: [], dials: {} };
  },
};

export const DATA = {
  atom,
  balance,
  bars,
  funnel,
  gauge,
  histogram,
  part_bar,
  pictogram,
  pie,
  scatter,
  venn,
};
