import { drawnName } from "./glyphs.mjs";
import { rendered } from "./labels.mjs";
import { flowEnds } from "./layout.mjs";
import { inkBox, lettering, moment, rounded, textMarks } from "./structures.mjs";

const DIGITS = 3;
const EM = 1000;
const LEVEL = 0.35;
const RESTING = 0.15;
const VISITED = 0.35;
const ARC_STEPS = 24;
const HALVINGS = 30;

function empty(extra = {}) {
  return { records: [], positions: {}, labels: [], dials: {}, ...extra };
}

function failed(object) {
  return { error: `${object.name} could not be evaluated` };
}

function stroke(points, closed) {
  const style = { width: "regular", role: "primary", opacity: 1, progress: 1 };
  return { kind: "stroke", points, ...style, closed };
}

function rateOf(object, values) {
  const { rate } = object.settings;
  const value = rate.kind === "ref" ? values[rate.name] : rate.value;
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function written(rate) {
  return String(Number(rate.toPrecision(DIGITS)));
}

// A box writes its own caption beside its frame, so the label solver places none for it.
export function caption(object, values) {
  if (object.kind === "box") return undefined;
  if (object.kind !== "flow" || Object.hasOwn(object.settings, "label")) {
    return object.settings.label;
  }
  const rate = rateOf(object, values);
  return rate === null ? undefined : { text: written(rate) };
}

// A rate on a dial is measured at its range's ends, never at its value, so turning the dial moves
// nothing; a caption in between that runs wider overhangs the arrow's free end, not the container.
// A live caption is measured at the same ends.
function captions(object, dials, values) {
  const { label, rate } = object.settings;
  if (label !== undefined && label.kind !== "live_text") return [label.text];
  const at = (end) => {
    if (label === undefined) return written(end);
    const turned = rate.kind === "ref" ? { ...values, [rate.name]: end } : values;
    return rendered(label, { [`${object.name}.rate`]: end }, turned);
  };
  if (rate.kind !== "ref") return [at(rate.value)];
  const dial = dials[rate.name];
  return dial === undefined ? [] : [at(dial.low), at(dial.high)];
}

export function flowRoom(theme) {
  return theme.spacing[1] + Math.max(...Object.values(theme.widths)) / 2;
}

export function flowHang(object) {
  if (object.kind !== "flow") return null;
  const into = Object.hasOwn(object.settings, "into");
  if (into === Object.hasOwn(object.settings, "from")) return null;
  return into ? "right" : "left";
}

const containers = {
  attach: null,
  measure: (object, ctx) => ({ w: 6 * ctx.theme.text.body, h: 8 * ctx.theme.text.body, texts: [] }),
  draw(object, ctx) {
    const capacity = object.settings.capacity.value;
    const budget = new ctx.Budget(ctx.theme.caps.work);
    const level = ctx.evaluate(object.settings.level.tree, ctx.env, budget);
    if (typeof level !== "number" || !Number.isFinite(level) || !(capacity > 0)) {
      return failed(object);
    }
    if (level < 0 || level > capacity) {
      return { error: `${object.name} level ${level} is outside 0..${capacity}` };
    }
    const { x, y, w, h } = ctx.box;
    const top = y + h - (h * level) / capacity;
    const corners = (high) => [
      [x, high],
      [x + w, high],
      [x + w, y + h],
      [x, y + h],
    ];
    const records = [
      {
        id: `${object.name}:level`,
        record: { kind: "fill", points: corners(top), role: "accent", opacity: LEVEL },
      },
      { id: `${object.name}:outline`, record: stroke(corners(y), true) },
    ];
    return empty({ records, dials: { [`${object.name}.level`]: level } });
  },
};

// The arrow carries its label with the label's room on the container side and spacing[0] past
// its far end, so a region squeezed by the camera loses the free end's room, never the container's.
const flow = {
  attach: null,
  measure(object, ctx) {
    const { theme } = ctx;
    const widths = captions(object, ctx.dials, ctx.values)
      .map((text) => ctx.glyphs.get({ label: text }))
      .filter((typeset) => !Object.hasOwn(typeset, "error"))
      .map((typeset) => (typeset.width * theme.text.body) / EM);
    const w = Math.max(0, ...widths) + flowRoom(theme) + theme.spacing[0];
    return { w: Math.max(theme.spacing[4], w), h: 0, texts: [] };
  },
  draw(object, ctx) {
    const rate = rateOf(object, ctx.values);
    if (rate === null) return failed(object);
    const dials = { [`${object.name}.rate`]: rate };
    if (ctx.box === null) return empty({ dials });
    const ends = (key) =>
      Object.hasOwn(object.settings, key) ? ctx.boxes.get(object.settings[key].name) : undefined;
    const [start, tip] = flowEnds(ends("from"), ends("into"), ctx.box.w);
    const length = Math.hypot(tip[0] - start[0], tip[1] - start[1]);
    if (length === 0) return failed(object);
    const [ux, uy] = [(tip[0] - start[0]) / length, (tip[1] - start[1]) / length];
    const head = Math.min(ctx.theme.spacing[1], length / 2);
    const base = [tip[0] - ux * head, tip[1] - uy * head];
    const [nx, ny] = [(-uy * head) / 2, (ux * head) / 2];
    const records = [
      { id: `${object.name}:shaft`, record: stroke([start, base], false) },
      {
        id: `${object.name}:head`,
        record: {
          kind: "fill",
          points: [tip, [base[0] + nx, base[1] + ny], [base[0] - nx, base[1] - ny]],
          role: "primary",
          opacity: 1,
        },
      },
    ];
    return empty({ records, dials });
  },
};

function laidPipeline(object, ctx) {
  const { theme } = ctx;
  const size = theme.text.body;
  const names = object.settings.nodes.items.map((item) => item.name);
  const texts = names.map((name) => ctx.glyphs.get({ label: drawnName(name) }));
  if (texts.some((result) => Object.hasOwn(result, "error"))) return null;
  const widest = (key) => Math.max(...texts.map((result) => result[key]));
  const around = 2 * theme.spacing[1] + Math.max(...Object.values(theme.widths));
  const h = ((widest("height") + widest("depth")) * size) / EM + around;
  const gap = theme.spacing[3];
  let x = 0;
  const stages = names.map((name, n) => {
    const w = Math.max((texts[n].width * size) / EM + around, h);
    const stage = { name, x, w, text: texts[n] };
    x += w + gap;
    return stage;
  });
  return { w: x - gap, h, drop: ((widest("height") - widest("depth")) * size) / EM / 2, stages };
}

function arrow(id, start, tip, head, share) {
  const base = [tip[0] - head, tip[1]];
  const wing = [
    [base[0], base[1] - head / 2],
    [base[0], base[1] + head / 2],
  ];
  return [
    {
      id: `${id}:shaft`,
      record: { ...stroke([start, base], false), role: "muted", progress: share },
    },
    {
      id: `${id}:head`,
      record: { kind: "fill", points: [tip, ...wing], role: "muted", opacity: share },
    },
  ];
}

const pipeline = {
  attach: null,
  measure(object, ctx) {
    const laid = laidPipeline(object, ctx);
    const texts = [ctx.theme.text.body];
    if (laid === null) return { w: 0, h: 0, texts };
    return { w: laid.w, h: laid.h, texts };
  },
  draw(object, ctx) {
    const laid = laidPipeline(object, ctx);
    if (laid === null) return failed(object);
    const { box, theme } = ctx;
    const name = object.name;
    const scale = Math.min(box.w / laid.w, box.h / laid.h);
    const left = box.x + (box.w - laid.w * scale) / 2;
    const top = box.y + (box.h - laid.h * scale) / 2;
    const h = laid.h * scale;
    const size = theme.text.body * scale;
    // dressed() scales each stroke's progress and each fill's opacity by the drawn dial, so each
    // box's and arrow's share of the first-to-last reveal is divided by it here.
    const drawn = ctx.values[`${name}.drawn`] ?? 1;
    const pieces = 2 * laid.stages.length - 1;
    const share = (n) => (drawn > 0 ? Math.min(Math.max(drawn * pieces - n, 0), 1) / drawn : 0);
    const { now, next, fraction } = moment(`${name}.visited`, ctx);
    const visited = new Set(now);
    const records = [];
    const glyphs = [];
    const texts = [];
    const points = {};
    const parts = [];
    laid.stages.forEach((stage, n) => {
      const at = { x: left + stage.x * scale, y: top, w: stage.w * scale, h };
      const corner = Math.min(theme.spacing[0] * scale, at.w / 2, at.h / 2);
      const outline = rounded(at.x, at.y, at.w, at.h, corner);
      const own = share(2 * n);
      const lit = visited.has(stage.name) ? 1 : next.includes(stage.name) ? fraction : 0;
      records.push(
        {
          id: `${name}:fill:${stage.name}`,
          record: { kind: "fill", points: outline, role: "muted", opacity: RESTING * own },
        },
        {
          id: `${name}:visit:${stage.name}`,
          record: { kind: "fill", points: outline, role: "accent", opacity: VISITED * lit * own },
        },
        {
          id: `${name}:stage:${stage.name}`,
          record: { ...stroke(outline, true), progress: own },
        },
      );
      if (n > 0) {
        const before = laid.stages[n - 1];
        const start = [left + (before.x + before.w) * scale, top + h / 2];
        const tip = [at.x, top + h / 2];
        const head = Math.min(theme.spacing[1] * scale, (tip[0] - start[0]) / 2);
        records.push(...arrow(`${name}:arrow:${n}`, start, tip, head, share(2 * n - 1)));
      }
      const { width, height } = stage.text;
      const placed = {
        x: at.x + (at.w - (width * size) / EM) / 2,
        y: at.y + h / 2 + laid.drop * scale - (height * size) / EM,
        size,
        opacity: 1,
      };
      glyphs.push(...lettering(stage.text, `${name}:text`, glyphs.length, placed));
      texts.push(inkBox(stage.text, placed));
      points[`${name}.${stage.name}`] = [at.x + at.w / 2, at.y + h / 2];
      parts.push({ name: `${name}.${stage.name}`, kind: "node", box: at });
    });
    const marks = textMarks(name, texts);
    return empty({ records: [...records, ...glyphs], positions: { points, marks }, parts });
  },
};

function within([px, py], box, margin) {
  const across = px > box.x - margin && px < box.x + box.w + margin;
  return across && py > box.y - margin && py < box.y + box.h + margin;
}

function apart(a, b, gap) {
  const across = a.x + a.w + gap <= b.x || b.x + b.w + gap <= a.x;
  return across || a.y + a.h + gap <= b.y || b.y + b.h + gap <= a.y;
}

// The circle runs through each box's centre, so from its own angle it starts inside the box; the
// halving finds the turn, one way or the other, at which it leaves the box and its margin.
function leaving(radius, from, turn, box, margin) {
  let [low, high] = [0, turn];
  for (let k = 0; k < HALVINGS; k += 1) {
    const middle = (low + high) / 2;
    const angle = from + middle;
    const inside = within([radius * Math.cos(angle), radius * Math.sin(angle)], box, margin);
    [low, high] = inside ? [middle, high] : [low, middle];
  }
  return high;
}

// Stages sit round a circle centred at the origin, the first at the top and the rest clockwise
// (y grows downward). Each arrow runs along the circle from where it leaves one stage's box to
// where it meets the next one's, the last back into the first.
function ringed(sizes, radius, theme) {
  const count = sizes.length;
  const step = (2 * Math.PI) / count;
  const angles = sizes.map((_, n) => -Math.PI / 2 + n * step);
  const boxes = sizes.map(({ w, h }, n) => {
    const [cx, cy] = [radius * Math.cos(angles[n]), radius * Math.sin(angles[n])];
    return { x: cx - w / 2, y: cy - h / 2, w, h };
  });
  const margin = theme.spacing[0];
  const head = theme.spacing[1];
  const arcs = boxes.map((box, n) => {
    const next = (n + 1) % count;
    const start = angles[n] + leaving(radius, angles[n], step, box, margin);
    const end = angles[n] + step + leaving(radius, angles[n] + step, -step, boxes[next], margin);
    return { start, end, length: radius * (end - start), shaft: end - head / radius };
  });
  return { boxes, arcs, head };
}

function onCircle(radius, angle, off = 0) {
  return [(radius + off) * Math.cos(angle), (radius + off) * Math.sin(angle)];
}

function sweep(from, to) {
  return Array.from({ length: ARC_STEPS + 1 }, (_, k) => from + ((to - from) * k) / ARC_STEPS);
}

// A ring clears when no two boxes come within spacing[1], every arrow is at least spacing[3]
// long, and no arrow passes within half the margin of any box, its own two included.
function clears(ring, radius, theme) {
  const { boxes, arcs } = ring;
  const gap = theme.spacing[1];
  for (let a = 0; a < boxes.length; a += 1) {
    for (let b = a + 1; b < boxes.length; b += 1) {
      if (!apart(boxes[a], boxes[b], gap)) return false;
    }
  }
  return arcs.every(({ start, end, length }) => {
    if (length < theme.spacing[3]) return false;
    const points = sweep(start, end).map((angle) => onCircle(radius, angle));
    const near = (point) => boxes.some((box) => within(point, box, theme.spacing[0] / 2));
    return !points.some(near);
  });
}

function laidCycle(object, ctx) {
  const { theme } = ctx;
  const size = theme.text.body;
  const names = object.settings.nodes.items.map((item) => item.name);
  const texts = names.map((name) => ctx.glyphs.get({ label: drawnName(name) }));
  if (texts.some((result) => Object.hasOwn(result, "error"))) return null;
  const widest = (key) => Math.max(...texts.map((result) => result[key]));
  const around = 2 * theme.spacing[1] + Math.max(...Object.values(theme.widths));
  const h = ((widest("height") + widest("depth")) * size) / EM + around;
  const sizes = texts.map((text) => ({ w: Math.max((text.width * size) / EM + around, h), h }));
  let radius = Math.max(...sizes.map(({ w }) => w)) / 2;
  let ring = ringed(sizes, radius, theme);
  while (!clears(ring, radius, theme)) {
    radius += theme.spacing[0];
    ring = ringed(sizes, radius, theme);
  }
  const { boxes, arcs, head } = ring;
  const reach = arcs.flatMap(({ start, end }) =>
    sweep(start, end).flatMap((angle) => [-head, head].map((off) => onCircle(radius, angle, off))),
  );
  const corners = boxes.flatMap(({ x, y, w, h: high }) => [
    [x, y],
    [x + w, y + high],
  ]);
  const xs = [...reach, ...corners].map(([x]) => x);
  const ys = [...reach, ...corners].map(([, y]) => y);
  const [left, top] = [Math.min(...xs), Math.min(...ys)];
  const moved = ([x, y]) => [x - left, y - top];
  const stages = names.map((name, n) => {
    const box = boxes[n];
    return { name, x: box.x - left, y: box.y - top, w: box.w, h: box.h, text: texts[n] };
  });
  const arrows = arcs.map(({ start, shaft, end }) => {
    const tip = onCircle(radius, end);
    const [ux, uy] = [-Math.sin(end), Math.cos(end)];
    const base = [tip[0] - ux * head, tip[1] - uy * head];
    const [nx, ny] = [(uy * head) / 2, (-ux * head) / 2];
    const wings = [
      [base[0] + nx, base[1] + ny],
      [base[0] - nx, base[1] - ny],
    ];
    return {
      shaft: sweep(start, shaft).map((angle) => moved(onCircle(radius, angle))),
      head: [tip, ...wings].map(moved),
    };
  });
  return {
    w: Math.max(...xs) - left,
    h: Math.max(...ys) - top,
    drop: ((widest("height") - widest("depth")) * size) / EM / 2,
    stages,
    arrows,
  };
}

const cycle = {
  attach: null,
  measure(object, ctx) {
    const laid = laidCycle(object, ctx);
    const texts = [ctx.theme.text.body];
    if (laid === null) return { w: 0, h: 0, texts };
    return { w: laid.w, h: laid.h, texts };
  },
  draw(object, ctx) {
    const laid = laidCycle(object, ctx);
    if (laid === null) return failed(object);
    const { box, theme } = ctx;
    const name = object.name;
    const scale = Math.min(box.w / laid.w, box.h / laid.h);
    const left = box.x + (box.w - laid.w * scale) / 2;
    const top = box.y + (box.h - laid.h * scale) / 2;
    const placed = ([x, y]) => [left + x * scale, top + y * scale];
    const size = theme.text.body * scale;
    // As in a pipeline, each box's and arrow's share of the reveal is divided by the drawn dial,
    // which dressed() multiplies back in; the arrow back into the first stage comes last.
    const drawn = ctx.values[`${name}.drawn`] ?? 1;
    const pieces = 2 * laid.stages.length;
    const share = (n) => (drawn > 0 ? Math.min(Math.max(drawn * pieces - n, 0), 1) / drawn : 0);
    const records = [];
    const glyphs = [];
    const texts = [];
    const points = {};
    laid.stages.forEach((stage, n) => {
      const [x, y] = placed([stage.x, stage.y]);
      const at = { x, y, w: stage.w * scale, h: stage.h * scale };
      const corner = Math.min(theme.spacing[0] * scale, at.w / 2, at.h / 2);
      const outline = rounded(at.x, at.y, at.w, at.h, corner);
      const own = share(2 * n);
      const onward = share(2 * n + 1);
      const arrow = laid.arrows[n];
      records.push(
        {
          id: `${name}:fill:${stage.name}`,
          record: { kind: "fill", points: outline, role: "muted", opacity: RESTING * own },
        },
        {
          id: `${name}:stage:${stage.name}`,
          record: { ...stroke(outline, true), progress: own },
        },
        {
          id: `${name}:arrow:${n}:shaft`,
          record: { ...stroke(arrow.shaft.map(placed), false), role: "muted", progress: onward },
        },
        {
          id: `${name}:arrow:${n}:head`,
          record: { kind: "fill", points: arrow.head.map(placed), role: "muted", opacity: onward },
        },
      );
      const { width, height } = stage.text;
      const lettered = {
        x: at.x + (at.w - (width * size) / EM) / 2,
        y: at.y + at.h / 2 + laid.drop * scale - (height * size) / EM,
        size,
        opacity: 1,
      };
      glyphs.push(...lettering(stage.text, `${name}:text`, glyphs.length, lettered));
      texts.push(inkBox(stage.text, lettered));
      points[`${name}.${stage.name}`] = [at.x + at.w / 2, at.y + at.h / 2];
    });
    const marks = textMarks(name, texts);
    return empty({ records: [...records, ...glyphs], positions: { points, marks } });
  },
};

export const SYSTEMS = { containers, flow, pipeline, cycle };
