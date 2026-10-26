import { rendered } from "./labels.mjs";
import { flowEnds } from "./layout.mjs";
import { inkBox, lettering, moment, rounded, textMarks } from "./structures.mjs";

const DIGITS = 3;
const EM = 1000;
const LEVEL = 0.35;
const RESTING = 0.15;
const VISITED = 0.35;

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
  const texts = names.map((name) => ctx.glyphs.get({ label: name }));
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

export const SYSTEMS = { containers, flow, pipeline };
