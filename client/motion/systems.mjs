import { rendered } from "./labels.mjs";
import { flowEnds } from "./layout.mjs";

const DIGITS = 3;
const EM = 1000;
const LEVEL = 0.35;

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

export function caption(object, values) {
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

export const SYSTEMS = { containers, flow };
