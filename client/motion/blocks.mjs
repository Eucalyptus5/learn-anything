import { DESCENT } from "./descent.mjs";
import { leaderLine, rendered, TITLES } from "./labels.mjs";
import { PARTICLES } from "./particles.mjs";
import { PIECES } from "./piece.mjs";
import { radius } from "./primitives.mjs";
import { STRUCTURES } from "./structures.mjs";
import { SYSTEMS } from "./systems.mjs";
import { TEXT } from "./text.mjs";
import { DATA } from "./data.mjs";
import { SHAPES } from "./shapes.mjs";

const GHOST = 0.6;
const GHOSTED = ".ghost";

export const BLOCKS = {
  ...DESCENT,
  ...STRUCTURES,
  ...SYSTEMS,
  ...TEXT,
  ...DATA,
  ...SHAPES,
  ...PARTICLES,
  ...PIECES,
};

function heavier(width, theme) {
  const order = Object.keys(theme.widths).sort((a, b) => theme.widths[a] - theme.widths[b]);
  return order[Math.min(order.indexOf(width) + 1, order.length - 1)];
}

// A paced block shows its own glyphs against the drawn dial, so none is held back here.
function dressed(name, records, values, theme, paced = false) {
  const drawn = values[`${name}.drawn`] ?? 1;
  const opacity = values[`${name}.opacity`] ?? 1;
  const highlight = values[`${name}.highlight`] ?? 0;
  if (drawn <= 0 || opacity <= 0) return [];
  const glyphs = records.filter(({ record }) => record.kind === "glyph").length;
  const budget = paced ? glyphs : Math.ceil(drawn * glyphs - 1e-9);
  let shown = Math.min(glyphs, Math.max(0, budget));
  const kept = [];
  for (const { id, record } of records) {
    if (record.kind === "glyph") {
      if (shown === 0) continue;
      shown -= 1;
    }
    const progress = record.kind === "stroke" ? { progress: record.progress * drawn } : {};
    const faded = record.opacity * opacity * (record.kind === "fill" ? drawn : 1);
    kept.push({ id, record: { ...record, ...progress, opacity: faded } });
  }
  if (highlight <= 0) return kept;
  // Each lit copy sits just above the stroke it lights, so a mark the owner draws over that stroke
  // (an electron on its shell ring, a node over its edge) stays over the copy too.
  let n = 0;
  return kept.flatMap((each) => {
    const { record } = each;
    if (record.kind !== "stroke") return [each];
    const lit = {
      id: `${name}:highlight:${n}`,
      record: {
        ...record,
        width: heavier(record.width, theme),
        role: "highlight",
        opacity: highlight * record.opacity,
      },
    };
    n += 1;
    return [each, lit];
  });
}

function extent(records, theme) {
  const corners = records.flatMap(({ record }) => {
    if (record.kind === "stroke") return record.points;
    if (record.kind !== "dot") return [];
    const r = radius(record.size, theme);
    const [x, y] = record.at;
    return [
      [x - r, y - r],
      [x + r, y + r],
    ];
  });
  if (corners.length === 0) return null;
  const xs = corners.map(([x]) => x);
  const ys = corners.map(([, y]) => y);
  const [left, top] = [Math.min(...xs), Math.min(...ys)];
  return { x: left, y: top, w: Math.max(...xs) - left, h: Math.max(...ys) - top };
}

function bind(objects, base, shared, blocks) {
  const env = { ...base };
  for (const object of objects) {
    const block = blocks[object.kind];
    if (!Object.hasOwn(block, "env")) continue;
    const value = block.env(object, { ...shared, env });
    if (value === null) return { error: `${object.name} could not be evaluated` };
    env[object.name] = value;
  }
  return { env };
}

export function ghostSources(data) {
  const sources = {};
  for (const step of data.steps) {
    for (const plan of step.stages.flat()) {
      for (const { dial, to } of plan.moves) {
        if (!dial.endsWith(GHOSTED)) continue;
        const owner = dial.slice(0, -GHOSTED.length);
        const before = data.snapshots[step.n - 1];
        if (!Object.hasOwn(sources, owner) && to > before[dial]) sources[owner] = before;
      }
    }
  }
  return sources;
}

export function drawObjects({
  objects,
  values,
  traces,
  scope,
  boxes,
  ghosts,
  custom,
  kit,
  blocks,
}) {
  const named = new Map(objects.map((object) => [object.name, object]));
  const placed = new Map(boxes);
  const positions = { axes: {}, points: {}, segments: {}, curves: {} };
  const shared = { ...kit, values, traces, objects: named, boxes: placed, positions, custom };
  const bound = bind(objects, scope(values), shared, blocks);
  if (Object.hasOwn(bound, "error")) return bound;
  const records = [];
  const dials = {};
  const parts = [];
  const free = objects.filter((object) => blocks[object.kind].attach === null);
  const tied = objects.filter(
    (object) => blocks[object.kind].attach !== null && object.kind !== "label",
  );
  for (const object of [...free, ...tied]) {
    const block = blocks[object.kind];
    const box = placed.get(object.name) ?? null;
    const zoom = kit.zooms.get(object.name) ?? 1;
    const drawn = block.draw(object, { ...shared, zoom, env: bound.env, box });
    if (Object.hasOwn(drawn, "error")) return drawn;
    for (const [key, entries] of Object.entries(drawn.positions)) {
      positions[key] = { ...positions[key], ...entries };
    }
    Object.assign(dials, drawn.dials);
    if (Object.hasOwn(drawn, "parts")) {
      parts.push(...drawn.parts.map((part) => ({ ...part, owner: object.name })));
    }
    const ghost = values[`${object.name}.ghost`] ?? 0;
    if (ghost > 0 && Object.hasOwn(ghosts, object.name)) {
      const past = ghosts[object.name];
      const then = bind(objects, scope(past), { ...shared, values: past }, blocks);
      if (Object.hasOwn(then, "error")) return then;
      const faded = block.draw(object, { ...shared, zoom, values: past, env: then.env, box });
      if (Object.hasOwn(faded, "error")) return faded;
      records.push(
        ...faded.records.map(({ record }, n) => ({
          id: `${object.name}:ghost:${n}`,
          record: { ...record, opacity: GHOST * ghost },
        })),
      );
    }
    records.push(...dressed(object.name, drawn.records, values, kit.theme, block.paced === true));
    const reached = block.attach === null ? null : extent(drawn.records, kit.theme);
    if (reached !== null) placed.set(object.name, reached);
  }
  return { records, positions, dials, parts, boxes: placed };
}

// Dressed by hand rather than through dressed(): a highlight copy would reuse the owner's ids.
function leader(name, subject, box, values, tag) {
  const drawn = values[`${name}.drawn`] ?? 1;
  const opacity = values[`${name}.opacity`] ?? 1;
  if (drawn <= 0 || opacity <= 0) return [];
  const points = leaderLine(subject, box);
  const record = { kind: "stroke", points, width: "thin", role: "muted", opacity, closed: false };
  return [{ id: `${name}:leader${tag}`, record: { ...record, progress: drawn } }];
}

// An object draws the labels solved for it, its own caption or a label block's, and a label block
// finds its label by the text rendered at the endpoint it was solved at. A live text is drawn at the
// frame's own readouts, so mid-motion it reads what the frame shows, inside the box its endpoint
// label was solved and mixed into.
export function drawLabels({
  objects,
  labels,
  subjects,
  values,
  endpoint,
  computed = endpoint.computed,
  kit,
  blocks,
}) {
  const pair = (owner, text) => JSON.stringify([owner, text]);
  const text = (value) => rendered(value, endpoint.computed, endpoint.values);
  const mark = (object) => pair(object.settings.on.name, text(object.settings.value));
  const solved = new Map(labels.map((label) => [pair(label.owner, label.text), label]));
  const records = [];
  const boxes = new Map();
  for (const object of objects) {
    const marked = object.kind === "label";
    const own = (each) => each.owner === object.name && each.of === object.name;
    // An owner draws its first label, the one solved at the endpoint, and a contour plot each of
    // its heights, which carry their lines, under ids of their own.
    const heights = (label, k) => k === 0 || Object.hasOwn(label, "line");
    const found = marked ? [solved.get(mark(object))] : labels.filter(own).filter(heights);
    const source = marked ? object.settings.value : object.settings.label;
    for (const [k, label] of found.entries()) {
      if (label === undefined) continue;
      const tag = k === 0 ? "" : `:${k}`;
      const live = source?.kind === "live_text" && !Object.hasOwn(label, "line");
      const value = { text: live ? rendered(source, computed, values) : label.text };
      const settings = Object.hasOwn(TITLES, object.kind)
        ? { value, color: { name: TITLES[object.kind] } }
        : { value };
      const drawing = marked
        ? { ...object, settings: { ...object.settings, value } }
        : { ...object, kind: "label", settings };
      const zoom = label.size / kit.theme.text.body;
      const ctx = { ...kit, zoom, values, env: {}, box: label.box, boxes, objects: new Map() };
      const drawn = blocks.label.draw(drawing, ctx);
      if (Object.hasOwn(drawn, "error")) return drawn;
      const glyphs = marked
        ? drawn.records
        : drawn.records.map(({ record }, n) => ({ id: `${object.name}:label${tag}:${n}`, record }));
      if (label.leader) {
        // A level that a turning dial takes off the board mid-motion leaves its plot the subject.
        const subject = subjects.get(label.line) ?? subjects.get(label.owner);
        records.push(...leader(object.name, subject, label.box, values, tag));
      }
      records.push(...dressed(object.name, glyphs, values, kit.theme));
      if (marked) boxes.set(object.name, label.box);
    }
  }
  return { records, boxes };
}
