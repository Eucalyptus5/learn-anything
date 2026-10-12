import { DESCENT } from "./descent.mjs";
import { radius } from "./primitives.mjs";

const GHOST = 0.35;
const GHOSTED = ".ghost";

export const BLOCKS = { ...DESCENT };

function heavier(width, theme) {
  const order = Object.keys(theme.widths).sort((a, b) => theme.widths[a] - theme.widths[b]);
  return order[Math.min(order.indexOf(width) + 1, order.length - 1)];
}

function recoloured(record, color, opacity, theme, heavy) {
  const copy = { ...record, role: color, opacity };
  if (heavy && record.kind === "stroke") copy.width = heavier(record.width, theme);
  if (heavy && record.kind === "dot") copy.size = heavier(record.size, theme);
  return copy;
}

function dressed(name, part, records, values, theme) {
  const drawn = values[`${name}.drawn`] ?? 1;
  const opacity = values[`${name}.opacity`] ?? 1;
  const highlight = values[`${name}.highlight`] ?? 0;
  const glyphs = records.filter(({ record }) => record.kind === "glyph").length;
  let shown = Math.min(glyphs, Math.max(0, Math.ceil(drawn * glyphs - 1e-9)));
  const kept = [];
  for (const { id, record } of records) {
    if (record.kind === "glyph") {
      if (shown === 0) continue;
      shown -= 1;
    }
    const progress = record.kind === "stroke" ? { progress: record.progress * drawn } : {};
    kept.push({ id, record: { ...record, ...progress, opacity: record.opacity * opacity } });
  }
  if (highlight <= 0) return kept;
  const lit = kept.map(({ record }, n) => ({
    id: `${part}:highlight:${n}`,
    record: recoloured(record, "highlight", highlight * record.opacity, theme, true),
  }));
  return [...kept, ...lit];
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

export function drawObjects({ objects, values, scope, boxes, ghosts, kit, blocks }) {
  const named = new Map(objects.map((object) => [object.name, object]));
  const placed = new Map(boxes);
  const positions = { axes: {}, points: {}, segments: {}, curves: {} };
  const shared = { ...kit, values, objects: named, boxes: placed, positions };
  const bound = bind(objects, scope(values), shared, blocks);
  if (Object.hasOwn(bound, "error")) return bound;
  const records = [];
  const dials = {};
  const free = objects.filter((object) => blocks[object.kind].attach === null);
  const tied = objects.filter(
    (object) => blocks[object.kind].attach !== null && object.kind !== "label",
  );
  for (const object of [...free, ...tied]) {
    const block = blocks[object.kind];
    const box = placed.get(object.name) ?? null;
    const drawn = block.draw(object, { ...shared, env: bound.env, box });
    if (Object.hasOwn(drawn, "error")) return drawn;
    for (const [key, entries] of Object.entries(drawn.positions)) {
      positions[key] = { ...positions[key], ...entries };
    }
    Object.assign(dials, drawn.dials);
    const ghost = values[`${object.name}.ghost`] ?? 0;
    if (ghost > 0 && Object.hasOwn(ghosts, object.name)) {
      const past = ghosts[object.name];
      const then = bind(objects, scope(past), { ...shared, values: past }, blocks);
      if (Object.hasOwn(then, "error")) return then;
      const faded = block.draw(object, { ...shared, values: past, env: then.env, box });
      if (Object.hasOwn(faded, "error")) return faded;
      records.push(
        ...faded.records.map(({ record }, n) => ({
          id: `${object.name}:ghost:${n}`,
          record: recoloured(record, "muted", GHOST * ghost, kit.theme, false),
        })),
      );
    }
    records.push(...dressed(object.name, object.name, drawn.records, values, kit.theme));
    const reached = block.attach === null ? null : extent(drawn.records, kit.theme);
    if (reached !== null) placed.set(object.name, reached);
  }
  return { records, positions, dials, boxes: placed };
}

export function drawLabels({ objects, labels, values, kit, blocks }) {
  const solved = new Map(labels.map((label) => [JSON.stringify([label.owner, label.text]), label]));
  const records = [];
  const boxes = new Map();
  for (const object of objects) {
    const marked = object.kind === "label";
    const text = marked ? object.settings.value : object.settings.label;
    if (text === undefined) continue;
    const owner = marked ? object.settings.on.name : object.name;
    const label = solved.get(JSON.stringify([owner, text.text]));
    if (label === undefined) continue;
    const part = marked ? object.name : `${object.name}:label`;
    const drawing = marked ? object : { name: part, kind: "label", settings: { value: text } };
    const ctx = { ...kit, values, env: {}, box: label.box, boxes, objects: new Map() };
    const drawn = blocks.label.draw(drawing, ctx);
    if (Object.hasOwn(drawn, "error")) return drawn;
    records.push(...dressed(object.name, part, drawn.records, values, kit.theme));
    if (marked) boxes.set(object.name, label.box);
  }
  return { records, boxes };
}
