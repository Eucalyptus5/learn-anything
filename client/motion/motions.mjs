import { groups, matchTerms } from "./terms.mjs";

const SWELL = 0.15;

export const APPLIES = {
  draw: [
    "axes",
    "plot",
    "tangent",
    "graph",
    "queue",
    "containers",
    "flow",
    "custom",
    "vector",
    "bars",
    "number_line",
    "table",
    "pipeline",
    "brace",
    "array",
    "scatter",
    "parametric_curve",
    "area_under",
    "projection",
    "callout",
    "plane",
    "matrix_grid",
    "histogram",
    "contour_plot",
    "pictogram",
    "box",
    "gauge",
    "vector_field",
    "timeline",
    "funnel",
    "cycle",
    "neural_network",
    "pie",
    "tree",
    "venn",
    "balance",
    "grid",
    "layers",
    "part_bar",
    "shape",
    "stack",
    "particle_box",
    "wave",
    "atom",
  ],
  write: ["math", "label", "prose"],
  pop: ["point", "body"],
  highlight: [
    "axes",
    "plot",
    "point",
    "tangent",
    "label",
    "math",
    "graph",
    "queue",
    "containers",
    "flow",
    "vector",
    "prose",
    "bars",
    "number_line",
    "table",
    "pipeline",
    "brace",
    "array",
    "scatter",
    "parametric_curve",
    "area_under",
    "projection",
    "callout",
    "plane",
    "matrix_grid",
    "histogram",
    "contour_plot",
    "pictogram",
    "box",
    "body",
    "gauge",
    "vector_field",
    "timeline",
    "funnel",
    "cycle",
    "neural_network",
    "pie",
    "tree",
    "venn",
    "balance",
    "grid",
    "layers",
    "part_bar",
    "shape",
    "stack",
    "particle_box",
    "wave",
    "atom",
  ],
  pulse: ["point", "label", "math", "prose", "callout", "box"],
  walk: ["dial"],
  turn: ["dial"],
  visit: ["graph", "pipeline", "tree", "grid", "layers"],
  enqueue: ["queue"],
  dequeue: ["queue"],
  zoom: ["graph", "containers"],
  ghost: ["point", "plot", "tangent", "body"],
  push: ["stack"],
  pop_top: ["stack"],
};

export const EXTRA = {
  draw: "none",
  write: "none",
  pop: "none",
  highlight: "none",
  pulse: "none",
  walk: "none",
  turn: "none",
  visit: "node",
  enqueue: "item",
  dequeue: "none",
  zoom: "none",
  ghost: "none",
  push: "item",
  pop_top: "none",
};

export function checkMotions(scene) {
  const kinds = new Map(scene.objects.map((object) => [object.name, object.kind]));
  for (const dial of scene.dials) {
    if (!dial.name.includes(".")) kinds.set(dial.name, "dial");
  }
  for (const plan of scene.steps.flatMap((step) => step.stages.flat())) {
    if (!Object.hasOwn(APPLIES, plan.verb)) return `there is no motion ${plan.verb}`;
    const objects = EXTRA[plan.verb] === "none" ? plan.targets : plan.targets.slice(0, 1);
    const stray = objects.find((target) => !APPLIES[plan.verb].includes(kinds.get(target)));
    if (stray !== undefined) return `${plan.verb} does not apply to ${stray}`;
  }
  return null;
}

export function fitDuration(plan, timing, speed) {
  const duration = plan.duration_s * 1000;
  if (timing === null || plan.fit !== "clause") return duration;
  return Math.min(Math.max(timing.audio_ms, duration / speed.most), duration / speed.least);
}

export function swell(e) {
  return 1 + SWELL * Math.sin(Math.PI * e);
}

export function swellReach({ w, h }) {
  const grown = SWELL / 2;
  return { left: grown * w, right: grown * w, top: grown * h, bottom: grown * h };
}

function about([cx, cy], s, [tx, ty]) {
  return ([x, y, ...rest]) => [tx + s * (x - cx), ty + s * (y - cy), ...rest];
}

export function scaled(record, centre, s, goal = centre) {
  const move = about(centre, s, goal);
  if (record.kind === "stroke" || record.kind === "fill") {
    return { ...record, points: record.points.map(move) };
  }
  if (record.kind === "dot") return { ...record, at: move(record.at) };
  if (record.kind === "glyph") {
    const [x, y] = move([record.x, record.y]);
    return { ...record, x, y, scale: record.scale * s };
  }
  return { ...record, grid: record.grid.map((row) => row.map(move)) };
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

export function resample(points, count) {
  const lengths = [0];
  for (let i = 1; i < points.length; i += 1) {
    const step = Math.hypot(...points[i].map((value, k) => value - points[i - 1][k]));
    lengths.push(lengths[i - 1] + step);
  }
  const total = lengths.at(-1);
  const out = [];
  let at = 1;
  for (let n = 0; n < count; n += 1) {
    const goal = count === 1 ? 0 : (total * n) / (count - 1);
    while (at < points.length - 1 && lengths[at] < goal) at += 1;
    const span = lengths[at] - lengths[at - 1];
    const t = span === 0 ? 0 : Math.min(Math.max((goal - lengths[at - 1]) / span, 0), 1);
    out.push(points[at].map((value, k) => lerp(points[at - 1][k], value, t)));
  }
  return out;
}

// Outlines of one point count already pair point for point; resampling them by arc length would
// slide their corners along the edges.
function paired(outlines) {
  const count = Math.max(...outlines.map((points) => points.length));
  const same = outlines.every((points) => points.length === count);
  return same ? outlines : outlines.map((points) => resample(points, count));
}

// A kept record closes the gap there was between where it was drawn and its base, where its scene
// laid it before it began to move, and takes the scene's own motion in full.
function closing(from, to, base, t) {
  return lerp(from + (to - base), to, t);
}

function blend(from, to, t, base) {
  const [a, b, c] = paired([from, to, base]);
  return a.map((point, i) => point.map((value, k) => closing(value, b[i][k], c[i][k], t)));
}

export function morphStroke(from, to, t, base = to) {
  return {
    ...to,
    points: blend(from.points, to.points, t, base.points),
    opacity: lerp(from.opacity, to.opacity, t),
    progress: lerp(from.progress, to.progress, t),
  };
}

export function morphBox(from, to, t) {
  return {
    x: lerp(from.x, to.x, t),
    y: lerp(from.y, to.y, t),
    w: lerp(from.w, to.w, t),
    h: lerp(from.h, to.h, t),
  };
}

// A frame drawn partway through a change lists its moved glyphs before the ones fading in, so the
// number each glyph's id carries restores typeset order.
function members(tree, records) {
  const entries = groups(tree);
  const index = new Map(entries.map((group, i) => [group.id, i]));
  const number = (id) => Number(id.slice(id.lastIndexOf(":") + 1));
  const ordered = [...records].sort((a, b) => number(a.id) - number(b.id));
  return (id) => {
    const first = index.get(id);
    const { end } = entries[first];
    return ordered.filter(({ record }) => {
      const at = index.get(record.id);
      return at >= first && at < end;
    });
  };
}

export function morphMath(from, to, t) {
  const { moves } = matchTerms(from.tree, to.tree);
  const before = members(from.tree, from.records);
  const after = members(to.tree, to.records);
  const moved = new Set();
  const placed = new Set();
  const out = [];
  for (const [source, target] of moves) {
    const olds = before(source);
    after(target).forEach((glyph, i) => {
      if (i >= olds.length) return;
      const old = olds[i].record;
      moved.add(olds[i].id);
      placed.add(glyph.id);
      const { record } = glyph;
      out.push({
        id: glyph.id,
        record: {
          ...record,
          x: lerp(old.x, record.x, t),
          y: lerp(old.y, record.y, t),
          scale: lerp(old.scale, record.scale, t),
          opacity: lerp(old.opacity, record.opacity, t),
        },
      });
    });
  }
  for (const { id, record } of from.records) {
    if (!moved.has(id)) out.push({ id: `~${id}`, record: faded(record, 1 - t) });
  }
  for (const { id, record } of to.records) {
    if (!placed.has(id)) out.push({ id, record: { ...record, opacity: record.opacity * t } });
  }
  return out;
}

function faded(record, t) {
  return { ...record, opacity: record.opacity * t };
}

function morphRecord(from, to, t, base) {
  if (from.kind !== to.kind) return faded(to, t);
  if (to.kind === "stroke") return morphStroke(from, to, t, base);
  const opacity = lerp(from.opacity, to.opacity, t);
  if (to.kind === "fill") {
    return { ...to, points: blend(from.points, to.points, t, base.points), opacity };
  }
  if (to.kind === "dot") {
    const at = to.at.map((value, k) => closing(from.at[k], value, base.at[k], t));
    return { ...to, at, opacity };
  }
  if (to.kind === "glyph") {
    const place = (key) => closing(from[key], to[key], base[key], t);
    return { ...to, x: place("x"), y: place("y"), scale: place("scale"), opacity };
  }
  return faded(to, t);
}

function ownerOf(id) {
  return id.slice(0, id.indexOf(":"));
}

function spread(records) {
  const points = records.flatMap((record) => {
    if (record.kind === "dot") return [record.at];
    if (record.kind === "glyph") return [[record.x, record.y]];
    return record.points ?? record.grid.flat();
  });
  const ranges = [0, 1].map((k) => points.map((point) => point[k]));
  const [low, high] = [Math.min, Math.max].map((end) => ranges.map((range) => end(...range)));
  return {
    centre: low.map((value, k) => (value + high[k]) / 2),
    extent: Math.max(high[0] - low[0], high[1] - low[1]),
  };
}

function carrier(pairs) {
  if (pairs.length === 0) return null;
  const laid = spread(pairs.map((pair) => pair.laid));
  const drawn = spread(pairs.map((pair) => pair.drawn));
  const [one] = pairs;
  const lone = one.laid.kind === "glyph" ? one.drawn.scale / one.laid.scale : 1;
  const s = laid.extent > 0 ? drawn.extent / laid.extent : lone;
  return (record) => scaled(record, laid.centre, s, drawn.centre);
}

// A piece of a kept object that was not drawn yet rides with what was drawn nearest it: the
// records of one id up to its last colon, else its object's, else any.
function carriers(pairs) {
  const sets = (id) => [id.slice(0, id.lastIndexOf(":") + 1), ownerOf(id), ""];
  const made = new Map();
  const carry = (set) => {
    if (!made.has(set)) made.set(set, carrier(pairs.filter(({ id }) => sets(id).includes(set))));
    return made.get(set);
  };
  return (id) => sets(id).map(carry).find((each) => each !== null);
}

// An object that leaves, or a glyph that leaves a kept equation, takes ids no name can start with,
// so its fading copy never shares an id with the new scene's records or with a copy still fading
// from an earlier change; a kept object keeps its other ids throughout.
export function morphScene(from, to, t, { kept, maths, base = [] }) {
  const lettered = (id) => maths.has(ownerOf(id)) && id.startsWith(`${ownerOf(id)}:g:`);
  const before = new Map(from.map(({ id, record }) => [id, record]));
  const bases = new Map(base.map(({ id, record }) => [id, record]));
  const after = new Set(to.map(({ id }) => id));
  const out = [];
  for (const { id, record } of from) {
    if (!kept.has(ownerOf(id))) out.push({ id: `~${id}`, record: faded(record, 1 - t) });
    else if (!after.has(id) && !lettered(id)) out.push({ id, record: faded(record, 1 - t) });
  }
  for (const [name, [source, target]] of maths) {
    const glyphs = (records) => records.filter(({ id }) => id.startsWith(`${name}:g:`));
    out.push(
      ...morphMath(
        { tree: source, records: glyphs(from) },
        { tree: target, records: glyphs(to) },
        t,
      ),
    );
  }
  const laid = (id, record) => (bases.get(id)?.kind === record.kind ? bases.get(id) : record);
  const carry = carriers(
    to
      .filter(({ id, record }) => kept.has(ownerOf(id)) && before.get(id)?.kind === record.kind)
      .map(({ id, record }) => ({ id, laid: laid(id, record), drawn: before.get(id) })),
  );
  for (const { id, record } of to) {
    if (lettered(id)) continue;
    const owner = ownerOf(id);
    let drawn = kept.has(owner) ? before.get(id) : undefined;
    if (kept.has(owner) && !maths.has(owner) && drawn === undefined) {
      const ride = carry(id);
      if (ride !== undefined) {
        drawn = { ...ride(laid(id, record)), opacity: 0, progress: record.progress };
      }
    }
    const next =
      drawn === undefined ? faded(record, t) : morphRecord(drawn, record, t, laid(id, record));
    out.push({ id, record: next });
  }
  return out;
}
