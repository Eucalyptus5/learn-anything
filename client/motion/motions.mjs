import { groups, matchTerms } from "./terms.mjs";

const SWELL = 0.15;

export const APPLIES = {
  draw: ["axes", "plot", "tangent", "graph", "queue", "containers", "flow"],
  write: ["math", "label"],
  pop: ["point"],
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
  ],
  pulse: ["point", "label", "math"],
  walk: ["dial"],
  turn: ["dial"],
  visit: ["graph"],
  enqueue: ["queue"],
  dequeue: ["queue"],
  zoom: ["axes", "graph", "containers"],
  ghost: ["point", "plot", "tangent"],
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

function about([cx, cy], s) {
  return ([x, y, ...rest]) => [cx + s * (x - cx), cy + s * (y - cy), ...rest];
}

export function scaled(record, centre, s) {
  const move = about(centre, s);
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

export function morphStroke(from, to, t) {
  const count = Math.max(from.points.length, to.points.length);
  const a = resample(from.points, count);
  const b = resample(to.points, count);
  return {
    ...to,
    points: a.map((point, i) => point.map((value, k) => lerp(value, b[i][k], t))),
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

function members(tree, records) {
  const entries = groups(tree);
  const index = new Map(entries.map((group, i) => [group.id, i]));
  return (id) => {
    const first = index.get(id);
    const { end } = entries[first];
    return records.filter(({ record }) => {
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
        },
      });
    });
  }
  for (const { id, record } of from.records) {
    if (moved.has(id)) continue;
    const [owner, , n] = id.split(":");
    out.push({ id: `${owner}:out:${n}`, record: { ...record, opacity: record.opacity * (1 - t) } });
  }
  for (const { id, record } of to.records) {
    if (!placed.has(id)) out.push({ id, record: { ...record, opacity: record.opacity * t } });
  }
  return out;
}
