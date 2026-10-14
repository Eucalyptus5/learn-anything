import { glyphRecords } from "./glyphs.mjs";

const EM = 1000;
const SEGMENTS = 32;
const CORNER_STEPS = 4;
const RESTING = 0.15;
const VISITED = 0.35;
const layouts = new WeakMap();

function empty(extra = {}) {
  return { records: [], positions: {}, labels: [], dials: {}, ...extra };
}

function failed(object) {
  return { error: `${object.name} could not be drawn` };
}

function stroke(points, role, opacity, closed) {
  return { kind: "stroke", points, width: "regular", role, opacity, progress: 1, closed };
}

function mix(a, b, t) {
  return a + (b - a) * t;
}

function moment(name, ctx) {
  const trace = ctx.traces[name];
  const index = ctx.values[name];
  const floor = Math.min(Math.max(Math.floor(index), 0), trace.length - 1);
  const ahead = floor + 1 < trace.length;
  return {
    now: trace[floor],
    next: trace[ahead ? floor + 1 : floor],
    fraction: ahead ? Math.min(Math.max(index - floor, 0), 1) : 0,
  };
}

function lettering(result, prefix, from, { x, y, size, opacity }) {
  return glyphRecords(result, { x, y, size, role: "primary", opacity, reveal: 1 }).map(
    ({ record }, n) => ({ id: `${prefix}:${from + n}`, record }),
  );
}

function ring([cx, cy], r) {
  return Array.from({ length: SEGMENTS }, (_, n) => {
    const angle = (2 * Math.PI * n) / SEGMENTS;
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
  });
}

function leave(points, [cx, cy], r) {
  for (let i = 1; i < points.length; i += 1) {
    const [bx, by] = points[i];
    if (Math.hypot(bx - cx, by - cy) <= r) continue;
    const [ax, ay] = points[i - 1];
    const [dx, dy] = [bx - ax, by - ay];
    const [fx, fy] = [ax - cx, ay - cy];
    const a = dx * dx + dy * dy;
    const b = 2 * (fx * dx + fy * dy);
    const c = fx * fx + fy * fy - r * r;
    const t = (-b + Math.sqrt(b * b - 4 * a * c)) / (2 * a);
    return [[ax + t * dx, ay + t * dy], ...points.slice(i)];
  }
  return null;
}

function apart([px, py], [ax, ay], [bx, by]) {
  const [dx, dy] = [bx - ax, by - ay];
  const t = Math.min(Math.max(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0), 1);
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

function laidGraph(object, ctx) {
  const { theme, libs } = ctx;
  const names = [...new Set(object.settings.nodes.items.map((item) => item.name))];
  const ends = object.settings.edges.items.map((edge) => edge.items.map((item) => item.name));
  const known = new Set(names);
  const joined = ([a, b, ...rest]) => rest.length === 0 && a !== b && known.has(a) && known.has(b);
  if (!ends.every(joined)) return null;
  const size = theme.text.body;
  const texts = new Map(names.map((name) => [name, ctx.glyphs.get({ label: name })]));
  if ([...texts.values()].some((result) => Object.hasOwn(result, "error"))) return null;
  const widest = (key) => Math.max(...[...texts.values()].map((result) => result[key]));
  const [rise, fall] = [widest("height"), widest("depth")];
  const across = (Math.hypot(widest("width"), rise + fall) * size) / EM;
  const d = Math.max(across + theme.spacing[0] + theme.spacing[1], 2 * size);
  const graph = new libs.dagre.graphlib.Graph();
  graph.setGraph({ rankdir: "TB", nodesep: theme.spacing[3], ranksep: theme.spacing[4] });
  graph.setDefaultEdgeLabel(() => ({}));
  for (const name of names) graph.setNode(name, { width: d, height: d });
  for (const [a, b] of ends) graph.setEdge(a, b);
  libs.dagre.layout(graph);
  const { width, height } = graph.graph();
  const centre = (name) => [graph.node(name).x, graph.node(name).y];
  const clear = (a, b) =>
    names.every(
      (name) =>
        name === a ||
        name === b ||
        apart(centre(name), centre(a), centre(b)) > d / 2 + theme.spacing[0],
    );
  return {
    width,
    height,
    r: d / 2,
    drop: ((rise - fall) * size) / EM / 2,
    nodes: names.map((name) => {
      const [x, y] = centre(name);
      return { name, x, y, text: texts.get(name) };
    }),
    edges: ends.map(([a, b]) => ({
      a,
      b,
      inner: clear(a, b)
        ? []
        : graph
            .edge(a, b)
            .points.slice(1, -1)
            .map(({ x, y }) => [x, y]),
    })),
  };
}

function graphLayout(object, ctx) {
  if (!layouts.has(ctx.glyphs)) layouts.set(ctx.glyphs, new WeakMap());
  const scenes = layouts.get(ctx.glyphs);
  if (!scenes.has(object)) scenes.set(object, laidGraph(object, ctx));
  return scenes.get(object);
}

const graph = {
  attach: null,
  measure(object, ctx) {
    const laid = graphLayout(object, ctx);
    const texts = [ctx.theme.text.body];
    return laid === null ? { w: 0, h: 0, texts } : { w: laid.width, h: laid.height, texts };
  },
  draw(object, ctx) {
    const laid = graphLayout(object, ctx);
    if (laid === null) return failed(object);
    const { box, theme } = ctx;
    const name = object.name;
    const scale = Math.min(box.w / laid.width, box.h / laid.height);
    const left = box.x + (box.w - laid.width * scale) / 2;
    const top = box.y + (box.h - laid.height * scale) / 2;
    const at = ([x, y]) => [left + x * scale, top + y * scale];
    const centres = new Map(
      laid.nodes.map((node) => [node.name, { at: at([node.x, node.y]), r: laid.r * scale }]),
    );
    const records = [];
    for (const [n, { a, b, inner }] of laid.edges.entries()) {
      const [from, to] = [centres.get(a), centres.get(b)];
      const out = leave([from.at, ...inner.map(at), to.at], from.at, from.r);
      const cut = out === null ? null : leave(out.reverse(), to.at, to.r);
      if (cut === null) return failed(object);
      records.push({ id: `${name}:edge:${n}`, record: stroke(cut.reverse(), "muted", 1, false) });
    }
    const { now, next, fraction } = moment(`${name}.visited`, ctx);
    const visited = new Set(now);
    const glyphs = [];
    const points = {};
    const parts = [];
    for (const node of laid.nodes) {
      const { at: centre, r } = centres.get(node.name);
      const disc = ring(centre, r);
      records.push({
        id: `${name}:fill:${node.name}`,
        record: { kind: "fill", points: disc, role: "muted", opacity: RESTING },
      });
      // The surface paints in the order ids first arrive, so the visit fill is always put, at
      // opacity 0 until visited, to stay under its ring and name.
      const lit = visited.has(node.name) ? 1 : next.includes(node.name) ? fraction : 0;
      records.push({
        id: `${name}:visit:${node.name}`,
        record: { kind: "fill", points: disc, role: "accent", opacity: VISITED * lit },
      });
      records.push({ id: `${name}:node:${node.name}`, record: stroke(disc, "primary", 1, true) });
      const size = theme.text.body * scale;
      const { width, height } = node.text;
      const placed = {
        x: centre[0] - (width * size) / EM / 2,
        y: centre[1] + laid.drop * scale - (height * size) / EM,
        size,
        opacity: 1,
      };
      glyphs.push(...lettering(node.text, `${name}:text`, glyphs.length, placed));
      points[`${name}.${node.name}`] = centre;
      parts.push({
        name: `${name}.${node.name}`,
        kind: "node",
        box: { x: centre[0] - r, y: centre[1] - r, w: 2 * r, h: 2 * r },
      });
    }
    return empty({ records: [...records, ...glyphs], positions: { points }, parts });
  },
};

function rounded(x, y, w, h, r) {
  const corners = [
    [x + w - r, y + r, -90],
    [x + w - r, y + h - r, 0],
    [x + r, y + h - r, 90],
    [x + r, y + r, 180],
  ];
  return corners.flatMap(([cx, cy, from]) =>
    Array.from({ length: CORNER_STEPS + 1 }, (_, n) => {
      const angle = ((from + (90 * n) / CORNER_STEPS) * Math.PI) / 180;
      return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
    }),
  );
}

function cells(list, ctx) {
  const { theme } = ctx;
  const height = theme.text.body + theme.spacing[1];
  return list.map((item) => {
    const text = ctx.glyphs.get({ label: item });
    if (Object.hasOwn(text, "error")) return null;
    const w = (text.width * theme.text.body) / EM + theme.spacing[1];
    return { item, text, w: Math.max(w, height) };
  });
}

function offsets(row, gap) {
  const xs = [];
  let x = 0;
  for (const cell of row) {
    xs.push(x);
    x += cell.w + gap;
  }
  return xs;
}

function leaving(now, next) {
  let k = 0;
  while (now.slice(k).some((item, i) => next[i] !== item)) k += 1;
  return k;
}

const queue = {
  attach: null,
  measure(object, ctx) {
    const { theme } = ctx;
    const height = theme.text.body + theme.spacing[1];
    const row = cells(ctx.values[`${object.name}.items`], ctx).filter((cell) => cell !== null);
    const width = row.reduce((sum, cell) => sum + cell.w, 0) + theme.spacing[1] * (row.length - 1);
    return { w: Math.max(width, height), h: height, texts: [theme.text.body] };
  },
  draw(object, ctx) {
    const { box, theme } = ctx;
    const name = object.name;
    const height = theme.text.body + theme.spacing[1];
    const gap = theme.spacing[1];
    const slide = theme.spacing[4];
    const { now, next, fraction } = moment(`${name}.items`, ctx);
    const [before, after] = [cells(now, ctx), cells(next, ctx)];
    if ([...before, ...after].includes(null)) return failed(object);
    const [from, to] = [offsets(before, gap), offsets(after, gap)];
    const shown = [];
    if (fraction === 0) {
      before.forEach((cell, i) => shown.push({ cell, x: from[i], opacity: 1 }));
    } else {
      const k = leaving(now, next);
      const stay = now.length - k;
      before.slice(0, k).forEach((cell, i) => {
        shown.push({ cell, x: from[i] - slide * fraction, opacity: 1 - fraction });
      });
      before.slice(k).forEach((cell, j) => {
        shown.push({ cell, x: mix(from[k + j], to[j], fraction), opacity: 1 });
      });
      after.slice(stay).forEach((cell, j) => {
        shown.push({ cell, x: to[stay + j] + slide * (1 - fraction), opacity: fraction });
      });
    }
    const scale = box.h / height;
    const records = [];
    const glyphs = [];
    const parts = [];
    shown.forEach(({ cell, x, opacity }, n) => {
      const at = { x: box.x + x * scale, y: box.y, w: cell.w * scale, h: height * scale };
      const corner = Math.min(theme.spacing[0] * scale, at.w / 2, at.h / 2);
      const outline = rounded(at.x, at.y, at.w, at.h, corner);
      records.push({ id: `${name}:item:${n}`, record: stroke(outline, "primary", opacity, true) });
      const size = theme.text.body * scale;
      const { width, height: rise, depth } = cell.text;
      const placed = {
        x: at.x + (at.w - (width * size) / EM) / 2,
        y: at.y + (at.h - ((rise + depth) * size) / EM) / 2,
        size,
        opacity,
      };
      glyphs.push(...lettering(cell.text, `${name}:text`, glyphs.length, placed));
      parts.push({ name: `${name}.${cell.item}`, kind: "item", box: at });
    });
    return empty({ records: [...records, ...glyphs], parts });
  },
};

export const STRUCTURES = { graph, queue };
