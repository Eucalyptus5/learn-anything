import { drawnName, glyphRecords } from "./glyphs.mjs";
import { rendered } from "./labels.mjs";

const EM = 1000;
const SEGMENTS = 32;
const CORNER_STEPS = 4;
const RESTING = 0.15;
const VISITED = 0.35;
const SIGNIFICANT = 6;
const WEIGHTS = new Set(["number", "text"]);
const WRAP = 16;
const LEADING = 0.25;
const MARK = "regular";
const HEAD = 0.6;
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

export function moment(name, ctx) {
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

// A text's box is the one its glyphs fill, from the top-left corner it is lettered at.
export function inkBox(result, { x, y, size }) {
  return { x, y, w: (result.width * size) / EM, h: ((result.height + result.depth) * size) / EM };
}

// Text a block draws is published as an axes' numbers are, so a label's text and leader keep clear
// of it.
export function textMarks(name, texts) {
  return { [name]: { lines: [], numerals: texts } };
}

export function lettering(result, prefix, from, { x, y, size, opacity }) {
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

function onRing(names, d, theme) {
  const n = names.length;
  const r = Math.max(
    (d + theme.spacing[3]) / (2 * Math.sin(Math.PI / n)),
    (d / 2 + theme.spacing[0]) / (1 - Math.cos((2 * Math.PI) / n)),
  );
  const at = names.map((_, k) => {
    const angle = -Math.PI / 2 + (2 * Math.PI * k) / n;
    return [r * Math.cos(angle), r * Math.sin(angle)];
  });
  const [xs, ys] = [at.map(([x]) => x), at.map(([, y]) => y)];
  const [left, top] = [Math.min(...xs) - d / 2, Math.min(...ys) - d / 2];
  return {
    width: Math.max(...xs) + d / 2 - left,
    height: Math.max(...ys) + d / 2 - top,
    centres: new Map(names.map((name, k) => [name, [at[k][0] - left, at[k][1] - top]])),
  };
}

function groupsOf(settings) {
  if (Object.hasOwn(settings, "nodes")) return null;
  return [settings.left, settings.right].map((group) => group.items.map((item) => item.name));
}

// Two groups stand as columns, each in a rounded outline under its name, the shorter column
// centred against the longer. Rows keep spacing[2] apart, not the graph's spacing[3], so four
// rows of six-letter names under group names and a caption still fit a full board's stage at body
// size. The columns sit far enough apart that an arrow from the top of one to the bottom of the
// other clears every node it passes by spacing[0].
function inColumns(groups, d, heads, theme) {
  const pad = theme.spacing[1];
  const step = d + theme.spacing[2];
  const rows = Math.max(...groups.map((group) => group.length));
  const fall = (rows - 1) * step;
  const near = d / 2 + theme.spacing[0];
  const halves = groups.map((_, k) => Math.max(d / 2 + pad, heads === null ? 0 : heads[k].w / 2));
  const across = Math.max(
    halves[0] + halves[1] + 2 * d + theme.spacing[3],
    (near * fall) / Math.sqrt(step * step - near * near),
  );
  const rise = heads === null ? 0 : Math.max(...heads.map((head) => head.rise));
  const sink = heads === null ? 0 : Math.max(...heads.map((head) => head.h - head.rise));
  const top = heads === null ? 0 : rise + sink + theme.spacing[2];
  const tall = fall + d + 2 * pad;
  const xs = [halves[0], halves[0] + across];
  const centres = new Map();
  groups.forEach((group, k) => {
    const first = top + pad + d / 2 + ((rows - group.length) * step) / 2;
    group.forEach((name, n) => centres.set(name, [xs[k], first + n * step]));
  });
  return {
    width: xs[1] + halves[1],
    height: top + tall,
    centres,
    outlines: xs.map((x, k) => ({ x: x - halves[k], y: top, w: 2 * halves[k], h: tall })),
    heads:
      heads === null
        ? []
        : heads.map((head, k) => ({ text: head.text, x: xs[k] - head.w / 2, y: rise - head.rise })),
  };
}

function laidGraph(object, ctx) {
  const { theme, libs } = ctx;
  const groups = groupsOf(object.settings);
  const listed =
    groups === null ? object.settings.nodes.items.map((item) => item.name) : groups.flat();
  const names = [...new Set(listed)];
  const ends = object.settings.edges.items.map((edge) => edge.items);
  const known = new Set(names);
  const crosses = ([a, b, weight]) =>
    groups === null || (groups[0].includes(a.name) && groups[1].includes(b.name) && !weight);
  const joined = ([a, b, weight, ...rest]) =>
    rest.length === 0 &&
    a.name !== b.name &&
    known.has(a.name) &&
    known.has(b.name) &&
    (weight === undefined || WEIGHTS.has(weight.kind)) &&
    crosses([a, b, weight]);
  if (!ends.every(joined)) return null;
  const size = theme.text.body;
  const texts = new Map(names.map((name) => [name, ctx.glyphs.get({ label: drawnName(name) })]));
  const weights = ends.map(([, , weight]) =>
    weight === undefined
      ? null
      : ctx.glyphs.get({ label: weight.kind === "number" ? String(weight.value) : weight.text }),
  );
  const results = [...texts.values(), ...weights.filter((result) => result !== null)];
  if (results.some((result) => Object.hasOwn(result, "error"))) return null;
  const titled = Object.hasOwn(object.settings, "label");
  const caption = titled ? rendered(object.settings.label, {}, ctx.values) : null;
  const title = titled ? ctx.glyphs.get({ label: caption }) : null;
  if (titled && Object.hasOwn(title, "error")) return null;
  const widest = (key) => Math.max(...[...texts.values()].map((result) => result[key]));
  const [rise, fall] = [widest("height"), widest("depth")];
  const across = (Math.hypot(widest("width"), rise + fall) * size) / EM;
  const d = Math.max(across + theme.spacing[0] + theme.spacing[1], 2 * size);
  const meta = {
    title: titled ? (title.width * size) / EM : 0,
    band: titled ? ((title.height + title.depth) * size) / EM + theme.spacing[3] : 0,
    r: d / 2,
    drop: ((rise - fall) * size) / EM / 2,
  };
  if (groups !== null) {
    const named = Object.hasOwn(object.settings, "names");
    const heads = named
      ? object.settings.names.items.map((item) => ctx.glyphs.get({ label: item.text }))
      : null;
    if (named && heads.some((result) => Object.hasOwn(result, "error"))) return null;
    const sized =
      heads &&
      heads.map((text) => ({
        text,
        w: (text.width * size) / EM,
        h: ((text.height + text.depth) * size) / EM,
        rise: (text.height * size) / EM,
      }));
    const columns = inColumns(groups, d, sized, theme);
    return {
      ...meta,
      width: columns.width,
      height: columns.height,
      nodes: names.map((name) => {
        const [x, y] = columns.centres.get(name);
        return { name, x, y, text: texts.get(name) };
      }),
      weighted: false,
      outlines: columns.outlines,
      heads: columns.heads,
      edges: ends.map(([{ name: a }, { name: b }]) => ({
        a,
        b,
        inner: [],
        weight: null,
        arrow: true,
      })),
    };
  }
  const graph = new libs.dagre.graphlib.Graph();
  graph.setGraph({ rankdir: "TB", nodesep: theme.spacing[3], ranksep: theme.spacing[4] });
  graph.setDefaultEdgeLabel(() => ({}));
  for (const name of names) graph.setNode(name, { width: d, height: d });
  const small = theme.text.small;
  for (const [n, [{ name: a }, { name: b }]] of ends.entries()) {
    const weight = weights[n];
    if (weight === null) graph.setEdge(a, b);
    else
      graph.setEdge(a, b, {
        width: (weight.width * small) / EM,
        height: ((weight.height + weight.depth) * small) / EM,
        labelpos: "r",
        labeloffset: theme.geometry.label_gap,
      });
  }
  libs.dagre.layout(graph);
  const pairs = (names.length * (names.length - 1)) / 2;
  const ringed =
    names.length > 2 && ends.length === pairs && weights.every((weight) => weight === null);
  const round = ringed ? onRing(names, d, theme) : null;
  const { width, height } = ringed ? round : graph.graph();
  const centre = ringed
    ? (name) => round.centres.get(name)
    : (name) => [graph.node(name).x, graph.node(name).y];
  const clear = (a, b) =>
    names.every(
      (name) =>
        name === a ||
        name === b ||
        apart(centre(name), centre(a), centre(b)) > d / 2 + theme.spacing[0],
    );
  return {
    ...meta,
    width,
    height,
    outlines: [],
    heads: [],
    nodes: names.map((name) => {
      const [x, y] = centre(name);
      return { name, x, y, text: texts.get(name) };
    }),
    weighted: weights.some((weight) => weight !== null),
    edges: ends.map(([{ name: a }, { name: b }], n) => {
      const laid = graph.edge(a, b);
      const routed = laid.points.slice(1, -1).map(({ x, y }) => [x, y]);
      if (weights[n] === null) {
        return { a, b, inner: ringed || clear(a, b) ? [] : routed, weight: null, arrow: false };
      }
      const box = { x: laid.x - laid.width / 2, y: laid.y - laid.height / 2 };
      return { a, b, inner: routed, weight: { text: weights[n], ...box }, arrow: false };
    }),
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
    if (laid === null) return { w: 0, h: 0, texts };
    if (laid.weighted) texts.push(ctx.theme.text.small);
    return { w: Math.max(laid.width, laid.title), h: laid.height + laid.band, texts };
  },
  draw(object, ctx) {
    const laid = graphLayout(object, ctx);
    if (laid === null) return failed(object);
    const { box, theme } = ctx;
    const name = object.name;
    // The nodes scale by the box's own factor against what measure reported, so their names draw at
    // the text size the layout and camera report.
    const tall = laid.height + laid.band;
    const scale = Math.min(box.w / Math.max(laid.width, laid.title), box.h / tall);
    const left = box.x + (box.w - laid.width * scale) / 2;
    const top = box.y + laid.band * scale + (box.h - tall * scale) / 2;
    const at = ([x, y]) => [left + x * scale, top + y * scale];
    const centres = new Map(
      laid.nodes.map((node) => [node.name, { at: at([node.x, node.y]), r: laid.r * scale }]),
    );
    const records = laid.outlines.map((outline, k) => {
      const [x, y] = at([outline.x, outline.y]);
      const [w, h] = [outline.w * scale, outline.h * scale];
      const points = rounded(x, y, w, h, Math.min(w, h) / 2);
      return {
        id: `${name}:group:${k}`,
        record: { ...stroke(points, "muted", 1, true), width: "thin" },
      };
    });
    const numerals = [];
    let lettered = 0;
    for (const [n, { a, b, inner, weight, arrow }] of laid.edges.entries()) {
      const [from, to] = [centres.get(a), centres.get(b)];
      if (arrow) {
        records.push(...arrowed(`${name}:edge:${n}`, from, to, theme.spacing[1] * scale));
        continue;
      }
      const out = leave([from.at, ...inner.map(at), to.at], from.at, from.r);
      const cut = out === null ? null : leave(out.reverse(), to.at, to.r);
      if (cut === null) return failed(object);
      records.push({ id: `${name}:edge:${n}`, record: stroke(cut.reverse(), "muted", 1, false) });
      if (weight === null) continue;
      const size = theme.text.small * scale;
      const { width, height, depth } = weight.text;
      const [x, y] = at([weight.x, weight.y]);
      const written = lettering(weight.text, `${name}:weight`, lettered, {
        x,
        y,
        size,
        opacity: 1,
      });
      records.push(...written);
      lettered += written.length;
      numerals.push({ x, y, w: (width * size) / EM, h: ((height + depth) * size) / EM });
    }
    const { now, next, fraction } = moment(`${name}.visited`, ctx);
    const visited = new Set(now);
    const glyphs = [];
    const names = [];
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
      names.push(inkBox(node.text, placed));
      points[`${name}.${node.name}`] = centre;
      parts.push({
        name: `${name}.${node.name}`,
        kind: "node",
        box: { x: centre[0] - r, y: centre[1] - r, w: 2 * r, h: 2 * r },
      });
    }
    for (const [k, head] of laid.heads.entries()) {
      const size = theme.text.body * scale;
      const [x, y] = at([head.x, head.y]);
      const placed = { x, y, size };
      const written = glyphRecords(head.text, { ...placed, role: "muted", opacity: 1, reveal: 1 });
      glyphs.push(...written.map(({ record }, n) => ({ id: `${name}:head:${k}:${n}`, record })));
      names.push(inkBox(head.text, placed));
    }
    const marks = textMarks(name, [...numerals, ...names]);
    return empty({ records: [...records, ...glyphs], positions: { points, marks }, parts });
  },
};

// An arrow between two groups runs straight from ring to ring, its head's tip on the far ring.
function arrowed(id, from, to, head) {
  const [dx, dy] = [to.at[0] - from.at[0], to.at[1] - from.at[1]];
  const length = Math.hypot(dx, dy);
  const [ux, uy] = [dx / length, dy / length];
  const start = [from.at[0] + ux * from.r, from.at[1] + uy * from.r];
  const tip = [to.at[0] - ux * to.r, to.at[1] - uy * to.r];
  const base = [tip[0] - ux * head, tip[1] - uy * head];
  const [nx, ny] = [(-uy * head) / 2, (ux * head) / 2];
  return [
    { id, record: stroke([start, base], "muted", 1, false) },
    {
      id: `${id}:head`,
      record: {
        kind: "fill",
        points: [tip, [base[0] + nx, base[1] + ny], [base[0] - nx, base[1] - ny]],
        role: "muted",
        opacity: 1,
      },
    },
  ];
}

export function rounded(x, y, w, h, r) {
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

function laidQueue(object, ctx) {
  const { theme } = ctx;
  const size = theme.text.body;
  const names = [...new Set(ctx.traces[`${object.name}.items`].flat())];
  const texts = new Map(names.map((name) => [name, ctx.glyphs.get({ label: drawnName(name) })]));
  if ([...texts.values()].some((result) => Object.hasOwn(result, "error"))) return null;
  const widest = (key) => Math.max(0, ...[...texts.values()].map((result) => result[key]));
  // The heaviest width leaves room for half of a highlight's heavier stroke on each side.
  const around = 2 * theme.spacing[1] + Math.max(...Object.values(theme.widths));
  const h = ((widest("height") + widest("depth")) * size) / EM + around;
  return {
    w: Math.max((widest("width") * size) / EM + around, h),
    h,
    drop: ((widest("height") - widest("depth")) * size) / EM / 2,
    texts,
  };
}

function leaving(now, next) {
  let k = 0;
  while (now.slice(k).some((item, i) => next[i] !== item)) k += 1;
  return k;
}

// The reach is how far past its box the queue draws in any step: a leaving item slides left, an
// entering one slides in from the right, and the queue at its longest runs past a shorter box.
const queue = {
  attach: null,
  measure(object, ctx) {
    const laid = laidQueue(object, ctx);
    const texts = [ctx.theme.text.body];
    if (laid === null) return { w: 0, h: 0, texts };
    const across = (count) => Math.max(count * laid.w + ctx.theme.spacing[1] * (count - 1), laid.h);
    const trace = ctx.traces[`${object.name}.items`];
    const changes = trace.slice(1).map((next, i) => [trace[i], next]);
    const slide = ctx.theme.spacing[4];
    const leaves = changes.some(([now, next]) => leaving(now, next) > 0);
    const enters = changes.some(([now, next]) => next.length > now.length - leaving(now, next));
    const w = across(ctx.values[`${object.name}.items`].length);
    const longest = Math.max(...trace.map((items) => across(items.length)));
    const reach = {
      left: leaves ? slide : 0,
      right: longest - w + (enters ? slide : 0),
      top: 0,
      bottom: 0,
    };
    return { w, h: laid.h, texts, reach };
  },
  draw(object, ctx) {
    const laid = laidQueue(object, ctx);
    if (laid === null) return failed(object);
    const { box, theme } = ctx;
    const name = object.name;
    const step = laid.w + theme.spacing[1];
    const slide = theme.spacing[4];
    const { now, next, fraction } = moment(`${name}.items`, ctx);
    const shown = [];
    if (fraction === 0) {
      now.forEach((item, i) => shown.push({ item, x: i * step, opacity: 1 }));
    } else {
      const k = leaving(now, next);
      const stay = now.length - k;
      now.slice(0, k).forEach((item, i) => {
        shown.push({ item, x: i * step - slide * fraction, opacity: 1 - fraction });
      });
      now.slice(k).forEach((item, j) => {
        shown.push({ item, x: mix((k + j) * step, j * step, fraction), opacity: 1 });
      });
      next.slice(stay).forEach((item, j) => {
        shown.push({ item, x: (stay + j) * step + slide * (1 - fraction), opacity: fraction });
      });
    }
    const scale = box.h / laid.h;
    const size = theme.text.body * scale;
    const records = [];
    const glyphs = [];
    const texts = [];
    const parts = [];
    shown.forEach(({ item, x, opacity }, n) => {
      const at = { x: box.x + x * scale, y: box.y, w: laid.w * scale, h: box.h };
      const corner = Math.min(theme.spacing[0] * scale, at.w / 2, at.h / 2);
      const outline = rounded(at.x, at.y, at.w, at.h, corner);
      records.push({ id: `${name}:item:${n}`, record: stroke(outline, "primary", opacity, true) });
      const text = laid.texts.get(item);
      const placed = {
        x: at.x + (at.w - (text.width * size) / EM) / 2,
        y: at.y + at.h / 2 + laid.drop * scale - (text.height * size) / EM,
        size,
        opacity,
      };
      glyphs.push(...lettering(text, `${name}:text`, glyphs.length, placed));
      texts.push(inkBox(text, placed));
      parts.push({ name: `${name}.${item}`, kind: "item", box: at });
    });
    const positions = { marks: textMarks(name, texts) };
    return empty({ records: [...records, ...glyphs], positions, parts });
  },
};

function framesOf(object) {
  const pairs = object.settings.names?.items ?? [];
  return new Map(pairs.map(({ items: [box, values] }) => [box.name, values.text]));
}

function laidStack(object, ctx) {
  const { theme } = ctx;
  const size = theme.text.body;
  const names = [...new Set(ctx.traces[`${object.name}.items`].flat())];
  const frames = framesOf(object);
  const typeset = (text) => ctx.glyphs.get({ label: text });
  const texts = new Map(names.map((name) => [name, typeset(drawnName(name))]));
  const held = names.filter((name) => frames.has(name));
  const values = new Map(held.map((name) => [name, typeset(frames.get(name))]));
  const results = [...texts.values(), ...values.values()];
  if (results.some((result) => Object.hasOwn(result, "error"))) return null;
  const widest = (key, from) => Math.max(0, ...from.map((result) => result[key]));
  const line = (from) => ((widest("height", from) + widest("depth", from)) * size) / EM;
  // The heaviest width leaves room for half of a highlight's heavier stroke on each side.
  const around = 2 * theme.spacing[1] + Math.max(...Object.values(theme.widths));
  const head = line([...texts.values()]);
  const body = values.size === 0 ? 0 : line([...values.values()]);
  const ascent = {
    text: widest("height", [...texts.values()]),
    value: widest("height", [...values.values()]),
  };
  const row = head + around;
  const h = row + (body === 0 ? 0 : theme.spacing[0] + body);
  return {
    w: Math.max((widest("width", results) * size) / EM + around, 3 * row),
    h,
    gap: theme.spacing[0],
    floor: theme.spacing[0],
    overhang: theme.spacing[1],
    pad: around / 2,
    head,
    body,
    ascent,
    texts,
    values,
  };
}

function pile(count, laid) {
  return count === 0 ? 0 : count * laid.h + (count - 1) * laid.gap;
}

// The box is as tall as the pile at its highest, so the floor holds still while boxes come and go;
// an entering box drops in from a slide above its place and a leaving one lifts a slide away.
const stack = {
  attach: null,
  measure(object, ctx) {
    const laid = laidStack(object, ctx);
    const texts = [ctx.theme.text.body];
    if (laid === null) return { w: 0, h: 0, texts };
    const trace = ctx.traces[`${object.name}.items`];
    const tallest = Math.max(...trace.map((items) => items.length));
    const moves = trace.length > 1;
    const reach = { left: 0, right: 0, top: moves ? ctx.theme.spacing[4] : 0, bottom: 0 };
    return {
      w: laid.w + 2 * laid.overhang,
      h: Math.max(pile(tallest, laid), laid.h) + laid.floor,
      texts,
      reach,
    };
  },
  draw(object, ctx) {
    const laid = laidStack(object, ctx);
    if (laid === null) return failed(object);
    const { box, theme } = ctx;
    const name = object.name;
    const scale = box.w / (laid.w + 2 * laid.overhang);
    const size = theme.text.body * scale;
    const slide = theme.spacing[4];
    const bottom = box.y + box.h - laid.floor * scale;
    const top = (i) => bottom - pile(i + 1, laid) * scale;
    const { now, next, fraction } = moment(`${name}.items`, ctx);
    const shown = [];
    if (fraction === 0) {
      now.forEach((item, i) => shown.push({ item, y: top(i), opacity: 1 }));
    } else {
      let k = 0;
      while (k < Math.min(now.length, next.length) && now[k] === next[k]) k += 1;
      now.slice(0, k).forEach((item, i) => shown.push({ item, y: top(i), opacity: 1 }));
      now.slice(k).forEach((item, j) => {
        const y = top(k + j) - slide * scale * fraction;
        shown.push({ item, y, opacity: 1 - fraction });
      });
      next.slice(k).forEach((item, j) => {
        const y = top(k + j) - slide * scale * (1 - fraction);
        shown.push({ item, y, opacity: fraction });
      });
    }
    const left = box.x + laid.overhang * scale;
    const floorY = box.y + box.h;
    const floor = [
      [box.x, floorY],
      [box.x + box.w, floorY],
    ];
    const records = [{ id: `${name}:floor`, record: stroke(floor, "muted", 1, false) }];
    const glyphs = [];
    const texts = [];
    const parts = [];
    const counts = { text: 0, value: 0 };
    // Each line's texts share one baseline, its tallest text's height under the line's top.
    const write = (result, line, role, lineTop, opacity) => {
      const placed = {
        x: left + (laid.w * scale - (result.width * size) / EM) / 2,
        y: lineTop + ((laid.ascent[line] - result.height) * size) / EM,
        size,
      };
      const records = glyphRecords(result, { ...placed, role, opacity, reveal: 1 });
      records.forEach(({ record }, n) => {
        glyphs.push({ id: `${name}:${line}:${counts[line] + n}`, record });
      });
      counts[line] += records.length;
      texts.push(inkBox(result, placed));
    };
    shown.forEach(({ item, y, opacity }, n) => {
      const at = { x: left, y, w: laid.w * scale, h: laid.h * scale };
      const corner = Math.min(theme.spacing[0] * scale, at.w / 2, at.h / 2);
      const outline = rounded(at.x, at.y, at.w, at.h, corner);
      records.push({ id: `${name}:item:${n}`, record: stroke(outline, "primary", opacity, true) });
      const pad = laid.pad * scale;
      const headTop = laid.body === 0 ? y + (at.h - laid.head * scale) / 2 : y + pad;
      write(laid.texts.get(item), "text", "primary", headTop, opacity);
      if (laid.values.has(item)) {
        const valuesTop = y + pad + (laid.head + theme.spacing[0]) * scale;
        write(laid.values.get(item), "value", "accent", valuesTop, opacity);
      }
      parts.push({ name: `${name}.${item}`, kind: "item", box: at });
    });
    const positions = { marks: textMarks(name, texts) };
    return empty({ records: [...records, ...glyphs], positions, parts });
  },
};

function written(item) {
  if (item.kind === "number") return String(item.value);
  return item.kind === "text" ? item.text : drawnName(item.name);
}

// Python's f"{value:g}", read off the value's exact binary digits: six significant digits rounded
// half to even, trailing zeros dropped, and an exponent below 1e-4 and from 1e6 up, where
// String(value) writes something else.
function general(value) {
  const sign = value < 0 || Object.is(value, -0) ? "-" : "";
  if (value === 0) return `${sign}0`;
  let whole = Math.abs(value);
  let places = 0;
  while (!Number.isInteger(whole)) {
    whole *= 2;
    places += 1;
  }
  const digits = (BigInt(whole) * 5n ** BigInt(places)).toString();
  let exponent = digits.length - 1 - places;
  let kept = BigInt(digits.slice(0, SIGNIFICANT).padEnd(SIGNIFICANT, "0"));
  const rest = digits.slice(SIGNIFICANT);
  const past = /[1-9]/.test(rest.slice(1));
  if (rest[0] > "5" || (rest[0] === "5" && (past || kept % 2n === 1n))) kept += 1n;
  if (kept === 10n ** BigInt(SIGNIFICANT)) {
    kept /= 10n;
    exponent += 1;
  }
  const mantissa = kept.toString().replace(/0+$/, "");
  if (exponent < -4 || exponent >= SIGNIFICANT) {
    const tail = mantissa.length > 1 ? `.${mantissa.slice(1)}` : "";
    const power = String(Math.abs(exponent)).padStart(2, "0");
    return `${sign}${mantissa[0]}${tail}e${exponent < 0 ? "-" : "+"}${power}`;
  }
  if (exponent < 0) return `${sign}0.${"0".repeat(-exponent - 1)}${mantissa}`;
  const head = mantissa.slice(0, exponent + 1).padEnd(exponent + 1, "0");
  const tail = mantissa.slice(exponent + 1);
  return `${sign}${head}${tail === "" ? "" : `.${tail}`}`;
}

function typeset(items, ctx, write = written) {
  const texts = items.map((item) => ctx.glyphs.get({ label: write(item) }));
  return texts.some((result) => Object.hasOwn(result, "error")) ? null : texts;
}

function laidArray(object, ctx) {
  const { theme } = ctx;
  const size = theme.text.body;
  const texts = typeset(object.settings.items.items, ctx);
  if (texts === null) return null;
  const widest = (key) => Math.max(...texts.map((result) => result[key]));
  // The heaviest width leaves room for half of a highlight's heavier stroke on each side.
  const around = 2 * theme.spacing[0] + Math.max(...Object.values(theme.widths));
  const h = ((widest("height") + widest("depth")) * size) / EM + around;
  return {
    cell: Math.max((widest("width") * size) / EM + around, h),
    h,
    drop: ((widest("height") - widest("depth")) * size) / EM / 2,
    texts,
  };
}

// One stroke runs cell by cell, retracing a shared wall or edge, so drawing it in fills the cells
// left to right and a fade never darkens a wall drawn twice.
function cellPath(left, top, cell, h, count) {
  const bottom = top + h;
  const points = [
    [left, bottom],
    [left, top],
  ];
  for (let i = 0; i < count; i += 1) {
    const [a, b] = [left + i * cell, left + (i + 1) * cell];
    points.push([b, top], [b, bottom], [a, bottom]);
    if (i + 1 < count) points.push([b, bottom], [b, top]);
  }
  return points;
}

const array = {
  attach: null,
  measure(object, ctx) {
    const laid = laidArray(object, ctx);
    const texts = [ctx.theme.text.body];
    if (laid === null) return { w: 0, h: 0, texts };
    return { w: laid.cell * laid.texts.length, h: laid.h, texts };
  },
  draw(object, ctx) {
    const laid = laidArray(object, ctx);
    if (laid === null) return failed(object);
    const { box, theme } = ctx;
    const name = object.name;
    const count = laid.texts.length;
    const scale = Math.min(box.w / (laid.cell * count), box.h / laid.h);
    const [cell, h] = [laid.cell * scale, laid.h * scale];
    const size = theme.text.body * scale;
    const path = cellPath(box.x, box.y, cell, h, count);
    const records = [{ id: `${name}:cells`, record: stroke(path, "primary", 1, false) }];
    const glyphs = [];
    const texts = [];
    const parts = [];
    laid.texts.forEach((text, i) => {
      const at = { x: box.x + i * cell, y: box.y, w: cell, h };
      const placed = {
        x: at.x + (at.w - (text.width * size) / EM) / 2,
        y: at.y + at.h / 2 + laid.drop * scale - (text.height * size) / EM,
        size,
        opacity: 1,
      };
      glyphs.push(...lettering(text, `${name}:text`, glyphs.length, placed));
      texts.push(inkBox(text, placed));
      parts.push({ name: `${name}.${i}`, kind: "cell", box: at });
    });
    const positions = { marks: textMarks(name, texts) };
    return empty({ records: [...records, ...glyphs], positions, parts });
  },
};

function laidTable(object, ctx, write = written) {
  const { theme } = ctx;
  const size = theme.text.body;
  const rows = object.settings.items.items.map((row) => typeset(row.items, ctx, write));
  if (rows.some((row) => row === null)) return null;
  const all = rows.flat();
  const widest = (key) => Math.max(...all.map((result) => result[key]));
  const pad = Math.max(...Object.values(theme.widths));
  const columns = rows[0].map(
    (_, c) =>
      (Math.max(...rows.map((row) => row[c].width)) * size) / EM + 2 * theme.spacing[1] + pad,
  );
  return {
    columns,
    row: ((widest("height") + widest("depth")) * size) / EM + 2 * theme.spacing[0] + pad,
    drop: ((widest("height") - widest("depth")) * size) / EM / 2,
    rows,
  };
}

function rule(from, to, width, role) {
  return { ...stroke([from, to], role, 1, false), width };
}

const table = {
  attach: null,
  measure(object, ctx) {
    const laid = laidTable(object, ctx);
    const texts = [ctx.theme.text.body];
    if (laid === null) return { w: 0, h: 0, texts };
    const w = laid.columns.reduce((sum, each) => sum + each, 0);
    return { w, h: laid.row * laid.rows.length, texts };
  },
  draw(object, ctx) {
    const laid = laidTable(object, ctx);
    if (laid === null) return failed(object);
    const { box, theme } = ctx;
    const name = object.name;
    const across = laid.columns.reduce((sum, each) => sum + each, 0);
    const scale = Math.min(box.w / across, box.h / (laid.row * laid.rows.length));
    const [w, row] = [across * scale, laid.row * scale];
    const h = row * laid.rows.length;
    const size = theme.text.body * scale;
    const [left, top, right, bottom] = [box.x, box.y, box.x + w, box.y + h];
    const edges = laid.columns.reduce((at, each) => [...at, at.at(-1) + each * scale], [left]);
    const band = [
      [left, top],
      [right, top],
      [right, top + row],
      [left, top + row],
    ];
    const frame = [
      [left, top],
      [right, top],
      [right, bottom],
      [left, bottom],
    ];
    const header = { kind: "fill", points: band, role: "muted", opacity: RESTING };
    const records = [
      { id: `${name}:header`, record: header },
      { id: `${name}:frame`, record: stroke(frame, "primary", 1, true) },
      { id: `${name}:rule`, record: rule(band[3], band[2], "regular", "primary") },
    ];
    for (let r = 2; r < laid.rows.length; r += 1) {
      const line = rule([left, top + r * row], [right, top + r * row], "thin", "muted");
      records.push({ id: `${name}:row:${r}`, record: line });
    }
    for (const [c, x] of edges.slice(1, -1).entries()) {
      const line = rule([x, top], [x, bottom], "thin", "muted");
      records.push({ id: `${name}:column:${c}`, record: line });
    }
    const glyphs = [];
    const inked = [];
    const parts = [];
    laid.rows.forEach((texts, r) => {
      const y = top + r * row;
      texts.forEach((text, c) => {
        const placed = {
          x: (edges[c] + edges[c + 1] - (text.width * size) / EM) / 2,
          y: y + row / 2 + laid.drop * scale - (text.height * size) / EM,
          size,
          opacity: 1,
        };
        glyphs.push(...lettering(text, `${name}:text`, glyphs.length, placed));
        inked.push(inkBox(text, placed));
      });
      parts.push({ name: `${name}.${r}`, kind: "row", box: { x: left, y, w, h: row } });
    });
    const positions = { marks: textMarks(name, inked) };
    return empty({ records: [...records, ...glyphs], positions, parts });
  },
};

function laidGrid(object, ctx) {
  return laidTable(object, ctx, (item) => general(item.value));
}

const matrix_grid = {
  attach: null,
  measure(object, ctx) {
    const laid = laidGrid(object, ctx);
    const texts = [ctx.theme.text.body];
    if (laid === null) return { w: 0, h: 0, texts };
    const across = laid.columns.reduce((sum, each) => sum + each, 0);
    return { w: across + 2 * ctx.theme.spacing[0], h: laid.row * laid.rows.length, texts };
  },
  draw(object, ctx) {
    const laid = laidGrid(object, ctx);
    if (laid === null) return failed(object);
    const { box, theme } = ctx;
    const name = object.name;
    const across = laid.columns.reduce((sum, each) => sum + each, 0);
    const [gap, rows] = [theme.spacing[0], laid.rows.length];
    const scale = Math.min(box.w / (across + 2 * gap), box.h / (laid.row * rows));
    const [w, row, inset] = [(across + 2 * gap) * scale, laid.row * scale, gap * scale];
    const size = theme.text.body * scale;
    const [left, top, right, bottom] = [box.x, box.y, box.x + w, box.y + row * rows];
    const edges = laid.columns.reduce(
      (at, each) => [...at, at.at(-1) + each * scale],
      [left + inset],
    );
    const span = Object.hasOwn(object.settings, "range") ? object.settings.range : null;
    const records = [];
    const glyphs = [];
    const inked = [];
    const parts = [];
    laid.rows.forEach((texts, r) => {
      const y = top + r * row;
      texts.forEach((text, c) => {
        const at = { x: edges[c], y, w: edges[c + 1] - edges[c], h: row };
        if (span !== null) {
          const { value } = object.settings.items.items[r].items[c];
          const square = [
            [at.x, at.y],
            [at.x + at.w, at.y],
            [at.x + at.w, at.y + at.h],
            [at.x, at.y + at.h],
          ];
          const opacity = (value - span.low) / (span.high - span.low);
          records.push({
            id: `${name}:shade:${r}:${c}`,
            record: { kind: "fill", points: square, role: "muted", opacity },
          });
        }
        const placed = {
          x: at.x + (at.w - (text.width * size) / EM) / 2,
          y: y + row / 2 + laid.drop * scale - (text.height * size) / EM,
          size,
          opacity: 1,
        };
        glyphs.push(...lettering(text, `${name}:text`, glyphs.length, placed));
        inked.push(inkBox(text, placed));
        parts.push({ name: `${name}.${r}.${c}`, kind: "cell", box: at });
      });
    });
    const brackets = [
      [left + inset, left],
      [right - inset, right],
    ].map(([tip, spine]) => [
      [tip, top],
      [spine, top],
      [spine, bottom],
      [tip, bottom],
    ]);
    for (const [n, points] of brackets.entries()) {
      records.push({ id: `${name}:bracket:${n}`, record: stroke(points, "primary", 1, false) });
    }
    const positions = { marks: textMarks(name, inked) };
    return empty({ records: [...records, ...glyphs], positions, parts });
  },
};

// Children keep the order their edges are listed in. Each leaf takes the next slot along the row
// and each parent stands over the middle of its first and last child, so two subtrees never share
// a slot and two nodes on one level stand at least a slot apart.
function slotted(root, children) {
  const depth = new Map();
  const slot = new Map();
  let leaves = 0;
  const place = (name, level) => {
    if (depth.has(name)) return false;
    depth.set(name, level);
    const kids = children.get(name);
    if (kids.length === 0) {
      slot.set(name, leaves);
      leaves += 1;
      return true;
    }
    if (!kids.every((kid) => place(kid, level + 1))) return false;
    slot.set(name, (slot.get(kids[0]) + slot.get(kids.at(-1))) / 2);
    return true;
  };
  return place(root, 0) ? { depth, slot, leaves } : null;
}

// A level gap widens until every edge clears each node it does not end on; a wide fan's edge
// otherwise grazes the child beside the one it reaches. As a gap grows its edges turn upright, and
// two nodes on a level stand a slot apart, so the widening ends.
function levelled(nodes, edges, r, clearance, gap, widen) {
  const levels = Math.max(...nodes.map(({ depth }) => depth));
  const gaps = Array.from({ length: levels }, () => gap);
  const ys = () => gaps.reduce((at, each) => [...at, at.at(-1) + each], [r]);
  const grazed = () => {
    const y = ys();
    const centre = ({ x, depth }) => [x, y[depth]];
    for (const [parent, child] of edges) {
      const [a, b] = [centre(parent), centre(child)];
      for (const node of nodes) {
        if (node === parent || node === child) continue;
        if (node.depth !== parent.depth && node.depth !== child.depth) continue;
        if (apart(centre(node), a, b) <= r + clearance) return parent.depth;
      }
    }
    return -1;
  };
  for (let k = grazed(); k >= 0; k = grazed()) gaps[k] += widen;
  return ys();
}

function laidTree(object, ctx) {
  const { theme } = ctx;
  const names = object.settings.nodes.items.map((item) => item.name);
  const children = new Map(names.map((name) => [name, []]));
  for (const { items } of object.settings.edges.items) {
    const [a, b] = items.map((item) => item.name);
    if (items.length !== 2 || !children.has(a) || !children.has(b)) return null;
    children.get(a).push(b);
  }
  const laid = slotted(names[0], children);
  if (laid === null || laid.depth.size !== names.length) return null;
  const size = theme.text.body;
  const texts = new Map(names.map((name) => [name, ctx.glyphs.get({ label: drawnName(name) })]));
  if ([...texts.values()].some((result) => Object.hasOwn(result, "error"))) return null;
  const titled = Object.hasOwn(object.settings, "label");
  const caption = titled ? rendered(object.settings.label, {}, ctx.values) : null;
  const title = titled ? ctx.glyphs.get({ label: caption }) : null;
  if (titled && Object.hasOwn(title, "error")) return null;
  const widest = (key) => Math.max(...[...texts.values()].map((result) => result[key]));
  const [rise, fall] = [widest("height"), widest("depth")];
  const across = (Math.hypot(widest("width"), rise + fall) * size) / EM;
  const d = Math.max(across + theme.spacing[0] + theme.spacing[1], 2 * size);
  const pitch = d + theme.spacing[3];
  const order = [...names].sort(
    (a, b) => laid.depth.get(a) - laid.depth.get(b) || laid.slot.get(a) - laid.slot.get(b),
  );
  const nodes = order.map((name) => ({
    name,
    depth: laid.depth.get(name),
    x: d / 2 + laid.slot.get(name) * pitch,
    text: texts.get(name),
  }));
  const byName = new Map(nodes.map((node) => [node.name, node]));
  const edges = nodes.flatMap((node) =>
    children.get(node.name).map((kid) => [node, byName.get(kid)]),
  );
  const gap = d + theme.spacing[4];
  const ys = levelled(nodes, edges, d / 2, theme.spacing[0], gap, theme.spacing[2]);
  return {
    width: d + (laid.leaves - 1) * pitch,
    height: ys.at(-1) + d / 2,
    title: titled ? (title.width * size) / EM : 0,
    band: titled ? ((title.height + title.depth) * size) / EM + theme.spacing[3] : 0,
    r: d / 2,
    drop: ((rise - fall) * size) / EM / 2,
    nodes: nodes.map(({ name, x, depth, text }) => ({ name, x, y: ys[depth], text })),
    edges: edges.map(([parent, child]) => [parent.name, child.name]),
  };
}

function treeLayout(object, ctx) {
  if (!layouts.has(ctx.glyphs)) layouts.set(ctx.glyphs, new WeakMap());
  const scenes = layouts.get(ctx.glyphs);
  if (!scenes.has(object)) scenes.set(object, laidTree(object, ctx));
  return scenes.get(object);
}

// Nodes and edges are listed level by level from the root, so draw writes the names from the top
// down, and an edge is a straight stroke from its parent's ring to its child's.
const tree = {
  attach: null,
  measure(object, ctx) {
    const laid = treeLayout(object, ctx);
    const texts = [ctx.theme.text.body];
    if (laid === null) return { w: 0, h: 0, texts };
    return { w: Math.max(laid.width, laid.title), h: laid.height + laid.band, texts };
  },
  draw(object, ctx) {
    const laid = treeLayout(object, ctx);
    if (laid === null) return failed(object);
    const { box, theme } = ctx;
    const name = object.name;
    const tall = laid.height + laid.band;
    const scale = Math.min(box.w / Math.max(laid.width, laid.title), box.h / tall);
    const left = box.x + (box.w - laid.width * scale) / 2;
    const top = box.y + laid.band * scale + (box.h - tall * scale) / 2;
    const r = laid.r * scale;
    const centres = new Map(
      laid.nodes.map((node) => [node.name, [left + node.x * scale, top + node.y * scale]]),
    );
    const records = [];
    for (const [n, [a, b]] of laid.edges.entries()) {
      const [from, to] = [centres.get(a), centres.get(b)];
      const cut = leave(leave([from, to], from, r).reverse(), to, r).reverse();
      records.push({ id: `${name}:edge:${n}`, record: stroke(cut, "muted", 1, false) });
    }
    const { now, next, fraction } = moment(`${name}.visited`, ctx);
    const visited = new Set(now);
    const glyphs = [];
    const names = [];
    const points = {};
    const size = theme.text.body * scale;
    for (const node of laid.nodes) {
      const centre = centres.get(node.name);
      const disc = ring(centre, r);
      records.push({
        id: `${name}:fill:${node.name}`,
        record: { kind: "fill", points: disc, role: "muted", opacity: RESTING },
      });
      const lit = visited.has(node.name) ? 1 : next.includes(node.name) ? fraction : 0;
      records.push({
        id: `${name}:visit:${node.name}`,
        record: { kind: "fill", points: disc, role: "accent", opacity: VISITED * lit },
      });
      records.push({ id: `${name}:node:${node.name}`, record: stroke(disc, "primary", 1, true) });
      const { width, height } = node.text;
      const placed = {
        x: centre[0] - (width * size) / EM / 2,
        y: centre[1] + laid.drop * scale - (height * size) / EM,
        size,
        opacity: 1,
      };
      glyphs.push(...lettering(node.text, `${name}:text`, glyphs.length, placed));
      names.push(inkBox(node.text, placed));
      points[`${name}.${node.name}`] = centre;
    }
    const marks = textMarks(name, names);
    return empty({ records: [...records, ...glyphs], positions: { points, marks } });
  },
};

const COLUMN_LETTERS = "abcdefghij";
const SQUARE = 80;
const WALL = 0.85;
const ENDS = 0.35;
const HEAT = 0.75;
const KEY_STEPS = 16;
const MAP_TEXT = { S: "S", G: "G" };

export function cellName(r, c) {
  return `${COLUMN_LETTERS[c]}${r + 1}`;
}

function gridCells(object) {
  return object.settings.items.items.map((row) =>
    row.kind === "text"
      ? [...row.text].map((mark) => ({ mark, text: MAP_TEXT[mark] ?? null, value: null }))
      : row.items.map((item) => ({
          mark: null,
          text: item.kind === "number" ? general(item.value) : drawnName(item.name),
          value: item.kind === "number" ? item.value : null,
        })),
  );
}

function headers(object, key, ctx) {
  if (!Object.hasOwn(object.settings, key)) return [];
  return typeset(object.settings[key].items, ctx, (item) =>
    item.kind === "number" ? general(item.value) : drawnName(item.name),
  );
}

// Every length is at text size body; draw scales the whole board by one factor, so cells stay
// square and the text keeps the size the layout reports.
function laidBoard(object, ctx) {
  const { theme } = ctx;
  const size = theme.text.body;
  const cells = gridCells(object);
  const written = cells.flat().filter((cell) => cell.text !== null);
  const texts = typeset(
    written.map((cell) => ({ kind: "text", text: cell.text })),
    ctx,
  );
  const across = headers(object, "x", ctx);
  const down = headers(object, "y", ctx);
  const span = Object.hasOwn(object.settings, "range") ? object.settings.range : null;
  const ends = span === null ? [] : typeset([span.high, span.low].map(numbered), ctx);
  if ([texts, across, down, ends].some((each) => each === null)) return null;
  const em = (value) => (value * size) / EM;
  const all = [...texts, ...across, ...down, ...ends];
  const tallest = Math.max(EM, ...all.map((result) => result.height + result.depth));
  const pad = Math.max(...Object.values(theme.widths));
  const widest = Math.max(0, ...texts.map((result) => result.width));
  const cell = Math.max(SQUARE, em(widest) + 2 * theme.spacing[1] + pad, em(tallest) + pad);
  const band = across.length === 0 ? 0 : em(tallest) + 2 * theme.spacing[0];
  const deepest = Math.max(0, ...down.map((result) => result.width));
  const column = down.length === 0 ? 0 : em(deepest) + 2 * theme.spacing[1];
  const bar = theme.spacing[2];
  const key =
    span === null
      ? 0
      : theme.spacing[2] + bar + theme.spacing[0] + em(Math.max(...ends.map((r) => r.width)));
  return {
    cells,
    texts,
    across,
    down,
    ends,
    span,
    cell,
    band,
    column,
    bar,
    w: column + cells[0].length * cell + key,
    h: band + cells.length * cell,
  };
}

function numbered(value) {
  return { kind: "number", value };
}

function square(x, y, side) {
  return [
    [x, y],
    [x + side, y],
    [x + side, y + side],
    [x, y + side],
  ];
}

// A map row draws walls as filled squares and the start and goal as tinted cells holding S and G;
// a list row writes each cell's number or name. Visited cells stay tinted, and a ring just inside
// the cell edges marks the last one, gliding to the next while a visit runs, so it never crosses
// a cell's text.
const grid = {
  attach: null,
  measure(object, ctx) {
    const laid = laidBoard(object, ctx);
    const texts = [ctx.theme.text.body];
    if (laid === null) return { w: 0, h: 0, texts };
    return { w: laid.w, h: laid.h, texts };
  },
  draw(object, ctx) {
    const laid = laidBoard(object, ctx);
    if (laid === null) return failed(object);
    const { box, theme } = ctx;
    const name = object.name;
    const scale = Math.min(box.w / laid.w, box.h / laid.h);
    const size = theme.text.body * scale;
    const cell = laid.cell * scale;
    const rows = laid.cells.length;
    const columns = laid.cells[0].length;
    const x0 = box.x + (box.w - laid.w * scale) / 2;
    const y0 = box.y + (box.h - laid.h * scale) / 2;
    const left = x0 + laid.column * scale;
    const top = y0 + laid.band * scale;
    const [right, bottom] = [left + columns * cell, top + rows * cell];
    const corner = (r, c) => [left + c * cell, top + r * cell];
    const centre = (named) => {
      const r = Number(named.slice(1)) - 1;
      const c = COLUMN_LETTERS.indexOf(named[0]);
      const [x, y] = corner(r, c);
      return [x + cell / 2, y + cell / 2];
    };
    const records = [];
    const parts = [];
    laid.cells.forEach((row, r) =>
      row.forEach((each, c) => {
        const [x, y] = corner(r, c);
        const id = cellName(r, c);
        parts.push({ name: `${name}.${id}`, kind: "cell", box: { x, y, w: cell, h: cell } });
        if (laid.span !== null) {
          const { low, high } = laid.span;
          const opacity = (HEAT * (each.value - low)) / (high - low);
          const record = { kind: "fill", points: square(x, y, cell), role: "warning", opacity };
          records.push({ id: `${name}:shade:${id}`, record });
        }
        const tint = { "#": ["primary", WALL], S: ["highlight", ENDS], G: ["warning", ENDS] };
        if (Object.hasOwn(tint, each.mark)) {
          const [role, opacity] = tint[each.mark];
          const record = { kind: "fill", points: square(x, y, cell), role, opacity };
          records.push({ id: `${name}:mark:${id}`, record });
        }
      }),
    );
    const { now, next, fraction } = moment(`${name}.visited`, ctx);
    const visited = new Set(now);
    laid.cells.forEach((row, r) =>
      row.forEach((each, c) => {
        if (each.mark === "#") return;
        const id = cellName(r, c);
        const lit = visited.has(id) ? 1 : next.includes(id) ? fraction : 0;
        const [x, y] = corner(r, c);
        const record = {
          kind: "fill",
          points: square(x, y, cell),
          role: "accent",
          opacity: VISITED * lit,
        };
        records.push({ id: `${name}:visit:${id}`, record });
      }),
    );
    const frame = [
      [left, top],
      [right, top],
      [right, bottom],
      [left, bottom],
    ];
    records.push({ id: `${name}:frame`, record: stroke(frame, "primary", 1, true) });
    for (let r = 1; r < rows; r += 1) {
      const line = rule([left, top + r * cell], [right, top + r * cell], "thin", "muted");
      records.push({ id: `${name}:row:${r}`, record: line });
    }
    for (let c = 1; c < columns; c += 1) {
      const line = rule([left + c * cell, top], [left + c * cell, bottom], "thin", "muted");
      records.push({ id: `${name}:column:${c}`, record: line });
    }
    const keyLeft = right + theme.spacing[2] * scale;
    const bar = laid.bar * scale;
    if (laid.span !== null) {
      const slice = (bottom - top) / KEY_STEPS;
      for (let k = 0; k < KEY_STEPS; k += 1) {
        const y = bottom - (k + 1) * slice;
        const points = [
          [keyLeft, y],
          [keyLeft + bar, y],
          [keyLeft + bar, y + slice],
          [keyLeft, y + slice],
        ];
        const opacity = (HEAT * (k + 0.5)) / KEY_STEPS;
        const record = { kind: "fill", points, role: "warning", opacity };
        records.push({ id: `${name}:key:${k}`, record });
      }
      const edge = [
        [keyLeft, top],
        [keyLeft + bar, top],
        [keyLeft + bar, bottom],
        [keyLeft, bottom],
      ];
      records.push({ id: `${name}:keyframe`, record: stroke(edge, "muted", 1, true) });
    }
    const glyphs = [];
    const inked = [];
    const write = (text, x, y) => {
      const placed = { x, y, size, opacity: 1 };
      glyphs.push(...lettering(text, `${name}:text`, glyphs.length, placed));
      inked.push(inkBox(text, placed));
    };
    const middle = (text, cx, cy) =>
      write(
        text,
        cx - (text.width * size) / EM / 2,
        cy - ((text.height + text.depth) * size) / EM / 2,
      );
    laid.across.forEach((text, c) =>
      middle(text, left + (c + 0.5) * cell, y0 + (laid.band * scale) / 2),
    );
    laid.down.forEach((text, r) =>
      middle(text, x0 + (laid.column * scale) / 2, top + (r + 0.5) * cell),
    );
    let n = 0;
    laid.cells.forEach((row, r) =>
      row.forEach((each, c) => {
        if (each.text === null) return;
        const [x, y] = corner(r, c);
        middle(laid.texts[n], x + cell / 2, y + cell / 2);
        n += 1;
      }),
    );
    if (laid.span !== null) {
      const [high, low] = laid.ends;
      const at = keyLeft + bar + theme.spacing[0] * scale;
      write(high, at, top);
      write(low, at, bottom - ((low.height + low.depth) * size) / EM);
    }
    const last = now.at(-1);
    const coming = next.length > now.length ? next.at(-1) : null;
    if (last !== undefined || coming !== null) {
      const [from, to] = [last ?? coming, coming ?? last];
      const [ax, ay] = centre(from);
      const [bx, by] = centre(to);
      const t = coming === null ? 1 : fraction;
      const at = [mix(ax, bx, t), mix(ay, by, t)];
      const inset = theme.spacing[0] / 2 + theme.widths.bold / 2;
      const side = cell - 2 * inset;
      const ring = rounded(at[0] - side / 2, at[1] - side / 2, side, side, theme.spacing[0]);
      const opacity = last === undefined ? fraction : 1;
      const record = { ...stroke(ring, "accent", opacity, true), width: "bold" };
      records.push({ id: `${name}:marker`, record });
    }
    const positions = { marks: textMarks(name, inked) };
    return empty({ records: [...records, ...glyphs], positions, parts });
  },
};

// A phrase over WRAP characters breaks at the space nearest its middle, so a caption is about half
// as wide as its text and four fit in a row across the stage.
export function phraseLines(text) {
  if (text.length <= WRAP) return [text];
  const middle = (text.length - 1) / 2;
  let best = -1;
  for (let i = 0; i < text.length; i += 1) {
    if (text[i] === " " && (best < 0 || Math.abs(i - middle) < Math.abs(best - middle))) best = i;
  }
  return best < 0 ? [text] : [text.slice(0, best), text.slice(best + 1)];
}

// A date keeps the six significant digits of general() but no exponent, so 66 million years ago is
// written -66000000 where general() and the checker's messages write -6.6e+07.
function captions(object, ctx, size) {
  const em = size / EM;
  const events = object.settings.items.items.map(({ items: [date, what] }) => ({
    date: date.value,
    lines: [String(Number(date.value.toPrecision(SIGNIFICANT))), ...phraseLines(what.text)],
  }));
  const typeset = events.map(({ lines }) => lines.map((line) => ctx.glyphs.get({ label: line })));
  if (typeset.flat().some((result) => Object.hasOwn(result, "error"))) return null;
  return events.map(({ date }, i) => {
    const results = typeset[i];
    const tall = results.map((result) => (result.height + result.depth) * em);
    const h = tall.reduce((sum, each) => sum + each, 0) + LEADING * size * (tall.length - 1);
    return { date, results, tall, w: Math.max(...results.map((result) => result.width * em)), h };
  });
}

// Captions in one row keep their order: each sits centred over its mark when it can, a forward
// pass pushes it right of the one before and a backward pass pulls it left of the one after.
function spread(row, low, high, apart) {
  const lefts = [];
  row.forEach(({ at, w }, k) => {
    const floor = k === 0 ? low : lefts[k - 1] + row[k - 1].w + apart;
    lefts.push(Math.max(at - w / 2, floor));
  });
  for (let k = row.length - 1; k >= 0; k -= 1) {
    const ceiling = k === row.length - 1 ? high : lefts[k + 1] - apart;
    lefts[k] = Math.min(lefts[k], ceiling - row[k].w);
  }
  return lefts;
}

function rowFit(row, width, apart) {
  return (width - apart * (row.length - 1)) / row.reduce((sum, { w }) => sum + w, 0);
}

// Marks stand as far apart as their dates, so stems lean wherever spread() slid a caption aside;
// both ends of every stem run in date order, so no two stems cross. dressed() scales stroke
// progress by the drawn dial, so the line's tip reaches a mark once drawn passes the mark's share
// of the line's path, and the whole event shows there, its stem's progress divided by drawn. The
// block is paced, since dressed() would otherwise keep only the first ceil(drawn * glyphs) glyphs
// and write the captions behind the line.
const timeline = {
  attach: null,
  paced: true,
  measure(object, ctx) {
    const { theme } = ctx;
    const laid = captions(object, ctx, theme.text.small);
    const deepest = laid === null ? 0 : Math.max(...laid.map(({ h }) => h));
    return { w: 0, h: 0, texts: [theme.text.small], tall: 2 * (theme.spacing[3] + deepest) };
  },
  draw(object, ctx) {
    const { box, theme } = ctx;
    const name = object.name;
    const apart = theme.spacing[2] * ctx.zoom;
    const natural = captions(object, ctx, theme.text.small * ctx.zoom);
    if (natural === null) return failed(object);
    const rows = [0, 1].map((side) => natural.filter((_, i) => i % 2 === side));
    const fit = Math.min(1, ...rows.map((row) => rowFit(row, box.w, apart)));
    const size = theme.text.small * ctx.zoom * fit;
    const laid = fit === 1 ? natural : captions(object, ctx, size);
    const em = size / EM;
    const gap = theme.spacing[0] * ctx.zoom;
    const head = theme.spacing[1] * ctx.zoom;
    const deepest = Math.max(...laid.map(({ h }) => h));
    const y = box.y + box.h / 2;
    const reach = Math.max(2 * gap, box.h / 2 - deepest);
    const [left, right] = [box.x, box.x + box.w];
    const ends = [
      Math.max(theme.spacing[3] * ctx.zoom, laid[0].w / 2),
      Math.max(theme.spacing[3] * ctx.zoom + head, laid.at(-1).w / 2),
    ];
    const [first, last] = [laid[0].date, laid.at(-1).date];
    const span = right - ends[1] - (left + ends[0]);
    const marks = laid.map(({ date }) => left + ends[0] + (span * (date - first)) / (last - first));
    const line = [
      [left, y],
      [right, y],
      [right - head, y - HEAD * head],
      [right, y],
      [right - head, y + HEAD * head],
    ];
    const length = line
      .slice(1)
      .reduce((sum, [x, y], k) => sum + Math.hypot(x - line[k][0], y - line[k][1]), 0);
    const records = [{ id: `${name}:line`, record: stroke(line, "muted", 1, false) }];
    const placed = new Array(laid.length);
    for (const side of [0, 1]) {
      const order = laid.map((_, i) => i).filter((i) => i % 2 === side);
      const row = order.map((i) => ({ at: marks[i], w: laid[i].w }));
      spread(row, left, right, apart).forEach((x, k) => {
        const i = order[k];
        const top = side === 0 ? y - reach - laid[i].h : y + reach;
        placed[i] = { x, y: top };
      });
    }
    const drawn = ctx.values[`${name}.drawn`] ?? 1;
    const texts = [];
    laid.forEach(({ results, tall, w, h }, i) => {
      const shown = drawn >= (marks[i] - left) / length;
      const { x, y: top } = placed[i];
      const above = i % 2 === 0;
      const inset = Math.min(gap, w / 2);
      const foot = Math.min(Math.max(marks[i], x + inset), x + w - inset);
      const stem = [
        [marks[i], y],
        [foot, above ? top + h + gap : top - gap],
      ];
      const leaned = { ...stroke(stem, "muted", 1, false), width: "thin" };
      const opacity = shown ? 1 : 0;
      const progress = shown ? 1 / drawn : 0;
      const dot = { kind: "dot", at: [marks[i], y], size: MARK, role: "accent", opacity };
      records.push(
        { id: `${name}:stem:${i}`, record: { ...leaned, progress } },
        { id: `${name}:mark:${i}`, record: dot },
      );
      let level = top;
      results.forEach((result, n) => {
        const at = { x: x + (w - result.width * em) / 2, y: level, size };
        const role = n === 0 ? "accent" : "primary";
        glyphRecords(result, { ...at, role, opacity, reveal: 1 }).forEach(({ record }, k) => {
          records.push({ id: `${name}:event:${i}:${n}:${k}`, record });
        });
        texts.push(inkBox(result, at));
        level += tall[n] + LEADING * size;
      });
    });
    const width = theme.widths.regular;
    const ruled = { x: left, y: y - width / 2, w: right - left, h: width };
    const positions = { marks: { [name]: { lines: [ruled], numerals: texts } } };
    return empty({ records, positions });
  },
};

function reading(item, values) {
  return item.kind === "ref" ? values[item.name] : item.value;
}

// The widest a value is ever written: the checker keeps every value under 100 in size, and
// shownValue() writes two decimals below 10 and one from there.
const WIDEST = ["-8.88", "-88.8"];

export function shownValue(value) {
  const places = Math.abs(value) < 10 ? 2 : Math.abs(value) < 100 ? 1 : 0;
  const fixed = value.toFixed(places);
  const text = places === 0 ? fixed : fixed.replace(/\.?0+$/, "");
  return text === "-0" ? "0" : text;
}

// Hidden layers pass their weighted sums through relu; the output layer shows its plain sum, so a
// negative answer can still be read off the last node.
export function forwardPass(object, values) {
  const { nodes, x, edges } = object.settings;
  const layers = [x.items.map((item) => reading(item, values))];
  const last = nodes.items.length - 1;
  edges.items.forEach((layer, k) => {
    const before = layers[k];
    const sums = layer.items.map((into) =>
      into.items.reduce((sum, weight, i) => sum + reading(weight, values) * before[i], 0),
    );
    layers.push(k + 1 === last ? sums : sums.map((sum) => Math.max(sum, 0)));
  });
  return layers;
}

function laidNetwork(object, ctx) {
  const { theme } = ctx;
  const size = theme.text.body * ctx.zoom;
  const results = WIDEST.map((label) => ctx.glyphs.get({ label }));
  if (results.some((result) => Object.hasOwn(result, "error"))) return null;
  const widest = Math.max(...results.map((result) => result.width)) * (size / EM);
  const tallest = Math.max(...results.map((result) => result.height + result.depth));
  const d = Math.max(widest + 2 * theme.spacing[1] * ctx.zoom, (tallest * size) / EM);
  const counts = object.settings.nodes.items.map((item) => item.value);
  const across = 2.5 * d;
  const down = theme.spacing[2] * ctx.zoom;
  const most = Math.max(...counts);
  // The heaviest width leaves room for half of a highlight's heavier stroke round each ring.
  const pad = Math.max(...Object.values(theme.widths)) / 2;
  return {
    pad,
    d,
    size,
    counts,
    across,
    down,
    w: counts.length * d + (counts.length - 1) * across,
    h: most * d + (most - 1) * down,
  };
}

function edgeWidth(weight, largest) {
  const share = largest === 0 ? 0 : Math.abs(weight) / largest;
  return share < 1 / 3 ? "thin" : share < 2 / 3 ? "regular" : "bold";
}

function edgeRole(weight) {
  return weight > 0 ? "accent" : weight < 0 ? "warning" : "muted";
}

// The widest edge is the largest weight the network can ever hold, a dial's whole range included,
// so turning one weight thickens its edge against the same scale the fixed ones are drawn on.
function largestWeight(object, ctx) {
  const sizes = object.settings.edges.items.flatMap((layer) =>
    layer.items.flatMap((into) =>
      into.items.map((weight) => {
        if (weight.kind !== "ref") return Math.abs(weight.value);
        const { low, high } = ctx.dials[weight.name];
        return Math.max(Math.abs(low), Math.abs(high));
      }),
    ),
  );
  return Math.max(...sizes);
}

// count is how many layers past the input have their values; between two whole counts a signal
// rides each edge into the next layer, as far along it as the count has come.
const neural_network = {
  attach: null,
  measure(object, ctx) {
    const laid = laidNetwork(object, { ...ctx, zoom: 1 });
    const texts = [ctx.theme.text.body];
    if (laid === null) return { w: 0, h: 0, texts };
    return { w: laid.w + 2 * laid.pad, h: laid.h + 2 * laid.pad, texts };
  },
  draw(object, ctx) {
    const natural = laidNetwork(object, { ...ctx, zoom: 1 });
    if (natural === null) return failed(object);
    const { box, theme } = ctx;
    const name = object.name;
    const pad = natural.pad;
    const scale = Math.min((box.w - 2 * pad) / natural.w, (box.h - 2 * pad) / natural.h);
    const laid = laidNetwork(object, { ...ctx, zoom: scale });
    const left = box.x + (box.w - laid.w) / 2;
    const top = box.y + (box.h - laid.h) / 2;
    const r = laid.d / 2;
    const centres = laid.counts.map((count, l) => {
      const column = left + r + l * (laid.d + laid.across);
      const tall = count * laid.d + (count - 1) * laid.down;
      const first = top + (laid.h - tall) / 2 + r;
      return Array.from({ length: count }, (_, j) => [column, first + j * (laid.d + laid.down)]);
    });
    const layers = forwardPass(object, ctx.values);
    if (!layers.flat().every(Number.isFinite)) return failed(object);
    const { count } = object.settings;
    const reached = count === undefined ? laid.counts.length - 1 : reading(count, ctx.values);
    const largest = largestWeight(object, ctx);
    const records = [];
    const signals = [];
    object.settings.edges.items.forEach((layer, k) => {
      const riding = reached - k;
      layer.items.forEach((into, j) => {
        into.items.forEach((item, i) => {
          const weight = reading(item, ctx.values);
          const [from, to] = [centres[k][i], centres[k + 1][j]];
          const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
          const [ux, uy] = [(to[0] - from[0]) / length, (to[1] - from[1]) / length];
          const start = [from[0] + ux * r, from[1] + uy * r];
          const end = [to[0] - ux * r, to[1] - uy * r];
          const edge = {
            ...stroke([start, end], edgeRole(weight), 1, false),
            width: edgeWidth(weight, largest),
          };
          records.push({ id: `${name}:edge:${k}:${j}:${i}`, record: edge });
          if (riding <= 0 || riding >= 1) return;
          const at = [mix(start[0], end[0], riding), mix(start[1], end[1], riding)];
          const dot = { kind: "dot", at, size: "regular", role: "highlight", opacity: 1 };
          signals.push({ id: `${name}:signal:${k}:${j}:${i}`, record: dot });
        });
      });
    });
    const glyphs = [];
    const texts = [];
    const parts = [];
    centres.forEach((column, l) => {
      column.forEach((centre, j) => {
        const disc = ring(centre, r);
        records.push(
          {
            id: `${name}:fill:${l}:${j}`,
            record: { kind: "fill", points: disc, role: "muted", opacity: RESTING },
          },
          { id: `${name}:node:${l}:${j}`, record: stroke(disc, "primary", 1, true) },
        );
        parts.push({
          name: `${name}.${l}.${j}`,
          kind: "node",
          box: { x: centre[0] - r, y: centre[1] - r, w: 2 * r, h: 2 * r },
        });
        if (l > reached) return;
        const result = ctx.glyphs.get({ label: shownValue(layers[l][j]) });
        if (Object.hasOwn(result, "error")) return;
        const placed = {
          x: centre[0] - (result.width * laid.size) / EM / 2,
          y: centre[1] - ((result.height + result.depth) * laid.size) / EM / 2,
          size: laid.size,
          opacity: 1,
        };
        glyphs.push(...lettering(result, `${name}:value:${l}:${j}`, 0, placed));
        texts.push(inkBox(result, placed));
      });
    });
    const positions = { marks: textMarks(name, texts) };
    return empty({ records: [...records, ...glyphs, ...signals], positions, parts });
  },
};

const HUES = ["accent", "warning", "primary", "muted"];
const STRATUM = 0.4;
const ROUND = 64;

function strata(object) {
  return object.settings.items.items.map((item) => {
    const [word, ...rest] = item.kind === "tuple" ? item.items : [item];
    return {
      layer: word.name,
      thick: rest.find((part) => part.kind === "number")?.value ?? null,
      note: rest.find((part) => part.kind === "text")?.text ?? null,
    };
  });
}

function rim([cx, cy], r, turning = 1) {
  return Array.from({ length: ROUND + 1 }, (_, k) => {
    const turn = (turning * 2 * Math.PI * k) / ROUND;
    return [cx + r * Math.sin(turn), cy - r * Math.cos(turn)];
  });
}

function edged(points, width, role, opacity = 1) {
  return { kind: "stroke", points, width, role, opacity, progress: 1, closed: false };
}

function rectangle(x, y, w, h) {
  return [
    [x, y],
    [x + w, y],
    [x + w, y + h],
    [x, y + h],
    [x, y],
  ];
}

// A row is a layer's name, its note after it, or both; each part keeps its own ink box.
function strataRows(layers, ctx, size) {
  const em = size / EM;
  const typeset = (text) => (text === null ? null : ctx.glyphs.get({ label: text }));
  const names = layers.map(({ layer }) => typeset(drawnName(layer)));
  const notes = layers.map(({ note }) => typeset(note));
  if ([...names, ...notes].some((result) => result !== null && Object.hasOwn(result, "error"))) {
    return null;
  }
  const extent = (result) =>
    result === null
      ? { w: 0, h: 0 }
      : { w: result.width * em, h: (result.height + result.depth) * em };
  return layers.map((_, i) => ({
    name: names[i],
    note: notes[i],
    named: extent(names[i]),
    noted: extent(notes[i]),
  }));
}

function rowWidth(row, outside, gap) {
  const parts = [outside ? row.named.w : 0, row.noted.w].filter((w) => w > 0);
  return parts.reduce((sum, w) => sum + w, 0) + gap * Math.max(0, parts.length - 1);
}

function rowHeight(row, outside) {
  return Math.max(outside ? row.named.h : 0, row.noted.h);
}

// Layers run from the first listed down, or for rings from the outside in, each as thick as its
// share of the thicknesses given, or all alike. A band holds its name centred inside it when the
// name fits with spacing[0] all round; a band's note, and the name of a band too thin or narrow
// for it, sit in a column right of the stack at the band's middle, spread apart where neighbours
// would touch, and a name sent there has a short line back to its band. Rings list every name and
// note down a column to their right, each joined by a line from the middle of its ring that runs
// straight out from the centre, so no two lines cross; that line crosses the shading of every ring
// outside its own, where a muted line vanishes on the muted and primary shades, so it is inked in
// primary. The box's foot is left empty for the caption the label solver places below it.
function laidStrata(object, ctx) {
  const { box, theme } = ctx;
  const layers = strata(object);
  const size = theme.text.small * ctx.zoom;
  const rows = strataRows(layers, ctx, size);
  if (rows === null) return null;
  const pad = theme.spacing[0] * ctx.zoom;
  const gap = theme.spacing[1] * ctx.zoom;
  const tall = box.h - theme.spacing[2] * ctx.zoom;
  const given = layers.every(({ thick }) => thick !== null);
  const total = given ? layers.reduce((sum, { thick }) => sum + thick, 0) : layers.length;
  const shares = layers.map(({ thick }) => (given ? thick / total : 1 / layers.length));
  if (tall <= 0 || !shares.every((share) => share > 0)) return null;
  const rings = object.settings.value?.text === "rings";
  return rings
    ? laidRings({ box, rows, shares, size, pad, gap, tall, lead: theme.spacing[3] * ctx.zoom })
    : laidBands({ box, rows, shares, size, pad, gap, tall, lead: theme.spacing[2] * ctx.zoom });
}

function laidBands({ box, rows, shares, size, pad, gap, tall, lead }) {
  let before = 0;
  const bands = shares.map((share) => {
    const top = box.y + before * tall;
    before += share;
    return { top, h: share * tall };
  });
  let outside = rows.map((row, i) => row.named.h + 2 * pad > bands[i].h);
  let wide = box.w;
  for (let round = 0; round < 2; round += 1) {
    const column = Math.max(0, ...rows.map((row, i) => rowWidth(row, outside[i], gap)));
    wide = column > 0 ? box.w - column - lead : box.w;
    outside = rows.map((row, i) => outside[i] || row.named.w + 2 * pad > wide);
  }
  if (wide <= 2 * pad) return null;
  const listed = rows.map((_, i) => i).filter((i) => outside[i] || rows[i].note !== null);
  const middles = bands.map(({ top, h }) => top + h / 2);
  const column = listed.map((i) => ({ at: middles[i], w: rowHeight(rows[i], outside[i]) }));
  const tops = spread(column, box.y, box.y + tall, pad);
  const right = box.x + wide;
  const placed = rows.map((row, i) => {
    const band = bands[i];
    const k = listed.indexOf(i);
    const name = outside[i]
      ? null
      : { x: box.x + (wide - row.named.w) / 2, y: middles[i] - row.named.h / 2 };
    if (k < 0) return { name, note: null, leader: null };
    const h = column[k].w;
    const y = tops[k] + h / 2;
    let x = right + lead;
    const said = outside[i] ? { x, y: y - row.named.h / 2 } : name;
    if (outside[i]) x += row.named.w + gap;
    const note = row.note === null ? null : { x, y: y - row.noted.h / 2 };
    const off = y < band.top + pad || y > band.top + band.h - pad;
    const leader =
      outside[i] || off
        ? [
            [right, middles[i]],
            [right + lead - pad, y],
          ]
        : null;
    return { name: said, note, leader };
  });
  const shapes = bands.map(({ top, h }) => rectangle(box.x, top, wide, h));
  const lines = [
    rectangle(box.x, box.y, wide, tall),
    ...bands.slice(1).map(({ top }) => [
      [box.x, top],
      [right, top],
    ]),
  ];
  const parts = bands.map(({ top, h }) => ({ x: box.x, y: top, w: wide, h }));
  const rims = shapes.map((shape) => [shape]);
  return { rows, size, placed, fills: shapes, lines, rims, parts, leading: "muted" };
}

function laidRings({ box, rows, shares, size, pad, gap, tall, lead }) {
  const column = Math.max(...rows.map((row) => rowWidth(row, true, gap)));
  const r = Math.min((box.w - column - lead) / 2, tall / 2);
  if (r <= pad) return null;
  const left = box.x + (box.w - (2 * r + lead + column)) / 2;
  const centre = [left + r, box.y + tall / 2];
  const radii = [r];
  shares.forEach((share) => radii.push(Math.max(0, radii.at(-1) - share * r)));
  const heights = rows.map((row) => rowHeight(row, true));
  const inked = heights.reduce((sum, h) => sum + h, 0);
  const apart = Math.max(0, Math.min(gap, (tall - inked) / Math.max(1, rows.length - 1)));
  let level = centre[1] - (inked + apart * (rows.length - 1)) / 2;
  const x = centre[0] + r + lead;
  const placed = rows.map((row, i) => {
    const y = level + heights[i] / 2;
    level += heights[i] + apart;
    const end = [x - pad, y];
    const reach = Math.hypot(end[0] - centre[0], end[1] - centre[1]);
    const middle = (radii[i] + radii[i + 1]) / 2;
    const toward = [(end[0] - centre[0]) / reach, (end[1] - centre[1]) / reach];
    const from = [centre[0] + toward[0] * middle, centre[1] + toward[1] * middle];
    const note = row.note === null ? null : { x: x + row.named.w + gap, y: y - row.noted.h / 2 };
    return { name: { x, y: y - row.named.h / 2 }, note, leader: [from, end] };
  });
  const fills = shares.map((_, i) => {
    const outer = rim(centre, radii[i]);
    const inner = radii[i + 1] > 0 ? rim(centre, radii[i + 1], -1) : [];
    return [...outer, ...inner];
  });
  const circles = radii.slice(0, -1).map((radius) => rim(centre, radius));
  const rims = shares.map((_, i) => circles.slice(i, i + 2));
  const parts = radii.slice(0, -1).map((radius) => ({
    x: centre[0] - radius,
    y: centre[1] - radius,
    w: 2 * radius,
    h: 2 * radius,
  }));
  return { rows, size, placed, fills, lines: circles, rims, parts, leading: "primary" };
}

const layers = {
  attach: null,
  measure: (object, ctx) => ({ w: 0, h: 0, texts: [ctx.theme.text.small], aspect: 16 / 10 }),
  draw(object, ctx) {
    const laid = laidStrata(object, ctx);
    if (laid === null) return failed(object);
    const name = object.name;
    const { rows, size, placed } = laid;
    const records = laid.fills.map((points, i) => ({
      id: `${name}:fill:${i}`,
      record: { kind: "fill", points, role: HUES[i % HUES.length], opacity: STRATUM },
    }));
    laid.lines.forEach((points, i) => {
      records.push({ id: `${name}:line:${i}`, record: edged(points, "regular", "primary") });
    });
    placed.forEach(({ leader }, i) => {
      if (leader === null) return;
      records.push({ id: `${name}:leader:${i}`, record: edged(leader, "thin", laid.leading) });
      const dot = { kind: "dot", at: leader[0], size: "thin", role: "primary", opacity: 1 };
      records.push({ id: `${name}:anchor:${i}`, record: dot });
    });
    const { now, next, fraction } = moment(`${name}.visited`, ctx);
    const visited = new Set(now);
    const named = strata(object).map(({ layer }) => layer);
    named.forEach((layer, i) => {
      const lit = visited.has(layer) ? 1 : next.includes(layer) ? fraction : 0;
      laid.rims[i].forEach((points, n) => {
        const record = { ...edged(points, "bold", "highlight", lit > 0 ? 1 : 0), progress: lit };
        records.push({ id: `${name}:visit:${i}:${n}`, record });
      });
    });
    const glyphs = [];
    const texts = [];
    placed.forEach(({ name: said, note }, i) => {
      for (const [result, at, part] of [
        [rows[i].name, said, "name"],
        [rows[i].note, note, "note"],
      ]) {
        if (result === null || at === null) continue;
        const where = { x: at.x, y: at.y, size, opacity: 1 };
        const role = part === "name" ? "primary" : "muted";
        const run = glyphRecords(result, { ...where, role, reveal: 1 });
        run.forEach(({ record }, k) => glyphs.push({ id: `${name}:${part}:${i}:${k}`, record }));
        texts.push(inkBox(result, where));
      }
    });
    const parts = laid.parts.map((box, i) => ({ name: `${name}.${named[i]}`, kind: "layer", box }));
    const positions = { marks: textMarks(name, texts) };
    return empty({ records: [...records, ...glyphs], positions, parts });
  },
};

export const STRUCTURES = {
  layers,
  graph,
  queue,
  stack,
  array,
  table,
  matrix_grid,
  timeline,
  neural_network,
  tree,
  grid,
};
