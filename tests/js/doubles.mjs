import { readFileSync } from "node:fs";

import { manualClock } from "../../client/motion/clock.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";

export { manualClock };

const EM = 1000;
const ADVANCE = 0.6 * EM;
const GLYPH = `M0 0H${ADVANCE}V${-EM}H0Z`;

const CHILDREN = {
  row: (node) => node.items,
  scripts: (node) => [node.base, node.sub, node.sup].filter((child) => child != null),
  frac: (node) => [node.num, node.den],
  sqrt: (node) => [node.body],
  accent: (node) => [node.body],
  matrix: (node) => node.rows.flat(),
  fence: (node) => [node.body],
};

const TEXT = {
  atom: (node) => node.text,
  symbol: () => "s",
  text: (node) => node.text,
  font: (node) => node.letter,
};

const NATURAL = { w: 240, h: 120, texts: [30] };
const ARROW = { w: 64, h: 0, texts: [] };

const ATTACH = { point: "on", tangent: "of", label: "on" };
const KINDS = Object.keys(
  JSON.parse(readFileSync(new URL("./fixtures/cards.json", import.meta.url), "utf8")).blocks,
);

export function fixedMeasure(sizes = {}) {
  return (object) =>
    structuredClone(sizes[object.kind] ?? (object.kind === "flow" ? ARROW : NATURAL));
}

export function standInBlocks(measure = fixedMeasure()) {
  return Object.fromEntries(
    KINDS.map((kind) => [
      kind,
      {
        attach: ATTACH[kind] ?? null,
        measure: (object, ctx) => measure(object, ctx.values),
        draw: () => ({ records: [], positions: {}, labels: [], dials: {} }),
      },
    ]),
  );
}

export function recordingSurface() {
  const records = new Map();
  const calls = [];
  return {
    records,
    calls,
    put(id, primitive) {
      calls.push(["put", id]);
      records.set(id, primitive);
    },
    drop(id) {
      calls.push(["drop", id]);
      records.delete(id);
    },
    present() {
      calls.push(["present"]);
    },
    scheme(name) {
      calls.push(["scheme", name]);
    },
  };
}

export function fixedTypeset() {
  return (input) => {
    if (input === null || typeof input !== "object" || Array.isArray(input)) {
      return { error: "invalid" };
    }
    const glyphs = [];
    let x = 0;
    let count = 0;
    function write(id, text) {
      for (const character of text) {
        if (character !== " ") glyphs.push({ id, d: GLYPH, x, y: 0 });
        x += ADVANCE;
      }
    }
    function walk(node) {
      const id = `t${count}`;
      count += 1;
      if (Object.hasOwn(TEXT, node.kind)) write(id, TEXT[node.kind](node));
      if (!Object.hasOwn(CHILDREN, node.kind)) return;
      for (const child of CHILDREN[node.kind](node)) walk(child);
    }
    if (Object.hasOwn(input, "label")) write("t0", input.label);
    else if (Object.hasOwn(input, "kind")) walk(input);
    else return { error: "invalid" };
    return { width: x, height: EM, depth: 0, glyphs };
  };
}

// Scene data as the check compiles it for a script whose one step draws, or writes, each object in
// turn; an object gives its name, kind and settings.
export function drawnScene(objects) {
  const props = ({ name, kind }) =>
    ["drawn", "opacity", "highlight", ...(kind === "axes" ? ["zoom"] : [])].map(
      (prop) => `${name}.${prop}`,
    );
  const full = objects.map((object, n) => ({
    region: "stage",
    major: object.kind === "scatter",
    pattern: null,
    line: n + 1,
    ...object,
    props: props(object),
  }));
  const dials = full.flatMap(({ name, props: names }) =>
    names.map((dial) => {
      const value = dial.endsWith(".opacity") ? 1 : 0;
      return { name: dial, value, low: 0, high: 1, by: null, live: false, owner: name };
    }),
  );
  const before = Object.fromEntries(dials.map(({ name, value }) => [name, value]));
  const after = { ...before, ...Object.fromEntries(full.map(({ name }) => [`${name}.drawn`, 1])) };
  const stages = full.map(({ name, kind }) => [
    {
      verb: kind === "label" ? "write" : "draw",
      family: "enter",
      targets: [name],
      moves: [{ dial: `${name}.drawn`, to: 1 }],
      flourish: false,
      fit: "theme",
      duration_s: 0.9,
      ease: "enter",
      steps: 1,
      line: full.length + 1,
    },
  ]);
  return {
    format: "motion/1",
    board: "full",
    regions: ["stage"],
    keep: [],
    dials,
    objects: full,
    steps: [{ n: 1, stages }],
    snapshots: [before, after],
    experimental: false,
    custom: [],
  };
}

export function creepingClock() {
  const callbacks = new Set();
  const clock = {
    at: 0,
    creep: false,
    now() {
      if (clock.creep) clock.at += 1;
      return clock.at;
    },
    onFrame(callback) {
      callbacks.add(callback);
      return () => callbacks.delete(callback);
    },
    run(ms) {
      clock.at += ms;
      for (const callback of [...callbacks]) callback(clock.at);
    },
  };
  return clock;
}

export function inkedBox(records) {
  const points = [];
  for (const { x, y, scale, d } of records) {
    let at = [0, 0];
    for (const [, command, args] of d.matchAll(/([MLHV])([^MLHVZ]*)/g)) {
      const [a, b] = args.trim().split(/[\s,]+/).map(Number);
      if (command === "H") at = [a, at[1]];
      else if (command === "V") at = [at[0], a];
      else at = [a, b];
      points.push([x + scale * at[0], y + scale * at[1]]);
    }
  }
  const [xs, ys] = [points.map(([x]) => x), points.map(([, y]) => y)];
  const [left, top] = [Math.min(...xs), Math.min(...ys)];
  return { x: left, y: top, w: Math.max(...xs) - left, h: Math.max(...ys) - top };
}

// A label solver that keeps the text boxes each object published to its last solve.
export function textReader(theme) {
  const solver = createLabelSolver({ theme });
  let texts = [];
  return {
    labels: {
      calls: solver.calls,
      solve(items, obstacles, lines) {
        texts = obstacles.filter(({ keep }) => keep === "text");
        return solver.solve(items, obstacles, lines);
      },
    },
    texts: (name) => texts.filter((each) => each.name === `${name}.numeral`).map(({ box }) => box),
  };
}

// The glyphs an object draws itself, not its caption's or a ghost's, read against the text boxes
// it published: how many lie in no box, and how far each box is from the ink of the glyphs in it.
export function textInk(name, records, boxes, slack = 1e-6) {
  const glyphs = [...records]
    .filter(([id, record]) => id.startsWith(`${name}:`) && record.kind === "glyph")
    .filter(([id]) => !id.startsWith(`${name}:label`) && !id.includes(":ghost:"))
    .map(([, record]) => inkedBox([record]));
  const holds = (box, ink) =>
    ink.x >= box.x - slack &&
    ink.y >= box.y - slack &&
    ink.x + ink.w <= box.x + box.w + slack &&
    ink.y + ink.h <= box.y + box.h + slack;
  const off = boxes.map((box) => {
    const own = glyphs.filter((ink) => holds(box, ink));
    if (own.length === 0) return Infinity;
    const left = Math.min(...own.map(({ x }) => x));
    const top = Math.min(...own.map(({ y }) => y));
    const right = Math.max(...own.map(({ x, w }) => x + w));
    const bottom = Math.max(...own.map(({ y, h }) => y + h));
    return Math.max(
      Math.abs(left - box.x),
      Math.abs(top - box.y),
      Math.abs(right - (box.x + box.w)),
      Math.abs(bottom - (box.y + box.h)),
    );
  });
  const stray = glyphs.filter((ink) => !boxes.some((box) => holds(box, ink))).length;
  return { glyphs: glyphs.length, stray, off };
}

// A scene shown at its last step with the real blocks, read for the text boxes one object published
// to the labels against the glyphs it drew.
export function shownTexts({ scene, name, theme, libs = {}, frame = 50 }) {
  const reader = textReader(theme);
  const surface = recordingSurface();
  const clock = manualClock(frame);
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme,
    labels: reader.labels,
    libs,
  });
  const loaded = runtime.load({ scene_id: name, version: 1, data: scene });
  if (loaded.outcome !== "fired") return { error: loaded };
  runtime.show(scene.steps.length);
  clock.advance(frame);
  const boxes = reader.texts(name);
  return { boxes, ...textInk(name, surface.records, boxes) };
}
