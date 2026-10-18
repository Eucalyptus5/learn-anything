import { buildCode, buildLabel, buildMath } from "./mathml.mjs";

const IDENTITY = { sx: 1, sy: 1, tx: 0, ty: 0 };
const ARITY = { M: 2, L: 2, H: 1, V: 1, C: 6, S: 4, Q: 4, T: 2, Z: 0 };
const TOKEN = /[A-Za-z]|-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g;

class Unsupported extends Error {}

function refuse() {
  throw new Unsupported("unsupported");
}

function compose(outer, inner) {
  return {
    sx: outer.sx * inner.sx,
    sy: outer.sy * inner.sy,
    tx: outer.tx + outer.sx * inner.tx,
    ty: outer.ty + outer.sy * inner.ty,
  };
}

function apply(m, [x, y]) {
  return [m.tx + m.sx * x, m.ty + m.sy * y];
}

function numbers(text) {
  return (text ?? "")
    .trim()
    .split(/[\s,]+/)
    .filter((part) => part !== "")
    .map(Number);
}

function transformOf(text) {
  let matrix = IDENTITY;
  const source = (text ?? "").trim();
  const functions = /(\w+)\s*\(([^)]*)\)\s*/gy;
  let consumed = 0;
  for (const [all, name, args] of source.matchAll(functions)) {
    const [a, b] = numbers(args);
    if (name === "translate") matrix = compose(matrix, { sx: 1, sy: 1, tx: a, ty: b ?? 0 });
    else if (name === "scale") matrix = compose(matrix, { sx: a, sy: b ?? a, tx: 0, ty: 0 });
    else refuse();
    consumed += all.length;
  }
  if (consumed !== source.length) refuse();
  return matrix;
}

function viewport(adaptor, node) {
  const [vbx, vby, vbw, vbh] = numbers(adaptor.getAttribute(node, "viewBox"));
  const [x = 0] = numbers(adaptor.getAttribute(node, "x"));
  const [y = 0] = numbers(adaptor.getAttribute(node, "y"));
  const [w] = numbers(adaptor.getAttribute(node, "width"));
  const [h] = numbers(adaptor.getAttribute(node, "height"));
  const matrix = {
    sx: w / vbw,
    sy: h / vbh,
    tx: x - (vbx * w) / vbw,
    ty: y - (vby * h) / vbh,
  };
  return { matrix, box: [vbx, vby, vbx + vbw, vby + vbh] };
}

function points(d) {
  const tokens = d.match(TOKEN) ?? [];
  const commands = [];
  let at = 0;
  let command = null;
  let current = [0, 0];
  let start = [0, 0];
  while (at < tokens.length) {
    if (/[A-Za-z]/.test(tokens[at])) {
      command = tokens[at];
      at += 1;
      if (!Object.hasOwn(ARITY, command)) refuse();
    } else if (command === null || command === "Z") {
      refuse();
    }
    const args = tokens.slice(at, at + ARITY[command]).map(Number);
    if (args.length !== ARITY[command]) refuse();
    at += ARITY[command];
    if (command === "Z") {
      commands.push(["Z", []]);
      current = start;
      continue;
    }
    let full = args;
    if (command === "H") full = [args[0], current[1]];
    if (command === "V") full = [current[0], args[0]];
    const pairs = [];
    for (let i = 0; i < full.length; i += 2) pairs.push([full[i], full[i + 1]]);
    const letter = command === "H" || command === "V" ? "L" : command;
    commands.push([letter, pairs]);
    current = pairs.at(-1);
    if (command === "M") {
      start = current;
      command = "L";
    }
  }
  return commands;
}

function format(value) {
  const rounded = Math.round(value * 100) / 100;
  return String(rounded === 0 ? 0 : rounded);
}

function glyph(commands, place) {
  const { inner, outer, box, id } = place;
  if (id === null) refuse();
  const [x, y] = apply(outer, apply(inner, [0, 0]));
  const d = commands
    .map(([letter, pairs]) => {
      const moved = pairs.map((pair) => {
        let [px, py] = apply(inner, pair);
        if (box !== null) {
          px = Math.min(Math.max(px, box[0]), box[2]);
          py = Math.min(Math.max(py, box[1]), box[3]);
        }
        const [ax, ay] = apply(outer, [px, py]);
        return `${format(ax - x)} ${format(ay - y)}`;
      });
      return letter + moved.join(" ");
    })
    .join("");
  return { id, d, x, y };
}

function rectangle(adaptor, node) {
  const [x = 0] = numbers(adaptor.getAttribute(node, "x"));
  const [y = 0] = numbers(adaptor.getAttribute(node, "y"));
  const [w = 0] = numbers(adaptor.getAttribute(node, "width"));
  const [h = 0] = numbers(adaptor.getAttribute(node, "height"));
  return [
    ["M", [[x, y]]],
    ["L", [[x + w, y]]],
    ["L", [[x + w, y + h]]],
    ["L", [[x, y + h]]],
    ["Z", []],
  ];
}

function layout(adaptor, container) {
  const glyphs = [];
  let root = null;

  function walk(node, place) {
    const kind = adaptor.kind(node);
    if (kind.startsWith("#")) return;
    if (adaptor.getAttribute(node, "data-mml-node") === "merror") refuse();
    if (kind === "use") refuse();
    if (kind === "text") {
      if (adaptor.getAttribute(node, "data-id-align") == null) refuse();
      return;
    }
    const id = adaptor.getAttribute(node, "id");
    let here = { ...place, id: id == null || id === "" ? place.id : id };
    if (kind === "svg" && root === null) {
      root = numbers(adaptor.getAttribute(node, "viewBox"));
    } else if (kind === "svg") {
      const { matrix, box } = viewport(adaptor, node);
      const outer = compose(here.outer, compose(here.inner, matrix));
      here = { ...here, outer, inner: IDENTITY, box };
    }
    const own = transformOf(adaptor.getAttribute(node, "transform"));
    here = { ...here, inner: compose(here.inner, own) };
    if (kind === "path") {
      const d = adaptor.getAttribute(node, "d") ?? "";
      if (d.trim() !== "") glyphs.push(glyph(points(d), here));
      return;
    }
    if (kind === "rect") {
      glyphs.push(glyph(rectangle(adaptor, node), here));
      return;
    }
    for (const child of adaptor.childNodes(node)) walk(child, here);
  }

  walk(container, { inner: IDENTITY, outer: IDENTITY, box: null, id: null });
  const [, vby, vbw, vbh] = root;
  return { width: vbw, height: -vby, depth: vbh + vby, glyphs };
}

function built(input) {
  if (input === null || typeof input !== "object" || Array.isArray(input)) return null;
  if (Object.hasOwn(input, "kind")) return buildMath(input);
  if (Object.hasOwn(input, "label") && typeof input.label === "string") {
    return buildLabel(input.label);
  }
  if (Object.hasOwn(input, "code") && typeof input.code === "string") return buildCode(input.code);
  return null;
}

export function createTypeset(mathjax) {
  return (input) => {
    const source = built(input);
    if (source === null || !source.ok) return { error: "invalid" };
    try {
      return layout(mathjax.startup.adaptor, mathjax.mathml2svg(source.mathml));
    } catch (error) {
      if (error instanceof Unsupported || (error instanceof Error && "retry" in error)) {
        return { error: "unsupported" };
      }
      throw error;
    }
  };
}
