export const FUNCTIONS = Object.freeze(
  Object.fromEntries(
    [
      ["sin", 1, 1],
      ["cos", 1, 1],
      ["tan", 1, 1],
      ["asin", 1, 1],
      ["acos", 1, 1],
      ["atan", 1, 1],
      ["exp", 1, 1],
      ["log", 1, 1],
      ["sqrt", 1, 1],
      ["abs", 1, 1],
      ["sign", 1, 1],
      ["floor", 1, 1],
      ["ceil", 1, 1],
      ["round", 1, 1],
      ["atan2", 2, 2],
      ["clamp", 3, 3],
      ["min", 1, 8],
      ["max", 1, 8],
      ["sum", 1, 1],
      ["len", 1, 1],
      ["diff", 1, 1],
    ].map(([fn, least, most]) => [fn, Object.freeze([least, most])]),
  ),
);

const CONSTANTS = Object.freeze({ pi: Math.PI, e: Math.E });

const ONE = Object.freeze({
  sin: Math.sin,
  cos: Math.cos,
  tan: Math.tan,
  asin: Math.asin,
  acos: Math.acos,
  atan: Math.atan,
  exp: Math.exp,
  log: Math.log,
  sqrt: Math.sqrt,
  abs: Math.abs,
  floor: Math.floor,
  ceil: Math.ceil,
});

const ARITHMETIC = Object.freeze({
  "+": (a, b) => a + b,
  "-": (a, b) => a - b,
  "*": (a, b) => a * b,
  "/": (a, b) => (b === 0 ? fail("domain") : a / b),
  "^": (a, b) =>
    (a < 0 && Math.floor(b) !== b) || (a === 0 && b < 0) ? fail("domain") : a ** b,
});

const COMPARE = Object.freeze({
  "<": (a, b) => a < b,
  "<=": (a, b) => a <= b,
  ">": (a, b) => a > b,
  ">=": (a, b) => a >= b,
  "==": (a, b) => a === b,
  "!=": (a, b) => a !== b,
});

class Failure {
  constructor(kind) {
    this.kind = kind;
  }
}

function fail(kind) {
  throw new Failure(kind);
}

export class Budget {
  constructor(steps) {
    this.remaining = steps;
  }

  spend(n = 1) {
    this.remaining -= n;
    if (this.remaining < 0) fail("cap");
  }
}

function own(table, key) {
  return typeof key === "string" && Object.hasOwn(table, key);
}

function finite(value) {
  return Number.isFinite(value) ? value : fail("nonfinite");
}

function scalar(value) {
  return Array.isArray(value) ? fail("type") : value;
}

function list(value) {
  return Array.isArray(value) ? value : fail("type");
}

function bound(value) {
  if (typeof value === "number") return finite(value);
  if (!Array.isArray(value)) fail("type");
  return Array.from(value, (item) => (typeof item === "number" ? finite(item) : fail("type")));
}

function extreme(fn, items) {
  if (items.length === 0) fail("domain");
  let best = items[0];
  for (const item of items) if (fn === "min" ? item < best : item > best) best = item;
  return best;
}

function apply(fn, args, budget) {
  if (fn === "min" || fn === "max") {
    return extreme(fn, args.length === 1 ? list(args[0]) : args.map(scalar));
  }
  if (fn === "sum" || fn === "len" || fn === "diff") {
    const items = list(args[0]);
    budget.spend(items.length);
    if (fn === "len") return items.length;
    if (fn === "diff") return items.slice(1).map((item, i) => item - items[i]);
    let total = 0;
    for (const item of items) total += item;
    return total;
  }
  const values = args.map(scalar);
  const x = values[0];
  if (fn === "atan2") return Math.atan2(x, values[1]);
  if (fn === "clamp") {
    const [, low, high] = values;
    if (low > high) fail("domain");
    return Math.min(Math.max(x, low), high);
  }
  if (
    ((fn === "asin" || fn === "acos") && !(x >= -1 && x <= 1)) ||
    (fn === "log" && x <= 0) ||
    (fn === "sqrt" && x < 0)
  ) {
    fail("domain");
  }
  if (fn === "sign") return Number(x > 0) - Number(x < 0);
  if (fn === "round") return Math.floor(x + 0.5);
  return ONE[fn](x);
}

function walk(tree, env, budget) {
  budget.spend();
  if (tree === null || typeof tree !== "object" || Array.isArray(tree)) fail("invalid");
  switch (tree.kind) {
    case "num":
      if (typeof tree.value !== "number") fail("invalid");
      return finite(tree.value);
    case "name":
      if (typeof tree.id !== "string") fail("invalid");
      if (Object.hasOwn(env, tree.id)) return bound(env[tree.id]);
      return own(CONSTANTS, tree.id) ? CONSTANTS[tree.id] : fail("name");
    case "unary":
      if (tree.op !== "-") fail("invalid");
      return -scalar(walk(tree.arg, env, budget));
    case "binary":
    case "compare": {
      const table = tree.kind === "binary" ? ARITHMETIC : COMPARE;
      if (!own(table, tree.op)) fail("invalid");
      const left = scalar(walk(tree.left, env, budget));
      const right = scalar(walk(tree.right, env, budget));
      if (table === COMPARE) return table[tree.op](left, right) ? 1 : 0;
      return finite(table[tree.op](left, right));
    }
    case "index": {
      const items = list(walk(tree.target, env, budget));
      const at = scalar(walk(tree.at, env, budget));
      if (!(at >= 0 && at <= items.length - 1)) fail("index");
      const low = Math.floor(at);
      if (low === at) return items[low];
      return finite(items[low] + (items[low + 1] - items[low]) * (at - low));
    }
    case "tuple":
      if (!Array.isArray(tree.items) || tree.items.length < 2 || tree.items.length > 4) {
        fail("invalid");
      }
      return Array.from(tree.items, (item) => scalar(walk(item, env, budget)));
    case "call": {
      if (!own(FUNCTIONS, tree.fn) || !Array.isArray(tree.args)) fail("invalid");
      const [least, most] = FUNCTIONS[tree.fn];
      if (tree.args.length < least || tree.args.length > most) fail("invalid");
      const args = Array.from(tree.args, (arg) => walk(arg, env, budget));
      const result = apply(tree.fn, args, budget);
      if (Array.isArray(result)) result.forEach(finite);
      else finite(result);
      return result;
    }
    default:
      return fail("invalid");
  }
}

function settled(caught) {
  return { error: caught instanceof Failure ? caught.kind : "invalid" };
}

export function evaluate(tree, env, budget) {
  try {
    return walk(tree, env, budget);
  } catch (caught) {
    return settled(caught);
  }
}

export function iterate(start, step, count, env, budget, variable = "x") {
  try {
    const values = [scalar(bound(start))];
    for (let i = 1; i < count; i += 1) {
      const value = walk(step, { ...env, [variable]: values[values.length - 1] }, budget);
      if (Array.isArray(value)) fail("type");
      values.push(value);
    }
    return values;
  } catch (caught) {
    return settled(caught);
  }
}
