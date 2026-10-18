const mi = (code) => ({ element: "mi", text: code });
const upright = (code) => ({ element: "mi", text: code, attributes: { mathvariant: "normal" } });
const mo = (code) => ({ element: "mo", text: code });
const large = (code) => ({ element: "mo", text: code, attributes: { largeop: "true" } });
const space = (em) => ({ element: "mspace", text: "", attributes: { width: `${em}em` } });
const char = (point) => String.fromCodePoint(point);

export const SYMBOL_CODES = {
  alpha: mi(char(0x3b1)),
  beta: mi(char(0x3b2)),
  gamma: mi(char(0x3b3)),
  delta: mi(char(0x3b4)),
  epsilon: mi(char(0x3f5)),
  varepsilon: mi(char(0x3b5)),
  zeta: mi(char(0x3b6)),
  eta: mi(char(0x3b7)),
  theta: mi(char(0x3b8)),
  vartheta: mi(char(0x3d1)),
  iota: mi(char(0x3b9)),
  kappa: mi(char(0x3ba)),
  lambda: mi(char(0x3bb)),
  mu: mi(char(0x3bc)),
  nu: mi(char(0x3bd)),
  xi: mi(char(0x3be)),
  pi: mi(char(0x3c0)),
  varpi: mi(char(0x3d6)),
  rho: mi(char(0x3c1)),
  varrho: mi(char(0x3f1)),
  sigma: mi(char(0x3c3)),
  tau: mi(char(0x3c4)),
  upsilon: mi(char(0x3c5)),
  phi: mi(char(0x3d5)),
  varphi: mi(char(0x3c6)),
  chi: mi(char(0x3c7)),
  psi: mi(char(0x3c8)),
  omega: mi(char(0x3c9)),
  Gamma: upright(char(0x393)),
  Delta: upright(char(0x394)),
  Theta: upright(char(0x398)),
  Lambda: upright(char(0x39b)),
  Xi: upright(char(0x39e)),
  Pi: upright(char(0x3a0)),
  Sigma: upright(char(0x3a3)),
  Upsilon: upright(char(0x3a5)),
  Phi: upright(char(0x3a6)),
  Psi: upright(char(0x3a8)),
  Omega: upright(char(0x3a9)),
  cdot: mo(char(0x22c5)),
  times: mo(char(0xd7)),
  div: mo(char(0xf7)),
  pm: mo(char(0xb1)),
  mp: mo(char(0x2213)),
  leq: mo(char(0x2264)),
  geq: mo(char(0x2265)),
  neq: mo(char(0x2260)),
  approx: mo(char(0x2248)),
  equiv: mo(char(0x2261)),
  sim: mo(char(0x223c)),
  propto: mo(char(0x221d)),
  to: mo(char(0x2192)),
  rightarrow: mo(char(0x2192)),
  leftarrow: mo(char(0x2190)),
  Rightarrow: mo(char(0x21d2)),
  infty: mi(char(0x221e)),
  partial: mi(char(0x2202)),
  nabla: mi(char(0x2207)),
  in: mo(char(0x2208)),
  notin: mo(char(0x2209)),
  subset: mo(char(0x2282)),
  subseteq: mo(char(0x2286)),
  cup: mo(char(0x222a)),
  cap: mo(char(0x2229)),
  forall: mo(char(0x2200)),
  exists: mo(char(0x2203)),
  ldots: mo(char(0x2026)),
  cdots: mo(char(0x22ef)),
  mid: mo(char(0x2223)),
  sum: large(char(0x2211)),
  prod: large(char(0x220f)),
  int: large(char(0x222b)),
  oint: large(char(0x222e)),
  lim: upright("lim"),
  max: upright("max"),
  min: upright("min"),
  log: upright("log"),
  ln: upright("ln"),
  exp: upright("exp"),
  sin: upright("sin"),
  cos: upright("cos"),
  tan: upright("tan"),
  quad: space(1),
  ",": space(0.1667),
  ";": space(0.2778),
  "{": mo("{"),
  "}": mo("}"),
  "|": mo("|"),
};

export const ACCENT_CODES = {
  hat: char(0x5e),
  bar: char(0xaf),
  dot: char(0x2d9),
  ddot: char(0xa8),
  tilde: char(0x7e),
  vec: char(0x2192),
};

export const ENVIRONMENT_FENCES = { pmatrix: ["(", ")"], bmatrix: ["[", "]"] };

export const DELIMITER_CODES = {
  "(": "(",
  ")": ")",
  "[": "[",
  "]": "]",
  "|": "|",
  ".": null,
  "\\{": "{",
  "\\}": "}",
};

const ATOMS = { ident: "mi", number: "mn", op: "mo" };
// The vendored font draws an ASCII star in a script from a range it does not ship, and the
// asterisk operator from its base table.
const OPERATORS = { "*": "\u2217" };
// MathJax stretches a bracket to the tallest item in its row; only a fence should grow.
const BRACKETS = new Set(["(", ")", "[", "]"]);
const FONTS = { mathbb: "double-struck", mathcal: "script" };
const TEXTS = {
  text: { element: "mtext", attributes: {} },
  mathrm: { element: "mi", attributes: { mathvariant: "normal" } },
};
const SCRIPTS = { sub: "msub", sup: "msup", both: "msubsup" };
// MathML trims and collapses the spaces inside a token, so a run of spaces in a code line becomes
// an mspace as wide as that many characters of the monospace face, whose advance is 525 units.
const MONOSPACE_ADVANCE = 0.525;

class Invalid extends Error {}

function refuse() {
  throw new Invalid("invalid");
}

function isNode(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function own(table, key) {
  return typeof key === "string" && Object.hasOwn(table, key) ? table[key] : refuse();
}

function text(value) {
  return typeof value === "string" ? value : refuse();
}

function list(value) {
  return Array.isArray(value) ? value : refuse();
}

export function children(node) {
  const kind = node.kind;
  if (kind === "row") return list(node.items);
  if (kind === "scripts") {
    return [node.base, node.sub, node.sup].filter((each) => each != null);
  }
  if (kind === "frac") return [node.num, node.den];
  if (kind === "matrix") return list(node.rows).flatMap(list);
  if (kind === "sqrt" || kind === "accent" || kind === "fence") return [node.body];
  return [];
}

function escape(value) {
  let out = "";
  for (const character of value) {
    const point = character.codePointAt(0);
    if (character === "&") out += "&amp;";
    else if (character === "<") out += "&lt;";
    else if (character === ">") out += "&gt;";
    else if (character === '"') out += "&quot;";
    else if (character === "'") out += "&#x27;";
    else if (point < 0x20 || point > 0x7e) out += `&#x${point.toString(16).toUpperCase()};`;
    else out += character;
  }
  return out;
}

function element(name, attributes, inner) {
  const pairs = Object.entries(attributes).map(([key, value]) => ` ${key}="${escape(value)}"`);
  return `<${name}${pairs.join("")}>${inner}</${name}>`;
}

function leaf(name, attributes, value) {
  return element(name, attributes, escape(value));
}

function stretchy(code) {
  return code === null ? "" : leaf("mo", { stretchy: "true" }, code);
}

function writer() {
  let count = 0;

  function write(node) {
    if (!isNode(node)) refuse();
    const id = `t${count}`;
    count += 1;
    const kind = text(node.kind);
    if (kind === "row") return element("mrow", { id }, list(node.items).map(write).join(""));
    if (kind === "atom") {
      const name = own(ATOMS, node.role);
      const value = text(node.text);
      const shown = name === "mo" && Object.hasOwn(OPERATORS, value) ? OPERATORS[value] : value;
      const plain = name === "mo" && BRACKETS.has(value);
      return leaf(name, plain ? { id, stretchy: "false" } : { id }, shown);
    }
    if (kind === "symbol") {
      const { element: name, text: code, attributes = {} } = own(SYMBOL_CODES, node.name);
      return leaf(name, { id, ...attributes }, code);
    }
    if (kind === "scripts") {
      const sub = node.sub ?? null;
      const sup = node.sup ?? null;
      if (sub === null && sup === null) refuse();
      const which = sub !== null && sup !== null ? "both" : sub !== null ? "sub" : "sup";
      const parts = [write(node.base), ...[sub, sup].filter((each) => each !== null).map(write)];
      return element(SCRIPTS[which], { id }, parts.join(""));
    }
    if (kind === "frac") return element("mfrac", { id }, write(node.num) + write(node.den));
    if (kind === "sqrt") return element("msqrt", { id }, write(node.body));
    if (kind === "accent") {
      const code = own(ACCENT_CODES, node.accent);
      return element("mover", { id, accent: "true" }, write(node.body) + leaf("mo", {}, code));
    }
    if (kind === "text") {
      const style = own(TEXTS, node.style);
      const value = text(node.text);
      const trimmed = value.replace(/^ +| +$/g, "");
      if (node.style !== "text" || trimmed === value) {
        return leaf(style.element, { id, ...style.attributes }, value);
      }
      const gap = element("mspace", { width: "0.333em" }, "");
      const before = value.startsWith(" ") ? gap : "";
      const after = value.endsWith(" ") && trimmed !== "" ? gap : "";
      const body = trimmed === "" ? "" : leaf("mtext", {}, trimmed);
      return element("mrow", { id }, before + body + after);
    }
    if (kind === "font") {
      return leaf("mi", { id, mathvariant: own(FONTS, node.font) }, text(node.letter));
    }
    if (kind === "matrix") {
      const [open, close] = own(ENVIRONMENT_FENCES, node.env);
      const rows = list(node.rows).map((row) =>
        element("mtr", {}, list(row).map((cell) => element("mtd", {}, write(cell))).join("")),
      );
      const table = element("mtable", {}, rows.join(""));
      return element("mrow", { id }, leaf("mo", {}, open) + table + leaf("mo", {}, close));
    }
    if (kind === "fence") {
      const open = stretchy(own(DELIMITER_CODES, node.open));
      const close = stretchy(own(DELIMITER_CODES, node.close));
      return element("mrow", { id }, open + write(node.body) + close);
    }
    return refuse();
  }

  return write;
}

export function buildMath(tree) {
  try {
    return { ok: true, mathml: element("math", { display: "block" }, writer()(tree)) };
  } catch (error) {
    if (error instanceof Invalid) return { ok: false, reason: "invalid" };
    throw error;
  }
}

export function buildLabel(value) {
  return { ok: true, mathml: element("math", {}, leaf("mtext", { id: "t0" }, value)) };
}

export function buildCode(line) {
  const runs = (line.match(/ +|[^ ]+/g) ?? []).map((run, n) =>
    run.startsWith(" ")
      ? element("mspace", { width: `${run.length * MONOSPACE_ADVANCE}em` }, "")
      : leaf("mtext", { id: `t${n}`, mathvariant: "monospace" }, run),
  );
  return { ok: true, mathml: element("math", {}, element("mrow", {}, runs.join(""))) };
}
