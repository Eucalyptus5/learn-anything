import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import {
  ACCENT_CODES,
  DELIMITER_CODES,
  ENVIRONMENT_FENCES,
  SYMBOL_CODES,
  buildLabel,
  buildMath,
  children,
} from "../../client/motion/mathml.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const TEX = read("./fixtures/tex.json");
const SQUARES = read("./fixtures/scenes/squares.json").scene.objects[0].settings.value.tree;

function count(node) {
  return 1 + children(node).reduce((sum, child) => sum + count(child), 0);
}

function ids(mathml) {
  return [...mathml.matchAll(/ id="([^"]*)"/g)].map((match) => match[1]);
}

const atom = (text, role = "ident") => ({ kind: "atom", text, role });
const row = (...items) => ({ kind: "row", items });

test("every group of the built MathML carries an id", () => {
  const first = buildMath(SQUARES);
  assert.equal(first.ok, true);
  const n = count(SQUARES);
  assert.equal(n, 12);
  assert.deepEqual(
    ids(first.mathml),
    Array.from({ length: n }, (_, i) => `t${i}`),
  );
  assert.ok(first.mathml.startsWith('<math display="block">'));
  assert.deepEqual(buildMath(SQUARES), first);
});

test("every text token is escaped as character data", () => {
  const built = buildMath(row({ kind: "text", text: 'a<b & "c"', style: "text" }));
  assert.equal(built.ok, true);
  assert.ok(built.mathml.includes("a&lt;b &amp; &quot;c&quot;"), built.mathml);
  assert.ok(!built.mathml.includes("<b"));
  const greek = buildMath(row({ kind: "symbol", name: "alpha" }));
  assert.ok(greek.mathml.includes("&#x3B1;"), greek.mathml);
  assert.match(greek.mathml, /^[\x20-\x7e]*$/);
  const quoted = buildMath(row({ kind: "text", text: "it's > \u4e2d\n", style: "mathrm" }));
  assert.ok(quoted.mathml.includes("it&#x27;s &gt; &#x4E2D;&#xA;"), quoted.mathml);
  const label = buildLabel('x<y "z"');
  assert.deepEqual(label, {
    ok: true,
    mathml: '<math><mtext id="t0">x&lt;y &quot;z&quot;</mtext></math>',
  });
});

test("an unknown kind refuses the math block", () => {
  const refused = { ok: false, reason: "invalid" };
  assert.deepEqual(buildMath(row(atom("a"), { kind: "lambda" })), refused);
  assert.deepEqual(
    buildMath({ kind: "frac", num: row(atom("a")), den: { kind: "lambda", items: [] } }),
    refused,
  );
  assert.deepEqual(buildMath({ kind: "row" }), refused);
  assert.deepEqual(buildMath(row(atom("a"), "x")), refused);
  assert.deepEqual(buildMath("x"), refused);
  assert.deepEqual(buildMath(row({ kind: "symbol", name: "toString" })), refused);
  assert.deepEqual(buildMath(row({ kind: "atom", text: "a", role: "verb" })), refused);
  const bare = { kind: "scripts", base: atom("a"), sub: null, sup: null };
  assert.deepEqual(buildMath(row(bare)), refused);
  assert.deepEqual(buildMath(row({ kind: "fence", open: "<", close: ")", body: row() })), refused);
});

test("the symbol table covers exactly the parsed subset", () => {
  assert.deepEqual(Object.keys(SYMBOL_CODES).sort(), [...TEX.symbols].sort());
  assert.deepEqual(Object.keys(ACCENT_CODES), TEX.accents);
  assert.deepEqual(Object.keys(ENVIRONMENT_FENCES), TEX.environments);
  assert.deepEqual(Object.keys(DELIMITER_CODES).sort(), [...TEX.delimiters].sort());
});

test("a star operator is written as the asterisk operator", () => {
  assert.deepEqual(buildMath(row(atom("x"), atom("*", "op"), atom("y"))), {
    ok: true,
    mathml:
      '<math display="block"><mrow id="t0"><mi id="t1">x</mi><mo id="t2">&#x2217;</mo>' +
      '<mi id="t3">y</mi></mrow></math>',
  });
  const run = buildMath(row({ kind: "text", text: "a*b", style: "text" }));
  assert.ok(run.mathml.includes("a*b"), run.mathml);
  assert.ok(buildMath(row(atom("*"))).mathml.includes('<mi id="t1">*</mi>'));
});

test("a plain bracket beside a fraction keeps its text height", () => {
  const frac = { kind: "frac", num: row(atom("b")), den: row(atom("c")) };
  const tail =
    '<mfrac id="t4"><mrow id="t5"><mi id="t6">b</mi></mrow><mrow id="t7"><mi id="t8">c</mi>' +
    "</mrow></mfrac></mrow></math>";
  for (const [open, close] of [
    ["(", ")"],
    ["[", "]"],
  ]) {
    assert.deepEqual(buildMath(row(atom(open, "op"), atom("a"), atom(close, "op"), frac)), {
      ok: true,
      mathml:
        `<math display="block"><mrow id="t0"><mo id="t1" stretchy="false">${open}</mo>` +
        `<mi id="t2">a</mi><mo id="t3" stretchy="false">${close}</mo>${tail}`,
    });
  }
  assert.ok(buildMath(row(atom("|", "op"))).mathml.includes('<mo id="t1">|</mo>'));
});

test("a fence keeps its stretchy delimiters", () => {
  assert.deepEqual(
    buildMath(row({ kind: "fence", open: "(", close: ")", body: row(atom("a")) })),
    {
      ok: true,
      mathml:
        '<math display="block"><mrow id="t0"><mrow id="t1"><mo stretchy="true">(</mo>' +
        '<mrow id="t2"><mi id="t3">a</mi></mrow><mo stretchy="true">)</mo></mrow></mrow></math>',
    },
  );
});

test("fences, matrices and accents build from the fixed table", () => {
  const fence = buildMath(row({ kind: "fence", open: ".", close: "\\}", body: row(atom("a")) }));
  assert.equal(
    fence.mathml,
    '<math display="block"><mrow id="t0"><mrow id="t1"><mrow id="t2"><mi id="t3">a</mi></mrow>' +
      '<mo stretchy="true">}</mo></mrow></mrow></math>',
  );
  const matrix = buildMath({ kind: "matrix", env: "bmatrix", rows: [[row(atom("a")), row()]] });
  assert.equal(
    matrix.mathml,
    '<math display="block"><mrow id="t0"><mo>[</mo><mtable><mtr><mtd><mrow id="t1">' +
      '<mi id="t2">a</mi></mrow></mtd><mtd><mrow id="t3"></mrow></mtd></mtr></mtable>' +
      "<mo>]</mo></mrow></math>",
  );
  const hat = buildMath({ kind: "accent", accent: "vec", body: atom("v") });
  assert.equal(
    hat.mathml,
    '<math display="block"><mover id="t0" accent="true"><mi id="t1">v</mi>' +
      "<mo>&#x2192;</mo></mover></math>",
  );
});

test("a text run keeps the spaces at its ends", () => {
  const gap = '<mspace width="0.333em"></mspace>';
  const math = (inner) => `<math display="block">${inner}</math>`;
  const built = (value) => buildMath({ kind: "text", text: value, style: "text" });
  assert.deepEqual(built(" cars "), {
    ok: true,
    mathml: math(`<mrow id="t0">${gap}<mtext>cars</mtext>${gap}</mrow>`),
  });
  assert.deepEqual(built("cars"), { ok: true, mathml: math('<mtext id="t0">cars</mtext>') });
  assert.deepEqual(built(" "), { ok: true, mathml: math(`<mrow id="t0">${gap}</mrow>`) });
});
