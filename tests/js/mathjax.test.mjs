import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { librariesFrom } from "../../client/motion/libs.mjs";
import {
  ACCENT_CODES,
  DELIMITER_CODES,
  SYMBOL_CODES,
  buildLabel,
  buildMath,
} from "../../client/motion/mathml.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import { classic, mathjax } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const SQUARES = read("./fixtures/scenes/squares.json");
const SWAPPED = read("./fixtures/scenes/squares_swapped.json");
const MathJax = await mathjax();
const typeset = createTypeset(MathJax);
const adaptor = MathJax.startup.adaptor;

const atom = (text, role = "ident") => ({ kind: "atom", text, role });
const row = (...items) => ({ kind: "row", items });
const frac = (num, den) => ({ kind: "frac", num: row(num), den: row(den) });
const fence = (open, close, ...items) => ({ kind: "fence", open, close, body: row(...items) });

function nested(letters) {
  return letters.slice(1).reduce((num, letter) => frac(num, atom(letter)), atom(letters[0]));
}

function bounds({ d, x, y }) {
  const numbers = d.match(/-?\d*\.?\d+(?:e[-+]?\d+)?/g).map(Number);
  const xs = numbers.filter((_, i) => i % 2 === 0).map((each) => each + x);
  const ys = numbers.filter((_, i) => i % 2 === 1).map((each) => each + y);
  return {
    left: Math.min(...xs),
    right: Math.max(...xs),
    top: Math.min(...ys),
    bottom: Math.max(...ys),
  };
}

function near(actual, expected, tolerance = 0.1) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} is not ${expected}`);
}

function viewBox(node) {
  if (adaptor.kind(node) === "svg") return adaptor.getAttribute(node, "viewBox");
  return adaptor.childNodes(node).map(viewBox).find((each) => each !== undefined);
}

function attributeNames(node) {
  if (adaptor.kind(node) === "#text") return [];
  const own = adaptor.allAttributes(node).map(({ name }) => name);
  return [...own, ...adaptor.childNodes(node).flatMap(attributeNames)];
}

function placed(tree) {
  const result = typeset(tree);
  assert.ok(!Object.hasOwn(result, "error"), JSON.stringify(result));
  return result;
}

test("the vendored MathJax keeps every group id down to its glyphs", () => {
  for (const fixture of [SQUARES, SWAPPED]) {
    const tree = fixture.scene.objects[0].settings.value.tree;
    const result = placed(tree);
    assert.deepEqual(
      result.glyphs.map((glyph) => glyph.id),
      fixture.expected.leaves.eq,
    );
    const names = attributeNames(MathJax.mathml2svg(buildMath(tree).mathml));
    assert.ok(names.includes("id"));
    assert.deepEqual(
      names.filter((name) => name.startsWith("data-semantic")),
      [],
    );
  }
  const fraction = placed(row(frac(atom("a"), atom("b"))));
  assert.deepEqual(
    fraction.glyphs.map((glyph) => glyph.id),
    ["t3", "t5", "t1"],
  );
  const bar = bounds(fraction.glyphs[2]);
  assert.ok(bar.right - bar.left > bar.bottom - bar.top);

  const paren = placed(row(fence("(", ")", nested(["a", "b", "c"]))));
  const ids = paren.glyphs.map((glyph) => glyph.id);
  assert.deepEqual([...new Set(ids)].sort(), ["t1", "t3", "t5", "t7", "t9", "t11"].sort());
  assert.equal(ids[0], "t1");
  assert.equal(ids.at(-1), "t1");
  assert.equal(ids.filter((id) => id === "t3" || id === "t5").length, 2);
});

test("stretched pieces stay inside their nested viewports", () => {
  const cells = (letters) => letters.map((letter) => row(atom(letter)));
  const cases = [
    [row({ kind: "accent", accent: "bar", body: atom("x") }), null],
    [
      row({
        kind: "matrix",
        env: "pmatrix",
        rows: [cells(["a", "b", "c"]), cells(["d", "e", "f"]), cells(["g", "h", "i"])],
      }),
      "t1",
    ],
    [row(fence("(", ")", nested(["a", "b", "c", "d"]))), "t1"],
    [row(fence("|", "|", nested(["a", "b", "c", "d", "e"]))), "t1"],
  ];
  for (const [tree, delimiter] of cases) {
    const result = placed(tree);
    for (const glyph of result.glyphs) {
      const box = bounds(glyph);
      assert.ok(box.left >= -0.5 && box.right <= result.width + 0.5, JSON.stringify(box));
      assert.ok(box.top >= -result.height - 0.5, JSON.stringify(box));
      assert.ok(box.bottom <= result.depth + 0.5, JSON.stringify(box));
    }
    if (delimiter === null) continue;
    const pieces = result.glyphs.filter((glyph) => glyph.id === delimiter).map(bounds);
    const sides = [
      pieces.filter((box) => box.right < result.width / 2),
      pieces.filter((box) => box.left > result.width / 2),
    ];
    for (const side of sides) {
      assert.ok(side.length > 0);
      side.sort((a, b) => a.top - b.top);
      let reach = side[0].bottom;
      for (const box of side.slice(1)) {
        assert.ok(box.top <= reach + 0.5, `a gap from ${reach} to ${box.top}`);
        reach = Math.max(reach, box.bottom);
      }
      assert.ok(reach - side[0].top > 1000);
    }
  }
});

test("a label typesets to glyph paths only", () => {
  const result = placed({ label: "slope 0.73" });
  assert.equal(result.glyphs.length, 9);
  assert.ok(result.glyphs.every((glyph) => glyph.id === "t0"));
  const box = viewBox(MathJax.mathml2svg(buildLabel("slope 0.73").mathml)).split(" ").map(Number);
  assert.equal(result.width, box[2]);
  assert.equal(result.height, -box[1]);
  assert.equal(result.depth, box[3] + box[1]);
});

test("glyph path data is y down at its script's scale", () => {
  const [a] = placed(row(atom("a"))).glyphs;
  const alone = bounds({ ...a, x: 0, y: 0 });
  near(alone.top, -442);
  near(alone.bottom, 11);
  assert.equal(a.y, 0);
  const squared = placed(SQUARES.scene.objects[0].settings.value.tree);
  const two = squared.glyphs.find((glyph) => glyph.id === "t3");
  const shape = bounds({ ...two, x: 0, y: 0 });
  near(shape.top, -470.9);
  near(shape.bottom, 0);
  near(two.y, -413.0);
});

test("every symbol, accent and delimiter of the tables typesets from the base font", () => {
  const spaces = new Set(["quad", ",", ";"]);
  for (const name of Object.keys(SYMBOL_CODES)) {
    const result = placed(row({ kind: "symbol", name }));
    assert.equal(result.glyphs.length > 0, !spaces.has(name), name);
  }
  for (const accent of Object.keys(ACCENT_CODES)) {
    assert.equal(placed(row({ kind: "accent", accent, body: atom("x") })).glyphs.length, 2);
  }
  for (const open of Object.keys(DELIMITER_CODES)) {
    const result = placed(row(fence(open, open, atom("x"))));
    assert.equal(result.glyphs.length, open === "." ? 1 : 3, open);
  }
});

test("a starred superscript typesets from the base font", () => {
  const base = { kind: "accent", accent: "bar", body: atom("x") };
  const starred = row({ kind: "scripts", base, sup: row(atom("*", "op")) });
  assert.equal(placed(starred).glyphs.length, 3);
});

test("a plain bracket beside a fraction typesets at its text height", () => {
  const height = (tree) => {
    const box = bounds(placed(tree).glyphs.find((glyph) => glyph.id === "t1"));
    return box.bottom - box.top;
  };
  const brackets = [atom("(", "op"), atom("a"), atom(")", "op")];
  near(height(row(...brackets, frac(nested(["b", "c"]), atom("d")))), height(row(...brackets)));
});

test("double-struck and script letters typeset after their ranges load", async () => {
  const fonts = ["mathbb", "mathcal"].map((font) => row({ kind: "font", font, letter: "R" }));
  for (const tree of fonts) {
    assert.deepEqual(typeset(tree), { error: "unsupported" });
    await MathJax.mathml2svgPromise(buildMath(tree).mathml);
  }
  const letters = [
    row({ kind: "font", font: "mathbb", letter: "R" }),
    row({ kind: "font", font: "mathcal", letter: "L" }),
  ];
  for (const tree of letters) {
    const result = placed(tree);
    assert.equal(result.glyphs.length, 1);
    assert.equal(result.glyphs[0].id, "t1");
  }
});

function counted(node, tally = { path: 0, text: 0, error: 0 }) {
  const kind = adaptor.kind(node);
  if (kind === "#text") return tally;
  if (kind === "path") tally.path += 1;
  if (kind === "text") tally.text += 1;
  const names = adaptor.allAttributes(node).map(({ name }) => name);
  if (kind === "merror" || names.includes("data-mjx-error")) tally.error += 1;
  for (const child of adaptor.childNodes(node)) counted(child, tally);
  return tally;
}

test("monospace printable ASCII typesets to paths with no error node", async () => {
  const ENTITIES = { "<": "&lt;", ">": "&gt;", "&": "&amp;" };
  const mono = (from) => {
    const chars = Array.from({ length: 0x7f - from }, (_, i) => String.fromCharCode(from + i));
    const text = chars.map((each) => ENTITIES[each] ?? each).join("");
    return `<math><mtext mathvariant="monospace">${text}</mtext></math>`;
  };
  for (const mathml of [mono(0x21), mono(0x20)]) {
    const tally = counted(await MathJax.mathml2svgPromise(mathml));
    assert.deepEqual(tally, { path: 94, text: 0, error: 0 });
    assert.deepEqual(counted(MathJax.mathml2svg(mathml)), { path: 94, text: 0, error: 0 });
  }
});

test("a character the font lacks is unsupported", async () => {
  assert.deepEqual(typeset({ label: "\u4e2d" }), { error: "unsupported" });
  assert.deepEqual(typeset({ label: "caf\u00e9" }), { error: "unsupported" });
  await MathJax.mathml2svgPromise(buildLabel("\u00e9").mathml);
  assert.deepEqual(typeset({ label: "caf\u00e9" }), { error: "unsupported" });
});

test("the libraries are read from their globals and a missing one is named", () => {
  const win = {
    MathJax,
    dagre: classic("dagre.min.js", "dagre"),
    d3: classic("d3.min.js", "d3"),
  };
  const libraries = librariesFrom(win);
  assert.deepEqual(Object.keys(libraries), ["mathjax", "dagre", "d3"]);
  assert.equal(libraries.mathjax, MathJax);
  assert.equal(libraries.dagre, win.dagre);
  assert.equal(libraries.d3, win.d3);
  assert.deepEqual(librariesFrom({ ...win, dagre: undefined }), { error: "dagre" });
  assert.deepEqual(librariesFrom({ ...win, d3: { forceSimulation: 1 } }), { error: "d3" });
  assert.deepEqual(librariesFrom({ ...win, MathJax: { mathml2svg() {} } }), { error: "mathjax" });
});

test("a missing vendored file names the fetch command", () => {
  assert.throws(
    () => classic("mathjax/absent.js", "Absent"),
    /uv run python scripts\/fetch_client_assets\.py/,
  );
});
