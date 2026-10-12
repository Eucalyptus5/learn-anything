import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { matchTerms } from "../../client/motion/terms.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

function trees(name) {
  const fixture = read(`./fixtures/scenes/${name}.json`);
  const objects = fixture.scene.objects.map((object) => [
    object.name,
    object.settings.value.tree,
  ]);
  return { trees: Object.fromEntries(objects), expected: fixture.expected };
}

const atom = (text, role = "ident") => ({ kind: "atom", text, role });
const row = (...items) => ({ kind: "row", items });

test("a transform between two equations moves every matched term", () => {
  const from = trees("squares").trees.eq;
  const { trees: to, expected } = trees("squares_swapped");
  assert.deepEqual(matchTerms(from, to.eq), expected.from_squares);
  assert.equal(expected.from_squares.moves.length, 5);
});

test("a repeated term pairs in document order and the leftovers fade", () => {
  const { trees: pair, expected } = trees("doubling");
  assert.deepEqual(matchTerms(pair.before, pair.after), {
    moves: expected.moves,
    fadeOut: expected.fadeOut,
    fadeIn: expected.fadeIn,
  });
});

test("equal trees move whole and a row is otherwise split into its terms", () => {
  const sum = row(atom("a"), atom("+", "op"), atom("b"));
  assert.deepEqual(matchTerms(sum, structuredClone(sum)), {
    moves: [["t0", "t0"]],
    fadeOut: [],
    fadeIn: [],
  });
  const nested = row(atom("c"), { kind: "fence", open: "(", close: ")", body: sum });
  assert.deepEqual(matchTerms(nested, sum), {
    moves: [
      ["t4", "t1"],
      ["t5", "t2"],
      ["t6", "t3"],
    ],
    fadeOut: ["t1", "t2"],
    fadeIn: [],
  });
});

test("a matched group is never matched again through its parts", () => {
  const scripted = { kind: "scripts", base: atom("x"), sub: null, sup: atom("2", "number") };
  const from = row(scripted, atom("x"));
  const to = row(structuredClone(scripted), atom("x"), atom("x"));
  assert.deepEqual(matchTerms(from, to), {
    moves: [
      ["t1", "t1"],
      ["t4", "t4"],
    ],
    fadeOut: [],
    fadeIn: ["t5"],
  });
});
