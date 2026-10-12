import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { isDeepStrictEqual } from "node:util";

import { Budget, FUNCTIONS, evaluate, iterate } from "../../client/motion/evaluate.mjs";

const CASES = JSON.parse(
  readFileSync(new URL("../data/motion/expr_cases.json", import.meta.url), "utf8"),
);

function run(c) {
  const budget = new Budget(c.budget ?? 10000);
  return c.iterate
    ? iterate(c.iterate.from, c.tree, c.iterate.count, c.env, budget)
    : evaluate(c.tree, c.env, budget);
}

function close(actual, expected) {
  return (
    typeof actual === "number" &&
    Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected))
  );
}

function agrees(actual, c) {
  if (c.error !== null) return isDeepStrictEqual(actual, { error: c.error });
  if (Array.isArray(c.value)) {
    return (
      Array.isArray(actual) &&
      actual.length === c.value.length &&
      c.value.every((expected, i) => close(actual[i], expected))
    );
  }
  return close(actual, c.value);
}

function caseFor(text) {
  const found = CASES.find((c) => c.text === text);
  assert.ok(found, `no fixture case has the text ${text}`);
  return found;
}

function rewritten(tree, from, to) {
  return JSON.parse(JSON.stringify(tree).replace(JSON.stringify(from), JSON.stringify(to)));
}

function calledFunctions() {
  const called = new Set();
  const pending = CASES.map((c) => c.tree);
  while (pending.length > 0) {
    const node = pending.pop();
    if (Array.isArray(node)) {
      pending.push(...node);
    } else if (node !== null && typeof node === "object") {
      if (node.kind === "call") called.add(node.fn);
      pending.push(...Object.values(node));
    }
  }
  return called;
}

test("every fixture case evaluates to what python computed", () => {
  assert.ok(CASES.length > 0);
  const disagreeing = CASES.filter((c) => !agrees(run(c), c)).map(
    (c) => `${c.text ?? c.iterate.next} ${JSON.stringify(c.env)}`,
  );
  assert.deepEqual(disagreeing, []);
});

test("the page knows exactly the functions the fixture calls, which are python's", () => {
  assert.deepEqual(Object.keys(FUNCTIONS).sort(), [...calledFunctions()].sort());
});

test("a function outside the list is invalid, even one every object carries", () => {
  const tree = caseFor("sqrt(-1)").tree;
  for (const fn of ["eval", "constructor", "toString", "__proto__", "hasOwnProperty"]) {
    assert.deepEqual(evaluate(rewritten(tree, "sqrt", fn), {}, new Budget(100)), {
      error: "invalid",
    });
  }
});

test("a name is bound only by the environment's own keys and the constants", () => {
  const tree = caseFor("y + 1").tree;
  for (const id of ["constructor", "__proto__", "toString", "valueOf"]) {
    assert.deepEqual(evaluate(rewritten(tree, "y", id), {}, new Budget(10000)), {
      error: "name",
    });
  }
});

test("an environment value that is not finite gives a nonfinite result", () => {
  for (const text of ["x^2 + 1", "(x < 2) + (x >= 2) * 10 + (x == 3)"]) {
    for (const x of [Infinity, -Infinity, NaN]) {
      assert.deepEqual(evaluate(caseFor(text).tree, { x }, new Budget(10000)), {
        error: "nonfinite",
      });
    }
  }
});

test("malformed trees are invalid results and never exceptions", () => {
  const tree = caseFor("x^2 + 1").tree;
  const malformed = [
    null,
    undefined,
    3,
    "x",
    [],
    {},
    { ...tree, kind: "lambda" },
    rewritten(tree, "+", "%"),
  ];
  for (const bad of malformed) {
    assert.deepEqual(evaluate(bad, { x: 3 }, new Budget(10000)), { error: "invalid" });
  }
});

test("a tree deeper than the stack never throws past the evaluator", () => {
  let tree = { kind: "num", value: 2 };
  for (let i = 0; i < 100000; i += 1) tree = { kind: "unary", op: "-", arg: tree };
  let result;
  assert.doesNotThrow(() => {
    result = evaluate(tree, {}, new Budget(1e9));
  });
  assert.ok(result === 2 || isDeepStrictEqual(result, { error: "invalid" }), String(result));
});
