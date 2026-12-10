import { test } from "node:test";
import assert from "node:assert/strict";

import { STALE_MS, createComposing } from "../../client/compose.mjs";

function fixture(t) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const sends = [];
  const composing = createComposing({
    send: (...args) => sends.push(args),
    setTimeout: (run, ms) => setTimeout(run, ms),
    clearTimeout: (timer) => clearTimeout(timer),
  });
  return { composing, sends, tick: (ms) => t.mock.timers.tick(ms) };
}

const ON = [{ type: "composing", on: true }];
const OFF = [{ type: "composing", on: false }];

test("sends on once when text appears", (t) => {
  const { composing, sends } = fixture(t);
  assert.equal(STALE_MS, 60000);
  assert.equal(composing.sent(), false);
  composing.input("");
  assert.deepEqual(sends, []);
  composing.input("t");
  assert.deepEqual(sends, [ON]);
  assert.equal(composing.sent(), true);
});

test("sends off when emptied", (t) => {
  const { composing, sends, tick } = fixture(t);
  composing.input("the");
  composing.input("");
  assert.deepEqual(sends, [ON, OFF]);
  assert.equal(composing.sent(), false);
  composing.input("");
  tick(STALE_MS * 2);
  assert.deepEqual(sends, [ON, OFF]);
});

test("sends off after the stale time with no input", (t) => {
  const { composing, sends, tick } = fixture(t);
  composing.input("the");
  tick(STALE_MS - 1);
  composing.input("the l");
  tick(STALE_MS - 1);
  assert.deepEqual(sends, [ON]);
  tick(1);
  assert.deepEqual(sends, [ON, OFF]);
  assert.equal(composing.sent(), false);
  tick(STALE_MS * 2);
  assert.deepEqual(sends, [ON, OFF]);
});

test("sends nothing more while on", (t) => {
  const { composing, sends, tick } = fixture(t);
  for (const text of ["t", "th", "the", "th", "the left one"]) {
    composing.input(text);
    tick(1000);
  }
  assert.deepEqual(sends, [ON]);
});

test("input after stale sends on again", (t) => {
  const { composing, sends, tick } = fixture(t);
  composing.input("the");
  tick(STALE_MS);
  composing.input("the l");
  assert.deepEqual(sends, [ON, OFF, ON]);
  tick(STALE_MS - 1);
  assert.equal(composing.sent(), true);
  tick(1);
  assert.deepEqual(sends, [ON, OFF, ON, OFF]);
});

test("never sends the text", (t) => {
  const { composing, sends, tick } = fixture(t);
  composing.input("the left one");
  composing.input("the left one, I think");
  tick(STALE_MS);
  composing.input("the left one, I think so");
  composing.input("");
  assert.deepEqual(sends, [ON, OFF, ON, OFF]);
  assert.equal(JSON.stringify(sends).includes("left"), false);
});
