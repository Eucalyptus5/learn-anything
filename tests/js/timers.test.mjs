import { test } from "node:test";
import assert from "node:assert/strict";

test("a faked timer fires a held callback only once its delay has elapsed", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const fired = [];
  setTimeout(() => fired.push("late"), 1200);
  setTimeout(() => fired.push("early"), 200);
  t.mock.timers.tick(199);
  assert.deepEqual(fired, []);
  t.mock.timers.tick(1);
  assert.deepEqual(fired, ["early"]);
  t.mock.timers.tick(1000);
  assert.deepEqual(fired, ["early", "late"]);
});

test("a faked Date moves with the timers and never with the wall clock", (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: 1000 });
  assert.equal(Date.now(), 1000);
  t.mock.timers.tick(250);
  assert.equal(Date.now(), 1250);
});
