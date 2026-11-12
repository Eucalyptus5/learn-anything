import { test } from "node:test";
import assert from "node:assert/strict";

import { whereLine } from "../../client/panel.mjs";

const ROWS = [
  { id: "prior", title: "Maya's Starting Chance", status: "built" },
  { id: "accuracy", title: "Test accuracy in each group", status: "building" },
  { id: "counts", title: "Combined counts for test and disease", status: "planned" },
  { id: "positive", title: "Total chance of a positive", status: "planned" },
  { id: "after-positive", title: "Chance after a positive test", status: "planned" },
  { id: "after-negative", title: "Chance after a negative test", status: "planned" },
  { id: "rule", title: "Bayes rule for updating beliefs", status: "planned" },
];

test("with no stage yet the line reads getting started and counts nothing", () => {
  assert.deepEqual(whereLine(null, 0, [], null), { place: "Getting started", count: "" });
});

test("the about stage is named and counts nothing", () => {
  assert.deepEqual(whereLine("about", 0, [], null), { place: "About you", count: "" });
});

test("the quick check counts the question being asked and stops at five", () => {
  assert.deepEqual(whereLine("check", 0, [], null), {
    place: "Quick check",
    count: "question 1 of 5",
  });
  assert.deepEqual(whereLine("check", 4, [], null).count, "question 5 of 5");
  assert.deepEqual(whereLine("check", 5, [], null), {
    place: "Quick check",
    count: "question 5 of 5",
  });
});

test("the prediction stage is named over rows no position has entered", () => {
  assert.deepEqual(whereLine("predict", 5, ROWS, null), { place: "Your prediction", count: "" });
});

test("a current scene wins over the stage and counts its row", () => {
  assert.deepEqual(whereLine("picture", 5, ROWS, "prior"), {
    place: "Maya's Starting Chance",
    count: "1 of 7",
  });
});

test("a position naming no row falls back to the stage", () => {
  assert.deepEqual(whereLine("picture", 5, ROWS, "gone"), { place: "First picture", count: "" });
});
