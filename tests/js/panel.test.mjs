import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import {
  atFoot,
  holdsSentence,
  justTold,
  partGroups,
  whereLine,
} from "../../client/panel.mjs";

const STATES = JSON.parse(
  readFileSync(new URL("./fixtures/direct_states.json", import.meta.url), "utf8"),
);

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

test("the story stage crosses the channel", () => {
  assert.deepEqual(whereLine("story", 0, [], null), { place: "The story", count: "" });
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

test("a question holds its own sentence", () => {
  assert.equal(holdsSentence("Why does it fall?", "Why does it fall?"), true);
});

test("a question in straight quotes holds its sentence in curly ones", () => {
  assert.equal(
    holdsSentence(
      "Is 'one in two' what \"likely\" means here?",
      "Is \u2018one in two\u2019 what \u201clikely\u201d means here?",
    ),
    true,
  );
});

test("a question holds the clause that ends it, whatever the case", () => {
  assert.equal(
    holdsSentence(
      "If a thousand more came, would ten follow or five hundred?",
      "would ten follow or five hundred?",
    ),
    true,
  );
  assert.equal(holdsSentence("Why does it fall?", "WHY does it"), true);
});

test("a question does not hold another sentence", () => {
  assert.equal(holdsSentence("Why does it fall?", "Maya waits."), false);
  assert.equal(holdsSentence("Why does it fall?", "Why does it fall? Maya waits."), false);
});

test("a sentence with no letter or digit is held by no question", () => {
  assert.equal(holdsSentence("Why does it fall?", "?"), false);
  assert.equal(holdsSentence("Why does it fall?", ""), false);
  assert.equal(holdsSentence("...", " \u2014 "), false);
});

test("the first list marks every fact", () => {
  assert.deepEqual(justTold([], ["a", "b"], []), ["a", "b"]);
});

test("a list that adds facts marks only those", () => {
  assert.deepEqual(justTold(["a", "b"], ["a", "b", "c"], ["a", "b"]), ["c"]);
});

test("a list that adds none keeps the marks on the facts it still holds", () => {
  assert.deepEqual(justTold(["a", "b", "c"], ["a"], ["c"]), []);
  assert.deepEqual(justTold(["a", "b"], ["a", "b"], ["b"]), ["b"]);
});

test("the foot is within 24 px of the end", () => {
  assert.equal(atFoot(576, 400, 1000), true);
  assert.equal(atFoot(575, 400, 1000), false);
});

test("a thread shorter than its box is at its foot", () => {
  assert.equal(atFoot(0, 400, 300), true);
});

test("partGroups keeps neighbours together", () => {
  const { parts } = STATES.find((state) => state.name === "open");
  const groups = partGroups(parts);
  assert.deepEqual(
    groups.map((each) => [each.group, each.parts.length]),
    [
      ["Opposite", 3],
      ["Same", 3],
      ["Both", 1],
    ],
  );
  assert.deepEqual(
    groups.flatMap((each) => each.parts),
    parts,
  );
  const loose = parts.map((part) => ({ ...part, group: null }));
  assert.deepEqual(partGroups(loose), [{ group: null, parts: loose }]);
  assert.deepEqual(partGroups([]), []);
});

test("partGroups keeps a group that comes back apart from its first run", () => {
  const part = (n, group) => ({ n, name: "part " + n, group, state: "left" });
  const parts = [part(1, "Same"), part(2, null), part(3, null), part(4, "Same")];
  assert.deepEqual(
    partGroups(parts).map((each) => [each.group, each.parts.map((one) => one.n)]),
    [
      ["Same", [1]],
      [null, [2, 3]],
      ["Same", [4]],
    ],
  );
});
