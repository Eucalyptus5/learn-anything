import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { LIMITS, checkParts, checkPicture } from "../../client/motion/board.mjs";

const STATES = JSON.parse(
  readFileSync(new URL("./fixtures/direct_states.json", import.meta.url), "utf8"),
);
const BY_NAME = Object.fromEntries(STATES.map((state) => [state.name, state]));
const ARRAY = BY_NAME["limits-array"].picture;
const TABLE = BY_NAME["limits-table"].picture;
const CHAIN = BY_NAME["limits-chain"].picture;
const TWELVE = BY_NAME["limits-outline"].parts;

function refused(check, cases) {
  return Object.entries(cases)
    .filter(([, value]) => check(value) !== false)
    .map(([name]) => name);
}

test("checkPicture accepts each state", () => {
  assert.equal(STATES.length, 8);
  for (const state of STATES) assert.equal(checkPicture(state.picture), true, state.name);
  assert.equal(checkPicture(null), true);
  assert.deepEqual(
    [ARRAY.cells.length, TABLE.header.length, TABLE.rows.length, CHAIN.steps.length],
    [
      LIMITS.ARRAY_CELLS_MAX,
      LIMITS.TABLE_COLUMNS_MAX,
      LIMITS.TABLE_ROWS_MAX,
      LIMITS.CHAIN_STEPS_MAX,
    ],
  );
  assert.equal(checkPicture({ ...CHAIN, steps: ["x".repeat(90)], mark: 1 }), true);
  assert.equal(checkPicture({ ...TABLE, rows: [], mark: null }), true);
});

test("checkParts accepts each state", () => {
  for (const state of STATES) assert.equal(checkParts(state.parts), true, state.name);
  assert.equal(TWELVE.length, LIMITS.OUTLINE_PARTS_MAX);
  assert.equal(TWELVE[0].name.length, LIMITS.OUTLINE_PART_NAME_CHARS_MAX);
  assert.equal(checkParts([]), true);
  assert.equal(checkParts([{ n: 1, name: "which moves", group: null, state: "here" }]), true);
});

test("checkPicture refuses what is not a picture", () => {
  const cells = ARRAY.cells;
  assert.deepEqual(
    refused(checkPicture, {
      "an unknown kind": { ...CHAIN, kind: "graph" },
      "an extra key": { ...ARRAY, colour: "red" },
      "a missing key": { kind: "array", cells, arrows: [] },
      "a cell that is a number": { ...ARRAY, cells: [7, ...cells.slice(1)] },
      "17 cells": { ...ARRAY, cells: [...cells, "7"] },
      "no cells": { ...ARRAY, cells: [], arrows: [], mark: null },
      "a cell of 7 characters": { ...ARRAY, cells: ["1000003", ...cells.slice(1)] },
      "an arrow at cell 0": { ...ARRAY, arrows: [{ label: "left", cell: 0 }] },
      "an arrow past the last cell": { ...ARRAY, arrows: [{ label: "left", cell: 17 }] },
      "an arrow with an extra key": { ...ARRAY, arrows: [{ label: "left", cell: 1, tip: 2 }] },
      "four arrows": { ...ARRAY, arrows: [1, 2, 3, 4].map((cell) => ({ label: "a", cell })) },
      "an arrow label of 11 characters": {
        ...ARRAY,
        arrows: [{ label: "x".repeat(11), cell: 1 }],
      },
      "a row shorter than the header": { ...TABLE, rows: [TABLE.rows[0].slice(1)], mark: null },
      "a header of one column": { ...TABLE, header: ["step"], rows: [], mark: null },
      "a header of 7 columns": {
        ...TABLE,
        header: Array.from({ length: LIMITS.TABLE_COLUMNS_MAX + 1 }, () => "step"),
        rows: [],
        mark: null,
      },
      "a header cell of 15 characters": {
        ...TABLE,
        header: ["x".repeat(LIMITS.TABLE_HEADER_CELL_CHARS_MAX + 1), ...TABLE.header.slice(1)],
      },
      "a row cell of 29 characters": {
        ...TABLE,
        rows: [
          ["x".repeat(LIMITS.TABLE_ROW_CELL_CHARS_MAX + 1), ...TABLE.rows[0].slice(1)],
          ...TABLE.rows.slice(1),
        ],
      },
      "nine rows": { ...TABLE, rows: [...TABLE.rows, TABLE.rows[0]] },
      "a row that is a string": { ...TABLE, rows: ["a, b, c, d, e, f"], mark: null },
      "a step of 91 characters": { ...CHAIN, steps: ["x".repeat(91)], mark: null },
      "seven steps": { ...CHAIN, steps: [...CHAIN.steps, "one more"] },
      "a string holding a newline": { ...CHAIN, steps: ["first\nsecond"], mark: null },
      "a string holding an accent": { ...ARRAY, cells: ["caf\u00e9", ...cells.slice(1)] },
      "an empty string": { ...CHAIN, steps: [""], mark: null },
      "a list with a hole": { ...CHAIN, steps: structuredClone([, "second"]), mark: null },
      "a kind in a list": { ...CHAIN, kind: ["chain"] },
      "a mark past the last item": { ...CHAIN, mark: CHAIN.steps.length + 1 },
      "a mark on a table with no rows": { ...TABLE, rows: [], mark: 1 },
      "a mark of 0": { ...ARRAY, mark: 0 },
      "a mark that is a string": { ...ARRAY, mark: "9" },
      "a list": [ARRAY],
      "a string": "array",
      "nothing at all": undefined,
    }),
    [],
  );
});

test("checkParts refuses what is not an outline", () => {
  const rest = TWELVE.slice(1);
  assert.deepEqual(
    refused(checkParts, {
      "13 parts": [...TWELVE, { ...TWELVE[11], n: 13 }],
      "a state done": [{ ...TWELVE[0], state: "done" }, ...rest],
      "n out of order": [TWELVE[1], TWELVE[0], ...TWELVE.slice(2)],
      "n starting at 0": TWELVE.map((part) => ({ ...part, n: part.n - 1 })),
      "a name of 49 characters": [{ ...TWELVE[0], name: "x".repeat(49) }, ...rest],
      "a group that is a number": [{ ...TWELVE[0], group: 7 }],
      "a group of 33 characters": [
        { ...TWELVE[0], group: "g".repeat(LIMITS.OUTLINE_GROUP_NAME_CHARS_MAX + 1) },
      ],
      "five groups": TWELVE.map((part) => ({
        ...part,
        group: `group ${Math.ceil(part.n / 2.5)}`,
      })),
      "a name holding a tab": [{ ...TWELVE[0], name: "which\tmoves" }, ...rest],
      "an extra key": [{ ...TWELVE[0], note: "x" }, ...rest],
      "a missing group": [{ n: 1, name: "which moves", state: "here" }],
      "a part that is a list": [["which moves"]],
      "a list with a hole": structuredClone([, TWELVE[1]]),
      "an object": { parts: TWELVE },
      "null": null,
    }),
    [],
  );
});
