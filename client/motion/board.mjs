export const LIMITS = Object.freeze({
  OUTLINE_PARTS_MIN: 3,
  OUTLINE_PARTS_FIRST_MAX: 10,
  OUTLINE_PARTS_MAX: 12,
  OUTLINE_GROUPS_MAX: 4,
  OUTLINE_PART_NAME_CHARS_MAX: 48,
  OUTLINE_GROUP_NAME_CHARS_MAX: 32,
  ARRAY_CELLS_MIN: 1,
  ARRAY_CELLS_MAX: 16,
  ARRAY_CELL_CHARS_MAX: 6,
  ARRAY_ARROWS_MAX: 3,
  ARRAY_ARROW_LABEL_CHARS_MAX: 10,
  TABLE_COLUMNS_MIN: 2,
  TABLE_COLUMNS_MAX: 6,
  TABLE_HEADER_CELL_CHARS_MAX: 14,
  TABLE_ROW_CELL_CHARS_MAX: 28,
  TABLE_ROWS_MAX: 8,
  CHAIN_STEPS_MAX: 6,
  CHAIN_STEP_CHARS_MAX: 90,
});

const PLAIN = /^[\x20-\x7e]+$/;
const STATES = ["left", "here", "passed"];

function keyed(value, expected) {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  return (
    Object.keys(value).length === expected.length &&
    expected.every((key) => Object.hasOwn(value, key))
  );
}

function text(value, cap) {
  return typeof value === "string" && value.length <= cap && PLAIN.test(value);
}

// every() passes over a hole, and a list that crossed postMessage can hold one
function listOf(value, min, max, fits) {
  if (!Array.isArray(value) || value.length < min || value.length > max) return false;
  for (let i = 0; i < value.length; i += 1) {
    if (!fits(value[i], i)) return false;
  }
  return true;
}

function within(value, count) {
  return Number.isInteger(value) && value >= 1 && value <= count;
}

function marks(mark, count) {
  return mark === null || within(mark, count);
}

function part(value, i) {
  return (
    keyed(value, ["n", "name", "group", "state"]) &&
    value.n === i + 1 &&
    text(value.name, LIMITS.OUTLINE_PART_NAME_CHARS_MAX) &&
    (value.group === null || text(value.group, LIMITS.OUTLINE_GROUP_NAME_CHARS_MAX)) &&
    STATES.includes(value.state)
  );
}

export function checkParts(value) {
  if (!listOf(value, 0, LIMITS.OUTLINE_PARTS_MAX, part)) return false;
  const groups = value.filter((one, i) => i === 0 || one.group !== value[i - 1].group);
  return groups.length <= LIMITS.OUTLINE_GROUPS_MAX;
}

function array(picture) {
  return (
    keyed(picture, ["kind", "cells", "arrows", "mark"]) &&
    listOf(picture.cells, LIMITS.ARRAY_CELLS_MIN, LIMITS.ARRAY_CELLS_MAX, (cell) =>
      text(cell, LIMITS.ARRAY_CELL_CHARS_MAX),
    ) &&
    listOf(
      picture.arrows,
      0,
      LIMITS.ARRAY_ARROWS_MAX,
      (arrow) =>
        keyed(arrow, ["label", "cell"]) &&
        text(arrow.label, LIMITS.ARRAY_ARROW_LABEL_CHARS_MAX) &&
        within(arrow.cell, picture.cells.length),
    ) &&
    marks(picture.mark, picture.cells.length)
  );
}

function table(picture) {
  return (
    keyed(picture, ["kind", "header", "rows", "mark"]) &&
    listOf(picture.header, LIMITS.TABLE_COLUMNS_MIN, LIMITS.TABLE_COLUMNS_MAX, (cell) =>
      text(cell, LIMITS.TABLE_HEADER_CELL_CHARS_MAX),
    ) &&
    listOf(picture.rows, 0, LIMITS.TABLE_ROWS_MAX, (row) =>
      listOf(row, picture.header.length, picture.header.length, (cell) =>
        text(cell, LIMITS.TABLE_ROW_CELL_CHARS_MAX),
      ),
    ) &&
    marks(picture.mark, picture.rows.length)
  );
}

function chain(picture) {
  return (
    keyed(picture, ["kind", "steps", "mark"]) &&
    listOf(picture.steps, 0, LIMITS.CHAIN_STEPS_MAX, (step) =>
      text(step, LIMITS.CHAIN_STEP_CHARS_MAX),
    ) &&
    marks(picture.mark, picture.steps.length)
  );
}

export function checkPicture(value) {
  if (value === null) return true;
  switch (value?.kind) {
    case "array":
      return array(value);
    case "table":
      return table(value);
    case "chain":
      return chain(value);
    default:
      return false;
  }
}
