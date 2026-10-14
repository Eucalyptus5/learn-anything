import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { checkRecord, partial } from "../../client/motion/primitives.mjs";
import { createSurface } from "../../client/motion/surface.mjs";

const THEME = JSON.parse(
  readFileSync(new URL("../../tutor/motion/theme.json", import.meta.url), "utf8"),
);

function recordingPainter() {
  const log = [];
  return {
    log,
    begin(color) {
      log.push(["begin", color]);
    },
    path(d, style) {
      log.push(["path", d, style]);
    },
    end() {
      log.push(["end"]);
    },
  };
}

function mount(theme = THEME) {
  const painter = recordingPainter();
  return { painter, surface: createSurface({ painter, theme }) };
}

function stroke(fields = {}) {
  return {
    kind: "stroke",
    points: [
      [0, 0],
      [10, 0],
    ],
    width: "regular",
    role: "primary",
    opacity: 1,
    progress: 1,
    closed: false,
    ...fields,
  };
}

function dot(fields = {}) {
  return { kind: "dot", at: [100, 50], size: "regular", role: "accent", opacity: 1, ...fields };
}

function glyph(fields = {}) {
  return {
    kind: "glyph",
    id: "t3",
    d: "M0 0L1 1",
    x: 10,
    y: 20,
    scale: 0.03,
    role: "primary",
    opacity: 1,
    ...fields,
  };
}

function paths(painter) {
  return painter.log.filter(([call]) => call === "path");
}

function vertices(d) {
  return [...d.matchAll(/[ML] (-?[\d.]+) (-?[\d.]+)/g)].map(([, x, y]) => [Number(x), Number(y)]);
}

test("a stroke at progress p is the prefix of its arc length", () => {
  const path = [
    [0, 0],
    [1, 0],
    [1, 1],
  ];
  assert.deepEqual(partial(path, 0.75), [
    [0, 0],
    [1, 0],
    [1, 0.5],
  ]);
  assert.deepEqual(partial(path, 0), []);
  assert.deepEqual(partial(path, 1), path);
  assert.deepEqual(
    partial(
      [
        [0, 0, 0],
        [0, 0, 2],
      ],
      0.5,
    ),
    [
      [0, 0, 0],
      [0, 0, 1],
    ],
  );
});

test("a role outside the theme is refused before anything is put", () => {
  const { painter, surface } = mount();
  assert.throws(() => surface.put("a", stroke({ role: "#ff0000" })), {
    name: "SurfaceFailure",
    reason: "role",
  });
  assert.deepEqual(surface.held(), []);
  surface.present();
  assert.deepEqual(painter.log, [["begin", THEME.colors.light.stage], ["end"]]);
});

test("no record with a non-finite number reaches put", () => {
  const { surface } = mount();
  const records = [
    stroke({
      points: [
        [0, 0],
        [0, Number.NaN],
      ],
    }),
    dot({ at: [Number.POSITIVE_INFINITY, 0] }),
    glyph({ scale: Number.NEGATIVE_INFINITY }),
  ];
  for (const [index, record] of records.entries()) {
    assert.throws(() => surface.put(`r${index}`, record), {
      name: "SurfaceFailure",
      reason: "nonfinite",
    });
  }
  assert.deepEqual(surface.held(), []);
});

test("a surface record is a grid of equal rows of three-number points", () => {
  const record = (grid) => ({ kind: "surface", grid, role: "muted", opacity: 1 });
  assert.equal(
    checkRecord(
      record([
        [
          [0, 0, 0],
          [1, 0, 0],
        ],
        [
          [0, 1, 0],
          [1, 1, 0],
        ],
      ]),
      THEME,
    ),
    null,
  );
  const ragged = record([
    [
      [0, 0, 0],
      [1, 0, 0],
    ],
    [[0, 1, 0]],
  ]);
  const flat = record([
    [
      [0, 0],
      [1, 0],
    ],
    [
      [0, 1],
      [1, 1],
    ],
  ]);
  const four = stroke({
    points: [
      [0, 0, 0, 0],
      [1, 0, 0, 0],
    ],
  });
  assert.equal(checkRecord(ragged, THEME), "shape");
  assert.equal(checkRecord(flat, THEME), "shape");
  assert.equal(checkRecord(four, THEME), "shape");
});

test("widths and dot radii come from the theme's named sizes", () => {
  const { painter, surface } = mount();
  surface.put("line", stroke({ width: "bold" }));
  surface.put("dot", dot({ size: "regular" }));
  surface.present();
  const [[, , line], [, ring, edge], [, d, filled]] = paths(painter);
  assert.equal(line.width, 7);
  assert.equal(filled.fill, THEME.colors.light.accent);
  const corners = vertices(d);
  assert.equal(corners.length, 32);
  assert.match(d, /Z$/);
  for (const [x, y] of corners) {
    assert.ok(Math.abs(Math.hypot(x - 100, y - 50) - 10) < 1e-2, `${x} ${y}`);
  }
  assert.equal(edge.fill, THEME.colors.light.stage);
  for (const [x, y] of vertices(ring)) {
    assert.ok(Math.abs(Math.hypot(x - 100, y - 50) - 12) < 1e-2, `${x} ${y}`);
  }

  const wider = structuredClone(THEME);
  wider.widths.bold = 9;
  const other = mount(wider);
  other.surface.put("line", stroke({ width: "bold" }));
  other.surface.present();
  assert.equal(paths(other.painter)[0][2].width, 9);

  assert.equal(checkRecord(stroke({ width: "huge" }), THEME), "shape");
  assert.equal(checkRecord(dot({ size: "huge" }), THEME), "shape");
});

test("a faded dot fades its stage-coloured edge with it in either scheme", () => {
  const { painter, surface } = mount();
  surface.put("dot", dot({ opacity: 0.6, role: "highlight" }));
  surface.scheme("dark");
  surface.present();
  const [[, , edge], [, , filled]] = paths(painter);
  assert.deepEqual(edge, { fill: THEME.colors.dark.stage, opacity: 0.6 });
  assert.deepEqual(filled, { fill: THEME.colors.dark.highlight, opacity: 0.6 });
});

test("a glyph record carries an id and path data and never text", () => {
  assert.equal(checkRecord(glyph(), THEME), null);
  assert.equal(checkRecord(glyph({ text: "a" }), THEME), "shape");
  const { id, ...anonymous } = glyph();
  assert.equal(id, "t3");
  assert.equal(checkRecord(anonymous, THEME), "shape");
});

test("an empty path or a kind that is not a name is refused", () => {
  const { painter, surface } = mount();
  const empty = stroke({ points: [], progress: 0.5, closed: true });
  assert.equal(checkRecord(empty, THEME), "shape");
  assert.throws(() => surface.put("a", empty), { reason: "shape" });
  const hollow = { kind: "fill", points: [], role: "primary", opacity: 1 };
  assert.equal(checkRecord(hollow, THEME), "shape");
  assert.equal(checkRecord(dot({ kind: ["dot"] }), THEME), "kind");
  surface.present();
  assert.deepEqual(surface.held(), []);
  assert.deepEqual(paths(painter), []);
});
