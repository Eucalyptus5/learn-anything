import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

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

function fill(x) {
  return {
    kind: "fill",
    points: [
      [x, 0],
      [x + 10, 0],
      [x + 10, 10],
    ],
    role: "primary",
    opacity: 1,
  };
}

function mount() {
  const painter = recordingPainter();
  return { painter, surface: createSurface({ painter, theme: THEME }) };
}

test("present paints in put order with colours resolved in the scheme", () => {
  const { painter, surface } = mount();
  const b = fill(0);
  surface.put("b", b);
  surface.put("a", fill(100));
  surface.put("b", fill(200));
  b.points[0][0] = 999;
  surface.present();
  const light = painter.log.splice(0);
  assert.deepEqual(surface.held(), ["b", "a"]);
  assert.deepEqual(light, [
    ["begin", THEME.colors.light.stage],
    [
      "path",
      "M 200.000 0.000 L 210.000 0.000 L 210.000 10.000 Z",
      { fill: THEME.colors.light.primary, opacity: 1 },
    ],
    [
      "path",
      "M 100.000 0.000 L 110.000 0.000 L 110.000 10.000 Z",
      { fill: THEME.colors.light.primary, opacity: 1 },
    ],
    ["end"],
  ]);

  surface.scheme("dark");
  surface.present();
  assert.equal(painter.log[0][1], THEME.colors.dark.stage);
  assert.deepEqual(
    painter.log.filter(([call]) => call === "path").map(([, , style]) => style.fill),
    [THEME.colors.dark.primary, THEME.colors.dark.primary],
  );
});

test("a surface record put on the real surface is a runtime failure", () => {
  const { surface } = mount();
  const record = {
    kind: "surface",
    grid: [
      [
        [0, 0, 0],
        [1, 0, 0],
      ],
      [
        [0, 1, 0],
        [1, 1, 0],
      ],
    ],
    role: "muted",
    opacity: 1,
  };
  assert.throws(() => surface.put("s", record), { name: "SurfaceFailure", reason: "runtime" });
  assert.deepEqual(surface.held(), []);
});

test("drop removes a record and an unknown drop changes nothing", () => {
  const { painter, surface } = mount();
  surface.put("a", fill(0));
  surface.put("b", fill(100));
  surface.drop("a");
  surface.drop("missing");
  assert.deepEqual(surface.held(), ["b"]);
  surface.present();
  assert.deepEqual(
    painter.log.map(([call, d]) => (call === "path" ? d : call)),
    ["begin", "M 100.000 0.000 L 110.000 0.000 L 110.000 10.000 Z", "end"],
  );
});
