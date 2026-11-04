import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";
import { classic } from "./vendor.mjs";

const THEME = read("../../tutor/motion/theme.json");
const FRAME = 50;
const DAGRE = classic("dagre.min.js", "dagre");

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

function ref(name) {
  return { index: null, kind: "ref", name };
}

function tuple(...items) {
  return { kind: "tuple", items };
}

function list(...items) {
  return { kind: "list", items };
}

function number(value) {
  return { kind: "number", value };
}

function text(value) {
  return { kind: "text", text: value, line: 1, column: 1 };
}

// A fixture with one of its names renamed everywhere it stands, parts and dials alike.
function renamed(fixture, from, to) {
  const whole = JSON.stringify(read(`./fixtures/scenes/${fixture}.json`).scene);
  return JSON.parse(whole.replaceAll(`"${from}"`, `"${to}"`).replaceAll(`.${from}"`, `.${to}"`));
}

function resettled(fixture, name, settings) {
  const scene = read(`./fixtures/scenes/${fixture}.json`).scene;
  const object = scene.objects.find((each) => each.name === name);
  Object.assign(object.settings, settings);
  return scene;
}

const BLOCKS = [
  ["part_bar", "trip", () => renamed("part_bar", "walk", "walk_home"), "walk home"],
  [
    "a stacked part_bar's bar",
    "trip",
    () =>
      resettled("part_bar", "trip", {
        items: list(tuple(ref("first_try"), list(tuple(ref("unit"), number(12))))),
      }),
    "first try",
  ],
  ["funnel", "signup", () => renamed("funnel", "visitors", "site_visitors"), "site visitors 1000"],
  ["pie", "budget", () => renamed("pie", "rent", "flat_rent"), "flat rent"],
  ["venn", "pets", () => renamed("venn", "cats", "cat_owners"), "cat owners"],
  ["balance", "s", () => renamed("balance", "x", "small_box"), "small box"],
  ["graph", "g", () => renamed("graph", "north", "north_gate"), "north gate"],
  ["queue", "q", () => renamed("queue", "a", "first_job"), "first job"],
  ["stack", "calls", () => renamed("stack", "main", "main_call"), "main call"],
  ["tree", "t", () => renamed("tree", "Rose", "Rose_Lee"), "Rose Lee"],
  [
    "array",
    "xs",
    () => resettled("array", "xs", { items: list(ref("next_up"), number(2)) }),
    "next up",
  ],
  [
    "table",
    "pages",
    () =>
      resettled("table", "pages", {
        items: list(tuple(text("who"), text("cups")), tuple(ref("will_pay"), number(2))),
      }),
    "will pay",
  ],
  [
    "a board's cells and headers",
    "maze",
    () =>
      resettled("grid", "maze", {
        items: list(list(ref("cold_room"), number(2)), list(number(3), number(4))),
        x: list(ref("left_side"), ref("right_side")),
        y: list(ref("top_row"), ref("low_row")),
      }),
    ["cold room", "left side", "right side", "top row", "low row"],
  ],
  ["pipeline", "link", () => renamed("pipeline", "sender", "first_sender"), "first sender"],
  ["cycle", "water", () => renamed("cycle", "evaporation", "sea_evaporation"), "sea evaporation"],
  ["particle_box", "gas", () => renamed("particle_box", "oxygen", "hot_oxygen"), "hot oxygen 40"],
  ["pictogram", "crowd", () => renamed("pictogram", "sick", "very_sick"), "very sick 10"],
  ["bars", "scores", () => renamed("bars", "cat", "black_cat"), "black cat"],
  ["layers", "earth", () => renamed("layers", "crust", "outer_crust"), "outer crust"],
  ["shape", "abc", () => renamed("shape", "A", "north_end"), "north end"],
];

function asked(scene) {
  const fixed = fixedTypeset();
  const labels = [];
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock,
    typeset: (input) => {
      if (Object.hasOwn(input, "label")) labels.push(input.label);
      return fixed(input);
    },
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE },
  });
  const loaded = runtime.load({ scene_id: "names", version: 1, data: scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded).slice(0, 400));
  const shown = runtime.show(scene.steps.length);
  assert.equal(shown.outcome, "fired", JSON.stringify(shown).slice(0, 400));
  assert.equal(shown.report.failed, null);
  clock.advance(FRAME);
  return labels;
}

test("no drawn name reaches the typesetter with an underscore", async (t) => {
  for (const [what, name, scene, words] of BLOCKS) {
    await t.test(what, () => {
      const built = scene();
      const quoted = built.objects.find((each) => each.name === name);
      quoted.settings.label = text("a_b");
      const labels = asked(built);
      for (const word of [words].flat()) {
        assert.ok(labels.includes(word), `${word} is not in ${labels.join()}`);
      }
      const left = labels.filter((label) => label.includes("_"));
      assert.deepEqual([...new Set(left)], ["a_b"]);
    });
  }
});
