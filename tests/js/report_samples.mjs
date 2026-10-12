import { readFileSync, readdirSync } from "node:fs";

import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface } from "./doubles.mjs";
import { classic } from "./vendor.mjs";

function read(url) {
  return JSON.parse(readFileSync(url, "utf8"));
}

const THEME = read(new URL("../../tutor/motion/theme.json", import.meta.url));
const SCENES = new URL("./fixtures/scenes/", import.meta.url);
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const FRAME = 50;
const SETTLE = 20000;
const EQ = read(new URL("squares.json", SCENES)).scene.objects.find((each) => each.name === "eq");
const SAMPLE = { sample: { ...EQ, name: "sample" } };

function print(report) {
  if (report !== null) console.log(JSON.stringify(report));
}

function sampled(name, data) {
  const clock = manualClock(FRAME);
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ d3: D3, theme: THEME }),
    libs: { dagre: DAGRE, d3: D3 },
  });
  const settle = () => {
    for (let waited = 0; !runtime.probe().settled && waited < SETTLE; waited += FRAME) {
      clock.advance(FRAME);
    }
  };
  const scene = { scene_id: name, version: 1, data };
  const live = data.dials.find((dial) => dial.live);
  print(runtime.load(scene).report);
  if (data.steps.length > 0) {
    print(runtime.play(1, { audio_ms: 1000 }).report);
    clock.advance(3 * FRAME);
    print(runtime.probe());
    settle();
  }
  print(runtime.show(0).report);
  if (live !== undefined) {
    const value = Array.isArray(live.value) ? live.value : (live.low + live.high) / 2;
    print(runtime.set(live.name, value).report);
    settle();
    print(runtime.hand(live.name).report);
    print(runtime.take(live.name).report);
  }
  print(runtime.draw(structuredClone(SAMPLE)).report);
  print(runtime.clear("sample").report);
  const keep = data.objects.map((object) => object.name);
  print(runtime.transition(scene, keep).report);
  settle();
  print(runtime.probe());
}

for (const file of readdirSync(SCENES).filter((each) => each.endsWith(".json")).sort()) {
  sampled(file.slice(0, -".json".length), read(new URL(file, SCENES)).scene);
}
