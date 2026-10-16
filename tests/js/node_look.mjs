import { readFileSync } from "node:fs";

import { manualClock } from "../../client/motion/clock.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { commanded, played, shown } from "../../client/motion/look.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import { recordingSurface } from "./doubles.mjs";
import { classic, mathjax } from "./vendor.mjs";

const THEME = JSON.parse(readFileSync(new URL("../../tutor/motion/theme.json", import.meta.url)));
const TYPESET = createTypeset(await mathjax());
const LIBS = { d3: classic("d3.min.js", "d3"), dagre: classic("dagre.min.js", "dagre") };
const { scene, motion, variants } = JSON.parse(readFileSync(0, "utf8"));

function reported(result) {
  return result.report === null ? { error: result.reason } : result.report;
}

// Answers are shaped as host.mjs shapes them for look.html, with the runtime in this process.
async function loaded() {
  const runtime = createRuntime({
    surface: recordingSurface(),
    clock: manualClock(),
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: LIBS,
  });
  const host = {
    command: async (op, args) => reported(runtime.command(op, args)),
    tick: async (ms) => {
      const result = runtime.command("tick", { ms });
      return result.report === null ? reported(result) : null;
    },
    probe: async () => reported(runtime.command("probe", {})),
  };
  const look = { scene_id: "look", version: 1, data: scene };
  const answer = await commanded(host, "load", { scene: look });
  return { host, answer };
}

const steps = Array.from({ length: scene.steps.length }, (_, i) => i + 1);
const { host, answer: opening } = await loaded();
const result = { opening, steps: [], restore: [], variants: [], errors: [], ms: 0 };
for (const n of steps) {
  const { samples, end } = await played(host, n, motion, false);
  result.steps.push({ n, samples, end, screenshot: null });
}
for (const n of steps) {
  const { host: fresh } = await loaded();
  result.restore.push({ n, show: await shown(fresh, n, null, false) });
}
for (const variant of variants) {
  const gathered = { name: variant.name, ends: [] };
  result.variants.push(gathered);
  for (const n of steps) {
    const { host: fresh } = await loaded();
    gathered.ends.push(await shown(fresh, n, variant, false));
  }
}
console.log(JSON.stringify(result));
