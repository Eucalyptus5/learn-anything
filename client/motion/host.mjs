import { liveClock, manualClock } from "./clock.mjs";
import { createLabelSolver } from "./labels.mjs";
import { librariesFrom, mathjaxConfig } from "./libs.mjs";
import { buildMath } from "./mathml.mjs";
import { canvasPainter } from "./painter.mjs";
import { createRuntime } from "./runtime.mjs";
import { createSurface } from "./surface.mjs";
import { createTypeset } from "./typeset.mjs";

const SCRIPTS = [
  "/vendor/mathjax/mml-svg.js",
  "/vendor/dagre.min.js",
  "/vendor/d3.min.js",
  "/vendor/mathjax/svg/dynamic/double-struck.js",
  "/vendor/mathjax/svg/dynamic/script.js",
];
const RANGES = ["svg/dynamic/double-struck.js", "svg/dynamic/script.js"];
const WARM = ["mathbb", "mathcal"].map((font) => ({
  kind: "row",
  items: [{ kind: "font", font, letter: "R" }],
}));

// The range files are already on the page as classic scripts, so MathJax's request for one only
// needs an answer; anything else it asks for would mean a fetch, which the page never makes.
function requireRange(name) {
  if (!RANGES.some((range) => name.endsWith(range))) {
    throw new Error(`${name} is not a vendored range`);
  }
  return {};
}

function loaded(doc, src) {
  const script = doc.createElement("script");
  script.src = src;
  script.async = false;
  const done = new Promise((resolve, reject) => {
    script.addEventListener("load", resolve, { once: true });
    script.addEventListener("error", () => reject(new Error(`${src} did not load`)), {
      once: true,
    });
  });
  doc.head.append(script);
  return done;
}

export async function realParts(container, { clock, theme, scheme }) {
  const doc = container.ownerDocument;
  const win = doc.defaultView;
  win.MathJax = mathjaxConfig(requireRange);
  await Promise.all(SCRIPTS.map((src) => loaded(doc, src)));
  await win.MathJax.startup.promise;
  for (const tree of WARM) await win.MathJax.mathml2svgPromise(buildMath(tree).mathml);
  const libs = librariesFrom(win);
  if (Object.hasOwn(libs, "error")) throw new Error(`${libs.error} is not on the page`);
  const canvas = doc.createElement("canvas");
  const ratio = win.devicePixelRatio || 1;
  const { width, height } = container.getBoundingClientRect();
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  Object.assign(canvas.style, { display: "block", width: "100%", height: "100%" });
  container.append(canvas);
  return {
    surface: createSurface({ painter: canvasPainter(canvas, theme), theme, scheme }),
    clock: clock === "live" ? liveClock(win) : manualClock(),
    typeset: createTypeset(libs.mathjax),
    libs,
    canvas,
  };
}

export function mountRuntime(container, { clock, theme, scheme }, parts = realParts) {
  const unsubscribes = [];
  const ready = parts(container, { clock, theme, scheme }).then((made) => {
    const tracked = {
      ...made.clock,
      onFrame(callback) {
        const unsubscribe = made.clock.onFrame(callback);
        unsubscribes.push(unsubscribe);
        return unsubscribe;
      },
    };
    const runtime = createRuntime({
      surface: made.surface,
      clock: tracked,
      typeset: made.typeset,
      theme,
      labels: createLabelSolver({ d3: made.libs.d3, theme }),
      libs: made.libs,
    });
    return { made, runtime };
  });

  function command(name, args) {
    return ready.then(({ runtime }) => {
      const result = runtime.command(name, args, null);
      return result.outcome === "dropped" ? { error: result.reason } : result.report;
    });
  }

  return {
    command,
    tick: (ms) =>
      command("tick", { ms }).then((answer) => (Object.hasOwn(answer, "error") ? answer : null)),
    probe: () => command("probe", {}),
    dispose: () =>
      ready.then(({ made }) => {
        for (const unsubscribe of unsubscribes) unsubscribe();
        if (typeof made.clock.stop === "function") made.clock.stop();
        made.canvas.remove();
      }),
  };
}
