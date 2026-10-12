import { liveClock, manualClock } from "./clock.mjs";
import { createLabelSolver } from "./labels.mjs";
import { librariesFrom, mathjaxConfig } from "./libs.mjs";
import { canvasPainter } from "./painter.mjs";
import { createRuntime } from "./runtime.mjs";
import { createSurface } from "./surface.mjs";
import { createTypeset } from "./typeset.mjs";

const SCRIPTS = ["/vendor/mathjax/mml-svg.js", "/vendor/dagre.min.js", "/vendor/d3.min.js"];
const RANGES = [
  ["svg/dynamic/double-struck.js", "/vendor/mathjax/svg/dynamic/double-struck.js"],
  ["svg/dynamic/script.js", "/vendor/mathjax/svg/dynamic/script.js"],
];
const WARM = ["double-struck", "script"].map(
  (variant) => `<math><mi mathvariant="${variant}">R</mi></math>`,
);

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

// MathJax asks for a font range by a path under its own root; only the two vendored ranges are
// answered, each by its literal route, so the loader never builds a URL from what it is handed.
export function rangeLoader(doc) {
  return (path) => {
    const range = RANGES.find(([ending]) => path.endsWith(ending));
    if (range === undefined) return Promise.reject(new Error(`${path} is not a vendored range`));
    return loaded(doc, range[1]).then(() => ({}));
  };
}

export async function realParts(container, { clock, theme, scheme }) {
  const doc = container.ownerDocument;
  const win = doc.defaultView;
  win.MathJax = mathjaxConfig(rangeLoader(doc));
  await Promise.all(SCRIPTS.map((src) => loaded(doc, src)));
  await win.MathJax.startup.promise;
  // Typesetting is synchronous and cannot wait for a range, so each one is loaded and warmed here.
  for (const mathml of WARM) await win.MathJax.mathml2svgPromise(mathml);
  const libs = librariesFrom(win);
  if (Object.hasOwn(libs, "error")) throw new Error(`${libs.error} is not on the page`);
  const canvas = doc.createElement("canvas");
  const ratio = win.devicePixelRatio;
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
        if (clock === "live") made.clock.stop();
        made.canvas.remove();
      }),
  };
}
