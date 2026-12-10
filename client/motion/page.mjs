import { layoutPicture } from "./board.mjs";
import { liveClock, manualClock } from "./clock.mjs";
import { admitTable } from "./custom.mjs";
import { start } from "./frame.mjs";
import { createGlyphCache } from "./glyphs.mjs";
import { createLabelSolver } from "./labels.mjs";
import { librariesFrom, mathjaxConfig } from "./libs.mjs";
import { canvasPainter } from "./painter.mjs";
import { createRuntime } from "./runtime.mjs";
import { SurfaceFailure, createSurface } from "./surface.mjs";
import { createTypeset } from "./typeset.mjs";

const WARM = ["double-struck", "script", "monospace"].map(
  (variant) => `<math><mi mathvariant="${variant}">R</mi></math>`,
);

function loaded(script, src) {
  script.src = src;
  script.async = false;
  const done = new Promise((resolve, reject) => {
    script.addEventListener("load", resolve, { once: true });
    script.addEventListener("error", () => reject(new Error(`${src} did not load`)), {
      once: true,
    });
  });
  document.head.append(script);
  return done;
}

// MathJax asks for a font range by a path under its own root; only the vendored ranges are
// answered, each by its literal route, so the loader never builds a URL from what it is handed.
function requireRange(path) {
  if (path.endsWith("svg/dynamic/double-struck.js")) {
    return loaded(
      document.createElement("script"),
      "/vendor/mathjax/svg/dynamic/double-struck.js",
    ).then(() => ({}));
  }
  if (path.endsWith("svg/dynamic/script.js")) {
    return loaded(
      document.createElement("script"),
      "/vendor/mathjax/svg/dynamic/script.js",
    ).then(() => ({}));
  }
  if (path.endsWith("svg/dynamic/monospace.js")) {
    return loaded(
      document.createElement("script"),
      "/vendor/mathjax/svg/dynamic/monospace.js",
    ).then(() => ({}));
  }
  return Promise.reject(new Error(`${path} is not a vendored range`));
}

window.MathJax = mathjaxConfig(requireRange);
await Promise.all([
  loaded(document.createElement("script"), "/vendor/mathjax/mml-svg.js"),
  loaded(document.createElement("script"), "/vendor/dagre.min.js"),
  loaded(document.createElement("script"), "/vendor/d3.min.js"),
]);
await window.MathJax.startup.promise;
// Typesetting is synchronous and cannot wait for a range, so each one is loaded and warmed here.
for (const mathml of WARM) await window.MathJax.mathml2svgPromise(mathml);
const libs = librariesFrom(window);
if (Object.hasOwn(libs, "error")) throw new Error(`${libs.error} is not on the page`);

function spawn(text) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/javascript" }));
  const worker = new Worker(url);
  URL.revokeObjectURL(url);
  return worker;
}

const timers = {
  setTimeout: (callback, ms) => window.setTimeout(callback, ms),
  clearTimeout: (handle) => window.clearTimeout(handle),
};

async function tables(pieces, theme) {
  const built = { tables: {}, failures: {} };
  for (const piece of pieces) {
    const result = await admitTable(piece, { spawn, theme, timers });
    if (result.ok) built.tables[piece.name] = result.table;
    else built.failures[piece.name] = result.reason;
  }
  return built;
}

function createBoard({ surface, theme, typeset }) {
  let held = [];
  function clear() {
    for (const id of held) surface.drop(id);
    held = [];
  }
  return (picture) => {
    // The cache lives for one layout, so a lesson's pictures do not pile up in the frame.
    const glyphs = createGlyphCache(typeset);
    const { records, size } = layoutPicture(picture, { theme, glyphs });
    clear();
    try {
      for (const { id, record } of records) {
        surface.put(id, record);
        held.push(id);
      }
    } catch (error) {
      if (!(error instanceof SurfaceFailure)) throw error;
      clear();
      surface.present();
      return { ok: false, reason: "surface" };
    }
    surface.present();
    return { ok: true, kind: picture === null ? null : picture.kind, size };
  };
}

function build({ clock, theme, scheme, custom = false }) {
  const canvas = document.createElement("canvas");
  Object.assign(canvas.style, {
    display: "block",
    position: "fixed",
    left: "0",
    top: "0",
    width: "100%",
    height: "100%",
  });
  document.body.append(canvas);
  function fitted() {
    const ratio = window.devicePixelRatio;
    const width = Math.round(canvas.clientWidth * ratio);
    const height = Math.round(canvas.clientHeight * ratio);
    if (canvas.width === width && canvas.height === height) return false;
    canvas.width = width;
    canvas.height = height;
    return true;
  }
  fitted();
  const bare = createSurface({ painter: canvasPainter(canvas, theme), theme, scheme });
  let presented = () => {};
  const surface = {
    ...bare,
    present() {
      bare.present();
      presented();
    },
  };
  new ResizeObserver(() => {
    if (fitted()) surface.present();
  }).observe(canvas);
  const typeset = createTypeset(libs.mathjax);
  const runtime = createRuntime({
    surface,
    clock: clock === "live" ? liveClock(window) : manualClock(),
    typeset,
    theme,
    labels: createLabelSolver({ theme }),
    libs,
  });
  const board = createBoard({ surface, theme, typeset });
  return {
    ...runtime,
    command(op, args, stamp) {
      if (op === "board") return board(args.picture);
      if (custom && op === "tables") return tables(args.pieces, theme);
      return runtime.command(op, args, stamp);
    },
    onPresent(callback) {
      presented = callback;
    },
  };
}

start(window, build);
