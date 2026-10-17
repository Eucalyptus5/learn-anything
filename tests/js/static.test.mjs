import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";

const MOTION = new URL("../../client/motion/", import.meta.url);
const MODULES = Object.fromEntries(
  readdirSync(MOTION)
    .filter((name) => name.endsWith(".mjs"))
    .map((name) => [name, readFileSync(new URL(name, MOTION), "utf8")]),
);

const SHADOWED = "fetch, XMLHttpRequest, WebSocket, EventSource, importScripts, indexedDB, caches";

function holding(...needles) {
  return Object.entries(MODULES)
    .filter(([, source]) => needles.some((needle) => source.includes(needle)))
    .map(([name]) => name);
}

test("the scan covers the runtime modules", () => {
  for (const name of ["libs.mjs", "painter.mjs", "runtime.mjs", "typeset.mjs"]) {
    assert.ok(Object.hasOwn(MODULES, name), name);
  }
});

test("no module names a tex input, a nofont bundle or the granular loader", () => {
  assert.deepEqual(
    holding("input/tex", "tex-svg", "tex-mml", "nofont", "output/svg", "startup.js"),
    [],
  );
});

test("the MathJax configuration always caches no font", () => {
  const none = /fontCache\s*:\s*["']none["']/;
  assert.match(MODULES["libs.mjs"], none);
  for (const [name, source] of Object.entries(MODULES)) {
    for (const match of source.matchAll(/fontCache[^,}\n]*/g)) {
      assert.match(match[0], none, name);
    }
  }
});

test("no module fetches, loads fonts or imports dynamically", () => {
  const custom = MODULES["custom.mjs"];
  assert.equal(custom.split(SHADOWED).length, 2);
  const sources = { ...MODULES, "custom.mjs": custom.replace(SHADOWED, "") };
  const needles = ["@font-face", "fetch(", "XMLHttpRequest", "import("];
  const hits = Object.entries(sources).filter(([, source]) =>
    needles.some((needle) => source.includes(needle)),
  );
  assert.deepEqual(hits.map(([name]) => name), []);
});

test("only the painter draws, and it draws no text", () => {
  assert.deepEqual(holding("getContext", "Path2D"), ["painter.mjs"]);
  assert.deepEqual(holding("fillText", "strokeText", "measureText", "drawImage"), []);
});

test("no module reads a duration from the theme but the stagger ratio", () => {
  for (const [name, source] of Object.entries(MODULES)) {
    for (const match of source.matchAll(/durations(?:\s*\.\s*\w+|\s*\[[^\]]*\])?/g)) {
      const allowed =
        match[0] === "durations.stagger" ||
        (name === "runtime.mjs" && match[0] === "durations.change");
      assert.ok(allowed, `${name}: ${match[0]}`);
    }
  }
});

test("d3 is used only for collision", () => {
  const members = new Set(["forceSimulation", "forceCollide", "forceX", "forceY", "randomLcg"]);
  for (const [name, source] of Object.entries(MODULES)) {
    for (const match of source.matchAll(/(?<![\w/])d3\s*\.\s*(\w+)/g)) {
      assert.ok(members.has(match[1]), `${name}: d3.${match[1]}`);
    }
  }
});

test("only page.mjs creates script elements, each beside one of its literal vendor paths", () => {
  assert.deepEqual(holding("createElement(\"script\")", "createElement('script')"), ["page.mjs"]);
  const source = MODULES["page.mjs"];
  const created = source.match(/createElement\(\s*["'`]script["'`]\s*\)/g);
  const beside = [...source.matchAll(/createElement\("script"\),\s*"(\/vendor\/[^"]+)"/g)];
  assert.equal(beside.length, created.length);
  assert.deepEqual(
    beside.map((match) => match[1]),
    [
      "/vendor/mathjax/svg/dynamic/double-struck.js",
      "/vendor/mathjax/svg/dynamic/script.js",
      "/vendor/mathjax/svg/dynamic/monospace.js",
      "/vendor/mathjax/mml-svg.js",
      "/vendor/dagre.min.js",
      "/vendor/d3.min.js",
    ],
  );
});
