import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import { mathjaxConfig } from "../../client/motion/libs.mjs";

const VENDOR = fileURLToPath(new URL("../../client/vendor/", import.meta.url));
const RANGES = [
  "svg/dynamic/double-struck.js",
  "svg/dynamic/script.js",
  "svg/dynamic/monospace.js",
  "adaptors/liteDOM.js",
];
const ran = new Set();
let started = null;

export function classic(path, name) {
  if (!ran.has(path)) {
    const file = VENDOR + path;
    if (!existsSync(file)) {
      throw new Error(
        `client/vendor/${path} is missing; run uv run python scripts/fetch_client_assets.py`,
      );
    }
    vm.runInThisContext(readFileSync(file, "utf8"), { filename: path });
    ran.add(path);
  }
  return globalThis[name];
}

function requireRange(name) {
  const range = RANGES.find((path) => name.endsWith(path));
  if (range === undefined) throw new Error(`${name} is not a vendored range`);
  classic(`mathjax/${range}`, "MathJax");
  return {};
}

export function mathjax() {
  if (started === null) {
    const config = mathjaxConfig(requireRange);
    config.loader.paths = { mathjax: `${VENDOR}mathjax` };
    config.loader.load = ["adaptors/liteDOM"];
    globalThis.MathJax = config;
    started = classic("mathjax/mml-svg.js", "MathJax").startup.promise.then(
      () => globalThis.MathJax,
    );
  }
  return started;
}
