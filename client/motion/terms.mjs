import { canonical } from "./glyphs.mjs";
import { children } from "./mathml.mjs";

const GLYPHLESS = new Set(["row", "scripts"]);

export function groups(tree) {
  const entries = [];
  function walk(node) {
    const entry = { id: `t${entries.length}`, kind: node.kind, key: canonical(node), end: 0 };
    entries.push(entry);
    children(node).forEach(walk);
    entry.end = entries.length;
  }
  walk(tree);
  return entries;
}

export function matchTerms(from, to) {
  const source = groups(from);
  const target = groups(to);
  const used = source.map(() => false);
  const whole = source[0].key === target[0].key;
  const moves = [];
  const fadeIn = [];
  let at = 0;
  while (at < target.length) {
    const entry = target[at];
    const free =
      entry.kind !== "row" || (at === 0 && whole)
        ? source.findIndex(
            (candidate, index) =>
              candidate.key === entry.key && !used.slice(index, candidate.end).some(Boolean),
          )
        : -1;
    if (free === -1) {
      if (!GLYPHLESS.has(entry.kind)) fadeIn.push(entry.id);
      at += 1;
      continue;
    }
    moves.push([source[free].id, entry.id]);
    used.fill(true, free, source[free].end);
    at = entry.end;
  }
  const fadeOut = source
    .filter((entry, index) => !used[index] && !GLYPHLESS.has(entry.kind))
    .map((entry) => entry.id);
  return { moves, fadeOut, fadeIn };
}
