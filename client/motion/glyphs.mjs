const EM = 1000;

export function canonical(value) {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value !== null && typeof value === "object") {
    const pairs = Object.keys(value)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${canonical(value[key])}`);
    return `{${pairs.join(",")}}`;
  }
  return JSON.stringify(value);
}

export function drawnName(name) {
  return name.replaceAll("_", " ");
}

export function createGlyphCache(typeset) {
  const results = new Map();
  return {
    get(input) {
      const key = canonical(input);
      if (!results.has(key)) results.set(key, typeset(input));
      return results.get(key);
    },
    calls: () => results.size,
  };
}

export function glyphRecords(result, { x, y, size, role, opacity, reveal }) {
  const scale = size / EM;
  const total = result.glyphs.length;
  // reveal * total can land a hair above a whole number (0.1 * 30), which would show one too many.
  const shown = Math.min(total, Math.max(0, Math.ceil(reveal * total - 1e-9)));
  return result.glyphs.slice(0, shown).map((glyph, index) => ({
    id: `g:${index}`,
    record: {
      kind: "glyph",
      id: glyph.id,
      d: glyph.d,
      x: x + scale * glyph.x,
      y: y + scale * (result.height + glyph.y),
      scale,
      role,
      opacity,
    },
  }));
}
