import { glyphRecords } from "./glyphs.mjs";

const EM = 1000;
const ASPECT = 16 / 10;
const DIGITS = 3;
const BAR = 0.6;
const FILL = 0.35;

function failed(object) {
  return { error: `${object.name} could not be drawn` };
}

function stroke(points, width, role) {
  return { kind: "stroke", points, width, role, opacity: 1, progress: 1, closed: false };
}

function lettering(result, prefix, x, y, size, role) {
  return glyphRecords(result, { x, y, size, role, opacity: 1, reveal: 1 }).map(
    ({ record }, n) => ({ id: `${prefix}:${n}`, record }),
  );
}

function written(value) {
  return String(Number(value.toPrecision(DIGITS)));
}

function scale(heights, range) {
  if (range !== undefined) return [range.low, range.high];
  const [low, high] = [Math.min(0, ...heights), Math.max(0, ...heights)];
  return low === high ? [0, 1] : [low, high];
}

// Each bar is outlined by two strokes that start on the baseline and meet at the middle of its
// top, so drawing it raises both sides from the baseline at once.
const bars = {
  attach: null,
  measure: (object, ctx) => ({ w: 0, h: 0, texts: [ctx.theme.text.small], aspect: ASPECT }),
  draw(object, ctx) {
    const { box, theme } = ctx;
    const name = object.name;
    const pairs = object.settings.items.items.map(({ items: [bar, height] }) => ({
      bar: bar.name,
      height: height.value,
    }));
    const [low, high] = scale(pairs.map(({ height }) => height), object.settings.range);
    const texts = [...pairs.map(({ bar }) => bar), written(low), written(high)].map((text) =>
      ctx.glyphs.get({ label: text }),
    );
    if (texts.some((result) => Object.hasOwn(result, "error"))) return failed(object);
    const names = texts.slice(0, pairs.length);
    const [lowText, highText] = texts.slice(pairs.length);
    const size = theme.text.small;
    const em = size / EM;
    const gap = theme.spacing[0];
    const tall = (result) => (result.height + result.depth) * em;
    const gutter = Math.max(lowText.width, highText.width) * em + gap;
    const top = box.y + tall(highText) / 2;
    const bottom = box.y + box.h - Math.max(...names.map(tall)) - gap;
    const plot = { x: box.x + gutter, y: top, w: box.w - gutter, h: bottom - top };
    if (plot.w <= 0 || plot.h <= 0) return failed(object);
    const at = (value) => plot.y + (plot.h * (high - value)) / (high - low);
    const base = at(0);
    const slot = plot.w / pairs.length;
    const wide = Math.min(slot * BAR, 2 * theme.spacing[4]);
    const every = Math.ceil((Math.max(...names.map((result) => result.width)) * em + gap) / slot);
    const fills = [];
    const rises = [];
    const glyphs = [];
    const parts = [];
    pairs.forEach(({ bar, height }, i) => {
      const middle = plot.x + slot * (i + 0.5);
      const [left, right, reach] = [middle - wide / 2, middle + wide / 2, at(height)];
      const corners = [
        [left, base],
        [right, base],
        [right, reach],
        [left, reach],
      ];
      fills.push({
        id: `${name}:fill:${i}`,
        record: { kind: "fill", points: corners, role: "accent", opacity: FILL },
      });
      for (const [n, side] of [left, right].entries()) {
        const points = [
          [side, base],
          [side, reach],
          [middle, reach],
        ];
        rises.push({ id: `${name}:rise:${i}:${n}`, record: stroke(points, "regular", "primary") });
      }
      if (i % every === 0) {
        const x = middle - (names[i].width * em) / 2;
        glyphs.push(...lettering(names[i], `${name}:name:${i}`, x, bottom + gap, size, "primary"));
      }
      const extent = { x: left, y: Math.min(base, reach), w: wide, h: Math.abs(base - reach) };
      parts.push({ name: `${name}.${bar}`, kind: "bar", box: extent });
    });
    const lines = [
      {
        id: `${name}:baseline`,
        record: stroke(
          [
            [plot.x, base],
            [plot.x + plot.w, base],
          ],
          "regular",
          "muted",
        ),
      },
      {
        id: `${name}:scale`,
        record: stroke(
          [
            [plot.x, at(low)],
            [plot.x, at(high)],
          ],
          "thin",
          "muted",
        ),
      },
    ];
    for (const [part, value, result] of [
      ["low", low, lowText],
      ["high", high, highText],
    ]) {
      const [x, y] = [plot.x - gap - result.width * em, at(value) - tall(result) / 2];
      glyphs.push(...lettering(result, `${name}:${part}`, x, y, size, "muted"));
    }
    return {
      records: [...fills, ...rises, ...lines, ...glyphs],
      positions: {},
      labels: [],
      dials: {},
      parts,
    };
  },
};

export const DATA = { bars };
