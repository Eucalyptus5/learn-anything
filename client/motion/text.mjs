import { glyphRecords } from "./glyphs.mjs";
import { rendered } from "./labels.mjs";

const EM = 1000;

// A slot shows the dial value at the endpoint the frame is heading to, as a label's does, so a
// turning dial never typesets the values it passes through.
function typeset(object, ctx) {
  return ctx.glyphs.get({ label: rendered(object.settings.value, {}, ctx.ends ?? ctx.values) });
}

function role(object, fallback) {
  return Object.hasOwn(object.settings, "color") ? object.settings.color.name : fallback;
}

const prose = {
  attach: null,
  measure(object, ctx) {
    const result = typeset(object, ctx);
    const size = ctx.theme.text.body;
    if (Object.hasOwn(result, "error")) return { w: 0, h: 0, texts: [size] };
    const scale = size / EM;
    return { w: result.width * scale, h: (result.height + result.depth) * scale, texts: [size] };
  },
  draw(object, ctx) {
    const result = typeset(object, ctx);
    if (Object.hasOwn(result, "error")) return { error: `${object.name} could not be evaluated` };
    const { box } = ctx;
    const scale = Math.min(box.w / result.width, box.h / (result.height + result.depth));
    const at = { x: box.x, y: box.y, size: scale * EM, role: role(object, "primary") };
    const records = glyphRecords(result, { ...at, opacity: 1, reveal: 1 }).map(
      ({ record }, n) => ({ id: `${object.name}:g:${n}`, record }),
    );
    return { records, positions: {}, labels: [], dials: {} };
  },
};

export const TEXT = { prose };
