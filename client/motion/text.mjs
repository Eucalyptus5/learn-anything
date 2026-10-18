import { glyphRecords } from "./glyphs.mjs";
import { rendered } from "./labels.mjs";

const EM = 1000;
const PRINTABLE = /^[\x20-\x7e]*$/;
const VIEW_KEYS = "first,label,lines";
const LABEL_MAX = 40;
const LINES_MAX = 40;
const LINE_MAX = 120;
const FIRST_MAX = 999999;
const LEADING = 1.25;
const ASCENT = 0.875;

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

function printable(value, least, most) {
  return (
    typeof value === "string" &&
    value.length >= least &&
    value.length <= most &&
    PRINTABLE.test(value)
  );
}

// Only 0x20 to 0x7E typesets in the vendored monospace range; any other character asks MathJax
// for a range the page does not have.
function sourceView(view) {
  return (
    view !== null &&
    typeof view === "object" &&
    !Array.isArray(view) &&
    Object.keys(view).sort().join() === VIEW_KEYS &&
    printable(view.label, 1, LABEL_MAX) &&
    (view.first === null ||
      (Number.isInteger(view.first) && view.first >= 1 && view.first <= FIRST_MAX)) &&
    Array.isArray(view.lines) &&
    view.lines.length >= 1 &&
    view.lines.length <= LINES_MAX &&
    view.lines.every((line) => printable(line, 0, LINE_MAX))
  );
}

function rows({ label, first, lines }, glyphs) {
  const title = glyphs.get({ label });
  const digits = first === null ? 0 : String(first + lines.length - 1).length;
  const numbered = lines.map((line, n) => {
    if (first === null) return { result: glyphs.get({ code: line }), muted: 0 };
    const number = String(first + n);
    const result = glyphs.get({ code: `${number.padStart(digits)}  ${line}` });
    return { result, muted: number.length };
  });
  return [{ result: title, muted: Infinity }, ...numbered];
}

function failed(typed) {
  return typed.some(({ result }) => Object.hasOwn(result, "error"));
}

function natural(typed, theme) {
  const size = theme.text.small;
  const pad = theme.spacing[0];
  const widest = Math.max(...typed.map(({ result }) => result.width));
  return { w: (widest * size) / EM + 2 * pad, h: typed.length * LEADING * size + 2 * pad };
}

const code = {
  attach: null,
  view: sourceView,
  measure(object, ctx) {
    const typed = rows(object.view, ctx.glyphs);
    const texts = [ctx.theme.text.small];
    return failed(typed) ? { w: 0, h: 0, texts } : { ...natural(typed, ctx.theme), texts };
  },
  draw(object, ctx) {
    const typed = rows(object.view, ctx.glyphs);
    if (failed(typed)) return { error: `${object.name} could not be typeset` };
    const { box, theme } = ctx;
    const full = natural(typed, theme);
    const scale = Math.min(box.w / full.w, box.h / full.h);
    const [w, h] = [full.w * scale, full.h * scale];
    const size = theme.text.small * scale;
    const pad = theme.spacing[0] * scale;
    const points = [
      [box.x, box.y],
      [box.x + w, box.y],
      [box.x + w, box.y + h],
      [box.x, box.y + h],
    ];
    const panel = { kind: "stroke", points, width: "thin", role: "muted", opacity: 1 };
    const framed = { ...panel, progress: 1, closed: true };
    const records = [{ id: `${object.name}:panel`, record: framed }];
    let count = 0;
    for (const [row, { result, muted }] of typed.entries()) {
      const baseline = box.y + pad + (row * LEADING + ASCENT) * size;
      const at = { x: box.x + pad, y: baseline - (result.height * size) / EM, size };
      const placed = glyphRecords(result, { ...at, role: "primary", opacity: 1, reveal: 1 });
      for (const [n, { record }] of placed.entries()) {
        const role = n < muted ? "muted" : "primary";
        records.push({ id: `${object.name}:g:${count}`, record: { ...record, role } });
        count += 1;
      }
    }
    return { records, positions: {}, labels: [], dials: {} };
  },
};

export const TEXT = { prose, code };
