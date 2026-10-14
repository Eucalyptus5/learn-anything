import { checkRecord, partial, pathData, radius } from "./primitives.mjs";

const DOT_SEGMENTS = 32;

export class SurfaceFailure extends Error {
  constructor(reason) {
    super(`surface refused a record: ${reason}`);
    this.name = "SurfaceFailure";
    this.reason = reason;
  }
}

function circle([cx, cy], r) {
  return Array.from({ length: DOT_SEGMENTS }, (_, index) => {
    const angle = (2 * Math.PI * index) / DOT_SEGMENTS;
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
  });
}

function outline(record) {
  if (record.progress >= 1) return pathData(record.points, record.closed);
  const path = record.closed ? [...record.points, record.points[0]] : record.points;
  return pathData(partial(path, record.progress), false);
}

export function createSurface({ painter, theme, scheme = "light" }) {
  const records = new Map();
  let colors = theme.colors[scheme];

  const paint = {
    stroke(record, color) {
      if (record.progress <= 0) return;
      painter.path(outline(record), {
        stroke: color,
        width: theme.widths[record.width],
        opacity: record.opacity,
      });
    },
    fill(record, color) {
      painter.path(pathData(record.points, true), { fill: color, opacity: record.opacity });
    },
    dot(record, color) {
      const r = radius(record.size, theme);
      // A stage-coloured rim parts the dot from the curve it sits on.
      painter.path(pathData(circle(record.at, r + theme.widths.thin), true), {
        fill: colors.stage,
        opacity: record.opacity,
      });
      painter.path(pathData(circle(record.at, r), true), { fill: color, opacity: record.opacity });
    },
    glyph(record, color) {
      painter.path(record.d, {
        fill: color,
        opacity: record.opacity,
        transform: [record.scale, 0, 0, record.scale, record.x, record.y],
      });
    },
  };

  return {
    put(id, record) {
      const reason = checkRecord(record, theme) ?? (record.kind === "surface" ? "runtime" : null);
      if (reason !== null) throw new SurfaceFailure(reason);
      records.set(id, structuredClone(record));
    },
    drop(id) {
      records.delete(id);
    },
    present() {
      painter.begin(colors.stage);
      for (const record of records.values()) {
        if (record.opacity !== 0) paint[record.kind](record, colors[record.role]);
      }
      painter.end();
    },
    scheme(name) {
      colors = theme.colors[name];
    },
    held: () => [...records.keys()],
  };
}
