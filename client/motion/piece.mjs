import { sample } from "./table.mjs";

function sized(object) {
  return object.settings.size.items.map((item) => item.value);
}

const RECORDS = {
  stroke: (points, role) => [
    { kind: "stroke", points, width: "regular", role, opacity: 1, progress: 1, closed: false },
  ],
  fill: (points, role) => [{ kind: "fill", points, role, opacity: 1 }],
  dot: (points, role) =>
    points.map((at) => ({ kind: "dot", at, size: "regular", role, opacity: 1 })),
};

const custom = {
  attach: null,
  measure(object) {
    const [w, h] = sized(object);
    return { w, h, texts: [], aspect: w / h };
  },
  draw(object, ctx) {
    const empty = { records: [], positions: {}, labels: [], dials: {} };
    const piece = ctx.custom.find((each) => each.name === object.name);
    if (piece === undefined || ctx.box === null) return empty;
    const { table } = piece;
    const dials = Object.fromEntries(table.dials.map((dial) => [dial, ctx.values[dial]]));
    const items = sample(table, dials);
    const stray = items.find((item) => !Object.hasOwn(RECORDS, item.kind));
    if (stray !== undefined) return { error: `${object.name} draws a ${stray.kind} item` };
    const [w, h] = sized(object);
    const { x, y, w: width, h: height } = ctx.box;
    const into = ([px, py]) => [x + (px * width) / w, y + (py * height) / h];
    const records = items
      .flatMap((item) => RECORDS[item.kind](item.points.map(into), item.role))
      .map((record, n) => ({ id: `${object.name}:item:${n}`, record }));
    return { ...empty, records };
  },
};

export const PIECES = { custom };
