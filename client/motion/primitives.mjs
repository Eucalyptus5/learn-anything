const KEYS = {
  stroke: ["closed", "kind", "opacity", "points", "progress", "role", "width"],
  fill: ["kind", "opacity", "points", "role"],
  dot: ["at", "kind", "opacity", "role", "size"],
  glyph: ["d", "id", "kind", "opacity", "role", "scale", "x", "y"],
  surface: ["grid", "kind", "opacity", "role"],
};

function numeric(values) {
  return values.every((value) => typeof value === "number");
}

function point(value, sizes = [2, 3]) {
  return Array.isArray(value) && sizes.includes(value.length) && numeric(value);
}

function polyline(value) {
  return (
    Array.isArray(value) &&
    value.length > 0 &&
    value.every((each) => point(each) && each.length === value[0].length)
  );
}

function grid(value) {
  return (
    Array.isArray(value) &&
    value.every(
      (row) =>
        Array.isArray(row) &&
        row.length === value[0].length &&
        row.every((each) => point(each, [3])),
    )
  );
}

function named(size, theme) {
  return typeof size === "string" && Object.hasOwn(theme.widths, size);
}

const SHAPES = {
  stroke: (record, theme) =>
    polyline(record.points) &&
    named(record.width, theme) &&
    numeric([record.opacity, record.progress]) &&
    typeof record.closed === "boolean",
  fill: (record) => polyline(record.points) && numeric([record.opacity]),
  dot: (record, theme) =>
    point(record.at) && named(record.size, theme) && numeric([record.opacity]),
  glyph: (record) =>
    typeof record.id === "string" &&
    typeof record.d === "string" &&
    numeric([record.x, record.y, record.scale, record.opacity]),
  surface: (record) => grid(record.grid) && numeric([record.opacity]),
};

export function checkRecord(record, theme) {
  if (
    record === null ||
    typeof record !== "object" ||
    typeof record.kind !== "string" ||
    !Object.hasOwn(KEYS, record.kind)
  ) {
    return "kind";
  }
  if (Object.keys(record).sort().join() !== KEYS[record.kind].join()) return "shape";
  if (typeof record.role !== "string" || !theme.roles.includes(record.role)) return "role";
  if (!SHAPES[record.kind](record, theme)) return "shape";
  const values = Object.values(record).flat(Number.POSITIVE_INFINITY);
  if (!values.every((value) => typeof value !== "number" || Number.isFinite(value))) {
    return "nonfinite";
  }
  return null;
}

export function partial(points, p) {
  if (p <= 0 || points.length === 0) return [];
  if (p >= 1) return points.map((each) => [...each]);
  const lengths = points
    .slice(1)
    .map((each, index) => Math.hypot(...each.map((value, axis) => value - points[index][axis])));
  const target = p * lengths.reduce((sum, length) => sum + length, 0);
  const prefix = [[...points[0]]];
  let walked = 0;
  for (const [index, length] of lengths.entries()) {
    const [from, to] = [points[index], points[index + 1]];
    if (walked + length >= target) {
      const t = length === 0 ? 1 : (target - walked) / length;
      prefix.push(from.map((value, axis) => value + (to[axis] - value) * t));
      return prefix;
    }
    walked += length;
    prefix.push([...to]);
  }
  return prefix;
}

export function pathData(points, closed) {
  const moves = points.map(
    ([x, y], index) => `${index === 0 ? "M" : "L"} ${x.toFixed(3)} ${y.toFixed(3)}`,
  );
  return [...moves, ...(closed && points.length > 0 ? ["Z"] : [])].join(" ");
}

export function radius(size, theme) {
  return 2.5 * theme.widths[size];
}
