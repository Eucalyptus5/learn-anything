function bracket(values, value) {
  const last = values.length - 1;
  const v = Math.min(Math.max(value, values[0]), values[last]);
  let low = 0;
  while (low < last - 1 && values[low + 1] <= v) low += 1;
  const high = Math.min(low + 1, last);
  const t = high === low ? 0 : (v - values[low]) / (values[high] - values[low]);
  return [
    [low, 1 - t],
    [high, t],
  ];
}

export function sample(table, dials) {
  let corners = [[0, 1]];
  for (const [k, dial] of table.dials.entries()) {
    const length = table.grid[k].length;
    corners = corners.flatMap(([index, weight]) =>
      bracket(table.grid[k], dials[dial]).map(([at, w]) => [index * length + at, weight * w]),
    );
  }
  return table.frames[corners[0][0]].map((item, i) => ({
    kind: item.kind,
    role: item.role,
    points: item.points.map((point, p) =>
      point.map((_, axis) =>
        corners.reduce(
          (sum, [index, weight]) => sum + weight * table.frames[index][i].points[p][axis],
          0,
        ),
      ),
    ),
  }));
}
