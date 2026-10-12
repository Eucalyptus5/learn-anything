export function layoutReport({ step, progress, settled, dials, board, blank, failed }) {
  return {
    step,
    progress,
    settled,
    dials,
    objects: [],
    labels: [],
    regions: Object.entries(board).map(([name, { x, y, w, h }]) => ({
      name,
      box: { x, y, w, h },
      count: 0,
      crowding: 0,
    })),
    smallest_text: 0,
    moved_labels: [],
    positions: blank ? null : { axes: {}, points: {}, segments: {}, curves: {} },
    failed,
  };
}
