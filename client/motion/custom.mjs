const SHADOWED = "fetch, XMLHttpRequest, WebSocket, EventSource, importScripts, indexedDB, caches";
const KINDS = ["stroke", "fill", "dot"];
const ITEM_KEYS = ["kind", "points", "role"].join();

const TIMERS = {
  setTimeout: (callback, ms) => setTimeout(callback, ms),
  clearTimeout: (handle) => clearTimeout(handle),
};

export function wrap(code) {
  return `postMessage({ ready: true });
const piece = ((${SHADOWED}) => (${code}))();
onmessage = ({ data }) => postMessage({ id: data.id, frames: piece(data.dials) });
`;
}

function plain(value) {
  return (
    value !== null &&
    typeof value === "object" &&
    !Array.isArray(value) &&
    Object.getPrototypeOf(value) === Object.prototype
  );
}

function axis([low, high], count) {
  return Array.from({ length: count }, (_, i) =>
    i === count - 1 ? high : low + ((high - low) * i) / (count - 1),
  );
}

function position(grid, index) {
  const at = [];
  for (const values of [...grid].reverse()) {
    at.unshift(index % values.length);
    index = Math.floor(index / values.length);
  }
  return at;
}

function structure(item, roles) {
  if (!plain(item)) return "malformed";
  if (item.kind === "glyph") return "glyph";
  if (Object.keys(item).sort().join() !== ITEM_KEYS) return "malformed";
  if (!KINDS.includes(item.kind) || !roles.includes(item.role)) return "malformed";
  const pair = (point) =>
    Array.isArray(point) && point.length === 2 && point.every((v) => typeof v === "number");
  return Array.isArray(item.points) && item.points.every(pair) ? null : "malformed";
}

function check(frames, first, piece, theme) {
  if (!Array.isArray(frames)) return "malformed";
  for (const item of frames) {
    const reason = structure(item, theme.roles);
    if (reason !== null) return reason;
  }
  const points = frames.flatMap((item) => item.points);
  if (!points.flat().every(Number.isFinite)) return "nonfinite";
  if (points.length > theme.custom.max_points) return "points";
  const [w, h] = piece.size;
  if (!points.every(([x, y]) => x >= 0 && x <= w && y >= 0 && y <= h)) return "bounds";
  const outline = (frame) => frame.map((item) => `${item.kind}:${item.points.length}`).join();
  if (first !== null && outline(frames) !== outline(first)) return "shape";
  return null;
}

function run(worker, piece, { theme, order, timers }) {
  const callMs = theme.custom.call_ms;
  const grid = piece.reads.map((dial) => axis(piece.ranges[dial], theme.custom.grid));
  const count = grid.reduce((product, values) => product * values.length, 1);
  const sequence = Array.from({ length: count }, (_, i) => i);
  if (order === "reversed") sequence.reverse();
  const frames = new Array(count);
  let first = null;
  let ready = false;
  let pending = null;
  let next = 0;
  let done = false;
  let timer;

  return new Promise((resolve) => {
    function end(result) {
      if (done) return;
      done = true;
      timers.clearTimeout(timer);
      resolve(result);
    }

    function finish() {
      const points = frames.flat().reduce((sum, item) => sum + item.points.length, 0);
      if (grid.flat().length + 2 * points > theme.custom.max_numbers) {
        return end({ ok: false, reason: "size" });
      }
      end({ ok: true, table: { dials: [...piece.reads], grid, frames } });
    }

    function call() {
      if (next === sequence.length) return finish();
      const index = sequence[next];
      next += 1;
      pending = { id: next, index };
      const at = position(grid, index);
      const dials = Object.fromEntries(piece.reads.map((dial, k) => [dial, grid[k][at[k]]]));
      timer = timers.setTimeout(() => end({ ok: false, reason: "time" }), callMs);
      worker.postMessage({ id: pending.id, dials });
    }

    function reply(data) {
      return (
        plain(data) &&
        Object.keys(data).sort().join() === "frames,id" &&
        data.id === pending.id
      );
    }

    worker.onerror = () => end({ ok: false, reason: "crash" });
    worker.onmessage = ({ data }) => {
      if (done) return;
      if (!ready) {
        if (!plain(data) || Object.keys(data).join() !== "ready" || data.ready !== true) {
          return end({ ok: false, reason: "malformed" });
        }
        ready = true;
        timers.clearTimeout(timer);
        return call();
      }
      if (!reply(data)) return end({ ok: false, reason: "malformed" });
      timers.clearTimeout(timer);
      const reason = check(data.frames, first, piece, theme);
      if (reason !== null) return end({ ok: false, reason });
      first ??= data.frames;
      frames[pending.index] = data.frames.map(({ kind, role, points }) => ({
        kind,
        role,
        points: points.map(([x, y]) => [x, y]),
      }));
      call();
    };
    timer = timers.setTimeout(() => end({ ok: false, reason: "crash" }), 4 * callMs);
  });
}

export async function buildTable(piece, { spawn, theme, order, timers = TIMERS }) {
  const worker = spawn(wrap(piece.code));
  try {
    return await run(worker, piece, { theme, order, timers });
  } finally {
    worker.terminate();
  }
}

function same(a, b) {
  if (typeof a !== "object" || typeof b !== "object") return a === b;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every((key) => same(a[key], b[key]));
}

export async function admitTable(piece, { spawn, theme, timers = TIMERS }) {
  const forward = await buildTable(piece, { spawn, theme, order: "forward", timers });
  if (!forward.ok) return forward;
  const reversed = await buildTable(piece, { spawn, theme, order: "reversed", timers });
  if (!reversed.ok) return reversed;
  return same(forward.table, reversed.table)
    ? forward
    : { ok: false, reason: "nondeterministic" };
}
