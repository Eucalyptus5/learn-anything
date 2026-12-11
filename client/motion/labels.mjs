import { seen } from "./camera.mjs";
import { caption, flowHang, flowRoom } from "./systems.mjs";

export const PREFERRED_SIDE = {
  point: "right",
  body: "above",
  tangent: "above",
  plot: "above",
  axes: "below",
  graph: "below",
  queue: "below",
  containers: "below",
  math: "below",
  flow: "above",
  vector: "right",
  scatter: "right",
  parametric_curve: "above",
  contour_plot: "above",
  vector_field: "above",
  wave: "above",
  area_under: "above",
  projection: "below",
  callout: "above",
};

// A graph's or a tree's own caption is a title in the band its block reserves at the top of its
// box, centred on the box, which is centred on its nodes; any caption beside, under or over one
// reads as the label of the node nearest it.
export const TITLES = { graph: "muted", tree: "muted" };

// A vector's label starts beside its tip and a projection's beside its foot, the last point of its
// segment, not beside the middle of the box that segment spans; it is still offset from that box,
// so a label mixed mid-motion keeps to the same spot.
const AT_TIP = new Set(["vector", "projection"]);

const AWAY = { right: [1, 0], left: [-1, 0], above: [0, -1], below: [0, 1], title: [0, -1] };
const ATTACH = {
  point: "on",
  body: "on",
  tangent: "of",
  plot: "on",
  label: "on",
  vector: "on",
  brace: "between",
  scatter: "on",
  parametric_curve: "on",
  contour_plot: "on",
  vector_field: "on",
  wave: "on",
  area_under: "of",
  projection: "of",
  callout: "on",
};

function printed(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "?";
  const text = value.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
  return text === "-0" ? "0" : text;
}

export function rendered(value, computed, values) {
  if (value.kind !== "live_text") return value.text;
  const read = ({ name, owner }) => (owner === null ? values[name] : computed[`${owner}.${name}`]);
  return value.parts
    .map((part) => (typeof part === "string" ? part : printed(read(part))))
    .join("");
}

export function bounds(points) {
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const [x, y] = [Math.min(...xs), Math.min(...ys)];
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

// A contour plot's caption stands beside its first level, so that line's box is its subject, a
// parametric curve's or a wave's beside its own curve, which may be a small mark well inside the
// axes' box it is laid out in, and a vector field's beside the place it publishes, the grid its
// arrows fill.
function subjectBox({ name, kind, box }, positions) {
  const traced = { contour_plot: `${name}.0`, parametric_curve: name, wave: name }[kind];
  const curve = traced === undefined ? undefined : positions.curves[traced];
  return curve === undefined ? (positions.places?.[name] ?? box) : bounds(curve);
}

// A contour plot's lines are its only curves named <name>.<n>; a height's leader leaves its own.
export function subjects(objects, positions) {
  const lines = Object.entries(positions.curves).filter(([name]) => name.includes("."));
  return new Map([
    ...objects.map((object) => [object.name, subjectBox(object, positions)]),
    ...lines.map(([name, points]) => [name, bounds(points)]),
  ]);
}

// A contour plot's caption that writes {level} is one label a level, that level's height, beside
// that level's line.
function captions(object, value, computed, values, laid, positions) {
  const levelled = (part) =>
    typeof part !== "string" && part.name === "level" && part.owner === object.name;
  if (object.kind !== "contour_plot" || value.kind !== "live_text" || !value.parts.some(levelled)) {
    return [{ text: rendered(value, computed, values), anchor: subjectBox(laid, positions) }];
  }
  return object.settings.level.items.flatMap((item, n) => {
    const line = `${object.name}.${n}`;
    if (!Object.hasOwn(positions.curves, line)) return [];
    const text = rendered(value, { ...computed, [`${object.name}.level`]: item.value }, values);
    return [{ text, anchor: bounds(positions.curves[line]), line }];
  });
}

export function readings(objects, computed) {
  const capacities = objects
    .filter((object) => object.kind === "containers")
    .filter((object) => Object.hasOwn(object.settings, "capacity"))
    .map((object) => [`${object.name}.capacity`, object.settings.capacity.value]);
  return { ...computed, ...Object.fromEntries(capacities) };
}

function named(object, key) {
  if (!Object.hasOwn(object.settings, key)) return null;
  const value = object.settings[key];
  const first = value.kind === "tuple" ? value.items[0] : value;
  return first.kind === "ref" ? first.name : null;
}

function centre(box) {
  return { x: box.x + box.w / 2, y: box.y + box.h / 2 };
}

function mix(a, b, t) {
  return a + (b - a) * t;
}

function nearest([x, y], box) {
  return [Math.min(Math.max(x, box.x), box.x + box.w), Math.min(Math.max(y, box.y), box.y + box.h)];
}

export function leaderLine(subject, box) {
  const start = nearest([box.x + box.w / 2, box.y + box.h / 2], subject);
  return [start, nearest(start, box)];
}

// A hung label sits centred unless that brings it within `room` of the anchor's hung end. A title
// that would overhang its region starts already pulled inside it, so the edge is not read as a move
// and draws no leader.
function spot({ anchor, side, w, h, hang, bound }, gap, room) {
  const middle = centre(anchor);
  if (side === "title") return { x: clamped(middle.x - w / 2, bound.x, w, bound.w), y: anchor.y };
  if (side === "right") return { x: anchor.x + anchor.w + gap, y: middle.y - h / 2 };
  if (side === "left") return { x: anchor.x - gap - w, y: middle.y - h / 2 };
  let x = middle.x - w / 2;
  if (hang === "right") x = Math.min(x, anchor.x + anchor.w - room - w);
  if (hang === "left") x = Math.max(x, anchor.x + room);
  if (side === "above") return { x, y: anchor.y - gap - h };
  return { x, y: anchor.y + anchor.h + gap };
}

function sideOf(box, anchor) {
  const label = centre(box);
  const subject = centre(anchor);
  const dx = (label.x - subject.x) / (box.w + anchor.w);
  const dy = (label.y - subject.y) / (box.h + anchor.h);
  if (Math.abs(dx) >= Math.abs(dy)) return dx >= 0 ? "right" : "left";
  return dy >= 0 ? "below" : "above";
}

export function chain(objects, name) {
  const through = [];
  let object = objects.get(name);
  while (object !== undefined && Object.hasOwn(ATTACH, object.kind)) {
    const next = named(object, ATTACH[object.kind]);
    if (next === null) break;
    through.push(next);
    object = objects.get(next);
  }
  return through;
}

function legended(object, byName) {
  return Object.hasOwn(byName.get(object.settings.on.name).settings, "names");
}

export function labelInputs({ scene, live, values, computed, layout, positions, extent }) {
  const additions = Object.entries(live).map(([name, addition]) => ({
    ...addition,
    name,
    settings: addition.settings ?? {},
  }));
  const objects = [...scene.objects, ...additions];
  const byName = new Map(objects.map((object) => [object.name, object]));
  const laid = new Map(layout.objects.map((object) => [object.name, object]));
  const regions = new Map(layout.regions.map((region) => [region.name, region.box]));
  const items = [];
  for (const object of objects) {
    const marked = object.kind === "label";
    const value = marked ? object.settings.value : caption(object, values);
    const owner = marked ? named(object, "on") : object.name;
    if (value === undefined || !laid.has(owner) || !seen(object.name, values)) continue;
    // A plot's label on named axes is a row of their legend, which the plot draws itself.
    if (!marked && object.kind === "plot" && legended(object, byName)) continue;
    const { kind } = byName.get(owner);
    const shaft = AT_TIP.has(kind) ? positions.segments[owner] : undefined;
    const tip = shaft === undefined ? null : shaft.at(-1);
    const titled = !marked && Object.hasOwn(TITLES, kind);
    const sided = named(byName.get(owner), "side");
    const written = captions(object, value, computed, values, laid.get(owner), positions);
    for (const { text, anchor, line } of written) {
      const measured = extent(text, Object.hasOwn(live, owner) ? null : laid.get(owner).region);
      if (measured === null) continue;
      items.push({
        owner,
        of: object.name,
        text,
        ...measured,
        anchor,
        ...(line === undefined ? {} : { line }),
        beside: tip === null ? null : { x: tip[0], y: tip[1], w: 0, h: 0 },
        side: titled ? "title" : (sided ?? PREFERRED_SIDE[kind] ?? "below"),
        hang: flowHang(byName.get(owner)),
        through: titled ? [owner] : chain(byName, owner),
        // A height kept inside its plot reads as its line's, not as a caption of the axes.
        bound: line === undefined ? regions.get(laid.get(owner).region) : laid.get(owner).box,
      });
    }
  }
  const lines = ["curves", "segments"]
    .flatMap((key) => Object.entries(positions[key]))
    .filter(([name]) => seen(name.split(".")[0], values))
    .map(([name, points]) => ({ name, points }));
  // A contour plot's lines are named <name>.<n>, one a level, and each marks its plot as lined; a
  // vector field's box is its axes', so the place it publishes marks it lined and its arrows are
  // its lines.
  const lined = new Set([
    ...Object.keys(positions.curves).map((name) => name.split(".")[0]),
    ...Object.keys(positions.segments),
    ...Object.keys(positions.places ?? {}),
  ]);
  const obstacles = layout.objects
    .filter((object) => object.kind !== "label" && !lined.has(object.name))
    .filter((object) => seen(object.name, values))
    .map(({ name, box }) => ({ name, box }));
  // An axes' lines and numbers are kept clear even by the labels of what sits on the axes, which
  // may lie anywhere else in the axes' box.
  const marks = Object.entries(positions.marks ?? {})
    .filter(([name]) => seen(name, values))
    .flatMap(([name, { lines: rules, numerals }]) => [
      ...rules.map((box) => ({ name: `${name}.axis`, box, keep: "line" })),
      ...numerals.map((box) => ({ name: `${name}.numeral`, box, keep: "text" })),
    ]);
  return { items, obstacles: [...obstacles, ...marks], lines };
}

function apart(a, b, gap) {
  return (
    b.x - (a.x + a.w) >= gap ||
    a.x - (b.x + b.w) >= gap ||
    b.y - (a.y + a.h) >= gap ||
    a.y - (b.y + b.h) >= gap
  );
}

function separation(a, b) {
  const dx = Math.max(0, b.x - (a.x + a.w), a.x - (b.x + b.w));
  const dy = Math.max(0, b.y - (a.y + a.h), a.y - (b.y + b.h));
  return Math.hypot(dx, dy);
}

function clip([a, b], box) {
  const d = [b[0] - a[0], b[1] - a[1]];
  let [low, high] = [0, 1];
  const sides = [
    [-d[0], a[0] - box.x],
    [d[0], box.x + box.w - a[0]],
    [-d[1], a[1] - box.y],
    [d[1], box.y + box.h - a[1]],
  ];
  for (const [p, q] of sides) {
    if (p === 0 && q < 0) return null;
    if (p < 0) low = Math.max(low, q / p);
    if (p > 0) high = Math.min(high, q / p);
  }
  return low > high ? null : [low, high];
}

function touches(segment, box) {
  return clip(segment, box) !== null;
}

export function crosses(segment, box) {
  const span = clip(segment, box);
  if (span === null) return false;
  const [a, b] = segment;
  const d = [b[0] - a[0], b[1] - a[1]];
  // A chord through a convex box's interior has its midpoint inside, so a segment that only
  // grazes an edge or a corner is told apart from one that passes through.
  const t = (span[0] + span[1]) / 2;
  const [x, y] = [a[0] + t * d[0], a[1] + t * d[1]];
  return x > box.x && x < box.x + box.w && y > box.y && y < box.y + box.h;
}

function turn(a, b, c) {
  return Math.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
}

function meets([a, b], [c, d]) {
  return turn(a, b, c) * turn(a, b, d) < 0 && turn(c, d, a) * turn(c, d, b) < 0;
}

function joined(a, b) {
  return a.x <= b.x + b.w && b.x <= a.x + a.w && a.y <= b.y + b.h && b.y <= a.y + a.h;
}

function inside(box, area) {
  return (
    box.x >= area.x &&
    box.y >= area.y &&
    box.x + box.w <= area.x + area.w &&
    box.y + box.h <= area.y + area.h
  );
}

function steps(from, low, high, step) {
  const first = Math.ceil((low - from) / step);
  const last = Math.floor((high - from) / step);
  return Array.from({ length: Math.max(0, last - first + 1) }, (_, n) => first + n);
}

function clamped(at, low, size, room) {
  if (size > room) return low;
  return Math.min(Math.max(at, low), low + room - size);
}

export function createLabelSolver({ theme }) {
  let count = 0;
  const step = theme.spacing[0];
  const gap = theme.geometry.label_gap;
  const reach = theme.geometry.leader_distance;
  const room = flowRoom(theme);
  // Two lines of text side by side need more than a word space between them, or they read as one.
  const word = theme.spacing[2];
  const body = theme.text.body;
  const spaced = (a, b) =>
    b.x - (a.x + a.w) >= word ||
    a.x - (b.x + b.w) >= word ||
    b.y - (a.y + a.h) >= gap ||
    a.y - (b.y + b.h) >= gap;
  // Text of one object, or of objects hung on one another, keeps the gaps its own block draws;
  // text of unrelated objects keeps a word space every way, at the zoom its boxes were measured at.
  const related = (a, b) =>
    a.owner === b.owner || a.through.includes(b.owner) || b.through.includes(a.owner);
  // One line over another needs half a line between them, or the two read as one two-line label;
  // the boxes are measured at their region's zoom, so the gap follows it.
  const stacked = (a, b) => {
    if (!related(a, b)) return apart(a.box, b.box, word * Math.max(a.zoom, b.zoom));
    if (!(a.box.x < b.box.x + b.box.w && b.box.x < a.box.x + a.box.w)) return spaced(a.box, b.box);
    const high = Math.max(gap, Math.max(a.box.h, b.box.h) / 2);
    return b.box.y - (a.box.y + a.box.h) >= high || a.box.y - (b.box.y + b.box.h) >= high;
  };
  // A label keeps the label gap from any block or axis line it does not hang on, so its text never
  // rests on another frame. Its preferred spot sits exactly that gap off its own subject, so the
  // gap holds up to rounding.
  const clear = (box, { box: other, keep }) =>
    keep === "text" ? spaced(box, other) : apart(box, other, gap - 1e-6);
  const around = (box, by) => ({
    x: box.x - by,
    y: box.y - by,
    w: box.w + 2 * by,
    h: box.h + 2 * by,
  });
  // A leader keeps the label gap from every label but its own, edges and corners included. A spot
  // sits exactly that gap off its subject, where leaders start, so the gap holds up to rounding.
  const kept = (box) => around(box, gap - 1e-6);
  // A leader starts on its subject, so it may leave text its subject lies in or meets from outside;
  // text drawn inside a larger subject, such as a legend at the foot of its figure, it keeps clear.
  const starts = (anchor, text) =>
    joined(anchor, text) && (inside(anchor, text) || !inside(text, anchor));

  function solve(items, obstacles, lines) {
    count += 1;
    const segments = lines.flatMap(({ name, points }) =>
      points.slice(1).map((point, n) => ({ owner: name.split(".")[0], ends: [points[n], point] })),
    );
    const placed = [];
    const texts = [];
    const leaders = [];
    for (const item of items) {
      const { bound } = item;
      const zoom = item.size / body;
      const text = (box) => ({ owner: item.owner, through: item.through, zoom, box });
      const start = spot({ ...item, anchor: item.beside ?? item.anchor }, step, room);
      const blocks = obstacles.filter((obstacle) => !item.through.includes(obstacle.name));
      // A leader may leave its subject across the lines it hangs on, but across no other line.
      const crossing = segments
        .filter(({ owner }) => owner !== item.owner && !item.through.includes(owner))
        .map(({ ends }) => ends);
      const written = obstacles
        .filter(({ box, keep }) => keep === "text" && !starts(item.anchor, box))
        .map(({ box }) => kept(box));
      const [ux, uy] = AWAY[item.side];
      const across = steps(start.x, bound.x, bound.x + bound.w - item.w, step);
      const down = steps(start.y, bound.y, bound.y + bound.h - item.h, step);
      const candidates = across
        .flatMap((i) => down.map((j) => ({ i, j, far: i * i + j * j, along: i * ux + j * uy })))
        .sort((a, b) => a.far - b.far || b.along - a.along || a.j - b.j || a.i - b.i);
      // A label moved along its subject's edge and touching it reads as attached, and a leader
      // that short reads as a stroke inside its text.
      const led = (box) => {
        const off = separation(box, item.anchor);
        return off > reach || (Math.hypot(box.x - start.x, box.y - start.y) > reach && off >= word);
      };
      const free = (box) => {
        const grown = around(box, gap);
        const near = kept(box);
        const own = led(box) ? leaderLine(item.anchor, box) : null;
        return (
          texts.every((other) => stacked(text(box), other)) &&
          blocks.every((other) => clear(box, other)) &&
          !segments.some(({ ends }) => crosses(ends, grown)) &&
          !leaders.some((leader) => touches(leader, near)) &&
          (own === null ||
            (!placed.some((label) => touches(own, kept(label.box))) &&
              !written.some((text) => touches(own, text)) &&
              !crossing.some((ends) => meets(own, ends))))
        );
      };
      let box = null;
      for (const { i, j } of candidates) {
        const candidate = { x: start.x + i * step, y: start.y + j * step, w: item.w, h: item.h };
        if (free(candidate)) {
          box = candidate;
          break;
        }
      }
      box ??= {
        x: clamped(start.x, bound.x, item.w, bound.w),
        y: clamped(start.y, bound.y, item.h, bound.h),
        w: item.w,
        h: item.h,
      };
      const moved = Math.hypot(box.x - start.x, box.y - start.y);
      const subject = centre(item.anchor);
      const leader = led(box);
      if (leader) leaders.push(leaderLine(item.anchor, box));
      texts.push(text(box));
      placed.push({
        owner: item.owner,
        of: item.of,
        ...(Object.hasOwn(item, "line") ? { line: item.line } : {}),
        text: item.text,
        size: item.size,
        box,
        side: sideOf(box, item.anchor),
        moved,
        leader,
        offset: { x: box.x - subject.x, y: box.y - subject.y },
      });
    }
    return placed;
  }

  return { solve, calls: () => count };
}

// A label is the same label at both endpoints when it is of the same object and the same level,
// whatever its text, so a readout whose value changes slides from spot to spot rather than leaving
// its start behind.
function pairing(label) {
  return JSON.stringify([label.owner, label.of, label.line ?? null]);
}

// Along one axis, where a label solved against its subject's extent at the end stands off the
// subject's centre while that extent is still changing: past an edge it keeps its clearance from
// that edge, and over the subject it keeps its share of the extent.
function clearing(offset, size, end, now) {
  if (offset >= end / 2) return offset + (now - end) / 2;
  if (offset + size <= -end / 2) return offset - (now - end) / 2;
  if (end === 0 || now === 0) return offset;
  return offset + (offset + size / 2) * (now / end - 1);
}

export function mixLabels(from, to, t, objects, ends = objects) {
  const before = new Map(from.map((label) => [pairing(label), label]));
  const after = new Set(to.map(pairing));
  const boxes = new Map(objects.map((object) => [object.name, object.box]));
  const lasts = new Map(ends.map((object) => [object.name, object.box]));
  const placed = (label, offset, { w, h } = label.box) => {
    const subject = centre(boxes.get(label.owner));
    return { ...label, box: { x: subject.x + offset.x, y: subject.y + offset.y, w, h }, offset };
  };
  const mixed = to.map((label) => {
    const start = before.get(pairing(label));
    if (start === undefined) {
      const { w, h } = label.box;
      const [end, now] = [lasts.get(label.owner), boxes.get(label.owner)];
      return placed(label, {
        x: clearing(label.offset.x, w, end.w, now.w),
        y: clearing(label.offset.y, h, end.h, now.h),
      });
    }
    const offset = {
      x: mix(start.offset.x, label.offset.x, t),
      y: mix(start.offset.y, label.offset.y, t),
    };
    return placed({ ...label, size: mix(start.size, label.size, t) }, offset, {
      w: mix(start.box.w, label.box.w, t),
      h: mix(start.box.h, label.box.h, t),
    });
  });
  const leaving = from
    .filter((label) => !after.has(pairing(label)) && boxes.has(label.owner))
    .map((label) => placed(label, label.offset));
  return [...mixed, ...leaving];
}
