import { elapsed } from "./data.mjs";
import { drawnName, glyphRecords } from "./glyphs.mjs";
import { inkBox, textMarks } from "./structures.mjs";

const EM = 1000;
const DIGITS = 3;
const ROUND = 48;
const VEIL = 0.16;
const LEAD = 0.06;
const OUTLINED = 0.55;
const MARKED = 0.72;
const RIGHT = 0.5;
const SAME = 1e-3;
const SAME_DEGREES = 0.01;
const ARC = 1.3;
const ARC_SHARE = 0.3;
const SQUARE = 0.7;
const FOOT = 0.6;
const TICK = 0.7;
const TICK_GAP = 0.3;
const TICK_GROUPS = 3;
const SEARCH = 40;
const LEAN = 0.25;
const ASPECT = [0.6, 2.5];
const PAD = 0.35;
const RESERVE = "00.0";
const DEGREE = "\u00b0";

function failed(object) {
  return { error: `${object.name} could not be drawn` };
}

function between(time, from, to) {
  return Math.min(Math.max((time - from) / (to - from), 0), 1);
}

function stroke(points, width, role, progress) {
  return { kind: "stroke", points, width, role, opacity: 1, progress, closed: false };
}

function written(value) {
  return String(Number(value.toPrecision(DIGITS)));
}

const sub = ([ax, ay], [bx, by]) => [ax - bx, ay - by];
const add = ([ax, ay], [bx, by]) => [ax + bx, ay + by];
const times = ([x, y], k) => [x * k, y * k];
const unit = ([x, y]) => times([x, y], 1 / Math.hypot(x, y));
const rotate = ([x, y], turn) => [
  x * Math.cos(turn) - y * Math.sin(turn),
  x * Math.sin(turn) + y * Math.cos(turn),
];
const cross = (a, b) => a[0] * b[1] - a[1] * b[0];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1];

function dialsOf(object) {
  const names = object.settings.value.items.flatMap((item) =>
    item.kind === "tuple" ? item.items.filter((part) => part.kind === "ref") : [],
  );
  return [...new Set(names.map((part) => part.name))];
}

// Corners in the shape's own units, y up. Three numbers are a triangle's sides: the first lies
// flat from the origin, the second runs on to the third corner and the third closes it.
function cornersOf(object, read) {
  const items = object.settings.value.items;
  if (items.every((item) => item.kind === "number")) {
    const [a, b, c] = items.map((item) => item.value);
    const x = (a * a + c * c - b * b) / (2 * a);
    return [
      [0, 0],
      [a, 0],
      [x, Math.sqrt(Math.max(c * c - x * x, 0))],
    ];
  }
  return items.map(({ items: pair }) =>
    pair.map((part) => (part.kind === "number" ? part.value : read(part.name))),
  );
}

// The box every corner keeps to while its dials run their whole ranges, so the shape's scale holds
// still as a corner moves.
function reachOf(object, dials) {
  const ends = dialsOf(object).reduce(
    (sets, name) =>
      sets.flatMap((set) => [
        { ...set, [name]: dials[name].low },
        { ...set, [name]: dials[name].high },
      ]),
    [{}],
  );
  const points = ends.flatMap((set) => cornersOf(object, (name) => set[name]));
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const [left, bottom] = [Math.min(...xs), Math.min(...ys)];
  return { left, bottom, w: Math.max(...xs) - left, h: Math.max(...ys) - bottom };
}

function words(setting) {
  return setting === undefined ? [] : setting.items.map((item) => item.name);
}

function area(points) {
  return points.reduce((sum, p, i) => sum + cross(p, points[(i + 1) % points.length]), 0);
}

function inside([x, y], points) {
  let within = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i, i += 1) {
    const [xi, yi] = points[i];
    const [xj, yj] = points[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) within = !within;
  }
  return within;
}

// Interior angles in radians whichever way round the corners run, the turn that sweeps each one
// from the side back to the corner before, and the bisector into the shape.
function corners(points) {
  const sense = area(points) > 0 ? 1 : -1;
  return points.map((at, i) => {
    const back = unit(sub(points[(i + points.length - 1) % points.length], at));
    const on = unit(sub(points[(i + 1) % points.length], at));
    const turn = Math.atan2(sense * cross(on, back), dot(back, on));
    const angle = (turn + 2 * Math.PI) % (2 * Math.PI);
    const ways = [1, -1].map((way) => {
      const end = rotate(back, way * angle);
      return { way, miss: Math.hypot(end[0] - on[0], end[1] - on[1]) };
    });
    const way = ways[0].miss <= ways[1].miss ? 1 : -1;
    return { at, back, on, angle, way, bisector: rotate(back, (way * angle) / 2) };
  });
}

// Whole degrees that keep equal angles equal and add up to the shape's total, the set of angles
// rounded up chosen to stray least from the true values; when no such set exists, each is rounded.
export function wholeDegrees(degrees) {
  const total = (degrees.length - 2) * 180;
  const floors = degrees.map((each) => Math.floor(each + 1e-9));
  const short = total - floors.reduce((sum, each) => sum + each, 0);
  const groups = [];
  degrees.forEach((each, i) => {
    const group = groups.find((members) => Math.abs(degrees[members[0]] - each) < SAME_DEGREES);
    if (group === undefined) groups.push([i]);
    else group.push(i);
  });
  let best = null;
  for (let mask = 0; mask < 1 << groups.length; mask += 1) {
    const raised = groups.filter((_, k) => mask & (1 << k)).flat();
    if (raised.length !== short) continue;
    const shown = floors.map((each, i) => each + (raised.includes(i) ? 1 : 0));
    const stray = shown.reduce((sum, each, i) => sum + Math.abs(each - degrees[i]), 0);
    if (best === null || stray < best.stray - 1e-9) best = { stray, shown };
  }
  return best === null ? degrees.map((each) => Math.round(each)) : best.shown;
}

function equalSides(lengths) {
  const groups = [];
  lengths.forEach((length, i) => {
    const group = groups.find(
      (members) => Math.abs(lengths[members[0]] - length) <= SAME * Math.max(length, 1e-9),
    );
    if (group === undefined) groups.push([i]);
    else group.push(i);
  });
  return groups.filter((members) => members.length > 1).slice(0, TICK_GROUPS);
}

function segments(points) {
  return points.slice(1).map((point, n) => [points[n], point]);
}

function pointSegment([x, y], [a, b]) {
  const d = sub(b, a);
  const length = dot(d, d);
  const t = length === 0 ? 0 : Math.max(0, Math.min(1, dot(sub([x, y], a), d) / length));
  return Math.hypot(x - (a[0] + t * d[0]), y - (a[1] + t * d[1]));
}

function crosses([a, b], box) {
  let [low, high] = [0, 1];
  const d = sub(b, a);
  const sides = [
    [-d[0], a[0] - box.x],
    [d[0], box.x + box.w - a[0]],
    [-d[1], a[1] - box.y],
    [d[1], box.y + box.h - a[1]],
  ];
  for (const [p, q] of sides) {
    if (p === 0) {
      if (q < 0) return false;
      continue;
    }
    const t = q / p;
    if (p < 0) low = Math.max(low, t);
    else high = Math.min(high, t);
  }
  return high >= low;
}

function clearance(box, [a, b]) {
  if (crosses([a, b], box)) return 0;
  const corners = [
    [box.x, box.y],
    [box.x + box.w, box.y],
    [box.x, box.y + box.h],
    [box.x + box.w, box.y + box.h],
  ];
  const ends = [a, b].map(([x, y]) =>
    Math.hypot(
      Math.max(0, box.x - x, x - box.x - box.w),
      Math.max(0, box.y - y, y - box.y - box.h),
    ),
  );
  return Math.min(...ends, ...corners.map((corner) => pointSegment(corner, [a, b])));
}

function apart(a, b, gap) {
  return (
    b.x - (a.x + a.w) >= gap ||
    a.x - (b.x + b.w) >= gap ||
    b.y - (a.y + a.h) >= gap ||
    a.y - (b.y + b.h) >= gap
  );
}

function support([ux, uy], w, h) {
  return (Math.abs(ux) * w + Math.abs(uy) * h) / 2;
}

const shape = {
  attach: null,
  paced: true,
  measure(object, ctx) {
    const { w, h } = reachOf(object, ctx.dials);
    const pad = PAD * Math.max(w, h);
    const aspect = Math.min(Math.max((w + pad) / (h + pad), ASPECT[0]), ASPECT[1]);
    return { w: 0, h: 0, texts: [ctx.theme.text.small], aspect };
  },
  draw(object, ctx) {
    const { box, theme } = ctx;
    const name = object.name;
    const marks = new Set(words(object.settings.items));
    const names = words(object.settings.nodes);
    const world = cornersOf(object, (dial) => ctx.env[dial]);
    const count = world.length;
    const lengths = world.map((p, i) => Math.hypot(...sub(world[(i + 1) % count], p)));
    const size = theme.text.small * ctx.zoom;
    const em = size / EM;
    const gap = theme.spacing[0];
    const glyph = (text) => ctx.glyphs.get({ label: text });
    const extent = (result) => ({ w: result.width * em, h: (result.height + result.depth) * em });
    const titles = names.map((name) => glyph(drawnName(name)));
    const sideTexts = marks.has("lengths") ? lengths.map((length) => glyph(written(length))) : [];
    const reserve = glyph(RESERVE);
    if ([...titles, ...sideTexts, reserve].some((result) => Object.hasOwn(result, "error"))) {
      return failed(object);
    }
    const outside = [...titles, ...sideTexts, reserve].map(extent);
    const mx = 2 * gap + Math.max(...outside.map(({ w }) => w));
    const my = 2 * gap + Math.max(...outside.map(({ h }) => h));
    const reach = reachOf(object, ctx.dials);
    const scale = Math.min((box.w - 2 * mx) / reach.w, (box.h - 2 * my) / reach.h);
    if (!(scale > 0)) return failed(object);
    const left = box.x + (box.w - reach.w * scale) / 2 - reach.left * scale;
    const top = box.y + (box.h - reach.h * scale) / 2 + (reach.bottom + reach.h) * scale;
    const points = world.map(([x, y]) => [left + x * scale, top - y * scale]);
    const turns = corners(points);
    const degrees = turns.map(({ angle }) => (angle * 180) / Math.PI);
    const shownDegrees = wholeDegrees(degrees);
    const right = degrees.map((each) => Math.abs(each - 90) < RIGHT);

    const outline = [];
    const lines = [];
    const sides = points.map((p, i) => [p, points[(i + 1) % count]]);
    sides.forEach((side, i) => {
      outline.push({ id: `${name}:side:${i}`, points: side });
      lines.push(side);
    });
    const marked = [];
    const mark = (id, path, width, role) => {
      marked.push({ id, points: path, width, role });
      lines.push(...segments(path));
    };
    const radii = lengths.map((length, i) => {
      const shorter = Math.min(lengths[(i + count - 1) % count], length) * scale;
      return Math.min(ARC * size, ARC_SHARE * shorter);
    });
    turns.forEach(({ at, back, on, angle, way }, i) => {
      const r = radii[i];
      if (right[i]) {
        const q = SQUARE * r;
        const path = [add(at, times(back, q)), add(at, add(times(back, q), times(on, q)))];
        path.push(add(at, times(on, q)));
        mark(`${name}:square:${i}`, path, "thin", "primary");
      } else if (marks.has("angles")) {
        const n = Math.max(2, Math.ceil((ROUND * angle) / (2 * Math.PI)) + 1);
        const path = Array.from({ length: n }, (_, k) =>
          add(at, times(rotate(back, (way * angle * k) / (n - 1)), r)),
        );
        mark(`${name}:arc:${i}`, path, "thin", "accent");
      }
    });
    if (marks.has("ticks")) {
      equalSides(lengths).forEach((members, g) => {
        for (const i of members) {
          const [a, b] = sides[i];
          const along = unit(sub(b, a));
          const across = rotate(along, Math.PI / 2);
          const middle = times(add(a, b), 0.5);
          for (let k = 0; k <= g; k += 1) {
            const at = add(middle, times(along, (k - g / 2) * TICK_GAP * size));
            const half = times(across, (TICK * size) / 2);
            mark(`${name}:tick:${i}:${k}`, [sub(at, half), add(at, half)], "thin", "primary");
          }
        }
      });
    }
    let height = null;
    if (marks.has("height")) {
      const [a, b, apex] = points;
      const along = unit(sub(b, a));
      const foot = add(a, times(along, dot(sub(apex, a), along)));
      const base = Math.hypot(...sub(b, a));
      const t = dot(sub(foot, a), along);
      const onEnd = Math.min(Math.abs(t), Math.abs(t - base)) < 1e-6 * base;
      if (!onEnd) {
        mark(`${name}:height`, [apex, foot], "regular", "warning");
        if (t < 0 || t > base) {
          const end = t < 0 ? a : b;
          mark(`${name}:extension`, [end, foot], "thin", "muted");
        }
        const toward = unit(sub(t < base / 2 ? b : a, foot));
        const up = unit(sub(apex, foot));
        const q = SQUARE * ARC * size * FOOT;
        const path = [add(foot, times(toward, q)), add(foot, add(times(toward, q), times(up, q)))];
        path.push(add(foot, times(up, q)));
        mark(`${name}:foot`, path, "thin", "warning");
        const [wx, wy] = world[2];
        const [ax, ay] = world[0];
        const [bx, by] = world[1];
        const tall = Math.abs(cross([bx - ax, by - ay], [wx - ax, wy - ay])) / lengths[0];
        height = { apex, foot, along, tall };
      }
    }

    const angleTexts = marks.has("angles")
      ? shownDegrees.map((each) => glyph(`${each}${DEGREE}`))
      : [];
    const heightTexts =
      height !== null && marks.has("lengths") ? [glyph(`h = ${written(height.tall)}`)] : [];
    if ([...angleTexts, ...heightTexts].some((result) => Object.hasOwn(result, "error"))) {
      return failed(object);
    }
    const taken = [];
    const free = (candidate, within) =>
      lines.every((line) => clearance(candidate, line) >= gap - 1e-6) &&
      taken.every((other) => apart(candidate, other, gap)) &&
      (!within ||
        [
          [candidate.x, candidate.y],
          [candidate.x + candidate.w, candidate.y],
          [candidate.x, candidate.y + candidate.h],
          [candidate.x + candidate.w, candidate.y + candidate.h],
        ].every((corner) => inside(corner, points)));
    const place = (from, directions, start, w, h, within) => {
      const step = gap / 2;
      for (let n = 0; n <= SEARCH; n += 1) {
        for (const direction of directions) {
          const [cx, cy] = add(from, times(direction, start(direction) + n * step));
          const candidate = { x: cx - w / 2, y: cy - h / 2, w, h };
          if (free(candidate, within)) return candidate;
        }
      }
      const [cx, cy] = add(from, times(directions[0], start(directions[0])));
      return { x: cx - w / 2, y: cy - h / 2, w, h };
    };
    const texts = [];
    const write = (result, prefix, from, directions, start, role, within) => {
      const { w, h } = extent(result);
      const spot = place(from, directions, start, w, h, within);
      taken.push(spot);
      texts.push({ result, prefix, spot, role });
    };
    titles.forEach((result, i) => {
      const away = times(turns[i].bisector, -1);
      const { w, h } = extent(result);
      const start = (u) => gap + support(u, w, h);
      write(result, `${name}:name:${i}`, points[i], [away], start, "primary");
    });
    sideTexts.forEach((result, i) => {
      const [a, b] = sides[i];
      const middle = times(add(a, b), 0.5);
      const normal = rotate(unit(sub(b, a)), Math.PI / 2);
      const out = inside(add(middle, normal), points) ? times(normal, -1) : normal;
      const { w, h } = extent(result);
      write(result, `${name}:number:${i}`, middle, [out], (u) => gap + support(u, w, h), "primary");
    });
    // A height may run down the bisector, so the number may lean to either half of its angle.
    angleTexts.forEach((result, i) => {
      const { at, bisector, angle, way } = turns[i];
      const { w, h } = extent(result);
      const start = () => radii[i] + gap + Math.hypot(w, h) / 2;
      const leans = [bisector, rotate(bisector, way * LEAN * angle)];
      leans.push(rotate(bisector, -way * LEAN * angle));
      write(result, `${name}:angle:${i}`, at, leans, start, "accent", true);
    });
    heightTexts.forEach((result) => {
      const { w, h } = extent(result);
      const middle = times(add(height.apex, height.foot), 0.5);
      const ways = [height.along, times(height.along, -1)];
      const start = (u) => gap + support(u, w, h);
      write(result, `${name}:height:label`, middle, ways, start, "warning");
    });

    const drawn = ctx.values[`${name}.drawn`] ?? 1;
    const time = drawn >= 1 ? 1 : elapsed(theme, drawn);
    const per = (OUTLINED - LEAD) / count;
    const share = (value) => (drawn > 0 ? value / drawn : 0);
    const records = [];
    if (marks.has("shade")) {
      const shade = VEIL * share(between(time, LEAD, OUTLINED) ** 2);
      records.push({
        id: `${name}:shade`,
        record: { kind: "fill", points, role: "accent", opacity: shade },
      });
    }
    outline.forEach(({ id, points: side }, i) => {
      const progress = share(between(time, LEAD + i * per, LEAD + (i + 1) * per));
      records.push({ id, record: stroke(side, "regular", "primary", progress) });
    });
    const marking = share(between(time, OUTLINED, MARKED));
    marked.forEach(({ id, points: path, width, role }) => {
      records.push({ id, record: stroke(path, width, role, marking) });
    });
    const inked = [];
    const before = records.length;
    for (const { result, prefix, spot, role } of texts) {
      inked.push(inkBox(result, { x: spot.x, y: spot.y, size }));
      glyphRecords(result, { x: spot.x, y: spot.y, size, role, opacity: 1, reveal: 1 }).forEach(
        ({ record }, n) => records.push({ id: `${prefix}:${n}`, record }),
      );
    }
    const writing = between(time, MARKED, 1);
    const kept = before + Math.ceil(writing * (records.length - before) - 1e-9);
    const paced = records.map(({ id, record }, n) =>
      n < kept ? { id, record } : { id, record: { ...record, opacity: 0 } },
    );
    return { records: paced, positions: { marks: textMarks(name, inked) }, labels: [], dials: {} };
  },
};

export const SHAPES = { shape };
