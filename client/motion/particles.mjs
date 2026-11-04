import { drawnName, glyphRecords } from "./glyphs.mjs";
import { radius } from "./primitives.mjs";
import { inkBox, textMarks } from "./structures.mjs";

const EM = 1000;
const HUES = ["accent", "warning", "primary"];
const DOTS = 200;
const ASPECT = 8 / 5;
const MEASURED = 4 / 3;
const SIZES = ["bold", "regular", "thin"];
const ROOM = 12;
const SPEED = 0.25;
const PACE = 0.1;
const FREE = 0.3;
const TRACED = 0.25;
const SHORTEST = 0.02;
const LONGEST = 4;
const SLOWEST = 0.55;
const SPREAD = 0.9;
const TRAIL = 2;
const TRAIL_POINTS = 64;
const TRAIL_PIECES = 8;
const TRAIL_FAINT = 0.15;
const TRAIL_DARK = 0.75;
const LIFT = 0.3;
const WINDOW = 1;
const SET = 0.35;
const PLACEHOLDER = "888";
const HITS_PLACEHOLDER = "8888";
const SOLID = 2.3;
const LIQUID = 2.6;
const JIGGLE = 0.12;
const WANDER = 0.3;
const SLIDE = 0.45;
const KEPT = 32;

function failed(object) {
  return { error: `${object.name} could not be drawn` };
}

function between(value, from, to) {
  return Math.min(Math.max((value - from) / (to - from), 0), 1);
}

function stroke(points, width, role, progress = 1, closed = false) {
  return { kind: "stroke", points, width, role, opacity: 1, progress, closed };
}

function lettering(result, prefix, x, y, size, role) {
  return glyphRecords(result, { x, y, size, role, opacity: 1, reveal: 1 }).map(
    ({ record }, n) => ({ id: `${prefix}:${n}`, record }),
  );
}

// Each group's count, whole dots only, or null when a count is not a number from 0 or the box
// would hold more than DOTS.
export function swarm(object, value) {
  const groups = object.settings.items.items.map(({ items: [group] }) => group.name);
  const counts = groups.length === 1 ? [value] : value;
  if (!Array.isArray(counts) || !counts.every((count) => Number.isFinite(count) && count >= 0)) {
    return null;
  }
  const dots = counts.map((count) => Math.floor(count + 1e-9));
  const total = dots.reduce((sum, each) => sum + each, 0);
  return total > DOTS ? null : { groups, dots, total };
}

function counted(object, env, ctx) {
  return ctx.evaluate(object.settings.counts.tree, env, new ctx.Budget(ctx.theme.caps.work));
}

// The most dots the box holds at its free dials' start values and at each one's ends, so the dot
// size holds still while a count turns.
function most(object, ctx) {
  const free = Object.entries(ctx.dials ?? {}).filter(
    ([name]) => !name.includes(".") && !Object.hasOwn(ctx.traces ?? {}, name),
  );
  const start = Object.fromEntries(free.map(([name, dial]) => [name, dial.value]));
  const envs = [
    { ...ctx.env, ...start },
    ...free.flatMap(([name, dial]) => [
      { ...ctx.env, ...start, [name]: dial.low },
      { ...ctx.env, ...start, [name]: dial.high },
    ]),
  ];
  const totals = envs
    .map((env) => swarm(object, counted(object, env, ctx)))
    .filter((each) => each !== null)
    .map(({ total }) => total);
  return Math.max(1, ...totals);
}

function read(setting, values, fallback) {
  if (setting === undefined) return fallback;
  return setting.kind === "ref" ? values[setting.name] : setting.value;
}

function generator(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// A dot's start, its speed and its jiggle phases come first from its own generator, then the
// straight runs of its walk as far as anyone has asked, so a dot is the same dot in every frame.
const PATHS = new Map();

function path(g, j, traced) {
  const key = `${g}:${j}:${traced}`;
  if (PATHS.has(key)) return PATHS.get(key);
  const next = generator(((g + 1) * 7919 + j * 104729 + (traced ? 15485863 : 0)) | 0);
  const walk = {
    next,
    start: [next(), next()],
    speed: SLOWEST + SPREAD * ((next() + next()) / 2),
    phases: [next(), next(), next(), next()].map((u) => 2 * Math.PI * u),
    free: traced ? FREE * TRACED : FREE,
    lengths: [0],
    xs: [0],
    ys: [0],
    turns: [],
  };
  PATHS.set(key, walk);
  return walk;
}

function grow(walk, reach) {
  while (walk.lengths.at(-1) <= reach) {
    const run = Math.min(
      Math.max(-walk.free * Math.log(1 - walk.next()), SHORTEST),
      LONGEST * walk.free,
    );
    const turn = 2 * Math.PI * walk.next();
    walk.turns.push(turn);
    walk.lengths.push(walk.lengths.at(-1) + run);
    walk.xs.push(walk.xs.at(-1) + run * Math.cos(turn));
    walk.ys.push(walk.ys.at(-1) + run * Math.sin(turn));
  }
}

function leg(walk, d) {
  grow(walk, d);
  let [low, high] = [0, walk.lengths.length - 1];
  while (high - low > 1) {
    const mid = (low + high) >> 1;
    if (walk.lengths[mid] <= d) low = mid;
    else high = mid;
  }
  return low;
}

function moved(walk, d) {
  const k = leg(walk, d);
  const run = d - walk.lengths[k];
  return [walk.xs[k] + run * Math.cos(walk.turns[k]), walk.ys[k] + run * Math.sin(walk.turns[k])];
}

function fold(u, span) {
  const m = ((u % (2 * span)) + 2 * span) % (2 * span);
  return m <= span ? [m, 1] : [2 * span - m, -1];
}

// The unfolded walk's lines of the lattice crossed between two path lengths, each one a hit on a
// wall; a straight run moves each coordinate one way, so its ends count its crossings.
function crossings(walk, from, to, offset, scale, spacing, axis) {
  if (to <= from) return 0;
  const coordinate = (d) => offset + scale * moved(walk, d)[axis];
  const corners = [from];
  for (let k = leg(walk, from) + 1; walk.lengths[k] < to; k += 1) corners.push(walk.lengths[k]);
  corners.push(to);
  let hits = 0;
  for (let n = 1; n < corners.length; n += 1) {
    const [a, b] = [coordinate(corners[n - 1]), coordinate(corners[n])];
    hits += Math.abs(Math.floor(b / spacing) - Math.floor(a / spacing));
  }
  return hits;
}

// The free flight of one dot in unit coordinates: x across the open width from 0 to 1, y down the
// box in widths from 0 to tall. Behind a middle wall a dot keeps to its half, then flies on from
// where it was when the wall cleared, so its place never jumps.
function flight(box, dot, at) {
  const { walk, half } = dot;
  const d = (moment) => walk.speed * SPEED * box.rate * moment;
  const y = fold(walk.start[1] * box.tall + moved(walk, d(at))[1], box.tall)[0];
  if (box.wall === null) {
    return [fold(walk.start[0] + moved(walk, d(at))[0], 1)[0], y];
  }
  const offset = half === 0 ? 0 : 1 - box.half;
  const local = walk.start[0] * box.half;
  if (at < box.wall) return [offset + fold(local + moved(walk, d(at))[0], box.half)[0], y];
  const lifted = d(box.wall);
  const [x, way] = fold(local + moved(walk, lifted)[0], box.half);
  const across = moved(walk, d(at))[0] - moved(walk, lifted)[0];
  return [fold(offset + x + way * across, 1)[0], y];
}

// The counter counts as if the dots kept their speed in a squeezed box, so a box at half its width
// takes about twice the hits on its side walls, as a gas's pressure does, though the picture
// squeezes the dots' paths with the box.
function hits(box, dot, at) {
  const { walk, half } = dot;
  const scale = (moment) => walk.speed * SPEED * box.rate * moment;
  const [from, to] = [scale(Math.max(0, at - WINDOW)), scale(at)];
  const tall = box.tall;
  let count = crossings(walk, from, to, walk.start[1] * tall, 1, tall, 1);
  const open = box.capacity;
  if (box.wall === null) {
    return count + crossings(walk, from, to, walk.start[0] * open, 1, open, 0);
  }
  const lifted = scale(box.wall);
  const part = box.half * open;
  const local = walk.start[0] * part;
  count += crossings(walk, from, Math.min(to, lifted), local, 1, part, 0);
  if (to > lifted) {
    const before = moved(walk, lifted)[0];
    const [x, way] = fold(local + before, part);
    const offset = (half === 0 ? 0 : 1 - box.half) * open + x - way * before;
    count += crossings(walk, Math.max(from, lifted), to, offset, way, open, 0);
  }
  return count;
}

// A packed lattice on the floor, one slot per dot in the order the groups list them, each dot
// shaking about its slot; looser, a liquid's rows slide and its dots wander further.
function packed(box, dot, slot, at, loose) {
  const pitch = (loose ? LIQUID : SOLID) * box.r;
  const across = Math.max(1, Math.floor(box.open / pitch - 0.5));
  const wanted = Math.ceil(Math.sqrt(box.count * (loose ? 5 : 1.5)));
  const columns = Math.max(1, Math.min(across, wanted));
  const rows = Math.ceil(box.count / columns);
  const row = Math.floor(slot / columns);
  const column = slot % columns;
  const width = (columns - 1 + (rows > 1 ? 0.5 : 0)) * pitch;
  const left = box.left + (box.open - width) / 2;
  const [p, q, s, u] = dot.walk.phases;
  const pace = Math.sqrt(box.rate);
  const shake = JIGGLE * pitch * pace;
  let x = left + column * pitch + (row % 2 === 1 ? pitch / 2 : 0);
  let y = box.floor - row * pitch * Math.sqrt(3) / 2;
  x += shake * Math.sin(9 * pace * at + p);
  y += shake * Math.sin(11 * pace * at + q);
  if (loose) {
    x += WANDER * pitch * (Math.sin(1.3 * pace * at + s) + Math.sin(0.7 * pace * at + u));
    y += WANDER * pitch * Math.sin(1.1 * pace * at + s + u);
    x += SLIDE * pitch * Math.sin(0.6 * pace * at + row * 1.9);
  }
  return [
    Math.min(Math.max(x, box.left), box.left + box.open),
    Math.min(Math.max(y, box.top), box.floor),
  ];
}

function placed(box, dot, slot, at) {
  const [x, y] = flight(box, dot, at);
  const free = [box.left + x * box.open, box.top + y * box.width];
  if (box.phase >= 2) return free;
  const liquid = packed(box, dot, slot, at, true);
  const mix = (a, b, f) => [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
  if (box.phase >= 1) return mix(liquid, free, box.phase - 1);
  return mix(packed(box, dot, slot, at, false), liquid, box.phase);
}

// Dots meet when their centres come within two radii, judged at moments close enough that no dot
// moves a radius between them; each meeting of an a and a b turns both c. A box's last answer is
// kept, so a scene played forward carries it on rather than starting over.
const MET = new Map();

function reacted(box, dots, at, [a, b, c], key) {
  const fastest = (SLOWEST + SPREAD) * SPEED * box.rate * box.width;
  const step = box.r / fastest;
  const moments = Math.floor(at / step + 1e-9);
  let kept = MET.get(key);
  if (kept === undefined || kept.moments > moments) {
    kept = { moments: 0, groups: dots.map((dot) => dot.group) };
  }
  const groups = [...kept.groups];
  const reach = 2 * box.r;
  for (let n = kept.moments + 1; n <= moments; n += 1) {
    const cells = new Map();
    const where = dots.map((dot, i) => {
      if (groups[i] !== b) return null;
      const at = placed(box, dot, i, n * step);
      const cell = `${Math.floor(at[0] / reach)}:${Math.floor(at[1] / reach)}`;
      if (!cells.has(cell)) cells.set(cell, []);
      cells.get(cell).push(i);
      return at;
    });
    const turned = new Set();
    dots.forEach((dot, i) => {
      if (groups[i] !== a) return;
      const [x, y] = placed(box, dot, i, n * step);
      const [cx, cy] = [Math.floor(x / reach), Math.floor(y / reach)];
      for (let dx = -1; dx <= 1; dx += 1) {
        for (let dy = -1; dy <= 1; dy += 1) {
          for (const k of cells.get(`${cx + dx}:${cy + dy}`) ?? []) {
            if (Math.hypot(where[k][0] - x, where[k][1] - y) >= reach) continue;
            turned.add(i);
            turned.add(k);
          }
        }
      }
    });
    for (const i of turned) groups[i] = c;
  }
  MET.delete(key);
  MET.set(key, { moments, groups });
  if (MET.size > KEPT) MET.delete(MET.keys().next().value);
  return groups;
}

function spread(results, widths, em, space, gap, room) {
  const lines = [[]];
  let reach = 0;
  results.forEach((result, n) => {
    const wide = widths[n];
    if (lines.at(-1).length > 0 && reach + space + wide > room) {
      lines.push([]);
      reach = 0;
    }
    reach += (lines.at(-1).length > 0 ? space : 0) + wide;
    lines.at(-1).push(n);
  });
  const tall = Math.max(...results.map((result) => (result.height + result.depth) * em));
  return { lines, tall, height: lines.length * tall + (lines.length - 1) * gap };
}

// The box keeps one size while its counts and counter change: the key is laid out with every
// number as wide as the widest it can be, and the dots take the largest size whose most dots' squares
// cover at most a twelfth of the open box: the dots fly through one another, so only a sparse box
// keeps a chance pile of them from hiding all but the top one.
const particle_box = {
  attach: null,
  measure: (object, ctx) => ({ w: 0, h: 0, texts: [ctx.theme.text.small], aspect: MEASURED }),
  draw(object, ctx) {
    const { box: frame, theme, values } = ctx;
    const { name, settings } = object;
    const now = swarm(object, counted(object, ctx.env, ctx));
    if (now === null) return failed(object);
    const at = read(settings.at, values, 0);
    const rate = read(settings.rate, values, 1);
    const capacity = read(settings.capacity, values, 1);
    const phase = read(settings.phase, values, 2);
    if (![at, rate, capacity, phase].every(Number.isFinite)) return failed(object);
    const caption = Object.hasOwn(settings, "count") ? settings.count.text : null;
    const size = theme.text.small * ctx.zoom;
    const em = size / EM;
    const gap = theme.spacing[0];
    const space = theme.spacing[1] * ctx.zoom;
    const rod = theme.spacing[2];
    const piston = Object.hasOwn(settings, "capacity");
    const keyed = now.groups.map((group) => `${drawnName(group)} ${PLACEHOLDER}`);
    if (caption !== null) keyed.push(`${caption} ${HITS_PLACEHOLDER}`);
    const reserved = keyed.map((text) => ctx.glyphs.get({ label: text }));
    if (reserved.some((result) => Object.hasOwn(result, "error"))) return failed(object);
    const widths = reserved.map((result) => result.width * em);
    const key = spread(reserved, widths, em, space, gap, frame.w);
    const wide = frame.w - (piston ? rod : 0);
    const high = frame.h - key.height - space;
    const w = Math.min(wide, high * ASPECT);
    const h = w / ASPECT;
    const half = theme.widths.regular / 2;
    const left = frame.x + (frame.w - w - (piston ? rod : 0)) / 2;
    const top = frame.y + (frame.h - h - space - key.height) / 2;
    const crowd = most(object, ctx);
    const inner = (r) => ({ w: w - 2 * (half + r), h: h - 2 * (half + r) });
    const dotSize =
      SIZES.find((each) => {
        const r = radius(each, theme);
        const room = inner(r);
        return room.w > 0 && room.h > 0 && crowd * (2 * r) ** 2 * ROOM <= room.w * room.h;
      }) ?? SIZES.at(-1);
    const r = radius(dotSize, theme);
    const room = inner(r);
    if (!(room.w > 2 * r && room.h > 2 * r)) return failed(object);
    // A unit of at is a tenth of the dots' own clock, so a dot crosses the box in about 40 of at;
    // check.py's _FLIGHT_RUN is the fastest dot's share of this pace and must follow it.
    const moment = PACE * at;
    // The dots keep to their halves until the wall has lifted clear, so none flies through it.
    const lifting = Object.hasOwn(settings, "wall") ? PACE * settings.wall.value : null;
    const wall = lifting === null ? null : lifting + LIFT;
    const opening = capacity * w - 2 * (half + r);
    if (!(opening > 0)) return failed(object);
    const geometry = {
      left: left + half + r,
      top: top + half + r,
      floor: top + h - half - r,
      open: opening,
      width: room.w,
      tall: room.h / room.w,
      r,
      rate,
      capacity,
      phase,
      count: now.total,
      wall,
      half: 0.5 - (r + half) / opening,
    };
    const dots = [];
    const trailed = Object.hasOwn(settings, "trail") ? now.groups.indexOf(settings.trail.text) : -1;
    now.dots.forEach((count, g) => {
      for (let j = 0; j < count; j += 1) {
        const traced = g === trailed && j === 0;
        dots.push({ group: g, j, half: g === 0 ? 0 : 1, walk: path(g, j, traced), traced });
      }
    });
    const reaction = Object.hasOwn(settings, "react")
      ? settings.react.items.map((item) => now.groups.indexOf(item.name))
      : null;
    const keyOf = JSON.stringify([name, now.dots, geometry, reaction]);
    const groups =
      reaction === null
        ? dots.map((dot) => dot.group)
        : reacted(geometry, dots, moment, reaction, keyOf);
    const drawn = values[`${name}.drawn`] ?? 1;
    const outlined = drawn > 0 ? between(drawn, 0, SET) / drawn : 0;
    const corners = [
      [left, top],
      [left + w, top],
      [left + w, top + h],
      [left, top + h],
    ];
    const outline = stroke(corners, "regular", "primary", outlined, true);
    const records = [{ id: `${name}:box`, record: outline }];
    if (wall !== null) {
      const x = geometry.left + geometry.open / 2;
      const rise = between(moment, lifting, wall);
      if (rise < 1) {
        const foot = top + h - rise * h;
        records.push({
          id: `${name}:wall`,
          record: stroke([[x, top], [x, foot]], "regular", "primary", outlined),
        });
      }
    }
    if (piston) {
      const x = left + capacity * w;
      const middle = top + h / 2;
      records.push(
        {
          id: `${name}:piston`,
          record: stroke([[x, top], [x, top + h]], "bold", "primary", outlined),
        },
        {
          id: `${name}:rod`,
          record: stroke([[x, middle], [left + w + rod, middle]], "regular", "primary", outlined),
        },
      );
    }
    const shown = Math.floor(between(drawn, SET, 1) * dots.length + 1e-9);
    const trace = dots.findIndex((dot) => dot.traced);
    if (trace >= 0 && trace < shown) {
      const from = Math.max(0, moment - TRAIL);
      const points = Array.from({ length: TRAIL_POINTS + 1 }, (_, n) =>
        placed(geometry, dots[trace], trace, from + ((moment - from) * n) / TRAIL_POINTS),
      );
      const each = TRAIL_POINTS / TRAIL_PIECES;
      for (let p = 0; p < TRAIL_PIECES; p += 1) {
        const piece = points.slice(p * each, (p + 1) * each + 1);
        const faded = TRAIL_FAINT + ((TRAIL_DARK - TRAIL_FAINT) * p) / (TRAIL_PIECES - 1);
        const record = stroke(piece, "thin", HUES[groups[trace]]);
        records.push({ id: `${name}:trail:${p}`, record: { ...record, opacity: faded } });
      }
    }
    dots.slice(0, shown).forEach((dot, i) => {
      const record = {
        kind: "dot",
        at: placed(geometry, dot, i, moment),
        size: dotSize,
        role: HUES[groups[i]],
        opacity: 1,
      };
      records.push({ id: `${name}:dot:${dot.group}:${dot.j}`, record });
    });
    const held = now.groups.map((_, g) => groups.filter((each) => each === g).length);
    const texts = now.groups.map((group, g) => `${drawnName(group)} ${held[g]}`);
    if (caption !== null) {
      const struck = dots.reduce((sum, dot) => sum + hits(geometry, dot, moment), 0);
      texts.push(`${caption} ${struck}`);
    }
    const results = texts.map((text) => ctx.glyphs.get({ label: text }));
    if (results.some((result) => Object.hasOwn(result, "error"))) return failed(object);
    const legend = [];
    let y = top + h + space;
    for (const line of key.lines) {
      const across = line.reduce((sum, n, k) => sum + widths[n] + (k > 0 ? space : 0), 0);
      let x = frame.x + (frame.w - across) / 2;
      for (const n of line) {
        const role = n < now.groups.length ? HUES[n] : "muted";
        records.push(...lettering(results[n], `${name}:key:${n}`, x, y, size, role));
        legend.push(inkBox(results[n], { x, y, size }));
        x += widths[n] + space;
      }
      y += key.tall + gap;
    }
    return { records, positions: { marks: textMarks(name, legend) }, labels: [], dials: {} };
  },
};

export const PARTICLES = { particle_box };
