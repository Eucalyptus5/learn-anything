import { legibility, named, reached } from "./layout.mjs";

const STILL = { scale: 1, x: 0, y: 0 };
const ATTACH = ["on", "of", "into", "from", "between"];
export const SCALE_MAX = 3;
export const STEP_SCALE_MAX = 3;
const SAME = 1e-9;

function union(boxes) {
  const left = Math.min(...boxes.map((box) => box.x));
  const top = Math.min(...boxes.map((box) => box.y));
  const right = Math.max(...boxes.map((box) => box.x + box.w));
  const bottom = Math.max(...boxes.map((box) => box.y + box.h));
  return { x: left, y: top, w: right - left, h: bottom - top };
}

function clamp(value, low, high) {
  return Math.min(Math.max(value, low), high);
}

function mix(a, b, t) {
  return a + (b - a) * t;
}

// Scaling about the content's centre keeps layout's centred content centred. The padding decides
// only the scale, so the clamp keeps the bare content, not its padding, inside the region.
function automatic(region, active, pad, ceiling) {
  if (active.length === 0) return STILL;
  const content = union(active);
  const scale = Math.min(
    ceiling,
    region.w / (content.w + 2 * pad),
    region.h / (content.h + 2 * pad),
  );
  const left = content.x + (content.w * (1 - scale)) / 2;
  const top = content.y + (content.h * (1 - scale)) / 2;
  return {
    scale,
    x: clamp(left, region.x, region.x + region.w - content.w * scale) - content.x * scale,
    y: clamp(top, region.y, region.y + region.h - content.h * scale) - content.y * scale,
  };
}

function centred(region, content, scale) {
  return {
    scale,
    x: region.x + region.w / 2 - (content.x + content.w / 2) * scale,
    y: region.y + region.h / 2 - (content.y + content.h / 2) * scale,
  };
}

function filling(region, box, pad) {
  return centred(region, box, Math.min((region.w - 2 * pad) / box.w, (region.h - 2 * pad) / box.h));
}

// A part is framed never smaller than the finished picture frames it and never more than
// STEP_SCALE_MAX times larger, so text keeps near its finished size as the view glides.
function limited(scale, finished, ceiling) {
  return clamp(scale, finished, Math.min(ceiling, STEP_SCALE_MAX * finished));
}

function framedPart(region, content, pad, finished, ceiling) {
  const fit = Math.min(region.w / (content.w + 2 * pad), region.h / (content.h + 2 * pad));
  return centred(region, content, limited(fit, finished, ceiling));
}

export function frameRegion({ region, active, zooms, theme, ceiling = 1, part = null }) {
  const pad = theme.spacing[3];
  const finished = automatic(region, active, pad, ceiling);
  const frame = part === null ? finished : framedPart(region, part, pad, finished.scale, ceiling);
  if (zooms.length === 0) return frame;
  const strongest = zooms.reduce((best, each) => (each.z > best.z ? each : best));
  const target = filling(region, strongest.box, pad);
  return {
    scale: mix(frame.scale, target.scale, strongest.z),
    x: mix(frame.x, target.x, strongest.z),
    y: mix(frame.y, target.y, strongest.z),
  };
}

function anchors(object) {
  return ATTACH.filter((key) => Object.hasOwn(object.settings, key))
    .flatMap((key) => object.settings[key].items ?? [object.settings[key]])
    .filter((value) => value.kind === "ref")
    .map((value) => value.name);
}

function groupOf(anchored, name) {
  const group = new Set([name]);
  let joining = [name];
  while (joining.length > 0) {
    joining = [...anchored]
      .filter(([each, names]) => !group.has(each) && names.some((other) => group.has(other)))
      .map(([each]) => each);
    for (const each of joining) group.add(each);
  }
  return group;
}

function captioned(object) {
  const box = reached(object.box, object.reach);
  if (object.caption === undefined) return box;
  const { over, below } = object.caption;
  return { x: box.x - over, y: box.y, w: box.w + 2 * over, h: box.h + below };
}

// One scale across a side board keeps its text one size. A row that would shrink below 1 keeps
// each half's scale as framed alone, measured as frameRegion measures it, so only the half that
// overflows shrinks and a scene's legibility is what it would be framed alone; where the halves'
// caption room would then leave the row, both shrink until it fits. Caption room counts, since the
// label solver keeps a caption inside its owner's region and a row grows a region until only its
// height binds.
function row(regions, members, pad, ceiling) {
  const [left, right] = [...regions].sort((a, b) => a.box.x - b.box.x);
  const full = union([left.box, right.box]);
  const [a, b] = [left, right].map(({ name }) => union(members.get(name).map(captioned)));
  const shared = Math.min(
    ceiling,
    (full.w - 4 * pad) / (a.w + b.w),
    (full.h - 2 * pad) / a.h,
    (full.h - 2 * pad) / b.h,
  );
  const alone = [
    [left, a],
    [right, b],
  ].map(([{ name, box }, content]) => {
    if (shared >= 1) return shared;
    const bare = union(members.get(name).map((object) => reached(object.box, object.reach)));
    return Math.min(automatic(box, [bare], pad, ceiling).scale, full.h / content.h);
  });
  const fit = Math.min(1, (full.w - 4 * pad) / (a.w * alone[0] + b.w * alone[1]));
  const halves = [a, b].map((content, n) => ({ content, scale: alone[n] * fit }));
  const [wa, wb] = halves.map(({ content, scale }) => content.w * scale);
  const cut = full.x + (full.w - wa - wb - 4 * pad) / 2 + wa + 2 * pad;
  const level = ({ content, scale }) => full.y + full.h / 2 - (content.y + content.h / 2) * scale;
  const [one, two] = halves;
  return new Map([
    [
      left.name,
      {
        box: { ...full, w: cut - full.x },
        frame: {
          scale: one.scale,
          x: cut - pad - (one.content.x + one.content.w) * one.scale,
          y: level(one),
        },
      },
    ],
    [
      right.name,
      {
        box: { ...full, x: cut, w: full.x + full.w - cut },
        frame: { scale: two.scale, x: cut + pad - two.content.x * two.scale, y: level(two) },
      },
    ],
  ]);
}

// A side group that fits beside a run of the stage's narrower bands docks there: the run moves over
// so the two sit centred together on the stage group's middle, and the board is framed as one
// block, so the side group fills the room those bands leave rather than standing past the widest
// one. The run kept is the tallest that holds the side group's height. A flow between members
// would cross the move, and an aligned stage member asked for its place, so either leaves the board
// to the row.
function dock(layout, objects, pad) {
  if (layout.objects.some((object) => object.kind === "flow")) return null;
  const [left, right] = [...layout.regions].sort((a, b) => a.box.x - b.box.x);
  const stage = layout.objects.filter((object) => object.region === left.name);
  const side = layout.objects.filter((object) => object.region === right.name);
  const aligned = new Set(
    objects.filter((object) => named(object, "align") !== null).map((object) => object.name),
  );
  if (stage.some((object) => aligned.has(object.name))) return null;
  const s = union(stage.map(captioned));
  const d = union(side.map(captioned));
  const bands = [];
  for (const object of [...stage].sort((a, b) => captioned(a).y - captioned(b).y)) {
    const room = captioned(object);
    const last = bands.at(-1);
    if (last !== undefined && room.y < last.box.y + last.box.h) {
      last.names.add(object.name);
      last.box = union([last.box, room]);
    } else {
      bands.push({ names: new Set([object.name]), box: room });
    }
  }
  const across = 2 * pad;
  let best = null;
  for (let i = 0; i < bands.length; i += 1) {
    for (let j = i; j < bands.length; j += 1) {
      const run = union(bands.slice(i, j + 1).map(({ box }) => box));
      if (run.w + across + d.w > s.w) break;
      if (run.h >= d.h && (best === null || run.h > best.run.h)) {
        best = { run, names: new Set(bands.slice(i, j + 1).flatMap(({ names }) => [...names])) };
      }
    }
  }
  if (best === null) return null;
  const { run, names } = best;
  const start = s.x + (s.w - run.w - across - d.w) / 2;
  const moves = new Map([
    ...[...names].map((name) => [name, { x: start - run.x, y: 0 }]),
    ...side.map(({ name }) => [
      name,
      { x: start + run.w + across - d.x, y: run.y + (run.h - d.h) / 2 - d.y },
    ]),
  ]);
  const moved = layout.objects.map((object) => {
    const by = moves.get(object.name);
    if (by === undefined) return object;
    return { ...object, box: { ...object.box, x: object.box.x + by.x, y: object.box.y + by.y } };
  });
  const full = union([left.box, right.box]);
  const scale = Math.min(SCALE_MAX, full.w / (s.w + 2 * pad), full.h / (s.h + 2 * pad));
  return { objects: moved, frame: centred(full, s, scale), full, side: right.name };
}

export function seen(name, values) {
  return (values[`${name}.opacity`] ?? 1) > 0 && (values[`${name}.drawn`] ?? 1) > 0;
}

function framedBox(content, frame, full, pad) {
  const x0 = Math.max(full.x, content.x * frame.scale + frame.x - pad);
  const y0 = Math.max(full.y, content.y * frame.scale + frame.y - pad);
  const x1 = Math.min(full.x + full.w, (content.x + content.w) * frame.scale + frame.x + pad);
  const y1 = Math.min(full.y + full.h, (content.y + content.h) * frame.scale + frame.y + pad);
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

// A part frame shows the finished region box where it shows the finished picture, so every member,
// drawn or not, sits inside that view at both ends of a glide and so all through it.
function viewed(box, finished, step) {
  const k = step.scale / finished.scale;
  const x = (box.x - finished.x) * k + step.x;
  const y = (box.y - finished.y) * k + step.y;
  return { x, y, w: box.w * k, h: box.h * k };
}

function same(a, b) {
  return ["x", "y", "w", "h"].every((side) => Math.abs(a[side] - b[side]) <= SAME);
}

// A docked board is one frame group, framed over both regions' drawn members at their docked
// places, so the arrangement holds as parts arrive. The side region is its whole group's box as the
// frame shows it, drawn or not, or the board while none of the group is drawn.
function docking({ frame: finished, full, side }, members, values, pad) {
  const all = [...members.values()].flat();
  const drawn = all.filter(({ name }) => seen(name, values)).map(captioned);
  const whole = drawn.length === 0 || same(union(drawn), union(all.map(captioned)));
  const step = whole ? finished : framedPart(full, union(drawn), pad, finished.scale, SCALE_MAX);
  const group = members.get(side);
  const shown = (frame) => framedBox(union(group.map(captioned)), frame, full, pad);
  const end = shown(finished);
  const now = whole || group.some(({ name }) => seen(name, values)) ? shown(step) : full;
  return new Map(
    [...members.keys()].map((name) => {
      const [box, settled] = name === side ? [now, end] : [full, full];
      const view = whole ? box : viewed(settled, finished, step);
      return [name, { finished, step, whole, box, view }];
    }),
  );
}

// A rowed board is one frame group. With a part drawn in each half the row is laid again over the
// drawn members alone; with all of it in one half that part stands alone on the whole board. Each
// half's members, drawn or not, ride that half's frame.
function rowing(regions, members, values, pad) {
  const finished = row(regions, members, pad, SCALE_MAX);
  const drawn = new Map(
    [...members].map(([name, own]) => [name, own.filter((object) => seen(object.name, values))]),
  );
  const lit = [...drawn].filter(([, own]) => own.length > 0);
  const covered = ([name, own]) =>
    drawn.get(name).length > 0 &&
    same(union(drawn.get(name).map(captioned)), union(own.map(captioned)));
  const whole = lit.length === 0 || [...members].every(covered);
  let step = finished;
  if (!whole && lit.length === 2) {
    const least = Math.min(...[...finished.values()].map(({ frame }) => frame.scale));
    step = row(regions, drawn, pad, Math.min(SCALE_MAX, STEP_SCALE_MAX * least));
  } else if (!whole) {
    const [[name, own]] = lit;
    const full = union(regions.map(({ box }) => box));
    const content = union(own.map(captioned));
    const half = finished.get(name).frame.scale;
    const fit = filling(full, content, pad).scale;
    const frame = centred(full, content, limited(fit, half, SCALE_MAX));
    step = new Map(regions.map((region) => [region.name, { box: full, frame }]));
  }
  return new Map(
    regions.map(({ name }) => {
      const end = finished.get(name);
      const { box, frame } = step.get(name);
      const view = whole ? box : viewed(end.box, end.frame, frame);
      return [name, { finished: end.frame, step: frame, whole, box, view }];
    }),
  );
}

// A region framed alone takes a part frame around what its drawn members cover while that falls
// short of what all its prepared members cover. With none drawn, or all of it covered, it takes the
// finished frame, which counts every prepared member. Members count with their reach, so what a
// step draws past a member's box stays inside the region. A side board whose regions both hold
// members is docked or framed as one row unless a zoom moves a frame, and is then one frame group.
// Legibility reads the finished frames, so a crowded scene fails at load whatever step is shown.
export function frameLayout({ layout, values, theme, objects, board, zooming }) {
  const pad = theme.spacing[3];
  const anchored = new Map(objects.map((object) => [object.name, anchors(object)]));
  const held = (laid) =>
    new Map(
      layout.regions.map(({ name }) => [name, laid.filter((object) => object.region === name)]),
    );
  const rowed =
    board === "side" &&
    !zooming &&
    layout.regions.length === 2 &&
    [...held(layout.objects).values()].every((each) => each.length > 0);
  const docked = rowed ? dock(layout, objects, pad) : null;
  const laid = docked?.objects ?? layout.objects;
  const members = held(laid);
  const alone = ({ name, box }) => {
    const own = members.get(name);
    const zooms = own
      .filter((object) => (values[`${object.name}.zoom`] ?? 0) > 0)
      .map((object) => {
        const group = groupOf(anchored, object.name);
        const boxes = own.filter((each) => group.has(each.name)).map((each) => each.box);
        return { box: union(boxes), z: values[`${object.name}.zoom`] };
      });
    const active = own.map((object) => reached(object.box, object.reach));
    const framed = (part) =>
      frameRegion({ region: box, active, zooms, theme, ceiling: SCALE_MAX, part });
    const finished = framed(null);
    const drawn = own.filter((object) => seen(object.name, values)).map(captioned);
    const whole = drawn.length === 0 || same(union(drawn), union(own.map(captioned)));
    const step = whole ? finished : framed(union(drawn));
    return [name, { finished, step, whole, box, view: whole ? box : viewed(box, finished, step) }];
  };
  const frames =
    docked !== null
      ? docking(docked, members, values, pad)
      : rowed
        ? rowing(layout.regions, members, values, pad)
        : new Map(layout.regions.map(alone));
  const texts = layout.texts.map((text) => ({
    ...text,
    size: text.size * frames.get(text.region).finished.scale,
  }));
  return {
    ...layout,
    regions: layout.regions.map((region) => ({ ...region, box: frames.get(region.name).box })),
    texts,
    scales: Object.fromEntries([...frames].map(([name, { step }]) => [name, step.scale])),
    ...legibility(texts, theme),
    shown: layout.objects.filter(({ name }) => seen(name, values)).map(({ name }) => name),
    whole: [...frames.values()].every(({ whole }) => whole),
    views: Object.fromEntries([...frames].map(([name, { view }]) => [name, view])),
    objects: laid.map((object) => {
      const { scale, x, y } = frames.get(object.region).step;
      const { box } = object;
      return {
        ...object,
        box: { x: box.x * scale + x, y: box.y * scale + y, w: box.w * scale, h: box.h * scale },
      };
    }),
  };
}
