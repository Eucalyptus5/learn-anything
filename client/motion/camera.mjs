import { legibility, reached } from "./layout.mjs";

const STILL = { scale: 1, x: 0, y: 0 };
const ATTACH = ["on", "of", "into", "from", "between"];
export const SCALE_MAX = 3;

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

function filling(region, box, pad) {
  const scale = Math.min((region.w - 2 * pad) / box.w, (region.h - 2 * pad) / box.h);
  return {
    scale,
    x: region.x + region.w / 2 - (box.x + box.w / 2) * scale,
    y: region.y + region.h / 2 - (box.y + box.h / 2) * scale,
  };
}

export function frameRegion({ region, active, zooms, theme, ceiling = 1 }) {
  const pad = theme.spacing[3];
  const frame = automatic(region, active, pad, ceiling);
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

// One scale across a side board keeps its text one size; a row that would shrink below 1 keeps
// each half's scale as framed alone, measured as frameRegion measures it, so only the half that
// overflows shrinks. The row's spare width goes outside it and its halves meet at the cut, a pad
// either side, so the boundary moves to where they meet; caption room counts, since the label
// solver keeps a caption inside its owner's region and a row grows a region until only its height
// binds. A pad never takes more than a quarter of the width the halves leave, which a half framed
// alone always leaves some of.
function row(regions, members, pad) {
  const [left, right] = [...regions].sort((a, b) => a.box.x - b.box.x);
  const full = union([left.box, right.box]);
  const [a, b] = [left, right].map(({ name }) => union(members.get(name).map(captioned)));
  const shared = Math.min(
    SCALE_MAX,
    (full.w - 4 * pad) / (a.w + b.w),
    (full.h - 2 * pad) / a.h,
    (full.h - 2 * pad) / b.h,
  );
  const halves = [left, right].map(({ name, box }) => {
    if (shared >= 1) return { content: name === left.name ? a : b, scale: shared };
    const content = union(members.get(name).map((object) => reached(object.box, object.reach)));
    return { content, scale: automatic(box, [content], pad, SCALE_MAX).scale };
  });
  const [wa, wb] = halves.map(({ content, scale }) => content.w * scale);
  const gap = Math.min(pad, (full.w - wa - wb) / 4);
  const cut = full.x + (full.w - wa - wb - 4 * gap) / 2 + wa + 2 * gap;
  const level = ({ content, scale }) => full.y + full.h / 2 - (content.y + content.h / 2) * scale;
  const [one, two] = halves;
  return new Map([
    [
      left.name,
      {
        box: { ...full, w: cut - full.x },
        frame: {
          scale: one.scale,
          x: cut - gap - (one.content.x + one.content.w) * one.scale,
          y: level(one),
        },
      },
    ],
    [
      right.name,
      {
        box: { ...full, x: cut, w: full.x + full.w - cut },
        frame: { scale: two.scale, x: cut + gap - two.content.x * two.scale, y: level(two) },
      },
    ],
  ]);
}

// Each half of a row faces the other, so each band of its content, the members whose heights with
// their captions overlap, slides until its reach meets the content's edge facing the other half;
// bands share no height, so none crosses another. A half holding an aligned member keeps the
// arrangement it asked for.
function faced(layout, objects) {
  const [left] = [...layout.regions].sort((a, b) => a.box.x - b.box.x);
  const steady = new Set(
    objects
      .filter((object) => Object.hasOwn(object.settings, "align"))
      .map((object) => object.region),
  );
  const shifts = new Map();
  for (const { name } of layout.regions) {
    if (steady.has(name)) continue;
    const own = layout.objects
      .filter((object) => object.region === name)
      .map((object) => ({
        name: object.name,
        room: captioned(object),
        box: reached(object.box, object.reach),
      }))
      .sort((a, b) => a.room.y - b.room.y);
    const bands = [];
    for (const each of own) {
      const last = bands.at(-1);
      if (last !== undefined && each.room.y < last.bottom) {
        last.members.push(each);
        last.bottom = Math.max(last.bottom, each.room.y + each.room.h);
      } else {
        bands.push({ members: [each], bottom: each.room.y + each.room.h });
      }
    }
    const content = union(own.map((each) => each.box));
    for (const { members } of bands) {
      const band = union(members.map((each) => each.box));
      const shift =
        name === left.name ? content.x + content.w - (band.x + band.w) : content.x - band.x;
      for (const each of members) shifts.set(each.name, shift);
    }
  }
  return layout.objects.map((object) =>
    shifts.has(object.name)
      ? { ...object, box: { ...object.box, x: object.box.x + shifts.get(object.name) } }
      : object,
  );
}

// Every prepared member counts, seen or not, so the frame holds still as members appear, and counts
// with its reach, so what a step draws past a member's box stays inside the region. A side board
// whose regions both hold members is framed as one row unless a zoom moves one region's frame.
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
  const laid = rowed ? faced(layout, objects) : layout.objects;
  const members = held(laid);
  const lined = rowed ? row(layout.regions, members, pad) : null;
  const frames = new Map(
    layout.regions.map(({ name, box }) => {
      if (lined !== null) return [name, lined.get(name).frame];
      const own = members.get(name);
      const zooms = own
        .filter((object) => (values[`${object.name}.zoom`] ?? 0) > 0)
        .map((object) => {
          const group = groupOf(anchored, object.name);
          const boxes = own.filter((each) => group.has(each.name)).map((each) => each.box);
          return { box: union(boxes), z: values[`${object.name}.zoom`] };
        });
      const active = own.map((object) => reached(object.box, object.reach));
      return [name, frameRegion({ region: box, active, zooms, theme, ceiling: SCALE_MAX })];
    }),
  );
  const texts = layout.texts.map((text) => ({
    ...text,
    size: text.size * frames.get(text.region).scale,
  }));
  return {
    ...layout,
    regions: layout.regions.map((region) =>
      lined === null ? region : { ...region, box: lined.get(region.name).box },
    ),
    texts,
    scales: Object.fromEntries([...frames].map(([name, frame]) => [name, frame.scale])),
    ...legibility(texts, theme),
    objects: laid.map((object) => {
      const { scale, x, y } = frames.get(object.region);
      const { box } = object;
      return {
        ...object,
        box: { x: box.x * scale + x, y: box.y * scale + y, w: box.w * scale, h: box.h * scale },
      };
    }),
  };
}
