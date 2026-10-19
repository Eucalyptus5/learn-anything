import { legibility } from "./layout.mjs";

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

// Scaling about the content's centre keeps layout's centred content centred, and clamping only the
// bare content keeps a ceiling-1 frame still for any content layout already fitted; the padding
// decides only whether to scale.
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

function reached({ box, reach }) {
  if (reach === undefined) return box;
  return {
    x: box.x - reach.left,
    y: box.y - reach.top,
    w: box.w + reach.left + reach.right,
    h: box.h + reach.top + reach.bottom,
  };
}

function captioned(object) {
  const box = reached(object);
  if (object.caption === undefined) return box;
  const { over, below } = object.caption;
  return { x: box.x - over, y: box.y, w: box.w + 2 * over, h: box.h + below };
}

// One scale across a side board keeps its text one size. The row's spare width goes outside it, so
// the boundary moves to where its halves meet; caption room counts, since the label solver keeps a
// caption inside its owner's region and a row grows a region until only its height binds.
function row(regions, members, pad) {
  const [left, right] = [...regions].sort((a, b) => a.box.x - b.box.x);
  const full = union([left.box, right.box]);
  const apart = right.box.x - (left.box.x + left.box.w);
  const [a, b] = [left, right].map(({ name }) => union(members.get(name).map(captioned)));
  const scale = Math.min(
    SCALE_MAX,
    (full.w - apart - 4 * pad) / (a.w + b.w),
    (full.h - 2 * pad) / a.h,
    (full.h - 2 * pad) / b.h,
  );
  const spare = full.w - apart - (a.w + b.w) * scale - 4 * pad;
  const cut = full.x + spare / 2 + a.w * scale + 2 * pad;
  const level = (content) => full.y + full.h / 2 - (content.y + content.h / 2) * scale;
  return {
    scale,
    boxes: new Map([
      [left.name, { ...full, w: cut - full.x }],
      [right.name, { ...full, x: cut + apart, w: full.x + full.w - cut - apart }],
    ]),
    frames: new Map([
      [left.name, { scale, x: cut - pad - (a.x + a.w) * scale, y: level(a) }],
      [right.name, { scale, x: cut + apart + pad - b.x * scale, y: level(b) }],
    ]),
  };
}

// Every prepared member counts, seen or not, so the frame holds still as members appear, and counts
// with its reach, so what a step draws past a member's box stays inside the region. A side board
// whose regions both hold members is framed as one row unless a zoom moves one region's frame.
export function frameLayout({ layout, values, theme, objects, board, zooming }) {
  const pad = theme.spacing[3];
  const anchored = new Map(objects.map((object) => [object.name, anchors(object)]));
  const members = new Map(
    layout.regions.map(({ name }) => [
      name,
      layout.objects.filter((object) => object.region === name),
    ]),
  );
  const rowed =
    board === "side" &&
    !zooming &&
    layout.regions.length === 2 &&
    [...members.values()].every((each) => each.length > 0);
  const tried = rowed ? row(layout.regions, members, pad) : null;
  const lined = tried !== null && tried.scale >= 1 ? tried : null;
  const frames =
    lined?.frames ??
    new Map(
      layout.regions.map(({ name, box }) => {
        const own = members.get(name);
        const zooms = own
          .filter((object) => (values[`${object.name}.zoom`] ?? 0) > 0)
          .map((object) => {
            const group = groupOf(anchored, object.name);
            const boxes = own.filter((each) => group.has(each.name)).map((each) => each.box);
            return { box: union(boxes), z: values[`${object.name}.zoom`] };
          });
        const active = own.map(reached);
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
      lined === null ? region : { ...region, box: lined.boxes.get(region.name) },
    ),
    texts,
    scales: Object.fromEntries([...frames].map(([name, frame]) => [name, frame.scale])),
    ...legibility(texts, theme),
    objects: layout.objects.map((object) => {
      const { scale, x, y } = frames.get(object.region);
      const { box } = object;
      return {
        ...object,
        box: { x: box.x * scale + x, y: box.y * scale + y, w: box.w * scale, h: box.h * scale },
      };
    }),
  };
}
