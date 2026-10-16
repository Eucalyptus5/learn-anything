import { legibility } from "./layout.mjs";

const STILL = { scale: 1, x: 0, y: 0 };
const ATTACH = ["on", "of", "into", "from", "between"];
export const COMPARE_SCALE_MAX = 1.5;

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

function seen(name, values) {
  return (values[`${name}.opacity`] ?? 1) > 0 && (values[`${name}.drawn`] ?? 1) > 0;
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

// On compare every member counts, seen or not, so the frame holds still as members appear, and
// counts with its reach, so what a step draws past a member's box stays inside the region.
export function frameLayout({ layout, values, theme, objects, board }) {
  const compare = board === "compare";
  const ceiling = compare ? COMPARE_SCALE_MAX : 1;
  const anchored = new Map(objects.map((object) => [object.name, anchors(object)]));
  const frames = new Map(
    layout.regions.map(({ name, box }) => {
      const members = layout.objects.filter((object) => object.region === name);
      const zooms = members
        .filter((object) => (values[`${object.name}.zoom`] ?? 0) > 0)
        .map((object) => {
          const group = groupOf(anchored, object.name);
          const boxes = members.filter((each) => group.has(each.name)).map((each) => each.box);
          return { box: union(boxes), z: values[`${object.name}.zoom`] };
        });
      const active = compare
        ? members.map(reached)
        : members.filter((object) => seen(object.name, values)).map((object) => object.box);
      return [name, frameRegion({ region: box, active, zooms, theme, ceiling })];
    }),
  );
  const texts = layout.texts.map((text) => ({
    ...text,
    size: text.size * frames.get(text.region).scale,
  }));
  return {
    ...layout,
    texts,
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
