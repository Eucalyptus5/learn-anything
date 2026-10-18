import { PREFERRED_SIDE, TITLES } from "./labels.mjs";
import { regionBoxes } from "./stage.mjs";

const SUBJECT = {
  point: "on",
  tangent: "of",
  label: "on",
  plot: "on",
  vector: "on",
  brace: "between",
  scatter: "on",
  parametric_curve: "on",
  area_under: "of",
  projection: "of",
  callout: "on",
};
const UNPLACED = new Set(["iterate", "dial"]);
const FAILED_MAX = 200;

function named(object, key) {
  if (!Object.hasOwn(object.settings, key)) return null;
  const value = object.settings[key];
  const first = value.kind === "tuple" ? value.items[0] : value;
  return first.kind === "ref" ? first.name : null;
}

function bottom(box) {
  return box.y + box.h;
}

function right(box) {
  return box.x + box.w;
}

function middle(box) {
  return box.y + box.h / 2;
}

function spanning([x1, y1], [x2, y2]) {
  return {
    x: Math.min(x1, x2),
    y: Math.min(y1, y2),
    w: Math.abs(x2 - x1),
    h: Math.abs(y2 - y1),
  };
}

export function flowEnds(source, target, reach) {
  if (target === undefined) {
    return [
      [right(source), middle(source)],
      [right(source) + reach, middle(source)],
    ];
  }
  if (source === undefined) {
    return [
      [target.x - reach, middle(target)],
      [target.x, middle(target)],
    ];
  }
  if (source.x + source.w / 2 <= target.x + target.w / 2) {
    return [
      [right(source), middle(source)],
      [target.x, middle(target)],
    ];
  }
  return [
    [source.x, middle(source)],
    [right(target), middle(target)],
  ];
}

function shrunk(box, origin, factor) {
  return {
    x: origin.x + (box.x - origin.x) * factor,
    y: origin.y + (box.y - origin.y) * factor,
    w: box.w * factor,
    h: box.h * factor,
  };
}

function mix(a, b, t) {
  return a + (b - a) * t;
}

function union(boxes) {
  const left = Math.min(...boxes.map((box) => box.x));
  const top = Math.min(...boxes.map((box) => box.y));
  return {
    x: left,
    y: top,
    w: Math.max(...boxes.map(right)) - left,
    h: Math.max(...boxes.map(bottom)) - top,
  };
}

function crowded(extent, area, inset) {
  if (extent.length === 0) return 0;
  const content = union(extent);
  return Math.max((content.h + 2 * inset) / area.h, (content.w + 2 * inset) / area.w);
}

function overlaps(a, b, clearance) {
  return (
    a.x < right(b) + clearance &&
    b.x < right(a) + clearance &&
    a.y < bottom(b) + clearance &&
    b.y < bottom(a) + clearance
  );
}

function unread(value) {
  if (value.kind !== "live_text") return value.text;
  return value.parts.map((part) => (typeof part === "string" ? part : "0")).join("");
}

// A caption's room is kept whether or not it shows yet, so nothing moves when it appears. A
// caption centred under a narrower object overhangs both its sides by the same amount, which an
// object placed beside it clears; two captions side by side keep two gaps apart, since one gap
// between them reads as a word space and runs them into one phrase.
function reserved(objects, extent, theme) {
  const byName = new Map(objects.map((object) => [object.name, object]));
  const under = (object) =>
    object !== undefined &&
    !Object.hasOwn(SUBJECT, object.kind) &&
    (PREFERRED_SIDE[object.kind] ?? "below") === "below";
  const reserves = new Map();
  const widths = new Map();
  for (const object of objects) {
    const marked = object.kind === "label";
    const owner = marked ? byName.get(named(object, "on")) : object;
    const value = marked ? object.settings.value : object.settings.label;
    if (value === undefined || !under(owner)) continue;
    if (!marked && Object.hasOwn(TITLES, owner.kind)) continue;
    const measured = extent(unread(value));
    if (measured === null) continue;
    const room = measured.h + theme.geometry.label_gap;
    reserves.set(owner.name, (reserves.get(owner.name) ?? 0) + room);
    widths.set(owner.name, Math.max(widths.get(owner.name) ?? 0, measured.w));
  }
  return { reserves, widths };
}

// A flow's box is as wide as its arrowhead, so a label kept off the box is kept off the head.
function flowing(object, boxes, homes, reach, head) {
  const source = boxes.get(named(object, "from"));
  const target = boxes.get(named(object, "into"));
  if (source === undefined && target === undefined) return;
  homes.set(object.name, homes.get(named(object, target === undefined ? "from" : "into")));
  const box = spanning(...flowEnds(source, target, reach));
  boxes.set(object.name, { ...box, y: box.y - head / 2, h: box.h + head });
}

export function layoutScene({ scene, values, live, theme, measure, extent }) {
  const regions = regionBoxes(scene.board, theme);
  const areas = new Map(regions.map(({ name, box }) => [name, box]));
  const additions = Object.entries(live).map(([name, addition]) => ({
    ...addition,
    name,
    settings: addition.settings ?? {},
  }));
  const objects = scene.objects;
  const [, inset, gap, pad] = theme.spacing;
  const head = theme.spacing[1];
  const sizes = new Map(
    [...objects, ...additions]
      .filter((object) => !UNPLACED.has(object.kind))
      .map((object) => [object.name, { ...measure(object, values) }]),
  );
  const { reserves, widths } = reserved(objects, extent, theme);
  const reach = (name) => ((widths.get(name) ?? 0) - sizes.get(name).w) / 2;
  const apart = (left, name) =>
    widths.has(left) && widths.has(name)
      ? Math.max(gap, reach(left) + 2 * gap + reach(name))
      : Math.max(0, reach(left)) + gap + Math.max(0, reach(name));
  const inflows = new Map();
  for (const object of objects) {
    if (object.kind !== "flow" || named(object, "from") !== null) continue;
    const into = named(object, "into");
    inflows.set(into, Math.max(inflows.get(into) ?? 0, sizes.get(object.name).w));
  }

  function arrange() {
    const boxes = new Map();
    const homes = new Map();
    const floors = new Map();

    function flowed(object, size, area) {
      const below = boxes.get(named(object, "below"));
      const beside = boxes.get(named(object, "beside"));
      let x = area.x + inset;
      let y = floors.has(object.region) ? floors.get(object.region) + gap : area.y + inset;
      if (beside !== undefined) {
        x = right(beside) + apart(named(object, "beside"), object.name);
        y = beside.y;
      } else if (below !== undefined) {
        x = below.x;
        y = bottom(below) + (reserves.get(named(object, "below")) ?? 0) + gap;
      }
      const align = beside === undefined ? named(object, "align") : null;
      if (align === "left") x = area.x + inset;
      else if (align === "right") x = right(area) - inset - size.w;
      else if (align !== null) x = area.x + (area.w - size.w) / 2;
      x += inflows.get(object.name) ?? 0;
      return { x, y, w: size.w, h: size.h };
    }

    function place(object) {
      if (object.kind === "flow") {
        flowing(object, boxes, homes, sizes.get(object.name).w, head);
        return;
      }
      const subject = Object.hasOwn(SUBJECT, object.kind)
        ? boxes.get(named(object, SUBJECT[object.kind]))
        : undefined;
      if (subject !== undefined) {
        boxes.set(object.name, { ...subject });
      } else {
        boxes.set(object.name, flowed(object, sizes.get(object.name), areas.get(object.region)));
      }
      homes.set(object.name, object.region);
    }

    for (const object of objects) {
      if (UNPLACED.has(object.kind)) continue;
      place(object);
      if (!boxes.has(object.name)) continue;
      const home = homes.get(object.name);
      const low = bottom(boxes.get(object.name)) + (reserves.get(object.name) ?? 0);
      floors.set(home, Math.max(floors.get(home) ?? low, low));
    }
    return { boxes, homes };
  }

  // The camera pads what it frames by spacing[3] and scales down whatever overflows, so a box that
  // only kept crowding at 1 would still be shrunk, text and all, once its neighbours showed.
  function roomy(name, area) {
    const { boxes, homes } = arrange();
    const extent = [...boxes].filter(([each]) => homes.get(each) === name).map(([, box]) => box);
    const content = union(extent);
    return (
      crowded(extent, area, inset) <= 1 &&
      content.w + 2 * pad <= area.w &&
      content.h + 2 * pad <= area.h
    );
  }

  for (const { name, box: area } of regions) {
    const filling = objects
      .filter((object) => object.region === name && sizes.has(object.name))
      .map((object) => sizes.get(object.name))
      .filter((size) => Object.hasOwn(size, "aspect"));
    if (filling.length === 0) continue;
    const widen = (w) => {
      for (const size of filling) Object.assign(size, { w, h: w / size.aspect });
    };
    let [low, high] = [0, area.w];
    while (high - low > 1) {
      const middle = (low + high) / 2;
      widen(middle);
      if (roomy(name, area)) low = middle;
      else high = middle;
    }
    widen(low);
  }

  const { boxes, homes } = arrange();
  const placed = objects.filter((object) => boxes.has(object.name));
  const crowdings = new Map();
  const factors = new Map();
  for (const { name, box: area } of regions) {
    const members = placed.filter((object) => homes.get(object.name) === name);
    const crowding = crowded(members.map((object) => boxes.get(object.name)), area, inset);
    crowdings.set(name, crowding);
    if (members.length === 0) continue;
    const factor = crowding > 1 ? 1 / crowding : 1;
    factors.set(name, factor);
    for (const object of members) {
      boxes.set(object.name, shrunk(boxes.get(object.name), area, factor));
    }
    const content = union(members.map((object) => boxes.get(object.name)));
    const aligned = members.some((object) => named(object, "align") !== null);
    const dx = aligned ? 0 : area.x + area.w / 2 - (content.x + content.w / 2);
    const dy = middle(area) - middle(content);
    for (const object of members) {
      const box = boxes.get(object.name);
      boxes.set(object.name, { ...box, x: box.x + dx, y: box.y + dy });
    }
  }

  // On compare the camera frames every member with its reach, so a member also takes the room it
  // reaches into.
  const scened = new Set(placed.map((object) => object.name));
  function framed(name) {
    const box = boxes.get(name);
    const { reach } = sizes.get(name);
    if (scene.board !== "compare" || reach === undefined) return box;
    const factor = scened.has(name) ? factors.get(homes.get(name)) : 1;
    return {
      x: box.x - reach.left * factor,
      y: box.y - reach.top * factor,
      w: box.w + (reach.left + reach.right) * factor,
      h: box.h + (reach.top + reach.bottom) * factor,
    };
  }

  // A live drawing takes only free space at its natural size, and the camera would shrink a region
  // whose content plus its padding outgrew it, so a spot counts as free only while that still fits.
  function vacancy(size, home) {
    const taken = [...boxes.keys()].map(framed);
    const order = [
      ...regions.filter(({ name }) => name === home),
      ...regions.filter(({ name }) => name !== home),
    ];
    for (const { name, box: area } of order) {
      const extent = [...boxes.keys()].filter((each) => homes.get(each) === name).map(framed);
      for (let y = area.y + inset; y + size.h <= bottom(area) - inset; y += gap) {
        for (let x = area.x + inset; x + size.w <= right(area) - inset; x += gap) {
          const box = { x, y, w: size.w, h: size.h };
          if (taken.some((other) => overlaps(box, other, gap))) continue;
          const content = union([...extent, box]);
          if (content.w + 2 * pad <= area.w && content.h + 2 * pad <= area.h) {
            return { region: name, box };
          }
        }
      }
    }
    return null;
  }

  let unplaced = null;
  for (const object of additions) {
    if (UNPLACED.has(object.kind)) continue;
    if (object.kind === "flow") {
      flowing(object, boxes, homes, sizes.get(object.name).w, head);
      continue;
    }
    const subject = Object.hasOwn(SUBJECT, object.kind)
      ? named(object, SUBJECT[object.kind])
      : null;
    if (boxes.has(subject)) {
      boxes.set(object.name, { ...boxes.get(subject) });
      homes.set(object.name, homes.get(subject));
      continue;
    }
    const spot = vacancy(sizes.get(object.name), object.region);
    if (spot === null) {
      const names = regions.map(({ name }) => name).join(", ");
      unplaced = `layout: no room for ${object.name} in ${names}`.slice(0, FAILED_MAX);
      break;
    }
    boxes.set(object.name, spot.box);
    homes.set(object.name, spot.region);
  }

  const drawn = additions.filter((object) => boxes.has(object.name));
  const texts = [];
  const reported = regions.map(({ name, box: area }) => {
    const homed = (object) => homes.get(object.name) === name;
    const scened = placed.filter(homed);
    const added = drawn.filter(homed);
    const counted = [...scened, ...added].filter((object) => object.kind !== "flow").length;
    const crowding = crowdings.get(name);
    const factor = crowding > 1 ? 1 / crowding : 1;
    const held = [
      ...scened.flatMap((object) => sizes.get(object.name).texts.map((size) => size * factor)),
      ...added.flatMap((object) => sizes.get(object.name).texts),
    ];
    if (held.length > 0) texts.push({ region: name, count: counted, size: Math.min(...held) });
    return { name, box: { ...area }, count: counted, crowding };
  });

  return {
    objects: [...placed, ...drawn].map((object) => {
      const laid = {
        name: object.name,
        kind: object.kind,
        region: homes.get(object.name),
        box: boxes.get(object.name),
      };
      const { reach } = sizes.get(object.name);
      if (reach === undefined) return laid;
      const factor = drawn.includes(object) ? 1 : factors.get(laid.region);
      const sides = Object.entries(reach).map(([side, room]) => [side, room * factor]);
      return { ...laid, reach: Object.fromEntries(sides) };
    }),
    regions: reported,
    texts,
    ...legibility(texts, theme),
    unplaced,
  };
}

export function attached(layout, boxes) {
  return {
    ...layout,
    objects: layout.objects.map((object) =>
      boxes.has(object.name) ? { ...object, box: boxes.get(object.name) } : object,
    ),
  };
}

export function legibility(texts, theme) {
  if (texts.length === 0) return { smallest_text: null, failed: null };
  const { region, count, size } = texts.reduce((least, each) =>
    each.size < least.size ? each : least,
  );
  if (size >= theme.stage.min_text) return { smallest_text: size, failed: null };
  const failed = `layout: region ${region} holds ${count} objects, smallest text ${size.toFixed(1)}`;
  return { smallest_text: size, failed: failed.slice(0, FAILED_MAX) };
}

export function mixLayout(from, to, t) {
  const before = new Map(from.objects.map((object) => [object.name, object.box]));
  const crowded = new Map(from.regions.map((region) => [region.name, region.crowding]));
  return {
    objects: to.objects.map((object) => {
      const start = before.get(object.name);
      if (start === undefined) return object;
      const { box } = object;
      const at = {
        x: mix(start.x, box.x, t),
        y: mix(start.y, box.y, t),
        w: mix(start.w, box.w, t),
        h: mix(start.h, box.h, t),
      };
      return { ...object, box: at };
    }),
    regions: to.regions.map((region) => ({
      ...region,
      crowding: mix(crowded.get(region.name) ?? region.crowding, region.crowding, t),
    })),
    smallest_text:
      from.smallest_text === null || to.smallest_text === null
        ? to.smallest_text
        : mix(from.smallest_text, to.smallest_text, t),
    failed: to.failed,
  };
}
