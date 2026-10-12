import { regionBoxes } from "./stage.mjs";

const SUBJECT = { point: "on", tangent: "of", label: "on", plot: "on" };
const UNPLACED = new Set(["iterate", "dial"]);
const FAILED_MAX = 200;

function named(object, key) {
  return Object.hasOwn(object.settings, key) ? object.settings[key].name : null;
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

function arrow(source, target, reach) {
  if (target === undefined) {
    return spanning([right(source), middle(source)], [right(source) + reach, middle(source)]);
  }
  if (source === undefined) {
    return spanning([target.x - reach, middle(target)], [target.x, middle(target)]);
  }
  if (source.x + source.w / 2 <= target.x + target.w / 2) {
    return spanning([right(source), middle(source)], [target.x, middle(target)]);
  }
  return spanning([source.x, middle(source)], [right(target), middle(target)]);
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

export function layoutScene({ scene, values, live, theme, measure }) {
  const regions = regionBoxes(scene.board, theme);
  const areas = new Map(regions.map(({ name, box }) => [name, box]));
  const additions = Object.entries(live).map(([name, addition]) => ({
    ...addition,
    name,
    region: areas.has(addition.region) ? addition.region : regions[0].name,
    settings: addition.settings ?? {},
  }));
  const objects = [...scene.objects, ...additions];
  const [, inset, gap, , reach] = theme.spacing;
  const inflows = new Set(
    objects
      .filter((object) => object.kind === "flow" && named(object, "from") === null)
      .map((object) => named(object, "into")),
  );
  const boxes = new Map();
  const homes = new Map();
  const sized = new Map();
  const floors = new Map();

  function flowed(object, size, area) {
    const below = boxes.get(named(object, "below"));
    const beside = boxes.get(named(object, "beside"));
    let x = area.x + inset;
    let y = floors.has(object.region) ? floors.get(object.region) + gap : area.y + inset;
    if (beside !== undefined) {
      x = right(beside) + gap;
      y = beside.y;
    } else if (below !== undefined) {
      x = below.x;
      y = bottom(below) + gap;
    }
    const align = beside === undefined ? named(object, "align") : null;
    if (align === "left") x = area.x + inset;
    else if (align === "right") x = right(area) - inset - size.w;
    else if (align !== null) x = area.x + (area.w - size.w) / 2;
    if (inflows.has(object.name)) x += reach;
    return { x, y, w: size.w, h: size.h };
  }

  function place(object) {
    const size = measure(object, values);
    if (object.kind === "flow") {
      const source = boxes.get(named(object, "from"));
      const target = boxes.get(named(object, "into"));
      if (source === undefined && target === undefined) return;
      homes.set(object.name, homes.get(named(object, target === undefined ? "from" : "into")));
      boxes.set(object.name, arrow(source, target, reach));
      sized.set(object.name, size.texts);
      return;
    }
    const subject = Object.hasOwn(SUBJECT, object.kind)
      ? boxes.get(named(object, SUBJECT[object.kind]))
      : undefined;
    if (subject !== undefined) {
      boxes.set(object.name, { ...subject });
    } else {
      boxes.set(object.name, flowed(object, size, areas.get(object.region)));
    }
    homes.set(object.name, object.region);
    sized.set(object.name, size.texts);
  }

  for (const object of objects) {
    if (UNPLACED.has(object.kind)) continue;
    place(object);
    if (!boxes.has(object.name)) continue;
    const home = homes.get(object.name);
    const low = bottom(boxes.get(object.name));
    floors.set(home, Math.max(floors.get(home) ?? low, low));
  }

  const placed = objects.filter((object) => boxes.has(object.name));
  const texts = [];
  const reported = regions.map(({ name, box: area }) => {
    const members = placed.filter((object) => homes.get(object.name) === name);
    const counted = members.filter((object) => object.kind !== "flow").length;
    const extent = members.map((object) => boxes.get(object.name));
    const crowding =
      extent.length === 0
        ? 0
        : Math.max(
            (Math.max(...extent.map(bottom)) - area.y + inset) / area.h,
            (Math.max(...extent.map(right)) - area.x + inset) / area.w,
          );
    const factor = crowding > 1 ? 1 / crowding : 1;
    const sizes = members.flatMap((object) => sized.get(object.name) ?? []);
    for (const object of members) {
      boxes.set(object.name, shrunk(boxes.get(object.name), area, factor));
    }
    if (sizes.length > 0) {
      texts.push({ region: name, count: counted, size: Math.min(...sizes) * factor });
    }
    return { name, box: { ...area }, count: counted, crowding };
  });

  return {
    objects: placed.map((object) => ({
      name: object.name,
      kind: object.kind,
      region: homes.get(object.name),
      box: boxes.get(object.name),
    })),
    regions: reported,
    texts,
    ...legibility(texts, theme),
  };
}

export function legibility(texts, theme) {
  if (texts.length === 0) return { smallest_text: 0, failed: null };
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
    smallest_text: mix(from.smallest_text, to.smallest_text, t),
    failed: to.failed,
  };
}
