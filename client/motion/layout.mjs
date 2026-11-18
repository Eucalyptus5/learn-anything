import { PREFERRED_SIDE, TITLES } from "./labels.mjs";
import { regionBoxes } from "./stage.mjs";

const SUBJECT = {
  point: "on",
  body: "on",
  tangent: "of",
  label: "on",
  plot: "on",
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
  box: "of",
};
const UNPLACED = new Set(["iterate", "dial"]);
const FAILED_MAX = 200;
const WRAP_TALL = 0.9;
const WRAP_NARROW = 0.6;
const WRAP_GAIN = 1.2;

export function named(object, key) {
  if (!Object.hasOwn(object.settings, key)) return null;
  const value = object.settings[key];
  const first = value.kind === "tuple" || value.kind === "list" ? value.items[0] : value;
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

function widest(one, other) {
  if (one === undefined || other === undefined) return one ?? other;
  return Object.fromEntries(
    Object.entries(other).map(([side, size]) => [side, Math.max(size, one[side])]),
  );
}

export function reached(box, reach) {
  if (reach === undefined) return box;
  return {
    x: box.x - reach.left,
    y: box.y - reach.top,
    w: box.w + reach.left + reach.right,
    h: box.h + reach.top + reach.bottom,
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

const DEEP = { above: "top", below: "bottom", left: "left", right: "right" };

// A note is measured as its callout draws it at zoom 1: its text in a frame padded by spacing[0].
function noted(objects, extent, theme) {
  const byName = new Map(objects.map((object) => [object.name, object]));
  const [pad] = theme.spacing;
  const notes = new Map();
  for (const object of objects) {
    if (object.kind !== "callout") continue;
    const target = byName.get(named(object, "on"));
    if (target === undefined || Object.hasOwn(SUBJECT, target.kind)) continue;
    const measured = extent(unread(object.settings.value));
    if (measured === null) continue;
    const side = object.settings.side?.name ?? PREFERRED_SIDE.callout;
    notes.set(object.name, {
      on: target.name,
      side,
      w: measured.w + 2 * pad,
      h: measured.h + 2 * pad,
    });
  }
  return notes;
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
  const used = new Set(
    scene.objects.filter((object) => !UNPLACED.has(object.kind)).map((object) => object.region),
  );
  // A board with nothing outside its stage lays out on the full board, so no region sits empty.
  const folded = used.size === 1 && used.has("stage");
  const regions = regionBoxes(folded ? "full" : scene.board, theme);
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
  // A plot's caption above stands over its axes' top edge, a label gap off the plot, so an axes
  // laid after another member keeps that caption's room past the gap that follows the member.
  const lift = (name) => {
    const plots = objects.filter(
      (object) =>
        object.kind === "plot" &&
        named(object, "on") === name &&
        object.settings.label !== undefined &&
        (named(object, "side") ?? PREFERRED_SIDE.plot) === "above",
    );
    const rooms = plots
      .map((object) => extent(unread(object.settings.label)))
      .filter((measured) => measured !== null)
      .map((measured) => measured.h + theme.geometry.label_gap);
    return Math.max(0, ...rooms);
  };
  // A note's room is kept beside the member it points at as a caption's is, whether or not the
  // note shows yet: the arrow's reach and the note's depth on its side, and on the two other sides
  // whatever the note overhangs the member by. A note below sits past the caption room.
  const notes = noted(objects, extent, theme);
  const shaft = theme.spacing[3];
  const noteRoom = (name) => {
    const note = notes.get(name);
    const size = sizes.get(note.on);
    const across = note.side === "above" || note.side === "below";
    const over = Math.max(0, across ? (note.w - size.w) / 2 : (note.h - size.h) / 2);
    const room = across
      ? { top: 0, bottom: 0, left: over, right: over }
      : { top: over, bottom: over, left: 0, right: 0 };
    room[DEEP[note.side]] = shaft + (across ? note.h : note.w);
    return room;
  };
  const roomOf = (name) => {
    const room = { top: 0, bottom: 0, left: 0, right: 0 };
    for (const [each, note] of notes) {
      if (note.on !== name) continue;
      const kept = noteRoom(each);
      for (const side of Object.keys(room)) room[side] = Math.max(room[side], kept[side]);
    }
    return room;
  };
  const calloutRoom = (name) => {
    const room = noteRoom(name);
    const { on, side } = notes.get(name);
    return side === "below" ? { ...room, bottom: room.bottom + (reserves.get(on) ?? 0) } : room;
  };
  // A box's frame stands spacing[2] off its members, past a member's caption room, and its caption
  // keeps above the frame a spacing[0] off, so each member keeps that room as a note's is kept:
  // the fit leaves it and the camera frames it inside the region.
  const rings = new Map();
  for (const object of objects) {
    if (object.kind !== "box") continue;
    const { label } = object.settings;
    const measured = label === undefined ? null : extent(unread(label));
    const above = measured === null ? 0 : theme.spacing[0] + measured.h;
    for (const { name } of object.settings.of.items) {
      const below = gap + (reserves.get(name) ?? 0);
      const room = { top: gap + above, bottom: below, left: gap, right: gap };
      rings.set(name, widest(rings.get(name), room));
    }
  }
  const roomOver = (name) =>
    widest(notes.has(name) ? calloutRoom(name) : undefined, rings.get(name));
  const withRoom = (name, box, factor = 1) => {
    const kept = roomOver(name);
    if (kept === undefined) return box;
    const room = Object.entries(kept).map(([side, size]) => [side, size * factor]);
    return reached(box, Object.fromEntries(room));
  };
  const reachOf = (name) => widest(sizes.get(name).reach, roomOver(name));
  // A row of members laid beside one another shares its lead's top, so the row starts past the
  // deepest top room any of its members keeps and moves down as one; a member below one of them
  // starts past that member and past any note room kept under the row, but not a partner's box.
  const byName = new Map(objects.map((object) => [object.name, object]));
  const leads = new Map();
  const rowTops = new Map();
  for (const object of objects) {
    let lead = object;
    while (byName.has(named(lead, "beside"))) lead = byName.get(named(lead, "beside"));
    leads.set(object.name, lead.name);
    rowTops.set(lead.name, Math.max(rowTops.get(lead.name) ?? 0, roomOf(object.name).top));
  }
  const reach = (name) => ((widths.get(name) ?? 0) - sizes.get(name).w) / 2;
  const apart = (left, name) =>
    widths.has(left) && widths.has(name)
      ? Math.max(gap, reach(left) + 2 * gap + reach(name))
      : Math.max(0, reach(left)) + gap + Math.max(0, reach(name));
  const inflows = new Map();
  const outflows = new Map();
  for (const object of objects) {
    if (object.kind !== "flow") continue;
    const [from, into] = [named(object, "from"), named(object, "into")];
    const w = sizes.get(object.name).w;
    if (from === null) inflows.set(into, Math.max(inflows.get(into) ?? 0, w));
    else if (into === null) outflows.set(from, Math.max(outflows.get(from) ?? 0, w));
  }

  const splits = new Map();
  function stacked(name) {
    return objects.filter(
      (object) =>
        object.region === name &&
        sizes.has(object.name) &&
        object.kind !== "flow" &&
        !Object.hasOwn(SUBJECT, object.kind) &&
        named(object, "beside") === null,
    );
  }

  function arrange() {
    const boxes = new Map();
    const homes = new Map();
    const floors = new Map();
    const columns = new Map();

    function columnOf(object) {
      const split = splits.get(object.region);
      if (split === undefined) return 1;
      const order = stacked(object.region).indexOf(object);
      if (order >= 0) return order >= split ? 2 : 1;
      const ref = named(object, "beside") ?? named(object, SUBJECT[object.kind] ?? "below");
      return columns.get(ref) ?? 1;
    }

    // A column's span is its stack's widest member, so align reads within the column; column two
    // starts at the region's left like column one and moves right as a block once both are laid.
    function spanOf(object, area) {
      const split = splits.get(object.region);
      if (split === undefined) return { x: area.x + inset, w: area.w - 2 * inset };
      const stack = stacked(object.region);
      const members = columns.get(object.name) === 1 ? stack.slice(0, split) : stack.slice(split);
      const widths = members.map((each) => sizes.get(each.name).w + (inflows.get(each.name) ?? 0));
      return { x: area.x + inset, w: Math.max(...widths) };
    }

    // Equations laid below one another in one column, none in a beside row, are one run: it is
    // centred by its widest line and every line starts at its left edge, so a derivation aligns.
    const lone = (object) =>
      object.kind === "math" &&
      sizes.has(object.name) &&
      named(object, "beside") === null &&
      !objects.some((each) => named(each, "beside") === object.name && sizes.has(each.name));
    const linked = (above, next) =>
      lone(above) &&
      lone(next) &&
      above.region === next.region &&
      columnOf(above) === columnOf(next);
    function runOf(object) {
      let first = object;
      for (;;) {
        const above = byName.get(named(first, "below"));
        if (above === undefined || !linked(above, first)) break;
        first = above;
      }
      const run = [first];
      for (;;) {
        const last = run.at(-1);
        const next = objects.find(
          (each) => named(each, "below") === last.name && linked(last, each),
        );
        if (next === undefined) return run.includes(object) ? run : [object];
        run.push(next);
      }
    }

    // A row of members laid beside one another is centred as a whole on its column, so a narrow
    // member sits on the column's middle rather than its left edge.
    function rowWidth(lead) {
      let width = sizes.get(lead).w + (inflows.get(lead) ?? 0);
      let last = lead;
      for (;;) {
        const next = objects.find((each) => named(each, "beside") === last && sizes.has(each.name));
        if (next === undefined) return width;
        const room = roomOf(last).right + gap + roomOf(next.name).left;
        width += Math.max(apart(last, next.name), room) + (inflows.get(next.name) ?? 0);
        width += sizes.get(next.name).w;
        last = next.name;
      }
    }

    function flowed(object, size, area) {
      const column = columnOf(object);
      const floor = `${object.region}#${column}`;
      let below = boxes.get(named(object, "below"));
      if (below !== undefined && columns.get(named(object, "below")) !== column) below = undefined;
      const beside = boxes.get(named(object, "beside"));
      const span = spanOf(object, area);
      const own = roomOf(object.name);
      const top = rowTops.get(object.name) ?? own.top;
      const width = Math.max(...runOf(object).map((each) => rowWidth(each.name)));
      let x = span.x + (span.w - width) / 2;
      let y = area.y + inset + top;
      if (floors.has(floor)) y = floors.get(floor) + gap + lift(object.name) + top;
      if (beside !== undefined) {
        const left = named(object, "beside");
        x = right(beside) + Math.max(apart(left, object.name), roomOf(left).right + gap + own.left);
        y = beside.y + Math.max(0, (beside.h - size.h) / 2);
      } else if (below !== undefined) {
        const above = named(object, "below");
        const lead = leads.get(above);
        const row = objects.filter(
          ({ name }) =>
            leads.get(name) === lead &&
            boxes.has(name) &&
            (name === above || roomOf(name).bottom > 0),
        );
        const lows = row.map(
          ({ name }) => bottom(boxes.get(name)) + (reserves.get(name) ?? 0) + roomOf(name).bottom,
        );
        y = Math.max(...lows) + gap + lift(object.name) + top;
      }
      const align = beside === undefined ? named(object, "align") : null;
      if (align === "left") x = span.x;
      else if (align === "right") x = right(span) - size.w;
      else if (align !== null) x = span.x + (span.w - size.w) / 2;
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
      columns.set(object.name, columnOf(object));
      place(object);
      if (!boxes.has(object.name)) continue;
      const home = `${homes.get(object.name)}#${columns.get(object.name)}`;
      const low =
        bottom(boxes.get(object.name)) +
        (reserves.get(object.name) ?? 0) +
        roomOf(object.name).bottom;
      floors.set(home, Math.max(floors.get(home) ?? low, low));
    }
    // Column two is centred on the member it follows, so it reads as beside that member rather
    // than parked in the region's top corner, and the leftmost thing it draws, an inflowing arrow's
    // tail included, starts two gaps clear of everything column one draws: beside members, caption
    // overhang, reach and an outflowing arrow's tip.
    for (const [region, split] of splits) {
      const stack = stacked(region);
      const lead = stack[split];
      const followed = boxes.get(named(lead, "below") ?? stack[split - 1].name);
      const homed = objects.filter(
        (object) => homes.get(object.name) === region && object.kind !== "flow",
      );
      const span = (column) =>
        union(
          homed
            .filter((object) => columns.get(object.name) === column)
            .map((object) => {
              const box = boxes.get(object.name);
              return { ...box, h: box.h + (reserves.get(object.name) ?? 0) };
            }),
        );
      const [first, second] = [span(1), span(2)];
      const centred = followed.y + followed.h / 2 - second.h / 2;
      const top =
        second.h <= first.h
          ? Math.min(Math.max(centred, first.y), first.y + first.h - second.h)
          : first.y;
      const drawn = (object) => {
        const box = boxes.get(object.name);
        const over = Math.max(0, reach(object.name));
        const inflow = inflows.get(object.name) ?? 0;
        return union([
          reached(box, reachOf(object.name)),
          { ...box, x: box.x - over - inflow, w: box.w + 2 * over + inflow },
          { ...box, w: box.w + (outflows.get(object.name) ?? 0) },
        ]);
      };
      const extents = (column) =>
        homed.filter((object) => columns.get(object.name) === column).map(drawn);
      const start = Math.max(...extents(1).map(right)) + 2 * gap;
      const shift = start - Math.min(...extents(2).map((box) => box.x));
      for (const object of homed) {
        if (columns.get(object.name) !== 2) continue;
        const box = boxes.get(object.name);
        boxes.set(object.name, { ...box, x: box.x + shift, y: box.y + top - second.y });
      }
      for (const object of objects) {
        if (object.kind === "flow" && homes.get(object.name) === region) {
          flowing(object, boxes, homes, sizes.get(object.name).w, head);
        }
      }
    }
    return { boxes, homes };
  }

  function broken(name, split) {
    const stack = stacked(name);
    const first = new Set(stack.slice(0, split).map((object) => object.name));
    return stack.slice(split).some((object) => first.has(named(object, "below")));
  }

  // The camera pads what it frames by spacing[3] and scales down whatever overflows, so a box that
  // only kept crowding at 1 would still be shrunk, text and all, once its neighbours showed.
  function roomy(name, area) {
    const { boxes, homes } = arrange();
    const extent = [...boxes]
      .filter(([each]) => homes.get(each) === name)
      .map(([each, box]) => withRoom(each, box));
    const content = union(extent);
    return (
      crowded(extent, area, inset) <= 1 &&
      content.w + 2 * pad <= area.w &&
      content.h + 2 * pad <= area.h
    );
  }

  function holds(name, area) {
    const { boxes, homes } = arrange();
    const content = union(
      [...boxes]
        .filter(([each]) => homes.get(each) === name)
        .map(([each, box]) => reached(box, reachOf(each))),
    );
    return content.w + 2 * pad <= area.w && content.h + 2 * pad <= area.h;
  }

  for (const { name, box: area } of regions) {
    const filling = objects
      .filter((object) => object.region === name && sizes.has(object.name))
      .map((object) => sizes.get(object.name))
      .filter((size) => Object.hasOwn(size, "aspect") || Object.hasOwn(size, "tall"));
    if (filling.length === 0) continue;
    // A number line widens as the others do but keeps the height its numbers hang, so it reports
    // that height rather than an aspect.
    const widen = (w) => {
      for (const size of filling) Object.assign(size, { w, h: size.tall ?? w / size.aspect });
    };
    const fit = () => {
      let [low, high] = [0, area.w];
      while (high - low > 1) {
        const middle = (low + high) / 2;
        widen(middle);
        if (roomy(name, area)) low = middle;
        else high = middle;
      }
      widen(low);
      const { boxes, homes } = arrange();
      const own = [...boxes].filter(([each]) => homes.get(each) === name);
      return { low, content: union(own.map(([, box]) => box)) };
    };
    // A stack that fills the region's height while leaving its width empty is tried in two columns.
    // A split that leaves every below in one column beats one that breaks a chain, then the larger
    // content wins, and only a split that keeps every member's reach inside the region counts.
    const single = fit();
    const count = stacked(name).length;
    const tall = single.content.h + 2 * pad >= WRAP_TALL * area.h;
    const narrow = single.content.w + 2 * pad < WRAP_NARROW * area.w;
    if (!tall || !narrow || count < 2) continue;
    const floor = single.content.w * single.content.h * WRAP_GAIN;
    let best = { split: null, size: floor, low: single.low, kept: false };
    for (let split = 1; split < count; split += 1) {
      splits.set(name, split);
      const tried = fit();
      const got = tried.content.w * tried.content.h;
      const kept = !broken(name, split);
      const better = kept === best.kept ? got > best.size : kept;
      if (got > floor && better && holds(name, area)) {
        best = { split, size: got, low: tried.low, kept };
      }
    }
    if (best.split === null) splits.delete(name);
    else splits.set(name, best.split);
    widen(best.low);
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
    const content = union(
      members.map((object) => withRoom(object.name, boxes.get(object.name), factor)),
    );
    const aligned = members.some((object) => named(object, "align") !== null);
    const dx = aligned ? 0 : area.x + area.w / 2 - (content.x + content.w / 2);
    const dy = middle(area) - middle(content);
    for (const object of members) {
      const box = boxes.get(object.name);
      boxes.set(object.name, { ...box, x: box.x + dx, y: box.y + dy });
    }
  }

  const texts = [];
  const reported = regions.map(({ name, box: area }) => {
    const members = placed.filter((object) => homes.get(object.name) === name);
    const count = members.filter((object) => object.kind !== "flow").length;
    const crowding = crowdings.get(name);
    const factor = crowding > 1 ? 1 / crowding : 1;
    const held = members.flatMap((object) =>
      sizes.get(object.name).texts.map((size) => size * factor),
    );
    if (held.length > 0) texts.push({ region: name, count, size: Math.min(...held) });
    return { name, box: { ...area }, count, crowding };
  });

  return {
    objects: placed.map((object) => {
      const laid = {
        name: object.name,
        kind: object.kind,
        region: homes.get(object.name),
        box: boxes.get(object.name),
      };
      const factor = factors.get(laid.region);
      const over = widths.has(object.name) ? Math.max(0, reach(object.name)) * factor : 0;
      const below = (reserves.get(object.name) ?? 0) * factor;
      const captioned = over > 0 || below > 0 ? { ...laid, caption: { over, below } } : laid;
      const room = reachOf(object.name);
      if (room === undefined) return captioned;
      const sides = Object.entries(room).map(([side, size]) => [side, size * factor]);
      return { ...captioned, reach: Object.fromEntries(sides) };
    }),
    regions: reported,
    texts,
    ...legibility(texts, theme),
    drawings: additions
      .filter((object) => !UNPLACED.has(object.kind))
      .map((object) => ({ object, size: sizes.get(object.name) })),
  };
}

// A live drawing is laid after the camera, at its natural size, so it never moves the frame the
// prepared scene set. It takes only free space, and a spot is free only while the region's content
// plus the camera's padding would still fit around it, as the prepared content does.
export function placeDrawings(layout, theme) {
  const [, inset, gap, pad] = theme.spacing;
  const head = theme.spacing[1];
  const boxes = new Map(layout.objects.map((object) => [object.name, object.box]));
  const homes = new Map(layout.objects.map((object) => [object.name, object.region]));
  const reaches = new Map(
    layout.objects
      .filter((object) => object.reach !== undefined)
      .map(({ name, region, reach }) => [
        name,
        Object.fromEntries(
          Object.entries(reach).map(([side, size]) => [side, size * layout.scales[region]]),
        ),
      ]),
  );
  const taken = (name) => reached(boxes.get(name), reaches.get(name));

  function vacancy(size, home) {
    const held = [...boxes.keys()].map(taken);
    const order = [
      ...layout.regions.filter(({ name }) => name === home),
      ...layout.regions.filter(({ name }) => name !== home),
    ];
    for (const { name, box: area } of order) {
      const extent = [...boxes.keys()].filter((each) => homes.get(each) === name).map(taken);
      for (let y = area.y + inset; y + size.h <= bottom(area) - inset; y += gap) {
        for (let x = area.x + inset; x + size.w <= right(area) - inset; x += gap) {
          const box = { x, y, w: size.w, h: size.h };
          if (held.some((other) => overlaps(box, other, gap))) continue;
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
  for (const { object, size } of layout.drawings) {
    if (object.kind === "flow") {
      flowing(object, boxes, homes, size.w, head);
      continue;
    }
    const subject = Object.hasOwn(SUBJECT, object.kind)
      ? named(object, SUBJECT[object.kind])
      : null;
    const spot = boxes.has(subject)
      ? { region: homes.get(subject), box: { ...boxes.get(subject) } }
      : vacancy(size, object.region);
    if (spot === null) {
      const names = layout.regions.map(({ name }) => name).join(", ");
      unplaced = `layout: no room for ${object.name} in ${names}`.slice(0, FAILED_MAX);
      break;
    }
    boxes.set(object.name, spot.box);
    homes.set(object.name, spot.region);
    if (size.reach !== undefined) reaches.set(object.name, size.reach);
  }

  const drawn = layout.drawings.filter(({ object }) => boxes.has(object.name));
  const homed = (name) => drawn.filter(({ object }) => homes.get(object.name) === name);
  const counts = new Map(
    layout.regions.map(({ name, count }) => [
      name,
      count + homed(name).filter(({ object }) => object.kind !== "flow").length,
    ]),
  );
  const texts = layout.texts.map((text) => ({ ...text, count: counts.get(text.region) }));
  for (const { name } of layout.regions) {
    const held = homed(name).flatMap(({ size }) => size.texts);
    if (held.length === 0) continue;
    texts.push({ region: name, count: counts.get(name), size: Math.min(...held) });
  }
  const { drawings, ...framed } = layout;
  return {
    ...framed,
    objects: [
      ...layout.objects,
      ...drawn.map(({ object, size }) => ({
        name: object.name,
        kind: object.kind,
        region: homes.get(object.name),
        box: boxes.get(object.name),
        ...(size.reach === undefined ? {} : { reach: size.reach }),
      })),
    ],
    regions: layout.regions.map((region) => ({ ...region, count: counts.get(region.name) })),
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
  const areas = new Map(from.regions.map((region) => [region.name, region]));
  const glided = (start, box) =>
    start === undefined
      ? box
      : {
          x: mix(start.x, box.x, t),
          y: mix(start.y, box.y, t),
          w: mix(start.w, box.w, t),
          h: mix(start.h, box.h, t),
        };
  const names = to.regions.map(({ name }) => name);
  return {
    objects: to.objects.map((object) => ({
      ...object,
      box: glided(before.get(object.name), object.box),
    })),
    regions: to.regions.map((region) => {
      const start = areas.get(region.name);
      return {
        ...region,
        box: glided(start?.box, region.box),
        crowding: mix(start?.crowding ?? region.crowding, region.crowding, t),
      };
    }),
    scales: Object.fromEntries(
      names.map((name) => [name, mix(from.scales[name] ?? to.scales[name], to.scales[name], t)]),
    ),
    views: Object.fromEntries(
      names.map((name) => [name, glided(from.views[name], to.views[name])]),
    ),
    shown: to.shown,
    whole: to.whole,
    smallest_text:
      from.smallest_text === null || to.smallest_text === null
        ? to.smallest_text
        : mix(from.smallest_text, to.smallest_text, t),
    failed: to.failed,
  };
}
