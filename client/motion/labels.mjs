import { caption } from "./systems.mjs";

const LABEL_SEED = 1;
const LABEL_TICKS = 120;
const PULL = 0.2;
const PUSHES = 64;

export const PREFERRED_SIDE = {
  point: "right",
  tangent: "above",
  plot: "above",
  axes: "below",
  graph: "below",
  queue: "below",
  containers: "below",
  math: "below",
  flow: "above",
};

const AWAY = { right: [1, 0], left: [-1, 0], above: [0, -1], below: [0, 1] };
const ATTACH = { point: "on", tangent: "of", plot: "on", label: "on" };

function named(object, key) {
  return Object.hasOwn(object.settings, key) ? object.settings[key].name : null;
}

function centre(box) {
  return { x: box.x + box.w / 2, y: box.y + box.h / 2 };
}

function mix(a, b, t) {
  return a + (b - a) * t;
}

function overlaps(a, b) {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

function spot(anchor, side, w, h, gap) {
  const middle = centre(anchor);
  if (side === "right") return { x: anchor.x + anchor.w + gap, y: middle.y - h / 2 };
  if (side === "left") return { x: anchor.x - gap - w, y: middle.y - h / 2 };
  if (side === "above") return { x: middle.x - w / 2, y: anchor.y - gap - h };
  return { x: middle.x - w / 2, y: anchor.y + anchor.h + gap };
}

function sideOf(box, anchor) {
  const label = centre(box);
  const subject = centre(anchor);
  const dx = (label.x - subject.x) / (box.w + anchor.w);
  const dy = (label.y - subject.y) / (box.h + anchor.h);
  if (Math.abs(dx) >= Math.abs(dy)) return dx >= 0 ? "right" : "left";
  return dy >= 0 ? "below" : "above";
}

function chain(objects, name) {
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

export function labelInputs({ scene, live, values, layout, extent }) {
  const additions = Object.entries(live).map(([name, addition]) => ({
    ...addition,
    name,
    settings: addition.settings ?? {},
  }));
  const objects = [...scene.objects, ...additions];
  const byName = new Map(objects.map((object) => [object.name, object]));
  const boxes = new Map(layout.objects.map((object) => [object.name, object.box]));
  const items = [];
  for (const object of objects) {
    const marked = object.kind === "label";
    const text = marked ? object.settings.value : caption(object, values);
    const owner = marked ? named(object, "on") : object.name;
    if (text === undefined || !boxes.has(owner)) continue;
    const measured = extent(text.text);
    if (measured === null) continue;
    items.push({
      owner,
      text: text.text,
      ...measured,
      anchor: boxes.get(owner),
      side: PREFERRED_SIDE[byName.get(owner).kind] ?? "below",
      through: chain(byName, owner),
    });
  }
  const obstacles = layout.objects
    .filter((object) => object.kind !== "label")
    .map(({ name, box }) => ({ name, box }));
  return { items, obstacles };
}

export function createLabelSolver({ d3, theme }) {
  let count = 0;
  const gap = theme.spacing[0];
  const margin = theme.geometry.label_gap;

  function solve(items, obstacles) {
    count += 1;
    const related = new Set(items.flatMap((item) => [item.owner, ...item.through]));
    const starts = items.map((item) => spot(item.anchor, item.side, item.w, item.h, gap));
    const nodes = items.map((item, i) => {
      const x = starts[i].x + item.w / 2;
      const y = starts[i].y + item.h / 2;
      return { x, y, goal: { x, y }, r: Math.hypot(item.w, item.h) / 2 + margin };
    });
    const fixed = obstacles
      .filter((obstacle) => !related.has(obstacle.name))
      .map(({ box }) => {
        const { x, y } = centre(box);
        return { x, y, fx: x, fy: y, goal: { x, y }, r: Math.hypot(box.w, box.h) / 2 + margin };
      });
    const simulation = d3
      .forceSimulation([...nodes, ...fixed])
      .randomSource(d3.randomLcg(LABEL_SEED))
      .force("collide", d3.forceCollide((node) => node.r))
      .force("x", d3.forceX((node) => node.goal.x).strength(PULL))
      .force("y", d3.forceY((node) => node.goal.y).strength(PULL));
    simulation.stop();
    simulation.tick(LABEL_TICKS);

    const placed = [];
    items.forEach((item, i) => {
      const node = nodes[i];
      // The box keeps its start corner plus the node's displacement, so an unmoved label sits
      // exactly on its preferred spot instead of a rounding away from it.
      const box = {
        x: starts[i].x + (node.x - node.goal.x),
        y: starts[i].y + (node.y - node.goal.y),
        w: item.w,
        h: item.h,
      };
      const [ux, uy] = AWAY[item.side];
      const clear = [
        ...placed.map((label) => label.box),
        ...obstacles
          .filter((obstacle) => !item.through.includes(obstacle.name))
          .map((obstacle) => obstacle.box),
      ];
      for (let n = 0; n < PUSHES && clear.some((other) => overlaps(box, other)); n += 1) {
        box.x += ux * gap;
        box.y += uy * gap;
      }
      const moved = Math.hypot(box.x - starts[i].x, box.y - starts[i].y);
      const subject = centre(item.anchor);
      placed.push({
        owner: item.owner,
        text: item.text,
        size: item.size,
        box,
        side: sideOf(box, item.anchor),
        moved,
        leader: moved > theme.geometry.leader_distance,
        offset: { x: box.x - subject.x, y: box.y - subject.y },
      });
    });
    return placed;
  }

  return { solve, calls: () => count };
}

function pairing(label) {
  return JSON.stringify([label.owner, label.text]);
}

export function mixLabels(from, to, t, objects) {
  const before = new Map(from.map((label) => [pairing(label), label]));
  const boxes = new Map(objects.map((object) => [object.name, object.box]));
  return to.map((label) => {
    const start = before.get(pairing(label));
    const offset =
      start === undefined
        ? label.offset
        : { x: mix(start.offset.x, label.offset.x, t), y: mix(start.offset.y, label.offset.y, t) };
    const subject = centre(boxes.get(label.owner));
    const { w, h } = label.box;
    return { ...label, box: { x: subject.x + offset.x, y: subject.y + offset.y, w, h }, offset };
  });
}
