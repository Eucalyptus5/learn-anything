import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { BLOCKS } from "../../client/motion/blocks.mjs";
import { createGlyphCache } from "../../client/motion/glyphs.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { createTypeset } from "../../client/motion/typeset.mjs";
import { manualClock, recordingSurface, shownTexts } from "./doubles.mjs";
import { classic, mathjax } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const BFS = read("./fixtures/scenes/bfs.json");
const VISIT = read("./fixtures/scenes/visit.json");
const TOWN = read("./fixtures/scenes/town.json");
const ROAD = read("./fixtures/scenes/road.json");
const REVEAL = read("./fixtures/scenes/reveal.json");
const ARRAY = read("./fixtures/scenes/array.json");
const D3 = classic("d3.min.js", "d3");
const DAGRE = classic("dagre.min.js", "dagre");
const TYPESET = createTypeset(await mathjax());
const FRAME = 1000 / 30;
const SETTLE = 6000;
const GRAPH = BFS.scene.objects.find((object) => object.name === "g").settings;
const NODES = GRAPH.nodes.items.map((item) => item.name);
const EDGES = GRAPH.edges.items.map((edge) => edge.items.map((item) => item.name));
const STEPS = BFS.scene.steps.length;

function mount(scene = structuredClone(BFS.scene)) {
  const clock = manualClock(FRAME);
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset: TYPESET,
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: { dagre: DAGRE, d3: D3 },
  });
  const loaded = runtime.load({ scene_id: "bfs", version: 1, data: scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded));
  clock.advance(FRAME);
  return { clock, surface, runtime, loaded: loaded.report };
}

function shown(runtime, clock, n) {
  const result = runtime.show(n);
  assert.equal(result.outcome, "fired", JSON.stringify(result));
  clock.advance(FRAME);
  return result.report;
}

function settled(runtime, clock, n) {
  const fired = runtime.play(n);
  assert.equal(fired.outcome, "fired", JSON.stringify(fired));
  let report = fired.report;
  for (let frames = 0; !report.settled; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    clock.advance(FRAME);
    report = runtime.probe();
  }
  return report;
}

function inked(record) {
  const numbers = record.d.match(/-?\d*\.?\d+(?:e[-+]?\d+)?/g).map(Number);
  const points = [];
  for (let i = 0; i < numbers.length; i += 2) {
    points.push([record.x + record.scale * numbers[i], record.y + record.scale * numbers[i + 1]]);
  }
  return points;
}

function nodes(report) {
  return Object.fromEntries(
    report.objects
      .filter((object) => object.kind === "node")
      .map((object) => [object.name.slice("g.".length), object.box]),
  );
}

function items(report) {
  return report.objects
    .filter((object) => object.kind === "item")
    .sort((a, b) => a.box.x - b.box.x);
}

function circle(report, node) {
  const box = nodes(report)[node];
  const [x, y] = report.positions.points[`g.${node}`];
  return { x, y, r: box.w / 2 };
}

function lettered(surface) {
  const glyphs = [...surface.records]
    .filter(([id]) => id.startsWith("g:text:"))
    .map(([, record]) => record);
  let at = 0;
  const named = new Map();
  for (const node of NODES) {
    const count = TYPESET({ label: node }).glyphs.length;
    assert.ok(count > 0);
    named.set(node, glyphs.slice(at, at + count));
    at += count;
  }
  assert.equal(at, glyphs.length);
  return named;
}

function apart([px, py], [ax, ay], [bx, by]) {
  const [dx, dy] = [bx - ax, by - ay];
  const t = Math.min(Math.max(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0), 1);
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

function edge(pair) {
  return {
    kind: "tuple",
    items: pair.map((each) => ({ index: null, kind: "ref", name: each })),
  };
}

function overlapping(a, b) {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

test("a graph lays out the same twice with edges ending on node boxes and names inside nodes", () => {
  const first = mount();
  const second = mount();
  const report = shown(first.runtime, first.clock, 1);
  const again = shown(second.runtime, second.clock, 1);
  assert.deepEqual(Object.keys(nodes(report)), NODES);
  assert.deepEqual(nodes(again), nodes(report));
  for (const box of Object.values(nodes(report))) assert.ok(Math.abs(box.w - box.h) <= 1e-9);
  EDGES.forEach(([a, b], n) => {
    const { points } = first.surface.records.get(`g:edge:${n}`);
    for (const [end, node] of [
      [points[0], a],
      [points.at(-1), b],
    ]) {
      const { x, y, r } = circle(report, node);
      const off = Math.abs(Math.hypot(end[0] - x, end[1] - y) - r);
      assert.ok(off <= 1, `edge ${a}-${b} ends ${off} off ${node}`);
    }
  });
  for (const [node, records] of lettered(first.surface)) {
    const { x, y, r } = circle(report, node);
    for (const record of records) {
      for (const [px, py] of inked(record)) {
        assert.ok(Math.hypot(px - x, py - y) <= r, `${node} glyph leaves its node`);
      }
    }
  }
});

test("a graph draws every node one size, with room around each name", () => {
  const { clock, surface, runtime } = mount();
  const report = shown(runtime, clock, 1);
  const sizes = new Set(Object.values(nodes(report)).map((box) => box.w));
  assert.equal(sizes.size, 1, [...sizes].join(" "));
  for (const [node, records] of lettered(surface)) {
    const { x, y, r } = circle(report, node);
    for (const record of records) {
      const room = (THEME.spacing[0] + THEME.spacing[1]) / 2;
      const clear = (room * record.scale * 1000) / THEME.text.body;
      for (const [px, py] of inked(record)) {
        assert.ok(Math.hypot(px - x, py - y) <= r - clear + 1e-9, `${node} crowds its ring`);
      }
    }
  }
});

test("the names in a graph share one baseline below their node centres", () => {
  const { clock, surface, runtime } = mount();
  const report = shown(runtime, clock, 1);
  const drops = [];
  for (const [node, records] of lettered(surface)) {
    const { glyphs } = TYPESET({ label: node });
    records.forEach((record, k) => {
      drops.push(record.y - record.scale * glyphs[k].y - circle(report, node).y);
    });
  }
  assert.ok(Math.max(...drops) - Math.min(...drops) <= 0.01, drops.join(" "));
});

test("an edge is a straight line unless that line would cross another node", () => {
  const scene = structuredClone(BFS.scene);
  const g = scene.objects.find((object) => object.name === "g").settings;
  g.edges.items.push(edge(["home", "lake"]), edge(["home", "school"]));
  const ends = g.edges.items.map((each) => each.items.map((item) => item.name));
  for (const [mounted, pairs] of [
    [mount(), EDGES],
    [mount(scene), ends],
  ]) {
    const report = shown(mounted.runtime, mounted.clock, 1);
    const [[glyph]] = lettered(mounted.surface).values();
    const margin = (THEME.spacing[0] * glyph.scale * 1000) / THEME.text.body;
    let routed = 0;
    pairs.forEach(([a, b], n) => {
      const { points } = mounted.surface.records.get(`g:edge:${n}`);
      const others = NODES.filter((node) => node !== a && node !== b).map((node) =>
        circle(report, node),
      );
      for (const [i, point] of points.slice(1).entries()) {
        for (const { x, y, r } of others) {
          assert.ok(apart([x, y], points[i], point) > r, `edge ${a}-${b} crosses a node`);
        }
      }
      const [from, to] = [circle(report, a), circle(report, b)];
      const line = [
        [from.x, from.y],
        [to.x, to.y],
      ];
      const clear = others.every(({ x, y, r }) => apart([x, y], ...line) > r + margin);
      if (clear) assert.equal(points.length, 2, `edge ${a}-${b} bends`);
      else routed += 1;
    });
    if (pairs !== EDGES) assert.ok(routed > 0, "no edge needed a route");
  }
});

test("the visit order highlights exactly the visited nodes at each moment", () => {
  const { clock, surface, runtime } = mount();
  for (let n = 0; n <= STEPS; n += 1) {
    const report = shown(runtime, clock, n);
    const lit = new Set();
    for (const [id, record] of surface.records) {
      if (!id.startsWith("g:") || record.role !== "accent" || record.opacity <= 0) continue;
      assert.equal(record.kind, "fill", id);
      const halfway = (values) => (Math.min(...values) + Math.max(...values)) / 2;
      const [x, y] = [0, 1].map((axis) => halfway(record.points.map((point) => point[axis])));
      const node = NODES.find((each) => {
        const centre = circle(report, each);
        return Math.hypot(x - centre.x, y - centre.y) < centre.r / 2;
      });
      assert.notEqual(node, undefined, id);
      lit.add(node);
    }
    assert.deepEqual([...lit].sort(), [...report.dials["g.visited"]].sort(), `show(${n})`);
  }
  assert.deepEqual(runtime.probe().dials["g.visited"], BFS.expected.visited);
});

test("a visit joined by then fills its node before the nodes of the next stage", () => {
  const { clock, surface, runtime } = mount(structuredClone(VISIT.scene));
  const fill = (node) => surface.records.get(`g:visit:${node}`).opacity;
  const [[first], [second]] = VISIT.scene.steps[2].stages;
  shown(runtime, clock, 3);
  const full = fill("home");
  assert.ok(full > 0);
  shown(runtime, clock, 2);
  assert.equal(runtime.play(3).outcome, "fired");
  clock.advance((first.duration_s * 1000) / 2);
  assert.ok(fill("shop") > 0 && fill("shop") < full, `shop ${fill("shop")}`);
  for (const node of ["park", "school"]) assert.equal(fill(node), 0, node);
  clock.advance((first.duration_s * 1000) / 2 + (second.duration_s * 1000) / 2);
  assert.equal(fill("shop"), full);
  for (const node of ["park", "school"]) {
    assert.ok(fill(node) > 0 && fill(node) < full, `${node} ${fill(node)}`);
  }
  assert.equal(fill("gym"), 0);
});

function centreX(box) {
  return box.x + box.w / 2;
}

function inside(box, area) {
  return (
    box.x >= area.x - 1e-6 &&
    box.y >= area.y - 1e-6 &&
    box.x + box.w <= area.x + area.w + 1e-6 &&
    box.y + box.h <= area.y + area.h + 1e-6
  );
}

const TITLE_GAP = THEME.spacing[3];
// Reports round to 1e-3, so a centre summed from rounded terms can miss by up to 1.5e-3.
const CENTRED = 2e-3;
const HEAD_NODES = {
  home: { x: 745.707, y: 136.83, w: 108.585, h: 108.585 },
  shop: { x: 745.707, y: 309.415, w: 108.585, h: 108.585 },
  park: { x: 820, y: 482, w: 108.585, h: 108.585 },
  school: { x: 671.415, y: 482, w: 108.585, h: 108.585 },
  gym: { x: 671.415, y: 654.585, w: 108.585, h: 108.585 },
};

function separation(a, b) {
  const dx = Math.max(0, b.x - (a.x + a.w), a.x - (b.x + b.w));
  const dy = Math.max(0, b.y - (a.y + a.h), a.y - (b.y + b.h));
  return Math.hypot(dx, dy);
}

function spanning(boxes) {
  const x = Math.min(...boxes.map((box) => box.x));
  const y = Math.min(...boxes.map((box) => box.y));
  const w = Math.max(...boxes.map((box) => box.x + box.w)) - x;
  const h = Math.max(...boxes.map((box) => box.y + box.h)) - y;
  return { x, y, w, h };
}

function crosses([a, b], box) {
  let [low, high] = [0, 1];
  const d = [b[0] - a[0], b[1] - a[1]];
  const sides = [
    [-d[0], a[0] - box.x],
    [d[0], box.x + box.w - a[0]],
    [-d[1], a[1] - box.y],
    [d[1], box.y + box.h - a[1]],
  ];
  for (const [p, q] of sides) {
    if (p === 0 && q < 0) return false;
    if (p < 0) low = Math.max(low, q / p);
    if (p > 0) high = Math.min(high, q / p);
  }
  return low < high;
}

test("a graph's caption is a title centred over its nodes", () => {
  const { clock, surface, runtime } = mount(structuredClone(TOWN.scene));
  const painted = (report) => ({
    report,
    glyphs: [...surface.records].filter(([id]) => id.startsWith("g:label:")),
  });
  const steps = TOWN.scene.steps.length;
  const checks = [];
  for (let n = 1; n <= steps; n += 1) checks.push(painted(settled(runtime, clock, n)));
  checks.push(painted(shown(runtime, clock, 1)));
  for (const { report, glyphs } of checks) {
    assert.equal(report.labels.length, 1);
    const [title] = report.labels;
    assert.equal(title.text, TOWN.expected.caption);
    const graph = report.objects.find((object) => object.name === "g");
    const middle = centreX(spanning(Object.values(nodes(report))));
    const off = JSON.stringify([title.box, middle]);
    assert.ok(Math.abs(centreX(title.box) - middle) <= CENTRED, off);
    assert.ok(Math.abs(title.box.y - graph.box.y) <= 1e-6, JSON.stringify([title.box, graph.box]));
    for (const [node, box] of Object.entries(nodes(report))) {
      assert.ok(title.box.y + title.box.h <= box.y, `the title reaches below the top of ${node}`);
    }
    assert.equal(title.leader, false);
    assert.equal(title.moved, 0);
    const region = report.regions.find((each) => each.name === graph.region).box;
    assert.ok(inside(title.box, region), JSON.stringify([title.box, region]));
    assert.ok(glyphs.length > 0);
    for (const [id, record] of glyphs) assert.equal(record.role, "muted", id);
  }
});

test("a title wider than its nodes sits centred over them once the scene is centred", () => {
  const { clock, runtime } = mount(structuredClone(ROAD.scene));
  const report = settled(runtime, clock, 1);
  const [title] = report.labels;
  assert.equal(title.text, ROAD.expected.caption);
  const graph = report.objects.find((object) => object.name === "g");
  const region = report.regions.find((each) => each.name === graph.region).box;
  const middle = centreX(spanning(Object.values(nodes(report))));
  const off = JSON.stringify([title.box, middle, region]);
  assert.ok(title.box.w > spanning(Object.values(nodes(report))).w, off);
  assert.ok(Math.abs(centreX(title.box) - middle) <= CENTRED, off);
  assert.ok(Math.abs(centreX(title.box) - centreX(region)) <= 0.05 * 1600, off);
  assert.ok(inside(title.box, region), off);
  assert.equal(title.leader, false);
  assert.equal(title.moved, 0);
});

test("a graph's title keeps clear of every node and edge", () => {
  const { clock, surface, runtime } = mount(structuredClone(TOWN.scene));
  const report = settled(runtime, clock, 1);
  const [{ box: title }] = report.labels;
  const boxes = Object.values(nodes(report));
  const graph = report.objects.find((object) => object.name === "g").box;
  const scale = boxes[0].w / HEAD_NODES.home.w;
  for (const [node, box] of Object.entries(nodes(report))) {
    const band = box.y - graph.y;
    const reserved = (title.h + TITLE_GAP) * scale;
    assert.ok(band >= reserved - 1e-3, `${node} starts ${band} below the top, not ${reserved}`);
    assert.ok(box.y - (title.y + title.h) > 0, `the title reaches ${node}`);
  }
  const gap = THEME.geometry.label_gap;
  const grown = { x: title.x - gap, y: title.y - gap, w: title.w + 2 * gap, h: title.h + 2 * gap };
  for (const [id, record] of surface.records) {
    if (!id.startsWith("g:edge:")) continue;
    for (const [i, point] of record.points.slice(1).entries()) {
      assert.ok(!crosses([record.points[i], point], grown), `${id} crosses the title`);
    }
  }
  const nearest = Math.min(...boxes.map((box) => separation(title, box)));
  const whole = separation(title, spanning(boxes));
  assert.ok(Math.abs(nearest - whole) <= 1e-6, `nearest node ${nearest}, the graph ${whole}`);
});

test("a crowded graph's title leaves its node names at the reported text size", () => {
  const scene = structuredClone(TOWN.scene);
  const g = scene.objects.find((object) => object.name === "g").settings;
  g.nodes.items.push({ index: null, kind: "ref", name: "pool" });
  g.edges.items.push(edge(["gym", "pool"]));
  const { clock, surface, runtime } = mount(scene);
  const report = settled(runtime, clock, 1);
  assert.ok(report.regions[0].crowding > 1, JSON.stringify(report.regions));
  assert.ok(report.smallest_text < THEME.text.body, `${report.smallest_text}`);
  const glyphs = [...surface.records]
    .filter(([id]) => id.startsWith("g:text:"))
    .map(([, record]) => record);
  assert.ok(glyphs.length > 0);
  for (const record of glyphs) {
    const size = record.scale * 1000;
    assert.ok(Math.abs(size - report.smallest_text) <= 1e-3, `${size} ${report.smallest_text}`);
  }
  const [{ box: title }] = report.labels;
  for (const [node, box] of Object.entries(nodes(report))) {
    assert.ok(box.y - (title.y + title.h) > 0, `the title reaches ${node}`);
    assert.ok(!overlapping(title, box), node);
  }
});

test("a graph without a caption keeps its layout", () => {
  const scene = structuredClone(TOWN.scene);
  delete scene.objects.find((object) => object.name === "g").settings.label;
  const { clock, runtime } = mount(scene);
  const report = settled(runtime, clock, 1);
  assert.deepEqual(report.labels, []);
  const placed = nodes(report);
  const scale = placed.home.w / HEAD_NODES.home.w;
  assert.ok(scale > 1, `${scale}`);
  const stage = THEME.boards.full.stage;
  const [cx, cy] = [stage.x + stage.w / 2, stage.y + stage.h / 2];
  for (const [node, box] of Object.entries(HEAD_NODES)) {
    const at = placed[node];
    const off = `${node} ${JSON.stringify(at)}`;
    assert.ok(Math.abs(at.x + at.w / 2 - (cx + (box.x + box.w / 2 - cx) * scale)) <= CENTRED, off);
    assert.ok(Math.abs(at.y + at.h / 2 - (cy + (box.y + box.h / 2 - cy) * scale)) <= CENTRED, off);
    assert.ok(Math.abs(at.w - box.w * scale) <= CENTRED, off);
  }
});

const ref = (name) => ({ index: null, kind: "ref", name });
const WEIGHTED = {
  nodes: { kind: "list", items: ["a", "b", "c"].map(ref) },
  edges: {
    kind: "list",
    items: [
      ["a", "b", 5],
      ["b", "c", 2],
    ].map(([a, b, value]) => ({
      kind: "tuple",
      items: [ref(a), ref(b), { kind: "number", value }],
    })),
  },
};
const HEAD_LAYOUTS = {
  town: {
    centres: {
      home: [800, 224.728],
      shop: [800, 397.095],
      park: [874.198, 569.461],
      school: [725.802, 569.461],
      gym: [725.802, 741.827],
    },
    edges: [
      [
        [800, 278.952],
        [800, 342.871],
      ],
      [
        [821.44, 446.9],
        [852.759, 519.656],
      ],
      [
        [778.56, 446.9],
        [747.241, 519.656],
      ],
      [
        [725.802, 623.685],
        [725.802, 687.603],
      ],
    ],
  },
  visit: {
    centres: {
      home: [800, 167.058],
      shop: [800, 355.686],
      park: [881.199, 544.314],
      school: [718.801, 544.314],
      gym: [718.801, 732.942],
    },
    edges: [
      [
        [800, 226.397],
        [800, 296.346],
      ],
      [
        [823.462, 410.19],
        [857.736, 489.81],
      ],
      [
        [776.538, 410.19],
        [742.264, 489.81],
      ],
      [
        [718.801, 603.654],
        [718.801, 673.603],
      ],
    ],
  },
};

function drawnAlone(settings) {
  const object = { name: "g", kind: "graph", settings };
  const kit = { theme: THEME, glyphs: createGlyphCache(TYPESET), libs: { dagre: DAGRE } };
  const { w, h } = BLOCKS.graph.measure(object, kit);
  const ctx = {
    ...kit,
    box: { x: 0, y: 0, w, h },
    values: { "g.visited": 0 },
    traces: { "g.visited": [[]] },
  };
  const drawn = BLOCKS.graph.draw(object, ctx);
  assert.ok(!Object.hasOwn(drawn, "error"), JSON.stringify(drawn));
  return { w, h, drawn, records: new Map(drawn.records.map(({ id, record }) => [id, record])) };
}

function halfway(points) {
  const legs = points
    .slice(1)
    .map((point, i) => Math.hypot(...point.map((v, k) => v - points[i][k])));
  let left = legs.reduce((sum, leg) => sum + leg, 0) / 2;
  for (const [i, leg] of legs.entries()) {
    if (left <= leg) return points[i].map((v, k) => v + ((points[i + 1][k] - v) * left) / leg);
    left -= leg;
  }
  return points.at(-1);
}

function reach([px, py], box) {
  const dx = Math.max(box.x - px, 0, px - (box.x + box.w));
  const dy = Math.max(box.y - py, 0, py - (box.y + box.h));
  return Math.hypot(dx, dy);
}

test("an edge weight is written at its edge and clears every node", () => {
  const { drawn, records } = drawnAlone(WEIGHTED);
  const { numerals } = drawn.positions.marks.g;
  assert.equal(numerals.length, 2 + WEIGHTED.nodes.items.length);
  const boxes = numerals.slice(0, 2);
  const rings = drawn.parts.map(({ box }) => ({
    centre: [box.x + box.w / 2, box.y + box.h / 2],
    r: box.w / 2,
  }));
  boxes.forEach((box, n) => {
    const middle = halfway(records.get(`g:edge:${n}`).points);
    const off = reach(middle, box);
    assert.ok(off <= THEME.spacing[2], `weight ${n} sits ${off} from its edge's middle`);
    for (const { centre, r } of rings) {
      const clear = reach(centre, box) - r;
      assert.ok(clear >= THEME.geometry.label_gap, `weight ${n} is ${clear} from a node`);
    }
  });
});

test("a graph without weights lays out as before", () => {
  for (const [name, fixture] of [
    ["town", TOWN],
    ["visit", VISIT],
  ]) {
    const { clock, surface, runtime } = mount(structuredClone(fixture.scene));
    const report = shown(runtime, clock, 1);
    const head = HEAD_LAYOUTS[name];
    for (const [node, [x, y]] of Object.entries(head.centres)) {
      const [px, py] = report.positions.points[`g.${node}`];
      assert.ok(Math.hypot(px - x, py - y) <= 1e-3, `${name} ${node} at ${px}, ${py}`);
    }
    head.edges.forEach((points, n) => {
      const drawnPoints = surface.records.get(`g:edge:${n}`).points;
      assert.equal(drawnPoints.length, points.length, `${name} edge ${n}`);
      drawnPoints.forEach(([px, py], i) => {
        const [x, y] = points[i];
        assert.ok(Math.hypot(px - x, py - y) <= 1e-3, `${name} edge ${n} point ${i}`);
      });
    });
    assert.ok(![...surface.records.keys()].some((id) => id.startsWith("g:weight:")));
  }
});

test("a weight's glyphs are named by their graph and its box is reported as a mark", () => {
  const { drawn, records } = drawnAlone(WEIGHTED);
  const weights = [...records].filter(([id]) => id.startsWith("g:weight:"));
  const counts = ["5", "2"].map((label) => TYPESET({ label }).glyphs.length);
  assert.deepEqual(
    weights.map(([id]) => id),
    Array.from({ length: counts[0] + counts[1] }, (_, n) => `g:weight:${n}`),
  );
  const boxes = drawn.positions.marks.g.numerals;
  assert.deepEqual(drawn.positions.marks.g.lines, []);
  let at = 0;
  counts.forEach((count, n) => {
    for (const [, record] of weights.slice(at, at + count)) {
      assert.equal(record.kind, "glyph");
      for (const point of inked(record)) assert.ok(reach(point, boxes[n]) <= 1e-6, `weight ${n}`);
    }
    at += count;
  });
  const scene = structuredClone(TOWN.scene);
  Object.assign(scene.objects.find((object) => object.name === "g").settings, WEIGHTED);
  const { clock, surface, runtime } = mount(scene);
  const report = settled(runtime, clock, 1);
  assert.ok(surface.records.has("g:weight:0"));
  assert.ok(!Object.hasOwn(report.positions, "marks"));
  const [{ box: title }] = report.labels;
  const placed = [...surface.records]
    .filter(([id]) => id.startsWith("g:weight:"))
    .flatMap(([, record]) => inked(record));
  for (const point of placed) assert.ok(reach(point, title) > 0, "the title covers a weight");
});

function joined(names, pairs, weights = []) {
  return {
    nodes: { kind: "list", items: names.map(ref) },
    edges: {
      kind: "list",
      items: pairs.map(([a, b], n) => {
        const weight = n < weights.length ? [{ kind: "number", value: weights[n] }] : [];
        return { kind: "tuple", items: [ref(a), ref(b), ...weight] };
      }),
    },
  };
}

function everyPair(names) {
  return names.flatMap((a, i) => names.slice(i + 1).map((b) => [a, b]));
}

function centresOf(drawn, names) {
  return names.map((name) => drawn.positions.points[`g.${name}`]);
}

test("a graph whose every node joins every other is drawn on a ring", () => {
  for (const n of [3, 4, 5]) {
    const names = ["a", "b", "c", "d", "e"].slice(0, n);
    const pairs = everyPair(names);
    const { w, h, drawn, records } = drawnAlone(joined(names, pairs));
    const centres = centresOf(drawn, names);
    const [cx, cy] = [0, 1].map((k) => centres.reduce((sum, at) => sum + at[k], 0) / n);
    const radii = centres.map(([x, y]) => Math.hypot(x - cx, y - cy));
    for (const r of radii) assert.ok(Math.abs(r - radii[0]) <= 1e-6, `K${n} radii ${radii}`);
    const ys = centres.map(([, y]) => y);
    assert.ok(ys.slice(1).every((y) => y > ys[0] + 1e-6), `K${n} first node is not on top`);
    const turn = centres.map(
      ([x, y]) =>
        (Math.atan2(y - cy, x - cx) - Math.atan2(ys[0] - cy, centres[0][0] - cx) + 4 * Math.PI) %
        (2 * Math.PI),
    );
    turn.slice(1).forEach((angle, i) => assert.ok(angle > turn[i], `K${n} turns ${turn}`));
    const r = drawn.parts[0].box.w / 2;
    pairs.forEach(([a, b], k) => {
      const { points } = records.get(`g:edge:${k}`);
      assert.equal(points.length, 2, `K${n} edge ${a}-${b} bends`);
      names.forEach((name, i) => {
        if (name === a || name === b) return;
        const clear = apart(centres[i], ...points) - r;
        assert.ok(clear >= THEME.spacing[0] - 1e-9, `K${n} ${a}-${b} is ${clear} from ${name}`);
      });
    });
    if (n === 5) {
      const layered = n * 2 * r + (n - 1) * THEME.spacing[4];
      assert.ok(Math.max(w, h) <= layered / 1.5, `K5 is ${w} by ${h} against ${layered}`);
    }
  }
});

const LAYERED = {
  cut: { s: [70, 30], a: [100, 154], b: [30, 278], t: [60, 402] },
  weighted: { a: [32, 30], b: [72, 169.984], c: [32, 310.496] },
};

test("a tree, a weighted graph and a looped graph that is not complete keep their layered layout", () => {
  for (const [name, fixture] of [
    ["town", TOWN],
    ["visit", VISIT],
  ]) {
    const { clock, runtime } = mount(structuredClone(fixture.scene));
    const report = shown(runtime, clock, 1);
    for (const [node, [x, y]] of Object.entries(HEAD_LAYOUTS[name].centres)) {
      const [px, py] = report.positions.points[`g.${node}`];
      assert.ok(Math.hypot(px - x, py - y) <= 1e-3, `${name} ${node} at ${px}, ${py}`);
    }
  }
  const cut = joined(
    ["s", "a", "b", "t"],
    [
      ["s", "a"],
      ["s", "b"],
      ["a", "b"],
      ["a", "t"],
      ["b", "t"],
    ],
  );
  const three = ["a", "b", "c"];
  for (const [name, settings] of [
    ["cut", cut],
    ["weighted", joined(three, everyPair(three), [1, 2, 3])],
  ]) {
    const { drawn } = drawnAlone(settings);
    for (const [node, [x, y]] of Object.entries(LAYERED[name])) {
      const [px, py] = drawn.positions.points[`g.${node}`];
      assert.ok(Math.hypot(px - x, py - y) <= 1e-3, `${name} ${node} at ${px}, ${py}`);
    }
  }
});

function dialsOf(name, kind) {
  const dial = (prop, value, low, high) => ({
    by: null,
    high,
    live: false,
    low,
    name: `${name}.${prop}`,
    owner: name,
    value,
  });
  const dials = [
    dial("drawn", 0.0, 0.0, 1.0),
    dial("opacity", 1.0, 0.0, 1.0),
    dial("highlight", 0.0, 0.0, 1.0),
  ];
  if (kind !== "graph") return dials;
  return [...dials, dial("visited", [], null, null), dial("zoom", 0.0, 0.0, 1.0)];
}

test("two complete graphs and a math line fit one stage with readable text", () => {
  const scene = structuredClone(TOWN.scene);
  const [g] = scene.objects;
  const [draw] = scene.steps[0].stages[0];
  const people = ["Anna", "Ben", "Cara", "Dan", "Eli"];
  const three = people.slice(0, 3);
  const atoms = ["3", "+", "10", "=", "13"].map((text, n) => ({
    kind: "atom",
    role: n % 2 === 0 ? "number" : "op",
    text,
  }));
  const tree = { kind: "row", items: atoms };
  scene.objects = [
    ["graph", "g", joined(three, everyPair(three))],
    ["graph", "g5", { ...joined(people, everyPair(people)), below: ref("g") }],
    ["math", "pairs", { below: ref("g5"), value: { kind: "tex", tree } }],
  ].map(([kind, name, settings], n) => ({
    ...g,
    kind,
    line: n + 1,
    name,
    props: dialsOf(name, kind).map((dial) => dial.name),
    settings,
  }));
  scene.dials = scene.objects.flatMap(({ name, kind }) => dialsOf(name, kind));
  scene.steps = scene.objects.map(({ name, kind }, n) => {
    const moves = [{ dial: `${name}.drawn`, to: 1.0 }];
    const verb = kind === "math" ? "write" : "draw";
    return { n: n + 1, stages: [[{ ...draw, line: n + 4, moves, targets: [name], verb }]] };
  });
  const resting = Object.fromEntries(scene.dials.map((dial) => [dial.name, dial.value]));
  scene.snapshots = [0, 1, 2, 3].map((done) => {
    const drawn = scene.objects.slice(0, done).map(({ name }) => [`${name}.drawn`, 1.0]);
    return { ...resting, ...Object.fromEntries(drawn) };
  });
  const { clock, runtime, loaded } = mount(scene);
  assert.equal(loaded.failed, null, loaded.failed);
  const report = settled(runtime, clock, 3);
  assert.equal(report.failed, null, report.failed);
  assert.ok(report.smallest_text >= THEME.stage.min_text, `${report.smallest_text}`);
});

test("a container's caption still starts one spacing step below it", () => {
  const { clock, runtime } = mount(structuredClone(REVEAL.scene));
  const report = shown(runtime, clock, 1);
  const label = report.labels.find((each) => each.owner === "j");
  const owner = report.objects.find((object) => object.name === "j").box;
  assert.equal(label.moved, 0);
  assert.ok(Math.abs(label.box.y - (owner.y + owner.h) - THEME.spacing[0]) <= 1e-6);
  assert.ok(Math.abs(centreX(label.box) - centreX(owner)) <= 1e-3);
});

test("a queue shows its items in order with no overlap, and enqueue and dequeue move between moments", () => {
  const { clock, runtime } = mount();
  for (let n = 0; n <= STEPS; n += 1) {
    const report = shown(runtime, clock, n);
    const order = items(report);
    assert.deepEqual(
      order.map((object) => object.name),
      report.dials["s_q.items"].map((item) => `s_q.${item}`),
      `show(${n})`,
    );
    for (const [i, a] of order.entries()) {
      for (const b of order.slice(i + 1)) assert.ok(!overlapping(a.box, b.box), `show(${n})`);
    }
  }
  const step = BFS.expected.enqueued;
  const [[enqueue]] = BFS.scene.steps[step - 1].stages;
  assert.equal(enqueue.verb, "enqueue");
  shown(runtime, clock, step - 1);
  assert.equal(runtime.play(step).outcome, "fired");
  clock.advance(FRAME);
  const start = runtime.probe();
  clock.advance((enqueue.duration_s * 1000) / 2 - FRAME);
  const middle = runtime.probe();
  assert.equal(middle.settled, false);
  clock.advance(enqueue.duration_s * 1000);
  const end = runtime.probe();
  assert.equal(end.settled, true);
  const at = (report, item) =>
    report.objects.find((object) => object.name === `s_q.${item}`).box.x;
  for (const item of BFS.expected.entering) {
    assert.ok(at(start, item) > at(middle, item), item);
    assert.ok(at(middle, item) > at(end, item), item);
  }
});

test("a queue draws its items one size, names on one baseline, centred and clear of the box", () => {
  const { clock, surface, runtime } = mount();
  const stroke = Math.max(...Object.values(THEME.widths)) / 2;
  const sizes = new Set();
  const drops = [];
  const gaps = { above: Infinity, below: Infinity };
  for (let n = 1; n <= STEPS; n += 1) {
    const report = shown(runtime, clock, n);
    const glyphs = [...surface.records]
      .filter(([id]) => id.startsWith("s_q:text:"))
      .map(([, record]) => record);
    let at = 0;
    for (const { name, box } of items(report)) {
      sizes.add(`${box.w} ${box.h}`);
      const typeset = TYPESET({ label: name.slice("s_q.".length) });
      const records = glyphs.slice(at, at + typeset.glyphs.length);
      at += typeset.glyphs.length;
      const [cx, cy] = [box.x + box.w / 2, box.y + box.h / 2];
      const points = records.flatMap(inked);
      const [xs, ys] = [0, 1].map((axis) => points.map((point) => point[axis]));
      const size = records[0].scale * 1000;
      const across = (Math.min(...xs) + Math.max(...xs)) / 2 - cx;
      assert.ok(Math.abs(across) <= 0.02 * size, `${name} sits ${across} off across`);
      const room = (THEME.spacing[1] * size) / THEME.text.body;
      const sides = [
        Math.min(...xs) - box.x,
        box.x + box.w - Math.max(...xs),
        Math.min(...ys) - box.y,
        box.y + box.h - Math.max(...ys),
      ].map((gap) => gap - stroke);
      assert.ok(Math.min(...sides) >= room - 0.01, `${name} crowds its box: ${sides.join(" ")}`);
      records.forEach((record, k) => drops.push(record.y - record.scale * typeset.glyphs[k].y - cy));
      gaps.above = Math.min(gaps.above, Math.min(...ys) - box.y);
      gaps.below = Math.min(gaps.below, box.y + box.h - Math.max(...ys));
    }
    assert.equal(at, glyphs.length, `show(${n})`);
  }
  assert.equal(sizes.size, 1, [...sizes].join(", "));
  assert.ok(Math.max(...drops) - Math.min(...drops) <= 0.01, drops.join(" "));
  assert.ok(gaps.above > 0 && Math.abs(gaps.above - gaps.below) <= 0.5, JSON.stringify(gaps));
});

test("reports carry node centres and the queue order", () => {
  const { clock, runtime, loaded } = mount();
  const reports = [loaded];
  for (let n = 1; n <= STEPS; n += 1) {
    reports.push(settled(runtime, clock, n));
    reports.push(shown(runtime, clock, n));
  }
  for (const report of reports) {
    assert.ok(report.settled);
    const home = report.positions.points["g.home"];
    assert.ok(Array.isArray(home) && home.length === 2 && home.every(Number.isFinite));
    for (const node of NODES) assert.ok(Object.hasOwn(report.positions.points, `g.${node}`));
    const names = report.objects.map((object) => object.name);
    for (const item of report.dials["s_q.items"]) assert.ok(names.includes(`s_q.${item}`), item);
    assert.equal(items(report).length, report.dials["s_q.items"].length);
  }
});

test("an array cell's text is not scaled twice", () => {
  const { clock, surface, runtime } = mount(structuredClone(ARRAY.scene));
  const report = shown(runtime, clock, 1);
  const kit = { theme: THEME, glyphs: createGlyphCache(TYPESET) };
  const xs = ARRAY.scene.objects.find((object) => object.name === "xs");
  const { box } = report.objects.find((object) => object.name === "xs");
  const zoom = box.w / BLOCKS.array.measure(xs, kit).w;
  assert.ok(zoom > 1.5, `${zoom}`);
  const glyphs = [...surface.records]
    .filter(([id, record]) => id.startsWith("xs:text") && record.kind === "glyph")
    .map(([, record]) => record.scale);
  assert.ok(glyphs.length > 0);
  for (const scale of glyphs) {
    assert.ok(Math.abs(scale - (THEME.text.body * zoom) / 1000) < 1e-5, `${scale} ${zoom}`);
  }
});

test("each node name and queue item reaches the labels as text, around its own ink", () => {
  const libs = { dagre: DAGRE, d3: D3 };
  for (const [scene, name, count] of [
    [TOWN.scene, "g", 5],
    [BFS.scene, "s_q", 2],
  ]) {
    const read = shownTexts({ scene, name, theme: THEME, libs });
    assert.equal(read.boxes.length, count, name);
    assert.ok(read.glyphs > 0, name);
    assert.equal(read.stray, 0, name);
    for (const off of read.off) assert.ok(off <= 1e-6, `${name}: ${off}`);
  }
});
