import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";

import { BLOCKS, drawLabels } from "../../client/motion/blocks.mjs";
import { SCALE_MAX } from "../../client/motion/camera.mjs";
import { easer } from "../../client/motion/ease.mjs";
import { createGlyphCache } from "../../client/motion/glyphs.mjs";
import {
  createLabelSolver,
  labelInputs,
  mixLabels,
  PREFERRED_SIDE,
  readings,
  rendered,
} from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import {
  drawnScene,
  fixedMeasure,
  fixedTypeset,
  inkedBox,
  manualClock,
  recordingSurface,
  standInBlocks,
} from "./doubles.mjs";
import { classic } from "./vendor.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const LABELS = read("./fixtures/scenes/labels.json");
const REVEAL = read("./fixtures/scenes/reveal.json");
const SCENES = new URL("./fixtures/scenes/", import.meta.url);
const FRAME = 1000 / 30;
const SETTLE = 8000;
const GAP = THEME.spacing[0];
const CLEAR = THEME.geometry.label_gap;
const STAGE = { x: 64, y: 64, w: 1472, h: 772 };
const LIBS = { d3: classic("d3.min.js", "d3"), dagre: classic("dagre.min.js", "dagre") };

// The stand-ins cover the first slice; a kind grown since stands in as a measured block that
// draws nothing, attached as its own block is, so every fixture scene still loads.
function standIns(measure) {
  const known = standInBlocks(measure);
  const grown = Object.entries(BLOCKS)
    .filter(([kind]) => !Object.hasOwn(known, kind))
    .map(([kind, block]) => [kind, { ...known.math, attach: block.attach }]);
  return { ...known, ...Object.fromEntries(grown) };
}

function mount({ theme = THEME, measure = fixedMeasure() } = {}) {
  const clock = manualClock(FRAME);
  const labels = createLabelSolver({ theme });
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme,
    blocks: standIns(measure),
    labels,
  });
  return { clock, labels, runtime, surface };
}

function load(runtime, scene = LABELS.scene, scene_id = "labels") {
  const result = runtime.load({ scene_id, version: 1, data: scene });
  assert.equal(result.outcome, "fired", JSON.stringify(result));
  return result;
}

function boxes(report) {
  return Object.fromEntries(report.objects.map((object) => [object.name, object.box]));
}

function overlaps(a, b) {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

function offset(report, owner) {
  const label = report.labels.find((each) => each.owner === owner);
  const subject = boxes(report)[owner];
  return {
    x: label.box.x - (subject.x + subject.w / 2),
    y: label.box.y - (subject.y + subject.h / 2),
  };
}

function along(actual, start, end, [low, high]) {
  const [a, b] = [start + (end - start) * low, start + (end - start) * high].sort((x, y) => x - y);
  assert.ok(actual >= a - 1e-3 && actual <= b + 1e-3, `${actual} is outside ${a}..${b}`);
}

test("a label starts on its preferred side and moves only when it collides", () => {
  const anchor = { x: 400, y: 300, w: 40, h: 40 };
  const solver = createLabelSolver({ theme: THEME });
  const [lone] = solver.solve(
    [
      {
        owner: "p",
        text: "p",
        size: 30,
        w: 18,
        h: 30,
        anchor,
        side: PREFERRED_SIDE.point,
        through: ["f", "ax"],
        bound: STAGE,
      },
    ],
    [{ name: "p", box: anchor }],
    [],
  );
  assert.equal(lone.side, "right");
  assert.equal(lone.box.x, anchor.x + anchor.w + GAP);
  assert.equal(lone.box.y + lone.box.h / 2, anchor.y + anchor.h / 2);
  assert.equal(lone.moved, 0);
  assert.equal(lone.leader, false);

  const { runtime } = mount();
  load(runtime);
  const report = runtime.show(2).report;
  const placed = boxes(report);
  assert.deepEqual(report.labels.map((label) => label.owner), LABELS.expected.owners);
  const tangent = report.labels.find((label) => label.owner === "t");
  assert.equal(tangent.side, PREFERRED_SIDE.tangent);
  assert.equal(tangent.moved, 0);
  const crowded = report.labels.filter((label) => label.owner !== "t");
  assert.ok(crowded.some((label) => label.moved > 0), JSON.stringify(crowded));
  for (const label of crowded) {
    for (const other of report.labels.filter((each) => each !== label)) {
      assert.ok(!overlaps(label.box, other.box), `${label.owner} and ${other.owner}`);
    }
    for (const owner of LABELS.expected.owners) {
      assert.ok(!overlaps(label.box, placed[owner]), `${label.owner} over ${owner}`);
    }
  }
});

test("a label gets a leader only when moved or set past the leader distance, and is listed", () => {
  const near = structuredClone(THEME);
  near.geometry.leader_distance = GAP;
  const { runtime } = mount({ theme: near });
  load(runtime);
  const report = runtime.show(2).report;
  const still = report.labels.filter((label) => label.moved === 0);
  // A label moved along its subject's edge and still touching it reads as attached.
  const subjects = boxes(report);
  const moved = report.labels.filter((label) => label.moved > GAP);
  const off = moved.filter((label) => apart(label.box, subjects[label.owner]) > GAP);
  const touching = moved.filter((label) => !off.includes(label));
  assert.ok(still.length > 0);
  assert.ok(off.length > 0);
  for (const label of [...still, ...touching]) {
    assert.equal(label.leader, false, label.owner);
    assert.ok(!report.moved_labels.includes(label.owner), label.owner);
  }
  for (const label of off) {
    assert.equal(label.leader, true, label.owner);
    assert.ok(report.moved_labels.includes(label.owner), label.owner);
  }
  for (const owner of report.moved_labels) {
    assert.equal(report.labels.find((label) => label.owner === owner).leader, true, owner);
  }

  const far = structuredClone(THEME);
  far.geometry.leader_distance = 1000;
  const distant = mount({ theme: far });
  load(distant.runtime);
  const calm = distant.runtime.show(2).report;
  assert.deepEqual(calm.moved_labels, []);
  assert.ok(calm.labels.every((label) => !label.leader));
});

function within([x, y], box) {
  const [left, top] = [box.x - 1e-3, box.y - 1e-3];
  return x >= left && x <= left + box.w + 2e-3 && y >= top && y <= top + box.h + 2e-3;
}

test("a label moved past the leader distance draws a thin muted leader from its subject to its box", () => {
  const near = structuredClone(THEME);
  near.geometry.leader_distance = 1;
  const { clock, runtime, surface } = mount({ theme: near });
  load(runtime);
  const report = runtime.show(2).report;
  clock.advance(FRAME);
  const placed = boxes(report);
  const led = report.labels.filter((label) => label.leader);
  const leaders = [...surface.records].filter(([id]) => id.endsWith(":leader"));
  assert.ok(led.length > 0);
  assert.equal(leaders.length, led.length);
  for (const [id, record] of leaders) {
    assert.equal(record.kind, "stroke", id);
    assert.equal(record.width, "thin", id);
    assert.equal(record.role, "muted", id);
    assert.equal(record.closed, false, id);
    assert.equal(record.points.length, 2, id);
  }
  for (const label of led) {
    const tied = leaders.filter(
      ([, { points }]) => within(points[0], placed[label.owner]) && within(points[1], label.box),
    );
    assert.equal(tied.length, 1, label.owner);
  }

  const far = structuredClone(THEME);
  far.geometry.leader_distance = 1000;
  const distant = mount({ theme: far });
  load(distant.runtime);
  distant.runtime.show(2);
  distant.clock.advance(FRAME);
  assert.ok(distant.surface.calls.some(([op]) => op === "present"));
  assert.ok([...distant.surface.records.keys()].every((id) => !id.endsWith(":leader")));
});

function apart(a, b) {
  const across = Math.max(b.x - (a.x + a.w), a.x - (b.x + b.w));
  const down = Math.max(b.y - (a.y + a.h), a.y - (b.y + b.h));
  return Math.max(across, down);
}

function inside(box, area, slack = 0) {
  return (
    box.x >= area.x - slack &&
    box.y >= area.y - slack &&
    box.x + box.w <= area.x + area.w + slack &&
    box.y + box.h <= area.y + area.h + slack
  );
}

test("every label keeps the label gap and stays in its owner's region at every step end of every fixture scene", () => {
  const names = readdirSync(SCENES).filter((name) => name.endsWith(".json"));
  assert.ok(names.includes("labels.json"));
  for (const name of names) {
    const { scene } = JSON.parse(readFileSync(new URL(name, SCENES), "utf8"));
    const { runtime } = mount();
    load(runtime, scene, name);
    for (let n = 0; n <= scene.steps.length; n += 1) {
      const report = runtime.show(n).report;
      const { labels } = report;
      if (name === "labels.json") assert.equal(labels.length, [0, 3, 4][n]);
      const regions = new Map(report.regions.map((region) => [region.name, region.box]));
      const owners = new Map(report.objects.map((object) => [object.name, object.region]));
      labels.forEach((label, i) => {
        const where = `${name} step ${n}: ${label.owner}`;
        assert.ok(inside(label.box, regions.get(owners.get(label.owner)), 2e-3), where);
        for (const other of labels.slice(i + 1)) {
          assert.ok(apart(label.box, other.box) >= CLEAR - 2e-3, `${where} and ${other.owner}`);
        }
      });
    }
  }
});

function item(owner, anchor, w, h, side, bound = STAGE) {
  return { owner, text: owner, size: 30, w, h, anchor, side, through: [], bound };
}

test("a blocked label takes the nearest free spot, not a push along its side", () => {
  const anchor = { x: 100, y: 100, w: 20, h: 20 };
  const solver = createLabelSolver({ theme: THEME });
  const [placed] = solver.solve(
    [item("p", anchor, 60, 30, "right")],
    [
      { name: "p", box: anchor },
      { name: "wall", box: { x: 120, y: 60, w: 100, h: 60 } },
    ],
    [],
  );
  assert.deepEqual(placed.box, { x: 128, y: 135, w: 60, h: 30 });
  assert.equal(placed.moved, 40);
  assert.equal(placed.leader, false);
});

test("a label keeps a gap from another block", () => {
  const anchor = { x: 100, y: 100, w: 20, h: 20 };
  const wall = { x: 188, y: 0, w: 100, h: 400 };
  const solver = createLabelSolver({ theme: THEME });
  const [placed] = solver.solve(
    [item("p", anchor, 60, 30, "right")],
    [
      { name: "p", box: anchor },
      { name: "wall", box: wall },
    ],
    [],
  );
  assert.ok(wall.x - (placed.box.x + placed.box.w) >= CLEAR, JSON.stringify(placed.box));
});

test("a label a gap off its subject keeps its spot at fractional coordinates", () => {
  const anchor = { x: 100, y: 100.1, w: 20, h: 20.3 };
  const solver = createLabelSolver({ theme: THEME });
  const [placed] = solver.solve(
    [item("p", anchor, 60, 30, "below")],
    [{ name: "p", box: anchor }],
    [],
  );
  assert.equal(placed.box.y, anchor.y + anchor.h + GAP);
  assert.equal(placed.moved, 0);
});

test("a label pushed past the leader distance from its subject gets a leader", () => {
  const anchor = { x: 100, y: 100, w: 20, h: 20 };
  const solver = createLabelSolver({ theme: THEME });
  const [placed] = solver.solve(
    [item("p", anchor, 60, 30, "right")],
    [
      { name: "p", box: anchor },
      { name: "wall", box: { x: 120, y: 40, w: 56, h: 150 } },
    ],
    [],
  );
  assert.deepEqual(placed.box, { x: 184, y: 95, w: 60, h: 30 });
  assert.equal(placed.moved, 56);
  assert.equal(placed.leader, true);
});

test("a leader never crosses a line its label does not hang on", () => {
  const anchor = { x: 400, y: 300, w: 10, h: 10 };
  const solver = createLabelSolver({ theme: THEME });
  const line = { name: "rule", points: [[470, 0], [470, 900]] };
  const [placed] = solver.solve(
    [item("p", anchor, 40, 20, "right")],
    [{ name: "block", box: { x: 330, y: 250, w: 105, h: 110 } }],
    [line],
  );
  assert.equal(placed.leader, true);
  assert.ok(placed.box.x + placed.box.w < 470, JSON.stringify(placed.box));
  const hung = createLabelSolver({ theme: THEME });
  const [across] = hung.solve(
    [{ ...item("p", anchor, 40, 20, "right"), through: ["rule"] }],
    [{ name: "block", box: { x: 330, y: 250, w: 105, h: 110 } }],
    [line],
  );
  assert.ok(across.box.x > 470, JSON.stringify(across.box));
});

test("an outside flow's label keeps its room from the container end, centred when it can be", () => {
  const room = THEME.spacing[1] + Math.max(...Object.values(THEME.widths)) / 2;
  const solver = createLabelSolver({ theme: THEME });
  const short = { x: 400, y: 300, w: 40, h: 16 };
  const long = { x: 400, y: 300, w: 400, h: 16 };
  const [into, from, wide] = solver.solve(
    [
      { ...item("in", short, 100, 30, "above"), hang: "right" },
      { ...item("out", { ...short, y: 500 }, 100, 30, "above"), hang: "left" },
      { ...item("long", { ...long, y: 700 }, 100, 30, "above"), hang: "right" },
    ],
    [],
    [],
  );
  assert.deepEqual(into.box, { x: 440 - room - 100, y: 262, w: 100, h: 30 });
  assert.deepEqual(from.box, { x: 400 + room, y: 462, w: 100, h: 30 });
  assert.deepEqual(wide.box, { x: 550, y: 662, w: 100, h: 30 });
  for (const placed of [into, from, wide]) assert.equal(placed.moved, 0);
});

const WIDE = item("a", { x: 100, y: 100, w: 20, h: 20 }, 568, 34, "right");
const SMALL = item("b", { x: 300, y: 130, w: 20, h: 20 }, 60, 30, "right");

function widePair() {
  const solver = createLabelSolver({ theme: THEME });
  return solver.solve(
    [WIDE, SMALL],
    [
      { name: "a", box: WIDE.anchor },
      { name: "b", box: SMALL.anchor },
    ],
    [],
  );
}

test("a wide label does not fling a small one", () => {
  const [a, b] = widePair();
  assert.deepEqual(a.box, { x: 128, y: 85, w: 568, h: 34 });
  assert.equal(a.moved, 8);
  assert.deepEqual(b.box, { x: 328, y: 149, w: 60, h: 30 });
  assert.equal(b.moved, 24);
});

test("labels keep the label gap between them", () => {
  const [a, b] = widePair();
  assert.ok(apart(a.box, b.box) >= CLEAR, JSON.stringify([a.box, b.box]));
});

function stackedGap(a, b) {
  assert.ok(a.x < b.x + b.w && b.x < a.x + a.w, JSON.stringify([a, b]));
  return Math.max(b.y - (a.y + a.h), a.y - (b.y + b.h));
}

test("two labels one over the other keep half the taller line apart, never less than the label gap", () => {
  const plot = { x: 400, y: 300, w: 600, h: 300 };
  const solver = createLabelSolver({ theme: THEME });
  const [wave, rejected] = solver.solve(
    [item("f", plot, 150, 30, "above"), item("f", plot, 160, 40, "above")],
    [{ name: "f", box: plot }],
    [],
  );
  assert.ok(stackedGap(wave.box, rejected.box) >= Math.max(CLEAR, 40 / 2));
  const flat = createLabelSolver({ theme: THEME });
  const [low, high] = flat.solve(
    [item("f", plot, 150, 10, "above"), item("f", plot, 160, 12, "above")],
    [{ name: "f", box: plot }],
    [],
  );
  assert.ok(stackedGap(low.box, high.box) >= CLEAR);
});

function captionOver({ host, zoom = 1, start = 21 }) {
  const line = { x: 400, y: 100, w: 600, h: 40 * zoom };
  const caption = { ...item(host, line, 300 * zoom, 30 * zoom, "below"), size: 30 * zoom };
  const top = line.y + line.h + GAP + caption.h + start + GAP + 30 * zoom;
  const curve = { x: 400, y: top, w: 600, h: 300 };
  const label = { ...item("f", curve, 320 * zoom, 30 * zoom, "above"), size: 30 * zoom };
  const solver = createLabelSolver({ theme: THEME });
  const [over, under] = solver.solve(
    [caption, { ...label, through: ["ax"] }],
    [{ name: host, box: line }],
    [],
  );
  assert.equal(over.moved, 0);
  return { over, under };
}

test("an unrelated label keeps one spacing step from a caption", () => {
  assert.equal(THEME.text.body, 30);
  for (const zoom of [1, 2]) {
    const { over, under } = captionOver({ host: "nl", zoom });
    const step = THEME.spacing[2] * zoom;
    assert.ok(stackedGap(over.box, under.box) >= step, JSON.stringify([zoom, over.box, under.box]));
  }
});

test("a related label keeps the half-line gap", () => {
  const half = Math.max(CLEAR, 30 / 2);
  const kept = captionOver({ host: "ax" });
  assert.equal(stackedGap(kept.over.box, kept.under.box), 21);
  assert.equal(kept.under.moved, 0);
  const near = captionOver({ host: "ax", start: half - 2 });
  assert.equal(stackedGap(near.over.box, near.under.box), half - 2 + GAP);
  assert.ok(half - 2 + GAP < THEME.spacing[2]);
});

test("a label moved along its subject's edge and touching it draws no leader", () => {
  const axes = { x: 200, y: 100, w: 400, h: 300 };
  const bound = { x: 64, y: 64, w: 1472, h: 376 };
  const solver = createLabelSolver({ theme: THEME });
  const [east, north] = solver.solve(
    [item("ax", axes, 200, 30, "below", bound), item("ax", axes, 210, 30, "below", bound)],
    [{ name: "ax", box: axes }],
    [],
  );
  assert.equal(east.moved, 0);
  assert.ok(north.moved > THEME.geometry.leader_distance, JSON.stringify(north));
  assert.equal(north.box.y - (axes.y + axes.h), GAP);
  assert.equal(north.leader, false);
});

test("a label past the leader distance from its subject, or moved past it a word space off, draws a leader", () => {
  const anchor = { x: 100, y: 100, w: 20, h: 20 };
  const far = createLabelSolver({ theme: THEME });
  const [pushed] = far.solve(
    [item("p", anchor, 60, 30, "right")],
    [
      { name: "p", box: anchor },
      { name: "wall", box: { x: 120, y: 40, w: 80, h: 300 } },
    ],
    [],
  );
  assert.ok(pushed.box.x - (anchor.x + anchor.w) > THEME.geometry.leader_distance);
  assert.equal(pushed.leader, true);
  const near = createLabelSolver({ theme: THEME });
  const [under] = near.solve(
    [item("p", anchor, 60, 30, "right")],
    [
      { name: "p", box: anchor },
      { name: "wall", box: { x: 120, y: 60, w: 80, h: 90 } },
    ],
    [],
  );
  assert.deepEqual(under.box, { x: 128, y: 159, w: 60, h: 30 });
  assert.equal(under.moved, 64);
  assert.equal(under.leader, true);
});

test("a label stays inside its owner's region", () => {
  const anchor = { x: 700, y: 820, w: 40, h: 16 };
  const solver = createLabelSolver({ theme: THEME });
  const [placed] = solver.solve(
    [item("p", anchor, 60, 30, "below")],
    [{ name: "p", box: anchor }],
    [],
  );
  assert.deepEqual(placed.box, { x: 690, y: 780, w: 60, h: 30 });
  assert.ok(inside(placed.box, STAGE));
  assert.equal(placed.moved, 64);
  assert.equal(placed.leader, false);
});

function sampled([a, b], count = 1000) {
  return Array.from({ length: count + 1 }, (_, n) => [
    a[0] + ((b[0] - a[0]) * n) / count,
    a[1] + ((b[1] - a[1]) * n) / count,
  ]);
}

test("a label never sits within the label gap of a drawn line", () => {
  const anchor = { x: 100, y: 100, w: 20, h: 20 };
  const line = { name: "f", points: [[120, 80], [220, 140]] };
  const solver = createLabelSolver({ theme: THEME });
  const [placed] = solver.solve(
    [item("p", anchor, 60, 30, "right")],
    [{ name: "p", box: anchor }],
    [line],
  );
  const { x, y, w, h } = placed.box;
  const grown = { x: x - CLEAR, y: y - CLEAR, w: w + 2 * CLEAR, h: h + 2 * CLEAR };
  for (let n = 1; n < line.points.length; n += 1) {
    for (const [px, py] of sampled([line.points[n - 1], line.points[n]])) {
      const within =
        px > grown.x && px < grown.x + grown.w && py > grown.y && py < grown.y + grown.h;
      assert.ok(!within, `${px},${py} is within ${JSON.stringify(placed.box)}`);
    }
  }
  assert.ok(inside(placed.box, STAGE));
  assert.ok(placed.moved > 0);
});

function nearest([x, y], box) {
  return [Math.min(Math.max(x, box.x), box.x + box.w), Math.min(Math.max(y, box.y), box.y + box.h)];
}

function leaderOf(label, subject) {
  const { x, y, w, h } = label.box;
  const start = nearest([x + w / 2, y + h / 2], subject);
  return [start, nearest(start, label.box)];
}

function pointGap([x, y], box) {
  return Math.hypot(
    Math.max(0, box.x - x, x - (box.x + box.w)),
    Math.max(0, box.y - y, y - (box.y + box.h)),
  );
}

// A point's distance to a box is convex along a segment, so a ternary search finds its least.
function clearance([a, b], box) {
  const at = (t) => pointGap([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], box);
  let [low, high] = [0, 1];
  for (let n = 0; n < 200; n += 1) {
    const [p, q] = [low + (high - low) / 3, high - (high - low) / 3];
    if (at(p) <= at(q)) high = q;
    else low = p;
  }
  return at((low + high) / 2);
}

test("a leader keeps the label gap from its owner's caption", () => {
  const line = { x: 400, y: 100, w: 600, h: 40 };
  const solver = createLabelSolver({ theme: THEME });
  const [caption, pushed] = solver.solve(
    [item("ax", line, 300, 30, "below"), item("ax", line, 200, 30, "below")],
    [{ name: "ax", box: line }],
    [],
  );
  assert.equal(caption.moved, 0);
  assert.equal(pushed.leader, true);
  const leader = leaderOf(pushed, line);
  const where = `${JSON.stringify(leader)} by ${JSON.stringify(caption.box)}`;
  assert.ok(clearance(leader, caption.box) >= CLEAR, where);
  for (const other of [caption.box, line]) {
    assert.ok(!overlaps(pushed.box, other), JSON.stringify([pushed.box, other]));
  }
});

test("a leader that grazes a caption's corner is not free", () => {
  const point = { x: 400, y: 400, w: 20, h: 20 };
  const bound = { x: 460, y: 464, w: 600, h: 300 };
  const grazing = { x: 460, y: 464, w: 60, h: 20 };
  const solver = createLabelSolver({ theme: THEME });
  const [caption, label] = solver.solve(
    [
      item("q", { x: 342, y: 431, w: 20, h: 20 }, 60, 20, "right"),
      item("p", point, 60, 20, "right", bound),
    ],
    [],
    [],
  );
  assert.deepEqual(caption.box, { x: 370, y: 431, w: 60, h: 20 });
  assert.deepEqual(leaderOf({ box: grazing }, point), [
    [420, 420],
    [460, 464],
  ]);
  assert.deepEqual([caption.box.x + caption.box.w, caption.box.y], [420 + 40 / 4, 420 + 44 / 4]);
  assert.notDeepEqual(label.box, grazing);
  assert.equal(label.leader, true);
  assert.ok(clearance(leaderOf(label, point), caption.box) >= CLEAR, JSON.stringify(label.box));
  assert.ok(inside(label.box, bound), JSON.stringify(label.box));
});

test("no earlier leader touches a later label", () => {
  const anchor = { x: 100, y: 100, w: 20, h: 20 };
  const subject = { x: 200, y: 84, w: 20, h: 20 };
  const solver = createLabelSolver({ theme: THEME });
  const [first, second] = solver.solve(
    [
      item("a", anchor, 60, 30, "right", { x: 300, y: 64, w: 400, h: 300 }),
      item("b", subject, 40, 16, "below"),
    ],
    [],
    [],
  );
  assert.equal(first.leader, true);
  const leader = leaderOf(first, anchor);
  assert.deepEqual(leader, [
    [120, 110],
    [304, 110],
  ]);
  assert.ok(clearance(leader, second.box) >= CLEAR, JSON.stringify(second.box));
  assert.ok(!overlaps(second.box, first.box));
});

// A legend sits at the foot of its figure's box, one entry a group, as "snowy 10 chilly 10 mild 80"
// does under a grid of days.
function legendUnder(figure) {
  const tall = 24;
  const top = figure.y + figure.h - tall;
  return [
    { x: figure.x, y: top, w: 115.2, h: tall },
    { x: figure.x + 131.2, y: top, w: 129.6, h: tall },
    { x: figure.x + 276.8, y: top, w: 100.8, h: tall },
  ];
}

test("a leader keeps the label gap from a legend's text", () => {
  const days = { x: 400, y: 100, w: 440, h: 520 };
  const legend = legendUnder(days);
  const obstacles = [
    { name: "days", box: days },
    ...legend.map((box) => ({ name: "days.numeral", box, keep: "text" })),
  ];
  const before = leaderOf({ box: { x: 408, y: 676, w: 216, h: 30 } }, days);
  assert.ok(Math.min(...legend.map((box) => clearance(before, box))) < CLEAR);
  const solver = createLabelSolver({ theme: THEME });
  const [caption, same] = solver.solve(
    [item("days", days, 192, 30, "below"), item("days", days, 216, 30, "below")],
    obstacles,
    [],
  );
  assert.equal(caption.moved, 0);
  assert.equal(same.leader, true);
  const leader = leaderOf(same, days);
  for (const box of legend) {
    assert.ok(clearance(leader, box) >= CLEAR, `${JSON.stringify(leader)} by ${JSON.stringify(box)}`);
  }
  for (const other of [caption.box, ...obstacles.map(({ box }) => box)]) {
    assert.ok(!overlaps(same.box, other), JSON.stringify([same.box, other]));
  }
});

test("a leader may start inside its own subject's text", () => {
  const text = { x: 400, y: 300, w: 200, h: 30 };
  const bound = { x: 300, y: 300, w: 500, h: 200 };
  const own = createLabelSolver({ theme: THEME });
  const [, pushed] = own.solve(
    [item("eq", text, 180, 30, "below", bound), item("eq", text, 160, 30, "below", bound)],
    [
      { name: "eq", box: text },
      { name: "eq.numeral", box: text, keep: "text" },
    ],
    [],
  );
  assert.deepEqual(pushed.box, { x: 316, y: 386, w: 160, h: 30 });
  assert.equal(pushed.leader, true);
  assert.equal(clearance(leaderOf(pushed, text), text), 0);

  const numeral = { x: 600, y: 300, w: 40, h: 24 };
  const point = { x: 640, y: 312, w: 0, h: 0 };
  const touching = createLabelSolver({ theme: THEME });
  const [, beside] = touching.solve(
    [item("q", point, 60, 30, "right"), item("p", point, 60, 30, "right")],
    [{ name: "ax.numeral", box: numeral, keep: "text" }],
    [],
  );
  assert.deepEqual(beside.box, { x: 648, y: 241, w: 60, h: 30 });
  assert.equal(beside.leader, true);
  assert.equal(clearance(leaderOf(beside, point), numeral), 0);
});

function meets(a, b) {
  return a.x <= b.x + b.w && b.x <= a.x + a.w && a.y <= b.y + b.h && b.y <= a.y + a.h;
}

// A leader starts on its subject, so text the subject lies in or meets from outside is where it
// may start; text drawn inside a larger subject, such as a legend in its figure's box, is not.
function startsIn(anchor, text) {
  return meets(anchor, text) && (inside(anchor, text) || !inside(text, anchor));
}

// Every solve a runtime makes, with the items and obstacles it was handed.
function recordedSolver() {
  const solver = createLabelSolver({ theme: THEME });
  const solves = [];
  const labels = {
    calls: solver.calls,
    solve(items, obstacles, lines) {
      const placed = solver.solve(items, obstacles, lines);
      solves.push({ items, obstacles, placed });
      return placed;
    },
  };
  return { labels, solves };
}

test("no leader comes within the label gap of another label or a block's text", () => {
  let led = 0;
  let read = 0;
  for (const blocks of [standIns(fixedMeasure()), BLOCKS]) {
    for (const name of readdirSync(SCENES).filter((each) => each.endsWith(".json"))) {
      const { scene } = JSON.parse(readFileSync(new URL(name, SCENES), "utf8"));
      const { labels, solves } = recordedSolver();
      const runtime = createRuntime({
        surface: recordingSurface(),
        clock: manualClock(FRAME),
        typeset: fixedTypeset(),
        theme: THEME,
        blocks,
        libs: LIBS,
        labels,
      });
      load(runtime, scene, name);
      for (let n = 0; n <= scene.steps.length; n += 1) runtime.show(n);
      for (const { items, obstacles, placed } of solves) {
        placed.forEach((label, i) => {
          if (!label.leader) return;
          const { anchor, through } = items[i];
          const others = placed.filter((each) => each !== label).map(({ box }) => box);
          const blocking = obstacles.filter((each) => !through.includes(each.name));
          if ([...others, ...blocking.map(({ box }) => box)].some((box) => overlaps(label.box, box))) {
            return;
          }
          led += 1;
          const texts = obstacles
            .filter(({ box, keep }) => keep === "text" && !startsIn(anchor, box))
            .map(({ box }) => box);
          read += texts.length;
          const leader = leaderOf(label, anchor);
          for (const box of [...others, ...texts]) {
            const where = `${name}: ${label.owner} by ${JSON.stringify(box)}`;
            assert.ok(clearance(leader, box) >= CLEAR - 2e-3, where);
          }
        });
      }
    }
  }
  assert.ok(led > 0);
  assert.ok(read > 0);
});

test("with no free spot a label is clamped into its region and keeps the overlap", () => {
  const anchor = { x: 10, y: 10, w: 10, h: 10 };
  const bound = { x: 0, y: 0, w: 100, h: 50 };
  const solver = createLabelSolver({ theme: THEME });
  const [placed] = solver.solve(
    [item("p", anchor, 60, 30, "right", bound)],
    [
      { name: "p", box: anchor },
      { name: "full", box: { x: 0, y: 0, w: 100, h: 50 } },
    ],
    [],
  );
  assert.deepEqual(placed.box, { x: 28, y: 0, w: 60, h: 30 });
});

test("hidden labels take no part at a step end", () => {
  const { runtime } = mount();
  load(runtime, REVEAL.scene, "reveal");
  const first = runtime.show(1).report;
  assert.deepEqual(
    first.labels.map((label) => label.owner),
    ["j"],
  );
  assert.equal(first.labels[0].moved, 0);
  const second = runtime.show(2).report;
  assert.deepEqual(
    second.labels.map((label) => label.owner),
    ["j", "k"],
  );
  const [j, k] = second.labels;
  assert.equal(j.moved, 0);
  assert.ok(!overlaps(j.box, boxes(second).k), JSON.stringify([j.box, boxes(second).k]));
  assert.ok(!overlaps(j.box, k.box));
  const stage = second.regions.find((region) => region.name === "stage").box;
  for (const label of second.labels) assert.ok(inside(label.box, stage), label.owner);
});

test("a hidden object is no obstacle to a label, and a shown one is", () => {
  const stage = { x: 0, y: 0, w: 400, h: 300 };
  const j = { x: 10, y: 10, w: 100, h: 40 };
  const k = { x: 10, y: 54, w: 100, h: 40 };
  const inputs = (values) =>
    labelInputs({
      scene: {
        objects: [
          {
            name: "j",
            kind: "queue",
            region: "stage",
            settings: { label: { kind: "text", text: "first" } },
          },
          { name: "k", kind: "queue", region: "stage", settings: {} },
        ],
      },
      live: {},
      values,
      computed: {},
      layout: {
        objects: [
          { name: "j", kind: "queue", region: "stage", box: j },
          { name: "k", kind: "queue", region: "stage", box: k },
        ],
        regions: [{ name: "stage", box: stage }],
      },
      positions: { curves: {}, segments: {} },
      extent: (text) => ({ w: 10 * text.length, h: 20, size: 24 }),
    });
  const names = (values) => inputs(values).obstacles.map((obstacle) => obstacle.name);
  assert.deepEqual(names({ "k.opacity": 1, "k.drawn": 1 }), ["j", "k"]);
  assert.deepEqual(names({ "k.opacity": 0, "k.drawn": 1 }), ["j"]);
  assert.deepEqual(names({ "k.opacity": 1, "k.drawn": 0 }), ["j"]);
  const shown = inputs({}).items;
  assert.deepEqual(
    shown.map((item) => [item.owner, item.text, item.anchor]),
    [["j", "first", j]],
  );
  assert.deepEqual(inputs({ "k.opacity": 0 }).items, shown);
});

test("a part's line shows with its owner and leaves the owner an obstacle", () => {
  const note = { x: 200, y: 10, w: 100, h: 40 };
  const arrow = [
    [250, 50],
    [250, 120],
  ];
  const inputs = (values) =>
    labelInputs({
      scene: { objects: [{ name: "c", kind: "callout", region: "stage", settings: {} }] },
      live: {},
      values,
      computed: {},
      layout: {
        objects: [{ name: "c", kind: "callout", region: "stage", box: note }],
        regions: [{ name: "stage", box: { x: 0, y: 0, w: 400, h: 300 } }],
      },
      positions: { curves: {}, segments: { "c.arrow": arrow } },
      extent: (text) => ({ w: 10 * text.length, h: 20, size: 24 }),
    });
  const shown = inputs({ "c.drawn": 1 });
  assert.deepEqual(shown.lines, [{ name: "c.arrow", points: arrow }]);
  assert.deepEqual(shown.obstacles.map((obstacle) => obstacle.name), ["c"]);
  assert.deepEqual(inputs({ "c.drawn": 0 }).lines, []);
  assert.deepEqual(inputs({ "c.opacity": 0 }).lines, []);
});

test("a label leaving with its owner keeps its offset until it is gone", () => {
  const leaving = {
    owner: "a",
    text: "a",
    size: 30,
    box: { x: 20, y: 10, w: 18, h: 30 },
    side: "right",
    moved: 0,
    leader: false,
    offset: { x: 10, y: 0 },
  };
  const subject = { name: "a", box: { x: 0, y: 0, w: 20, h: 20 } };
  const [label] = mixLabels([leaving], [], 0.5, [subject]);
  assert.equal(label.owner, "a");
  assert.equal(label.box.x, 20);
  assert.equal(label.box.y, 10);
});

function growing(object, values) {
  if (object.kind !== "axes") return { w: 240, h: 120, texts: [30] };
  return { w: 300 + 300 * values[`${object.name}.drawn`], h: 300, texts: [24] };
}

const SHOWN = structuredClone(LABELS.scene);
for (const dial of SHOWN.dials) {
  if (dial.name === "ax.drawn") dial.value = 0.25;
  if (["a.opacity", "b.opacity", "c.opacity"].includes(dial.name)) dial.value = 1;
}

test("labels are solved once per endpoint and interpolated between", () => {
  const first = mount({ measure: growing });
  const second = mount({ measure: growing });
  load(first.runtime, SHOWN);
  load(second.runtime, SHOWN);
  assert.deepEqual(first.runtime.show(1).report.labels, second.runtime.show(1).report.labels);

  const { clock, labels, runtime } = mount({ measure: growing });
  const before = load(runtime, SHOWN).report;
  const calls = labels.calls();
  assert.equal(runtime.play(1).outcome, "fired");
  const frames = [];
  while (frames.at(-1)?.settled !== true) {
    assert.ok(frames.length < SETTLE / FRAME, "the step never settled");
    clock.advance(FRAME);
    frames.push(runtime.probe());
  }
  const after = frames.at(-1);
  assert.equal(after.settled, true);
  assert.equal(labels.calls(), calls + 1);
  assert.deepEqual(after.labels, first.runtime.show(1).report.labels);

  const middle = frames.find((report) => report.progress >= 0.5);
  assert.equal(middle.settled, false);
  const [[draw]] = LABELS.scene.steps[0].stages;
  const curve = easer(THEME);
  const t = [middle.progress - 5e-4, middle.progress + 5e-4].map((p) =>
    curve(draw.ease, Math.min(Math.max(p, 0), 1)),
  );
  const owners = ["a", "b", "c"];
  assert.ok(owners.some((owner) => offset(before, owner).x !== offset(after, owner).x));
  for (const owner of owners) {
    const start = offset(before, owner);
    const end = offset(after, owner);
    const now = offset(middle, owner);
    along(now.x, start.x, end.x, t);
    along(now.y, start.y, end.y, t);
  }
});

const LIVE = {
  kind: "live_text",
  line: 5,
  column: 31,
  parts: [
    "x = ",
    { kind: "readout", name: "x", owner: "p" },
    ", f(x) = ",
    { kind: "readout", name: "y", owner: "p" },
  ],
};

function dialled(name) {
  const parts = ["learning rate ", { kind: "readout", name, owner: null }];
  return { kind: "live_text", line: 1, column: 1, parts };
}

test("a live label renders its owner's readouts at the endpoint", () => {
  assert.equal(rendered(LIVE, { "p.x": 1.6, "p.y": 2.56 }, {}), "x = 1.6, f(x) = 2.56");
  assert.equal(rendered(dialled("lr"), {}, { lr: 0.1 }), "learning rate 0.1");
  assert.equal(rendered({ kind: "text", text: "start", line: 1, column: 1 }, {}, {}), "start");
});

test("values print to two decimals with zeros dropped", () => {
  const printed = (value) => rendered(dialled("v"), {}, value === undefined ? {} : { v: value });
  const cases = [
    [3.14159, "3.14"],
    [2, "2"],
    [0.30000000000000004, "0.3"],
    [-0.004, "0"],
    [0.125, "0.13"],
    [NaN, "?"],
    [undefined, "?"],
  ];
  for (const [value, text] of cases) {
    assert.equal(printed(value), `learning rate ${text}`, `${value}`);
  }
});

test("a live label block is drawn and paired by its rendered text", () => {
  const kit = { theme: THEME, glyphs: createGlyphCache(fixedTypeset()) };
  const object = {
    name: "s",
    kind: "label",
    region: "stage",
    settings: { value: LIVE, on: { kind: "ref", name: "p" } },
  };
  const box = { x: 400, y: 300, w: 200, h: 30 };
  const solved = (text) => ({ owner: "p", text, size: 30, box, side: "right", moved: 0 });
  const endpoint = { computed: { "p.x": 1.6, "p.y": 2.56 }, values: {} };
  const draw = (labels) =>
    drawLabels({
      objects: [object],
      labels,
      subjects: new Map([["p", { x: 380, y: 305, w: 20, h: 20 }]]),
      values: {},
      endpoint,
      kit,
      blocks: BLOCKS,
    });
  const drawn = draw([solved("x = 1.6, f(x) = 2.56")]);
  assert.ok(drawn.records.length > 0);
  assert.ok(drawn.records.every(({ id }) => id.startsWith("s:g:")), JSON.stringify(drawn.records));
  assert.deepEqual(drawn.boxes.get("s"), box);
  const stale = draw([solved("x = 2, f(x) = 4")]);
  assert.deepEqual(stale.records, []);
});

test("a label whose text changes between endpoints is mixed as one label", () => {
  const label = (text, offset) => ({
    owner: "p",
    of: "s",
    text,
    size: 30,
    box: { x: 0, y: 0, w: 120, h: 30 },
    side: "above",
    moved: 0,
    leader: false,
    offset,
  });
  const subject = { name: "p", box: { x: 100, y: 100, w: 20, h: 20 } };
  const from = [label("x = 5", { x: 10, y: -200 })];
  const to = [label("x = 8", { x: 30, y: -100 })];
  const mixed = mixLabels(from, to, 0.5, [subject]);
  assert.equal(mixed.length, 1, JSON.stringify(mixed));
  assert.equal(mixed[0].text, "x = 8");
  assert.deepEqual(mixed[0].offset, { x: 20, y: -150 });
  assert.deepEqual(mixed[0].box, { x: 130, y: -40, w: 120, h: 30 });
});

test("a label's size glides with its offset", () => {
  const subject = { name: "a", box: { x: 0, y: 0, w: 100, h: 100 } };
  const label = (size, w, h, offset) => ({
    owner: "a",
    of: "a",
    text: "a",
    size,
    box: { x: 50 + offset.x, y: 50 + offset.y, w, h },
    side: "left",
    moved: 0,
    leader: false,
    offset,
  });
  const from = [label(60, 200, 40, { x: -100, y: 60 })];
  const to = [label(30, 100, 20, { x: -50, y: 30 })];
  const [mixed] = mixLabels(from, to, 0.5, [subject]);
  assert.equal(mixed.size, 45);
  assert.deepEqual(mixed.offset, { x: -75, y: 45 });
  assert.deepEqual(mixed.box, { x: -25, y: 95, w: 150, h: 30 });
  const [arriving] = mixLabels([], to, 0.5, [subject]);
  assert.equal(arriving.size, 30);
  assert.equal(arriving.box.w, 100);
});

test("an arriving label keeps its clearance from a subject still changing size", () => {
  const end = { x: 200, y: 100, w: 100, h: 100 };
  const drawn = { x: 400, y: 300, w: 160, h: 160 };
  const arriving = (x, y, now = drawn, last = end) => {
    const label = {
      owner: "a",
      of: "a",
      text: "a",
      size: 20,
      box: { x, y, w: 40, h: 20 },
      side: "below",
      moved: 0,
      leader: false,
      offset: { x: x - (last.x + last.w / 2), y: y - (last.y + last.h / 2) },
    };
    const [mixed] = mixLabels([], [label], 0.5, [{ name: "a", box: now }], [
      { name: "a", box: last },
    ]);
    assert.deepEqual([mixed.box.w, mixed.box.h], [40, 20]);
    return [mixed.box.x, mixed.box.y];
  };
  assert.deepEqual(arriving(230, 215), [460, 475]);
  assert.deepEqual(arriving(230, 215, end), [230, 215]);

  assert.deepEqual(arriving(230, 65), [460, 265]);
  assert.deepEqual(arriving(305, 140), [565, 370]);
  assert.deepEqual(arriving(145, 140), [345, 370]);
  assert.deepEqual(arriving(260, 215), [508, 475]);
  assert.deepEqual(arriving(230, 215, { ...drawn, w: 50, h: 50 }), [405, 365]);

  const line = { ...end, w: 0 };
  assert.deepEqual(arriving(185, 215, { ...drawn, w: 0 }, line), [385, 475]);
  assert.deepEqual(arriving(185, 215, drawn, line), [465, 475]);
  assert.deepEqual(arriving(260, 215, { ...drawn, w: 0 }), [410, 475]);
});

test("a label block's label is never drawn as its owner's own caption", () => {
  const kit = { theme: THEME, glyphs: createGlyphCache(fixedTypeset()) };
  const point = { name: "p", kind: "point", region: "stage", settings: {} };
  const object = {
    name: "s",
    kind: "label",
    region: "stage",
    settings: { value: LIVE, on: { kind: "ref", name: "p" } },
  };
  const box = { x: 400, y: 300, w: 200, h: 30 };
  const stale = { owner: "p", of: "s", text: "x = 2, f(x) = 4", size: 30, box, side: "right" };
  const drawn = drawLabels({
    objects: [point, object],
    labels: [{ ...stale, moved: 0, leader: true }],
    subjects: new Map([["p", { x: 380, y: 305, w: 20, h: 20 }]]),
    values: {},
    endpoint: { computed: { "p.x": 1.6, "p.y": 2.56 }, values: {} },
    kit,
    blocks: BLOCKS,
  });
  assert.deepEqual(drawn.records, []);
});

test("a live label is drawn reading the frame inside its endpoint's box", () => {
  const typeset = fixedTypeset();
  const kit = { theme: THEME, glyphs: createGlyphCache(typeset) };
  const object = {
    name: "s",
    kind: "label",
    region: "stage",
    settings: { value: LIVE, on: { kind: "ref", name: "p" } },
  };
  const box = { x: 400, y: 300, w: 200, h: 30 };
  const solved = { owner: "p", of: "s", text: "x = 1.6, f(x) = 2.56", size: 30, box };
  const drawn = drawLabels({
    objects: [object],
    labels: [{ ...solved, side: "right", moved: 0, leader: false }],
    subjects: new Map([["p", { x: 380, y: 305, w: 20, h: 20 }]]),
    values: {},
    computed: { "p.x": 1.25, "p.y": 1.5625 },
    endpoint: { computed: { "p.x": 1.6, "p.y": 2.56 }, values: {} },
    kit,
    blocks: BLOCKS,
  });
  const frame = typeset({ label: "x = 1.25, f(x) = 1.56" });
  assert.equal(drawn.records.length, frame.glyphs.length, JSON.stringify(drawn.records));
  assert.ok(drawn.records.every(({ id }) => id.startsWith("s:g:")));
  assert.deepEqual(drawn.boxes.get("s"), box);
});

test("a container label reads its level from the draw and its capacity from the setting", () => {
  const jar = {
    name: "jar",
    kind: "containers",
    region: "stage",
    settings: { capacity: { kind: "number", value: 60 } },
  };
  const label = {
    kind: "live_text",
    line: 1,
    column: 1,
    parts: [
      { kind: "readout", name: "level", owner: "jar" },
      " of ",
      { kind: "readout", name: "capacity", owner: "jar" },
    ],
  };
  const computed = readings([jar], { "jar.level": 24.5 });
  assert.equal(rendered(label, computed, {}), "24.5 of 60");
  assert.equal(rendered(label, { "jar.level": 24.5 }, {}), "24.5 of ?");
});

test("a caption follows its region's zoom only as far as the region's padded width", () => {
  const { scene } = read("./fixtures/scenes/road.json");
  const { runtime } = mount();
  load(runtime, scene, "road");
  const report = runtime.show(1).report;
  const [title] = report.labels.filter((label) => label.owner === "g");
  const room = STAGE.w - 2 * THEME.spacing[3];
  assert.ok(title.size > THEME.text.body, `${title.size}`);
  assert.ok(title.size < THEME.text.body * SCALE_MAX, `${title.size}`);
  assert.ok(Math.abs(title.box.w - room) <= 2e-3, JSON.stringify(title.box));
  assert.ok(title.box.x >= STAGE.x && title.box.x + title.box.w <= STAGE.x + STAGE.w);
});

// The axes under the line are measured taller than 2:1, which narrows the stack's one width and so
// the line's box.
test("a label pinned on a number line keeps clear of its numbers", () => {
  const span = (low, high) => ({ kind: "span", low, high });
  const text = (value) => ({ kind: "text", text: value });
  const ref = (name) => ({ kind: "ref", name, index: null });
  const measure = (object, ctx) => ({ ...BLOCKS.axes.measure(object, ctx), aspect: 0.2 });
  for (const [x, words] of [
    [span(0, 1), "fair coin at 0.5"],
    [span(-2, 2), "above average"],
  ]) {
    const scene = drawnScene([
      { name: "nl", kind: "number_line", settings: { x } },
      { name: "pin", kind: "label", settings: { value: text(words), on: ref("nl") } },
      { name: "ax", kind: "axes", settings: { x, y: span(0, 3), below: ref("nl") } },
    ]);
    const surface = recordingSurface();
    const clock = manualClock(FRAME);
    const runtime = createRuntime({
      surface,
      clock,
      typeset: fixedTypeset(),
      theme: THEME,
      labels: createLabelSolver({ theme: THEME }),
      blocks: { ...BLOCKS, axes: { ...BLOCKS.axes, measure } },
    });
    load(runtime, scene, "pinned");
    const report = runtime.show(1).report;
    clock.advance(FRAME);
    const numbers = new Map();
    for (const [id, record] of surface.records) {
      const [owner, part, n] = id.split(":");
      if (owner === "nl" && part === "number") numbers.set(n, [...(numbers.get(n) ?? []), record]);
    }
    assert.ok(numbers.size >= 2, `${words}: ${numbers.size}`);
    const pinned = report.labels.find((label) => label.text === words);
    for (const [n, records] of numbers) {
      const number = inkedBox(records);
      const where = `"${words}" on number ${n}: ${JSON.stringify(number)}`;
      assert.ok(!overlaps(pinned.box, number), where);
    }
  }
});
