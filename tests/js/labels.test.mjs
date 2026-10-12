import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";

import { easer } from "../../client/motion/ease.mjs";
import { createLabelSolver, PREFERRED_SIDE } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import {
  fixedMeasure,
  fixedTypeset,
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
const SCENES = new URL("./fixtures/scenes/", import.meta.url);
const D3 = classic("d3.min.js", "d3");
const FRAME = 1000 / 30;
const SETTLE = 8000;
const GAP = THEME.spacing[0];

function mount({ theme = THEME, measure = fixedMeasure() } = {}) {
  const clock = manualClock(FRAME);
  const labels = createLabelSolver({ d3: D3, theme });
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme,
    blocks: standInBlocks(measure),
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
  const solver = createLabelSolver({ d3: D3, theme: THEME });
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
      },
    ],
    [{ name: "p", box: anchor }],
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

test("only a label moved past the leader distance gets a leader and is listed", () => {
  const near = structuredClone(THEME);
  near.geometry.leader_distance = 1;
  const { runtime } = mount({ theme: near });
  load(runtime);
  const report = runtime.show(2).report;
  const moved = report.labels.filter((label) => label.moved > 1);
  assert.ok(moved.length > 0);
  for (const label of moved) assert.equal(label.leader, true);
  assert.deepEqual(report.moved_labels, moved.map((label) => label.owner));
  for (const label of report.labels.filter((each) => each.moved <= 1)) {
    assert.equal(label.leader, false);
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

test("no two labels overlap at any step end of any fixture scene", () => {
  const names = readdirSync(SCENES).filter((name) => name.endsWith(".json"));
  assert.ok(names.includes("labels.json"));
  for (const name of names) {
    const { scene } = JSON.parse(readFileSync(new URL(name, SCENES), "utf8"));
    const { runtime } = mount();
    load(runtime, scene, name);
    for (let n = 0; n <= scene.steps.length; n += 1) {
      const { labels } = runtime.show(n).report;
      if (name === "labels.json") assert.equal(labels.length, 4);
      labels.forEach((label, i) => {
        for (const other of labels.slice(i + 1)) {
          assert.ok(!overlaps(label.box, other.box), `${name} step ${n}: ${label.owner}`);
        }
      });
    }
  }
});

function growing(object, values) {
  if (object.kind !== "axes") return { w: 240, h: 120, texts: [30] };
  return { w: 300 + 300 * values[`${object.name}.drawn`], h: 300, texts: [24] };
}

test("labels are solved once per endpoint and interpolated between", () => {
  const first = mount({ measure: growing });
  const second = mount({ measure: growing });
  load(first.runtime);
  load(second.runtime);
  assert.deepEqual(first.runtime.show(1).report.labels, second.runtime.show(1).report.labels);

  const { clock, labels, runtime } = mount({ measure: growing });
  const before = load(runtime).report;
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
  const owners = LABELS.expected.owners;
  assert.ok(owners.some((owner) => offset(before, owner).x !== offset(after, owner).x));
  for (const owner of owners) {
    const start = offset(before, owner);
    const end = offset(after, owner);
    const now = offset(middle, owner);
    along(now.x, start.x, end.x, t);
    along(now.y, start.y, end.y, t);
  }
});
