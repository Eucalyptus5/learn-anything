import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { DATA } from "../../client/motion/data.mjs";
import { createLabelSolver } from "../../client/motion/labels.mjs";
import { createRuntime } from "../../client/motion/runtime.mjs";
import { fixedTypeset, manualClock, recordingSurface, shownTexts } from "./doubles.mjs";

function read(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
}

const THEME = read("../../tutor/motion/theme.json");
const FIXTURE = read("./fixtures/scenes/atom.json");
const FRAME = 50;
const SETTLE = 10000;
const TOLERANCE = THEME.geometry.restore_tolerance;
const STEPS = FIXTURE.scene.steps.length;
const { particles: PARTICLES, labels: LABELS } = FIXTURE.expected;
const EM = 1000;
const ADVANCE = 0.6;
const BOX = { x: 100, y: 50, w: 600, h: 650 };

function mount(scene, frame = FRAME) {
  const clock = manualClock(frame);
  const surface = recordingSurface();
  const runtime = createRuntime({
    surface,
    clock,
    typeset: fixedTypeset(),
    theme: THEME,
    labels: createLabelSolver({ theme: THEME }),
    libs: {},
  });
  const loaded = runtime.load({ scene_id: "atom", version: 1, data: scene });
  assert.equal(loaded.outcome, "fired", JSON.stringify(loaded).slice(0, 400));
  return { clock, runtime, surface };
}

function settled({ clock, runtime }, fired) {
  assert.equal(fired.outcome, "fired", JSON.stringify(fired).slice(0, 400));
  let report = runtime.probe();
  for (let frames = 0; !report.settled; frames += 1) {
    assert.ok(frames < SETTLE / FRAME, "the motion never settled");
    clock.advance(FRAME);
    report = runtime.probe();
  }
  return report;
}

function playedTo(n, scene = FIXTURE.scene) {
  const mounted = mount(scene);
  let report = null;
  for (let step = 1; step <= n; step += 1) report = settled(mounted, mounted.runtime.play(step));
  return { ...report, surface: mounted.surface };
}

function shownAt(n, scene = FIXTURE.scene) {
  const { clock, runtime, surface } = mount(scene);
  const shown = runtime.show(n);
  assert.equal(shown.outcome, "fired", JSON.stringify(shown).slice(0, 400));
  clock.advance(FRAME);
  return { ...shown.report, surface };
}

function within(actual, expected, path) {
  if (typeof expected === "number") {
    assert.equal(typeof actual, "number", path);
    assert.ok(Math.abs(actual - expected) <= TOLERANCE, `${path}: ${actual} is not ${expected}`);
    return;
  }
  if (expected === null || typeof expected !== "object") {
    assert.equal(actual, expected, path);
    return;
  }
  assert.equal(Array.isArray(actual), Array.isArray(expected), path);
  assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort(), path);
  for (const key of Object.keys(expected)) within(actual[key], expected[key], `${path}.${key}`);
}

const NUMBER = (value) => ({ kind: "number", value });

function settings({ protons, neutrons, shells, symbol = null }) {
  return {
    protons: NUMBER(protons),
    neutrons: NUMBER(neutrons),
    shells: { kind: "list", items: shells.map(NUMBER) },
    ...(symbol === null ? {} : { value: { kind: "text", text: symbol } }),
  };
}

function drawn(given, values = {}, box = BOX) {
  const object = { name: "a", kind: "atom", region: "stage", settings: given };
  const ctx = { theme: THEME, zoom: 1, values, env: {}, box, glyphs: { get: fixedTypeset() } };
  const result = DATA.atom.draw(object, ctx);
  assert.ok(!Object.hasOwn(result, "error"), JSON.stringify(result));
  return { ...result, records: new Map(result.records.map(({ id, record }) => [id, record])) };
}

function centreOf(points) {
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const middle = (values) => (Math.min(...values) + Math.max(...values)) / 2;
  const r = (Math.max(...xs) - Math.min(...xs)) / 2;
  return { at: [middle(xs), middle(ys)], r };
}

function discs(records, part) {
  return [...records]
    .filter(([id, record]) => id.startsWith(`a:${part}:`) && record.kind === "fill")
    .map(([id, record]) => ({ id, role: record.role, ...centreOf(record.points) }));
}

function rings(records) {
  return [...records]
    .filter(([id]) => id.startsWith("a:shell:"))
    .map(([, record]) => centreOf(record.points));
}

function glyphCorners(record) {
  return [
    [record.x, record.y - record.scale * EM],
    [record.x + record.scale * ADVANCE * EM, record.y],
  ];
}

const ATOMS = [
  { protons: 11, neutrons: 12, shells: [2, 8, 1], symbol: "Na" },
  { protons: 1, neutrons: 0, shells: [1], symbol: "H" },
  { protons: 20, neutrons: 24, shells: [2, 8, 8, 2], symbol: "Ca" },
  { protons: 20, neutrons: 24, shells: [2, 8, 8, 2] },
  { protons: 17, neutrons: 18, shells: [2, 8, 8] },
  { protons: 20, neutrons: 0, shells: [1, 1, 18] },
];

test("show of each step restores what playing up to it leaves", () => {
  for (let n = 1; n <= STEPS; n += 1) {
    const played = playedTo(n);
    const restored = shownAt(n);
    within(restored.dials, played.dials, `step ${n} dials`);
    within(restored.positions, played.positions, `step ${n} positions`);
    within(restored.objects, played.objects, `step ${n} objects`);
    within(restored.labels, played.labels, `step ${n} labels`);
  }
});

test("the fixture's nucleus holds its protons and neutrons and each ring its electrons", () => {
  for (const [name, { protons, neutrons, shells }] of Object.entries(PARTICLES)) {
    const report = playedTo(STEPS);
    const fills = [...report.surface.records].filter(
      ([id, record]) => id.startsWith(`${name}:`) && record.kind === "fill",
    );
    const nucleons = fills.filter(([id]) => id.startsWith(`${name}:nucleon:`));
    const count = (role) => nucleons.filter(([, record]) => record.role === role).length;
    assert.deepEqual([count("warning"), count("muted")], [protons, neutrons]);
    shells.forEach((electrons, k) => {
      const on = fills.filter(([id]) => id.startsWith(`${name}:electron:${k}:`));
      assert.equal(on.length, electrons, `shell ${k + 1}`);
    });
    const label = report.labels.find(({ owner }) => owner === name);
    assert.equal(label.text, LABELS[name]);
  }
});

test("every electron sits on its own shell's ring, the shells spaced evenly from the nucleus", () => {
  for (const atom of ATOMS) {
    const { records } = drawn(settings(atom));
    const circles = rings(records);
    assert.equal(circles.length, atom.shells.length);
    const [cx, cy] = circles[0].at;
    for (const ring of circles) within(ring.at, [cx, cy], "ring centre");
    const radii = circles.map(({ r }) => r);
    const steps = radii.map((r, k) => r - (k === 0 ? 0 : radii[k - 1]));
    steps.slice(1).forEach((step) => assert.ok(Math.abs(step - steps[1]) <= 1e-6, `${step}`));
    const reach = Math.max(
      ...discs(records, "nucleon").map(({ at: [x, y], r }) => Math.hypot(x - cx, y - cy) + r),
    );
    assert.ok(radii[0] - reach > 0, "the first ring keeps clear of the nucleus");
    atom.shells.forEach((count, k) => {
      const on = discs(records, `electron:${k}`);
      assert.equal(on.length, count);
      for (const {
        at: [x, y],
      } of on) {
        assert.ok(Math.abs(Math.hypot(x - cx, y - cy) - radii[k]) <= 1e-6, `shell ${k + 1}`);
      }
    });
  }
});

test("no two balls overlap and the protons are mixed through the neutrons", () => {
  for (const atom of ATOMS) {
    const { records } = drawn(settings(atom));
    for (const part of ["nucleon", "electron"]) {
      const balls = discs(records, part);
      for (let i = 0; i < balls.length; i += 1) {
        for (let j = i + 1; j < balls.length; j += 1) {
          const [a, b] = [balls[i], balls[j]];
          const apart = Math.hypot(a.at[0] - b.at[0], a.at[1] - b.at[1]);
          assert.ok(apart >= a.r + b.r - 1e-6, `${a.id} overlaps ${b.id}`);
        }
      }
    }
    const nucleons = discs(records, "nucleon");
    const inner = nucleons.slice(0, Math.ceil(nucleons.length / 2));
    const protons = inner.filter(({ role }) => role === "warning").length;
    const share = (atom.protons / (atom.protons + atom.neutrons)) * inner.length;
    assert.ok(Math.abs(protons - share) <= 1, `${protons} protons in the inner half`);
  }
});

// The small box wraps the key onto three lines, so its atom is too small for the symbol at body size.
test("a symbol is written in the middle with every ball clear of it; without one it packs solid", () => {
  const SMALL = { x: 0, y: 0, w: 300, h: 200 };
  for (const box of [BOX, SMALL]) {
    for (const atom of ATOMS) {
      const { records, positions } = drawn(settings(atom), {}, box);
      const glyphs = [...records].filter(([id]) => id.startsWith("a:symbol:"));
      const [cx, cy] = rings(records)[0].at;
      const nucleons = discs(records, "nucleon");
      if (atom.symbol === undefined) {
        assert.equal(glyphs.length, 0);
        within(nucleons[0].at, [cx, cy], "the first ball sits in the middle");
        continue;
      }
      assert.equal(glyphs.length, atom.symbol.length);
      const size = glyphs[0][1].scale * EM;
      if (box === BOX) assert.equal(size, THEME.text.body);
      else assert.ok(size < THEME.text.body, `${atom.symbol} is written at ${size}`);
      const corners = glyphs.flatMap(([, record]) => glyphCorners(record));
      const xs = corners.map(([x]) => x);
      const ys = corners.map(([, y]) => y);
      const [left, top] = [Math.min(...xs), Math.min(...ys)];
      const [right, bottom] = [Math.max(...xs), Math.max(...ys)];
      within([(left + right) / 2, (top + bottom) / 2], [cx, cy], "the symbol is centred");
      for (const { id, at, r } of nucleons) {
        const near = [
          Math.min(Math.max(at[0], left), right),
          Math.min(Math.max(at[1], top), bottom),
        ];
        assert.ok(Math.hypot(at[0] - near[0], at[1] - near[1]) >= r, `${id} covers the symbol`);
      }
      assert.equal(
        positions.marks.a.numerals.length,
        4,
        "the symbol and three key texts are marks",
      );
    }
  }
});

test("the key counts each particle in its own colour", () => {
  const { records, positions } = drawn(settings(ATOMS[0]));
  const roles = [0, 1, 2].map((n) => {
    const keyed = [...records].filter(([id]) => id.startsWith(`a:key:${n}:`));
    assert.ok(keyed.length > 0, `key ${n} is written`);
    return [...new Set(keyed.map(([, record]) => record.role))];
  });
  assert.deepEqual(roles, [["warning"], ["muted"], ["accent"]]);
  const sizes = { 0: "11 protons", 1: "12 neutrons", 2: "11 electrons" };
  for (const [n, text] of Object.entries(sizes)) {
    const glyphs = [...records].filter(([id]) => id.startsWith(`a:key:${n}:`));
    assert.equal(glyphs.length, text.replaceAll(" ", "").length, text);
  }
  const one = drawn(settings(ATOMS[1])).records;
  const words = [0, 1, 2].map(
    (n) => [...one].filter(([id]) => id.startsWith(`a:key:${n}:`)).length,
  );
  assert.deepEqual(words, ["1proton".length, "0neutrons".length, "1electron".length]);
  assert.equal(positions.marks.a.lines.length, 0);
});

test("every ball, ring and glyph stays inside the atom's box", () => {
  const boxes = [BOX, { x: 0, y: 0, w: 300, h: 200 }, { x: 10, y: 20, w: 420, h: 760 }];
  for (const box of boxes) {
    for (const atom of ATOMS) {
      const { records } = drawn(settings(atom), {}, box);
      for (const [id, record] of records) {
        const corners = record.kind === "glyph" ? glyphCorners(record) : record.points;
        const reach = record.kind === "stroke" ? THEME.widths[record.width] / 2 : 0;
        for (const [x, y] of corners) {
          const inside =
            x - reach >= box.x - 1e-9 &&
            x + reach <= box.x + box.w + 1e-9 &&
            y - reach >= box.y - 1e-9 &&
            y + reach <= box.y + box.h + 1e-9;
          assert.ok(inside, `${id} at (${x}, ${y}) leaves ${JSON.stringify(box)}`);
        }
      }
    }
  }
});

test("draw packs the nucleus from the middle out, strokes the rings, then places electrons", () => {
  const atom = ATOMS[2];
  const total = atom.protons + atom.neutrons;
  const electrons = atom.shells.reduce((sum, each) => sum + each, 0);
  let [packing, ringing, placing] = [0, 0, 0];
  let [lastBalls, lastElectrons] = [0, 0];
  for (let k = 1; k < 100; k += 1) {
    const at = k / 100;
    const { records } = drawn(settings(atom), { "a.drawn": at });
    const balls = discs(records, "nucleon").length;
    const placed = discs(records, "electron").length;
    const shells = [...records].filter(([id]) => id.startsWith("a:shell:"));
    const stroked = shells.map(([, record]) => record.progress * at);
    assert.ok(balls >= lastBalls && placed >= lastElectrons, `${at}: something left`);
    [lastBalls, lastElectrons] = [balls, placed];
    if (balls < total) {
      assert.ok(
        stroked.every((each) => each === 0),
        `${at}: a ring before the nucleus`,
      );
      assert.equal(placed, 0, `${at}: an electron before the nucleus`);
      packing += 1;
    } else if (stroked.some((each) => each < 1 - 1e-9)) {
      assert.equal(placed, 0, `${at}: an electron before its ring`);
      ringing += 1;
    } else {
      placing += 1;
    }
    for (const [, record] of records) {
      if (record.kind === "fill") assert.ok(Math.abs(record.opacity * at - 1) <= 1e-9);
    }
  }
  assert.ok(packing > 0 && ringing > 0 && placing > 0, `${packing} ${ringing} ${placing}`);
  const { records } = drawn(settings(atom), { "a.drawn": 1 });
  assert.equal(discs(records, "nucleon").length, total);
  assert.equal(discs(records, "electron").length, electrons);
  const order = discs(drawn(settings(atom), { "a.drawn": 0.2 }).records, "nucleon");
  const [cx, cy] = rings(records)[0].at;
  const distances = order.map(({ at: [x, y] }) => Math.hypot(x - cx, y - cy));
  distances.slice(1).forEach((d, i) => assert.ok(d >= distances[i] - 1e-9, "middle out"));
});

test("the key and symbol reach the labels as text, around their own ink", () => {
  const read = shownTexts({ scene: FIXTURE.scene, name: "na", theme: THEME });
  assert.equal(read.boxes.length, 4);
  assert.ok(read.glyphs > 0);
  assert.equal(read.stray, 0);
  for (const off of read.off) assert.ok(off <= 1e-6, `${off}`);
});

test("a highlight played after the draw keeps every electron over its lit ring", () => {
  const played = [...playedTo(STEPS).surface.records.keys()];
  assert.deepEqual(played, [...shownAt(STEPS).surface.records.keys()]);
  const at = (id) => played.indexOf(id);
  const rings = played.filter((id) => id.startsWith("na:shell:")).length;
  const electrons = played.filter((id) => id.startsWith("na:electron:"));
  assert.ok(rings > 0 && electrons.length > 0);
  for (let k = 0; k < rings; k += 1) {
    assert.ok(at(`na:highlight:${k}`) > at(`na:shell:${k}`), `ring ${k}`);
    const lit = at(`na:highlight:${k}`);
    for (const id of electrons) assert.ok(at(id) > lit, `${id} under ring ${k}`);
  }
});
