import { test } from "node:test";
import assert from "node:assert/strict";

import { createBook } from "../../client/motion/state.mjs";

function linear(dial, to) {
  return [{ dial, to, duration_ms: 1000, easing: "linear" }];
}

const DESCENT = {
  scene_id: "descent",
  version: 1,
  dials: {
    x: { value: 2 },
    lr: { value: 0.1, low: 0, high: 1, live: true },
    drawn: { value: 0 },
  },
  steps: [linear("drawn", 1), linear("x", 1.6), linear("x", 1.28), linear("lr", 0.4)],
};

const WATER = { ...DESCENT, scene_id: "water" };

const PLANE = {
  scene_id: "plane",
  version: 1,
  dials: { p: { value: [0, 0] } },
  steps: [linear("p", [2, -4])],
};

const PAIR = {
  scene_id: "pair",
  version: 1,
  dials: { p: { value: [0, 0], live: true }, q: { value: 0 } },
  steps: [[...linear("p", [0, 0]), ...linear("q", 1)], linear("p", [1, 0])],
};

function lrOverLimit(targets) {
  return targets.lr > 0.8 ? "runtime" : null;
}

function start(t, options = {}) {
  t.mock.timers.enable({ apis: ["Date"], now: 0 });
  const book = createBook({ now: () => Date.now(), ...options });
  book.attach(1);
  fire(book, transition("descent", DESCENT));
  return book;
}

function fire(book, command) {
  const { scene_id, revision } = book.position();
  return book.fire({ epoch: 1, scene_id, revision }, command);
}

function play(step) {
  return { op: "play", step };
}

function show(step) {
  return { op: "show", step };
}

function set(dial, value, duration_ms = 0) {
  return { op: "set", dial, value, duration_ms };
}

function transition(scene_id, scene, ...step) {
  return step.length === 0
    ? { op: "transition", scene_id, scene }
    : { op: "transition", scene_id, scene, step: step[0] };
}

function at(scene_id, version, step, revision) {
  return { scene_id, version, step, revision };
}

function fired(result) {
  assert.equal(result.outcome, "fired", JSON.stringify(result));
  assert.equal(result.reason, null);
  return result;
}

function dropped(result, reason) {
  assert.equal(result.outcome, "dropped", JSON.stringify(result));
  assert.equal(result.reason, reason);
  return result;
}

function near(actual, expected) {
  assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort());
  for (const [name, want] of Object.entries(expected)) {
    const got = actual[name];
    assert.equal(Array.isArray(got), Array.isArray(want), name);
    const pairs = Array.isArray(want) ? want.map((w, i) => [got[i], w]) : [[got, want]];
    if (Array.isArray(want)) assert.equal(got.length, want.length, name);
    for (const [g, w] of pairs) {
      assert.ok(Math.abs(g - w) <= 1e-9, `${name}: ${got} is not ${want}`);
    }
  }
}

test("before attach every stamped command is stale", (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: 0 });
  const book = createBook({ now: () => Date.now() });
  const result = book.fire(
    { epoch: 1, scene_id: null, revision: 0 },
    transition("descent", DESCENT),
  );
  dropped(result, "stale_epoch");
  assert.deepEqual(book.position(), at(null, 0, 0, 0));
});

test("a play moves only the dials its step declares and a turned dial stays turned", (t) => {
  const book = start(t);
  fired(fire(book, set("lr", 0.5)));
  fired(fire(book, play(1)));
  t.mock.timers.tick(500);
  near(book.values(), { x: 2, lr: 0.5, drawn: 0.5 });
  t.mock.timers.tick(500);
  near(book.values(), { x: 2, lr: 0.5, drawn: 1 });
  assert.equal(book.position().step, 1);
});

test("show lands on the step-end snapshot at once and discards turned dials", (t) => {
  const book = start(t);
  fired(fire(book, set("lr", 0.5)));
  fired(fire(book, show(2)));
  near(book.values(), { x: 1.6, lr: 0.1, drawn: 1 });
  assert.equal(book.checkpoint().step, 2);
});

test("show can go back to any step, 0 included", (t) => {
  const book = start(t);
  fired(fire(book, show(3)));
  fired(fire(book, show(1)));
  near(book.values(), { x: 2, lr: 0.1, drawn: 1 });
  fired(fire(book, show(0)));
  near(book.values(), { x: 2, lr: 0.1, drawn: 0 });
  for (const step of [-1, 5, 1.5]) dropped(fire(book, show(step)), "range");
});

test("playing past a skipped step jumps that step's dials to their step-end values", (t) => {
  const book = start(t);
  fired(fire(book, play(3)));
  near(book.values(), { x: 1.6, lr: 0.1, drawn: 1 });
  t.mock.timers.tick(1000);
  near(book.values(), { x: 1.28, lr: 0.1, drawn: 1 });
});

test("a play at or before the current step, or past the last, is out of range", (t) => {
  const book = start(t);
  fired(fire(book, show(2)));
  const revision = book.position().revision;
  for (const step of [1, 2, 5]) dropped(fire(book, play(step)), "range");
  assert.equal(book.position().revision, revision);
});

test("a command stamped with another epoch, scene or revision is dropped and changes nothing", (t) => {
  const book = start(t);
  const R = book.position().revision;
  dropped(book.fire({ epoch: 2, scene_id: "descent", revision: R }, show(1)), "stale_epoch");
  dropped(book.fire({ epoch: 1, scene_id: "bfs", revision: R }, show(1)), "stale_revision");
  dropped(book.fire({ epoch: 1, scene_id: "descent", revision: R + 1 }, show(1)), "stale_revision");
  assert.deepEqual(book.position(), at("descent", 1, 0, R));
});

test("each fired stamped command advances the revision by one and an unstamped one never does", (t) => {
  const book = start(t);
  assert.equal(book.position().revision, 1);
  fired(fire(book, show(1)));
  assert.equal(book.position().revision, 2);
  dropped(fire(book, play(1)), "range");
  assert.equal(book.position().revision, 2);
  fired(book.fire(null, show(2)));
  assert.deepEqual(book.position(), at("descent", 1, 2, 2));
});

test("pause freezes motion records and resume continues from the same progress", (t) => {
  const book = start(t);
  fired(fire(book, play(1)));
  t.mock.timers.tick(400);
  book.pause();
  t.mock.timers.tick(5000);
  near(book.values(), { x: 2, lr: 0.1, drawn: 0.4 });
  assert.equal(book.checkpoint(), null);
  book.resume();
  t.mock.timers.tick(300);
  near(book.values(), { x: 2, lr: 0.1, drawn: 0.7 });
  t.mock.timers.tick(300);
  assert.equal(book.values().drawn, 1);
});

test("there is no checkpoint while motion runs, and a full one once it settles", (t) => {
  const book = start(t);
  fired(fire(book, set("lr", 0.3)));
  fired(fire(book, play(1)));
  assert.equal(book.checkpoint(), null);
  t.mock.timers.tick(1000);
  assert.deepEqual(book.checkpoint(), {
    scene_id: "descent",
    version: 1,
    step: 1,
    revision: 3,
    dials: { x: 2, lr: 0.3, drawn: 1 },
    live: {},
    handed: null,
    owner_rev: 0,
  });
});

test("a set moves its dial over its duration, and a later set starts from where it is", (t) => {
  const book = start(t);
  fired(fire(book, set("lr", 0.5, 1000)));
  t.mock.timers.tick(500);
  near(book.values(), { x: 2, lr: 0.3, drawn: 0 });
  fired(fire(book, set("lr", 0.1, 1000)));
  t.mock.timers.tick(500);
  near(book.values(), { x: 2, lr: 0.2, drawn: 0 });
});

test("a vector dial moves element by element", (t) => {
  const book = start(t);
  fired(fire(book, transition("plane", PLANE)));
  fired(fire(book, play(1)));
  t.mock.timers.tick(250);
  near(book.values(), { p: [0.5, -1] });
});

test("a set on an unknown or unlive dial is invalid, and outside its range is out of range", (t) => {
  const book = start(t);
  for (const dial of ["x", "momentum", "__proto__", "constructor"]) {
    dropped(fire(book, set(dial, 0.5)), "invalid");
  }
  dropped(fire(book, set("lr", [0.5])), "invalid");
  dropped(fire(book, set("lr", 1.2)), "range");
  fired(fire(book, set("lr", 1)));
  dropped(fire(book, { op: "hand", dial: "x" }), "invalid");
});

test("a target that fails its check restores the stable checkpoint and keeps the revision", (t) => {
  const book = start(t, { check: lrOverLimit });
  fired(fire(book, show(1)));
  book.checkpoint();
  fired(fire(book, play(2)));
  t.mock.timers.tick(500);
  assert.deepEqual(fire(book, set("lr", 0.9)), {
    outcome: "failed",
    reason: "runtime",
    position: at("descent", 1, 1, 3),
  });
  near(book.values(), { x: 2, lr: 0.1, drawn: 1 });
  t.mock.timers.tick(1000);
  near(book.values(), { x: 2, lr: 0.1, drawn: 1 });
});

test("a rollback the runtime starts stops every record, restores and advances the revision", (t) => {
  const book = start(t);
  book.checkpoint();
  fired(fire(book, play(1)));
  t.mock.timers.tick(300);
  assert.deepEqual(book.fail("layout"), {
    outcome: "failed",
    reason: "layout",
    position: at("descent", 1, 0, 3),
  });
  t.mock.timers.tick(1000);
  near(book.values(), { x: 2, lr: 0.1, drawn: 0 });
  assert.equal(book.checkpoint().revision, 3);
});

test("after a failed command every stamped command is stale until the next sync", (t) => {
  const book = start(t, { check: lrOverLimit });
  assert.equal(fire(book, set("lr", 0.9)).outcome, "failed");
  dropped(fire(book, show(1)), "stale_revision");
  dropped(fire(book, play(1)), "stale_revision");
  fired(book.fire(null, show(1)));
  book.sync();
  fired(fire(book, show(2)));
});

test("after a rollback the runtime starts every stamped command is stale until the next sync", (t) => {
  const book = start(t);
  book.checkpoint();
  fired(fire(book, play(1)));
  t.mock.timers.tick(300);
  book.fail("layout");
  const R = book.position().revision;
  dropped(fire(book, show(1)), "stale_revision");
  assert.equal(book.position().revision, R);
  book.sync();
  assert.equal(fired(fire(book, show(1))).position.revision, R + 1);
});

test("hand fires at once and stays pending until motion on its dial settles", (t) => {
  const book = start(t);
  fired(fire(book, show(3)));
  fired(fire(book, play(4)));
  fired(fire(book, { op: "hand", dial: "lr" }));
  assert.deepEqual(book.handed(), { dial: "lr", owner_rev: 1, pending: true });
  assert.equal(book.drag("lr", 0.2, 1), false);
  t.mock.timers.tick(1000);
  assert.equal(book.handed().pending, false);
  assert.equal(book.drag("lr", 0.2, 1), true);
});

test("while a dial is handed, a command that would change or remove it is refused", (t) => {
  const book = start(t);
  fired(fire(book, { op: "hand", dial: "lr" }));
  dropped(fire(book, set("lr", 0.2)), "owned");
  dropped(fire(book, play(4)), "owned");
  dropped(fire(book, { op: "hand", dial: "lr" }), "owned");
  assert.equal(book.drag("lr", 0.5, 1), true);
  dropped(fire(book, show(1)), "owned");
  dropped(fire(book, transition("bfs", null)), "owned");
  fired(fire(book, play(1)));
});

test("ownership compares a vector dial element by element", (t) => {
  const book = start(t);
  fired(fire(book, transition("pair", PAIR)));
  fired(fire(book, { op: "hand", dial: "p" }));
  fired(fire(book, play(1)));
  dropped(fire(book, play(2)), "owned");
});

test("take ends the drag at its last validated value and advances the owner revision", (t) => {
  const book = start(t, { check: lrOverLimit });
  fired(fire(book, { op: "hand", dial: "lr" }));
  assert.equal(book.drag("lr", 0.3, 1), true);
  for (const [dial, value, rev] of [
    ["lr", 0.95, 1],
    ["lr", 0.4, 0],
    ["x", 0.4, 1],
    ["lr", 1.5, 1],
    ["lr", [0.4], 1],
    ["lr", NaN, 1],
  ]) {
    assert.equal(book.drag(dial, value, rev), false, `${dial} ${value} ${rev}`);
  }
  fired(fire(book, { op: "take", dial: "lr" }));
  assert.equal(book.handed(), null);
  assert.equal(book.values().lr, 0.3);
  assert.equal(book.checkpoint().owner_rev, 2);
  dropped(fire(book, { op: "take", dial: "lr" }), "invalid");
});

test("live drawings are held as data, kept by a show and emptied by a transition", (t) => {
  const book = start(t);
  fired(fire(book, { op: "draw", additions: { g: { kind: "plot" } } }));
  fired(fire(book, show(2)));
  assert.deepEqual(book.live(), { g: { kind: "plot" } });
  dropped(fire(book, { op: "draw", additions: { g: { kind: "plot" } } }), "invalid");
  fired(fire(book, { op: "clear", id: "g" }));
  assert.deepEqual(book.live(), {});
  dropped(fire(book, { op: "clear", id: "g" }), "invalid");
  fired(fire(book, { op: "draw", additions: { h: { kind: "plot" } } }));
  fired(fire(book, transition("bfs", null)));
  assert.deepEqual(book.live(), {});
  assert.deepEqual(book.position(), at("bfs", 0, 0, 6));
  assert.deepEqual(book.values(), {});
});

test("a drawing id that names a prototype key stays an own key and nothing else", (t) => {
  const book = start(t);
  const additions = JSON.parse('{"__proto__": {"kind": "plot"}}');
  fired(fire(book, { op: "draw", additions }));
  const live = book.live();
  assert.ok(Object.hasOwn(live, "__proto__"));
  assert.equal(Object.getPrototypeOf(live), Object.prototype);
  assert.ok(Object.hasOwn(book.checkpoint().live, "__proto__"));
  dropped(fire(book, { op: "clear", id: "toString" }), "invalid");
  fired(fire(book, { op: "clear", id: "__proto__" }));
  assert.deepEqual(Object.keys(book.live()), []);
});

test("the blank board tracks steps, and a late scene lands at that step with no new revision", (t) => {
  const book = start(t);
  fired(fire(book, transition("water", null)));
  fired(fire(book, play(1)));
  fired(fire(book, play(2)));
  const R = book.position().revision;
  const landed = fired(book.fire(null, { op: "load", scene: WATER }));
  assert.deepEqual(landed.position, at("water", 1, 2, R));
  near(book.values(), { x: 1.6, lr: 0.1, drawn: 1 });
  dropped(book.fire(null, { op: "load", scene: WATER }), "invalid");
  dropped(book.fire(null, { op: "load", scene: DESCENT }), "invalid");
});

test("a transition with step 1 lands on snapshot 1 at once, in one revision, as a scene cue does", (t) => {
  const book = start(t);
  const R = book.position().revision;
  const landed = fired(fire(book, transition("water", WATER, 1)));
  assert.deepEqual(landed.position, at("water", 1, 1, R + 1));
  near(book.values(), { x: 2, lr: 0.1, drawn: 1 });
  dropped(fire(book, play(1)), "range");
  fired(fire(book, play(2)));
  assert.deepEqual(fired(fire(book, transition("bfs", null, 1))).position, at("bfs", 0, 1, R + 3));
  for (const step of [2, -1, 0.5, "1", null]) {
    dropped(fire(book, transition("water", WATER, step)), "invalid");
  }
});

test("an unknown op is invalid, whatever its name", (t) => {
  const book = start(t);
  for (const op of ["jump", "__proto__", "constructor", "toString"]) {
    dropped(fire(book, { op, step: 1 }), "invalid");
  }
  assert.equal(book.position().revision, 1);
});

test("the check sees the end values of motion still running, not its midpoints", (t) => {
  const seen = [];
  const book = start(t, {
    check: (targets) => {
      seen.push(targets);
      return null;
    },
  });
  fired(fire(book, play(1)));
  t.mock.timers.tick(300);
  fired(fire(book, play(2)));
  near(seen.at(-1), { x: 1.6, lr: 0.1, drawn: 1 });
});

test("an unstamped command that fails moves the revision, so its restore is never silent", (t) => {
  const book = start(t, {
    check: (targets, command) => (command.op === "load" ? "runtime" : null),
  });
  fired(fire(book, transition("water", null)));
  const R = book.position().revision;
  assert.equal(book.fire(null, { op: "load", scene: WATER }).outcome, "failed");
  assert.equal(book.position().revision, R + 1);
  assert.equal(book.checkpoint().revision, R + 1);
  dropped(fire(book, play(1)), "stale_revision");
  book.sync();
  fired(fire(book, play(1)));
});

test("a failure right after a settled command restores that settled state", (t) => {
  const book = start(t, { check: lrOverLimit });
  assert.equal(fire(book, set("lr", 0.9)).outcome, "failed");
  assert.equal(book.position().scene_id, "descent");
});

test("a restore gives a handed dial a new owner revision, so a release from before it is stale", (t) => {
  const book = start(t);
  fired(fire(book, { op: "hand", dial: "lr" }));
  book.checkpoint();
  book.fail("layout");
  assert.equal(book.drag("lr", 0.2, 1), false);
  assert.equal(book.handed().owner_rev, 2);
  assert.equal(book.drag("lr", 0.2, 2), true);
});

test("a play cancels the motion of a dial it jumps", (t) => {
  const book = start(t);
  const lever = {
    scene_id: "lever",
    version: 1,
    dials: { a: { value: 0, live: true }, b: { value: 0 } },
    steps: [linear("a", 1), linear("b", 1)],
  };
  fired(fire(book, transition("lever", lever)));
  fired(fire(book, set("a", 0.5, 1000)));
  t.mock.timers.tick(500);
  fired(fire(book, play(2)));
  near(book.values(), { a: 1, b: 0 });
  t.mock.timers.tick(500);
  near(book.values(), { a: 1, b: 0.5 });
});

test("a command fired while paused never becomes the rollback target", (t) => {
  const book = start(t);
  book.pause();
  fired(fire(book, show(2)));
  book.fail("layout");
  assert.equal(book.position().step, 0);
});

test("live drawings handed in or out are copies", (t) => {
  const book = start(t);
  const additions = { g: { kind: "plot", at: [0, 0] } };
  fired(fire(book, { op: "draw", additions }));
  additions.g.kind = "arrow";
  additions.g.at.push(1);
  book.live().g.kind = "arrow";
  book.checkpoint().live.g.at.push(1);
  assert.deepEqual(book.live(), { g: { kind: "plot", at: [0, 0] } });
});

test("a drag on a dial a newer version made unlive is refused", (t) => {
  const book = start(t);
  fired(fire(book, { op: "hand", dial: "lr" }));
  const unlive = { ...DESCENT, version: 2, dials: { ...DESCENT.dials, lr: { value: 0.1 } } };
  fired(book.fire(null, { op: "load", scene: unlive }));
  assert.equal(book.handed().dial, "lr");
  assert.equal(book.drag("lr", 0.2, 1), false);
  near(book.values(), { x: 2, lr: 0.1, drawn: 0 });
});

test("a move queued behind another on its dial starts where that one ends", (t) => {
  const QUEUED = {
    ...DESCENT,
    scene_id: "queued",
    steps: [
      [
        { dial: "x", to: 1, duration_ms: 1000, delay_ms: 0, easing: "linear" },
        { dial: "x", to: 3, duration_ms: 1000, delay_ms: 1000, easing: "linear" },
      ],
    ],
  };
  const book = start(t);
  fired(fire(book, transition("queued", QUEUED)));
  fired(fire(book, play(1)));
  t.mock.timers.tick(500);
  near(book.values(), { x: 1.5, lr: 0.1, drawn: 0 });
  t.mock.timers.tick(500);
  near(book.values(), { x: 1, lr: 0.1, drawn: 0 });
  t.mock.timers.tick(500);
  near(book.values(), { x: 2, lr: 0.1, drawn: 0 });
  t.mock.timers.tick(500);
  near(book.values(), { x: 3, lr: 0.1, drawn: 0 });
});
