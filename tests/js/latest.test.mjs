import { test } from "node:test";
import assert from "node:assert/strict";

import { createLatest } from "../../client/latest.mjs";

function fixture(t) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const applied = [];
  const cleared = [];
  const latest = createLatest({
    setTimer: (run, ms) => setTimeout(run, ms),
    clearTimer: (timer) => {
      cleared.push(timer);
      clearTimeout(timer);
    },
    apply: (payload) => applied.push(payload),
  });
  return { latest, applied, cleared, tick: (ms) => t.mock.timers.tick(ms) };
}

const seqs = (applied) => applied.map((payload) => payload.seq);

test("a payload is applied after its lead", (t) => {
  const { latest, applied, tick } = fixture(t);
  const payload = { seq: 3, lead_ms: 400, settle: false };
  latest.hold(payload);
  assert.deepEqual(applied, []);
  tick(399);
  assert.deepEqual(applied, []);
  tick(1);
  assert.deepEqual(applied, [payload]);
  tick(5000);
  assert.deepEqual(applied, [payload]);
});

test("an older payload is never applied over a newer one", (t) => {
  const { latest, applied, tick } = fixture(t);
  latest.hold({ seq: 3, lead_ms: 900, settle: false });
  latest.hold({ seq: 5, lead_ms: 0, settle: false });
  assert.deepEqual(seqs(applied), [5]);
  tick(900);
  assert.deepEqual(seqs(applied), [5]);
  latest.hold({ seq: 7, lead_ms: 300, settle: false });
  latest.hold({ seq: 8, lead_ms: 100, settle: false });
  tick(300);
  assert.deepEqual(seqs(applied), [5, 8]);
});

test("a settling payload drops what is held", (t) => {
  const { latest, applied, cleared, tick } = fixture(t);
  latest.hold({ seq: 3, lead_ms: 900, settle: false });
  latest.hold({ seq: 4, lead_ms: 1200, settle: false });
  latest.hold({ seq: 6, lead_ms: 0, settle: true });
  assert.deepEqual(seqs(applied), [6]);
  assert.equal(cleared.length, 2);
  tick(5000);
  assert.deepEqual(seqs(applied), [6]);
});

test("a settling payload is applied at once whatever its lead", (t) => {
  const { latest, applied, tick } = fixture(t);
  latest.hold({ seq: 3, lead_ms: 900, settle: false });
  latest.hold({ seq: 4, lead_ms: 700, settle: true });
  assert.deepEqual(seqs(applied), [4]);
  tick(5000);
  assert.deepEqual(seqs(applied), [4]);
});

test("drop forgets held payloads", (t) => {
  const { latest, applied, cleared, tick } = fixture(t);
  latest.hold({ seq: 2, lead_ms: 0, settle: false });
  latest.hold({ seq: 3, lead_ms: 900, settle: false });
  latest.drop();
  assert.equal(cleared.length, 1);
  tick(900);
  assert.deepEqual(seqs(applied), [2]);
  latest.hold({ seq: 1, lead_ms: 0, settle: false });
  assert.deepEqual(seqs(applied), [2, 1]);
});
