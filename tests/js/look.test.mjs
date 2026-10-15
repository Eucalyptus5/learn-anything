import { test } from "node:test";
import assert from "node:assert/strict";

import { commanded, played, shown } from "../../client/motion/look.mjs";

const REFUSED = "layout: region side holds 1 objects, smallest text 21.5";

function fakeRuntime({ answers = [], probes = [] }) {
  const commands = [];
  let ticks = 0;
  return {
    commands,
    get ticks() {
      return ticks;
    },
    async command(name, args) {
      commands.push(name);
      return answers.shift();
    },
    async tick() {
      ticks += 1;
      return null;
    },
    async probe() {
      return probes.shift();
    },
  };
}

test("a refused play ends at the runtime's refusal without ticking", async () => {
  const refusal = { step: 1, settled: true, failed: REFUSED };
  const runtime = fakeRuntime({ answers: [refusal] });

  const answer = await played(runtime, 2, 3, false);

  assert.deepEqual(answer, { samples: [], end: refusal });
  assert.equal(answer.end.failed, REFUSED);
  assert.equal(runtime.ticks, 0);
  assert.deepEqual(runtime.commands, ["play"]);
});

test("a refused show returns its refusal and sends no dial", async () => {
  const refusal = { step: 0, settled: true, failed: REFUSED };
  const runtime = fakeRuntime({ answers: [refusal] });

  const answer = await shown(runtime, 2, { name: "lr low", dials: { lr: 0 } }, false);

  assert.equal(answer, refusal);
  assert.deepEqual(runtime.commands, ["show"]);
  assert.equal(runtime.ticks, 0);
});

test("a played step settles and spaces its samples", async () => {
  const probes = [
    { step: 2, progress: 0.3, settled: false, failed: null },
    { step: 2, progress: 0.7, settled: false, failed: null },
    { step: 2, progress: 1, settled: true, failed: null },
  ];
  const runtime = fakeRuntime({ answers: [{ step: 1, failed: null }], probes: [...probes] });

  const answer = await played(runtime, 2, 2, false);

  assert.deepEqual(answer, { samples: [probes[1], probes[2]], end: probes[2] });
  assert.equal(runtime.ticks, 3);
});

test("a dropped command names what was dropped", async () => {
  const runtime = fakeRuntime({ answers: [{ error: "invalid" }] });

  await assert.rejects(commanded(runtime, "set", { dial: "lr", value: 0 }), {
    message: "the runtime dropped set: invalid",
  });
});
