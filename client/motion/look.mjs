const FRAME_MS = 1000 / 30;
const FRAMES_MAX = 1800;

function answered(name, answer) {
  if (answer !== null && Object.hasOwn(answer, "error")) {
    throw new Error(`the runtime dropped ${name}: ${answer.error}`);
  }
  return answer;
}

export async function commanded(runtime, name, args) {
  return answered(name, await runtime.command(name, args));
}

function spaced(probes, count) {
  return Array.from(
    { length: count },
    (_, i) => probes[Math.ceil(((i + 1) * probes.length) / count) - 1],
  );
}

async function settled(runtime, n, count) {
  const probes = [];
  for (let frame = 0; frame < FRAMES_MAX; frame += 1) {
    answered("tick", await runtime.tick(FRAME_MS));
    const probe = answered("probe", await runtime.probe());
    probes.push(probe);
    if (probe.settled) return { samples: spaced(probes, count), end: probe };
  }
  throw new Error(`step ${n} never settled`);
}

export async function played(runtime, n, count, live) {
  const answer = await commanded(runtime, "play", { step: n });
  if (live) return { samples: [], end: null };
  if (answer.failed !== null) return { samples: [], end: answer };
  return settled(runtime, n, count);
}

export async function shown(runtime, n, variant, live) {
  const answer = await commanded(runtime, "show", { step: n });
  if (answer.failed !== null) return live ? null : answer;
  const sent = [];
  if (variant !== null) {
    for (const [dial, value] of Object.entries(variant.dials)) {
      sent.push(await commanded(runtime, "set", { dial, value }));
    }
    const room = variant.room ?? null;
    if (room !== null) {
      sent.push(await commanded(runtime, "draw", { additions: { [room.name]: room } }));
    }
  }
  if (live) return null;
  const failed = sent.find((report) => report.failed !== null);
  return failed ?? (await settled(runtime, n, 1)).end;
}
