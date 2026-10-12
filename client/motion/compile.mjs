function isList(value) {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function same(a, b) {
  return a.length === b.length && a.every((item, i) => item === b[i]);
}

function moments(dial, snapshots) {
  const trace = [dial.value];
  const at = [0];
  for (let n = 1; n < snapshots.length; n += 1) {
    const value = snapshots[n][dial.name];
    if (!same(value, snapshots[n - 1][dial.name])) trace.push(value);
    at.push(trace.length - 1);
  }
  return { trace, at };
}

export function compileScene(scene, theme) {
  const { data } = scene;
  if (!Object.hasOwn(theme.boards, data.board)) {
    return { ok: false, detail: `there is no board ${data.board}` };
  }
  const stray = data.regions.find((region) => !Object.hasOwn(theme.boards[data.board], region));
  if (stray !== undefined) {
    return { ok: false, detail: `board ${data.board} has no region ${stray}` };
  }
  const plans = data.steps.flatMap((step) => step.stages.flat());
  const unknown = plans.find((plan) => !Object.hasOwn(theme.easings, plan.ease));
  if (unknown !== undefined) {
    return { ok: false, detail: `${unknown.verb} has no easing ${unknown.ease}` };
  }
  const dials = {};
  const traces = {};
  const indexes = {};
  for (const dial of data.dials) {
    if (isList(dial.value)) {
      const { trace, at } = moments(dial, data.snapshots);
      traces[dial.name] = trace;
      indexes[dial.name] = at;
      dials[dial.name] = { value: 0, low: 0, high: trace.length - 1, live: false };
    } else {
      dials[dial.name] = { value: dial.value, low: dial.low, high: dial.high, live: dial.live };
    }
  }
  const steps = data.steps.map((step) => {
    const moves = [];
    let delay = 0;
    for (const stage of step.stages) {
      for (const plan of stage) {
        for (const move of plan.moves) {
          moves.push({
            dial: move.dial,
            to: Object.hasOwn(indexes, move.dial) ? indexes[move.dial][step.n] : move.to,
            duration_ms: plan.duration_s * 1000,
            delay_ms: delay,
            easing: plan.ease,
          });
        }
      }
      delay += Math.max(...stage.map((plan) => plan.duration_s * 1000));
    }
    return moves;
  });
  const turns = {};
  for (const plan of plans.filter((plan) => plan.verb === "turn")) {
    for (const { dial } of plan.moves) {
      if (!Object.hasOwn(turns, dial)) {
        turns[dial] = { duration_ms: plan.duration_s * 1000, easing: plan.ease };
      }
    }
  }
  return {
    ok: true,
    compiled: { scene_id: scene.scene_id, version: scene.version, dials, steps },
    objects: Object.fromEntries(data.objects.map((object) => [object.name, object])),
    traces,
    turns,
    data,
  };
}
