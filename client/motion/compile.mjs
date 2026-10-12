import { checkMotions, fitDuration } from "./motions.mjs";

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

function owner(targets, dial) {
  const at = targets.findIndex((target) => dial === target || dial.startsWith(`${target}.`));
  return Math.max(at, 0);
}

function timed(step, indexes, theme, timing) {
  const moves = [];
  const flourishes = [];
  let delay = 0;
  for (const stage of step.stages) {
    let length = 0;
    for (const plan of stage) {
      const duration_ms = fitDuration(plan, timing, theme.speed);
      const lag = theme.durations.stagger * duration_ms;
      length = Math.max(length, duration_ms);
      if (plan.flourish) {
        plan.targets.forEach((target, i) => {
          flourishes.push({ target, delay_ms: delay + i * lag, duration_ms, easing: plan.ease });
          length = Math.max(length, i * lag + duration_ms);
        });
      }
      for (const move of plan.moves) {
        const offset = owner(plan.targets, move.dial) * lag;
        moves.push({
          dial: move.dial,
          to: Object.hasOwn(indexes, move.dial) ? indexes[move.dial][step.n] : move.to,
          duration_ms,
          delay_ms: delay + offset,
          easing: plan.ease,
        });
        length = Math.max(length, offset + duration_ms);
      }
    }
    delay += length;
  }
  return { moves, flourishes };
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
  const refused = checkMotions(data);
  if (refused !== null) return { ok: false, detail: refused };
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
  const steps = data.steps.map((step) => timed(step, indexes, theme, null));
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
    compiled: {
      scene_id: scene.scene_id,
      version: scene.version,
      dials,
      steps: steps.map((step) => step.moves),
    },
    timed: (n, timing) => timed(data.steps[n - 1], indexes, theme, timing),
    objects: Object.fromEntries(data.objects.map((object) => [object.name, object])),
    traces,
    turns,
    data,
  };
}
