import { checkMotions, fitDuration } from "./motions.mjs";

function isList(value) {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function same(a, b) {
  return a.length === b.length && a.every((item, i) => item === b[i]);
}

function moments(dial, steps) {
  const trace = [dial.value];
  const at = steps.map((step) =>
    step.stages.map((stage) => {
      const moved = stage.flatMap((plan) => plan.moves).filter((move) => move.dial === dial.name);
      if (moved.length > 0 && !same(moved.at(-1).to, trace.at(-1))) trace.push(moved.at(-1).to);
      return trace.length - 1;
    }),
  );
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
  for (const [k, stage] of step.stages.entries()) {
    let length = 0;
    const listed = new Set();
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
        const list = Object.hasOwn(indexes, move.dial);
        if (list && listed.has(move.dial)) continue;
        if (list) listed.add(move.dial);
        const offset = owner(plan.targets, move.dial) * lag;
        moves.push({
          dial: move.dial,
          to: list ? indexes[move.dial][step.n - 1][k] : move.to,
          duration_ms,
          delay_ms: delay + offset,
          easing: plan.ease,
          steps: plan.steps,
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
      const { trace, at } = moments(dial, data.steps);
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
        turns[dial] = { duration_s: plan.duration_s, easing: plan.ease };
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
