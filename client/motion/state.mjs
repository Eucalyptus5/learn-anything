function copy(value) {
  return Array.isArray(value) ? [...value] : value;
}

function copied(map) {
  return new Map(Array.from(map, ([dial, value]) => [dial, copy(value)]));
}

function plain(map) {
  return Object.fromEntries(Array.from(map, ([dial, value]) => [dial, copy(value)]));
}

function own(table, key) {
  return typeof key === "string" && Object.hasOwn(table, key);
}

function same(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b)) return a === b;
  return a.length === b.length && a.every((item, i) => item === b[i]);
}

function shaped(declared, value) {
  if (!Array.isArray(declared)) return Number.isFinite(value);
  return Array.isArray(value) && value.length === declared.length && value.every(Number.isFinite);
}

function inRange(dial, value) {
  if (Array.isArray(value)) return true;
  return value >= (dial.low ?? -Infinity) && value <= (dial.high ?? Infinity);
}

export function snapshot(scene, n) {
  const values = new Map();
  if (scene === null) return values;
  for (const [dial, spec] of Object.entries(scene.dials)) values.set(dial, copy(spec.value));
  for (const moves of scene.steps.slice(0, n)) {
    for (const move of moves) values.set(move.dial, copy(move.to));
  }
  return values;
}

function progress(record, clock) {
  const elapsed = clock - record.start - record.delay;
  if (elapsed < 0) return 0;
  if (record.duration <= 0) return 1;
  return Math.min(elapsed / record.duration, 1);
}

export function createBook({ now, check = () => null, ease = (easing, p) => p }) {
  let epoch = 0;
  let revision = 0;
  let latched = false;
  let sceneId = null;
  let scene = null;
  let step = 0;
  let stored = new Map();
  const records = new Map();
  let drawings = {};
  let owner = null;
  let ownerRev = 0;
  let pausedAt = null;
  let pausedTotal = 0;
  let target = settledState();

  function clock() {
    return (pausedAt ?? now()) - pausedTotal;
  }

  function version() {
    return scene === null ? 0 : scene.version;
  }

  function position() {
    return { scene_id: sceneId, version: version(), step, revision };
  }

  function result(outcome, reason) {
    return { outcome, reason, position: position() };
  }

  function settle() {
    const at = clock();
    for (const [dial, record] of records) {
      if (progress(record, at) === 1) {
        stored.set(dial, record.to);
        records.delete(dial);
      }
    }
    return records.size === 0;
  }

  function current(dial) {
    let record = records.get(dial);
    while (record?.before && clock() < record.start + record.delay) record = record.before;
    if (record === undefined) return copy(stored.get(dial));
    const e = ease(record.easing, progress(record, clock()), record.steps);
    if (!Array.isArray(record.to)) return record.from + (record.to - record.from) * e;
    return record.to.map((to, i) => record.from[i] + (to - record.from[i]) * e);
  }

  function present(read) {
    return Object.fromEntries(Array.from(stored.keys(), (dial) => [dial, read(dial)]));
  }

  function ends() {
    const values = copied(stored);
    for (const [dial, record] of records) values.set(dial, copy(record.to));
    return values;
  }

  function move(dial, to, duration, delay, easing, steps = 1) {
    const start = clock();
    const prior = records.get(dial);
    const queued =
      prior !== undefined && prior.start + prior.delay + prior.duration <= start + delay;
    const from = queued ? copy(prior.to) : current(dial);
    const before = queued ? prior : null;
    records.set(dial, { from, to: copy(to), start, delay, duration, easing, steps, before });
  }

  function liveDial(dial) {
    if (scene === null || !own(scene.dials, dial) || scene.dials[dial].live !== true) return null;
    return scene.dials[dial];
  }

  function count() {
    return scene === null ? Infinity : scene.steps.length;
  }

  function settledState() {
    return { sceneId, scene, step, values: copied(stored), live: { ...drawings }, owner };
  }

  function restore() {
    sceneId = target.sceneId;
    scene = target.scene;
    step = target.step;
    stored = copied(target.values);
    drawings = { ...target.live };
    records.clear();
    if (target.owner !== null) ownerRev += 1;
    owner = target.owner;
    latched = true;
  }

  function install(id, next, n, values) {
    sceneId = id;
    scene = next;
    step = n;
    stored = values;
    records.clear();
  }

  const OPS = {
    play({ step: n, moves }) {
      if (!Number.isInteger(n) || n <= step || n > count()) return "range";
      const jumped = scene === null ? [] : scene.steps.slice(step, n - 1).flat();
      const moving = scene === null ? [] : (moves ?? scene.steps[n - 1]);
      const targets = ends();
      for (const { dial, to } of [...jumped, ...moving]) targets.set(dial, copy(to));
      return {
        targets,
        starts: Object.fromEntries(jumped.map(({ dial, to }) => [dial, copy(to)])),
        apply() {
          for (const { dial, to } of jumped) {
            records.delete(dial);
            stored.set(dial, copy(to));
          }
          for (const m of moving) {
            move(m.dial, m.to, m.duration_ms, m.delay_ms ?? 0, m.easing, m.steps);
          }
          step = n;
        },
      };
    },
    show({ step: n }) {
      if (!Number.isInteger(n) || n < 0 || n > count()) return "range";
      const targets = snapshot(scene, n);
      return { targets, apply: () => install(sceneId, scene, n, copied(targets)) };
    },
    set({ dial, value, duration_ms, easing }) {
      const spec = liveDial(dial);
      if (spec === null || !shaped(spec.value, value)) return "invalid";
      if (!inRange(spec, value)) return "range";
      const targets = ends();
      targets.set(dial, copy(value));
      return { targets, apply: () => move(dial, value, duration_ms ?? 0, 0, easing ?? "default") };
    },
    hand({ dial }) {
      if (liveDial(dial) === null) return "invalid";
      if (owner !== null) return "owned";
      return {
        targets: ends(),
        apply() {
          owner = dial;
          ownerRev += 1;
        },
      };
    },
    take({ dial }) {
      if (owner === null || dial !== owner) return "invalid";
      return {
        targets: ends(),
        apply() {
          owner = null;
          ownerRev += 1;
        },
      };
    },
    draw({ additions }) {
      if (Object.keys(additions).some((id) => Object.hasOwn(drawings, id))) return "invalid";
      return {
        targets: ends(),
        apply() {
          drawings = { ...drawings, ...structuredClone(additions) };
        },
      };
    },
    clear({ id }) {
      if (!own(drawings, id)) return "invalid";
      return {
        targets: ends(),
        apply() {
          drawings = Object.fromEntries(Object.entries(drawings).filter(([key]) => key !== id));
        },
      };
    },
    transition(command) {
      const n = Object.hasOwn(command, "step") ? command.step : 0;
      if (n !== 0 && n !== 1) return "invalid";
      if (owner !== null) return "owned";
      const targets = snapshot(command.scene, n);
      return {
        targets,
        apply() {
          install(command.scene_id, command.scene, n, copied(targets));
          drawings = {};
        },
      };
    },
    load({ scene: next }) {
      if ((sceneId !== null && sceneId !== next.scene_id) || next.version <= version()) {
        return "invalid";
      }
      const n = Math.min(step, next.steps.length);
      const targets = snapshot(next, n);
      return { targets, apply: () => install(next.scene_id, next, n, copied(targets)) };
    },
  };

  function owned(targets) {
    if (owner === null) return false;
    const end = records.has(owner) ? records.get(owner).to : stored.get(owner);
    return !targets.has(owner) || !same(targets.get(owner), end);
  }

  return {
    attach(next) {
      epoch = next;
    },
    sync() {
      latched = false;
    },
    fire(stamp, command) {
      if (stamp !== null) {
        if (stamp.epoch !== epoch) return result("dropped", "stale_epoch");
        if (latched || stamp.scene_id !== sceneId || stamp.revision !== revision) {
          return result("dropped", "stale_revision");
        }
      }
      if (!own(OPS, command.op)) return result("dropped", "invalid");
      const plan = OPS[command.op](command);
      if (typeof plan === "string") return result("dropped", plan);
      if (owned(plan.targets)) return result("dropped", "owned");
      const reason = check(plain(plan.targets), { ...command, starts: plan.starts ?? {} });
      if (reason !== null) {
        restore();
        if (stamp === null) revision += 1;
        return result("failed", reason);
      }
      plan.apply();
      if (stamp !== null) revision += 1;
      if (settle() && pausedAt === null) target = settledState();
      return result("fired", null);
    },
    fail(reason) {
      restore();
      revision += 1;
      return result("failed", reason);
    },
    values() {
      settle();
      return present(current);
    },
    position,
    handed() {
      if (owner === null) return null;
      settle();
      return { dial: owner, owner_rev: ownerRev, pending: records.has(owner) };
    },
    live() {
      return structuredClone(drawings);
    },
    drag(dial, value, rev) {
      settle();
      if (owner === null || dial !== owner || rev !== ownerRev || records.has(dial)) return false;
      const spec = liveDial(dial);
      if (spec === null || !shaped(spec.value, value) || !inRange(spec, value)) return false;
      const values = present((name) => (name === dial ? copy(value) : current(name)));
      if (check(values, { op: "drag", dial, value }) !== null) return false;
      stored.set(dial, copy(value));
      return true;
    },
    pause() {
      pausedAt ??= now();
    },
    resume() {
      if (pausedAt === null) return;
      pausedTotal += now() - pausedAt;
      pausedAt = null;
    },
    checkpoint() {
      if (!settle()) return null;
      target = settledState();
      return {
        ...position(),
        dials: plain(stored),
        live: structuredClone(drawings),
        handed: owner,
        owner_rev: ownerRev,
      };
    },
  };
}
