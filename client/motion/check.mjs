import { loads, tally } from "./data.mjs";
import { swarm } from "./particles.mjs";
import { tangentStep } from "./descent.mjs";
import { Budget, iterate } from "./evaluate.mjs";

function same(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b)) return a === b;
  return a.length === b.length && a.every((item, i) => item === b[i]);
}

function names(tree, found = new Set()) {
  if (Array.isArray(tree)) {
    for (const item of tree) names(item, found);
  } else if (tree !== null && typeof tree === "object") {
    if (tree.kind === "name") found.add(tree.id);
    else for (const value of Object.values(tree)) names(value, found);
  }
  return found;
}

function between(from, to, f) {
  if (!Array.isArray(to)) return from + (to - from) * f;
  return to.map((each, i) => from[i] + (each - from[i]) * f);
}

function moving(command) {
  if (command.op === "play") return (command.moves ?? []).map((move) => move.dial);
  if (command.op === "set" && command.duration_ms > 0) return [command.dial];
  return [];
}

export function createCheck({ compiled, objects, theme, evaluate, layout, note = () => {} }) {
  const { caps } = theme;
  const count = theme.geometry.motion_samples;
  const fractions = Array.from({ length: count }, (_, i) => (i + 1) / (count + 1));
  const members = Object.values(objects);
  const iterates = members.filter((object) => object.kind === "iterate");
  const reads = new Map();

  function readsOf(object) {
    if (reads.has(object.name)) return reads.get(object.name);
    const found = { dials: new Set(), lists: new Set() };
    reads.set(object.name, found);
    for (const value of Object.values(object.settings)) {
      const used =
        value.kind === "expr" ? names(value.tree) : value.kind === "ref" ? [value.name] : [];
      for (const name of used) {
        if (Object.hasOwn(compiled.dials, name)) found.dials.add(name);
        if (!Object.hasOwn(objects, name) || name === object.name) continue;
        const inner = readsOf(objects[name]);
        for (const dial of inner.dials) found.dials.add(dial);
        for (const list of inner.lists) found.lists.add(list);
        if (objects[name].kind === "iterate") found.lists.add(name);
      }
    }
    return found;
  }

  const dependents = new Map();
  for (const object of members) {
    for (const dial of readsOf(object).dials) {
      if (!dependents.has(dial)) dependents.set(dial, new Set());
      dependents.get(dial).add(object);
    }
  }

  function number(tree, env) {
    const value = evaluate(tree, env, new Budget(caps.work));
    if (Object.hasOwn(value, "error")) return value;
    return typeof value === "number" ? value : { error: "type" };
  }

  function curve(plotted, x, env) {
    return number(plotted.settings.value.tree, { ...env, x });
  }

  function sequence(object, env, values) {
    const { from, next, count: total } = object.settings;
    const n = total.kind === "ref" ? Math.floor(values[total.name]) : total.value;
    if (n > caps.iterate_count) return { error: "cap" };
    return iterate(from.value, next.tree, n, env, new Budget(caps.work), next.params[0]);
  }

  const rules = {
    plot(object, env) {
      const range = objects[object.settings.on.name].settings;
      const span = Object.hasOwn(object.settings, "x") ? object.settings.x : range.x;
      for (let i = 0; i < caps.curve_samples; i += 1) {
        const x = span.low + ((span.high - span.low) * i) / (caps.curve_samples - 1);
        const y = curve(object, x, env);
        if (typeof y !== "number") return y.error;
      }
      return null;
    },
    point(object, env) {
      if (objects[object.settings.on.name].kind === "axes") {
        const at = evaluate(object.settings.at.tree, env, new Budget(caps.work));
        return Array.isArray(at) && at.length === 2 ? null : "type";
      }
      const x = number(object.settings.at.tree, env);
      if (typeof x !== "number") return x.error;
      const y = curve(objects[object.settings.on.name], x, env);
      return typeof y === "number" ? null : y.error;
    },
    body(object, env) {
      if (objects[object.settings.on.name].kind !== "number_line") return rules.point(object, env);
      const x = number(object.settings.at.tree, env);
      return typeof x === "number" ? null : x.error;
    },
    tangent(object, env) {
      const touching = objects[object.settings.at.name];
      const x = number(touching.settings.at.tree, env);
      if (typeof x !== "number") return x.error;
      const h = tangentStep(x);
      for (const each of [x, x + h, x - h]) {
        const y = curve(objects[object.settings.of.name], each, env);
        if (typeof y !== "number") return y.error;
      }
      return null;
    },
    containers(object, env) {
      const capacity = object.settings.capacity.value;
      const level = number(object.settings.level.tree, env);
      if (typeof level !== "number") return level.error;
      return capacity > 0 && level >= 0 && level <= capacity ? null : "level";
    },
    pictogram(object, env) {
      const counts = evaluate(object.settings.counts.tree, env, new Budget(caps.work));
      return tally(object, counts) === null ? "icons" : null;
    },
    balance(object, env) {
      const read = (tree) => evaluate(tree, env, new Budget(caps.work));
      return loads(object, read) === null ? "boxes" : null;
    },
    particle_box(object, env) {
      const counts = evaluate(object.settings.counts.tree, env, new Budget(caps.work));
      return swarm(object, counts) === null ? "dots" : null;
    },
  };

  function evaluated(object, env) {
    for (const value of Object.values(object.settings)) {
      if (value.kind !== "expr" || value.params.length > 0) continue;
      const result = evaluate(value.tree, env, new Budget(caps.work));
      if (Object.hasOwn(result, "error")) return result.error;
      if (Array.isArray(result) && result.length > caps.list_length) return "cap";
    }
    return Object.hasOwn(rules, object.kind) ? rules[object.kind](object, env) : null;
  }

  function failing(values, dials, where) {
    const chosen = new Set(dials === null ? members : []);
    for (const dial of dials ?? []) {
      for (const object of dependents.get(dial) ?? []) chosen.add(object);
    }
    if (chosen.size === 0) return null;
    const needed = new Set();
    for (const object of chosen) {
      for (const list of readsOf(object).lists) needed.add(list);
      if (object.kind === "iterate") needed.add(object.name);
    }
    const env = Object.fromEntries(Object.entries(values).filter(([name]) => !name.includes(".")));
    const broken = (object, kind) => {
      note(`runtime: ${object.name} fails (${kind}) ${where}`);
      return "runtime";
    };
    for (const object of iterates.filter((each) => needed.has(each.name))) {
      const list = sequence(object, env, values);
      if (!Array.isArray(list)) return broken(object, list.error);
      env[object.name] = list;
    }
    for (const object of chosen) {
      if (object.kind === "iterate") continue;
      const kind = evaluated(object, env);
      if (kind !== null) return broken(object, kind);
    }
    return null;
  }

  function changed(values, command) {
    if (command.op === "drag") return [command.dial];
    if (command.op === "frame" || command.from === null) return null;
    return Object.keys(values).filter((dial) => !same(values[dial], command.from[dial]));
  }

  return function check(values, command) {
    const reason = failing(values, changed(values, command), "at the joint dial values");
    if (reason !== null || command.op === "frame") return reason;
    const dials = moving(command);
    if (dials.length > 0) {
      const begin = { ...command.from, ...command.starts };
      for (const f of fractions) {
        const along = { ...values };
        for (const dial of dials) along[dial] = between(begin[dial], values[dial], f);
        const crossed = failing(along, dials, "along the motion");
        if (crossed !== null) return crossed;
      }
    }
    return layout(values, command);
  };
}
