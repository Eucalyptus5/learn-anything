import { frameLayout } from "./camera.mjs";
import { compileScene } from "./compile.mjs";
import { easer } from "./ease.mjs";
import { canonical, createGlyphCache } from "./glyphs.mjs";
import { labelInputs, mixLabels } from "./labels.mjs";
import { layoutScene, mixLayout } from "./layout.mjs";
import { layoutReport } from "./report.mjs";
import { createBook } from "./state.mjs";

const BLANK = { board: "full", objects: [] };
const EM = 1000;

function key(sceneId, version) {
  return `${version}:${sceneId}`;
}

export function createRuntime({ surface, clock, typeset, theme, measure, labels }) {
  const curve = easer(theme);
  const manual = typeof clock.advance === "function";
  const scenes = new Map();
  const glyphs = createGlyphCache(typeset);
  const listeners = [];
  const solutions = new Map();
  let least = 1;
  let weight = 1;
  let running = 0;
  let paused = false;
  let dirty = false;
  let moving = false;
  let failure = null;
  let start = null;
  let end = null;

  // The book hides its records, so progress and settled come from values() easing each one once,
  // and the end of every motion comes from the targets its check is handed.
  const book = createBook({
    now: () => clock.now(),
    ease(name, p) {
      running += 1;
      least = Math.min(least, p);
      const eased = curve(name, p);
      weight = Math.min(weight, eased);
      return eased;
    },
    check(values, command) {
      const laid = laidOut(command.entry ?? current(), values, liveAfter(command));
      if (laid.failed !== null) {
        failure = laid.failed;
        return "layout";
      }
      end = laid;
      return null;
    },
  });

  function sample() {
    least = 1;
    weight = 1;
    running = 0;
    const values = book.values();
    return { values, progress: least, weight, settled: running === 0 };
  }

  function current() {
    const { scene_id, version } = book.position();
    return scenes.get(key(scene_id, version)) ?? null;
  }

  function lists(values, scene) {
    const dials = { ...values };
    for (const [name, trace] of Object.entries(scene === null ? {} : scene.traces)) {
      const at = Math.min(Math.max(Math.floor(dials[name]), 0), trace.length - 1);
      dials[name] = [...trace[at]];
    }
    return dials;
  }

  function liveAfter(command) {
    if (command.op === "transition") return {};
    const live = book.live();
    if (command.op === "draw") return { ...live, ...command.additions };
    if (command.op === "clear") delete live[command.id];
    return live;
  }

  function extent(text) {
    const result = glyphs.get({ label: text });
    if (Object.hasOwn(result, "error")) return null;
    const size = theme.text.body;
    return { size, w: (result.width * size) / EM, h: ((result.height + result.depth) * size) / EM };
  }

  function solved(scene, values, live, { items, obstacles }) {
    if (items.length === 0) return [];
    const position = scene === null ? null : key(scene.compiled.scene_id, scene.compiled.version);
    const endpoint = canonical([position, values, live]);
    if (!solutions.has(endpoint)) solutions.set(endpoint, labels.solve(items, obstacles));
    return solutions.get(endpoint);
  }

  function laidOut(scene, values, live) {
    const data = scene === null ? BLANK : scene.data;
    const dials = lists(values, scene);
    const layout = frameLayout({
      layout: layoutScene({ scene: data, values: dials, live, theme, measure }),
      values: dials,
      theme,
    });
    const inputs = labelInputs({ scene: data, live, layout, extent });
    return { ...layout, labels: solved(scene, values, live, inputs) };
  }

  function shown(now) {
    if (now.settled) return end;
    const layout = mixLayout(start, end, now.weight);
    return { ...layout, labels: mixLabels(start.labels, end.labels, now.weight, layout.objects) };
  }

  function report(failed = null) {
    const now = sample();
    const scene = current();
    return layoutReport({
      step: book.position().step,
      progress: now.progress,
      settled: now.settled,
      dials: lists(now.values, scene),
      layout: shown(now),
      blank: scene === null,
      failed,
    });
  }

  function emit(checkpoint) {
    for (const callback of listeners) callback(checkpoint);
  }

  function frame() {
    if (paused) return;
    const { settled } = sample();
    if (settled && !moving && !dirty) return;
    surface.present();
    dirty = false;
    moving = !settled;
    if (settled) emit(book.checkpoint());
  }

  function dropped(reason) {
    return { outcome: "dropped", reason, position: book.position(), report: null };
  }

  function done() {
    return { outcome: "fired", reason: null, position: book.position(), report: report() };
  }

  function fire(stamp, command, installed = () => {}) {
    const before = shown(sample());
    const result = book.fire(stamp, command);
    if (result.outcome === "dropped") return { ...result, report: null };
    dirty = true;
    if (result.outcome === "fired") {
      installed();
      // Only a command that starts a motion restarts the weight at 0, so only then is the frame
      // shown before it a continuous start.
      if (sample().weight === 0) start = before;
    } else {
      end = laidOut(current(), book.values(), book.live());
    }
    return { ...result, report: report(result.reason === "layout" ? failure : result.reason) };
  }

  function fireScene(scene, stamp, command) {
    const result = compileScene(scene, theme);
    if (!result.ok) return dropped("invalid");
    const typed = Object.values(result.objects).flatMap((object) => {
      if (object.kind === "math") return [glyphs.get(object.settings.value.tree)];
      const text = object.kind === "label" ? object.settings.value : object.settings.label;
      return text === undefined ? [] : [glyphs.get({ label: text.text })];
    });
    if (typed.some((each) => Object.hasOwn(each, "error"))) return dropped("invalid");
    return fire(stamp, { ...command(result.compiled), entry: result }, () =>
      scenes.set(key(scene.scene_id, scene.version), result),
    );
  }

  const commands = {
    load: ({ scene }, stamp) =>
      fireScene(scene, stamp, (compiled) => ({ op: "load", scene: compiled })),
    show: ({ step }, stamp) => fire(stamp, { op: "show", step }),
    play: ({ step }, stamp) => fire(stamp, { op: "play", step }),
    set({ dial, value }, stamp) {
      const scene = current();
      const turn = scene !== null && Object.hasOwn(scene.turns, dial) ? scene.turns[dial] : null;
      return fire(stamp, {
        op: "set",
        dial,
        value,
        duration_ms: turn === null ? 0 : turn.duration_ms,
        easing: turn === null ? "default" : turn.easing,
      });
    },
    hand: ({ dial }, stamp) => fire(stamp, { op: "hand", dial }),
    take: ({ dial }, stamp) => fire(stamp, { op: "take", dial }),
    draw: ({ additions }, stamp) => fire(stamp, { op: "draw", additions }),
    clear: ({ id }, stamp) => fire(stamp, { op: "clear", id }),
    transition: (args, stamp) =>
      fireScene(args.scene, stamp, (compiled) => ({
        op: "transition",
        scene_id: args.scene.scene_id,
        scene: compiled,
        ...(Object.hasOwn(args, "step") ? { step: args.step } : {}),
      })),
    attach({ epoch }) {
      book.attach(epoch);
      return done();
    },
    sync() {
      book.sync();
      return done();
    },
    tick({ ms }) {
      if (!manual) return dropped("invalid");
      clock.advance(ms);
      return done();
    },
    probe: () => (manual ? done() : dropped("invalid")),
  };

  function command(op, args, stamp = null) {
    if (typeof op !== "string" || !Object.hasOwn(commands, op)) return dropped("invalid");
    return commands[op](args, stamp);
  }

  end = laidOut(null, {}, {});
  clock.onFrame(frame);

  return {
    load: (scene) => command("load", { scene }),
    show: (step) => command("show", { step }),
    play: (step, timing) => command("play", { step, timing }),
    set: (dial, value, timing) => command("set", { dial, value, timing }),
    hand: (dial) => command("hand", { dial }),
    take: (dial) => command("take", { dial }),
    draw: (additions) => command("draw", { additions }),
    clear: (id) => command("clear", { id }),
    transition: (scene, keep, ...step) =>
      command("transition", step.length === 0 ? { scene, keep } : { scene, keep, step: step[0] }),
    attach: (epoch) => command("attach", { epoch }),
    sync: () => command("sync", {}),
    pause() {
      paused = true;
      book.pause();
    },
    resume() {
      paused = false;
      book.resume();
    },
    probe: () => report(),
    command,
    onCheckpoint(callback) {
      listeners.push(callback);
    },
  };
}
