import { BLOCKS, drawLabels, drawObjects, ghostSources } from "./blocks.mjs";
import { frameLayout } from "./camera.mjs";
import { createCheck } from "./check.mjs";
import { compileScene } from "./compile.mjs";
import { easer } from "./ease.mjs";
import { Budget, evaluate, iterate } from "./evaluate.mjs";
import { canonical, createGlyphCache } from "./glyphs.mjs";
import { labelInputs, mixLabels } from "./labels.mjs";
import { attached, layoutScene, mixLayout } from "./layout.mjs";
import { fitDuration, scaled, swell } from "./motions.mjs";
import { layoutReport } from "./report.mjs";
import { createBook } from "./state.mjs";
import { SurfaceFailure } from "./surface.mjs";

const BLANK = { board: "full", objects: [] };
const EM = 1000;

function key(sceneId, version) {
  return `${version}:${sceneId}`;
}

function fits(timing) {
  return (
    timing !== null &&
    typeof timing === "object" &&
    Number.isFinite(timing.audio_ms) &&
    timing.audio_ms > 0
  );
}

export function createRuntime({
  surface,
  clock,
  typeset,
  theme,
  labels,
  libs,
  blocks = BLOCKS,
  checker = createCheck,
}) {
  const curve = easer(theme);
  const manual = typeof clock.advance === "function";
  const scenes = new Map();
  const glyphs = createGlyphCache(typeset);
  const kit = { theme, glyphs, evaluate, iterate, Budget, libs };
  let held = new Set();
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
  let flourishes = [];
  let pausedAt = null;
  let pausedTotal = 0;
  let screen = {};
  let owed = false;
  let quiet = false;

  function time() {
    return (pausedAt ?? clock.now()) - pausedTotal;
  }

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
      const entering = Object.hasOwn(command, "entry");
      const judge = checkOf(entering ? command.entry : current());
      return judge(values, { ...command, from: entering ? null : screen });
    },
  });

  function judged(scene) {
    return checker({
      compiled: scene === null ? { dials: {} } : scene.compiled,
      objects: scene === null ? {} : scene.objects,
      theme,
      evaluate,
      layout(values, command) {
        const laid = laidOut(scene, values, liveAfter(command));
        if (laid.reason !== null) {
          failure = laid.failed;
          return laid.reason;
        }
        end = laid;
        return null;
      },
      note(detail) {
        failure = detail;
      },
    });
  }

  const blank = judged(null);

  function checkOf(scene) {
    return scene === null ? blank : scene.check;
  }

  function sample() {
    least = 1;
    weight = 1;
    running = 0;
    const values = book.values();
    const at = time();
    flourishes = flourishes.filter((each) => at < each.start + each.duration_ms);
    const still = running === 0;
    return { values, progress: least, weight, still, settled: still && flourishes.length === 0 };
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

  function measure(object, values) {
    return blocks[object.kind].measure(object, { ...kit, values });
  }

  function scoped(scene) {
    const traces = scene === null ? {} : scene.traces;
    return (values) =>
      Object.fromEntries(
        Object.entries(values).filter(
          ([name]) => !name.includes(".") && !Object.hasOwn(traces, name),
        ),
      );
  }

  function additions(live) {
    return Object.entries(live).map(([name, addition]) => ({
      ...addition,
      name,
      settings: addition.settings ?? {},
    }));
  }

  function crashed(detail) {
    return { failed: `runtime: ${detail}`, reason: "runtime" };
  }

  // Attached objects take their boxes from what they drew at this frame, and labels are solved or
  // mixed against those boxes, so a label follows its subject rather than the subject's endpoints.
  function composed(scene, values, live, layout, lettered) {
    const data = scene === null ? BLANK : scene.data;
    const objects = [...data.objects, ...additions(live)];
    const drawn = drawObjects({
      objects,
      values,
      traces: scene === null ? {} : scene.traces,
      scope: scoped(scene),
      boxes: layout.objects.map((object) => [object.name, object.box]),
      ghosts: scene === null ? {} : scene.ghosts,
      kit,
      blocks,
    });
    if (Object.hasOwn(drawn, "error")) return crashed(drawn.error);
    const placed = attached(layout, drawn.boxes);
    const solved = lettered(placed);
    const named = drawLabels({ objects, labels: solved, values, kit, blocks });
    if (Object.hasOwn(named, "error")) return crashed(named.error);
    const regions = new Map(layout.objects.map((object) => [object.name, object.region]));
    return {
      ...attached(placed, named.boxes),
      parts: drawn.parts.map((part) => ({ ...part, region: regions.get(part.owner) })),
      labels: solved,
      positions: drawn.positions,
      computed: drawn.dials,
      records: [...drawn.records, ...named.records],
      reason: layout.failed === null ? null : "layout",
    };
  }

  function laidOut(scene, values, live) {
    const data = scene === null ? BLANK : scene.data;
    const dials = lists(values, scene);
    const layout = frameLayout({
      layout: layoutScene({ scene: data, values: dials, live, theme, measure }),
      values: dials,
      theme,
    });
    return composed(scene, values, live, layout, (placed) =>
      solved(
        scene,
        values,
        live,
        labelInputs({ scene: data, live, values, layout: placed, extent }),
      ),
    );
  }

  function rollback(reason) {
    book.fail(reason);
    owed = true;
    flourishes = [];
    end = laidOut(current(), book.values(), book.live());
    dirty = true;
    return end;
  }

  function broken(detail) {
    failure = detail;
    return rollback("runtime");
  }

  function shown(now) {
    if (now.still) return end;
    const base = mixLayout(start, end, now.weight);
    const mixed = composed(current(), now.values, book.live(), base, (placed) =>
      mixLabels(start.labels, end.labels, now.weight, placed.objects),
    );
    return mixed.reason === "runtime" ? broken(mixed.failed) : mixed;
  }

  function swollen({ objects, records }) {
    const at = time();
    const boxes = new Map(objects.map((object) => [object.name, object.box]));
    const swells = flourishes
      .filter(({ target }) => boxes.has(target))
      .map(({ target, start: from, duration_ms, easing }) => {
        const { x, y, w, h } = boxes.get(target);
        const s = swell(curve(easing, (at - from) / duration_ms));
        return { prefix: `${target}:`, centre: [x + w / 2, y + h / 2], s };
      });
    if (swells.length === 0) return records;
    return records.map(({ id, record }) => ({
      id,
      record: swells.reduce(
        (each, { prefix, centre, s }) => (id.startsWith(prefix) ? scaled(each, centre, s) : each),
        record,
      ),
    }));
  }

  // A put the surface refuses leaves the ids put before it held, so the restored paint drops them.
  function paint(records) {
    const next = new Set();
    for (const { id, record } of records) {
      held.add(id);
      surface.put(id, record);
      next.add(id);
    }
    for (const id of held) if (!next.has(id)) surface.drop(id);
    held = next;
  }

  function report(failed = null) {
    const now = sample();
    const scene = current();
    const layout = shown(now);
    return layoutReport({
      step: book.position().step,
      progress: now.progress,
      settled: now.settled,
      dials: { ...lists(now.values, scene), ...layout.computed },
      layout,
      blank: scene === null,
      failed,
    });
  }

  function emit(checkpoint) {
    for (const callback of listeners) callback(checkpoint);
  }

  function frame() {
    if (paused) return;
    let now = sample();
    if (now.settled && !moving && !dirty) return;
    if (!now.still) {
      const reason = checkOf(current())(now.values, { op: "frame" });
      if (reason !== null) rollback(reason);
    }
    if (!owed) {
      try {
        paint(swollen(shown(now)));
      } catch (error) {
        if (!(error instanceof SurfaceFailure)) throw error;
        broken(`runtime: ${error.message}`);
      }
    }
    if (owed) {
      now = sample();
      paint(swollen(shown(now)));
    }
    surface.present();
    dirty = false;
    moving = !now.settled;
    if (now.settled && !quiet) emit(book.checkpoint());
    owed = false;
    quiet = false;
  }

  function announced(run) {
    const result = run();
    if (owed) {
      owed = false;
      quiet = true;
      emit(book.checkpoint());
    }
    return result;
  }

  function dropped(reason) {
    return { outcome: "dropped", reason, position: book.position(), report: null };
  }

  function done() {
    return { outcome: "fired", reason: null, position: book.position(), report: report() };
  }

  function fire(stamp, command, installed = () => {}) {
    const before = shown(sample());
    screen = sample().values;
    const result = book.fire(stamp, command);
    if (result.outcome === "dropped") return { ...result, report: null };
    dirty = true;
    if (result.outcome === "fired") {
      quiet = false;
      installed();
      // Only a command that starts a motion restarts the weight at 0, so only then is the frame
      // shown before it a continuous start.
      if (sample().weight === 0) start = before;
    } else {
      owed = true;
      flourishes = [];
      end = laidOut(current(), book.values(), book.live());
    }
    const failed = ["layout", "runtime"].includes(result.reason) ? failure : result.reason;
    return { ...result, report: report(failed) };
  }

  function fireScene(scene, stamp, command) {
    const result = compileScene(scene, theme);
    if (!result.ok) return dropped("invalid");
    const objects = Object.values(result.objects);
    if (objects.some((object) => !Object.hasOwn(blocks, object.kind))) return dropped("invalid");
    const typed = objects.flatMap((object) => {
      if (object.kind === "math") return [glyphs.get(object.settings.value.tree)];
      const text = object.kind === "label" ? object.settings.value : object.settings.label;
      return text === undefined ? [] : [glyphs.get({ label: text.text })];
    });
    if (typed.some((each) => Object.hasOwn(each, "error"))) return dropped("invalid");
    const entry = { ...result, ghosts: ghostSources(result.data) };
    entry.check = judged(entry);
    return fire(stamp, { ...command(result.compiled), entry }, () => {
      flourishes = [];
      scenes.set(key(scene.scene_id, scene.version), entry);
    });
  }

  const commands = {
    load: ({ scene }, stamp) =>
      fireScene(scene, stamp, (compiled) => ({ op: "load", scene: compiled })),
    show: ({ step }, stamp) =>
      fire(stamp, { op: "show", step }, () => {
        flourishes = [];
      }),
    play({ step, timing = null }, stamp) {
      if (timing !== null && !fits(timing)) return dropped("invalid");
      const scene = current();
      const known =
        scene !== null &&
        Number.isInteger(step) &&
        step >= 1 &&
        step <= scene.compiled.steps.length;
      if (!known) return fire(stamp, { op: "play", step });
      const planned = scene.timed(step, timing);
      return fire(stamp, { op: "play", step, moves: planned.moves }, () => {
        const at = time();
        for (const { target, delay_ms, duration_ms, easing } of planned.flourishes) {
          flourishes.push({ target, start: at + delay_ms, duration_ms, easing });
        }
      });
    },
    set({ dial, value, timing = null }, stamp) {
      if (timing !== null && !fits(timing)) return dropped("invalid");
      const scene = current();
      const turn = scene !== null && Object.hasOwn(scene.turns, dial) ? scene.turns[dial] : null;
      const base = { fit: "clause", duration_s: turn === null ? 0 : turn.duration_s };
      return fire(stamp, {
        op: "set",
        dial,
        value,
        duration_ms: fitDuration(base, timing, theme.speed),
        easing: turn === null ? "default" : turn.easing,
      });
    },
    hand: ({ dial }, stamp) => fire(stamp, { op: "hand", dial }),
    take: ({ dial }, stamp) => fire(stamp, { op: "take", dial }),
    draw({ additions }, stamp) {
      const kinds = Object.values(additions).map((addition) => addition.kind);
      if (!kinds.every((kind) => Object.hasOwn(blocks, kind))) return dropped("invalid");
      return fire(stamp, { op: "draw", additions });
    },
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
    return announced(() => commands[op](args, stamp));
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
      pausedAt ??= clock.now();
      book.pause();
    },
    resume() {
      paused = false;
      if (pausedAt !== null) pausedTotal += clock.now() - pausedAt;
      pausedAt = null;
      book.resume();
    },
    probe: () => announced(() => report()),
    command,
    onCheckpoint(callback) {
      listeners.push(callback);
    },
  };
}
