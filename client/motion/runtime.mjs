import { BLOCKS, drawLabels, drawObjects, ghostSources } from "./blocks.mjs";
import { frameLayout } from "./camera.mjs";
import { createCheck } from "./check.mjs";
import { compileScene } from "./compile.mjs";
import { easer } from "./ease.mjs";
import { Budget, evaluate, iterate } from "./evaluate.mjs";
import { canonical, createGlyphCache } from "./glyphs.mjs";
import { labelInputs, mixLabels, readings, rendered, subjects } from "./labels.mjs";
import { attached, layoutScene, mixLayout, placeDrawings, reached } from "./layout.mjs";
import { fitDuration, morphScene, scaled, swell, swellReach } from "./motions.mjs";
import { radius } from "./primitives.mjs";
import { layoutReport } from "./report.mjs";
import { createBook, snapshot } from "./state.mjs";
import { SurfaceFailure } from "./surface.mjs";

const BLANK = { board: "full", objects: [] };
const EM = 1000;
const NAME = /^[A-Za-z][A-Za-z0-9_]{0,31}$/;
const OFF_CENTRE = 0.05;

function plain(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function union(boxes) {
  const left = Math.min(...boxes.map((box) => box.x));
  const top = Math.min(...boxes.map((box) => box.y));
  const right = Math.max(...boxes.map((box) => box.x + box.w));
  const bottom = Math.max(...boxes.map((box) => box.y + box.h));
  return { x: left, y: top, w: right - left, h: bottom - top };
}

function within(inner, outer) {
  return (
    inner.x >= outer.x &&
    inner.y >= outer.y &&
    inner.x + inner.w <= outer.x + outer.w &&
    inner.y + inner.h <= outer.y + outer.h
  );
}

// A board's two halves share a cut that the shift carries along the axis they are laid out on,
// upright for a row and level for a stack, while a docked side region sits inside the stage's
// box, which is the whole board, so it moves with its members and the stage box stays.
export function moved(layout, { x, y }) {
  if (x === 0 && y === 0) return layout;
  const by = (box) => ({ ...box, x: box.x + x, y: box.y + y });
  const objects = layout.objects.map((object) => ({ ...object, box: by(object.box) }));
  const viewed = (regions) => ({
    ...layout,
    regions,
    objects,
    views: Object.fromEntries(regions.map(({ name, box }) => [name, box])),
  });
  const [one, two] = layout.regions;
  if (two === undefined) return viewed(layout.regions);
  const inner = within(two.box, one.box) ? two : within(one.box, two.box) ? one : null;
  if (inner !== null) {
    return viewed(
      layout.regions.map((region) =>
        region === inner ? { ...region, box: by(region.box) } : region,
      ),
    );
  }
  const stacked = one.box.y + one.box.h <= two.box.y || two.box.y + two.box.h <= one.box.y;
  const [axis, size, step] = stacked ? ["y", "h", y] : ["x", "w", x];
  const [first] = [...layout.regions].sort((a, b) => a.box[axis] - b.box[axis]);
  return viewed(
    layout.regions.map((region) => {
      const { box } = region;
      return region === first
        ? { ...region, box: { ...box, [size]: box[size] + step } }
        : { ...region, box: { ...box, [axis]: box[axis] + step, [size]: box[size] - step } };
    }),
  );
}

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
  const shifts = new Map();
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
  let change = null;
  let instant = null;

  function now() {
    return instant ?? clock.now();
  }

  function time() {
    return (pausedAt ?? now()) - pausedTotal;
  }

  // The book hides its records, so progress and settled come from values() easing each one once,
  // and the end of every motion comes from the targets its check is handed.
  const book = createBook({
    now,
    ease(name, p, steps) {
      running += 1;
      least = Math.min(least, p);
      const eased = curve(name, p, steps);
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
    if (change !== null && at >= change.start + change.duration_ms) change = null;
    const changing = change === null ? 1 : (at - change.start) / change.duration_ms;
    const still = running === 0;
    return {
      values,
      progress: Math.min(least, changing),
      weight,
      still,
      settled: still && flourishes.length === 0 && change === null,
    };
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

  // A label follows its region's zoom only while it still fits the region's padded width, so a long
  // caption on a small block is not drawn wider than the frame.
  function extent(text, zoom = 1, room = Infinity) {
    const result = glyphs.get({ label: text });
    if (Object.hasOwn(result, "error")) return null;
    const natural = (result.width * theme.text.body) / EM;
    const size = theme.text.body * Math.max(1, Math.min(zoom, room / natural));
    return { size, w: (result.width * size) / EM, h: ((result.height + result.depth) * size) / EM };
  }

  function solved(scene, values, live, { items, obstacles, lines }) {
    if (items.length === 0) return [];
    const position = scene === null ? null : key(scene.compiled.scene_id, scene.compiled.version);
    const endpoint = canonical([position, values, live]);
    if (!solutions.has(endpoint)) solutions.set(endpoint, labels.solve(items, obstacles, lines));
    return solutions.get(endpoint);
  }

  function measuring(scene) {
    const traces = scene === null ? {} : scene.traces;
    const dials = scene === null ? {} : scene.compiled.dials;
    const plans = scene === null ? [] : scene.data.steps.flatMap((step) => step.stages.flat());
    const pulsed = new Set(plans.filter((plan) => plan.flourish).flatMap((plan) => plan.targets));
    return (object, values) => {
      const size = blocks[object.kind].measure(object, { ...kit, values, traces, dials });
      return pulsed.has(object.name) ? { ...size, reach: swellReach(size) } : size;
    };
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
  // Labels are paired by the text rendered at the endpoint they were solved at, which mid-motion is
  // the end, and a prose line's slots read the same endpoint through the kit's ends; a live label
  // is drawn reading this frame.
  function composed(scene, values, live, layout, lettered, at = null) {
    const data = scene === null ? BLANK : scene.data;
    const objects = [...data.objects, ...additions(live)];
    const areas = new Map(layout.regions.map(({ name, box }) => [name, box]));
    const zooms = new Map(
      layout.objects.map(({ name, region }) => [
        name,
        Object.hasOwn(live, name) ? 1 : Math.max(layout.scales[region], 1),
      ]),
    );
    // A caption's room is laid in layout's units, so it is scaled into the frame its owner is in.
    const kept = new Map(
      layout.objects
        .filter(({ kind }) => blocks[kind].attach === null)
        .map(({ name, region, box, caption }) => {
          const scale = layout.scales[region];
          const room =
            caption === undefined
              ? undefined
              : {
                  x: box.x - caption.over * scale,
                  y: box.y + box.h,
                  w: box.w + 2 * caption.over * scale,
                  h: caption.below * scale,
                };
          return [name, { region, box, caption: room }];
        }),
    );
    const drawn = drawObjects({
      objects,
      values,
      traces: scene === null ? {} : scene.traces,
      scope: scoped(scene),
      boxes: layout.objects.map((object) => [object.name, object.box]),
      ghosts: scene === null ? {} : scene.ghosts,
      custom: data.custom ?? [],
      kit: {
        ...kit,
        ...(at === null ? {} : { ends: at.values }),
        dials: scene === null ? {} : scene.compiled.dials,
        areas,
        zooms,
        kept,
      },
      blocks,
    });
    if (Object.hasOwn(drawn, "error")) return crashed(drawn.error);
    const placed = attached(layout, drawn.boxes);
    const frame = readings(objects, drawn.dials);
    const endpoint = at ?? { computed: frame, values };
    const solved = lettered(placed, drawn.positions, endpoint.computed);
    // An axes' marks and a field's place are for the label solver alone, and named axes' legend
    // rows for their plots; the report carries where things are.
    const { marks, places, legends, ...positions } = drawn.positions;
    const anchors = subjects(placed.objects, drawn.positions);
    const named = drawLabels({
      objects,
      labels: solved,
      subjects: anchors,
      values,
      computed: frame,
      endpoint,
      kit,
      blocks,
    });
    if (Object.hasOwn(named, "error")) return crashed(named.error);
    const regions = new Map(layout.objects.map((object) => [object.name, object.region]));
    return {
      ...attached(placed, named.boxes),
      parts: drawn.parts.map((part) => ({ ...part, region: regions.get(part.owner) })),
      labels: solved,
      subjects: anchors,
      positions,
      computed: drawn.dials,
      endpoint,
      records: [...drawn.records, ...named.records],
      reason: layout.failed === null ? null : "layout",
    };
  }

  function framedAt(scene, values, live, shift) {
    const data = scene === null ? BLANK : scene.data;
    const dials = lists(values, scene);
    const arranged = layoutScene({
      scene: data,
      values: dials,
      live,
      theme,
      measure: measuring(scene),
      extent,
    });
    const moves = scene === null ? [] : scene.compiled.steps.flat();
    const framed = frameLayout({
      layout: arranged,
      values: dials,
      theme,
      objects: data.objects,
      board: data.board,
      zooming: moves.some(({ dial }) => dial.endsWith(".zoom")),
    });
    return placeDrawings(framed.whole ? moved(framed, shift) : framed, theme);
  }

  function inked(record) {
    if (record.opacity <= 0) return [];
    if (record.kind === "stroke" && record.progress > 0) return record.points;
    if (record.kind === "fill") return record.points;
    if (record.kind === "glyph") {
      const numbers = record.d.match(/-?\d*\.?\d+(?:e-?\d+)?/g)?.map(Number) ?? [];
      const points = [];
      for (let i = 0; i + 1 < numbers.length; i += 2) {
        const [x, y] = [numbers[i], numbers[i + 1]];
        points.push([record.x + record.scale * x, record.y + record.scale * y]);
      }
      return points;
    }
    if (record.kind !== "dot") return [];
    const r = radius(record.size, theme);
    const [x, y] = record.at;
    return [
      [x - r, y - r],
      [x + r, y + r],
    ];
  }

  // Labels and notes the solver places past the boxes the camera frames can leave what a scene
  // draws off the frame's middle, so a scene whose ink sits more than a twentieth of the frame away
  // is moved until it is centred. The shift is read once per scene from its last step and so holds
  // still from step to step; a live addition never moves it. Labels are solved again at each shift
  // tried and may land elsewhere, so the shift kept is the one leaving ink nearest the middle. A
  // part frame centres its own part and takes no shift, so when the last step frames a part no
  // shift tried moves the ink, and the scene takes none at any step, its whole steps included.
  function centring(scene) {
    const none = { x: 0, y: 0 };
    if (scene === null) return none;
    const id = key(scene.compiled.scene_id, scene.compiled.version);
    if (!shifts.has(id)) shifts.set(id, centred(scene) ?? none);
    return shifts.get(id);
  }

  function offset(scene, values, shift) {
    const layout = framedAt(scene, values, {}, shift);
    if (layout.unplaced !== null) return null;
    // Solved apart from the cache, which keys a solution by its endpoint and not by the frame.
    const fresh = ({ items, obstacles, lines }) =>
      items.length === 0 ? [] : labels.solve(items, obstacles, lines);
    const last = composed(scene, values, {}, layout, lettering(scene, values, {}, layout, fresh));
    if (last.reason === "runtime") return null;
    const points = last.records.flatMap(({ record }) => inked(record));
    if (points.length === 0) return null;
    const frame = union(layout.regions.map(({ box }) => box));
    const ink = union(points.map(([x, y]) => ({ x, y, w: 0, h: 0 })));
    return {
      x: frame.x + frame.w / 2 - (ink.x + ink.w / 2),
      y: frame.y + frame.h / 2 - (ink.y + ink.h / 2),
    };
  }

  function centred(scene) {
    if (scene.compiled.steps.flat().some(({ dial }) => dial.endsWith(".zoom"))) return null;
    const values = Object.fromEntries(snapshot(scene.compiled, scene.compiled.steps.length));
    const { width, height } = theme.stage;
    const away = ({ x, y }) => Math.max(Math.abs(x) / width, Math.abs(y) / height);
    let shift = { x: 0, y: 0 };
    let off = offset(scene, values, shift);
    if (off === null || away(off) <= OFF_CENTRE) return null;
    const { regions, objects, scales } = framedAt(scene, values, {}, shift);
    const board = union(regions.map(({ box }) => box));
    const held = union(
      objects.map(({ box, reach, region }) => {
        if (reach === undefined) return box;
        const sides = Object.entries(reach).map(([side, size]) => [side, size * scales[region]]);
        return reached(box, Object.fromEntries(sides));
      }),
    );
    // The camera keeps content in its region and so must the shift, or the look check refuses it.
    const bounded = (at, low, high) => Math.min(Math.max(at, low), high);
    let best = { shift, off };
    for (let pass = 0; pass < 2; pass += 1) {
      shift = {
        x: bounded(shift.x + off.x, board.x - held.x, board.x + board.w - held.x - held.w),
        y: bounded(shift.y + off.y, board.y - held.y, board.y + board.h - held.y - held.h),
      };
      off = offset(scene, values, shift);
      if (off === null) break;
      if (away(off) < away(best.off)) best = { shift, off };
    }
    return best.shift;
  }

  function lettering(scene, values, live, layout, solve) {
    const data = scene === null ? BLANK : scene.data;
    const pad = theme.spacing[3];
    const fits = new Map(
      layout.regions.map(({ name, box }) => [
        name,
        { zoom: Math.max(layout.scales[name], 1), room: box.w - 2 * pad },
      ]),
    );
    return (placed, positions, computed) =>
      solve(
        labelInputs({
          scene: data,
          live,
          values,
          computed,
          layout: placed,
          positions,
          extent: (text, region) => {
            if (region === null) return extent(text);
            const { zoom, room } = fits.get(region);
            return extent(text, zoom, room);
          },
        }),
      );
  }

  function laidOut(scene, values, live) {
    const layout = framedAt(scene, values, live, centring(scene));
    if (layout.unplaced !== null) return { failed: layout.unplaced, reason: "layout" };
    const solve = (inputs) => solved(scene, values, live, inputs);
    return composed(scene, values, live, layout, lettering(scene, values, live, layout, solve));
  }

  function rollback(reason) {
    book.fail(reason);
    owed = true;
    flourishes = [];
    change = null;
    end = laidOut(current(), book.values(), book.live());
    dirty = true;
    return end;
  }

  function broken(detail) {
    failure = detail;
    return rollback("runtime");
  }

  // The least progress among a step's motions stays 0 until its last group starts, so a view that
  // glides out for a part arriving earlier follows that part's own visibility instead.
  function leading(now) {
    const arriving = end.shown.filter((name) => !start.shown.includes(name));
    if ((start.whole && end.whole) || arriving.length === 0) return now.weight;
    const held = (value) => Math.min(Math.max(value ?? 1, 0), 1);
    return Math.max(
      ...arriving.map((name) =>
        Math.min(held(now.values[`${name}.opacity`]), held(now.values[`${name}.drawn`])),
      ),
    );
  }

  function shown(now) {
    if (now.still) return end;
    const weight = leading(now);
    const base = mixLayout(start, end, weight);
    const boxed = (found) => Array.from(found, ([name, box]) => ({ name, box }));
    const mixed = composed(
      current(),
      now.values,
      book.live(),
      base,
      // A label's offset is taken from its subject, which for a curve or a field is not its box.
      (placed, positions) =>
        mixLabels(
          start.labels,
          end.labels,
          weight,
          boxed(subjects(placed.objects, positions)),
          boxed(end.subjects),
        ),
      end.endpoint,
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

  // held mirrors the surface's paint order, the order ids were first put. A frame that orders its
  // ids otherwise (a highlight copy put a step after the marks drawn over its stroke) is put
  // afresh, so a scene played step by step paints as a fresh load of that step does. A put the
  // surface refuses leaves the ids put before it held, so the restored paint drops them.
  function paint(records) {
    const next = new Set(records.map(({ id }) => id));
    const order = [...held].filter((id) => next.has(id));
    for (const id of next) if (!held.has(id)) order.push(id);
    const wanted = [...next];
    if (order.some((id, n) => id !== wanted[n])) {
      for (const id of held) surface.drop(id);
      held.clear();
    }
    for (const { id, record } of records) {
      held.add(id);
      surface.put(id, record);
    }
    for (const id of held) {
      if (next.has(id)) continue;
      surface.drop(id);
      held.delete(id);
    }
  }

  function painted(layout) {
    const records = swollen(layout);
    if (change === null) return records;
    const p = Math.min((time() - change.start) / change.duration_ms, 1);
    return morphScene(change.from, records, curve("default", p), change);
  }

  // Inside a mix a part riding in stands outside its region's end box, so the report gives the view
  // that rides with it; drawing still reads the region boxes.
  function report(failed = null) {
    const now = sample();
    const scene = current();
    const layout = shown(now);
    const regions = now.still
      ? layout.regions
      : layout.regions.map((region) => ({ ...region, box: layout.views[region.name] }));
    return layoutReport({
      step: book.position().step,
      progress: now.progress,
      settled: now.settled,
      dials: { ...lists(now.values, scene), ...layout.computed },
      layout: { ...layout, regions },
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
        paint(painted(shown(now)));
      } catch (error) {
        if (!(error instanceof SurfaceFailure)) throw error;
        broken(`runtime: ${error.message}`);
      }
    }
    if (owed) {
      now = sample();
      paint(painted(shown(now)));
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
    const drawn = painted(before);
    screen = sample().values;
    const result = book.fire(stamp, command);
    if (result.outcome === "dropped") return { ...result, report: null };
    dirty = true;
    if (result.outcome === "fired") {
      quiet = false;
      installed(drawn);
      // Only a command that starts a motion restarts the weight at 0, so only then is the frame
      // shown before it a continuous start. The first such frame under a change is its base until
      // the change ends, so nothing jumps when the motion ends first.
      if (sample().weight === 0) {
        start = before;
        if (change !== null) change.base ??= swollen(before);
      }
    } else {
      owed = true;
      flourishes = [];
      change = null;
      end = laidOut(current(), book.values(), book.live());
    }
    const failed = ["layout", "runtime"].includes(result.reason) ? failure : result.reason;
    return { ...result, report: report(failed) };
  }

  function fireScene(scene, stamp, command, landed = () => {}) {
    const result = compileScene(scene, theme);
    if (!result.ok) return dropped("invalid");
    const objects = Object.values(result.objects);
    const preparable = (object) =>
      Object.hasOwn(blocks, object.kind) && !Object.hasOwn(blocks[object.kind], "view");
    if (!objects.every(preparable)) return dropped("invalid");
    const tabled = (result.data.custom ?? []).filter((piece) => plain(piece.table));
    const untabled = (object) =>
      object.kind === "custom" && !tabled.some((piece) => piece.name === object.name);
    if (objects.some(untabled)) return dropped("invalid");
    const typed = objects.flatMap((object) => {
      if (object.kind === "math") return [glyphs.get(object.settings.value.tree)];
      const valued = ["label", "prose", "callout"].includes(object.kind);
      const text = valued ? object.settings.value : object.settings.label;
      return text === undefined ? [] : [glyphs.get({ label: rendered(text, {}, {}) })];
    });
    if (typed.some((each) => Object.hasOwn(each, "error"))) return dropped("invalid");
    const entry = { ...result, ghosts: ghostSources(result.data) };
    entry.check = judged(entry);
    return fire(stamp, { ...command(result.compiled), entry }, (drawn) => {
      flourishes = [];
      scenes.set(key(scene.scene_id, scene.version), entry);
      landed(drawn, entry);
    });
  }

  // A transition's morph is the one motion no MotionPlan carries, so only it reads a theme
  // duration.
  function changed(leaving, keep) {
    return (drawn, entry) => {
      flourishes = [];
      const old = leaving === null ? {} : leaving.objects;
      const next = entry === null ? {} : entry.objects;
      const both = (name) => Object.hasOwn(old, name) && Object.hasOwn(next, name);
      const kept = new Set(keep.filter(both));
      const maths = new Map(
        [...kept]
          .filter((name) => old[name].kind === "math" && next[name].kind === "math")
          .map((name) => [name, [old[name].settings.value.tree, next[name].settings.value.tree]]),
      );
      change = {
        start: time(),
        duration_ms: theme.durations.change * 1000,
        from: drawn,
        kept,
        maths,
      };
    };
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
      if (!plain(additions)) return dropped("invalid");
      const scene = current();
      const taken = scene === null ? {} : scene.objects;
      const drawable = Object.entries(additions).every(
        ([name, addition]) =>
          NAME.test(name) &&
          !Object.hasOwn(taken, name) &&
          plain(addition) &&
          typeof addition.kind === "string" &&
          Object.hasOwn(blocks, addition.kind) &&
          (!Object.hasOwn(blocks[addition.kind], "view") ||
            blocks[addition.kind].view(addition.view)),
      );
      if (!drawable) return dropped("invalid");
      return fire(stamp, { op: "draw", additions });
    },
    clear: ({ id }, stamp) => fire(stamp, { op: "clear", id }),
    transition(args, stamp) {
      const { scene = null, keep = [] } = args;
      if (!Array.isArray(keep) || !keep.every((name) => typeof name === "string")) {
        return dropped("invalid");
      }
      const step = Object.hasOwn(args, "step") ? { step: args.step } : {};
      const landed = changed(current(), keep);
      if (scene === null) {
        const blank = { op: "transition", scene_id: args.scene_id ?? null, scene: null, ...step };
        return fire(stamp, { ...blank, entry: null }, (drawn) => landed(drawn, null));
      }
      return fireScene(
        scene,
        stamp,
        (compiled) => ({ op: "transition", scene_id: scene.scene_id, scene: compiled, ...step }),
        landed,
      );
    },
    // A board picture is drawn in the command that takes the scene off, so a cut has no morph and
    // drops the scene's records itself; whoever cuts presents.
    cut(args, stamp) {
      const blank = { op: "transition", scene_id: null, scene: null, entry: null };
      const result = fire(stamp, blank, () => {
        flourishes = [];
        change = null;
      });
      if (result.outcome === "fired") paint([]);
      return result;
    },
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
    scheme({ scheme }) {
      surface.scheme(scheme);
      surface.present();
      return done();
    },
  };

  // A live clock reads once per command, so a motion's stamp and its first sample agree and a
  // fresh motion starts at weight 0. A command that throws must not leave the clock stopped.
  function atOnce(run) {
    if (manual) return run();
    instant = clock.now();
    try {
      return run();
    } finally {
      instant = null;
    }
  }

  function command(op, args, stamp = null) {
    if (typeof op !== "string" || !Object.hasOwn(commands, op)) return dropped("invalid");
    return atOnce(() => announced(() => commands[op](args, stamp)));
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
    probe: () => atOnce(() => announced(() => report())),
    command,
    onCheckpoint(callback) {
      listeners.push(callback);
    },
  };
}
