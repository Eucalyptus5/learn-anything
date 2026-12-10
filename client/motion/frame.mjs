import { checkPicture } from "./board.mjs";

const INVALID = { outcome: "dropped", reason: "invalid", position: null, report: null };
export const RUNTIME_FAILED = {
  outcome: "dropped",
  reason: "runtime",
  position: null,
  report: null,
};
const NAME = /^[A-Za-z_][A-Za-z0-9_]{0,31}$/;
const SCENE_ID = /^[a-z][a-z0-9-]{0,31}$/;
const CLOCKS = ["live", "manual"];
const SCHEMES = ["light", "dark"];
const MOUNT_KEYS = ["type", "clock", "theme", "scheme"];
const PIECE_KEYS = ["name", "reads", "ranges", "size", "code"];
const PIECES_MAX = 1;
const COMMAND_KEYS = ["type", "id", "op", "args", "stamp"];
const STAMP_KEYS = ["epoch", "scene_id", "revision"];
const DRAWN_MAX = 16;
const KEPT_MAX = 64;
const VALUES_MAX = 1024;
const AUDIO_MS_MAX = 600000;
const TICK_MS_MAX = 1000;
const BLANK = { scene_id: null, scene: null, keep: [] };

function plain(value) {
  return (
    value !== null && typeof value === "object" && Object.getPrototypeOf(value) === Object.prototype
  );
}

function keyed(value, required, optional = []) {
  if (!plain(value)) return false;
  const keys = Object.keys(value);
  return (
    required.every((key) => Object.hasOwn(value, key)) &&
    keys.every((key) => required.includes(key) || optional.includes(key))
  );
}

function within(value, low, high) {
  return Number.isInteger(value) && value >= low && value <= high;
}

function positive(value) {
  return Number.isSafeInteger(value) && value > 0;
}

function named(value) {
  return typeof value === "string" && NAME.test(value);
}

function sceneId(value) {
  return typeof value === "string" && SCENE_ID.test(value);
}

function finite(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function dialValue(value) {
  if (!Array.isArray(value)) return finite(value);
  return value.length >= 1 && value.length <= VALUES_MAX && value.every(finite);
}

function timed(args) {
  if (!Object.hasOwn(args, "timing")) return true;
  const { timing } = args;
  return keyed(timing, ["audio_ms"]) && within(timing.audio_ms, 0, AUDIO_MS_MAX);
}

function scene(value) {
  return (
    keyed(value, ["scene_id", "version", "data"]) &&
    sceneId(value.scene_id) &&
    positive(value.version) &&
    plain(value.data)
  );
}

function additions(value) {
  if (!plain(value)) return false;
  const entries = Object.entries(value);
  return (
    entries.length <= DRAWN_MAX && entries.every(([name, each]) => named(name) && plain(each))
  );
}

function kept(value) {
  return Array.isArray(value) && value.length <= KEPT_MAX && value.every(named);
}

const OPS = {
  attach: (args) => keyed(args, ["epoch"]) && positive(args.epoch),
  sync: (args) => keyed(args, []),
  load: (args) => keyed(args, ["scene"]) && scene(args.scene),
  show: (args) => keyed(args, ["step"]) && within(args.step, 0, 99),
  play: (args) => keyed(args, ["step"], ["timing"]) && within(args.step, 1, 99) && timed(args),
  set: (args) =>
    keyed(args, ["dial", "value"], ["timing"]) &&
    named(args.dial) &&
    dialValue(args.value) &&
    timed(args),
  hand: (args) => keyed(args, ["dial"]) && named(args.dial),
  take: (args) => keyed(args, ["dial"]) && named(args.dial),
  draw: (args) => keyed(args, ["additions"]) && additions(args.additions),
  clear: (args) => keyed(args, ["id"]) && named(args.id),
  transition: (args) =>
    keyed(args, ["scene_id", "scene", "keep"], ["step"]) &&
    (args.scene_id === null || sceneId(args.scene_id)) &&
    (args.scene === null || scene(args.scene)) &&
    kept(args.keep) &&
    (!Object.hasOwn(args, "step") || within(args.step, 0, 1)),
  tick: (args) => keyed(args, ["ms"]) && finite(args.ms) && args.ms > 0 && args.ms <= TICK_MS_MAX,
  probe: (args) => keyed(args, []),
  scheme: (args, stamp) =>
    keyed(args, ["scheme"]) && SCHEMES.includes(args.scheme) && stamp === null,
  board: (args, stamp) =>
    keyed(args, ["picture"], ["settle"]) &&
    checkPicture(args.picture) &&
    (!Object.hasOwn(args, "settle") || typeof args.settle === "boolean") &&
    stamp === null,
};

function pair(value, accepts) {
  return Array.isArray(value) && value.length === 2 && value.every(accepts);
}

function ranged(value) {
  return pair(value, finite) && value[0] < value[1];
}

function piece(value, cap) {
  return (
    keyed(value, PIECE_KEYS) &&
    named(value.name) &&
    Array.isArray(value.reads) &&
    value.reads.length >= 1 &&
    value.reads.length <= 2 &&
    value.reads.every(named) &&
    new Set(value.reads).size === value.reads.length &&
    keyed(value.ranges, value.reads) &&
    value.reads.every((dial) => ranged(value.ranges[dial])) &&
    pair(value.size, (side) => finite(side) && side > 0) &&
    typeof value.code === "string" &&
    value.code.length >= 1 &&
    value.code.length <= cap
  );
}

function stamped(stamp) {
  if (stamp === null) return true;
  return (
    keyed(stamp, STAMP_KEYS) &&
    positive(stamp.epoch) &&
    (stamp.scene_id === null || sceneId(stamp.scene_id)) &&
    Number.isSafeInteger(stamp.revision) &&
    stamp.revision >= 0
  );
}

function valid({ op, args, stamp }) {
  return (
    typeof op === "string" &&
    Object.hasOwn(OPS, op) &&
    stamped(stamp) &&
    OPS[op](args, stamp)
  );
}

function mountable(data) {
  return (
    keyed(data, MOUNT_KEYS, ["custom"]) &&
    CLOCKS.includes(data.clock) &&
    plain(data.theme) &&
    SCHEMES.includes(data.scheme) &&
    (!Object.hasOwn(data, "custom") ||
      (data.custom === true &&
        plain(data.theme.custom) &&
        positive(data.theme.custom.max_code_chars)))
  );
}

export function start(win, build) {
  let runtime = null;
  let held = null;
  let cap = null;
  let pictured = false;
  let scened = false;
  let owed = false;

  function post(message) {
    win.parent.postMessage(message, "*");
  }

  function presented() {
    if (!owed) return;
    owed = false;
    post({ type: "motion.presented" });
  }

  function checkpointed(checkpoint) {
    const message = { type: "motion.checkpoint", checkpoint };
    if (held === null) post(message);
    else held.push(message);
  }

  function mount(data) {
    if (runtime !== null || !mountable(data)) return;
    const custom = data.custom === true ? { custom: true } : {};
    if (data.custom === true) cap = data.theme.custom.max_code_chars;
    runtime = build({ clock: data.clock, theme: data.theme, scheme: data.scheme, ...custom });
    runtime.onCheckpoint(checkpointed);
    runtime.onPresent(presented);
  }

  // The stage holds a scene or a board picture, never both, so each kind takes the other off.
  function ran({ op, args, stamp }) {
    if (op === "board") {
      if (scened) runtime.command("transition", BLANK, null);
      scened = false;
      pictured = args.picture !== null;
      return runtime.command(op, args, stamp);
    }
    const result = runtime.command(op, args, stamp);
    scened = result.position.scene_id !== null;
    if (scened && pictured) {
      runtime.command("board", { picture: null }, null);
      pictured = false;
    }
    if (result.outcome === "fired") owed = true;
    return result;
  }

  function tabled({ args, stamp }) {
    return (
      cap !== null &&
      stamp === null &&
      keyed(args, ["pieces"]) &&
      Array.isArray(args.pieces) &&
      args.pieces.length <= PIECES_MAX &&
      args.pieces.every((each) => piece(each, cap))
    );
  }

  function tables(id, args) {
    const failures = Object.fromEntries(args.pieces.map(({ name }) => [name, "crash"]));
    Promise.resolve(runtime.command("tables", args, null)).then(
      (result) => post({ type: "motion.result", id, result }),
      () => post({ type: "motion.result", id, result: { tables: {}, failures } }),
    );
  }

  function command(data) {
    if (!positive(data.id)) return;
    const shaped = runtime !== null && keyed(data, COMMAND_KEYS);
    if (shaped && data.op === "tables" && tabled(data)) return tables(data.id, data.args);
    const accepted = shaped && valid(data);
    held = [];
    let result = INVALID;
    let threw = false;
    let failure;
    try {
      if (accepted) result = ran(data);
    } catch (error) {
      result = RUNTIME_FAILED;
      threw = true;
      failure = error;
    }
    const after = held;
    held = null;
    post({ type: "motion.result", id: data.id, result });
    for (const message of after) post(message);
    if (threw) {
      setTimeout(() => {
        throw failure;
      }, 0);
    }
  }

  win.addEventListener("message", (event) => {
    if (event.source !== win.parent || !plain(event.data)) return;
    if (event.data.type === "motion.mount") mount(event.data);
    else if (event.data.type === "motion.command") command(event.data);
  });
}
