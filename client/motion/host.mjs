export const STAGE_DOCUMENT =
  '<!doctype html><meta charset="utf-8"><body><script type="module" src="/motion/page.mjs"></script></body>';

function plain(value) {
  return (
    value !== null && typeof value === "object" && Object.getPrototypeOf(value) === Object.prototype
  );
}

function reported(result) {
  return result.report === null ? { error: result.reason } : result.report;
}

export function mountRuntime(container, { clock, theme, scheme }) {
  const doc = container.ownerDocument;
  const win = doc.defaultView;
  const frame = doc.createElement("iframe");
  frame.setAttribute("sandbox", "allow-scripts");
  frame.setAttribute("allow", "");
  frame.setAttribute("referrerpolicy", "no-referrer");
  Object.assign(frame.style, { display: "block", width: "100%", height: "100%", border: "0" });
  frame.srcdoc = STAGE_DOCUMENT;
  const pending = new Map();
  const callbacks = [];
  let queue = [];
  let next = 1;
  let disposed = false;

  function post(message) {
    frame.contentWindow.postMessage(message, "*");
  }

  function send(op, args, stamp, shape) {
    if (disposed) return Promise.resolve({ error: "disposed" });
    const id = next;
    next += 1;
    const message = { type: "motion.command", id, op, args, stamp };
    if (queue === null) post(message);
    else queue.push(message);
    return new Promise((resolve) => pending.set(id, { resolve, shape }));
  }

  function received(event) {
    if (event.source !== frame.contentWindow || !plain(event.data)) return;
    const { data } = event;
    if (data.type === "motion.checkpoint") {
      for (const callback of callbacks) callback(data.checkpoint);
      return;
    }
    if (data.type !== "motion.result" || !pending.has(data.id) || !plain(data.result)) return;
    const { resolve, shape } = pending.get(data.id);
    pending.delete(data.id);
    resolve(shape(data.result));
  }

  frame.addEventListener(
    "load",
    () => {
      if (disposed) return;
      post({ type: "motion.mount", clock, theme, scheme });
      for (const message of queue) post(message);
      queue = null;
    },
    { once: true },
  );
  win.addEventListener("message", received);
  container.append(frame);

  function command(name, args) {
    return send(name, args, null, reported);
  }

  return {
    command,
    cue: (op, args, stamp) => send(op, args, stamp, (result) => result),
    tick: (ms) =>
      send("tick", { ms }, null, (result) => (result.report === null ? reported(result) : null)),
    probe: () => command("probe", {}),
    scheme: (name) => send("scheme", { scheme: name }, null, () => null),
    onCheckpoint(callback) {
      callbacks.push(callback);
    },
    dispose() {
      disposed = true;
      win.removeEventListener("message", received);
      frame.remove();
      for (const { resolve } of pending.values()) resolve({ error: "disposed" });
      pending.clear();
      return Promise.resolve();
    },
  };
}
