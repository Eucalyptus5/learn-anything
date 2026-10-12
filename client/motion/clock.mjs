export function liveClock(win) {
  const subscribers = new Set();
  let handle = win.requestAnimationFrame(frame);
  function frame() {
    handle = win.requestAnimationFrame(frame);
    const now = win.performance.now();
    for (const callback of [...subscribers]) callback(now);
  }
  return {
    now: () => win.performance.now(),
    onFrame(callback) {
      subscribers.add(callback);
      return () => subscribers.delete(callback);
    },
    stop() {
      win.cancelAnimationFrame(handle);
    },
  };
}

export function manualClock(frameMs = 1000 / 30) {
  const subscribers = new Set();
  let total = 0;
  let frames = 0;
  return {
    now: () => frames * frameMs,
    onFrame(callback) {
      subscribers.add(callback);
      return () => subscribers.delete(callback);
    },
    advance(ms) {
      total += ms;
      const target = Math.floor(total / frameMs + 1e-9);
      while (frames < target) {
        frames += 1;
        for (const callback of [...subscribers]) callback(frames * frameMs);
      }
    },
  };
}
