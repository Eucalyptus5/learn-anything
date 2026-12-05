export function createLatest({ setTimer, clearTimer, apply }) {
  const held = new Set();
  let last = 0;

  function land(payload) {
    if (payload.seq <= last) return;
    last = payload.seq;
    apply(payload);
  }

  function forget() {
    for (const timer of held) clearTimer(timer);
    held.clear();
  }

  return {
    hold(payload) {
      if (payload.settle) forget();
      if (payload.settle || payload.lead_ms === 0) {
        land(payload);
        return;
      }
      const timer = setTimer(() => {
        held.delete(timer);
        land(payload);
      }, payload.lead_ms);
      held.add(timer);
    },
    drop() {
      forget();
      last = 0;
    },
  };
}
