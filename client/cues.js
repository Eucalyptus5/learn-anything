export function createCues({ setTimer, clearTimer, fire, drop }) {
  const held = new Map();
  let epoch = 0;
  let barrier = 0;

  function release(cueId, hand) {
    const ids = [...held.keys()].filter((id) => id <= cueId).sort((a, b) => a - b);
    for (const id of ids) {
      const record = held.get(id);
      held.delete(id);
      clearTimer(record.timer);
      hand(record.cue);
    }
  }

  function due(cueId) {
    release(cueId, (cue) => {
      if (cue.barrier === barrier) fire(cue);
      else drop(cue, "stale_barrier");
    });
  }

  function dropAll(reason) {
    release(Infinity, (cue) => drop(cue, reason));
  }

  return {
    attach(next) {
      dropAll("barrier");
      epoch = next;
      barrier = 0;
    },
    hold(cue) {
      held.set(cue.cue_id, { cue, timer: setTimer(() => due(cue.cue_id), cue.lead_ms) });
    },
    sync(message) {
      if (message.epoch !== epoch) return false;
      dropAll("barrier");
      barrier = message.barrier;
      return true;
    },
    drop: dropAll,
    held: () => [...held.keys()],
  };
}
