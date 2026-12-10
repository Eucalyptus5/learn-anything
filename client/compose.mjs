export const STALE_MS = 60000;

export function createComposing({ send, setTimeout, clearTimeout }) {
  let on = false;
  let timer = null;

  function turn(next) {
    if (next === on) return;
    on = next;
    send({ type: "composing", on });
  }

  return {
    input(text) {
      clearTimeout(timer);
      timer = null;
      if (text === "") {
        turn(false);
        return;
      }
      turn(true);
      timer = setTimeout(() => {
        timer = null;
        turn(false);
      }, STALE_MS);
    },
    sent: () => on,
  };
}
