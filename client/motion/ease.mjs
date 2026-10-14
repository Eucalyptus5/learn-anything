function curve(a, b, t) {
  const u = 1 - t;
  return 3 * u * u * t * a + 3 * u * t * t * b + t * t * t;
}

function slope(a, b, t) {
  const u = 1 - t;
  return 3 * u * u * a + 6 * u * t * (b - a) + 3 * t * t * (1 - b);
}

function solve(x1, x2, p) {
  let t = p;
  for (let i = 0; i < 8 && t >= 0 && t <= 1; i += 1) {
    const error = curve(x1, x2, t) - p;
    if (Math.abs(error) < 1e-7) return t;
    const d = slope(x1, x2, t);
    if (Math.abs(d) < 1e-6) break;
    t -= error / d;
  }
  let low = 0;
  let high = 1;
  while (high - low > 1e-7) {
    const middle = (low + high) / 2;
    if (curve(x1, x2, middle) < p) low = middle;
    else high = middle;
  }
  return (low + high) / 2;
}

export function easer(theme) {
  return (name, p, steps = 1) => {
    const [x1, y1, x2, y2] = theme.easings[name === "default" ? "standard" : name];
    const q = Math.min(Math.max(p, 0), 1);
    if (q === 0 || q === 1) return q;
    const at = q * steps;
    const done = Math.min(Math.floor(at), steps - 1);
    const part = at - done;
    return (done + (part === 0 ? 0 : curve(y1, y2, solve(x1, x2, part)))) / steps;
  };
}
