const ITEMS_MAX = 160;
const TEXT_MAX = 400;
const FAILED_MAX = 200;

function round(value) {
  // Adding 0 turns a rounded -0 into 0, so equal states never give reports deepEqual tells apart.
  if (typeof value === "number") return Math.round(value * 1000) / 1000 + 0;
  if (Array.isArray(value)) return value.map(round);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([key, each]) => [key, round(each)]));
  }
  return value;
}

function box({ x, y, w, h }) {
  return round({ x, y, w, h });
}

function seen(name, dials) {
  const opacity = Math.min(Math.max(dials[`${name}.opacity`] ?? 1, 0), 1);
  const drawn = dials[`${name}.drawn`] ?? 1;
  return { visible: opacity > 0 && drawn > 0, opacity: round(opacity) };
}

export function layoutReport({ step, progress, settled, dials, layout, blank, failed }) {
  const labels = layout.labels.slice(0, ITEMS_MAX);
  const objects = [
    ...layout.objects.map((object) => ({ ...object, owner: object.name })),
    ...layout.parts,
  ];
  return {
    step,
    progress: round(Math.min(Math.max(progress, 0), 1)),
    settled,
    dials: round(dials),
    objects: objects.slice(0, ITEMS_MAX).map(({ name, kind, region, box: at, owner }) => ({
      name,
      kind,
      region,
      box: box(at),
      ...seen(owner, dials),
    })),
    labels: labels.map((label) => ({
      owner: label.owner,
      text: label.text.slice(0, TEXT_MAX),
      size: round(label.size),
      box: box(label.box),
      side: label.side,
      moved: round(label.moved),
      leader: label.leader,
    })),
    regions: layout.regions.map(({ name, box: area, count, crowding }) => ({
      name,
      box: box(area),
      count,
      crowding: round(crowding),
    })),
    smallest_text: round(layout.smallest_text),
    moved_labels: labels.filter((label) => label.leader).map((label) => label.owner),
    positions: blank ? null : round(layout.positions),
    failed: failed === null ? null : failed.slice(0, FAILED_MAX),
  };
}
