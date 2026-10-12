function seen(name, dials) {
  const opacity = dials[`${name}.opacity`] ?? 1;
  const drawn = dials[`${name}.drawn`] ?? 1;
  return { visible: opacity > 0 && drawn > 0, opacity };
}

export function layoutReport({ step, progress, settled, dials, layout, blank, failed }) {
  return {
    step,
    progress,
    settled,
    dials,
    objects: [
      ...layout.objects.map((object) => ({
        ...object,
        box: { ...object.box },
        ...seen(object.name, dials),
      })),
      ...layout.parts.map(({ name, kind, region, box, owner }) => ({
        name,
        kind,
        region,
        box: { ...box },
        ...seen(owner, dials),
      })),
    ],
    labels: layout.labels.map(({ owner, text, size, box, side, moved, leader }) => ({
      owner,
      text,
      size,
      box: { ...box },
      side,
      moved,
      leader,
    })),
    regions: layout.regions.map((region) => ({ ...region, box: { ...region.box } })),
    smallest_text: layout.smallest_text,
    moved_labels: layout.labels.filter((label) => label.leader).map((label) => label.owner),
    positions: blank ? null : structuredClone(layout.positions),
    failed,
  };
}
