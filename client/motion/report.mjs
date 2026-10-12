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
    objects: layout.objects.map((object) => ({
      ...object,
      box: { ...object.box },
      ...seen(object.name, dials),
    })),
    labels: [],
    regions: layout.regions.map((region) => ({ ...region, box: { ...region.box } })),
    smallest_text: layout.smallest_text,
    moved_labels: [],
    positions: blank ? null : { axes: {}, points: {}, segments: {}, curves: {} },
    failed,
  };
}
