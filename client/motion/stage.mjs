export function stageFit(viewport, theme) {
  const { width, height } = theme.stage;
  const scale = Math.min(viewport.width / width, viewport.height / height);
  return {
    scale,
    x: (viewport.width - width * scale) / 2,
    y: (viewport.height - height * scale) / 2,
  };
}

export function regionBoxes(board, theme) {
  return Object.entries(theme.boards[board]).map(([name, { x, y, w, h }]) => ({
    name,
    box: { x, y, w, h },
  }));
}
