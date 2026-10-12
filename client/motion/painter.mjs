export function canvasPainter(canvas, theme) {
  const context = canvas.getContext("2d");

  function reset() {
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.globalAlpha = 1;
  }

  return {
    begin(color) {
      reset();
      context.fillStyle = color;
      context.fillRect(0, 0, canvas.width, canvas.height);
      const { width, height } = theme.stage;
      const scale = Math.min(canvas.width / width, canvas.height / height);
      context.setTransform(
        scale,
        0,
        0,
        scale,
        (canvas.width - width * scale) / 2,
        (canvas.height - height * scale) / 2,
      );
    },
    path(d, style) {
      const shape = new Path2D(d);
      context.globalAlpha = style.opacity;
      if (style.transform !== undefined) {
        context.save();
        context.transform(...style.transform);
      }
      if (style.fill !== undefined) {
        context.fillStyle = style.fill;
        context.fill(shape, "nonzero");
      }
      if (style.stroke !== undefined) {
        context.strokeStyle = style.stroke;
        context.lineWidth = style.width;
        context.lineJoin = "round";
        context.lineCap = "round";
        context.stroke(shape);
      }
      if (style.transform !== undefined) context.restore();
    },
    end: reset,
  };
}
