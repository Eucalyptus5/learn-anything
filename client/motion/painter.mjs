import { stageFit } from "./stage.mjs";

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
      const { scale, x, y } = stageFit(canvas, theme);
      context.setTransform(scale, 0, 0, scale, x, y);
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
