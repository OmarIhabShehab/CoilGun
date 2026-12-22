// The few pieces of Manim the page needs: rate functions, Create, Write, Transform.
export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, t) => a + (b - a) * t;
const sig = (x) => 1 / (1 + Math.exp(-x));
export const smooth = (t) => clamp((sig(10 * (clamp(t) - 0.5)) - sig(-5)) / (1 - 2 * sig(-5)));   // Manim's default
export const easeOutCubic = (t) => 1 - (1 - clamp(t)) ** 3;
export const easeInOutCubic = (t) => ((t = clamp(t)) < 0.5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2);
export const during = (t, start, run) => clamp((t - start) / run);

// Create: the first part (0..1) of a polyline [x0, y0, x1, y1, ...]; from > 0 gives a passing flash.
export function trace(ctx, pts, to = 1, from = 0) {
  const n = pts.length / 2 - 1, a = clamp(from) * n, b = clamp(to) * n;
  if (b <= a) return;
  const at = (s) => {
    const i = Math.min(Math.floor(s), n - 1), f = s - i;
    return [lerp(pts[2 * i], pts[2 * i + 2], f), lerp(pts[2 * i + 1], pts[2 * i + 3], f)];
  };
  ctx.moveTo(...at(a));
  for (let i = Math.floor(a) + 1; i < b; i++) ctx.lineTo(pts[2 * i], pts[2 * i + 1]);
  ctx.lineTo(...at(b));
}

// Write: glyph outlines draw themselves one after the other, then fill.
export class Glyphs {
  constructor({ width, glyphs }) {
    this.width = width;
    this.items = glyphs.map((curves) => {
      const path = new Path2D();
      let x = NaN, y = NaN, length = 0;
      for (const [a, b, c, d, e, f, g, h] of curves) {
        if (Math.hypot(a - x, b - y) > 1e-3 || Number.isNaN(x)) path.moveTo(a, -b);
        path.bezierCurveTo(c, -d, e, -f, g, -h);
        length += (Math.hypot(c - a, d - b) + Math.hypot(e - c, f - d) + Math.hypot(g - e, h - f) + Math.hypot(g - a, h - b)) / 2;
        [x, y] = [g, h];
      }
      return { path, length };
    });
  }

  draw(ctx, cx, cy, height, color, t = 1) {
    const n = this.items.length, lag = 0.2, run = 1 / (1 + lag * (n - 1));
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(height, height);
    ctx.fillStyle = ctx.strokeStyle = color;
    this.items.forEach(({ path, length }, i) => {
      const p = during(t, i * lag * run, run);
      if (p > 0 && p < 1) {
        ctx.globalAlpha = p < 0.5 ? 1 : 2 - 2 * p;
        ctx.lineWidth = 1.6 / height;
        ctx.setLineDash([smooth(2 * p) * length, 2 * length]);
        ctx.stroke(path);
      }
      ctx.globalAlpha = smooth(2 * p - 1);
      if (p > 0.5) ctx.fill(path, "evenodd");
    });
    ctx.restore();
  }
}

export function fit(canvas, w, h) {                  // sharp canvas of w x h css pixels
  const d = Math.min(window.devicePixelRatio || 1, 2.5);
  if (canvas.width !== Math.round(w * d) || canvas.height !== Math.round(h * d)) {
    canvas.width = Math.round(w * d);
    canvas.height = Math.round(h * d);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(d, 0, 0, d, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.lineCap = ctx.lineJoin = "round";
  return ctx;
}
