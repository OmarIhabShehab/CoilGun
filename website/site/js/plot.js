// A small graph in the talk's style. New data is a Manim Transform: every curve morphs from what is on screen.
import { clamp, fit, lerp, smooth, trace } from "./manim.js";

const INK = "#1F2A37", MUTED = "#6B7785", FAINT = "#C9D3DE", BG = "#FBFCFE";
const N = 160;

export function nice(lo, hi, count = 4) {            // round ticks inside the range
  if (!(hi > lo)) hi = lo + 1;
  const raw = (hi - lo) / count, p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * p).find((s) => s >= raw * 0.999);
  const ticks = [];
  for (let v = Math.ceil(lo / step - 1e-6) * step; v <= hi + step * 1e-6; v += step) ticks.push(Math.abs(v) < step / 1e6 ? 0 : v);
  return { range: [lo, hi], ticks, digits: Math.max(0, -Math.floor(Math.log10(step) + 1e-9) + (Math.abs(step / p - 2.5) < 1e-6 ? 1 : 0)) };
}
export const text = (v, d) => v.toFixed(d).replace("-", "−");

export class Plot {
  constructor(canvas, xName) {
    Object.assign(this, { canvas, xName, curves: {}, born: Infinity, changed: -Infinity });
  }

  // curves: { name: { x: [], y: [], color, style, width } | null }; missing ones fade out
  set(now, { x, y, xTicks, yTicks, curves }) {
    const view = this.view(now);
    this.from = { x: view?.x ?? x, y: view?.y ?? y };
    this.to = { x, y };
    Object.assign(this, { xTicks, yTicks });
    for (const name of new Set([...Object.keys(this.curves), ...Object.keys(curves)])) {
      const old = this.curves[name], next = curves[name];
      const shown = old && this.points(old, now);
      if (next) {
        const px = new Float64Array(N + 1), py = new Float64Array(N + 1), m = next.x.length - 1;
        for (let i = 0; i <= N; i++) {
          const s = i / N * m, k = Math.min(Math.floor(s), m - 1);
          px[i] = lerp(next.x[k], next.x[k + 1], s - k);
          py[i] = lerp(next.y[k], next.y[k + 1], s - k);
        }
        this.curves[name] = { ...next, from: shown?.alpha > 0.02 ? shown : { x: px, y: py, alpha: old ? 0 : 1 }, to: { x: px, y: py, alpha: 1 } };
      } else if (old) this.curves[name] = { ...old, from: shown, to: { ...old.to, alpha: 0 } };
    }
    this.changed = now;
  }

  k(now) { return smooth((now - this.changed) / 0.45); }
  busy(now) { return now - this.changed < 0.5 || now - this.born < 3.5; }
  view(now) {
    if (!this.to) return null;
    const k = this.k(now), mix = (a, b) => [lerp(a[0], b[0], k), lerp(a[1], b[1], k)];
    return { x: mix(this.from.x, this.to.x), y: mix(this.from.y, this.to.y) };
  }
  points(c, now) {
    const k = this.k(now);
    return { x: c.to.x.map((v, i) => lerp(c.from.x[i], v, k)), y: c.to.y.map((v, i) => lerp(c.from.y[i], v, k)), alpha: lerp(c.from.alpha, c.to.alpha, k) };
  }

  // under(ctx, X, Y, box) and over(...) add the graph's own marks
  draw(now, { selected, under, over, dim = 1 } = {}) {
    if (!this.to) return;
    const { width: w, height: h } = this.canvas.parentElement.getBoundingClientRect().width
      ? { width: this.canvas.parentElement.clientWidth, height: parseFloat(getComputedStyle(this.canvas).height) } : { width: 0, height: 0 };
    if (!w) return;
    this.h ??= h;
    const ctx = fit(this.canvas, w, this.h), box = { l: 40, r: w - 10, t: 12, b: this.h - 42 }, v = this.view(now);
    this.box = box;
    const X = (x) => lerp(box.l, box.r, (x - v.x[0]) / (v.x[1] - v.x[0])), Y = (y) => lerp(box.b, box.t, (y - v.y[0]) / (v.y[1] - v.y[0]));
    this.invert = (px) => lerp(v.x[0], v.x[1], (px - box.l) / (box.r - box.l));
    const age = now - this.born, axes = smooth(age / 1);
    if (axes <= 0) return;
    under?.(ctx, X, Y, box);

    ctx.strokeStyle = MUTED;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(box.l, box.b);
    ctx.lineTo(lerp(box.l, box.r, axes), box.b);
    ctx.moveTo(box.l, box.b);
    ctx.lineTo(box.l, lerp(box.b, box.t, axes));
    ctx.stroke();
    if (v.y[0] < -1e-9) {
      ctx.strokeStyle = FAINT;
      ctx.beginPath();
      ctx.moveTo(box.l, Y(0));
      ctx.lineTo(lerp(box.l, box.r, axes), Y(0));
      ctx.stroke();
    }
    ctx.globalAlpha = axes;
    ctx.fillStyle = INK;
    ctx.font = "14px CMU";
    ctx.textAlign = "center";
    for (const t of this.xTicks.ticks) if (X(t) > box.l - 1 && X(t) < box.r + 1) ctx.fillText(text(t, this.xTicks.digits), X(t), box.b + 16);
    ctx.textAlign = "right";
    for (const t of this.yTicks.ticks) if (Y(t) > box.t - 6 && Y(t) < box.b + 1) ctx.fillText(text(t, this.yTicks.digits), box.l - 7, Y(t) + 4.5);
    ctx.fillStyle = MUTED;
    ctx.textAlign = "center";
    ctx.font = "15px CMU";
    ctx.fillText(this.xName, (box.l + box.r) / 2, box.b + 35);

    const rank = ([name, c]) => ({ dashed: 2, dots: 4 }[c.style] ?? 0) + (name === selected);     // dashes and dots stay visible on top
    const order = Object.entries(this.curves).sort((a, b) => rank(a) - rank(b));
    let i = 0;
    for (const [name, c] of order) {
      const p = this.points(c, now), grow = smooth((age - 0.9 - 0.5 * i++) / 1.2), top = name === selected;
      if (p.alpha < 0.01 || grow <= 0) continue;
      const pts = new Float64Array(2 * (N + 1));
      for (let j = 0; j <= N; j++) { pts[2 * j] = X(p.x[j]); pts[2 * j + 1] = Y(p.y[j]); }
      ctx.globalAlpha = p.alpha * dim * (top || !selected ? 1 : 0.75);
      ctx.strokeStyle = c.color;
      ctx.lineWidth = top ? 3.4 : 2;
      if (c.style === "dots") {
        ctx.fillStyle = BG;
        ctx.lineWidth = top ? 2.4 : 1.7;
        const gap = 20;
        let run = gap / 2;
        for (let j = 1; j <= N * grow; j++) {
          run += Math.hypot(pts[2 * j] - pts[2 * j - 2], pts[2 * j + 1] - pts[2 * j - 1]);
          if (run < gap) continue;
          run = 0;
          ctx.beginPath();
          ctx.arc(pts[2 * j], pts[2 * j + 1], top ? 3.4 : 2.7, 0, 7);
          ctx.fill();
          ctx.stroke();
        }
      } else {
        ctx.setLineDash(c.style === "dashed" ? [7, 7] : []);
        if (c.style === "dashed") ctx.lineWidth += 0.6;
        ctx.beginPath();
        trace(ctx, pts, grow);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }
    ctx.globalAlpha = clamp((age - 2.4) / 0.6);
    if (ctx.globalAlpha > 0) over?.(ctx, X, Y, box);
    ctx.globalAlpha = 1;
  }
}
