// The simulator page. The opening and its motion replicate the talk's TitleScene; the layout and the launch
// replicate website/manim/simulator.py. All numbers come from physics.js and data/data.json.
import { Glyphs, clamp, during, easeInOutCubic, easeOutCubic, fit, lerp, smooth, trace } from "./manim.js";
import { CELLS, MU0, launch, sample, forceAt } from "./physics.js";
import { Plot, nice, text } from "./plot.js";

const C = { ink: "#1F2A37", muted: "#6B7785", faint: "#C9D3DE", accent: "#5AB0EA", dark: "#1F6FB2", bg: "#FBFCFE", force: "#7C5CC4",
  copper: "#D08A4E", copperDk: "#9A5A2A", steelDk: "#4D5967" };
const MODELS = {
  one: { name: "Model I", color: "#E07A5F", hint: "One average magnetization for the whole slug." },
  two: { name: "Model II", color: "#1F6FB2", hint: "Every slice of the slug gets its own magnetization. Solved here, in your browser." },
  cst: { name: "CST", color: "#2A9D8F", style: "dashed", hint: "A commercial field simulator.", off: "CST was only run for our coil and slug." },
  pinn: { name: "PINN", color: "#D4900F", style: "dots", hint: "A neural network trained on CST and Model II. It never saw our real coil.", off: "The network never saw a case like this one." },
};
const SLOW = 40, T_END = 0.1, FLOW = 4;                 // slow motion; longest pulse [s]; seconds per flow pulse, as in the talk
const $ = (id) => document.getElementById(id);
const clock = () => performance.now() / 1000;
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

const data = await (await fetch("data/data.json")).json();
await Promise.all([document.fonts.load("16px CMU"), document.fonts.load("italic 16px CMU")]).catch(() => {});
const HW = data.hardware, title = new Glyphs(data.title);

// ---- settings: display units in, SI out ----------------------------------------------------------
const mm = (v, d = 0) => `${v.toFixed(d)} mm`;
const CONTROLS = [
  ["Pulse"],
  ["T", "pulse length", "<i>T</i>", 5, 100, 0.5, 45, (v) => `${+v.toFixed(1)} ms`],
  ["I", "current", "<i>I</i>", 0.5, 10, 0.1, HW.I, (v) => `${v.toFixed(1)} A`],
  ["z0", "start", "<i>z</i><sub>0</sub>", -60, 60, 0.5, -HW.l * 500, (v) => mm(v, 1).replace("-", "−")],
  ["Coil"],
  ["N", "turns", "<i>N</i>", 50, 600, 10, HW.N, (v) => v.toFixed(0)],
  ["l", "length", "<i>ℓ</i>", 20, 90, 1, HW.l * 1e3, mm],
  ["r1", "inner radius", "<i>r</i><sub>1</sub>", 3, 25, 0.5, HW.r1 * 1e3, (v) => mm(v, 1)],
  ["r2", "outer radius", "<i>r</i><sub>2</sub>", 6, 45, 0.5, HW.r2 * 1e3, (v) => mm(v, 1)],
  ["Slug"],
  ["L", "length", "<i>L</i>", 8, 60, 0.5, HW.L * 1e3, (v) => mm(v, 1)],
  ["a", "radius", "<i>a</i>", 1, 6, 0.05, HW.a * 1e3, (v) => mm(v, 2)],
  ["mur", "permeability", "<i>μ<sub>r</sub></i>", 1, 3.7, 0.01, Math.log10(HW.mur), (v) => `${+(10 ** v).toPrecision(2)}`],
];
const input = {}, set = {};
let group = 0;
for (const c of CONTROLS) {
  if (c.length === 1) {
    const h = document.createElement("h2");
    h.innerHTML = `<span>${c[0]}</span>${group++ ? "" : '<button type="button" id="reset" hidden>Back to our coil</button>'}`;
    $("panel").append(h);
    continue;
  }
  const [key, name, symbol, min, max, step, value, show] = c, row = document.createElement("label");
  row.innerHTML = `<span>${name} ${symbol}</span><input type="range" min="${min}" max="${max}" step="${step}" id="in-${key}"><output></output>`;
  $("panel").append(row);
  const el = input[key] = row.querySelector("input"), out = row.querySelector("output");
  el.start = value;
  set[key] = (v) => {
    el.value = v;
    out.textContent = show(+el.value);
    el.setAttribute("aria-valuetext", out.textContent);
    el.style.setProperty("--p", `${(el.value - min) / (max - min) * 100}%`);
  };
  set[key](value);
  el.addEventListener("input", () => { set[key](+el.value); changed(key); });
}
[...$("panel").children].forEach((e, i) => e.style.setProperty("--i", i));

let P;                                                // the settings in SI
function read() {
  const v = (k) => +input[k].value;
  P = { T: v("T") / 1e3, I: v("I"), z0: v("z0") / 1e3, N: v("N"), l: v("l") / 1e3, r1: v("r1") / 1e3, r2: v("r2") / 1e3, L: v("L") / 1e3, a: v("a") / 1e3,
    mur: Math.abs(v("mur") - Math.log10(HW.mur)) < 0.006 ? HW.mur : 10 ** v("mur") };
  P.mass = HW.mass * (P.a ** 2 * P.L) / (HW.a ** 2 * HW.L);
  const same = (...ks) => ks.every((k) => Math.abs(P[k] / HW[k] - 1) < 1e-6);
  P.oursShape = same("l", "r1", "r2", "L", "a");
  P.ours = P.oursShape && same("N", "I") && Math.abs(P.z0 + HW.l / 2) < 1e-6;
  P.key = ["l", "r1", "r2", "L", "a", "mur"].map((k) => P[k].toPrecision(6)).join();
  $("reset").hidden = P.ours && P.mur === HW.mur;
}

let startMoved = false;
function changed(key) {
  const v = (k) => +input[k].value;
  if (key === "z0") startMoved = true;
  if (key === "l" && !startMoved) set.z0(-v("l") / 2);           // the slug starts at the entry face until it is moved
  if (key === "a" && v("r1") < v("a") + 0.5) set.r1(v("a") + 0.5);  // slug < bore < winding
  if (key === "r1" && v("a") > v("r1") - 0.5) set.a(v("r1") - 0.5);
  if (key === "r2" && v("r1") > v("r2") - 2) set.r1(v("r2") - 2);
  if (v("r2") < v("r1") + 2) set.r2(v("r1") + 2);
  if (v("a") > v("r1") - 0.5) set.a(v("r1") - 0.5);
  read();
  rest();
  if (solved?.key === P.key) update(); else ask();
}

// ---- the solver: only the newest question matters ----------------------------------------------------
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
worker.postMessage({ net: data.net });
let solved = null, working = false;
function ask() {
  if (working) return;
  working = true;
  worker.postMessage({ key: P.key, geometry: { l: P.l, r1: P.r1, r2: P.r2, L: P.L, a: P.a, mur: P.mur } });
}
worker.onmessage = ({ data: r }) => {
  working = false;
  solved = r;
  solved.at = clock();
  update();
  if (r.key !== P.key) ask();
};
worker.onerror = () => say("The solver could not start. Please reload the page.");

// ---- models -------------------------------------------------------------------------------------------
let chosen = "two", runs = {};
for (const [key, m] of Object.entries(MODELS)) {
  const l = document.createElement("label");
  l.className = key;
  l.style.setProperty("--c", m.color);
  l.innerHTML = `<input type="radio" name="model" value="${key}" ${key === chosen ? "checked" : ""}><i></i>${m.name}`;
  l.onmouseenter = () => hint(key);
  l.onmouseleave = () => hint();
  l.querySelector("input").onchange = () => { chosen = key; rest(); update(); };
  $("models").append(l);
}
function hint(key = active()) {
  const m = MODELS[key], mu0M = runs.two ? MU0 * runs.maxM : 0;
  $("hint").textContent = !runs[key] && m.off ? m.off : mu0M > 1.6 && key === active()
    ? `Careful: the slug would reach ${mu0M.toFixed(1)} T. Real steel saturates near 2 T, the models do not know that.` : m.hint;
}
const active = () => (runs[chosen] ? chosen : "two");

// everything that follows from the solved geometry, the current, the turns, the mass and the start
const plots = { force: new Plot($("g-force"), "slug position (mm)"), mag: new Plot($("g-mag"), "position along the slug (mm)"), speed: new Plot($("g-speed"), "pulse length (ms)") };
function update() {
  if (!solved) return;
  const now = clock(), s = solved, NI = P.N * P.I;
  const tables = { one: [s.zs, s.one.F], two: [s.zs, s.two.F], pinn: s.pinn && Math.abs(P.z0) <= (P.l + P.L) / 2 + 0.015 && [s.zs, s.pinn],
    cst: s.key === P.key && P.oursShape && P.mur === HW.mur && [data.cst.z, data.cst.F.map((f) => f / (HW.N * HW.I) ** 2)] };
  runs = {};
  for (const [key, t] of Object.entries(tables)) if (t) {
    const run = runs[key] = launch(t[0], t[1], NI ** 2, P.mass, P.z0, T_END);
    run.force = (z) => NI ** 2 * forceAt(t[0], t[1], z);
    const speeds = run.u.map(Math.abs), top = Math.max(...speeds);
    let b = speeds.findIndex((u) => u >= 0.99 * top);             // the first peak: a slug left in the field swings back and forth
    while (b < speeds.length - 1 && speeds[b + 1] > speeds[b]) b++;
    run.best = b * run.dt;
    run.peak = Math.max(...t[1]) * NI ** 2;
  }
  runs.maxM = 0;
  for (const m of s.two.M) for (const v of m) runs.maxM = Math.max(runs.maxM, v * NI);

  for (const l of $("models").querySelectorAll("label")) {
    const el = l.querySelector("input"), off = !runs[el.value];
    l.classList.toggle("off", off);
    el.disabled = off;
    el.checked = el.value === active();
  }
  const run = runs[active()];
  $("speed").textContent = `${text(sample(run.u, run.dt, P.T), 2)} m/s`;
  $("peak").textContent = run.peak >= 1 ? `${run.peak.toFixed(2)} N` : `${(run.peak * 1e3).toFixed(run.peak < 0.0995 ? 1 : 0)} mN`;
  $("best").textContent = run.best > T_END - 1e-6 ? "over 100 ms" : `${(run.best * 1e3).toFixed(1)} ms`;
  hint();

  const curve = (key, x, y) => runs[key] && { x, y, color: MODELS[key].color, style: MODELS[key].style };
  const each = (f) => Object.fromEntries(Object.keys(MODELS).map((k) => [k, runs[k] ? f(k) : null]));
  const reach = Math.max(0.02, (P.l + P.L) / 2 + 0.01) * 1e3, zx = nice(-reach, reach, 6), range = (n, a, b) => Array.from({ length: n + 1 }, (_, i) => lerp(a, b, i / n));
  const top = Math.max(...Object.keys(MODELS).map((k) => runs[k]?.peak ?? 0)) * 1e3, fy = nice(-top * 1.12, top * 1.12);
  const zs = range(160, -reach, reach);
  plots.force.set(now, { x: [-reach, reach], y: fy.range, xTicks: zx, yTicks: fy, curves: each((k) => curve(k, zs, zs.map((z) => runs[k].force(z / 1e3) * 1e3))) });
  const ts = range(160, 0, T_END * 1e3), us = each((k) => curve(k, ts, ts.map((t) => sample(runs[k].u, runs[k].dt, t / 1e3))));
  const all = Object.values(us).flatMap((c) => c?.y ?? []).concat(P.ours ? data.measured.map((m) => m.u + m.err) : []);
  const uy = nice(Math.min(0, ...all) * 1.08, Math.max(...all) * 1.08, 5);
  plots.speed.set(now, { x: [0, T_END * 1e3], y: uy.range, xTicks: nice(0, T_END * 1e3, 5), yTicks: uy, curves: us });
  half = P.L * 500;
  const my = nice(0, runs.maxM / 1e3 * 1.08), mx = nice(-half, half, 4);
  magView = { x: [-half, half], y: my.range, xTicks: mx, yTicks: my };
  plots.mag.set(now, { ...magView, curves: magCurves(position(), 1) });
}
let half = 9, magView, magShown = "";

function magCurves(z, on) {                           // M_z in every cell of the slug, for its position z
  const s = solved, NI = P.N * P.I / 1e3, zz = -Math.abs(z), k = clamp((zz - s.zs[0]) / 1e-3, 0, s.zs.length - 1), i = Math.min(Math.floor(k), s.zs.length - 2), f = k - i;
  const xs = Array.from({ length: CELLS }, (_, j) => ((j + 0.5) / CELLS - 0.5) * 2 * half);
  const y = xs.map((_, j) => { const c = z > 0 ? CELLS - 1 - j : j; return on * NI * lerp(s.two.M[i][c], s.two.M[i + 1][c], f); });
  const flat = on * NI * lerp(s.one.M[i], s.one.M[i + 1], f);
  return { one: { x: [-half, half], y: [flat, flat], color: MODELS.one.color }, two: { x: xs, y, color: MODELS.two.color } };
}

// ---- the launch ---------------------------------------------------------------------------------------------
let mode = "idle", t = 0, tEnd = 0.1, last = 0;       // idle: slug waiting at z0; run: playing; hold: stopped at t
const STAGE_HALF = 0.158;
function position(at = t) {
  const run = runs[active()];
  if (mode === "idle" || !run) return P.z0;
  return at <= P.T ? sample(run.z, run.dt, at) : sample(run.z, run.dt, P.T) + sample(run.u, run.dt, P.T) * (at - P.T);
}
const speedAt = (at) => { const r = runs[active()]; return sample(r.u, r.dt, Math.min(at, P.T)); };

function fire() {
  if (!runs.two) return;
  mode = "run";
  t = 0;
  const u = speedAt(P.T), z = sample(runs[active()].z, runs[active()].dt, P.T);
  tEnd = P.T + clamp((STAGE_HALF * Math.sign(u) - z) / u || 0.05, 0.02, 0.16);
}
function rest() { mode = "idle"; t = 0; }

function say(words, color = C.dark) {
  const el = $("caption");
  if (el.said === words) return;
  el.said = words;
  el.classList.add("swap");
  setTimeout(() => { el.textContent = el.said; el.style.color = color; el.classList.remove("swap"); }, 170);
}
function narrate() {
  if (mode === "idle") return say(solved ? "Press fire. Or drag the slug first, to choose where it starts." : "Solving the field…", C.muted);
  const z = position(), u = speedAt(t), f = runs[active()].force(z);
  if (t < P.T) {
    if (Math.abs(z) < 1e-4 && Math.abs(u) < 1e-3) return say("At the centre the pulls cancel. Nothing happens.");
    return f * u >= 0 || Math.abs(u) < 0.02 ? say("Current on. The coil pulls the slug towards its centre.") : say("Past the centre, the coil pulls it back.", C.force);
  }
  const v = speedAt(P.T), m = P.ours && data.measured.find((q) => Math.abs(q.T - P.T) < 2e-4);
  const way = v < 0 ? "Current off. The slug leaves backwards at" : "Current off. The slug leaves at";
  say(`${way} ${Math.abs(v).toFixed(2)} m/s.${m ? ` Our camera measured ${m.u.toFixed(2)}.` : ""}`, C.ink);
}

// ---- drawing ----------------------------------------------------------------------------------------------------
const shown = {};                                    // the coil and slug on screen glide to the settings
function glide(dt) {
  let moving = false;
  for (const k of ["l", "r1", "r2", "L", "a", "z0"]) {
    shown[k] ??= P[k];
    const d = P[k] - shown[k];
    if (Math.abs(d) < 1e-6) shown[k] = P[k];
    else { shown[k] += d * (1 - Math.exp(-dt / 0.07)); moving = true; }
  }
  return moving;
}

function turns(l, r1, r2) {                          // our winding is 6 layers of 50; others keep its wire spacing
  const layers = clamp(Math.round(Math.sqrt(P.N * (r2 - r1) / l * 0.44)), 1, 40), row = Math.ceil(P.N / layers);
  return { layers, row, dz: l / row, dr: (r2 - r1) / layers };
}

function drawCoil(ctx, X, Y, s, grow = null) {
  const { l, r1, r2 } = shown, w = turns(l, r1, r2), rad = Math.max(0.45 * Math.min(w.dz, w.dr) * s, 0.7);
  ctx.beginPath();
  for (let n = 0; n < P.N; n++) {
    const layer = Math.floor(n / w.row), i = n % w.row, k = layer % 2 ? w.row - 1 - i : i;
    const g = grow === null ? 1 : smooth(during(grow, n * 0.02, 1));
    if (g <= 0) break;
    const x = X(-l / 2 + (k + 0.5) * w.dz), r = r1 + (layer + 0.5) * w.dr;
    for (const y of [Y(r), Y(-r)]) { ctx.moveTo(x + rad * g, y); ctx.arc(x, y, rad * g, 0, 7); }
  }
  ctx.fillStyle = C.copper;
  ctx.fill();
  if (rad > 1.6) { ctx.strokeStyle = C.copperDk; ctx.lineWidth = Math.min(rad * 0.14, 1); ctx.stroke(); }
}

function drawSlug(ctx, x, y, s) {
  const w = shown.L * s, h = 2 * shown.a * s, g = ctx.createLinearGradient(0, y - h / 2, 0, y + h / 2);
  g.addColorStop(0, "#C3CBD4");
  g.addColorStop(1, "#8C98A6");
  ctx.beginPath();
  ctx.roundRect(x - w / 2, y - h / 2, w, h, Math.min(h * 0.3, 4));
  ctx.fillStyle = g;
  ctx.fill();
  ctx.strokeStyle = C.steelDk;
  ctx.lineWidth = 1.2;
  ctx.stroke();
}

const PHASE = Array.from({ length: 16 }, (_, i) => (i * 0.618 + 0.13) % 1);
let field = null;                                    // full field lines [z, r, ...], running along +B
function buildField() {
  if (field?.key === solved.key) return;
  const lines = [];
  for (const q of solved.lines) for (const side of [1, -1]) {
    const n = q.length / 2, pts = new Float64Array(2 * (2 * n - 1));
    for (let i = 0; i < n; i++) {
      pts[2 * (n - 1 + i)] = q[2 * i]; pts[2 * (n - 1 + i) + 1] = side * q[2 * i + 1];
      pts[2 * (n - 1 - i)] = -q[2 * i]; pts[2 * (n - 1 - i) + 1] = side * q[2 * i + 1];
    }
    lines.push(pts);
  }
  field = { key: solved.key, lines, old: field?.lines, at: clock() };
}
// grow: Create from the coil's centre outwards; faint and flow: opacities of the lines and of the running pulses
function drawField(ctx, X, Y, now, { grow = 1, faint = 1, flow = 0, width = 1.7 }) {
  if (!field) return;
  const mix = smooth((now - field.at) / 0.4), map = (pts, old) => {
    const out = new Float64Array(pts.length);
    for (let i = 0; i < pts.length; i += 2) {        // a changed coil morphs its field lines
      let z = pts[i], r = pts[i + 1];
      if (old && mix < 1) { const j = 2 * Math.round(i / (pts.length - 2) * (old.length / 2 - 1)); z = lerp(old[j], z, mix); r = lerp(old[j + 1], r, mix); }
      out[i] = X(z);
      out[i + 1] = Y(r);
    }
    return out;
  };
  field.lines.forEach((l, i) => {
    const pts = map(l, field.old?.[i]);
    if (faint > 0) {
      ctx.globalAlpha = 0.5 * faint;
      ctx.strokeStyle = C.accent;
      ctx.lineWidth = width;
      ctx.beginPath();
      trace(ctx, pts, 0.5 + grow / 2, 0.5 - grow / 2);
      ctx.stroke();
    }
    if (flow > 0) {
      const head = (now / FLOW + PHASE[i]) % 1 * 1.3;
      ctx.strokeStyle = C.dark;
      ctx.lineWidth = width * 1.35;
      ctx.lineCap = "butt";
      for (let k = 0; k < 6; k++) {                  // the tail fades
        ctx.globalAlpha = flow * (k + 1) / 7;
        ctx.beginPath();
        trace(ctx, pts, head - (5 - k) * 0.05, head - (6 - k) * 0.05);
        ctx.stroke();
      }
      ctx.lineCap = "round";
    }
  });
  ctx.globalAlpha = 1;
}

function arrow(ctx, x, y, dx) {
  const s = Math.sign(dx), tip = Math.min(10, Math.abs(dx));
  ctx.strokeStyle = ctx.fillStyle = C.force;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x + dx - s * tip * 0.8, y);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x + dx, y);
  ctx.lineTo(x + dx - s * tip, y - tip * 0.55);
  ctx.lineTo(x + dx - s * tip, y + tip * 0.55);
  ctx.fill();
}

const box = (id) => { const r = $(id).getBoundingClientRect(); return { x: r.left + scrollX, y: r.top + scrollY, w: r.width, h: r.height }; };
let on = 0;                                          // eased "current is on", for the drawing only
let act = "opening", began = clock(), slots;

function measure() {
  const w = document.documentElement.clientWidth, h = innerHeight, u = Math.min(w / 14.2, h / 8);
  document.documentElement.style.setProperty("--u", `${u}px`);
  slots = { w, h, u, stage: box("stage"), rule: box("rule"), head: box("home") };
  for (const p of Object.values(plots)) p.h = null;
}

function paper(now, dt) {
  const S = slots, sim = S.stage, bottom = act === "sim" ? sim.y + sim.h : Math.max(S.h, sim.y + sim.h), ctx = fit($("paper"), S.w, bottom);
  const age = now - began, k = act === "sim" ? 1 : act === "morph" ? smooth(age / 1.4) : 0;
  const a = { x: S.w / 2, y: S.h / 2 - 1.55 * S.u, s: 46 * S.u };                 // the talk's title view
  const b = { x: sim.x + sim.w / 2, y: sim.y + sim.h / 2, s: Math.min(sim.w / 0.315, sim.h / 0.1) };
  const v = { x: lerp(a.x, b.x, k), y: lerp(a.y, b.y, k), s: lerp(a.s, b.s, k) }, X = (z) => v.x + z * v.s, Y = (r) => v.y - r * v.s;
  const o = act === "opening" ? age * 1.35 : 99;                                   // seconds of the TitleScene

  // field: cut at the stage, fading into the paper at its edges
  const lit = act === "opening" ? 1 : act === "morph" ? 1 - k : on;
  const edge = { l: lerp(0, sim.x, k), r: lerp(S.w, sim.x + sim.w, k), t: lerp(0, sim.y, k), b: lerp(S.h / 2 + 0.95 * S.u, sim.y + sim.h, k) };
  ctx.save();
  ctx.beginPath();
  ctx.rect(edge.l, edge.t, edge.r - edge.l, edge.b - edge.t);
  ctx.clip();
  const flow = act === "opening" ? clamp((o - 4.8) / 0.6) : lit;
  drawField(ctx, X, Y, now, { grow: easeOutCubic((o - 3.3) / 1.5), faint: act === "sim" ? lerp(0.42, 1.1, on) : 1, flow, width: lerp(0.018 * S.u, 1.7, k) });
  ctx.globalCompositeOperation = "destination-out";
  const veil = (x0, y0, x1, y1) => {
    const g = ctx.createLinearGradient(x0, y0, x1, y1);
    g.addColorStop(0, "#000");
    g.addColorStop(1, "transparent");
    ctx.fillStyle = g;
    ctx.fillRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0) || edge.r, Math.abs(y1 - y0) || edge.b);
  };
  const soft = lerp(0, 36, k), low = lerp(0.6 * S.u, 22, k);
  if (soft) {
    for (const [x0, x1] of [[edge.l, edge.l + soft], [edge.r, edge.r - soft]]) {
      const g = ctx.createLinearGradient(x0, 0, x1, 0);
      g.addColorStop(0, "#000");
      g.addColorStop(1, "transparent");
      ctx.fillStyle = g;
      ctx.fillRect(Math.min(x0, x1), edge.t, soft, edge.b - edge.t);
    }
    veil(0, edge.t, 0, edge.t + 14 * k);
  }
  veil(0, edge.b, 0, edge.b - low);
  ctx.restore();

  // axis, winding, slug
  ctx.strokeStyle = C.faint;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(edge.l, v.y);
  ctx.lineTo(lerp(edge.l, edge.r, smooth(o / 0.7)), v.y);
  ctx.stroke();
  drawCoil(ctx, X, Y, v.s, act === "opening" ? (o - 0.7) / 2.6 * (0.02 * (P.N - 1) + 1) : null);
  const z = act === "sim" ? (mode === "idle" ? shown.z0 : position()) : P.z0;
  const x = act === "opening" ? lerp(-0.4 * S.u - shown.L * v.s, X(z), easeOutCubic((o - 2.3) / 1.3)) : X(z);
  if (act !== "sim" || Math.abs(z) < STAGE_HALF + 0.03) {
    ctx.globalAlpha = act === "sim" ? clamp((sim.w / 2 - Math.abs(x - v.x)) / 40 + 0.4) : 1;
    drawSlug(ctx, x, v.y, v.s);
    ctx.globalAlpha = 1;
  }
  if (act === "sim" && runs.two && (mode === "idle" ? drag : t < P.T)) {
    const f = runs[active()].force(z) / runs[active()].peak;
    if (Math.abs(f) > 0.02) arrow(ctx, x + Math.sign(f) * (shown.L * v.s / 2 + 3), v.y, f * 84);
  }

  // the title and its rule: a field line peels off and straightens
  const cy = S.h / 2 + 1.5 * S.u, big = 0.72 * S.u, small = 29;
  const from = { x: S.w / 2, y: cy, h: big }, to = { x: S.head.x + title.width * small / 2, y: S.head.y + S.head.h / 2, h: small };
  title.draw(ctx, lerp(from.x, to.x, k), lerp(from.y, to.y, k), lerp(from.h, to.h, k), C.ink, act === "opening" ? (o - 7.3) / 1.6 : 1);
  const ry = cy + 0.58 * S.u, r0 = { l: S.w / 2 - 3.1 * S.u, r: S.w / 2 + 3.1 * S.u, y: ry }, r1 = { l: S.rule.x, r: S.rule.x + S.rule.w, y: S.rule.y + 2 };
  ctx.strokeStyle = C.accent;
  ctx.lineWidth = lerp(0.05 * S.u, 3.5, k);
  ctx.beginPath();
  if (act === "opening") {
    if (field && o > 4.8) {
      const line = field.lines[1], m = line.length / 2 - 1, q = easeInOutCubic((o - 6) / 1.3), pts = new Float64Array(line.length);
      for (let i = 0; i <= m; i++) {
        pts[2 * i] = lerp(clamp(X(line[2 * i]), -9, S.w + 9), lerp(r0.l, r0.r, i / m), q);
        pts[2 * i + 1] = lerp(Y(line[2 * i + 1]), r0.y, q);
      }
      trace(ctx, pts, smooth((o - 4.8) / 1.2));
    }
  } else {
    ctx.moveTo(lerp(r0.l, r1.l, k), lerp(r0.y, r1.y, k));
    ctx.lineTo(lerp(r0.r, r1.r, k), lerp(r0.y, r1.y, k));
  }
  ctx.stroke();

  if (act === "opening") {
    const kids = $("opening").children;
    [8.9, 9.7, 10.1, 1.2].forEach((s, i) => { if (o > s) kids[i].classList.add("in"); });
  }
  if (act === "morph" && age > 1.4) enter(now);
}

function enter(now) {
  act = "sim";
  document.body.classList.add("ready");
  for (const p of Object.values(plots)) p.born = still ? now - 9 : now + 0.3;
}
function openSimulator() {
  if (act !== "opening") return;
  document.body.classList.remove("intro");
  act = "morph";
  began = clock() - (still ? 9 : 0);
  history.replaceState(null, "", "#simulator");
  measure();
}
function replay() {
  scrollTo(0, 0);
  history.replaceState(null, "", location.pathname);
  document.body.className = "intro";
  for (const e of $("opening").children) e.classList.remove("in");
  rest();
  act = "opening";
  began = clock();
  measure();
}

let drag = false, dragT = false, dirty = true;
function graphs(now) {
  const selected = active(), run = runs[selected], z = position(), live = mode !== "idle" && t < P.T, F = live || mode === "idle" ? run.force(z) * 1e3 : 0;
  const dot = (ctx, x, y, color, r = 5) => { ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = color; ctx.fill(); ctx.strokeStyle = C.bg; ctx.lineWidth = 1.5; ctx.stroke(); };
  plots.force.draw(now, {
    selected,
    under(ctx, X, Y, b) {                            // where the coil is
      ctx.fillStyle = "rgba(208,138,78,.10)";
      ctx.fillRect(X(-shown.l * 500), b.t, X(shown.l * 500) - X(-shown.l * 500), b.b - b.t);
    },
    over(ctx, X, Y, b) { dot(ctx, clamp(X(z * 1e3), b.l, b.r), Y(F), C.force); },
  });
  const magNow = `${z.toFixed(6)} ${mode === "idle" || live} ${solved.key} ${P.N * P.I}`;
  if (magNow !== magShown) {
    if (now - plots.mag.changed > 0.5) {             // follow the slug directly; the morph is for new settings
      plots.mag.set(now, { ...magView, curves: magCurves(z, mode === "idle" || live ? 1 : 0) });
      plots.mag.changed = now - 1;
      magShown = magNow;
    } else dirty = true;
  }
  plots.mag.draw(now, { selected: selected === "one" ? "one" : "two", dim: mode === "idle" ? 0.45 : 1 });
  plots.speed.draw(now, {
    selected,
    over(ctx, X, Y, b) {
      const alpha = ctx.globalAlpha;
      if (P.ours) for (const m of data.measured) {
        dot(ctx, X(m.T * 1e3), Y(m.u), C.ink, 3.6);
        ctx.strokeStyle = C.ink;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        const x = X(m.T * 1e3), p = Y(m.u - m.err), q = Y(m.u + m.err);
        ctx.moveTo(x, p); ctx.lineTo(x, q);
        for (const y of [p, q]) { ctx.moveTo(x - 3, y); ctx.lineTo(x + 3, y); }
        ctx.stroke();
      }
      const x = X(P.T * 1e3);
      ctx.strokeStyle = C.dark;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([6, 5]);
      ctx.beginPath();
      ctx.moveTo(x, b.b);
      ctx.lineTo(x, b.t);
      ctx.stroke();
      ctx.setLineDash([]);
      const tt = mode === "idle" ? P.T : Math.min(t, P.T);
      dot(ctx, X(tt * 1e3), Y(sample(run.u, run.dt, tt)), MODELS[selected].color, 5.5);
      if (P.ours) { ctx.globalAlpha = alpha; ctx.fillStyle = C.muted; ctx.font = "14px CMU"; ctx.textAlign = "right"; ctx.fillText("points: our camera", b.r, b.t + 10); }
    },
  });
}

function frame() {
  const now = clock(), dt = Math.min(now - last, 0.05);
  last = now;
  requestAnimationFrame(frame);
  if (!slots) return;
  if (solved) buildField();
  const moving = glide(dt);
  if (mode === "run") {
    t += dt / SLOW;
    if (t >= tEnd) { t = tEnd; mode = "hold"; }
  }
  const goal = act === "sim" && ((mode !== "idle" && t < P.T) || drag) ? 1 : 0;
  on = Math.abs(goal - on) < 0.004 ? goal : on + (goal - on) * (1 - Math.exp(-dt / 0.09));
  const busy = act !== "sim" || moving || mode === "run" || on > 0 || drag || dirty || now - (solved?.at ?? 0) < 0.8 || Object.values(plots).some((p) => p.busy(now));
  if (!busy) return;
  dirty = false;
  paper(now, dt);
  if (act === "sim" && solved) graphs(now);
  if (act === "sim") {
    narrate();
    $("clock").textContent = `${(t * 1e3).toFixed(0)} ms`;
    const el = $("time");
    if (mode === "run") el.value = t / tEnd * 1000;
    else if (mode === "idle") el.value = 0;
    el.style.setProperty("--p", `${el.value / 10}%`);
  }
}

// ---- events ----------------------------------------------------------------------------------------------------------
const touch = () => { dirty = true; };
for (const e of ["input", "change", "click", "pointermove", "keydown"]) addEventListener(e, touch, { passive: true });
new ResizeObserver(() => { measure(); dirty = true; }).observe(document.documentElement);
new ResizeObserver(() => { measure(); dirty = true; }).observe($("stage"));

$("open").onclick = openSimulator;
$("home").onclick = replay;
$("fire").onclick = fire;
$("best").onclick = () => { set.T(+(runs[active()].best * 1e3).toFixed(1)); changed("T"); };
$("reset").onclick = () => {
  for (const [k, el] of Object.entries(input)) if (k !== "T") set[k](el.start);
  startMoved = false;
  read();
  rest();
  if (solved?.key === P.key) update(); else ask();
};
$("time").oninput = (e) => {
  if (!runs.two) return;
  if (mode === "idle") fire();
  mode = "hold";
  t = e.target.value / 1000 * tEnd;
};
addEventListener("keydown", (e) => {
  if (act === "opening" && (e.key === "Enter" || e.key === " " || e.key === "ArrowRight") && e.target.tagName !== "BUTTON") { e.preventDefault(); openSimulator(); }
  else if (act === "sim" && e.key === " " && !["BUTTON"].includes(e.target.tagName)) { e.preventDefault(); fire(); }
});

const stage = $("stage"), graph = $("g-speed");
const toZ = (e) => { const s = slots.stage; return (e.pageX - s.x - s.w / 2) / Math.min(s.w / 0.315, s.h / 0.1); };
let grip = 0;
stage.onpointerdown = (e) => {
  if (!runs.two) return;
  const z = toZ(e), at = mode === "idle" ? P.z0 : 1e9;
  grip = Math.abs(z - at) < P.L / 2 + 0.004 ? at - z : 0;
  drag = true;
  stage.setPointerCapture(e.pointerId);
  stage.classList.add("drag");
  stage.onpointermove(e);
};
stage.onpointermove = (e) => {
  if (!drag) return;
  set.z0((toZ(e) + grip) * 1e3);
  changed("z0");
  shown.z0 = P.z0;
};
stage.onpointerup = stage.onpointercancel = () => { drag = false; stage.classList.remove("drag"); };

graph.onpointerdown = (e) => { dragT = true; graph.setPointerCapture(e.pointerId); graph.onpointermove(e); };
graph.onpointermove = (e) => {
  if (!dragT || !plots.speed.invert) return;
  let T = plots.speed.invert(e.offsetX);
  const near = P.ours && data.measured.find((m) => Math.abs(m.T * 1e3 - T) < 1.2);     // snap to our launches
  if (near) T = near.T * 1e3;
  set.T(T);
  changed("T");
};
graph.onpointerup = graph.onpointercancel = () => { dragT = false; };

// ---- go -------------------------------------------------------------------------------------------------------------------
read();
glide(0);
measure();
ask();
$("fire").style.setProperty("--i", 2);
if (location.hash === "#simulator" || still) openSimulator();
began = act === "opening" ? clock() : began;
requestAnimationFrame(frame);
