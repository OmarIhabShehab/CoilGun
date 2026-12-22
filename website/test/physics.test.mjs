// node --test website/test/     The browser's physics against the Python code (see tools/export.py).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as p from "../site/js/physics.js";

const read = (f) => JSON.parse(readFileSync(new URL(f, import.meta.url)));
const ref = read("reference.json"), data = read("../site/data/data.json");
const rms = (a, b) => Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0) / a.length) / Math.max(...b.map(Math.abs));

ref.designs.forEach((d, i) => test(`design ${i}: a = ${(d.a * 1e3).toFixed(2)} mm, l = ${d.l * 1e3} mm, mu_r = ${d.mur}`, () => {
  const coil = new p.Coil(d), zs = p.grid(d);
  assert.ok(Math.abs(p.demagFactor(d.a, d.L) / d.nm - 1) < 1e-3, "N_m");
  for (const [r, z, br, bz] of d.b) {
    const [a, b] = coil.field(r, z);
    assert.ok(Math.hypot(a - br, b - bz) < 1e-3 * Math.hypot(br, bz), `B at ${r}, ${z}`);
  }
  const at = (F) => d.z.map((z) => p.forceAt(zs, F, z));
  const e1 = rms(at(p.model1(coil, d, zs).F), d.F1);
  const t0 = performance.now(), m2 = p.model2(coil, d, zs), ms = performance.now() - t0, e2 = rms(at(m2.F), d.F2);
  const en = rms(p.network(data.net, d, d.z), d.Fnet);
  console.log(`   force error / peak: Model I ${(100 * e1).toFixed(3)}%, Model II ${(100 * e2).toFixed(3)}% (${ms.toFixed(0)} ms), network ${(100 * en).toFixed(4)}%`);
  assert.ok(e1 < 0.005 && e2 < 0.01 && en < 1e-3);
}));

test("exit speeds of the six launches", () => {
  const h = data.hardware, zs = p.grid(h), F = p.model2(new p.Coil(h), h, zs).F;
  const run = p.launch(zs, F, h.I ** 2, h.mass, -h.l / 2);
  ref.pulses.forEach((T, i) => {
    const u = p.sample(run.u, run.dt, T);
    assert.ok(Math.abs(u / ref.speeds2[i] - 1) < 0.005, `${T}: ${u} vs ${ref.speeds2[i]}`);
  });
  console.log("   " + ref.pulses.map((T) => p.sample(run.u, run.dt, T).toFixed(3)).join("  "));
});
