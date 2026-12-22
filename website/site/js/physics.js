// Physics of the coil gun, ported from src/coilgun/models.py and pinn.py.
// SI units throughout. Everything is computed per ampere: B and M scale with I, forces with I^2.
// Tested against the Python code in website/test/physics.test.mjs.

export const MU0 = 4e-7 * Math.PI;

// ---- numerics -------------------------------------------------------------------------------
export function gauss(n) {                       // Gauss-Legendre nodes and weights on [-1, 1]
  const x = new Float64Array(n), w = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let t = Math.cos(Math.PI * (i + 0.75) / (n + 0.5)), d = 1;
    for (let it = 0; it < 50; it++) {
      let p0 = 1, p1 = t;
      for (let k = 2; k <= n; k++) [p0, p1] = [p1, ((2 * k - 1) * t * p1 - (k - 1) * p0) / k];
      d = n * (t * p1 - p0) / (t * t - 1);
      const s = p1 / d;
      t -= s;
      if (Math.abs(s) < 1e-15) break;
    }
    x[n - 1 - i] = t;
    w[n - 1 - i] = 2 / ((1 - t * t) * d * d);
  }
  return [x, w];
}

export function j0(x) {
  x = Math.abs(x);
  if (x < 8) {
    const y = x * x;
    return (57568490574 + y * (-13362590354 + y * (651619640.7 + y * (-11214424.18 + y * (77392.33017 + y * -184.9052456))))) /
           (57568490411 + y * (1029532985 + y * (9494680.718 + y * (59272.64853 + y * (267.8532712 + y)))));
  }
  const z = 8 / x, y = z * z, t = x - 0.785398164;
  return Math.sqrt(0.636619772 / x) * (
    Math.cos(t) * (1 + y * (-0.1098628627e-2 + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)))) -
    z * Math.sin(t) * (-0.1562499995e-1 + y * (0.1430488765e-3 + y * (-0.6911147651e-5 + y * (0.7621095161e-6 - y * 0.934935152e-7)))));
}

export function j1(x) {
  const s = x < 0 ? -1 : 1;
  x = Math.abs(x);
  if (x < 8) {
    const y = x * x;
    return s * x * (72362614232 + y * (-7895059235 + y * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * -30.16036606))))) /
           (144725228442 + y * (2300535178 + y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y)))));
  }
  const z = 8 / x, y = z * z, t = x - 2.356194491;
  return s * Math.sqrt(0.636619772 / x) * (
    Math.cos(t) * (1 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * -0.240337019e-6)))) -
    z * Math.sin(t) * (0.04687499995 + y * (-0.2002690873e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)))));
}

// Bulirsch's generalized complete elliptic integral
function cel(kc, p, c, s) {
  let k = Math.abs(kc), em = 1, pp = Math.sqrt(p), cc = c, ss = s / pp;
  let f = cc;
  cc += ss / pp;
  let g = k / pp;
  ss = 2 * (ss + f * g);
  pp += g;
  g = em;
  em += k;
  let kk = k;
  while (Math.abs(g - k) > g * 1e-7) {
    k = 2 * Math.sqrt(kk);
    kk = k * em;
    f = cc;
    cc += ss / pp;
    g = kk / pp;
    ss = 2 * (ss + f * g);
    pp += g;
    g = em;
    em += k;
  }
  return Math.PI / 2 * (ss + cc * em) / (em * (em + pp));
}

// ---- the coil --------------------------------------------------------------------------------
export class Coil {
  constructor({ N, l, r1, r2 }, layers = 10) {
    Object.assign(this, { N, l, r1, r2 });
    const [x, w] = gauss(layers);
    this.radii = x.map((t) => r1 + (t + 1) / 2 * (r2 - r1));
    this.weights = w.map((t) => t / 2 * MU0 * N / (Math.PI * l));     // mu0 J / pi per ampere
  }

  axis(z) {                                        // B_z on the axis, closed form, per ampere
    const { N, l, r1, r2 } = this;
    const g = (u) => u * Math.log((r2 + Math.hypot(r2, u)) / (r1 + Math.hypot(r1, u)));
    return MU0 * N / (2 * l * (r2 - r1)) * (g(z + l / 2) - g(z - l / 2));
  }

  daxis(z) {
    const { N, l, r1, r2 } = this;
    const h = (u) => {
      const s1 = Math.hypot(r1, u), s2 = Math.hypot(r2, u);
      return Math.log((r2 + s2) / (r1 + s1)) - r2 / s2 + r1 / s1;
    };
    return MU0 * N / (2 * l * (r2 - r1)) * (h(z + l / 2) - h(z - l / 2));
  }

  field(r, z) {                                    // [B_r, B_z] anywhere, per ampere (Derby & Olbert)
    r = Math.max(r, 1e-9);
    let br = 0, bz = 0;
    for (let i = 0; i < this.radii.length; i++) {
      const rp = this.radii[i];
      let gam = (rp - r) / (rp + r);
      if (Math.abs(gam) < 1e-8) gam = 1e-8;
      let sr = 0, sz = 0;
      for (let sign = -1; sign <= 1; sign += 2) {
        const zz = z + sign * this.l / 2;
        const far = zz * zz + (rp + r) ** 2, den = Math.sqrt(far);
        const kc = Math.sqrt((zz * zz + (rp - r) ** 2) / far) || 1e-9;
        sr += sign * rp / den * cel(kc, 1, 1, -1);
        sz += sign * zz / den * cel(kc, gam * gam, 1, gam) * rp / (rp + r);
      }
      br += this.weights[i] * sr;
      bz += this.weights[i] * sz;
    }
    return [br, bz];
  }
}

// Field lines in the quarter plane z, r >= 0, seeded evenly across the bore (as in the talk).
export function fieldLines(coil, n = 7, zMax = 0.17, rMax = 0.075, step = 1.2e-3) {
  const dir = (z, r) => {
    const [br, bz] = coil.field(Math.abs(r), z), b = Math.hypot(br, bz);
    return [bz / b, (r < 0 ? -br : br) / b];
  };
  const lines = [];
  for (let i = 0; i < n; i++) {
    let z = 0, r = (i + 0.5) * coil.r1 / (n + 0.2);
    const pts = [z, r];
    for (let s = 0; s < 400 && z < zMax && r < rMax && (z >= 0 || s < 2); s++) {
      const [a, b] = dir(z, r), [c, d] = dir(z + a * step / 2, r + b * step / 2);
      z += c * step;
      r += d * step;
      pts.push(z, r);
    }
    lines.push(pts);
  }
  return lines;
}

// ---- the slug -----------------------------------------------------------------------------------
export function demagFactor(a, L) {                 // volume-averaged N_m
  const [x, w] = gauss(8);
  let sum = 0;
  for (let p = 0; p < 400; p++) for (let i = 0; i < 8; i++) {
    const t = (p + (x[i] + 1) / 2) * 0.5;
    sum += w[i] * 0.25 * (j1(t) / t) ** 2 * -Math.expm1(-t * L / a);
  }
  return 2 * a / L * sum;
}

// Model I: one average magnetization. Returns force and M per position z (per A^2, per A).
export function model1(coil, { a, L, mur }, zs) {
  const chi = (mur - 1) / (1 + demagFactor(a, L) * (mur - 1)), V = Math.PI * a * a * L;
  return {
    F: zs.map((z) => chi * V / MU0 * coil.axis(z) * coil.daxis(z)),
    M: zs.map((z) => chi * coil.axis(z) / MU0),
  };
}

// ---- Model II: self-consistent magnetization, Fourier-Bessel Galerkin (report Appendix D) ------------
const NZ = 48, MZ = 3, MR = 2;                      // cells, modes of M_z and M_r
export const CELLS = NZ;
const BETA = [0, 3.8317059702075125, 7.015586669815619], GAMMA = [2.404825557695773, 5.520078110286311];
const operators = new Map();

function selfField(a, L) {                         // G in units of the slug's radius, depends on L/a only
  const ratio = L / a, key = ratio.toFixed(5);
  if (operators.has(key)) return operators.get(key);
  const D = ratio / NZ, [x, w] = gauss(8), panels = 2400, h = 0.25, K = panels * 8;
  const nu = BETA.map((b) => j0(b) ** 2 / 2), mu = GAMMA.map((g) => j1(g) ** 2 / 2);
  const j0b = BETA.map(j0), j1g = GAMMA.map(j1);
  const n = NZ * (MZ + MR), G = new Float64Array(n * n), S = MZ + MR;
  const k = new Float64Array(K), P = new Float64Array(K).fill(1), E = new Float64Array(K);
  const src = Array.from({ length: S }, () => new Float64Array(K)), tgt = Array.from({ length: S }, () => new Float64Array(K));
  for (let p = 0, q = 0; p < panels; p++) for (let i = 0; i < 8; i++, q++) {
    const kk = k[q] = (p + (x[i] + 1) / 2) * h, wk = w[i] * h / 4, J0 = j0(kk), J1 = j1(kk);
    E[q] = Math.exp(-kk * D);
    for (let m = 0; m < MZ; m++) {
      const d = kk * kk - BETA[m] ** 2;
      const phi = m === 0 ? J1 / kk : Math.abs(d) < 1e-9 ? nu[m] : kk * J1 * j0b[m] / d;
      src[m][q] = phi;
      tgt[m][q] = phi * wk;
    }
    for (let m = 0; m < MR; m++) {
      const d = kk * kk - GAMMA[m] ** 2, dd = Math.abs(d) < 1e-9 ? 1e-9 : d;
      tgt[MZ + m][q] = -kk * kk * J0 * j1g[m] / dd * wk;
      src[MZ + m][q] = j1g[m] * J0 * kk * kk / dd;
    }
  }
  const B = new Float64Array(S * S), c = new Float64Array(4);
  for (let d = 0; d < NZ; d++) {                     // d = target cell - source cell; d < 0 by parity
    B.fill(0);
    for (let q = 0; q < K; q++) {
      const kk = k[q], e = E[q];
      const e0 = P[q], ep = e0 * e, em = d ? e0 / e : e;   // exp(-k |d| D), |d + 1|, |d - 1|
      if (d && e0 < 1e-300) continue;
      const exp2 = 2 * e0 - ep - em;                       // second differences of the three kernels
      const lam2 = d ? (-2 * e0 + ep + em) / kk : 0;
      const gam2 = d ? -exp2 / (kk * kk) : 2 * (kk * D + Math.expm1(-kk * D)) / (kk * kk);
      c[0] = -exp2 / D; c[1] = lam2 / D; c[2] = lam2 / D; c[3] = gam2 / D;
      for (let t = 0; t < S; t++) {
        const tv = tgt[t][q], row = t < MZ ? 0 : 2;
        const cz = tv * c[row], cr = tv * c[row + 1];
        for (let s = 0; s < MZ; s++) B[t * S + s] += cz * src[s][q];
        for (let s = MZ; s < S; s++) B[t * S + s] += cr * src[s][q];
      }
    }
    for (let j = 0; j < NZ; j++) for (const sd of d ? [d, -d] : [0]) {
      const m = j + sd;
      if (m < 0 || m >= NZ) continue;
      for (let t = 0; t < S; t++) for (let s = 0; s < S; s++) {
        const odd = (t < MZ) !== (s < MZ) && sd < 0 ? -1 : 1;
        const r = t < MZ ? m * MZ + t : NZ * MZ + m * MR + t - MZ, cI = s < MZ ? j * MZ + s : NZ * MZ + j * MR + s - MZ;
        G[r * n + cI] = odd * B[t * S + s];
      }
    }
    for (let q = 0; q < K; q++) P[q] *= E[q];
  }
  const out = { G, n, D, nu, mu };
  if (operators.size > 12) operators.clear();
  operators.set(key, out);
  return out;
}

function factor(A, n) {                             // LU with partial pivoting, in place
  const piv = new Int32Array(n);
  for (let k = 0; k < n; k++) {
    let p = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(A[i * n + k]) > Math.abs(A[p * n + k])) p = i;
    piv[k] = p;
    if (p !== k) for (let j = 0; j < n; j++) [A[k * n + j], A[p * n + j]] = [A[p * n + j], A[k * n + j]];
    for (let i = k + 1; i < n; i++) {
      const f = A[i * n + k] /= A[k * n + k];
      if (f) for (let j = k + 1; j < n; j++) A[i * n + j] -= f * A[k * n + j];
    }
  }
  return (b) => {
    for (let k = 0; k < n; k++) if (piv[k] !== k) [b[k], b[piv[k]]] = [b[piv[k]], b[k]];
    for (let i = 1; i < n; i++) { let s = b[i]; for (let j = 0; j < i; j++) s -= A[i * n + j] * b[j]; b[i] = s; }
    for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let j = i + 1; j < n; j++) s -= A[i * n + j] * b[j]; b[i] = s / A[i * n + i]; }
    return b;
  };
}

// zs must be an even grid from -zMax to 0 (last entry 0). Returns F (per A^2) and M (per A, cells x positions).
export function model2(coil, { a, L, mur }, zs) {
  const { G, n, D, nu, mu } = selfField(a, L), chi = mur - 1;
  const A = new Float64Array(n * n);
  for (let i = 0; i < n * n; i++) A[i] = -chi * G[i];
  for (let j = 0; j < NZ; j++) {
    for (let m = 0; m < MZ; m++) A[(j * MZ + m) * (n + 1)] += nu[m];
    for (let m = 0; m < MR; m++) A[(NZ * MZ + j * MR + m) * (n + 1)] += mu[m];
  }
  const solve = factor(A, n);

  // coil field at the slug's radial nodes, tabulated along z >= 0 (B_z even, B_r odd)
  const NR = 5, [xr, wr] = gauss(NR), dz = 1e-3, rows = Math.ceil((-zs[0] + L / 2) / dz) + 4;
  const tab = Array.from({ length: NR }, () => [new Float64Array(rows), new Float64Array(rows)]);
  for (let i = 0; i < NR; i++) for (let q = 0; q < rows; q++) [tab[i][0][q], tab[i][1][q]] = coil.field((xr[i] + 1) / 2 * a, q * dz);
  const at = (t, z, odd) => {                         // cubic interpolation with parity
    const s = Math.abs(z) / dz, i = Math.floor(s), f = s - i;
    const v = (k) => (k < 0 ? (odd ? -t[-k] : t[-k]) : t[k]);
    const p0 = v(i - 1), p1 = v(i), p2 = v(i + 1), p3 = v(i + 2);
    const y = p1 + f * (p2 - p0) / 2 + f * f * (p0 - 2.5 * p1 + 2 * p2 - p3 / 2) + f * f * f * (1.5 * (p1 - p2) + (p3 - p0) / 2);
    return odd && z < 0 ? -y : y;
  };
  const bz = BETA.map((b) => Array.from(xr, (t, i) => j0(b * (t + 1) / 2) * wr[i] / 4 * (t + 1)));     // includes r dr / a^2
  const br = GAMMA.map((g) => Array.from(xr, (t, i) => j1(g * (t + 1) / 2) * wr[i] / 4 * (t + 1)));
  const W = new Float64Array(zs.length), M = [], off = 0.5 / Math.sqrt(3);
  zs.forEach((zs0, c) => {
    const h = new Float64Array(n);
    for (let j = 0; j < NZ; j++) for (const o of [-off, off]) {
      const z = zs0 - L / 2 + (j + 0.5 + o) * L / NZ;
      for (let i = 0; i < NR; i++) {
        const fz = at(tab[i][1], z, false) / MU0 / 2, fr = at(tab[i][0], z, true) / MU0 / 2;
        for (let m = 0; m < MZ; m++) h[j * MZ + m] += bz[m][i] * fz;
        for (let m = 0; m < MR; m++) h[NZ * MZ + j * MR + m] += br[m][i] * fr;
      }
    }
    const x = solve(h.map((v) => chi * v));
    let s = 0;
    for (let i = 0; i < n; i++) s += x[i] * h[i];
    W[c] = Math.PI * MU0 * D * a ** 3 * s;
    M.push(Float64Array.from({ length: NZ }, (_, j) => x[j * MZ]));
  });
  const step = zs[1] - zs[0], last = zs.length - 1;       // W is even about z = 0
  const w = (i) => W[Math.max(0, i > last ? 2 * last - i : i)];
  const F = zs.map((_, i) => (i === last ? 0 : (8 * (w(i + 1) - w(i - 1)) - (w(i + 2) - w(i - 2))) / (12 * step)));
  F[0] = F[1] = F[2];
  return { F, M };
}

// ---- the network ---------------------------------------------------------------------------------
const BOXES = [                                    // training ranges: a, r1, r2 - r1, l, L [mm], mu_r; r1 - a for CST
  { a: [2.5, 5], w: [2, 10], l: [10, 50], L: [15, 80], mur: [20, 2000], gap: [0.5, 2.5], r1: [3, 7.5] },
  { a: [1.2, 3], w: [5, 20], l: [35, 75], L: [12, 40], mur: [50, 2000], gap: [0, 99], r1: [7, 20] },
];
export function networkKnows({ a, L, mur, r1, r2, l }) {
  const v = { a: a * 1e3, w: (r2 - r1) * 1e3, l: l * 1e3, L: L * 1e3, mur, gap: (r1 - a) * 1e3, r1: r1 * 1e3 };
  return BOXES.some((b) => Object.keys(b).every((k) => v[k] >= b[k][0] - 1e-9 && v[k] <= b[k][1] + 1e-9));
}

export function network(net, { N, a, L, mur, r1, r2, l }, zs) {
  const [am, Lm, r1m, r2m, lm] = [a, L, r1, r2, l].map((v) => v * 1e3), half = (lm + Lm) / 2;
  const nd = 1 - (Math.hypot(Lm, am) - am) / Lm, chi = (mur - 1) / (1 + nd * (mur - 1));
  return zs.map((z) => {
    const zm = z * 1e3;
    if (Math.abs(zm) > half + 15.001) return 0;
    const raw = [(zm / half) ** 2, Math.log(am), Math.log(r1m), Math.log(r2m), Math.log(lm), Math.log(Lm), (am / r1m) ** 2, Math.log(chi), Math.log10(mur)];
    let v = raw.map((x, i) => (x - net.xMean[i]) / net.xStd[i]), d = raw.map((_, i) => (i ? 0 : 1));
    net.weights.forEach((W, k) => {
      const out = net.biases[k].slice(), dout = out.map(() => 0);
      W.forEach((row, i) => row.forEach((x, j) => { out[j] += v[i] * x; dout[j] += d[i] * x; }));
      if (k < net.weights.length - 1) {
        v = out.map(Math.tanh);
        d = dout.map((x, j) => x * (1 - v[j] ** 2));
      } else { v = out; d = dout; }
    });
    return N * N * Math.exp(net.yMean + net.yStd * v[0]) * net.yStd * d[0] * 2 * zm / half ** 2 * 1000 / net.xStd[0];
  });
}

// ---- launch -----------------------------------------------------------------------------------------
// Force table on zs (from -zMax to 0), odd about the centre, zero outside.
export function forceAt(zs, F, z) {
  const s = (-Math.abs(z) - zs[0]) / (zs[1] - zs[0]);
  if (s < 0) return 0;
  const i = Math.min(Math.floor(s), zs.length - 2), f = s - i, last = zs.length - 1;
  const v = (k) => (k < 0 ? F[0] : k > last ? -F[2 * last - k] : F[k]);
  const p0 = v(i - 1), p1 = v(i), p2 = v(i + 1), p3 = v(i + 2);
  const y = p1 + f * (p2 - p0) / 2 + f * f * (p0 - 2.5 * p1 + 2 * p2 - p3 / 2) + f * f * f * (1.5 * (p1 - p2) + (p3 - p0) / 2);
  return z > 0 ? -y : y;
}

// Motion with the current left on. The exit speed for a pulse T is simply u at t = T.
export function launch(zs, F, scale, mass, z0, tEnd = 0.1, dt = 1e-4) {
  const n = Math.round(tEnd / dt), z = new Float64Array(n + 1), u = new Float64Array(n + 1);
  const acc = (x) => scale * forceAt(zs, F, x) / mass;
  z[0] = z0;
  for (let i = 0; i < n; i++) {
    const a1 = acc(z[i]), v2 = u[i] + a1 * dt / 2, a2 = acc(z[i] + u[i] * dt / 2), v3 = u[i] + a2 * dt / 2;
    const a3 = acc(z[i] + v2 * dt / 2), v4 = u[i] + a3 * dt, a4 = acc(z[i] + v3 * dt);
    z[i + 1] = z[i] + dt / 6 * (u[i] + 2 * v2 + 2 * v3 + v4);
    u[i + 1] = u[i] + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4);
  }
  return { z, u, dt };
}

export function sample(arr, dt, t) {
  const s = Math.min(Math.max(t / dt, 0), arr.length - 1), i = Math.min(Math.floor(s), arr.length - 2);
  return arr[i] + (s - i) * (arr[i + 1] - arr[i]);
}

export function grid({ l, L }) {                   // slug positions -zMax ... 0, 1 mm apart
  const n = Math.ceil(Math.max((l + L) / 2 + 0.045, 0.1) / 1e-3);
  return Array.from({ length: n + 1 }, (_, i) => (i - n) * 1e-3);
}
