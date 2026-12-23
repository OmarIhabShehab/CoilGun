"""Extra checks of the models from the theory report (Appendices A.4, A.5, B, D.8 and E).

Run from the project root:  uv run python theory_checks.py
"""
import csv

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ellipe, ellipk, j0, j1

from coilgun import compare as c
from coilgun.models import MU0, Model2, model1_coenergy

COIL, SLUG, I, MU_R = c.COIL, c.SLUG, c.CURRENT_A, c.MU_R
a, L, half = SLUG.radius, SLUG.length, COIL.length / 2
J = COIL.n_turns * I / (COIL.length * (COIL.r2 - COIL.r1))

# ---- demagnetizing factor: volume average against the closed forms ----------------
nm = SLUG.demag_factor()
chi = lambda n: (MU_R - 1) / (1 + n * (MU_R - 1))
print("demagnetizing factor (value, chi_eff, change of chi_eff)")
for name, n in (("volume average, eq. 19", nm),
                ("on-axis average, eq. 16", 1 - (np.hypot(L, a) - a) / L),
                ("on-axis midplane", 1 - L / np.hypot(L, 2 * a)),
                ("long-rod limit 8a/(3 pi L)", 8 * a / (3 * np.pi * L))):
    print(f"  {name:28s} {n:.4f}  {chi(n):6.2f}  {100 * (chi(n) / chi(nm) - 1):+.1f}%")

# ---- coil field: limits and the off-axis correction ------------------------------
ring = lambda b: MU0 * COIL.n_turns * I / np.sqrt(COIL.length ** 2 + 4 * b ** 2)
print(f"B(0): coil {1e3 * COIL.bz_axis(0., I):.3f} mT, infinite solenoid {1e3 * MU0 * COIL.n_turns * I / COIL.length:.3f} mT, "
      f"thin solenoid at mean radius {1e3 * ring((COIL.r1 + COIL.r2) / 2):.3f} mT")
for z in (c.Z_START, -.0225, 0.):
    d2 = (COIL.dbz_axis(z + 1e-5, I) - COIL.dbz_axis(z - 1e-5, I)) / 2e-5
    ends = COIL.bz_axis(np.array([z - L / 2, z + L / 2]), I) / COIL.bz_axis(z, I)
    print(f"  z = {1e3 * z:6.1f} mm: face correction {-100 * a ** 2 / 8 * d2 / COIL.bz_axis(z, I):+.3f}%, field at slug ends / centre {ends.round(3)}")

# ---- Model II force by three routes -----------------------------------------------
m, field = Model2(SLUG, **c.MODEL2_RESOLUTION), c.coil_field()
w2 = CubicSpline(c.Z_GRID, m.coenergy(m.projections(c.Z_GRID, field, I), MU_R)).derivative()
w1 = CubicSpline(c.Z_GRID, model1_coenergy(c.Z_GRID, COIL, SLUG, MU_R, I)).derivative()

xr, wr = np.polynomial.legendre.leggauss(12)
r, w_r = (xr + 1) / 2 * a, wr / 2 * a
zc = (np.arange(m.nz) + .5) * m.delta - L / 2


def psi(R, Z, r0, z0, i0):
    """r A_phi at (R, Z) of ring currents i0 at (r0, z0)."""
    k2 = 4 * r0 * R / ((r0 + R) ** 2 + (Z - z0) ** 2)
    k = np.sqrt(k2)
    return (i0 * MU0 / np.pi * np.sqrt(r0 * R) / k * ((1 - k2 / 2) * ellipk(k2) - ellipe(k2))).sum()


def routes(zs):
    x = m.solve(MU_R - 1, m.projections(np.array([zs]), field, I))[:, 0]
    p, q = x[:m.nz * m.Nz].reshape(m.nz, m.Nz), x[m.nz * m.Nz:].reshape(m.nz, m.Nr)
    mz = lambda s: p @ np.array([j0(b * s / a) for b in m.beta])
    mr = lambda s: q @ np.array([j1(g * s / a) for g in m.gamma])
    # (M . grad) B_c over the slug, with dBz/dr = dBr/dz in the bore
    R, Z = np.meshgrid(r, zs + zc)
    h = 5e-5
    (br1, bz1), (br0, bz0) = field(R, Z + h, I), field(R, Z - h, I)
    direct = 2 * np.pi * m.delta * ((mr(r) * (br1 - br0) + mz(r) * (bz1 - bz0)) / (2 * h) * r * w_r).sum()
    # reaction on the winding: bound currents of the slug, flux through both coil ends
    n = 40
    edge = np.linspace(0, a, n + 1)
    mid = (edge[1:] + edge[:-1]) / 2
    Mz, Mr = mz(mid), mr(mid)
    i_side = (Mz - np.hstack([Mz[:, 1:], np.zeros((m.nz, 1))])) * m.delta          # -dMz/dr and side wall
    i_face = np.diff(np.vstack([np.zeros(n), Mr, np.zeros(n)]), axis=0) * (a / n)     # dMr/dz and end faces
    r1_, z1_ = np.meshgrid(edge[1:], zs + zc)
    r2_, z2_ = np.meshgrid(mid, zs - L / 2 + np.arange(m.nz + 1) * m.delta)
    src = [np.concatenate([u.ravel(), v.ravel()]) for u, v in ((r1_, r2_), (z1_, z2_), (i_side, i_face))]
    xs, ws = np.polynomial.legendre.leggauss(16)
    rw = COIL.r1 + (xs + 1) / 2 * (COIL.r2 - COIL.r1)
    flux = sum(w * (psi(R0, half, *src) - psi(R0, -half, *src)) for R0, w in zip(rw, ws / 2 * (COIL.r2 - COIL.r1)))
    return direct, -2 * np.pi * J * flux, mr(np.array([a]))[:, 0]


print("Model II force (mN): dW/dz, integral over the slug, reaction on the coil")
for zs in (c.Z_START, -.0225, -.010, .010):
    d, react, mra = routes(zs)
    f = float(w2(zs))
    print(f"  z = {1e3 * zs:6.1f}: {1e3 * f:8.3f} {1e3 * d:8.3f} {1e3 * react:8.3f}   ({100 * (d / f - 1):+.2f}%, {100 * (react / f - 1):+.2f}%)")
print(f"  Mr at the side wall, first and last slice: {mra[0]:.3g}, {mra[-1]:.3g} A/m")

# ---- weak material in a uniform field ------------------------------------------------
eps = 1e-3
h = np.zeros(m.nz * (m.Nz + m.Nr))
h[:m.nz * m.Nz:m.Nz] = m.nu[0]
x = m.solve(eps, h)[:m.nz * m.Nz:m.Nz].mean()
print(f"weak slug: Nm from Model II {(1 - x / eps) / eps:.5f}, from eq. 19 {nm:.5f}")

# ---- effect of a wrong current: force scales as I^2 ------------------------------------
rows = list(csv.DictReader(open("results/exit_speeds.csv")))
T, u = np.array([float(q["pulse_ms"]) for q in rows]) * 1e-3, np.array([float(q["u_exit"]) for q in rows])
W = m.coenergy(m.projections(c.Z_GRID, field, I), MU_R)
for s in (.9, .95, 1, 1.05, 1.1):
    v = c.speeds(W * s ** 2, T)[0]
    print(f"I = {s * I:.1f} A: MAPE {100 * np.mean(abs(v / u - 1)):.1f}%, highest speed {c.speeds(W * s ** 2, np.linspace(.03, .07, 161))[0].max():.3f}, u {v.round(3)}")
