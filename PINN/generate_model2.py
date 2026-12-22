"""Model II training designs around the hardware coil, in the format of cst_data/coil_gun_dataset.csv.

The CST designs are small, tight coils; the hardware coil is far outside their range.
These designs, computed with Model II (coilgun.models), cover it.

CST's co-energy is that of the whole field, so the coil's own energy is added to Model II's
slug term:  Wco = 1/2 L I^2 + 1/2 Int M . Bc dV.  The force is dWco/dzc.
The hardware design itself is never written: it is kept for testing.

    uv run python PINN/generate_model2.py             # -> PINN/model2_data/model2_dataset.csv
    uv run python PINN/generate_model2.py --check     # Model II against the CST designs
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.special import itj0y0, j0
from scipy.stats import qmc

from coilgun.models import MU0, Coil, Model2, Slug

HERE = Path(__file__).resolve().parent
CST_DATA = HERE / "cst_data" / "coil_gun_dataset.csv"
OUT = HERE / "model2_data" / "model2_dataset.csv"
COLUMNS = ["design_id", "zc", "rs", "rin", "rout", "Lc", "Ls", "mur", "Nt", "Icoil", "Fz", "Wco"]
N_TURNS, CURRENT = 160, 5.0                  # as in the CST data; everything scales with (Nt Icoil)^2
N_DESIGNS, N_POSITIONS, FIRST_ID, SEED = 200, 12, 1001, 7
# ranges [mm]: slug radius, inner radius, winding thickness, coil length, slug length; log10(mu_r)
LOW = (1.2, 7.0, 5.0, 35.0, 12.0, np.log10(50))
HIGH = (3.0, 20.0, 20.0, 75.0, 40.0, np.log10(2000))


def coil_energy(coil, current):
    """Energy of the coil's own field, 1/2 L I^2, from the Hankel form of its vector potential."""
    x, w = np.polynomial.legendre.leggauss(16)
    edges = np.linspace(0, 400 / coil.r1, 1601)
    k = ((x + 1) / 2 * np.diff(edges)[:, None] + edges[:-1, None]).ravel()
    wk = (w / 2 * np.diff(edges)[:, None]).ravel()

    def s(r):                                 # Int_0^r r' J1(k r') dr'
        q = k * r
        return (itj0y0(q)[0] - q * j0(q)) / k ** 2

    j = coil.n_turns * current / (coil.length * (coil.r2 - coil.r1))
    kl = k * coil.length
    return np.pi * MU0 * j ** 2 * np.sum(wk * (s(coil.r2) - s(coil.r1)) ** 2 * (kl + np.expm1(-kl)) / k ** 2)


def solve(design):
    """Rows for one design: (id, positions [mm], rs, rin, rout, Lc, Ls, mur)."""
    ident, zc, rs, rin, rout, lc, ls, mur = design
    coil = Coil(N_TURNS, lc * 1e-3, rin * 1e-3, rout * 1e-3)
    slug = Slug(ls * 1e-3, rs * 1e-3, 1.0)
    model = Model2(slug, nz=80, n_modes_z=3, n_modes_r=2)
    reach = np.abs(zc).max() * 1e-3 + slug.length / 2 + 2e-3
    r, z = np.linspace(0, slug.radius, 7), np.linspace(-reach, slug.length / 2 + 2e-3, 141)
    b_r, b_z = coil.field(*np.meshgrid(r, z, indexing="ij"), 1.0, n_layers=16)
    f_r, f_z = RectBivariateSpline(r, z, b_r), RectBivariateSpline(r, z, b_z)

    def field(rr, zz, current):
        return current * f_r(rr, zz, grid=False), current * f_z(rr, zz, grid=False)

    h = 0.25e-3
    zs = np.concatenate([zc * 1e-3 - h, zc * 1e-3, zc * 1e-3 + h])
    w_minus, w_mid, w_plus = model.coenergy(model.projections(zs, field, CURRENT), mur).reshape(3, -1)
    own = coil_energy(coil, CURRENT)
    return [[ident, q, rs, rin, rout, lc, ls, mur, N_TURNS, CURRENT, f, own + w]
            for q, f, w in zip(zc, (w_plus - w_minus) / (2 * h), w_mid)]


def designs():
    """Latin-hypercube designs; positions sampled as in the CST data (clustered near the centre)."""
    rng = np.random.default_rng(SEED)
    pts = qmc.scale(qmc.LatinHypercube(6, seed=SEED).random(N_DESIGNS), LOW, HIGH)
    out = []
    for i, (rs, rin, wall, lc, ls, log_mu) in enumerate(pts):
        t = (np.arange(N_POSITIONS) + rng.uniform(-0.3, 0.3, N_POSITIONS)) / (N_POSITIONS - 1)
        t[-1] = 1.0
        zc = -((ls + lc) / 2 + 15) * np.cos(np.pi / 2 * np.clip(t, 0, 1))
        out.append((FIRST_ID + i, zc, rs, rin, rin + wall, lc, ls, 10 ** log_mu))
    return out


def check():
    d = np.genfromtxt(CST_DATA, delimiter=",", names=True)
    jobs = []
    for i in (0, 5, 17, 33, 48, 62, 81, 99, 110, 120):
        m = d[d["design_id"] == i]
        jobs.append((i, m["zc"], *(float(m[k][0]) for k in ("rs", "rin", "rout", "Lc", "Ls", "mur"))))
    print("design  gap[mm]   force: Model II vs CST (rms, % of peak)   co-energy: mean difference")
    with ProcessPoolExecutor(6) as pool:
        for job, rows in zip(jobs, pool.map(solve, jobs)):
            m, rows = d[d["design_id"] == job[0]], np.array(rows)
            e = np.sqrt(np.mean((rows[:, 10] - m["Fz"]) ** 2)) / np.abs(m["Fz"]).max()
            print(f"{job[0]:4d} {job[3] - job[2]:8.2f} {100 * e:18.2f} {100 * np.mean(rows[:, 11] / m['Wco'] - 1):38.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    if ap.parse_args().check:
        check()
    else:
        OUT.parent.mkdir(exist_ok=True)
        with ProcessPoolExecutor(6) as pool, open(OUT, "w", newline="") as fh:
            out = csv.writer(fh)
            out.writerow(COLUMNS)
            for rows in pool.map(solve, designs()):
                assert np.isfinite(rows).all(), f"design {rows[0][0]}: not a number"
                out.writerows([[r[0], *(f"{v:.8g}" for v in r[1:])] for r in rows])
        print("wrote", OUT)
