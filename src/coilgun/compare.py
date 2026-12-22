"""Compare the measured exit speeds with Model I, Model II (TheoryReport.pdf), CST and the PINN.

Launch simulation
-----------------
The slug starts at rest with its centre at the coil's entry face (z = -l/2).
The current is an ideal pulse, I for 0 < t < T and zero afterwards. While it
is on, m z'' = Fz(z) = dW/dz, with W the magnetic coenergy of the slug (see
models.py). The exit speed is the speed at t = T. Friction is neglected.

Cases
-----
* Model I (report eq. 4) and Model II (report Appendix D), slug on the coil axis.
* CST: the force from the CST simulation of the same coil and slug (see cst.py).
* PINN: a network trained on CST and Model II designs, not on this coil (see pinn.py).
* All use mu_r = 500, an average over common steels.
For each pulse the script reports the prediction and its error relative to the
measurement.

Run from the project root, after coilgun-measure:
    uv run coilgun-compare             # reads and writes results/ (about 10 s; 1 min the first time)
    uv run coilgun-compare --check     # the report's consistency checks and convergence
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from . import cst, pinn
from .models import Coil, CoilFieldGrid, Launch, Model2, Slug, model1_coenergy

RESULTS = Path("results")                          # relative to the working directory
CACHE = Path(".cache") / "coil_field_per_amp.npz"  # tabulated coil field, rebuilt if missing

# --------------------------------------------------------------------------
# Hardware (given)
# --------------------------------------------------------------------------
COIL = Coil(n_turns=300, length=0.055, r1=0.030 / 2, r2=0.060 / 2)
SLUG = Slug(length=0.0185, radius=0.0031 / 2, mass=0.703e-3)
CURRENT_A = 4.0
Z_START = -COIL.length / 2                 # slug centre at the coil's entry face

# Not measured: an average over common steels.
MU_R = 500.0

# --------------------------------------------------------------------------
# Numerics
# --------------------------------------------------------------------------
Z_GRID = np.arange(-0.045, 0.090 + 1e-9, 5e-4)   # slug-centre positions for W(z)
MODEL2_RESOLUTION = dict(nz=160, n_modes_z=4, n_modes_r=4)
T_PLOT = np.linspace(0.010, 0.090, 81)


def load_measurements():
    with open(RESULTS / "exit_speeds.csv") as fh:
        rows = list(csv.DictReader(fh))
    pulse = np.array([float(r["pulse_ms"]) for r in rows]) * 1e-3
    u = np.array([float(r["u_exit"]) for r in rows])
    err = np.array([float(r["u_exit_err_stat"]) for r in rows])
    return pulse, u, err


def speeds(W, pulses):
    launch = Launch(Z_GRID, W, SLUG.mass, Z_START)
    return np.array([launch.exit_speed(T) for T in pulses]), launch


def coil_field():
    """Coil field tabulated over the slug's cross-section (cached)."""
    return CoilFieldGrid(COIL, CACHE, r_max=1.1 * SLUG.radius, dr=5e-5)


# ==========================================================================
def run_comparison():
    pulse, u, err = load_measurements()
    field = coil_field()
    model = Model2(SLUG, **MODEL2_RESOLUTION)

    print(f"Slug: Nm = {SLUG.demag_factor():.4f}, Model I chi_eff <= 1/Nm = {1 / SLUG.demag_factor():.2f}")
    print(f"Coil field on the axis: {COIL.bz_axis(0, CURRENT_A) * 1e3:.2f} mT at the centre, "
          f"{COIL.bz_axis(Z_START, CURRENT_A) * 1e3:.2f} mT at the start\n")

    W = {"Model I": model1_coenergy(Z_GRID, COIL, SLUG, MU_R, CURRENT_A),
         "Model II": model.coenergy(model.projections(Z_GRID, field, CURRENT_A), MU_R),
         "CST": cst.coenergy(Z_GRID),
         "PINN": pinn.hardware(Z_GRID, COIL, SLUG, MU_R, CURRENT_A)[0]}

    print(f"mu_r = {MU_R:g}, slug diameter {2 * SLUG.radius * 1e3:.1f} mm\n")
    print(f"{'model':<10} {'work start->centre':>19} {'best pulse':>11} {'max speed':>10} "
          f"{'mean |error|':>13} {'RMS error':>10}")
    pred, curves = {}, {}
    for label, w in W.items():
        pred[label], launch = speeds(w, pulse)
        curves[label] = speeds(w, T_PLOT)[0]
        t_best, u_best = launch.best_pulse()
        work = np.interp(0, Z_GRID, w) - np.interp(Z_START, Z_GRID, w)
        rel = (pred[label] - u) / u
        print(f"{label:<10} {work * 1e3:>16.3f} mJ {t_best * 1e3:>8.1f} ms {u_best:>6.3f} m/s "
              f"{np.abs(rel).mean() * 100:>12.1f}% {np.sqrt((rel ** 2).mean()) * 100:>9.1f}%")

    print(f"\n{'pulse':>6} {'measured':>13}" + "".join(f" {k + ' (error)':>22}" for k in W))
    for i, T in enumerate(pulse):
        cells = "".join(f" {pred[k][i]:>11.3f} ({(pred[k][i] - u[i]) / u[i] * 100:+6.1f}%)" for k in W)
        print(f"{T * 1e3:>4.0f} ms {u[i]:>6.2f} ± {err[i]:.2f}{cells}")

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "model_comparison.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["# slug on axis, centre starting at the coil entry face; ideal 4 A pulse; "
                    f"no friction; mu_r = {MU_R:g}; slug diameter {2 * SLUG.radius * 1e3:.1f} mm"])
        w.writerow(["pulse_ms", "u_measured", "u_measured_err"]
                   + [c for k in W for c in (f"u_{k.replace(' ', '_')}", f"error_{k.replace(' ', '_')}_pct")])
        for i, T in enumerate(pulse):
            w.writerow([round(T * 1e3), round(u[i], 4), round(err[i], 4)]
                       + [x for k in W for x in (round(pred[k][i], 4), round((pred[k][i] - u[i]) / u[i] * 100, 2))])
    plot(pulse, u, err, curves, RESULTS / "model_comparison.png")
    print(f"\nwrote {RESULTS}/model_comparison.csv and model_comparison.png")


def plot(pulse, u, err, curves, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"Model I": dict(color="#e07a5f"), "Model II": dict(color="#1f6fb2"),
             "CST": dict(color="#2a9d8f", ls="--"), "PINN": dict(color="#d4900f", ls="", marker="o", mfc="white", ms=4, markevery=2)}
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for label, curve in curves.items():
        ax.plot(T_PLOT * 1e3, curve, lw=2, label=label, **style[label])
    ax.errorbar(pulse * 1e3, u, yerr=err, fmt="o", color="#1f2a37", ms=7, mec="white", mew=1.5,
                capsize=3, label="measured", zorder=5)
    ax.set_xlabel("pulse length (ms)", color="#666666")
    ax.set_ylabel("exit speed (m/s)", color="#666666")
    ax.set_ylim(0, 1.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, fontsize=9, loc="lower center", ncol=5)
    ax.set_title(f"Exit speed vs pulse length: 4 A ideal pulse, μr = {MU_R:g}, "
                 "slug on the axis starting at the coil entry", fontsize=10, loc="left", color="#191919")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# ==========================================================================
def run_checks():
    """Report Appendix D.8 checks, coil-field validation and convergence."""
    field = coil_field()
    print("Coil field: closed-form sheet sum vs analytic on-axis formula (eq. 2)")
    for z in (0.0, -COIL.length / 2, 0.05):
        b = COIL.field(np.array(0.0), np.array(z), CURRENT_A)[1]
        print(f"  z = {z * 1e3:6.1f} mm: {float(b) * 1e3:.5f} vs {COIL.bz_axis(z, CURRENT_A) * 1e3:.5f} mT")

    nm = SLUG.demag_factor()
    m1 = Model2(SLUG, nz=1, n_modes_z=1, n_modes_r=0)
    print(f"\n(iii) one cell, one mode: -G/nu = {-m1.G[0, 0] / m1.nu[0]:.6f}  vs  Nm = {nm:.6f}")

    m = Model2(SLUG, nz=40, n_modes_z=3, n_modes_r=2)
    asym = np.abs(m.G - m.G.T).max() / np.abs(m.G).max()
    w = np.diag(m.W ** -0.5)
    eig = np.linalg.eigvalsh(-w @ m.G @ w)
    print(f"(i)   reciprocity: max|G - G^T| / max|G| = {asym:.1e};  "
          f"eigenvalues of -W^-1/2 G W^-1/2 in [{eig.min():.4f}, {eig.max():.4f}] (must be inside (0, 1))")

    chi, h0 = 1e-3, 1.0
    h = np.zeros(m.W.size)
    h[0:m.nz * m.Nz:m.Nz] = h0 * m.nu[0]          # uniform Hz projects onto phi_0 only
    p0 = m.solve(chi, h)[0:m.nz * m.Nz:m.Nz]
    print(f"(ii)  weak material: mean p_j0 / [chi H0 (1 - chi Nm)] = {p0.mean() / (chi * h0 * (1 - chi * nm)):.8f}")

    print(f"\n(u)   convergence of the work from start to centre (mu_r = {MU_R:g}):")
    for res in [(20, 2, 1), (40, 3, 2), (80, 3, 2), (160, 3, 2), (160, 4, 4), (240, 4, 4)]:
        mm = Model2(SLUG, nz=res[0], n_modes_z=res[1], n_modes_r=res[2])
        zs = np.array([Z_START, 0.0])
        W = mm.coenergy(mm.projections(zs, field, CURRENT_A), MU_R)
        print(f"      nz = {res[0]:3d}, Nz = {res[1]}, Nr = {res[2]}: {(W[1] - W[0]) * 1e3:.4f} mJ")
    W1 = model1_coenergy(np.array([Z_START, 0.0]), COIL, SLUG, MU_R, CURRENT_A)
    print(f"      Model I for reference: {(W1[1] - W1[0]) * 1e3:.4f} mJ")


def main() -> None:
    global RESULTS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="run the consistency checks instead")
    ap.add_argument("--results", type=Path, default=RESULTS,
                    help="folder with exit_speeds.csv, also used for the output (default: results)")
    args = ap.parse_args()
    RESULTS = args.results
    run_checks() if args.check else run_comparison()


if __name__ == "__main__":
    main()
