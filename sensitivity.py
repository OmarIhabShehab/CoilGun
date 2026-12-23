"""Numbers of Section 5 of the project report: what each assumption costs.

Uses the coilgun package and changes nothing in it. Run from the project root:
    uv run python sensitivity.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from coilgun import compare as c, cst
from coilgun.models import MU0, Launch, Model2, Slug, model1_coenergy

sys.path.append(str(Path("PINN")))
from generate_model2 import coil_energy  # noqa: E402

Z, COIL, SLUG, I, MU_R, START = c.Z_GRID, c.COIL, c.SLUG, c.CURRENT_A, c.MU_R, c.Z_START
PULSE, MEASURED, _ = c.load_measurements()
AXIS = c.coil_field()


def model2(slug=SLUG, mu_r=MU_R, field=AXIS, **resolution):
    model = Model2(slug, **(resolution or c.MODEL2_RESOLUTION))
    nodes = 40 if model.nz == 1 else 2
    return model.coenergy(model.projections(Z, field, I, n_zq=nodes), mu_r)


def report(label, w, mass=SLUG.mass, start=START):
    launch = Launch(Z, w, mass, start)
    u = np.array([launch.exit_speed(T) for T in PULSE])
    t_best, u_best = launch.best_pulse()
    work = np.interp(0, Z, w) - np.interp(start, Z, w)
    error = 100 * np.mean(np.abs(u - MEASURED) / MEASURED)
    print(f"{label:<34} work {work * 1e3:.3f} mJ  best {t_best * 1e3:4.1f} ms  max {u_best:.3f} m/s  "
          f"mean |error| {error:4.1f}%  u = {np.round(u, 3)}")


def with_friction(w, decel):
    """Speed when the slug clears the coil, with a constant deceleration along the whole path."""
    force = CubicSpline(Z, w).derivative()
    clear = (COIL.length + SLUG.length) / 2

    def out(t, y):
        return y[0] - clear
    out.terminal = True
    speeds = []
    for T in PULSE:
        def rhs(t, y):
            pull = force(y[0]) / SLUG.mass if t < T else 0.0
            return [y[1], pull - decel if y[1] > 1e-6 or pull > decel else 0.0]
        speeds.append(solve_ivp(rhs, (0, 0.4), [START, 0.0], events=out, max_step=2e-4, rtol=1e-8).y[1, -1])
    return np.array(speeds)


print("5.1 Removing the assumptions of Model I one at a time")
report("Model I", model1_coenergy(Z, COIL, SLUG, MU_R, I))
report("uniform M, averaged coil field", model2(nz=1, n_modes_z=1, n_modes_r=0))
report("Mz free along the slug", model2(nz=160, n_modes_z=1, n_modes_r=0))
full = model2()
report("Model II", full)

print("\n5.2 Model II against CST")
zc, f = cst.force()
near = np.abs(zc) <= 0.045
diff = f[near] - CubicSpline(Z, full).derivative()(zc[near])
print(f"rms difference {np.sqrt(np.mean(diff ** 2)) * 1e3:.2f} mN for |zs| <= 45 mm")
own = coil_energy(COIL, I)
print(f"coil energy {own * 1e3:.2f} mJ (L = {2 * own / I ** 2 * 1e3:.2f} mH), slug term {full.max() * 1e3:.2f} mJ")

print("\n5.3 Sensitivity of Model II")
for mu_r in (100, 200, 1000, 2000):
    report(f"mu_r = {mu_r}", model2(mu_r=mu_r))
for shift in (-3, 3):
    report(f"start moved by {shift:+d} mm", full, start=START + shift * 1e-3)

zl = np.linspace(-0.065, 0.11, 701)
bz = CubicSpline(zl, COIL.field(np.full_like(zl, COIL.r1 - SLUG.radius), zl, 1.0)[1])
report("coil field along the bore floor", model2(field=lambda r, z, i: (np.zeros_like(r), i * bz(z))))

u = with_friction(full, 2.0)
print(f"{'friction, 2 m/s^2 in the bore':<34} mean |error| {100 * np.mean(np.abs(u - MEASURED) / MEASURED):.1f}%  u = {np.round(u, 3)}")

print(f"density from Table 1: {SLUG.mass / SLUG.volume / 1e3:.2f} g/cm3")
report("diameter 2.5 mm, same mass", model2(slug=Slug(SLUG.length, 0.00125, SLUG.mass)))

print("\n5.3 Consistency of the calibration and of the exit event")


def depth_factor(diameter_mm):
    """Inverse-variance mean of the diameter and length estimates (constants of measure.py)."""
    apparent = 1.10 * 3.1                                   # apparent diameter in mm at the wall scale
    f = np.array([apparent / diameter_mm, 1.21])
    s = np.array([0.05 * 3.1 / diameter_mm, 0.08])
    return np.sum(f / s ** 2) / np.sum(1 / s ** 2), np.sum(1 / s ** 2) ** -0.5


for d in (3.1, 2.5):
    print("depth factor for a diameter of %.1f mm: %.3f, error %.3f" % (d, *depth_factor(d)))
thin = Launch(Z, model2(slug=Slug(SLUG.length, 0.00125, SLUG.mass)), SLUG.mass, START)
predicted = np.array([thin.exit_speed(T) for T in PULSE])
rescaled = MEASURED * 1.13 / depth_factor(2.5)[0]
print(f"2.5 mm in the model and the calibration: MAPE {100 * np.mean(np.abs(predicted / rescaled - 1)):.1f}%")
launch = Launch(Z, full, SLUG.mass, START)
for T in PULSE:
    end = solve_ivp(launch._rhs, (0, T), [START, 0.0], rtol=1e-9, max_step=2e-4).y[:, -1]
    left = (COIL.length + SLUG.length) / 2 - end[0]
    loss = end[1] - np.sqrt(end[1] ** 2 - 2 * 2.0 * left)
    print(f"{T * 1e3:.0f} ms: {left * 1e3:.1f} mm left to clear the coil, 2 m/s^2 costs {loss:.3f} m/s")
