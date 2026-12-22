"""Numbers shown in the talk, taken from the analysis (never typed by hand).

Measurements come from results/ (written by coilgun-measure). Model curves are
computed with the coilgun package, with the same settings as coilgun-compare,
and cached in slides/assets/model_curves.npz (delete it to recompute).
"""
import csv
import json
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
ASSETS = ROOT / "slides" / "assets"
CURVES = ASSETS / "model_curves.npz"


@cache
def measured():
    """pulse [s], exit speed u [m/s], statistical error [m/s]."""
    with open(RESULTS / "exit_speeds.csv") as fh:
        rows = list(csv.DictReader(fh))
    col = lambda k: np.array([float(r[k]) for r in rows])
    return col("pulse_ms") * 1e-3, col("u_exit"), col("u_exit_err_stat")


@cache
def track(pulse_ms):
    """Fitted track of one launch: time [s] and distance along the path [m]."""
    t = next(t for t in json.load(open(RESULTS / "tracks.json")) if t["pulse_ms"] == pulse_ms)
    return np.array(t["t_s"]), np.array(t["distance_m"])


@cache
def curves():
    """Model quantities used by the scenes, as a dict of arrays."""
    if CURVES.exists():
        return dict(np.load(CURVES))
    import os
    from scipy.special import j0

    from coilgun import compare as c
    from coilgun.models import Model2, model1_coenergy

    os.chdir(ROOT)                                  # compare.py paths are relative to the root
    pulse, _, _ = measured()
    field = c.coil_field()
    m2 = Model2(c.SLUG, **c.MODEL2_RESOLUTION)
    W = {"1": model1_coenergy(c.Z_GRID, c.COIL, c.SLUG, c.MU_R, c.CURRENT_A),
         "2": m2.coenergy(m2.projections(c.Z_GRID, field, c.CURRENT_A), c.MU_R)}
    out = dict(z=c.Z_GRID, T=c.T_PLOT, pulse=pulse, z_start=c.Z_START,
               bz=c.COIL.bz_axis(c.Z_GRID, c.CURRENT_A), dbz=c.COIL.dbz_axis(c.Z_GRID, c.CURRENT_A),
               nm=c.SLUG.demag_factor(), chi_eff=c.SLUG.chi_eff(c.MU_R), mu_r=c.MU_R)
    for k, w in W.items():
        launch = c.Launch(c.Z_GRID, w, c.SLUG.mass, c.Z_START)
        out[f"W{k}"] = w
        out[f"u{k}_curve"] = np.array([launch.exit_speed(T) for T in c.T_PLOT])
        out[f"u{k}"] = np.array([launch.exit_speed(T) for T in pulse])
        out[f"best{k}"] = np.array(launch.best_pulse())
        sol_t = np.linspace(0, 0.09, 361)
        from scipy.integrate import solve_ivp
        sol = solve_ivp(launch._rhs, (0, 0.09), [c.Z_START, 0.0], t_eval=sol_t, rtol=1e-9, max_step=2e-4)
        out[f"zt{k}"] = sol.y[0]                    # z(t) with the current left on
    out["t_sol"] = np.linspace(0, 0.09, 361)

    # Model II magnetization inside the slug, slug centre at the coil entry face
    zs = c.Z_START
    x = m2.solve(c.MU_R - 1, m2.projections(np.array([zs]), field, c.CURRENT_A))[:, 0]
    p = x[:m2.nz * m2.Nz].reshape(m2.nz, m2.Nz)
    r = np.linspace(0, c.SLUG.radius, 24)
    out["Mz_map"] = p @ np.array([j0(b * r / c.SLUG.radius) for b in m2.beta])   # (nz, nr)
    hc = m2.projections(np.array([zs]), field, c.CURRENT_A)[:m2.nz * m2.Nz, 0].reshape(m2.nz, m2.Nz)
    out["Hc_avg"] = hc[:, 0] / m2.nu[0]           # cell-averaged coil H_z
    out["Mz_model1"] = c.SLUG.chi_eff(c.MU_R) * out["Hc_avg"].mean()
    np.savez(CURVES, **out)
    return out


@cache
def cst_speeds():
    """Exit speed with the CST force: (curve over T_PLOT, values at the measured pulses)."""
    from coilgun import compare as c, cst

    cst.FOLDER = ROOT / "CST"
    w = cst.coenergy(c.Z_GRID)
    return c.speeds(w, c.T_PLOT)[0], c.speeds(w, measured()[0])[0]


@cache
def pinn_speeds():
    """Exit speed with the network's co-energy: (curve over T_PLOT, values at the measured pulses)."""
    from coilgun import compare as c, pinn

    pinn.WEIGHTS = ROOT / "PINN" / "weights.json"
    w = pinn.hardware(c.Z_GRID, c.COIL, c.SLUG, c.MU_R, c.CURRENT_A)[0]
    return c.speeds(w, c.T_PLOT)[0], c.speeds(w, measured()[0])[0]


@cache
def pinn_designs():
    """(coil length, inner radius) [mm] of every training design: from CST, from Model II."""
    import sys

    sys.path.append(str(ROOT / "PINN"))
    import train

    net, s = json.loads(train.OUT.read_text()), train.splits()
    m = s["m2_train"]
    m = m[np.isin(m[:, 0], np.unique(m[:, 0])[: net["modelIIDesigns"]])]
    return tuple(np.unique(d[:, [0, 5, 3]], axis=0)[:, 1:] for d in (s["cst_train"], m))


def trajectory(pulse, model=2):
    """Slug centre z(t) [m] for an ideal pulse of length `pulse` [s], with the force of Model I or II."""
    from scipy.integrate import solve_ivp

    from coilgun.compare import SLUG, Z_START
    from coilgun.models import Launch

    c = curves()
    launch = Launch(c["z"], c[f"W{model}"], SLUG.mass, Z_START)
    on = solve_ivp(launch._rhs, (0, pulse), [Z_START, 0.0], dense_output=True, rtol=1e-9, max_step=2e-4)
    z_off, u_off = on.y[:, -1]
    return lambda t: float(on.sol(t)[0]) if t <= pulse else z_off + u_off * (t - pulse)
