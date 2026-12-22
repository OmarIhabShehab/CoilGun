"""Write everything the website reads, from the analysis (nothing typed by hand).

    uv run --group slides python website/tools/export.py
        -> website/site/data/data.json       hardware, measured speeds, CST force, network, title glyphs
        -> website/test/reference.json       Python results that the JavaScript port is tested against
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "slides" / "scenes"))

from coilgun import compare as c, cst, pinn  # noqa: E402
from coilgun.models import Coil, Launch, Model2, Slug, model1_coenergy  # noqa: E402
from scipy.interpolate import CubicSpline, RectBivariateSpline  # noqa: E402

DESIGNS = [  # N, l, r1, r2, a, L [mm], mu_r: the hardware, then very different coils
    (300, 55, 15, 30, 1.55, 18.5, 500), (160, 25, 5.5, 10.3, 3.95, 61.3, 100), (400, 80, 8, 16, 3, 12, 2000), (120, 30, 22, 40, 2, 40, 50)]


def glyphs(text):
    """Outlines of a LaTeX text, as Manim draws them: per glyph a list of cubic Beziers."""
    import tempfile

    from manim import Tex, config
    import style  # noqa: F401  (sets the talk's TeX template)
    config.media_dir = tempfile.mkdtemp()
    m = Tex(text)
    m.scale(1 / m.height).move_to([0, 0, 0])
    out = []
    for g in m.family_members_with_points():
        p = np.round(g.points[:, :2], 4)
        out.append([p[i:i + 4].ravel().tolist() for i in range(0, len(p), 4)])
    return dict(width=round(float(m.width), 4), glyphs=out)


def main():
    pulse, u, err = c.load_measurements()
    zc, f = cst.force()
    net = json.loads(pinn.WEIGHTS.read_text())
    hw = dict(N=c.COIL.n_turns, l=c.COIL.length, r1=c.COIL.r1, r2=c.COIL.r2, a=c.SLUG.radius, L=c.SLUG.length,
              mass=c.SLUG.mass, mur=c.MU_R, I=c.CURRENT_A)
    keep = np.linspace(-0.08, 0, 81)
    data = dict(hardware=hw, measured=[dict(T=float(a), u=float(b), err=float(e)) for a, b, e in zip(pulse, u, err)],
                cst=dict(z=keep.round(4).tolist(), F=[float(f"{v:.5g}") for v in CubicSpline(zc, f)(keep)]),
                net={k: net[k] for k in ("xMean", "xStd", "yMean", "yStd")}
                | dict(weights=[np.round(w, 7).tolist() for w in net["weights"]], biases=[np.round(b, 7).tolist() for b in net["biases"]]),
                title=glyphs("Coil Gun"))
    (ROOT / "website/site/data/data.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))

    ref = []
    for n, l, r1, r2, a, L, mur in DESIGNS:
        coil, slug = Coil(n, l * 1e-3, r1 * 1e-3, r2 * 1e-3), Slug(L * 1e-3, a * 1e-3, c.SLUG.mass)
        zs = np.linspace(-(l + L) / 2 * 1e-3 - 0.012, 0, 45)
        z_all = np.concatenate([zs, -zs[-2::-1]])
        m2 = Model2(slug, nz=100, n_modes_z=4, n_modes_r=3)
        rg, zg = np.linspace(0, 1.05 * a * 1e-3, 7), np.linspace(-0.115, 0.115, 461)      # the field, tabulated across the slug
        tables = [RectBivariateSpline(rg, zg, b) for b in coil.field(*np.meshgrid(rg, zg, indexing="ij"), 1.0, n_layers=20)]
        field = lambda r, z, i: tuple(i * t(r, z, grid=False) for t in tables)
        h = m2.projections(z_all, field, 1.0)
        W1, W2 = model1_coenergy(z_all, coil, slug, mur, 1.0), m2.coenergy(h, mur)
        row = dict(N=n, l=l * 1e-3, r1=r1 * 1e-3, r2=r2 * 1e-3, a=a * 1e-3, L=L * 1e-3, mur=mur, z=zs.tolist(), nm=slug.demag_factor(),
                   b=[[r * 1e-3, z * 1e-3, *(float(v) for v in coil.field(r * 1e-3, z * 1e-3, 1.0))] for r, z in ((0, 0), (a, l / 2), (r1 * 0.9, l / 3))],
                   F1=CubicSpline(z_all, W1).derivative()(zs).tolist(), F2=CubicSpline(z_all, W2).derivative()(zs).tolist(),
                   Fnet=pinn.predict(net, zs * 1e3, a, r1, r2, l, L, mur, n)[1].tolist())
        ref.append(row)
    I2 = c.CURRENT_A ** 2
    hwref = ref[0]
    z_all = np.concatenate([hwref["z"], -np.array(hwref["z"])[-2::-1]])
    F2 = np.array(hwref["F2"])
    W = CubicSpline(z_all, np.concatenate([F2, -F2[-2::-1]]) * I2).antiderivative()
    speeds = [Launch(z_all, W(z_all), c.SLUG.mass, c.Z_START).exit_speed(t) for t in pulse]
    (ROOT / "website/test/reference.json").write_text(json.dumps(dict(designs=ref, pulses=pulse.tolist(), speeds2=speeds)))


if __name__ == "__main__":
    main()
