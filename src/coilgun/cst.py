"""CST results for the hardware coil gun: numbers read off the exported plots.

CST/coil_gun_hardware.cst holds the setup (magnetostatic solver, tetrahedral mesh,
open boundaries) but not the computed values, so the curves are read from the two
exported plots:
    Force_z_slug.png     force on the slug [N] against its centre position zc [mm]
    Work_z_slug_1D.png   running integral of that force [mJ], from zc = -80 mm
One pixel is 0.13 mN and 1.5 uJ; the line's centre is found to a fraction of that.

If the values are exported from CST as text, put them in CST/force.csv (same two
columns) and nothing else has to change.

    uv run python -m coilgun.cst        # plots -> CST/force.csv, CST/work.csv
"""
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

FOLDER = Path("CST")                       # relative to the project root
STEP_MM = 2.5                              # spacing of the CST position sweep

# plot frame in pixels (left, right, top, bottom) and the axis values there
PLOTS = {
    "force": ("Force_z_slug.png", (72, 725, 50, 439), (-80, 80, 25.0, -25.0), "force_mN"),
    "work": ("Work_z_slug_1D.png", (51, 625, 50, 457), (-80, 80, 0.6, 0.0), "work_mJ"),
}


def read_plot(name):
    """(zc [mm], value) of the red curve in every pixel column of a plot."""
    from matplotlib.image import imread

    file, (left, right, top, bottom), (x0, x1, y_top, y_bottom), _ = PLOTS[name]
    rgb = imread(FOLDER / file)[top:bottom + 1, left + 1:right, :3]
    red = rgb[..., 0] - (rgb[..., 1] + rgb[..., 2]) / 2
    red[red < 0.16] = 0
    cols = np.flatnonzero(red.sum(0) > 0)
    row = (red * np.arange(red.shape[0])[:, None]).sum(0)[cols] / red.sum(0)[cols]
    return (x0 + (cols + 1) / (right - left) * (x1 - x0),
            y_top + row / (bottom - top) * (y_bottom - y_top))


def digitize():
    zc = np.arange(-80, 80 + STEP_MM / 2, STEP_MM)
    for name, (*_, column) in PLOTS.items():
        table = np.column_stack([zc, np.interp(zc, *read_plot(name))])
        np.savetxt(FOLDER / f"{name}.csv", table, delimiter=",", fmt=["%.1f", "%.4f"], header=f"zc_mm,{column}", comments="")


def force():
    """Slug centre position [m] and force on the slug [N]."""
    zc, f = np.loadtxt(FOLDER / "force.csv", delimiter=",", skiprows=1).T
    return zc * 1e-3, f * 1e-3


def coenergy(z):
    """Work done by the CST force from zc = -80 mm up to z [J]; constant outside the sweep."""
    zc, f = force()
    return CubicSpline(zc, f).antiderivative()(np.clip(z, zc[0], zc[-1]))


if __name__ == "__main__":
    digitize()
    zc, f = force()
    _, w = np.loadtxt(FOLDER / "work.csv", delimiter=",", skiprows=1).T
    print(f"peak force {f.max() * 1e3:.2f} mN at zc = {zc[f.argmax()] * 1e3:.1f} mm; "
          f"peak work {w.max():.4f} mJ in the plot, {coenergy(0.0) * 1e3:.4f} mJ from the force")
