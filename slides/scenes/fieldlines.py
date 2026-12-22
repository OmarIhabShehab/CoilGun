"""Real field lines of the coil, for drawing.

For an axisymmetric field, field lines in the r-z plane are the contours of the
flux function psi(r, z) = r A_phi(r, z): the flux through a circle of radius r
at height z is 2 pi psi. Equal steps in psi therefore space the lines so that
each carries the same flux, so the line density shows |B| faithfully.

The winding (N turns over l x (r2 - r1)) is represented by a grid of current
loops, each with the exact loop potential
    A_phi = mu0 I' / (pi k) sqrt(r'/r) [(1 - k^2/2) K(k) - E(k)],
    k^2 = 4 r' r / ((r' + r)^2 + (z - z')^2).
"""
from functools import cache

import numpy as np
from scipy.special import ellipe, ellipk

from coilgun.compare import COIL, CURRENT_A
from coilgun.models import MU0


def psi(r, z, n_z=40, n_r=12):
    """Flux function r A_phi [Wb/rad] of the coil at points (r, z), r >= 0."""
    r = np.maximum(np.asarray(r, float), 1e-9)
    z = np.asarray(z, float)
    zp = (np.arange(n_z) + 0.5) / n_z * COIL.length - COIL.length / 2
    rp = COIL.r1 + (np.arange(n_r) + 0.5) / n_r * (COIL.r2 - COIL.r1)
    i_loop = COIL.n_turns * CURRENT_A / (n_z * n_r)
    out = np.zeros(np.broadcast(r, z).shape)
    for a in rp:
        for c in zp:
            m = 4 * a * r / ((a + r) ** 2 + (z - c) ** 2)
            m = np.minimum(m, 1 - 1e-12)
            k = np.sqrt(m)
            out += r * MU0 * i_loop / (np.pi * k) * np.sqrt(a / r) * ((1 - m / 2) * ellipk(m) - ellipe(m))
    return out


@cache
def field_lines(z_range=(-0.11, 0.11), r_max=0.075, n_lines=8, n_grid=(441, 221)):
    """Field lines as (z, r) polylines [m], upper half-plane, each oriented along B.

    The lines are the contours of psi through n_lines points evenly spaced
    across the bore at the coil centre, so the picture reads like a 2-D cut.
    (Equal flux steps would crowd them toward the winding, because in a
    cut the flux of a thin ring grows with r.)
    """
    import contourpy

    z = np.linspace(*z_range, n_grid[0])
    r = np.linspace(0, r_max, n_grid[1])
    Z, R = np.meshgrid(z, r)
    P = psi(R, Z)
    r_seed = COIL.r1 * np.arange(1, n_lines + 1) / (n_lines + 0.6)
    levels = psi(r_seed, np.zeros_like(r_seed))
    gen = contourpy.contour_generator(z, r, P)
    lines = []
    for lv in levels:
        for seg in gen.lines(lv):
            seg = np.asarray(seg)
            if len(seg) < 10:
                continue
            i0 = int(np.argmin(np.abs(seg[:, 0])))
            j = min(i0 + 1, len(seg) - 1)
            inside = seg[i0, 1] < COIL.r1
            dz = seg[j, 0] - seg[max(j - 1, 0), 0]
            # B points along +a_z in the bore and along -a_z outside the winding
            if (dz < 0) == inside:
                seg = seg[::-1]
            lines.append(seg)
    return lines


def winding_loops(n_z=60, n_r=20):
    """Loop positions (r', z') and current per loop representing the winding."""
    zp = (np.arange(n_z) + 0.5) / n_z * COIL.length - COIL.length / 2
    rp = COIL.r1 + (np.arange(n_r) + 0.5) / n_r * (COIL.r2 - COIL.r1)
    return rp, zp, COIL.n_turns * CURRENT_A / (n_z * n_r)


def b_field(r, z, n_z=60, n_r=20):
    """(B_r, B_z) [T] of the coil at (r, z), r >= 0, from the exact loop field:
        B_z = mu0 I' / (2 pi al^2 be) [(r'^2 - r^2 - zeta^2) E + al^2 K]
        B_r = mu0 I' zeta / (2 pi al^2 be r) [(r'^2 + r^2 + zeta^2) E - al^2 K]
    with zeta = z - z', al^2 = (r' - r)^2 + zeta^2, be^2 = (r' + r)^2 + zeta^2, k^2 = 1 - al^2/be^2.
    """
    r = np.maximum(np.asarray(r, float), 1e-9)
    z = np.asarray(z, float)
    rp, zp, i_loop = winding_loops(n_z, n_r)
    br = np.zeros(np.broadcast(r, z).shape)
    bz = np.zeros_like(br)
    c0 = MU0 * i_loop / (2 * np.pi)
    for a in rp:
        for c in zp:
            zeta = z - c
            al2 = (a - r) ** 2 + zeta ** 2
            be2 = (a + r) ** 2 + zeta ** 2
            m = 1 - al2 / be2
            K, E = ellipk(m), ellipe(m)
            be = np.sqrt(be2)
            bz += c0 / (al2 * be) * ((a * a - r * r - zeta ** 2) * E + al2 * K)
            br += c0 * zeta / (al2 * be * r) * ((a * a + r * r + zeta ** 2) * E - al2 * K)
    return br, bz


def b_grid(path, z_max=0.21, r_max=0.06, n=(421, 121)):
    """B tabulated on a (z, r) grid, cached in `path` (an .npz)."""
    from pathlib import Path
    path = Path(path)
    if path.exists():
        d = np.load(path)
        return d["z"], d["r"], d["br"], d["bz"]
    z = np.linspace(-z_max, z_max, n[0])
    r = np.linspace(0, r_max, n[1])
    Z, R = np.meshgrid(z, r, indexing="ij")
    br, bz = b_field(R, Z)
    np.savez(path, z=z, r=r, br=br, bz=bz)
    return z, r, br, bz
