"""Physics of the coil gun: coil field, Model I and Model II (TheoryReport.pdf).

Everything is SI. Nothing here knows about the measurements; see compare.py.
Notation follows the report and the CIE 328 lectures: cylindrical (r, phi, z),
unit vectors a_r, a_phi, a_z; rho is kept for magnetic charge density, so the
radial coordinate is r and a source radius is r' (written rp).

Coil field
    Coil.bz_axis / dbz_axis   closed form on the axis (report eq. 2 and 13)
    Coil.field(r, z)        anywhere in the bore: the closed form for a finite
                              current sheet (Derby & Olbert, Am. J. Phys. 78, 229
                              (2010)), integrated over the winding thickness.
                              Model II needs it across the slug's cross-section.
    CoilFieldGrid             the same field tabulated on an (R, z) grid and
                              splined, cached on disk.

Slug models
    The force follows from the magnetic coenergy W(zs) at constant current:
        Fz = dW/dzs,   W = 1/2 Int M . Bc dV   (linear slug)
    Model I : W = chi_eff V Bz(zs)^2 / (2 mu0); its derivative is report eq. 4.
    Model II: M(r, z) solved self-consistently with the Fourier-Bessel Galerkin
              method of report Appendix D. Then W = pi mu0 Delta x . h, where x
              are the coefficients {p_jn, q_jn} and h the projected coil field.
Both models take the slug to lie on the coil axis.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.special import j0, j1, jn_zeros

MU0 = 4e-7 * np.pi


# ==========================================================================
# Geometry
# ==========================================================================
@dataclass(frozen=True)
class Coil:
    n_turns: int       # N
    length: float      # l (script l in the report)
    r1: float          # inner winding radius r1
    r2: float          # outer winding radius r2

    # ---- on the axis (report Appendix A) --------------------------------
    def _k(self, current):
        return MU0 * self.n_turns * current / (2 * self.length * (self.r2 - self.r1))

    def _g(self, u):
        return u * np.log((self.r2 + np.hypot(self.r2, u)) / (self.r1 + np.hypot(self.r1, u)))

    def _h(self, u):
        s1, s2 = np.hypot(self.r1, u), np.hypot(self.r2, u)
        return np.log((self.r2 + s2) / (self.r1 + s1)) - self.r2 / s2 + self.r1 / s1

    def bz_axis(self, z, current):
        hl = self.length / 2
        return self._k(current) * (self._g(z + hl) - self._g(z - hl))

    def dbz_axis(self, z, current):
        hl = self.length / 2
        return self._k(current) * (self._h(z + hl) - self._h(z - hl))

    # ---- anywhere in the bore ---------------------------------------------
    def field(self, r, z, current, n_layers: int = 48):
        """(B_r, B_z) at points (r, z) with r < r1. Arrays broadcast."""
        r, z = np.broadcast_arrays(np.asarray(r, float), np.asarray(z, float))
        r = np.maximum(r, 1e-12)
        x, w = np.polynomial.legendre.leggauss(n_layers)
        radii = self.r1 + (x + 1) / 2 * (self.r2 - self.r1)
        weights = w / 2 * (self.r2 - self.r1)
        j_phi = self.n_turns * current / (self.length * (self.r2 - self.r1))
        b_r = np.zeros(r.shape)
        b_z = np.zeros(r.shape)
        for rp, wa in zip(radii, weights):
            sr, sz = _sheet_field(r, z, rp, self.length / 2)
            b_r += wa * sr
            b_z += wa * sz
        scale = MU0 * j_phi / np.pi      # B0 = mu0 n I / pi with n I -> J dr
        return scale * b_r, scale * b_z


_PHI_X, _PHI_W = np.polynomial.legendre.leggauss(400)
_PHI = (_PHI_X + 1) * np.pi / 4
_PHI_W = _PHI_W * np.pi / 4
_C2, _S2 = np.cos(_PHI) ** 2, np.sin(_PHI) ** 2


def _cel(kc, p, c, s):
    """Bulirsch's generalized complete elliptic integral, by Gauss-Legendre."""
    kc, p, s = (np.asarray(v, float)[..., None] for v in (kc, p, s))
    f = (c * _C2 + s * _S2) / ((_C2 + p * _S2) * np.sqrt(_C2 + kc ** 2 * _S2))
    return (f * _PHI_W).sum(-1)


def _sheet_field(r, z, rp, b):
    """Field of a current sheet of radius r' (rp), half-length b, in units of mu0 n I / pi."""
    gamma = (rp - r) / (rp + r)
    b_r = 0.0
    b_z = 0.0
    for sign in (+1, -1):
        zz = z + sign * b
        den = np.sqrt(zz ** 2 + (r + rp) ** 2)
        kc = np.sqrt((zz ** 2 + (rp - r) ** 2) / (zz ** 2 + (rp + r) ** 2))
        b_r = b_r + sign * rp / den * _cel(kc, 1.0, 1.0, -1.0)
        b_z = b_z + sign * zz / den * _cel(kc, gamma ** 2, 1.0, gamma) * rp / (rp + r)
    return b_r, b_z


class CoilFieldGrid:
    """Coil field per ampere, tabulated on an (R, z) grid and bicubic-splined."""

    def __init__(self, coil: Coil, cache: Path, r_max=None, z_range=(-0.10, 0.14),
                 dr=2.5e-4, dz=2.5e-4):
        r_max = coil.r1 if r_max is None else r_max
        key = (coil.n_turns, coil.length, coil.r1, coil.r2, r_max, *z_range, dr, dz)
        if cache.exists() and tuple(np.load(cache)["key"]) == key:
            d = np.load(cache)
            rg, zg, br, bz = d["rg"], d["zg"], d["br"], d["bz"]
        else:
            rg = np.linspace(0, r_max, int(round(r_max / dr)) + 1)
            zg = np.linspace(*z_range, int(round((z_range[1] - z_range[0]) / dz)) + 1)
            rr, zz = np.meshgrid(rg, zg, indexing="ij")
            br, bz = np.empty(rr.size), np.empty(rr.size)
            flat_r, flat_z = rr.ravel(), zz.ravel()
            for i in range(0, flat_r.size, 4000):
                br[i:i + 4000], bz[i:i + 4000] = coil.field(flat_r[i:i + 4000], flat_z[i:i + 4000], 1.0)
            br, bz = br.reshape(rr.shape), bz.reshape(rr.shape)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, key=np.array(key), rg=rg, zg=zg, br=br, bz=bz)
        self._br = RectBivariateSpline(rg, zg, br)
        self._bz = RectBivariateSpline(rg, zg, bz)
        self.z_range = (zg[0], zg[-1])

    def __call__(self, r, z, current):
        """(B_R, B_z) at global cylindrical (R, z); arrays of equal shape."""
        shape = np.shape(r)
        r, z = np.ravel(r), np.ravel(z)
        return (current * self._br(r, z, grid=False).reshape(shape),
                current * self._bz(r, z, grid=False).reshape(shape))


@dataclass(frozen=True)
class Slug:
    length: float      # L
    radius: float      # a
    mass: float        # m

    @property
    def volume(self):
        return np.pi * self.radius ** 2 * self.length

    def demag_factor(self):
        """Volume-averaged demagnetizing factor Nm (report eq. 3 / 19)."""
        a, L = self.radius, self.length
        f = lambda x: j1(x) ** 2 * (1 - np.exp(-x * L / a)) / x ** 2
        return 2 * a / L * quad(f, 0, np.inf, limit=2000)[0]

    def chi_eff(self, mu_r):
        nm = self.demag_factor()
        return 1 / nm if np.isinf(mu_r) else (mu_r - 1) / (1 + nm * (mu_r - 1))


# ==========================================================================
# Model I
# ==========================================================================
def model1_coenergy(zs, coil: Coil, slug: Slug, mu_r, current):
    """W(zs) = chi_eff V Bz^2 / (2 mu0); dW/dzs is report eq. (4)."""
    return slug.chi_eff(mu_r) * slug.volume * coil.bz_axis(zs, current) ** 2 / (2 * MU0)


# ==========================================================================
# Model II (report Appendix D)
# ==========================================================================
def _lam(u, k):
    return np.sign(u) * (-np.expm1(-k * np.abs(u))) / k


def _gam(u, k):
    x = k * np.abs(u)
    return (x + np.expm1(-x)) / k ** 2


def _neg_exp(u, k):
    return -np.exp(-k * np.abs(u))


class Model2:
    """Self-consistent axisymmetric magnetization of a linear cylindrical slug.

    nz cells along the slug; Nz modes J0(beta_n r/a) for Mz and Nr modes
    J1(gamma_n r/a) for Mr in every cell (report eq. 6).
    """

    def __init__(self, slug: Slug, nz=160, n_modes_z=4, n_modes_r=4,
                 k_max_a=600.0, k_panel_a=0.25):
        self.slug, self.nz, self.Nz, self.Nr = slug, nz, n_modes_z, n_modes_r
        a, L = slug.radius, slug.length
        self.beta = np.concatenate([[0.0], jn_zeros(1, n_modes_z - 1)]) if n_modes_z > 1 else np.zeros(1)
        self.gamma = jn_zeros(0, n_modes_r) if n_modes_r else np.zeros(0)
        self.nu = a ** 2 / 2 * j0(self.beta) ** 2          # norms of phi_n
        self.mu = a ** 2 / 2 * j1(self.gamma) ** 2         # norms of psi_n
        self.delta = L / nz
        self.W = np.concatenate([np.tile(self.nu, nz), np.tile(self.mu, nz)])
        self.G = self._self_field_operator(k_max_a, k_panel_a)

    # ---- self-field operator G ---------------------------------------------
    def _transforms(self, k):
        """Hankel transforms Phi_n (sheets), R_n (cells) and Omega_n (Hr projection)."""
        a = self.slug.radius
        ka = k * a
        phi = np.empty((self.Nz, k.size))
        for n, b in enumerate(self.beta):
            if b == 0:
                phi[n] = a * j1(ka) / k
            else:
                d = k ** 2 - (b / a) ** 2
                phi[n] = np.where(d != 0, a * k * j1(ka) * j0(b) / np.where(d == 0, 1, d), self.nu[n])
        omega = np.empty((self.Nr, k.size))
        r_tr = np.empty((self.Nr, k.size))
        for n, g in enumerate(self.gamma):
            d = k ** 2 - (g / a) ** 2
            dd = np.where(d == 0, 1, d)
            omega[n] = np.where(d != 0, -a * k * j0(ka) * j1(g) / dd, self.mu[n])
            r_tr[n] = a * j1(g) * j0(ka) * k ** 2 / dd
        return phi, omega, r_tr

    def _self_field_operator(self, k_max_a, k_panel_a):
        a, nz, Nz, Nr, D = self.slug.radius, self.nz, self.Nz, self.Nr, self.delta
        # k quadrature: Gauss-Legendre panels of width k_panel_a / a up to k_max_a / a
        x, w = np.polynomial.legendre.leggauss(8)
        edges = np.arange(0, k_max_a + k_panel_a, k_panel_a) / a
        k = ((x[None] + 1) / 2 * np.diff(edges)[:, None] + edges[:-1, None]).ravel()
        wk = 0.5 * (w[None] / 2 * np.diff(edges)[:, None]).ravel()   # includes the 1/2 of eq. (5)
        phi, omega, r_tr = self._transforms(k)
        t_z, t_r = phi, k[None] * omega          # projections of Hz and Hr

        def cell_avg(f, offset):
            """(1/D) [f(z - src)] over a target cell, source `offset` cells below it."""
            return (f(D + offset * D, k) - f(offset * D, k)) / D

        nzz, nrr = nz * Nz, nz * Nr
        G = np.zeros((nzz + nrr, nzz + nrr))
        for d in range(-(nz - 1), nz):          # d = target cell index - source cell index
            # p_jn: sheet at the top of cell j minus sheet at its bottom
            zp_z = cell_avg(_neg_exp, d - 1) - cell_avg(_neg_exp, d)
            zp_r = cell_avg(_lam, d - 1) - cell_avg(_lam, d)
            # q_jn: volume + side-wall charge spread over cell j
            zc_z = cell_avg(_lam, d - 1) - cell_avg(_lam, d)
            zc_r = cell_avg(_gam, d) - cell_avg(_gam, d - 1)
            b_zz = (t_z * zp_z * wk) @ phi.T
            if Nr:
                b_zr = (t_z * zc_z * wk) @ r_tr.T
                b_rz = (t_r * zp_r * wk) @ phi.T
                b_rr = (t_r * zc_r * wk) @ r_tr.T
            for j in range(max(0, -d), min(nz, nz - d)):
                m = j + d
                G[m * Nz:(m + 1) * Nz, j * Nz:(j + 1) * Nz] = b_zz
                if Nr:
                    G[m * Nz:(m + 1) * Nz, nzz + j * Nr:nzz + (j + 1) * Nr] = b_zr
                    G[nzz + m * Nr:nzz + (m + 1) * Nr, j * Nz:(j + 1) * Nz] = b_rz
                    G[nzz + m * Nr:nzz + (m + 1) * Nr, nzz + j * Nr:nzz + (j + 1) * Nr] = b_rr
        return G

    def solve(self, chi, h):
        """Coefficients x = {p, q} for projected coil field(s) h (eq. 7). h: (n,) or (n, m)."""
        return np.linalg.solve(np.diag(self.W) - chi * self.G, chi * h)

    # ---- coil-field projections ---------------------------------------------
    def projections(self, zs, field: CoilFieldGrid, current, n_r=10, n_zq=2):
        """Projected coil field h (eq. 7), one column per slug-centre position in zs.

        h_z[m, t] = (1/Delta) Int_cell m Int_0^a Hc,z phi_t r dr dz, and likewise
        h_r with Hc,r and psi_t; Gauss-Legendre in r (n_r) and in z (n_zq per cell).
        """
        a, nz, Nz, Nr, D = self.slug.radius, self.nz, self.Nz, self.Nr, self.delta
        xr, wr = np.polynomial.legendre.leggauss(n_r)
        r = (xr + 1) / 2 * a
        w_r = wr / 2 * a * r                                   # includes the r of r dr
        xz, wz = np.polynomial.legendre.leggauss(n_zq)
        z_loc = ((np.arange(nz) * D - self.slug.length / 2)[:, None] + (xz + 1) / 2 * D).ravel()
        w_z = np.tile(wz / 2, nz)                                  # weights of a cell average
        basis_z = np.array([j0(b * r / a) for b in self.beta]) * w_r          # (Nz, n_r)
        basis_r = np.array([j1(g * r / a) for g in self.gamma]).reshape(Nr, n_r) * w_r

        zs = np.atleast_1d(zs)
        R, Z = np.meshgrid(r, z_loc, indexing="ij")              # (n_r, nodes)
        h = np.empty((nz * (Nz + Nr), zs.size))
        for i, zc in enumerate(zs):
            b_r, b_z = field(R, zc + Z, current)
            hz = (basis_z @ b_z / MU0 * w_z).reshape(Nz, nz, n_zq).sum(-1).T   # (nz, Nz)
            hr = (basis_r @ b_r / MU0 * w_z).reshape(Nr, nz, n_zq).sum(-1).T
            h[:, i] = np.concatenate([hz.ravel(), hr.ravel()])
        return h

    def coenergy(self, h, mu_r):
        """W = 1/2 Int M.Bc dV = pi mu0 Delta x.h, for projections from projections()."""
        chi = 1e9 if np.isinf(mu_r) else mu_r - 1
        x = self.solve(chi, h)
        return np.pi * MU0 * self.delta * np.einsum("ij,ij->j", x, h)


# ==========================================================================
# Launch dynamics
# ==========================================================================
class Launch:
    """m z'' = dW/dz for 0 < t < T (ideal pulse), free afterwards; starts at rest."""

    def __init__(self, z_grid, coenergy, mass, z_start):
        self.force = CubicSpline(z_grid, coenergy).derivative()
        self.z_lo, self.z_hi = z_grid[0], z_grid[-1]
        self.mass, self.z_start = mass, z_start

    def _rhs(self, t, y):
        z = y[0]
        f = self.force(z) if self.z_lo <= z <= self.z_hi else 0.0
        return [y[1], f / self.mass]

    def exit_speed(self, pulse):
        from scipy.integrate import solve_ivp
        sol = solve_ivp(self._rhs, (0, pulse), [self.z_start, 0.0], rtol=1e-9, atol=1e-12, max_step=2e-4)
        return float(sol.y[1, -1])

    def best_pulse(self):
        """Time and speed on reaching the coil centre (z = 0)."""
        from scipy.integrate import solve_ivp
        ev = lambda t, y: y[0]
        ev.terminal = True
        sol = solve_ivp(self._rhs, (0, 1.0), [self.z_start, 0.0], events=ev, rtol=1e-9, max_step=2e-4)
        return float(sol.t_events[0][0]), float(sol.y_events[0][0][1])
