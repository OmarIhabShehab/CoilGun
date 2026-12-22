"""The co-energy network (PINN): coil and slug geometry in, co-energy W and force out.

The network learns W; the force is its exact derivative, Fz = dW/dzc, so the two always agree.
Trained by PINN/train.py on CST and Model II designs. The hardware coil is not among them.
"""
import json
from pathlib import Path

import numpy as np

WEIGHTS = Path("PINN") / "weights.json"               # relative to the project root


def features(zc, rs, rin, rout, lc, ls, mur):
    zs = 0.5 * (lc + ls)
    nd = 1 - (np.sqrt(ls ** 2 + rs ** 2) - rs) / ls
    chi = (mur - 1) / (1 + nd * (mur - 1))
    x = np.column_stack([(zc / zs) ** 2, np.log(rs), np.log(rin), np.log(rout), np.log(lc), np.log(ls),
                         (rs / rin) ** 2, np.log(chi), np.log10(mur)])
    return x, 2 * zc / zs ** 2 * 1000


def forward(layers, x):
    """Network output and its derivative with respect to the first input, plus what backprop needs."""
    a, d = x, np.zeros_like(x)
    d[:, 0] = 1
    tape = []
    for w, b in layers[:-1]:
        t, dz = np.tanh(a @ w + b), d @ w
        tape.append((a, d, t, dz))
        a, d = t, (1 - t * t) * dz
    w, b = layers[-1]
    tape.append((a, d, None, None))
    return (a @ w + b).ravel(), (d @ w).ravel(), tape


def predict(net, zc_mm, rs, rin, rout, lc, ls, mur, ni):
    """Co-energy [J] and force [N]. Lengths in mm, ni in ampere-turns.

    The data stop 15 mm after the slug clears the coil; beyond that the network extrapolates
    wildly, so the force is set to zero and the co-energy held constant.
    """
    zc_mm, rs, rin, rout, lc, ls, mur, ni = (np.ravel(v) for v in np.broadcast_arrays(
        *(np.asarray(v, float) for v in (zc_mm, rs, rin, rout, lc, ls, mur, ni))))
    reach = (lc + ls) / 2 + 15
    inside = np.abs(zc_mm) <= reach + 1e-3
    x, dudz = features(np.clip(zc_mm, -reach, reach), rs, rin, rout, lc, ls, mur)
    xs = np.array(net["xStd"])
    layers = [(np.array(w), np.array(b)) for w, b in zip(net["weights"], net["biases"])]
    yn, dyn, _ = forward(layers, (x - np.array(net["xMean"])) / xs)
    w = ni ** 2 * np.exp(net["yMean"] + net["yStd"] * yn)
    return w, w * net["yStd"] * dyn * dudz / xs[0] * inside


def hardware(z, coil, slug, mu_r, current):
    """Co-energy [J] and force [N] at slug positions z [m], for a coilgun.models Coil and Slug."""
    net = json.loads(WEIGHTS.read_text())
    lengths = (v * 1e3 for v in (slug.radius, coil.r1, coil.r2, coil.length, slug.length))
    return predict(net, np.asarray(z) * 1e3, *lengths, mu_r, coil.n_turns * current)
