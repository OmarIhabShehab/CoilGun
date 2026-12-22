"""Train the co-energy network of coilgun.pinn on CST designs and Model II designs.

The CST designs are small, tight coils. Model II designs (generate_model2.py) cover the region
of the hardware coil. The network is fitted to log W and to the force; the force error counts
relative to each design's peak force, so weak coils matter as much as strong ones.

It is trained with an increasing number of Model II designs, and the smallest number whose force
error on unseen Model II designs is below TARGET is kept. The hardware coil is used for neither
training nor selection.

    uv run python PINN/train.py               # -> PINN/weights.json  (2-3 minutes)
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from coilgun.pinn import features, forward, predict

HERE = Path(__file__).resolve().parent
OUT = HERE / "weights.json"
DIMS = [9, 40, 40, 1]
COUNTS = (0, 10, 20, 40, 80, 160)            # Model II training designs tried
TARGET = 0.03                                # rms force error / peak force, on validation designs
LAM_F, REGS, SEEDS, MAXITER = 10.0, (1e-6, 1e-5), (42, 43), 1500


def load(name):
    d = np.genfromtxt(HERE / name, delimiter=",", names=True)
    return np.column_stack([d[k] for k in
                            ("design_id", "zc", "rs", "rin", "rout", "Lc", "Ls", "mur", "Nt", "Icoil", "Wco", "Fz")])


def splits():
    """CST: 96 designs for training, 12 validation, 13 test; Model II: first 160 for training, 20 validation, 20 test."""
    cst, m2 = load("cst_data/coil_gun_dataset.csv"), load("model2_data/model2_dataset.csv")
    ids = np.arange(1, 121)
    np.random.default_rng(42).shuffle(ids)
    pick = lambda d, chosen: d[np.isin(d[:, 0], chosen)]
    m_ids = np.unique(m2[:, 0])
    return dict(cst_train=pick(cst, ids[:96]), cst_val=pick(cst, ids[96:108]), cst_test=pick(cst, [0, *ids[108:]]),
                m2_train=pick(m2, m_ids[:160]), m2_val=pick(m2, m_ids[160:180]), m2_test=pick(m2, m_ids[180:]))


def unpack(theta):
    out, i = [], 0
    for a, b in zip(DIMS[:-1], DIMS[1:]):
        out.append((theta[i:i + a * b].reshape(a, b), theta[i + a * b:i + a * b + b]))
        i += a * b + b
    return out


def objective(theta, x, y, dudz, scale, f_rel, reg):
    """scale = NI^2 exp(y_mean) y_std / (x_std0 F_peak): relative force = exp(y_std yn) dyn dudz scale."""
    s, ystd = scale
    layers = unpack(theta)
    yn, dyn, tape = forward(layers, x)
    n = len(y)
    e = np.exp(np.clip(ystd * yn, -20, 20)) * dudz * s
    ey, ef = yn - y, e * dyn - f_rel
    total = np.mean(ey ** 2) + LAM_F * np.mean(ef ** 2) + reg * sum(np.sum(w * w) for w, _ in layers)
    gf = 2 * LAM_F / n * ef
    ga, gd = (2 / n * ey + gf * e * dyn * ystd)[:, None], (gf * e)[:, None]
    grads = []
    for (w, _), (a, d, t, dz) in zip(layers[::-1], tape[::-1]):
        if t is not None:
            sech2 = 1 - t * t
            ga, gd = ga * sech2 - 2 * gd * t * sech2 * dz, gd * sech2
        grads.append(np.concatenate([(a.T @ ga + d.T @ gd + 2 * reg * w).ravel(), ga.sum(0)]))
        ga, gd = ga @ w.T, gd @ w.T
    return total, np.concatenate(grads[::-1])


def peaks(d):
    p = {i: np.abs(d[d[:, 0] == i, 11]).max() for i in np.unique(d[:, 0])}
    return np.array([p[i] for i in d[:, 0]])


def train(job):
    n, reg, seed = job
    s = splits()
    m_ids = np.unique(s["m2_train"][:, 0])[:n]
    d = np.vstack([s["cst_train"], s["m2_train"][np.isin(s["m2_train"][:, 0], m_ids)]])
    x, dudz = features(*d[:, 1:8].T)
    ni2, peak = (d[:, 8] * d[:, 9]) ** 2, peaks(d)
    y = np.log(d[:, 10] / ni2)
    xm, xs, ym, ystd = x.mean(0), x.std(0), y.mean(), y.std()
    rng = np.random.default_rng(seed)
    theta = np.concatenate([np.concatenate([rng.uniform(-1, 1, a * b) * np.sqrt(6 / (a + b)), np.zeros(b)])
                            for a, b in zip(DIMS[:-1], DIMS[1:])])
    args = ((x - xm) / xs, (y - ym) / ystd, dudz, (ni2 * np.exp(ym) * ystd / (xs[0] * peak), ystd), d[:, 11] / peak, reg)
    res = minimize(objective, theta, args, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=MAXITER, maxfun=2 * MAXITER, maxcor=30, ftol=1e-13, gtol=1e-9))
    net = dict(xMean=xm.tolist(), xStd=xs.tolist(), yMean=float(ym), yStd=float(ystd),
               weights=[w.tolist() for w, _ in unpack(res.x)], biases=[b.tolist() for _, b in unpack(res.x)])
    return n, reg, seed, net, {k: force_error(net, s[k]) for k in ("cst_val", "cst_test", "m2_val", "m2_test")}


def force_error(net, d):
    """rms force error as a fraction of each design's peak force."""
    f = predict(net, *d[:, 1:8].T, d[:, 8] * d[:, 9])[1]
    return float(np.sqrt(np.mean(((f - d[:, 11]) / peaks(d)) ** 2)))


def main():
    jobs = [(n, r, s) for n in COUNTS[::-1] for r in REGS for s in SEEDS]
    with ProcessPoolExecutor(6) as pool:
        runs = list(pool.map(train, jobs))
    print("force error, % of peak (best run by validation error)")
    print("Model II designs   validation   test: Model II   test: CST")
    best = {}
    for n in COUNTS:
        best[n] = min((r for r in runs if r[0] == n), key=lambda r: r[4]["m2_val"] + r[4]["cst_val"])
        e = best[n][4]
        print(f"{n:10d} {100 * e['m2_val']:18.2f} {100 * e['m2_test']:14.2f} {100 * e['cst_test']:13.2f}")
    enough = next((n for n in COUNTS if best[n][4]["m2_val"] < TARGET), COUNTS[-1])
    n, reg, seed, net, err = best[enough]
    OUT.write_text(json.dumps(dict(
        name="coenergy_pinn", architecture="[9 -> 40 -> 40 -> 1] tanh, Fz = dWco/dzc",
        dataset=f"96 CST designs + {n} Model II designs", modelIIDesigns=n, reg=reg, seed=seed, layerDims=DIMS,
        forceErrorOverPeak=err, learningCurve={k: best[k][4] for k in COUNTS}, **net)))
    print(f"kept {n} Model II designs -> {OUT}")


if __name__ == "__main__":
    main()
