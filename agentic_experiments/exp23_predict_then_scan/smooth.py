"""Learned belief: a Gaussian process over offset and wall angle. No signal formula."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

SEG = 6


def kernel(h, a, b):
    """a, b: arrays of (offset Hz, wall 0-5). h: log of (segment sd, image sd, smooth sd, noise sd, offset length, wall length)."""
    seg, img, smo, noi, lo, lw = np.exp(h)
    do, same = a[:, None, 0] - b[None, :, 0], a[:, None, 1] == b[None, :, 1]
    ang = 2 * np.pi / SEG * (a[:, None, 1] - b[None, :, 1])
    k = seg ** 2 * same + img ** 2 * (do == 0) + smo ** 2 * np.exp(-do ** 2 / (2 * lo ** 2) + (np.cos(ang) - 1) / lw ** 2)
    return k + noi ** 2 * (same & (do == 0))


START = np.log([0.3, 0.1, 0.3, 0.15, 50.0, 1.0])


def fit(cases, start=START):
    """cases: list of (points, centred values). Returns the settings with the highest marginal likelihood."""
    def nll(h):
        t = 0.5 * np.sum((h - START) ** 2) / 4           # weak pull to the start keeps the search finite
        for x, y in cases:
            c = np.linalg.cholesky(kernel(h, x, x) + 1e-8 * np.eye(len(x)))
            z = np.linalg.solve(c, y)
            t += 0.5 * z @ z + np.log(np.diag(c)).sum()
        return t
    return minimize(nll, start, method="L-BFGS-B", options={"maxiter": 25}).x


def predict(h, x, y, new):
    """Mean and covariance at `new`, given centred values y at x."""
    g = np.linalg.solve(kernel(h, x, x) + 1e-8 * np.eye(len(x)), np.c_[y, kernel(h, x, new)])
    k = kernel(h, new, x)
    return k @ g[:, 0], kernel(h, new, new) - k @ g[:, 1:]
