"""Scratch se standard robust aggregators (comparison ke liye)."""
import numpy as np
from . import math_utils as M


def aggregate(method, g, ws, sizes=None, f=0, beta=0.3):
    ids = list(ws)
    U = np.stack([M.flatten(M.delta(g, ws[c])) for c in ids])
    n = len(ids)
    if method == "fedavg":
        a = np.array([(sizes or {}).get(c, 1) for c in ids], float)
        v = (a / a.sum()) @ U
    elif method == "median":                       # coordinate-wise median (Yin et al. 2018)
        v = np.median(U, axis=0)
    elif method == "trimmed":                      # trimmed mean: har side beta fraction hatao
        k = int(beta * n)
        v = np.sort(U, axis=0)[k:n - k].mean(axis=0)
    elif method == "krum":                         # Krum (Blanchard et al. 2017)
        D = ((U[:, None, :] - U[None, :, :]) ** 2).sum(-1)
        m = max(1, n - f - 2)
        scores = [np.sort(np.delete(D[i], i))[:m].sum() for i in range(n)]
        v = U[int(np.argmin(scores))]
    else:
        raise ValueError(method)
    return M.unflatten(M.flatten(g) + v, g)
