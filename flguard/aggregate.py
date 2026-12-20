"""tau = median ||Delta||;  Delta' = Delta * min(1, tau/||Delta||)
g_new = g + sum_i (n_i / sum n) * Delta'_i
"""
import numpy as np
from . import math_utils as M


def clipped_fedavg(global_w, client_ws, accepted, sizes=None):
    if not accepted:
        return {k: v.copy() for k, v in global_w.items()}
    D = [M.delta(global_w, client_ws[c]) for c in accepted]
    norms = np.array([M.l2_norm(M.flatten(d)) for d in D])
    clip = np.minimum(1.0, np.median(norms) / (norms + 1e-12))
    n = np.array([(sizes or {}).get(c, 1) for c in accepted], float)
    a = n / n.sum()
    return {k: global_w[k] + sum(ai * si * d[k] for ai, si, d in zip(a, clip, D))
            for k in global_w}
