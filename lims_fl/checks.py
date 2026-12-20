"""Har check ka ek hi interface: run(ctx) -> {client_id: reason}"""
from dataclasses import dataclass
import numpy as np
from . import math_utils as M


@dataclass
class Context:
    global_w: dict
    client_ws: dict      # sirf woh clients jo integrity pass kar chuke
    ids: list
    U: np.ndarray        # rows = (sketched) updates, saari layers jodkar
    layers: dict = None  # layer naam -> (n_clients x d_l) matrix


class Check:
    def run(self, ctx):
        raise NotImplementedError


def integrity_error(g, w):
    if set(w) != set(g):
        return "layer names mismatch"
    for k in g:
        if np.shape(w[k]) != np.shape(g[k]):
            return f"shape mismatch: {k}"
        if not np.isfinite(w[k]).all():
            return f"NaN/Inf: {k}"
    return None


class NormCheck(Check):
    def __init__(self, z=3.5):
        self.z = z

    def run(self, ctx):
        n = np.linalg.norm(ctx.U, axis=1)
        z = M.robust_z(n, 0.1 * np.median(n))
        return {c: f"abnormal norm (z={v:.1f})" for c, v in zip(ctx.ids, z) if abs(v) > self.z}


class DirectionCheck(Check):
    def __init__(self, z=3.0):
        self.z = z

    def run(self, ctx):
        cos = M.cosine(ctx.U, M.coordinate_median(ctx.U))
        z = M.robust_z(cos, 0.05)
        return {c: f"abnormal direction (cos={s:.2f})"
                for c, s, v in zip(ctx.ids, cos, z) if v < -self.z or s < 0}


class PerLayerCheck(Check):
    """Har layer ko alag tolo: pehle layer ke apne 'normal size' se compare, phir z-score.
    Bada layer chhote layer ki awaaz nahi dabata. Score = max over layers."""
    def __init__(self, z=4.0):
        self.z = z

    def run(self, ctx):
        out = {}
        for name, M_l in ctx.layers.items():
            n = np.linalg.norm(M_l, axis=1)
            if np.median(n) < 1e-10:
                continue
            zn = M.robust_z(n, 0.1 * np.median(n))
            zc = M.robust_z(M.cosine(M_l, M.coordinate_median(M_l)), 0.05) if M_l.shape[1] >= 4 else None
            for i, c in enumerate(ctx.ids):
                if abs(zn[i]) > self.z:
                    out.setdefault(c, f"layer {name}: abnormal norm (z={zn[i]:.1f})")
                elif zc is not None and zc[i] < -self.z:
                    out.setdefault(c, f"layer {name}: abnormal direction (z={zc[i]:.1f})")
        return out


class LossCheck(Check):
    def __init__(self, loss_fn, z=3.0):
        self.loss_fn, self.z = loss_fn, z

    def run(self, ctx):
        L = np.array([self.loss_fn(ctx.client_ws[c]) for c in ctx.ids], float)
        ok = np.isfinite(L)
        out = {c: "non-finite validation loss" for c, f in zip(ctx.ids, ok) if not f}
        if ok.any():
            good = L[ok]
            z = M.robust_z(good, 0.1 * abs(np.median(good)))
            for c, l, v in zip(np.array(ctx.ids, object)[ok], good, z):
                if v > self.z:
                    out[c] = f"high validation loss ({l:.2f})"
        return out
