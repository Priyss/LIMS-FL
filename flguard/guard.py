import json
import time
from dataclasses import dataclass
import numpy as np
from . import checks as C
from . import math_utils as M
from .aggregate import clipped_fedavg
from .sketch import CountSketch
from .trust import TrustTracker


@dataclass
class Report:
    accepted: list
    rejected: dict
    trust: dict


class FLGuard:
    """Model-agnostic: sirf {layer: array} dekhta hai.

    sketch_k : None = poora update; int = har bade layer ko k numbers mein sikodo
    per_layer: har layer ko alag tolo
    """
    def __init__(self, loss_fn=None, norm_z=3.5, cos_z=3.0, loss_z=3.0, layer_z=5.0,
                 use_norm=True, use_direction=True, use_loss=True, per_layer=True, sketch_k=None, sketch_seed=0,
                 use_trust=True, trust_gain=0.1, trust_penalty=0.5, min_trust=0.4):
        self.checks = []
        if use_norm:
            self.checks.append(C.NormCheck(norm_z))
        if use_direction:
            self.checks.append(C.DirectionCheck(cos_z))
        if per_layer:
            self.checks.append(C.PerLayerCheck(layer_z))
        if loss_fn and use_loss:
            self.checks.append(C.LossCheck(loss_fn, loss_z))
        self.sketcher = CountSketch(sketch_k, sketch_seed) if sketch_k else None
        self.use_trust = use_trust
        self.trust = TrustTracker(trust_gain, trust_penalty, min_trust)
        self.last_ms = 0.0

    @classmethod
    def from_config(cls, path, loss_fn=None):
        with open(path) as f:
            return cls(loss_fn=loss_fn, **json.load(f))

    def add_check(self, check):
        self.checks.append(check)

    def _layers(self, global_w, client_ws, ids):
        out = {}
        for k in sorted(global_w):
            rows = []
            for c in ids:
                d = np.asarray(client_ws[c][k], np.float64) - global_w[k]
                rows.append(self.sketcher(k, d) if self.sketcher else d.ravel())
            out[k] = np.stack(rows)
        return out

    def filter(self, global_w, client_ws):
        t0 = time.perf_counter()
        reasons = {}
        for c, w in client_ws.items():
            err = C.integrity_error(global_w, w)
            if err:
                reasons[c] = [err]
        ids = [c for c in client_ws if c not in reasons]
        if len(ids) >= 3:      # 3 se kam par median ka matlab nahi
            layers = self._layers(global_w, client_ws, ids)
            U = np.hstack([layers[k] for k in sorted(layers)])
            ctx = C.Context(global_w, {c: client_ws[c] for c in ids}, ids, U, layers)
            for check in self.checks:
                for c, why in check.run(ctx).items():
                    reasons.setdefault(c, []).append(why)
        for c in client_ws:
            passed = c not in reasons
            t = self.trust.update(c, passed)
            if self.use_trust and passed and not self.trust.trusted(c):
                reasons[c] = [f"low trust ({t:.2f})"]
        self.last_ms = 1000 * (time.perf_counter() - t0)
        return Report([c for c in client_ws if c not in reasons], reasons,
                      {c: round(self.trust.scores[c], 2) for c in client_ws})

    def aggregate(self, global_w, client_ws, sizes=None):
        rep = self.filter(global_w, client_ws)
        return clipped_fedavg(global_w, client_ws, rep.accepted, sizes), rep
