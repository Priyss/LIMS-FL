import numpy as np
from . import attacks as A, baselines, data
from .checks import integrity_error
from .guard import FLGuard
from .tasks import TASKS

METHODS = ["fedavg", "median", "trimmed", "krum", "guard"]


def run(attack="sign_flip", method="guard", iid=True, seed=0, task="image", n=20, n_bad=6,
        rounds=20, guard_cfg=None, on_round=None):
    T = TASKS[task]()
    rng = np.random.default_rng(seed)
    (Xtr, ytr), (Xv, yv), (Xte, yte) = T.make_data(rng)
    parts = data.split(ytr, n, rng, iid)
    g = T.init(rng)
    bad = set(rng.choice(n, n_bad, replace=False).tolist()) if attack != "none" else set()
    guard = FLGuard(loss_fn=lambda w: T.loss(w, Xv, yv), **(guard_cfg or {})) if method == "guard" else None
    tp = fp = pos = neg = 0
    history, ms = [], []
    for r in range(rounds):
        ws, sizes = {}, {}
        for c in range(n):
            if len(parts[c]) == 0:
                continue
            a = attack if c in bad else "none"
            X, y = A.poison_data(a, Xtr[parts[c]], ytr[parts[c]], T)
            ws[c] = A.poison_model(a, g, T.train(g, X, y, rng), rng, T)
            sizes[c] = len(parts[c])
        rep = None
        if method == "guard":
            g, rep = guard.aggregate(g, ws, sizes)
            ms.append(guard.last_ms)
            for c in ws:
                if c in bad:
                    pos += 1
                    tp += c in rep.rejected
                else:
                    neg += 1
                    fp += c in rep.rejected
        elif method == "fedavg":               # asli "no defense"
            g = baselines.aggregate("fedavg", g, ws, sizes)
        else:                                  # baselines: pehle wahi integrity filter
            ok = {c: w for c, w in ws.items() if integrity_error(g, w) is None}
            g = baselines.aggregate(method, g, ok, sizes, f=n_bad) if len(ok) >= 3 else g
        finite = all(np.isfinite(v).all() for v in g.values())
        history.append(T.accuracy(g, Xte, yte) if finite else np.nan)
        if on_round:
            on_round(r, bad, rep, history[-1], g, ws)
    asr = np.nan
    if attack == "backdoor" and all(np.isfinite(v).all() for v in g.values()):
        asr = float(np.mean(T.probs(g, T.trigger(Xte[yte != 0])).argmax(1) == 0))
    return {"acc": history[-1], "asr": asr, "history": history,
            "tpr": tp / pos if pos else np.nan, "fpr": fp / neg if neg else np.nan,
            "guard_ms": float(np.mean(ms)) if ms else np.nan}
