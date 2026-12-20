"""Thesis ke saare experiments. Usage: python experiments.py [main|ablation|sketch|sweep|all]
Output: results/<stage>.json. Ek hi detector config sab tasks par (thresholds sirf image task ki
validation seeds 100-102 par tune hue)."""
import json
import sys
import time
from itertools import product
from multiprocessing import Pool
import numpy as np
from flguard.attacks import ATTACKS
from flguard.simulate import run, METHODS

TASKS = ["image", "text", "audio"]
OFF = dict(use_norm=False, use_direction=False, per_layer=False, use_loss=False, use_trust=False)
ABLATION = {
    "1 integrity only": OFF,
    "2 + norm": {**OFF, "use_norm": True},
    "3 + direction": {**OFF, "use_norm": True, "use_direction": True},
    "4 + loss (behaviour)": {**OFF, "use_norm": True, "use_direction": True, "use_loss": True},
    "5 + per-layer": {**OFF, "use_norm": True, "use_direction": True, "use_loss": True, "per_layer": True},
    "6 + trust (full)": {},
    "7 full + sketch k=256": {"sketch_k": 256},
}


def work(job):
    meta, kw = job
    t = time.time()
    r = run(**kw)
    r.update(meta)
    r["secs"] = time.time() - t
    return r


def run_jobs(name, jobs):
    t0 = time.time()
    out = []
    with Pool(2) as p:
        for i, r in enumerate(p.imap_unordered(work, jobs, chunksize=4), 1):
            out.append(r)
            if i % 100 == 0:
                print(f"[{name}] {i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    json.dump(out, open(f"results/{name}.json", "w"))
    print(f"[{name}] done {len(out)} runs in {time.time() - t0:.0f}s", flush=True)


def main_jobs():
    return [(dict(task=t, iid=iid, attack=a, method=m, seed=s),
             dict(task=t, iid=iid, attack=a, method=m, seed=s))
            for t, iid, a, m, s in product(TASKS, (True, False), ATTACKS, METHODS, range(5))]


def ablation_jobs():
    return [(dict(task=t, cfg=name, attack=a, seed=s),
             dict(task=t, iid=False, attack=a, method="guard", seed=s, guard_cfg=cfg))
            for t, (name, cfg), a, s in product(["image", "text"], ABLATION.items(), ATTACKS, range(3))]


def sketch_jobs():
    return [(dict(task="text", k=k, attack=a, seed=s),
             dict(task="text", iid=False, attack=a, method="guard", seed=s,
                  guard_cfg={"sketch_k": k} if k else {}))
            for k, a, s in product([0, 256, 64, 16], ["none", "sign_flip", "scale", "layer_scale", "label_flip", "backdoor"], range(3))]


def sweep_jobs():
    return [(dict(attack=a, method=m, n_bad=nb, seed=s),
             dict(task="image", iid=True, attack=a, method=m, seed=s, n_bad=nb))
            for a, m, nb, s in product(["sign_flip", "backdoor"], ["fedavg", "median", "krum", "guard"],
                                       [2, 4, 6, 8, 10, 12], range(3))]


def sketch_error():
    """Sketch approximation error (asli text-task updates) + timing (synthetic bade vectors)."""
    from flguard import math_utils as M
    from flguard.sketch import CountSketch
    snap = {}
    run("none", "guard", False, 0, "text", rounds=6, on_round=lambda r, b, rep, a, g, ws: snap.update(g=g, ws=ws) if r == 4 else None)
    g, ws = snap["g"], snap["ws"]
    ids = list(ws)
    layers = {k: np.stack([M.delta(g, ws[c])[k].ravel() for c in ids]) for k in g}
    U = np.hstack([layers[k] for k in sorted(layers)])
    true_n = np.linalg.norm(U, axis=1)
    true_c = M.cosine(U, M.coordinate_median(U))
    rows = []
    for k in [16, 64, 256, 1024]:
        ne, ce = [], []
        for seed in range(20):
            sk = CountSketch(k, seed)
            S = np.hstack([np.stack([sk(name, layers[name][i]) for i in range(len(ids))]) for name in sorted(layers)])
            ne.append(np.mean(np.abs(np.linalg.norm(S, axis=1) / true_n - 1)))
            ce.append(np.mean(np.abs(M.cosine(S, M.coordinate_median(S)) - true_c)))
        rows.append(dict(k=k, norm_rel_err=float(np.mean(ne)), cos_abs_err=float(np.mean(ce)),
                         compression=float(U.shape[1] / (sum(min(k, layers[n].shape[1]) for n in layers)))))
    timing = []
    rng = np.random.default_rng(0)
    for d in [10 ** 5, 10 ** 6, 4 * 10 ** 6]:
        X = rng.normal(size=(20, d)).astype(np.float64)
        t = time.perf_counter()
        ref = np.median(X, axis=0)
        M.cosine(X, ref)
        np.linalg.norm(X, axis=1)
        full = time.perf_counter() - t
        sk = CountSketch(1024, 0)
        t = time.perf_counter()
        S = np.stack([sk("x", X[i]) for i in range(20)])
        t_sk = time.perf_counter() - t
        t = time.perf_counter()
        M.cosine(S, np.median(S, axis=0))
        np.linalg.norm(S, axis=1)
        t_det = time.perf_counter() - t
        timing.append(dict(d=d, full_s=full, sketch_s=t_sk, detect_on_sketch_s=t_det,
                           mem_full_mb=X.nbytes / 1e6, mem_sketch_mb=S.nbytes / 1e6))
        del X
    json.dump(dict(error=rows, timing=timing, n_clients=len(ids), d_total=int(U.shape[1])),
              open("results/sketch_error.json", "w"))
    print("[sketch_error] done", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("main", "all"):
        run_jobs("main", main_jobs())
    if stage in ("ablation", "all"):
        run_jobs("ablation", ablation_jobs())
    if stage in ("sketch", "all"):
        run_jobs("sketch_detect", sketch_jobs())
        sketch_error()
    if stage in ("sweep", "all"):
        run_jobs("sweep", sweep_jobs())


def noloss_jobs():
    return [(dict(task=t, iid=iid, attack=a, seed=s),
             dict(task=t, iid=iid, attack=a, method="guard", seed=s, guard_cfg={"use_loss": False}))
            for t, iid, a, s in product(TASKS, (True, False), ATTACKS, range(5))]


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "noloss":
    run_jobs("noloss", noloss_jobs())
