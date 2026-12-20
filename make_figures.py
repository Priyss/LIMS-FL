import json, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 100, "savefig.dpi": 200,
                     "font.family": "DejaVu Sans"})
COL = {"fedavg": "#8a8a8a", "median": "#2a6fb0", "trimmed": "#2a9d8f", "krum": "#e08a1e", "guard": "#b02a4a"}
NAME = {"fedavg": "FedAvg (no defense)", "median": "Coord. median", "trimmed": "Trimmed mean", "krum": "Krum", "guard": "FLGuard"}
ATK = ["nan", "sign_flip", "scale", "noise", "layer_scale", "label_flip", "backdoor"]
OUT = "thesis/figs/"
M = json.load(open("results/main.json"))
G = collections.defaultdict(list)
for r in M:
    G[(r["task"], r["iid"], r["attack"], r["method"])].append(r)

# Fig 1: pipeline
fig, ax = plt.subplots(figsize=(7.2, 2.5)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 30)
boxes = [("Client updates\n$\\Delta_i = w_i - g$\n(any model:\n dict of tensors)", 1), ("Layer 1\nIntegrity\n(NaN/Inf, shape)", 20),
         ("Layer 2\nStatistics\n(norm, direction,\nper-layer, sketch)", 39), ("Layer 3\nBehaviour\n(optional\nvalidation loss)", 58),
         ("Layer 4\nTrust score\n(history)", 76.5)]
for txt, x in boxes:
    ax.add_patch(FancyBboxPatch((x, 9), 16.5, 15, boxstyle="round,pad=0.4", fc="#eef3f9", ec="#2a6fb0"))
    ax.text(x + 8.25, 16.5, txt, ha="center", va="center", fontsize=7.5)
for x in (17.5, 36.5, 55.5, 74.5):
    ax.annotate("", (x + 2.2, 16.5), (x, 16.5), arrowprops=dict(arrowstyle="->", color="#444"))
ax.text(50, 3, "accepted updates  →  norm clipping + weighted average  →  new global model          rejected updates  →  report with reasons",
        ha="center", fontsize=7.5, color="#444")
fig.savefig(OUT + "fig_pipeline.png", bbox_inches="tight"); plt.close()

# Fig 2: per-layer illustration
fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
ax[0].bar(["honest", "attacker"], [10.05, 14.14], color=["#2a6fb0", "#b02a4a"])
ax[0].set_title("Whole-vector norm $\\|\\Delta\\|$", fontsize=9); ax[0].set_ylabel("size")
for i, v in enumerate([10.05, 14.14]): ax[0].text(i, v + .2, f"{v:.2f}", ha="center")
w = .35; xs = np.arange(2)
ax[1].bar(xs - w / 2, [1, 1], w, label="honest", color="#2a6fb0"); ax[1].bar(xs + w / 2, [1, 10], w, label="attacker", color="#b02a4a")
ax[1].set_xticks(xs); ax[1].set_xticklabels(["layer A (large)", "layer B (small)"]); ax[1].legend(frameon=False)
ax[1].set_title("Per-layer size / honest median size", fontsize=9)
fig.tight_layout(); fig.savefig(OUT + "fig_perlayer.png"); plt.close()

# Fig 3: accuracy curves
fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.3), sharey="row")
for r_i, iid in enumerate((True, False)):
    for c_i, t in enumerate(["image", "text", "audio"]):
        ax = axs[r_i, c_i]
        for m in ["fedavg", "median", "krum", "guard"]:
            H = np.mean([x["history"] for x in G[(t, iid, "sign_flip", m)]], axis=0)
            ax.plot(range(1, len(H) + 1), 100 * H, color=COL[m], label=NAME[m], lw=1.6)
        ax.set_title(f"{t}, {'IID' if iid else 'non-IID'}", fontsize=9)
        if r_i == 1: ax.set_xlabel("round")
        if c_i == 0: ax.set_ylabel("test accuracy (%)")
axs[0, 0].legend(frameon=False, fontsize=7, loc="lower right")
fig.suptitle("Sign-flip attack, 6 of 20 clients malicious (mean of 5 seeds)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT + "fig_curves.png"); plt.close()

# Fig 4: detection heatmap
rows, lab = [], []
for t in ["image", "text", "audio"]:
    for iid in (True, False):
        rows.append([100 * np.nanmean([x["tpr"] for x in G[(t, iid, a, "guard")]]) for a in ATK] +
                    [100 * np.nanmean([x["fpr"] for x in G[(t, iid, "none", "guard")]])])
        lab.append(f"{t} {'IID' if iid else 'non-IID'}")
A = np.array(rows)
fig, ax = plt.subplots(figsize=(7.2, 3.0))
im = ax.imshow(np.where(np.arange(8) < 7, A, np.nan)[:, :], cmap="Blues", vmin=0, vmax=100, aspect="auto")
im2 = ax.imshow(np.where(np.arange(8) == 7, A, np.nan), cmap="Reds", vmin=0, vmax=30, aspect="auto")
ax.set_xticks(range(8)); ax.set_xticklabels([a.replace("_", "\n") for a in ATK] + ["false alarm\n(no attack)"], fontsize=8)
ax.set_yticks(range(6)); ax.set_yticklabels(lab); ax.grid(False)
for i in range(6):
    for j in range(8):
        ax.text(j, i, f"{A[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if (A[i, j] > 60 and j < 7) else "black")
ax.set_title("FLGuard: detection rate (%) per attack and false-alarm rate (%) on clean runs", fontsize=9)
fig.tight_layout(); fig.savefig(OUT + "fig_heatmap.png"); plt.close()

# Fig 5: ablation
Ab = json.load(open("results/ablation.json")); GA = collections.defaultdict(list)
for r in Ab: GA[(r["task"], r["cfg"], r["attack"])].append(r)
cfgs = sorted({r["cfg"] for r in Ab})
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
for ax, t in zip(axs, ["image", "text"]):
    for a, c in [("sign_flip", "#2a6fb0"), ("layer_scale", "#2a9d8f"), ("label_flip", "#e08a1e"), ("backdoor", "#b02a4a")]:
        ax.plot(range(7), [100 * np.nanmean([x["tpr"] for x in GA[(t, k, a)]]) for k in cfgs], marker="o", ms=3.5, color=c, label=a)
    ax.plot(range(7), [100 * np.nanmean([x["fpr"] for x in GA[(t, k, "none")]]) for k in cfgs], ls="--", color="#555", label="false alarm (clean)")
    ax.set_xticks(range(7)); ax.set_xticklabels([k.split()[0] for k in cfgs]); ax.set_xlabel("configuration (see Table 7)")
    ax.set_title(f"{t}, non-IID", fontsize=9)
axs[0].set_ylabel("rate (%)"); axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "fig_ablation.png"); plt.close()

# Fig 6: sketch
E = json.load(open("results/sketch_error.json"))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
ks = [r["k"] for r in E["error"]]
axs[0].plot(ks, [100 * r["norm_rel_err"] for r in E["error"]], marker="o", color="#2a6fb0", label="norm: mean relative error (%)")
axs[0].plot(ks, [100 * r["cos_abs_err"] for r in E["error"]], marker="s", color="#b02a4a", label="cosine: mean abs. error (×100)")
axs[0].set_xscale("log", base=2); axs[0].set_xticks(ks); axs[0].set_xticklabels(ks); axs[0].set_xlabel("sketch size k"); axs[0].legend(frameon=False, fontsize=7)
axs[0].set_title("Approximation error (text model)", fontsize=9)
T = E["timing"]; x = np.arange(len(T)); w = .27
axs[1].bar(x - w, [t["full_s"] for t in T], w, label="full median+cosine", color="#8a8a8a")
axs[1].bar(x, [t["sketch_s"] for t in T], w, label="sketching step", color="#2a9d8f")
axs[1].bar(x + w, [t["detect_on_sketch_s"] for t in T], w, label="detection on sketch", color="#b02a4a")
axs[1].set_yscale("log"); axs[1].set_xticks(x); axs[1].set_xticklabels([f"d=1e{int(np.log10(t['d']))}" if t["d"] in (10**5, 10**6) else "d=4e6" for t in T])
axs[1].set_ylabel("seconds (20 clients)"); axs[1].legend(frameon=False, fontsize=7); axs[1].set_title("Server time, k=1024", fontsize=9)
fig.tight_layout(); fig.savefig(OUT + "fig_sketch.png"); plt.close()

# Fig 7: sweep
W = json.load(open("results/sweep.json")); GW = collections.defaultdict(list)
for r in W: GW[(r["attack"], r["method"], r["n_bad"])].append(r)
nb = [2, 4, 6, 8, 10, 12]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
for m in ["fedavg", "median", "krum", "guard"]:
    axs[0].plot([5 * n for n in nb], [100 * np.nanmean([x["acc"] for x in GW[("sign_flip", m, n)]]) for n in nb], marker="o", ms=3.5, color=COL[m], label=NAME[m])
    axs[1].plot([5 * n for n in nb], [100 * np.nanmean([x["asr"] for x in GW[("backdoor", m, n)]]) for n in nb], marker="o", ms=3.5, color=COL[m], label=NAME[m])
axs[0].set_title("Sign-flip: test accuracy", fontsize=9); axs[1].set_title("Backdoor: attack success rate", fontsize=9)
for a in axs: a.set_xlabel("malicious clients (%)"); a.axvline(50, color="#999", ls=":")
axs[0].set_ylabel("%"); axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "fig_sweep.png"); plt.close()
print("figures ok")
