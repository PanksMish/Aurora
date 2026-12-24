"""Accuracy vs GFLOPs on both datasets (reads results.csv of each dataset folder)."""
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
FAM = {"CNN/Recurrent": "#4C78A8", "Efficient Temporal": "#54A24B", "Transformer/SSM": "#B279A2", "Proposed": "#E45756"}
ren = {"AURORA-v2": "AURORA", "AURORA-Net": "AURORA-base"}
def load(p):
    d = pd.read_csv(p); d["method"] = d["method"].replace(ren)
    d["family"] = d["family"].replace({"Efficient Temporal": "Efficient Temporal"}); return d
sets = [("RWF-2000 (5 seeds; TSN, C-LSTM 3)", load("real_final_data/results.csv")), ("Hockey Fights (3 seeds)", load("real_hockey_data/results.csv"))]
off = {"3D-CNN": (6, 4), "Swin-ViT": (6, -9), "TSN": (6, 3), "C-LSTM": (6, -10), "AURORA": (-4, 9), "AURORA-base": (6, -11)}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
for ax, (t, d) in zip(axs, sets):
    for _, r in d.iterrows():
        c = FAM.get(r["family"], "#888")
        ax.errorbar(r["gflops"], r["accuracy_mean"], yerr=r["accuracy_std"], fmt="o", ms=6, color=c, capsize=2, lw=1)
        ax.annotate(r["method"], (r["gflops"], r["accuracy_mean"]), textcoords="offset points", xytext=off.get(r["method"], (5, 3)), fontsize=7.5, ha="right" if r["method"] == "AURORA" else "left")
    ax.set_xscale("log"); ax.set_xlim(3.5, 700); ax.set_xlabel("GFLOPs per 16-frame clip (log scale)"); ax.set_title(t, fontsize=9)
    ax.grid(ls=":", lw=0.5)
axs[0].set_ylabel("Test accuracy (%)")
fig.tight_layout(); [fig.savefig(f"figs/fig10_crossdataset.{e}", dpi=300) for e in ("pdf", "png")]
