"""Manuscript figures from a results folder.

  python make_figures.py DATA_DIR            # real data: refuses empty cells, no watermark
  python make_figures.py DATA_DIR --draft    # placeholder data: stamps PLACEHOLDER on every figure

DATA_DIR must hold: results.csv, ablation.csv, hitl.csv, confusion.csv, uncertainty.csv
(see placeholder_data/ for the exact columns). Output goes to figs/ (real) or figs_draft/ (draft).
"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams.update({"font.family": "DejaVu Serif", "font.size": 9,
                 "axes.spines.top": False, "axes.spines.right": False,
                 "pdf.fonttype": 42, "ps.fonttype": 42})
FAM = {"CNN/Recurrent": "#4C78A8", "Efficient Temporal": "#54A24B", "Transformer/SSM": "#B279A2",
       "Violence-Specific": "#F58518", "Proposed": "#E45756"}

data_dir = sys.argv[1]
DRAFT = "--draft" in sys.argv
OUT = "figs_draft" if DRAFT else "figs"
os.makedirs(OUT, exist_ok=True)


def load(name):
    d = pd.read_csv(os.path.join(data_dir, name))
    if d.isna().any().any():
        sys.exit(f"{name} has empty cells; fill from real experiments first.")
    return d


def save(fig, name):
    if DRAFT:
        fig.text(0.5, 0.5, "PLACEHOLDER – NOT MEASURED", ha="center", va="center", rotation=25,
                 fontsize=22, color="gray", alpha=0.35, weight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=300)
    plt.close(fig)


def fam_legend(ax, loc="lower right"):
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAM.values()]
    ax.legend(h, FAM.keys(), fontsize=7, frameon=False, loc=loc)


df = load("results.csv")


def hbar(metric, xlabel, name, fmt):
    d = df.sort_values(f"{metric}_mean")
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.barh(d["method"], d[f"{metric}_mean"], xerr=d[f"{metric}_std"], color=d["family"].map(FAM),
            capsize=3, error_kw=dict(lw=0.8))
    lo = (d[f"{metric}_mean"] - d[f"{metric}_std"]).min()
    hi = (d[f"{metric}_mean"] + d[f"{metric}_std"]).max()
    pad = (hi - lo) * 0.15
    ax.set_xlim(lo - pad, hi + pad * 1.8)
    for i, (m, s) in enumerate(zip(d[f"{metric}_mean"], d[f"{metric}_std"])):
        ax.text(m + s + pad * 0.1, i, fmt.format(m), va="center", fontsize=8)
    ax.set_xlabel(xlabel); ax.grid(axis="x", ls=":", lw=0.5)
    fam_legend(ax)
    save(fig, name)


hbar("accuracy", "Accuracy (%)", "fig1_accuracy", "{:.1f}")
hbar("f1", "F1 score (%)", "fig2_f1", "{:.1f}")
hbar("auc", "ROC-AUC", "fig3_auc", "{:.3f}")

# 4: accuracy vs speed, bubble = params
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.scatter(df["fps"], df["accuracy_mean"], s=df["params_M"] / df["params_M"].max() * 420 + 30,
           c=df["family"].map(FAM), alpha=0.8, edgecolors="k", linewidths=0.4)
for _, r in df.iterrows():
    ax.annotate(r["method"], (r["fps"], r["accuracy_mean"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
ax.set_xlabel("Inference speed (FPS)"); ax.set_ylabel("Accuracy (%)"); ax.grid(ls=":", lw=0.5)
save(fig, "fig4_tradeoff")

# 5: params + GFLOPs
d = df.sort_values("params_M", ascending=False)
x = np.arange(len(d)); w = 0.38
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.bar(x - w / 2, d["params_M"], w, color=d["family"].map(FAM), label="Params (M)")
ax.bar(x + w / 2, d["gflops"], w, color=d["family"].map(FAM), alpha=0.5, hatch="///", label="GFLOPs")
ax.set_xticks(x); ax.set_xticklabels(d["method"], rotation=35, ha="right")
ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", ls=":", lw=0.5)
save(fig, "fig5_complexity")

# 6: ablation
ab = load("ablation.csv")
fig, ax = plt.subplots(figsize=(4.6, 3.0))
cols = ["#9ecae1", "#6baed6", "#3182bd", "#E45756"][: len(ab)]
ax.bar(ab["config"], ab["accuracy_mean"], yerr=ab["accuracy_std"], color=cols, capsize=3)
ax.set_ylabel("Accuracy (%)"); ax.set_ylim(ab["accuracy_mean"].min() - 4, ab["accuracy_mean"].max() + 3)
ax.grid(axis="y", ls=":", lw=0.5); plt.setp(ax.get_xticklabels(), rotation=15)
save(fig, "fig6_ablation")

# 7: HITL rounds, entropy vs random query selection
h = load("hitl.csv")
fig, ax = plt.subplots(figsize=(4.8, 3.0))
ax.errorbar(h["round"], h["accuracy_mean"], yerr=h["accuracy_std"], color="#E45756", marker="o", capsize=3, label="Entropy (UHAM)")
rp = os.path.join(data_dir, "hitl_random.csv")
if os.path.exists(rp):
    hr = pd.read_csv(rp)
    ax.errorbar(hr["round"] + 0.06, hr["accuracy_mean"], yerr=hr["accuracy_std"], color="#4C78A8", marker="s", capsize=3, label="Random")
ax.set_xlabel("HITL round"); ax.set_ylabel("Test accuracy (%)"); ax.set_xticks(list(h["round"]))
ax.legend(frameon=False, fontsize=8)
ax.grid(ls=":", lw=0.5)
save(fig, "fig7_hitl")

# 9: uncertainty of correct vs wrong test predictions (optional uncertainty.csv)
up = os.path.join(data_dir, "uncertainty.csv")
if os.path.exists(up):
    u = pd.read_csv(up)
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    bins = np.linspace(0, np.log(2), 15)
    ax.hist(u[u.correct == 1].entropy, bins=bins, alpha=0.75, color="#54A24B", label="Correct", density=True)
    ax.hist(u[u.correct == 0].entropy, bins=bins, alpha=0.75, color="#E45756", label="Wrong", density=True)
    ax.set_xlabel("Predictive entropy (nats)"); ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=8); ax.grid(ls=":", lw=0.5)
    save(fig, "fig9_uncertainty")

# 8: confusion matrix
cm = load("confusion.csv").values.astype(int)
fig, ax = plt.subplots(figsize=(3.2, 2.9))
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["Pred V", "Pred NV"]); ax.set_yticklabels(["Actual V", "Actual NV"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "k")
save(fig, "fig8_confusion")

print("Figures written to", OUT)
