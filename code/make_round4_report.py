"""Round 4 progress/results report, built only from the files in round4/ (no number entered by hand).
Usage: python make_round4_report.py   ->  round4/ROUND4_RESULTS_REPORT.txt
Same table style as aurora_round3/aurora/make_round3_report.py. Safe to re-run at any time."""
import datetime
import os
import re

import numpy as np
import pandas as pd

A = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(A, "round4")
S0, S1, S2, S3, S4, S5 = (os.path.join(R, d) for d in
                          ("step0_smoke", "step1_lr_grid", "step2_ablation", "step3_full", "step4_efficiency", "step5_uncertainty"))
PRIORITY, LOWER = ["AURORA-v2", "AURORA-Net", "3D-CNN", "Swin-ViT"], ["TSN", "C-LSTM"]
N_SEEDS = {**{m: 5 for m in PRIORITY}, **{m: 3 for m in LOWER}}   # user decision 2026-12-22: 3 seeds for TSN/C-LSTM
out = []
say = lambda s="": out.append(s)
head = lambda s, c="-": (say(), say(s), say(c * len(s)), say())
read = lambda d, f: pd.read_csv(os.path.join(d, f)) if os.path.exists(os.path.join(d, f)) else None
pm = lambda v, n=2: f"{np.mean(v):.{n}f} ± {np.std(v, ddof=1):.{n}f}" if len(v) > 1 else f"{np.mean(v):.{n}f} (1 seed)"


def table(cols, rows):
    rows = [[str(c) for c in r] for r in rows]
    w = [max(len(x) for x in c) for c in zip(cols, *rows)]
    line = "+" + "+".join("-" * (i + 2) for i in w) + "+"
    fmt = lambda r: "| " + " | ".join(x.ljust(i) for x, i in zip(r, w)) + " |"
    out.extend([line, fmt(cols), line.replace("-", "="), *map(fmt, rows), line])


def confusion(d, m, seeds):
    c = sum(np.loadtxt(os.path.join(d, "runs", f"{m}_s{s}_confusion.csv"), delimiter=",") for s in seeds)
    (tp, fn), (fp, tn) = c.astype(int)  # class order Fight, NonFight
    return [m, len(seeds), tp, fn, fp, tn, f"{100 * tp / (tp + fn):.1f}", f"{100 * tn / (tn + fp):.1f}"]


def val_curves(log):
    """per-epoch VAL accuracy from a train.py log: epoch lines followed by the run's result line"""
    cur, curves = [], {}
    if not os.path.exists(log):
        return curves
    for ln in open(log, encoding="utf-8", errors="ignore"):
        e = re.match(r"\s+epoch (\d+)/\d+ val ([\d.]+)", ln)
        if e:
            cur = [] if int(e.group(1)) == 1 else cur
            cur.append(float(e.group(2)))
            continue
        r = re.match(r"(\S+) (\d+) \{", ln)
        if r:
            curves[(r.group(1), int(r.group(2)))] = cur
            cur = []
    return curves


def status(path, done, todo):
    return done if os.path.exists(path) else todo


s3 = read(S3, "results_seeds.csv")
g3 = {m: (s3[s3.method == m].sort_values("seed") if s3 is not None else pd.DataFrame()) for m in PRIORITY + LOWER}
n3 = {m: len(g3[m]) for m in g3}
lrc = read(S1, "lr_choice.csv")
lro = read(S1, "lr_override.csv")
lr_of = {r.model: r.lr for r in lrc[lrc.chosen].itertuples()} if lrc is not None else {}
if lro is not None:
    lr_of.update({r.model: float(r.lr) for r in lro.itertuples()})

say("=" * 78)
say("AURORA-Net / AURORA-v2: ROUND 4 RESULTS REPORT ON RWF-2000" + ("" if os.path.exists(os.path.join(R, "DONE")) else " (IN PROGRESS)"))
say("=" * 78)
say()
say(f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M} by aurora_round4/make_round4_report.py from the files in round4/. "
    "No result was entered by hand.")
say("Steps follow ROUND4_INSTRUCTIONS.md. Anything not finished is marked as such; re-running the script updates it.")

head("STATUS")
table(["Step", "Status"], [
    ["0 smoke test (AURORA-v2, with/without EMA)", status(os.path.join(S0, "smoke_results.csv"), "done, no crash", "not run")],
    ["1 lr grid {3e-4,1e-4,3e-5}, 6 models, PILOT", status(os.path.join(S1, "lr_choice.csv"), "done, chosen on VAL", "not run")],
    ["2 v2 ablation, 3 seeds, PILOT", status(os.path.join(S2, "ablation.csv"), "done, chosen on VAL", "not run")],
    *[[f"3 full protocol: {m}", f"{n3[m]} of {N_SEEDS[m]} seeds" + (" (done)" if n3[m] >= N_SEEDS[m] else "")]
      for m in PRIORITY + LOWER],
    ["4 efficiency, AURORA-v2 vs AURORA-Net", status(os.path.join(S4, "efficiency_16x224.csv"), "done", "not run yet")],
    ["5 uncertainty, best AURORA-v2 seed (VAL)", status(os.path.join(S5, "uncertainty.csv"), "done", "not run yet")],
])
say()
say("PILOT protocol = 8 frames, 112 px, 5 epochs, batch 8. FULL protocol = 16 frames, 224 px, 15 epochs, batch 4.")
say("AdamW, wd 1e-2, label smoothing 0.05; per-model lr from step 1 (VAL only); best epoch chosen on VAL; test read once per run.")
say("TSN and C-LSTM (lower priority in the instructions) were run with 3 seeds instead of 5 to save time (user decision 2026-12-22).")

# ---------------- step 3
head("R1. FULL PROTOCOL (STEP 3)")
done = [m for m in PRIORITY + LOWER if n3[m]]
table(["Model", "lr", "Seeds done", "Test acc (%)", "F1 (%)", "ROC-AUC", "Val acc (%)"],
      [[m, f"{lr_of.get(m, float('nan')):g}", f"{n3[m]} of {N_SEEDS[m]}"] +
       ([pm(g3[m].accuracy), pm(g3[m].f1), pm(g3[m].auc, 3), pm(g3[m].val_accuracy)] if n3[m] else ["NOT RUN YET"] * 4)
       for m in PRIORITY + LOWER])
say("\nmean ± std over seeds (std with ddof=1).")
if done:
    say("\nPer seed (all finished seeds, none dropped):\n")
    table(["Model", "Seed", "Test acc (%)", "F1 (%)", "ROC-AUC", "Val acc (%)", "Best epoch", "Note"],
          [[m, int(r.seed), f"{r.accuracy:.2f}", f"{r.f1:.2f}", f"{r.auc:.4f}", f"{r.val_accuracy:.2f}", int(r.best_epoch),
            "Round 3 run, same settings" if isinstance(getattr(r, "note", ""), str) and "Round 3" in r.note else ""]
           for m in done for r in g3[m].itertuples()])
    say("\nConfusion matrices, test split, summed over finished seeds:\n")
    table(["Model", "Seeds", "TP", "FN (miss)", "FP (false alarm)", "TN", "Fight recall (%)", "NonFight recall (%)"],
          [confusion(S3, m, list(g3[m].seed.astype(int))) for m in done])
    r3 = read(S3, "results.csv")
    if r3 is not None:
        say("\nModel size and speed (from train.py, 16x224; detailed latency is step 4):\n")
        table(["Model", "Params (M)", "GFLOPs", "GPU clips/s"],
              [[r.method, f"{r.params_M:.2f}", f"{r.gflops:.1f}", f"{r.fps:.0f}"] for r in r3.itertuples()])
    cv = val_curves(os.path.join(S3, "step3_log.txt"))
    say("\nVAL accuracy (%) at every epoch:\n")
    for m in done:
        for s in g3[m].seed.astype(int):
            c = cv.get((m, s))
            say(f"{m} seed {s}: " + (" ".join(f"{v:.2f}" for v in c) if c else "Round 3 run (curve in the Round 3 report)"))
    low = [f"{m} seed {s}" for m in done for s in g3[m].seed.astype(int) if cv.get((m, s)) and cv[(m, s)][-1] < 60]
    say("\n" + (f"WARNING: final-epoch VAL accuracy below 60 % for: {', '.join(low)}." if low
                else "No run collapsed: every finished run ends with VAL accuracy above 60 % (chance is 50 %)."))

# ---------------- step 1
head("R2. LEARNING-RATE GRID (STEP 1, PILOT, SEED 0)")
if lrc is not None:
    table(["Model", "lr", "Val acc (%)", "Best epoch", "Test acc (%)", "Chosen"],
          [[r.model, f"{r.lr:g}", f"{r.val_accuracy:.2f}", int(r.best_epoch), f"{r.accuracy:.2f}",
            "yes" if lr_of.get(r.model) == r.lr else ""] for r in lrc.itertuples()])
    say("\nChosen by VAL accuracy only. Test is shown for completeness and was not used.")
    if lro is not None:
        for r in lro.itertuples():
            say(f"Override: {r.model} lr {r.lr}. {r.reason}")

# ---------------- step 2
head("R3. AURORA-v2 ABLATION (STEP 2, PILOT, 3 SEEDS)")
ab = read(S2, "ablation.csv")
if ab is not None:
    table(["Config", "Run name", "Val acc (%)", "Test acc (%)"],
          [[r.config, r.method, f"{r.val_accuracy_mean:.2f} ± {r.val_accuracy_std:.2f}",
            f"{r.accuracy_mean:.2f} ± {r.accuracy_std:.2f}"] for r in ab.itertuples()])
    ch = os.path.join(S2, "v2_choice.txt")
    if os.path.exists(ch):
        say("\n" + open(ch, encoding="utf-8").read().strip().lstrip("= "))
    say("Final design chosen by mean VAL accuracy; all rows reported.")

# ---------------- steps 4, 5
head("R4. EFFICIENCY (STEP 4)")
ef = [f for f in ("efficiency_16x224.csv", "efficiency_8x112.csv") if os.path.exists(os.path.join(S4, f))]
if ef:
    for f in ef:
        e = read(S4, f)
        say(f"{f}:\n")
        table(list(e.columns), [[f"{v:.2f}" if isinstance(v, float) else v for v in row] for row in e.itertuples(index=False)])
        say()
else:
    say("Not run yet (scheduled right after the last priority-model seed).")

head("R5. UNCERTAINTY (STEP 5)")
u = read(S5, "uncertainty.csv")
if u is not None:
    ch = os.path.join(S5, "uncertainty_choice.txt")
    if os.path.exists(ch):
        say(open(ch, encoding="utf-8").read().strip().lstrip("= "))
    say(f"{len(u)} test clips, accuracy {100 * u.correct.mean():.2f} %.")
    if "entropy" in u:
        say(f"Mean predictive entropy: correct {u[u.correct == 1].entropy.mean():.4f}, wrong {u[u.correct == 0].entropy.mean():.4f}.")
else:
    say("Not run yet (scheduled right after step 4).")

dst = os.path.join(R, "ROUND4_RESULTS_REPORT.txt")
open(dst, "w", encoding="utf-8").write("\n".join(out) + "\n")
print("wrote", dst)
