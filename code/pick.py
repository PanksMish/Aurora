"""Round 4 choices, made on VAL accuracy only (test is never read here).

  python pick.py lr MODEL  STEP1_SEEDS_CSV          -> prints the val-best lr for MODEL (rows MODEL@lr<value>)
  python pick.py lrtable   STEP1_SEEDS_CSV OUT.csv  -> writes the whole lr grid with the chosen lr marked
  python pick.py v2        STEP2_RESULTS_CSV        -> prints "<method> <ema 0|1>": the AURORA-v2 config with best mean val
Overrides: step1_lr_grid/lr_override.csv (model,lr,reason), applied only to val ties, with the reason recorded.
Ties: the grid order 3e-4, 1e-4, 3e-5 decides (Round 3 default first), so the choice is reproducible.
"""
import os
import sys

import pandas as pd

GRID = [3e-4, 1e-4, 3e-5]


def lr_rows(path):
    d = pd.read_csv(path)
    d = d[d.method.str.contains("@lr")].copy()
    d["model"] = d.method.str.split("@lr").str[0]
    d["order"] = d.lr.map(lambda v: min(range(len(GRID)), key=lambda i: abs(GRID[i] - v)))
    return d


def override(path, model):
    """lr_override.csv next to the grid csv (model,lr,reason): a recorded, val-based tie-break decision."""
    f = os.path.join(os.path.dirname(os.path.abspath(path)), "lr_override.csv")
    if os.path.exists(f):
        o = pd.read_csv(f)
        o = o[o.model == model]
        if len(o):
            return float(o.iloc[0].lr)
    return None


def best_lr(d, model):
    r = d[d.model == model].sort_values(["val_accuracy", "order"], ascending=[False, True])
    if r.empty:
        sys.exit(f"no lr-grid rows for {model}")
    return r.iloc[0].lr


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "lr":
        o = override(sys.argv[3], sys.argv[2])
        print(f"{o if o is not None else best_lr(lr_rows(sys.argv[3]), sys.argv[2]):g}")
    elif cmd == "lrtable":
        d = lr_rows(sys.argv[2])
        pick = {m: (override(sys.argv[2], m) or best_lr(d, m)) for m in d.model.unique()}
        d["chosen"] = [abs(r.lr - pick[r.model]) < 1e-12 for r in d.itertuples()]
        d.sort_values(["model", "order"])[["model", "lr", "val_accuracy", "best_epoch", "accuracy", "chosen"]].to_csv(sys.argv[3], index=False)
    elif cmd == "v2":
        d = pd.read_csv(sys.argv[2])
        d = d[d.method.str.startswith("AURORA-v2")].sort_values("val_accuracy_mean", ascending=False)
        m = d.iloc[0].method
        print(m.split("@")[0], int(m.endswith("@ema")))
