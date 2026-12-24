"""Build ablation.csv from results.csv rows.   python make_ablation.py results.csv ablation.csv "AURORA-Net=Base" "AURORA-Net+ts=+Temporal shift" ...
Each argument is METHOD=LABEL, in the order they should appear in the figure."""
import sys

import pandas as pd

df = pd.read_csv(sys.argv[1]).set_index("method")
rows = []
for arg in sys.argv[3:]:
    m, label = arg.split("=", 1)
    r = df.loc[m]  # KeyError if that variant was not run: nothing is filled in for you
    rows.append({"config": label, "method": m, "val_accuracy_mean": r.val_accuracy_mean, "val_accuracy_std": r.val_accuracy_std,
                 "accuracy_mean": r.accuracy_mean, "accuracy_std": r.accuracy_std})  # Round 4: val added (design is chosen on val)
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
