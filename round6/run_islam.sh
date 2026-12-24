#!/usr/bin/env bash
# Round 6: ONE published-style lightweight baseline (Islam-2S) under the SAME protocol as the paper.
# Run from anywhere with Git Bash / Linux bash:   bash run_islam.sh
# Edit the 3 paths below. Needs the same DATA split and frame caches you used in Round 4.
# Time: roughly the cost of AURORA-base (grid: 3 short pilot runs; final: 5 seeds x 15 epochs).
# Plug in the laptop, keep the same power mode as before. The script is safe to re-run (--resume).
set -eo pipefail
CODE="$(cd "$(dirname "$0")/../code" && pwd)"
DATA="C:/Users/SHRAVANI/Downloads/aurora_harness/DATA"        # RWF-2000 split used in Round 4
F112="C:/Users/SHRAVANI/Downloads/aurora_harness/FRAMES"      # 8 x 112 px frame cache
F224="C:/Users/SHRAVANI/Downloads/aurora_round3/FRAMES_256"   # 224 px frame cache
OUT="$(pwd)/round6_out"; mkdir -p "$OUT"; cd "$OUT"
PY="python -u -W ignore"
PILOT="--root $DATA --cache $F112 --T 8 --size 112 --bs 8 --workers 4"
FULL="--root $DATA --cache $F224 --T 16 --size 224 --bs 4 --workers 4"
M=Islam-2S

echo "=== smoke test"; $PY $CODE/train.py $PILOT --epochs 1 --seeds 0 --models $M --out smoke.csv

echo "=== step 1: lr grid on VALIDATION (pilot protocol, seed 0)"
for lr in 3e-4 1e-4 3e-5; do
  $PY $CODE/train.py $PILOT --epochs 5 --seeds 0 --resume --lr $lr --tag @lr$lr --models $M --out lr_grid_results.csv 2>&1 | tee -a step1_log.txt
done
# pick the lr with the best VAL accuracy (ties: 3e-4, then 1e-4, then 3e-5; test is never used)
LR=$(python - <<'PY'
import pandas as pd
d=pd.read_csv("lr_grid_results.csv"); d=d[d.method.str.contains("@lr")].copy()
d["lr"]=d.method.str.split("@lr").str[1].astype(float)
order={3e-4:0,1e-4:1,3e-5:2}
d["o"]=d.lr.map(lambda v:min(order,key=lambda k:abs(k-v))).map(order)
print(d.sort_values(["val_accuracy_mean","o"],ascending=[False,True]).iloc[0].lr)
PY
)
echo "chosen lr (val): $LR" | tee lr_choice.txt

echo "=== step 2: full protocol, 5 seeds (16 frames, 224 px, 15 epochs, batch 4)"
for seeds in "0" "0 1" "0 1 2" "0 1 2 3" "0 1 2 3 4"; do
  $PY $CODE/train.py $FULL --epochs 15 --seeds $seeds --resume --lr $LR --models $M --out results.csv 2>&1 | tee -a step2_log.txt
done

echo "=== step 3: speed (run with nothing else running, laptop plugged in)"
for run in 1 2; do
  $PY $CODE/efficiency.py --models $M --T 16 --size 224 --out efficiency_16x224_run$run.csv 2>&1 | tee -a speed_log.txt
done
echo "=== DONE. Send back the whole round6_out folder (zip it)."
