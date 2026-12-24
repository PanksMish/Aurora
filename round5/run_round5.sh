#!/usr/bin/env bash
# Round 5. Edit the 4 paths in SETTINGS, then:  bash run_round5.sh speed   |   bash run_round5.sh data2
# Run 'speed' FIRST, alone, with the laptop plugged in (Best performance), cooled, and nothing else running.
set -eo pipefail
############ SETTINGS (edit) ############
CODE="$(cd "$(dirname "$0")/../code" && pwd)"       # the code/ folder of this package (or your own latest code folder)
DATA2="C:/path/to/DATA2"                              # output of make_split_other.py
F224_2="C:/path/to/FRAMES2_256"                       # frame cache for dataset 2 (made below)
OUT="$(pwd)/round5_out"                               # results go here
#########################################
PY="python -u -W ignore"; mkdir -p "$OUT"; cd "$OUT"
say(){ echo "=== $(date '+%F %T') $*"; }

if [ "$1" = "speed" ]; then
  # one clean session, all 6 models, 16 frames 224 px, twice. (efficiency.py measures CPU, GPU bs1 fp32/bf16, GPU bs32.)
  for run in 1 2; do
    say "speed run $run"
    $PY $CODE/efficiency.py --models AURORA-v2 AURORA-Net 3D-CNN Swin-ViT TSN C-LSTM --T 16 --size 224 --out efficiency_16x224_run$run.csv 2>&1 | tee -a speed_log.txt
  done
  nvidia-smi --query-gpu=name,temperature.gpu,power.draw,clocks.sm --format=csv | tee -a speed_log.txt
  say "speed done"; exit 0
fi

if [ "$1" = "data2" ]; then
  # NOTE: 'AURORA-Net' in the code = AURORA-v1; 'AURORA-v2' = the proposed model.
  # Learning rates are the RWF-2000 grid choices (NOT re-tuned on dataset 2; say so in the paper).
  [ -d "$F224_2" ] || { say "cache frames: 32 per clip, 256 px"; $PY $CODE/cache_frames.py --root "$DATA2" --out "$F224_2" --K 32 --size 256 2>&1 | tee -a data2_log.txt; }
  FULL="--root $DATA2 --cache $F224_2 --T 16 --size 224 --bs 4 --workers 4"
  run(){ # model lr [extra flags]
    say "dataset 2: $1 lr $2"; $PY $CODE/train.py $FULL --epochs 15 --seeds 0 1 2 --resume --lr $2 $3 --models $1 --out results.csv 2>&1 | tee -a data2_log.txt; }
  run AURORA-v2 3e-5
  run AURORA-Net 3e-4
  run 3D-CNN 1e-4
  run Swin-ViT 1e-4 --grad_ckpt
  run TSN 1e-4
  run C-LSTM 3e-4
  say "dataset 2 done"; exit 0
fi
echo "usage: bash run_round5.sh speed | data2"; exit 1
