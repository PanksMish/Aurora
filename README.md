# AURORA — lightweight dual-stream violence detection

Code, splits and the main measured results for **AURORA: A Lightweight Dual-Stream Network for Violence Detection in Surveillance Video — An Accuracy–Efficiency Study** (Pankaj Mishra, Shravani Mohide; K. J. Somaiya School of Engineering, Somaiya Vidyavihar University).

AURORA uses two MobileNetV2 streams (appearance and half-resolution frame differences), a per-frame descriptor with a residual temporal convolution and attention pooling, gated fusion, and a Monte-Carlo-dropout head that returns a fight probability and a predictive entropy. It has 5.3 M parameters and 11.4 GFLOPs per 16-frame clip.

## Model names (code vs paper)
| name in code | name in paper | what it is |
|---|---|---|
| `AURORA-v2` | **AURORA** (proposed) | half-res motion stream, temporal conv + attention pooling, gated fusion, frozen BatchNorm |
| `AURORA-Net` | AURORA-base | the earlier design: ConvLSTM + cross-stream attention (CAF) |
| `AURORA-v2+none/+lr/+tc/+gf/+fb` | ablation rows | AURORA with only the listed switches |
| `AURORA-Net+sg+nu`, `+cc+nu`, `+nu` | ablation rows | base model: appearance only / + motion (concat) / + CAF |
| `Islam-2S` | baseline | two-stream SepConvLSTM design in the style of Islam et al. (IJCNN 2021), adapted to our pipeline; NOT their model (see header of `code/external.py`) |
| `3D-CNN`, `Swin-ViT`, `TSN`, `C-LSTM` | baselines | R3D-18, Swin3D-T, TSN (ResNet-50), MobileNetV2 + ConvLSTM |

## Measured results (test set, mean ± std over seeds; one protocol for all models)
Full protocol: 16 frames, 224×224, 15 epochs, batch 4, AdamW, one-cycle schedule, label smoothing 0.05, bf16. The learning rate of each model was chosen on validation data only; the test set is read once per run.

| Model | RWF-2000 acc (%) | Hockey Fights acc (%) | Params (M) | GFLOPs | GPU ms/clip (fp32, bs 1) | CPU ms/clip |
|---|---|---|---|---|---|---|
| AURORA | 81.55 ± 1.87 | 94.67 ± 1.33 | 5.30 | 11.4 | 16.1 | 165.9 |
| AURORA-base | 82.35 ± 2.94 | 94.89 ± 0.38 | 5.24 | 18.9 | 29.7 | 264.6 |
| 3D-CNN | 89.05 ± 0.76 | 97.11 ± 1.39 | 33.17 | 325.6 | 48.8 | 741.8 |
| Swin-ViT | 88.30 ± 2.26 | 97.56 ± 1.02 | 27.85 | 87.8 | 64.3 | 508.5 |
| TSN | 80.92 ± 1.23 (3 seeds) | 98.44 ± 0.77 | 23.51 | 130.8 | 38.5 | 485.1 |
| C-LSTM | 77.50 ± 1.50 (3 seeds) | 96.67 ± 1.15 | 3.57 | 11.7 | 16.9 | 143.8 |
| Islam-2S (adapted, not the published model) | 84.00 ± 1.63 | not run | 5.04 | 18.8 | 30.3* | 311.8* |

RWF-2000: 5 seeds (TSN, C-LSTM 3). Hockey Fights: 3 seeds, learning rates reused from RWF-2000 and not re-tuned. Speed: one session, mean of two runs (*Islam-2S was timed later, same laptop and settings), RTX 4050 Laptop GPU and Core i5-13420H.

**Read this honestly:** AURORA is a cheap model, not an accurate one. It is 7–8 points below 3D-CNN and Swin-ViT on RWF-2000, trails the stronger baselines on Hockey Fights (a small, nearly saturated test set: 150 clips), and is not more accurate or faster than the similarly priced C-LSTM there. Its case is 28× / 7.7× fewer GFLOPs than 3D-CNN / Swin-ViT and 1.6–1.8× the speed of AURORA-base at equal accuracy. Training is not bit-for-bit reproducible on our hardware (cuDNN benchmark mode); the same configuration varied by a few points between runs.

## Layout
```
code/             training, models, evaluation (see below)
round5/           second-dataset split builder and the run script for speed + Hockey Fights
splits/           exact train/val/test lists for RWF-2000 (our 85/15 train/val split) and Hockey Fights (70/15/15)
results/          per-seed CSVs, per-model confusion matrices, learning-rate grid, speed runs, ablations (including the v2 switch ablation per seed), HITL (mean/std per round) and uncertainty (seed 0)
paper_figures/    scripts that draw the paper's figures from results/
```
Key files: `code/train.py` (all models and flags), `code/models_v4.py` (AURORA; imports `models_v3.py`, which holds the base model, baselines and ablation switches), `code/data.py`, `code/cache_frames.py`, `code/make_split.py` (RWF-2000 split, groups clips by source video), `code/efficiency.py` (params, GFLOPs, CPU/GPU latency), `code/dump_uncertainty.py`, `code/hitl.py`, `code/pick.py` (learning-rate choice by validation), `code/ema.py`.

## Quick start
```bash
pip install -r requirements.txt          # install torch/torchvision for your CUDA from pytorch.org
# 1. data: RWF-2000 and Hockey Fights are NOT included (see Data). Layout: ROOT/{train,val,test}/{Fight,NonFight}/*.avi
python code/make_split.py --zip RWF-2000.zip --out DATA --val_frac 0.15 --seed 0      # RWF-2000
python round5/make_split_other.py --src <folder> --pos fight --neg nonfight --out DATA2 --name hockey   # Hockey Fights
# 2. cache frames once (32 frames/clip at 256 px)
python code/cache_frames.py --root DATA --out FRAMES --K 32 --size 256
# 3. train (AURORA = AURORA-v2 in code)
python code/train.py --root DATA --cache FRAMES --models AURORA-v2 --seeds 0 1 2 3 4 \
       --epochs 15 --T 16 --size 224 --bs 4 --lr 3e-5 --out results.csv
# 4. cost and speed
python code/efficiency.py --models AURORA-v2 AURORA-Net 3D-CNN Swin-ViT TSN C-LSTM --T 16 --size 224 --out efficiency.csv
```
Learning rates used: AURORA 3e-5, AURORA-base 3e-4, 3D-CNN 1e-4, Swin-ViT 1e-4 (with `--grad_ckpt`), TSN 1e-4, C-LSTM 3e-4. Run `python code/train.py -h` for all flags. `round5/run_round5.sh` shows the exact Hockey Fights and speed procedure (edit the paths at its top).

## Data
The datasets are not redistributed here.
- **RWF-2000** — Cheng, Cai, Li, ICPR 2020: <https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection>. Check the authors' terms before use.
- **Hockey Fights** — Bermejo Nievas et al., CAIP 2011 (VISILAB, Universidad de Castilla-La Mancha): <http://visilab.etsii.uclm.es/personas/oscar/FightDetection/HockeyFights.zip>. We used a Kaggle copy whose licence field reads "unknown"; the clips have no source-video ids, so each clip is its own source in our split.

We use the datasets for non-commercial research only and do not print frames from them.

## Notes
- Per-seed HITL curves and per-seed pilot component-ablation results are in `results/rwf2000/pilot/`.
- Not in this repository: edge-device timings (not measured) and re-runs of published lightweight models (not done).
- Accuracy tables come from one deterministic forward pass; MC dropout (K=8) is used only for the uncertainty analysis.
- `results/rwf2000/uncertainty_seed0.csv` and the uncertainty AUROC (0.78) come from **one** trained model (seed 0).
- HITL (`code/hitl.py`): entropy-based selection did **not** beat random selection in our pilot (5 seeds); we make no claim for it.
- The pilot ablations use 8 frames, 112 px, 5 epochs; see the paper for the protocol.

## Licence and citation
No licence file is included yet — add one before others reuse the code. Citation details will be added once the paper is published.
