# AURORA Round 6 results: Islam-2S (run 2026-12-25)

**Test accuracy 84.00 ± 1.63 %** (5 seeds; per seed 0-4: 83.50, 82.50, 86.75, 83.25, 84.00). F1 84.14 ± 1.32 %, ROC-AUC 0.909 ± 0.010.
Learning rate chosen on validation: **1e-4**. Full tables: `ROUND6_RESULTS_REPORT.txt`; raw values: `results_seeds.csv`.

- On the same split and protocol, this mean is above AURORA-Net (82.35 ± 2.94) and AURORA-v2 (81.55 ± 1.87). The seed ranges overlap; no significance test was run.
- Code, batch size and protocol were not changed. `SPLIT CHECK: OK` (`setup_data.log`).
- Data: the disk was too small to rebuild the data, so the videos and frame caches from the earlier rounds were hard-linked into `work/` before running `setup_data.sh`. All 2,000 videos match the RWF-2000 zip by CRC. The caches were checked for file names and sizes, with array shapes sampled; they were not regenerated.
- Speed: 2 runs, plugged in, Windows "Best performance" mode, Edge/WhatsApp/Grammarly/Epic closed (`SPEED_CONDITIONS.txt`). Training itself ran in Balanced mode.
- `ROUND6_RESULTS_REPORT.txt`, `SPEED_CONDITIONS.txt` and this file are additions; `run_islam.sh` does not produce them.

**Correction to the Round 4 report:** in "Model size and speed", the column labelled "GPU clips/s" is really **frames/s** (T / latency). The numbers are right; divide by 16 for clips/s.
