# Round 5 - final measurements

## 1. Speed, one clean session (about 1 hour; do this first)
Plug in the charger, Windows power mode = Best performance, let the laptop cool, close everything else. Edit the paths at the top of
run_round5.sh, then `bash run_round5.sh speed`. It measures all 6 models at 16 frames x 224 px, twice
(CPU ms/clip, GPU ms/clip fp32 and bf16 at batch 1, GPU clips/s at batch 32; Swin-ViT may be OOM at batch 32 - write "OOM").
Send both CSVs and speed_log.txt (it prints GPU temperature and power). Reason: the same model differed by 2x between sessions.

## 2. Second dataset: Hockey Fights (1000 clips) or RLVS (2000 clips) - whichever you can get
 a. Note the source link and licence. b. `python make_split_other.py --src <folder> --pos <violent-folder> --neg <non-violent-folder> --out <DATA2> --name hockey`
 (70/15/15, seeded, class-stratified; keep and send round5/splits_<name>/). c. `bash run_round5.sh data2`:
 builds the frame cache (32 frames, 256 px) and trains AURORA-v2, AURORA-Net (v1), 3D-CNN, Swin-ViT, TSN, C-LSTM, 15 epochs, batch 4,
 seeds 0 1 2, each at the learning rate chosen on RWF-2000 (not re-tuned). If time is short run only AURORA-v2, 3D-CNN, Swin-ViT, TSN
 (edit the run lines at the bottom of the script).
Send results.csv, results_seeds.csv, runs/*_confusion.csv, per-epoch VAL curves (epoch_curves.py), logs, split lists.

## 3. Edge device (only if you can borrow one: Jetson / Raspberry Pi): efficiency.py --models AURORA-v2 3D-CNN TSN --T 16 --size 224
Send the CSV with the device name and power mode. Otherwise write "not available".

## 4. Licence: ask the RWF-2000 authors (or confirm the Kaggle copy's terms) whether a few test frames may be printed in a paper. Send the reply.

## 5. Optional: TSN and C-LSTM seeds 3 and 4 on RWF-2000; dump_uncertainty.py for AURORA-v2 seeds 1 and 2.

## Send back
efficiency CSVs, speed_log, dataset-2 results and splits and licence note, edge numbers, licence reply, updated report, exact commands, pip freeze, hardware.
