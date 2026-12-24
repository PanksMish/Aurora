# Round 6 - run Islam-2S (instructions for the person or Claude session running it)

Goal: train ONE baseline (Islam-2S) with exactly the paper's protocol and send back `round6_out/`. Change no code. Invent nothing.

Needs: NVIDIA GPU >= 6 GB with CUDA, Python 3.10+, ~15 GB free disk, the **RWF-2000 zip** (Kaggle/official copy; same one used before).

1. `pip install torch torchvision pandas scikit-learn opencv-python numpy tqdm`
2. `bash setup_data.sh "/path/to/RWF-2000.zip"`  -> builds work/DATA and both frame caches, and checks the split equals Round 4's.
   If it prints `SPLIT CHECK: MISMATCH`, STOP and report (do not continue).
3. `nohup bash run_islam.sh > run.log 2>&1 &`   (smoke test, lr grid on validation, 5 seeds x 15 epochs, 2 speed runs; safe to re-run)
   Keep the machine plugged in, nothing else running (speed numbers). Do not change batch size; on out-of-memory, stop and report.
4. When done, zip `round6_out/` plus `nvidia-smi` output and `pip freeze`, and report: chosen lr, test accuracy mean +/- std and per-seed values, exactly as measured.
