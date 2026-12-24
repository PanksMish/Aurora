"""Extra efficiency numbers (ROUND2_INSTRUCTIONS step 8): CPU latency and GPU throughput at a larger batch,
in addition to the batch-1 GPU FPS that train.py reports. Weights do not affect speed, so untrained models
with the same architecture are timed. Run it when nothing else is using the GPU/CPU.

  python efficiency.py --T 8 --size 112 --out pilot/efficiency.csv
"""
import argparse
import os
import platform
import time

import pandas as pd
import torch

from models_v4 import build

MODELS = ["AURORA-Net", "3D-CNN", "TSN", "C-LSTM", "Swin-ViT"]


def bench(model, x, dev, n, warm, amp):
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
        for _ in range(warm):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def cpu_name():
    if platform.system() == "Windows":
        try:
            import subprocess
            out = subprocess.run(["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True).stdout.strip()
            return out or platform.processor()
        except Exception:
            pass
    return platform.processor()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--big_bs", type=int, default=32)
    ap.add_argument("--cpu_threads", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="efficiency.csv")
    a = ap.parse_args()
    torch.set_num_threads(a.cpu_threads)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    rows = []
    for name in a.models:
        m = build(name, pretrained=False).eval()
        r = {"method": name, "T": a.T, "size": a.size}
        # CPU, batch 1, fp32
        lat = bench(m, torch.randn(1, a.T, 3, a.size, a.size), torch.device("cpu"), n=10, warm=2, amp=False)
        r.update(cpu_latency_ms_bs1_fp32=1000 * lat, cpu_fps_bs1_fp32=a.T / lat)
        if gpu:
            d = torch.device("cuda")
            m = m.to(d)
            lat = bench(m, torch.randn(1, a.T, 3, a.size, a.size, device=d), d, n=50, warm=10, amp=False)
            r.update(gpu_latency_ms_bs1_fp32=1000 * lat, gpu_fps_bs1_fp32=a.T / lat)
            lat = bench(m, torch.randn(1, a.T, 3, a.size, a.size, device=d), d, n=50, warm=10, amp=True)
            r.update(gpu_latency_ms_bs1_bf16=1000 * lat, gpu_fps_bs1_bf16=a.T / lat)
            x = None
            try:  # Round 3: cap memory so Windows cannot silently spill to system RAM; a failure is reported, not guessed
                torch.cuda.set_per_process_memory_fraction(0.9)
                x = torch.randn(a.big_bs, a.T, 3, a.size, a.size, device=d)
                lat = bench(m, x, d, n=20, warm=5, amp=True)
                r.update(**{f"gpu_clips_per_s_bs{a.big_bs}_bf16": a.big_bs / lat,
                            f"gpu_fps_bs{a.big_bs}_bf16": a.big_bs * a.T / lat})
            except torch.OutOfMemoryError:
                r.update(**{f"gpu_clips_per_s_bs{a.big_bs}_bf16": "not run (out of memory)",
                            f"gpu_fps_bs{a.big_bs}_bf16": "not run (out of memory)"})
            del m, x
            torch.cuda.empty_cache()
        r.update(cpu=cpu_name(), cpu_threads=a.cpu_threads, gpu=gpu or "none")
        rows.append(r)
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out)
