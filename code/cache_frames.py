"""Decode every clip ONCE into a small frame cache, so training is not bottlenecked by video decoding.

  python cache_frames.py --root ../DATA --out ../FRAMES --K 16 --size 128

For each DATA/<split>/<cls>/<clip>.avi writes FRAMES/<split>/<cls>/<clip>.npy, uint8 (K, size, size, 3) RGB:
K frames at the centres of K equal segments of the video. VideoFolder(..., cache=FRAMES) then samples T of
these K frames (random offset per segment in train, centre in eval). Pilot runs use --size 128 so that
training crops 112x112 (= 128 / 1.14).
"""
import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np


def frames(path, K, size):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = sorted({min(int((i + 0.5) * max(n, 1) / K), max(n - 1, 0)) for i in range(K)})
    got, i, last = {}, 0, None
    while want and i <= want[-1]:
        if not cap.grab():          # frame count over-reported: stop and reuse the last decoded frame
            break
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                last = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA)
                got[i] = last
        i += 1
    cap.release()
    if last is None:
        raise RuntimeError(f"cannot decode {path}")
    out, prev = [], got[min(got)]
    for j in want:
        prev = got.get(j, prev)
        out.append(prev)
    while len(out) < K:             # very short clips: repeat the last frame
        out.append(out[-1])
    return np.stack(out[:K])


def job(a):
    src, dst, K, size = a
    if os.path.exists(dst):
        return None
    try:
        x = frames(src, K, size)
    except Exception as e:
        return f"{src}: {e!r}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.save(dst, x)
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    srcs = sorted(glob.glob(os.path.join(a.root, "*", "*", "*.*")))
    jobs = [(s, os.path.join(a.out, os.path.relpath(s, a.root)).rsplit(".", 1)[0] + ".npy", a.K, a.size) for s in srcs]
    with ProcessPoolExecutor(a.procs) as ex:
        errs = [e for e in ex.map(job, jobs, chunksize=8) if e]
    print(f"cached {len(jobs) - len(errs)}/{len(jobs)} clips to {a.out}")
    for e in errs:
        print("FAILED", e)
