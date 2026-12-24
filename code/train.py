"""Train and evaluate every model under ONE protocol and write results.csv for make_figures.py.

  python train.py --root DATA --models AURORA-Net 3D-CNN TSN C-LSTM Swin-ViT --seeds 0 1 2 3 4 --epochs 20
  python train.py ... --tune 12            # same random-search budget for every model, on val only
  python train.py ... --teacher_ckpt ckpt/Swin-ViT_s0.pt   # distil Swin-ViT into AURORA-Net
  python train.py ... --models AURORA-Net+all --bb_mult 0.3 --tag @bb0.3   # Round 2: --tag keeps variant rows apart

Round 2 (TRAIN_PATCH.md): models come from models_v2.py (AURORA-Net+ts/+tp/+dg/+aux/+all), backbone lr multiplier
--bb_mult, +aux auxiliary loss, --teacher_name. Each run also logs the best VAL accuracy per seed (used to choose the
final variant) and writes every seed to <out>_seeds.csv.

Protocol: hyper-parameters are tuned and the best epoch is chosen on the val split only. The test split
is evaluated once per run. Every model gets the same epochs, tuning budget, splits, seeds and pre-training
policy. Reported FPS = frames/s = T / latency at batch 1 on the device used here; GFLOPs = FLOPs/1e9
(torch FlopCounterMode, i.e. 2 x MACs). State both conventions in the paper.
"""
import argparse
import copy
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from data import VideoFolder
from ema import ModelEMA
from models_v3 import FAMILY as _FAMILY_V3
from models_v4 import build  # Round 4: superset of models_v3

FAMILY = {**_FAMILY_V3, "AURORA-v2": "Proposed"}  # Round 4 step 0.2


def checkpoint_swin(model):
    """Round 3 --grad_ckpt: recompute Swin blocks in the backward pass. Same gradients, less memory, slower."""
    from torch.utils.checkpoint import checkpoint
    from torchvision.models.video.swin_transformer import SwinTransformer3d
    for net in [m for m in model.modules() if isinstance(m, SwinTransformer3d)]:
        for stage in net.features:
            if isinstance(stage, torch.nn.Sequential):
                for blk in stage:
                    def fwd(x, f=blk.forward):
                        return checkpoint(f, x, use_reentrant=False) if torch.is_grad_enabled() else f(x)
                    blk.forward = fwd
    return model


def keep_awake():
    """Ask Windows not to sleep while this process lives (no system setting is changed)."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def loaders(root, T, bs, workers, size=224, cache=None):
    def mk(split, train, w, persist):
        return DataLoader(VideoFolder(root, split, T=T, size=size, train=train, cache=cache), batch_size=bs,
                          shuffle=train, num_workers=w, drop_last=train, pin_memory=True,
                          persistent_workers=persist and w > 0)
    # Round 4 RAM fix: val/test use at most 2 workers and test is not persistent (12 worker processes exhausted
    # Windows commit memory at 16x224). Eval data are fixed and unshuffled, so results do not change.
    ew = min(workers, 2)
    return mk("train", True, workers, True), mk("val", False, ew, True), mk("test", False, ew, False)


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            P.append(F.softmax(model(x.to(dev)).float(), -1).cpu())
        Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def metrics(P, Y, pos):
    yh = P.argmax(1)
    return dict(accuracy=100 * accuracy_score(Y, yh), f1=100 * f1_score(Y, yh, pos_label=pos),
                auc=roc_auc_score(Y == pos, P[:, pos]))


def fit(model, tr, va, cfg, dev, pos, teacher=None, epochs=None, ema=None):
    """Train; keep the epoch with the best VAL accuracy; return that val accuracy.
    Round 4: with ema, validation and the kept best state use the EMA copy (ema.module)."""
    epochs = epochs or cfg["epochs"]
    m = cfg.get("bb_mult", 1.0)  # TRAIN_PATCH edit 2: lower lr for pretrained backbones
    bb = [p for n, p in model.named_parameters() if "backbone" in n]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n]
    groups = [g for g in ({"params": bb, "lr": cfg["lr"] * m}, {"params": rest, "lr": cfg["lr"]}) if g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=cfg["wd"], fused=dev.type == "cuda")  # fused: same update, faster
    torch.backends.cudnn.benchmark = True  # Round 3, speed only; same for every model
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups],
                                                total_steps=epochs * len(tr), pct_start=0.1)
    best, state = -1.0, None
    fit.best_epoch = None
    for ep in range(epochs):
        model.train()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(x).float()
                loss = F.cross_entropy(logits, y, label_smoothing=cfg["ls"])
                aux = getattr(model, "aux_logits", None)  # TRAIN_PATCH edit 3: +aux loss
                if aux is not None:
                    loss = loss + 0.15 * (F.cross_entropy(aux[0].float(), y, label_smoothing=cfg["ls"])
                                          + F.cross_entropy(aux[1].float(), y, label_smoothing=cfg["ls"]))
                if teacher is not None:  # knowledge distillation
                    with torch.no_grad():
                        t = teacher(x).float()
                    kd = F.kl_div(F.log_softmax(logits / 2, -1), F.softmax(t / 2, -1), reduction="batchmean") * 4
                    loss = (1 - cfg.get("kd", 0.5)) * loss + cfg.get("kd", 0.5) * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if ema is not None:
                ema.update(model)
        evm = ema.module if ema is not None else model
        P, Y = predict(evm, va, dev)
        acc = metrics(P, Y, pos)["accuracy"]
        print(f"  epoch {ep + 1}/{epochs} val {acc:.2f}", flush=True)
        if acc > best:
            best, state = acc, copy.deepcopy(evm.state_dict())
            fit.best_epoch = ep + 1
    evm.load_state_dict(state)
    return best


def efficiency(model, T, size, dev):
    model.eval()
    x = torch.randn(1, T, 3, size, size, device=dev)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            model(x)
        for _ in range(10):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        lat = (time.perf_counter() - t0) / 50
    return params, fc.get_total_flops() / 1e9, T / lat


def tune(name, a, dev):
    rng = random.Random(123)  # identical sampled configs for every model
    best = (-1.0, None)
    for _ in range(a.tune):
        cfg = {"lr": 10 ** rng.uniform(-5, -3), "wd": 10 ** rng.uniform(-5, -1), "ls": rng.uniform(0, 0.2),
               "epochs": a.tune_epochs}
        seed_all(0)
        tr, va, _ = loaders(a.root, a.T, a.bs, a.workers, a.size, a.cache)
        m = build(name).to(dev)
        v = fit(m, tr, va, cfg, dev, tr.dataset.pos)
        if v > best[0]:
            best = (v, {**cfg, "epochs": a.epochs})
    os.makedirs("tuned", exist_ok=True)
    json.dump(best[1], open(f"tuned/{name}.json", "w"))
    return best[1]


def run(name, a, dev):
    cfg = {"lr": 3e-4, "wd": 1e-2, "ls": 0.05, "epochs": a.epochs, "kd": 0.5}
    if a.tune:
        cfg = {**cfg, **tune(name, a, dev)}
    elif os.path.exists(f"tuned/{name}.json"):
        cfg.update(json.load(open(f"tuned/{name}.json")))
    cfg["bb_mult"] = a.bb_mult  # TRAIN_PATCH edit 4
    if a.lr is not None:  # Round 4 step 1: lr grid / per-model chosen lr
        cfg["lr"] = a.lr
    label = name + a.tag        # row / checkpoint name, e.g. AURORA-Net+all@bb0.3
    os.makedirs("ckpt", exist_ok=True); os.makedirs("runs", exist_ok=True)
    rows, per_seed, model = [], [], None
    sp = os.path.splitext(a.out)[0] + "_seeds.csv"  # every seed, none dropped; written after each seed
    want = {"method": label, "epochs": cfg["epochs"], "T": a.T, "size": a.size, "bs": a.bs,
            "lr": cfg["lr"], "ema": a.ema}  # Round 4: a seed is reused only at the same lr and EMA
    for s in a.seeds:
        if a.resume and os.path.exists(sp):  # reuse a finished seed only if its protocol is identical
            o = pd.read_csv(sp)
            if set(want) <= set(o.columns):
                o = o[(o.seed == s) & np.logical_and.reduce([o[k] == v for k, v in want.items()])]
                if len(o):
                    per_seed.append(o.iloc[0].to_dict())
                    rows.append({k: per_seed[-1][k] for k in ("accuracy", "f1", "auc", "val_accuracy", "best_epoch")})
                    print(label, s, "already finished, reused", flush=True)
                    continue
        seed_all(s)
        tr, va, te = loaders(a.root, a.T, a.bs, a.workers, a.size, a.cache)
        model = build(name).to(dev)
        # EMA copy made before grad_ckpt patches block forwards (a deepcopy would keep calling the original blocks)
        ema = ModelEMA(model, a.ema) if a.ema > 0 else None  # Round 4 step 0.3
        if a.grad_ckpt:
            checkpoint_swin(model)
        teacher = None
        if a.teacher_ckpt and name.startswith("AURORA-Net"):  # TRAIN_PATCH edit 4
            teacher = build(a.teacher_name).to(dev).eval()
            teacher.load_state_dict(torch.load(a.teacher_ckpt, map_location=dev))
        val_acc = fit(model, tr, va, cfg, dev, tr.dataset.pos, teacher, ema=ema)
        evm = ema.module if ema is not None else model  # EMA copy for test, checkpoint, uncertainty
        P, Y = predict(evm, te, dev)  # test read once
        rows.append({**metrics(P, Y, tr.dataset.pos), "val_accuracy": val_acc, "best_epoch": fit.best_epoch})
        np.savetxt(f"runs/{label}_s{s}_confusion.csv", confusion_matrix(Y, P.argmax(1), labels=[0, 1]), fmt="%d", delimiter=",")
        torch.save(evm.state_dict(), f"ckpt/{label}_s{s}.pt")
        del ema, evm
        per_seed.append({"method": label, "seed": s, **rows[-1], "epochs": cfg["epochs"], "lr": cfg["lr"],
                         "wd": cfg["wd"], "ls": cfg["ls"], "bb_mult": a.bb_mult,
                         "teacher": f"{a.teacher_name}:{a.teacher_ckpt}" if teacher is not None else "",
                         "T": a.T, "size": a.size, "bs": a.bs, "ema": a.ema})
        new = pd.DataFrame(per_seed)
        if os.path.exists(sp):
            old = pd.read_csv(sp)
            new = pd.concat([old[old.method != label], new], ignore_index=True)
        new.to_csv(sp, index=False)
        print(label, s, rows[-1], flush=True)
    d = pd.DataFrame(rows)
    if model is None:
        model = build(name, pretrained=False).to(dev)  # all seeds reused: speed/size do not depend on weights
    p, g, fps = efficiency(model, a.T, a.size, dev)
    sd = lambda c: d[c].std(ddof=1) if len(d) > 1 else 0.0
    return {"method": label, "family": FAMILY.get(name.split("+")[0], "External"),  # TRAIN_PATCH edit 1
            "val_accuracy_mean": d.val_accuracy.mean(), "val_accuracy_std": sd("val_accuracy"),
            "accuracy_mean": d.accuracy.mean(), "accuracy_std": d.accuracy.std(ddof=1) if len(d) > 1 else 0.0,
            "f1_mean": d.f1.mean(), "f1_std": d.f1.std(ddof=1) if len(d) > 1 else 0.0,
            "auc_mean": d.auc.mean(), "auc_std": d.auc.std(ddof=1) if len(d) > 1 else 0.0,
            "fps": fps, "params_M": p, "gflops": g}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--tune", type=int, default=0)
    ap.add_argument("--tune_epochs", type=int, default=5)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", type=int, default=224, help="input resolution (crop size)")
    ap.add_argument("--cache", default=None, help="frame cache from cache_frames.py (fast; skips video decoding)")
    ap.add_argument("--teacher_ckpt", default=None)
    ap.add_argument("--teacher_name", default="Swin-ViT", help='"3D-CNN" is a cheaper teacher; same frames/size as student')
    ap.add_argument("--bb_mult", type=float, default=1.0, help="backbone lr = lr x bb_mult")
    ap.add_argument("--tag", default="", help="suffix for the method name in results/ckpt/runs, e.g. @bb0.3 (no spaces)")
    ap.add_argument("--grad_ckpt", action="store_true", help="Round 3: gradient checkpointing for Swin-ViT (memory only)")
    ap.add_argument("--resume", action="store_true", help="Round 3: skip seeds already in <out>_seeds.csv with the same protocol")
    ap.add_argument("--lr", type=float, default=None, help="Round 4: peak lr (default 3e-4 or tuned/<model>.json)")
    ap.add_argument("--ema", type=float, default=0.0, help="Round 4: EMA decay (0 = off; 0.98 pilot, 0.99 full)")
    ap.add_argument("--out", default="results.csv")
    a = ap.parse_args()
    if a.teacher_ckpt and not os.path.exists(a.teacher_ckpt):
        ap.error(f"teacher checkpoint {a.teacher_ckpt} not found: train {a.teacher_name} first")
    if " " in a.tag:
        ap.error("--tag must not contain spaces")
    keep_awake()
    dev =torch.device("cuda" if torch.cuda.is_available() else "cpu")
    old = pd.read_csv(a.out) if os.path.exists(a.out) else pd.DataFrame()
    for name in a.models:
        row = run(name, a, dev)
        old = pd.concat([old[old.get("method", pd.Series(dtype=str)) != row["method"]], pd.DataFrame([row])], ignore_index=True)
        old.to_csv(a.out, index=False)  # written after every model so a crash loses nothing
