"""Human-in-the-loop rounds for AURORA-Net (or a variant: --model AURORA-Net+all) -> hitl.csv (round, accuracy_mean, accuracy_std, queries).

The oracle here is the dataset's own label, i.e. a SIMULATED annotator. Say so in the paper unless real
annotators were used. Start from a labelled fraction; each round queries pool clips whose MC-dropout
entropy exceeds tau (at most `budget`), adds their labels, fine-tunes, and evaluates on test.

  python hitl.py --root DATA --seeds 0 1 2 --rounds 4 --tau 0.3 --budget 100
"""
import argparse
import copy
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from data import VideoFolder
from models_v3 import build
from train import fit, keep_awake, metrics, predict, seed_all

WORKERS = 4


@torch.no_grad()
def pool_entropy(model, ds, idx, dev, bs):
    model.eval()
    ent = []
    for x, _ in DataLoader(Subset(ds, idx), batch_size=bs, num_workers=WORKERS):
        ent.append(model.predict_uncertain(x.to(dev))[1].cpu())
    return torch.cat(ent).numpy() if ent else np.array([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--init_frac", type=float, default=0.3)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--ft_epochs", type=int, default=3)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--cache", default=None, help="frame cache from cache_frames.py")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="hitl.csv")
    ap.add_argument("--model", default="AURORA-Net", help="variant from models_v2.py, e.g. AURORA-Net+all")
    ap.add_argument("--bb_mult", type=float, default=1.0, help="backbone lr multiplier (same as train.py)")
    ap.add_argument("--select", nargs="+", choices=["entropy", "random"], default=["entropy"], help="random = Round 3 control")
    ap.add_argument("--resume", action="store_true", help="skip seeds already finished")
    a = ap.parse_args()
    keep_awake()
    global WORKERS
    WORKERS = a.workers
    kw = dict(T=a.T, size=a.size, cache=a.cache)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {"lr": 3e-4, "wd": 1e-2, "ls": 0.05, "epochs": a.epochs, "bb_mult": a.bb_mult}
    stem = a.out.rsplit(".", 1)[0]  # outputs: <stem>_<select>.csv and <stem>_<select>_seeds.csv
    files = {sel: f"{stem}_{sel}_seeds.csv" for sel in a.select}
    res = {sel: (pd.read_csv(f).to_dict("records") if a.resume and os.path.exists(f) else []) for sel, f in files.items()}
    pw = a.workers > 0  # persistent workers: Windows otherwise restarts every loader process each epoch
    for s in a.seeds:
        if all(sum(x["seed"] == s for x in res[sel]) == a.rounds + 1 for sel in a.select):
            print("seed", s, "already finished, reused", flush=True)
            continue
        for sel in a.select:
            res[sel] = [x for x in res[sel] if x["seed"] != s]
        seed_all(s)
        train_ds = VideoFolder(a.root, "train", train=True, **kw)
        eval_ds = VideoFolder(a.root, "train", train=False, **kw)  # same order, no augmentation
        ew = min(a.workers, 2)  # evaluation is deterministic, so its worker count cannot change results
        va = DataLoader(VideoFolder(a.root, "val", **kw), batch_size=a.bs, num_workers=ew, persistent_workers=pw)
        te = DataLoader(VideoFolder(a.root, "test", **kw), batch_size=a.bs, num_workers=ew, persistent_workers=pw)
        perm = np.random.RandomState(s).permutation(len(train_ds))
        k = int(a.init_frac * len(perm))
        model = build(a.model).to(dev)

        def train_and_test(labeled, r):
            tr = DataLoader(Subset(train_ds, labeled), batch_size=a.bs, shuffle=True, num_workers=a.workers,
                            drop_last=True, persistent_workers=pw)
            fit(model, tr, va, cfg if r == 0 else {**cfg, "lr": 1e-4}, dev, train_ds.pos,
                epochs=a.epochs if r == 0 else a.ft_epochs)
            P, Y = predict(model, te, dev)
            return metrics(P, Y, train_ds.pos)["accuracy"]

        # Round 0 does not depend on the query rule: train it once and start every rule from the same model.
        acc0 = train_and_test(list(perm[:k]), 0)
        state0 = copy.deepcopy(model.state_dict())
        for sel in a.select:
            model.load_state_dict(state0)
            seed_all(1000 + s)  # same random stream for every rule
            labeled, pool = list(perm[:k]), list(perm[k:])
            res[sel].append({"seed": s, "round": 0, "queries": 0, "pool": len(pool), "above_tau": 0, "accuracy": acc0})
            print(sel, res[sel][-1], flush=True)
            for r in range(1, a.rounds + 1):
                n_pool = len(pool)
                ent = pool_entropy(model, eval_ds, pool, dev, a.bs)
                order = np.argsort(-ent)
                n_above = int((ent > a.tau).sum())  # pool clips the entropy rule could return
                if sel == "random":  # Round 3 control: same budget, no entropy
                    pick = list(np.random.RandomState(1000 * s + r).permutation(len(pool))[: a.budget])
                else:
                    pick = [i for i in order if ent[i] > a.tau][: a.budget]
                labeled += [pool[i] for i in pick]  # oracle = dataset label (simulated)
                chosen = set(pick)
                pool = [p for j, p in enumerate(pool) if j not in chosen]
                acc = train_and_test(labeled, r)
                res[sel].append({"seed": s, "round": r, "queries": len(pick), "pool": n_pool, "above_tau": n_above, "accuracy": acc})
                print(sel, res[sel][-1], flush=True)
        for sel, f in files.items():  # after every seed, so an interruption loses at most one seed
            pd.DataFrame(res[sel]).to_csv(f, index=False)
    for sel in a.select:
        g = pd.DataFrame(res[sel]).groupby("round").agg(
            accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
            queries=("queries", "mean")).reset_index().fillna(0)
        g.to_csv(f"{stem}_{sel}.csv", index=False)


if __name__ == "__main__":
    main()
