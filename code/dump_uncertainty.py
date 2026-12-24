"""Write per-clip test predictions and MC-dropout uncertainty for the uncertainty histogram.

  python dump_uncertainty.py --root ..\\DATA --ckpt ckpt\\AURORA-Net_s0.pt --model AURORA-Net --T 8 --size 112 --out uncertainty.csv

Columns: clip, label, pred, p_fight, entropy, correct.  The same clips and frame settings as train.py's test split.
"""
import argparse
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from data import VideoFolder
from models_v4 import build

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="AURORA-Net"); ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--size", type=int, default=112); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--cache", default=None, help="frame cache used in training (same frames as train.py)")
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--seed", type=int, default=0, help="MC-dropout seed")
    ap.add_argument("--out", default="uncertainty.csv")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = VideoFolder(a.root, "test", T=a.T, size=a.size, cache=a.cache)
    m = build(a.model, pretrained=False).to(dev)
    m.load_state_dict(torch.load(a.ckpt, map_location=dev)); m.eval()
    pos = ds.pos
    rows = []
    torch.manual_seed(a.seed)
    for k, (x, y) in enumerate(DataLoader(ds, batch_size=a.bs, num_workers=a.workers)):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            p, ent = m.predict_uncertain(x.to(dev))
        for j in range(len(y)):
            i = k * a.bs + j
            pred = int(p[j].argmax()); lab = int(y[j])
            rows.append({"clip": str(ds.items[i][0]), "label": lab, "pred": pred,
                         "p_fight": float(p[j][pos]), "entropy": float(ent[j]), "correct": int(pred == lab)})
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows), "clips; accuracy", np.mean([r["correct"] for r in rows]))


if __name__ == "__main__":
    main()
