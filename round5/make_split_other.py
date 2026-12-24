"""Build a second dataset in the same layout as RWF-2000: OUT/{train,val,test}/{Fight,NonFight}/*.ext

  python make_split_other.py --src <folder with the two class folders> --pos <violent folder name> --neg <non-violent folder name> --out ../DATA2 --name hockey
  Hockey Fights: folders usually 'fight' / 'nonfight'  -> --pos fight --neg nonfight
  RLVS:          folders 'Violence' / 'NonViolence'    -> --pos Violence --neg NonViolence

Seeded (default 0), class-stratified 70 / 15 / 15 split. These datasets give no source-video ids, so every clip is treated
as its own source (say this in the paper). Writes splits_<name>/{train,val,test}.txt next to this script. Files are copied.
"""
import argparse, glob, os, random, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--pos", required=True); ap.add_argument("--neg", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--val", type=float, default=0.15); ap.add_argument("--test", type=float, default=0.15)
a = ap.parse_args()
EXT = (".avi", ".mp4", ".mpg", ".mpeg", ".mov", ".mkv")
here = os.path.dirname(os.path.abspath(__file__)); sd = os.path.join(here, f"splits_{a.name}"); os.makedirs(sd, exist_ok=True)
split = {"train": [], "val": [], "test": []}
for cls, folder in (("Fight", a.pos), ("NonFight", a.neg)):
    files = sorted(f for f in glob.glob(os.path.join(a.src, folder, "**", "*"), recursive=True) if f.lower().endswith(EXT))
    assert files, f"no videos under {os.path.join(a.src, folder)}"
    random.Random(a.seed).shuffle(files)
    nt, nv = round(a.test * len(files)), round(a.val * len(files))
    parts = {"test": files[:nt], "val": files[nt:nt + nv], "train": files[nt + nv:]}
    for k, v in parts.items():
        split[k] += [(cls, f) for f in v]
    print(cls, {k: len(v) for k, v in parts.items()})
for k, v in split.items():
    names = set()
    with open(os.path.join(sd, f"{k}.txt"), "w", encoding="utf-8") as fh:
        for cls, f in sorted(v):
            n = os.path.basename(f)
            assert (cls, n) not in names, f"duplicate file name {n} (rename one)"; names.add((cls, n))
            dst = os.path.join(a.out, k, cls, n); os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst): shutil.copyfile(f, dst)
            fh.write(f"{cls}/{n}\n")
print("done; split lists in", sd, "- keep them and send them back")
