"""Build DATA/{train,val,test}/{Fight,NonFight}/ from the RWF-2000 zip and write the split files.

  python make_split.py --zip "path/to/RWF-2000.zip" --out ../DATA --val_frac 0.15 --seed 0

Protocol (INSTRUCTIONS_FOR_COAUTHOR.md section 3):
- the official RWF-2000 val set becomes TEST (never used for tuning);
- VAL is a fixed, seeded, class-stratified fraction of the official train set;
- clips are grouped by source video (file name '<videoID>_<k>.avi'), so no source video spans two splits.
Writes splits/{train,val,test}.txt (one 'Class/file.avi' per line) next to this script; commit them.
"""
import argparse
import collections
import hashlib
import os
import random
import shutil
import zipfile


def src_id(fname):
    return fname.rsplit(".", 1)[0].rsplit("_", 1)[0]


def safe_name(fname):
    """Some Kaggle names are mojibake (non-ASCII, >260-char paths on Windows): give them a short ASCII
    name that keeps the '<source>_<k>.avi' structure, so source-video grouping is unchanged."""
    if fname.isascii() and len(fname) <= 80:
        return fname
    k = fname.rsplit(".", 1)[0].rsplit("_", 1)[-1]
    return f"src{hashlib.md5(src_id(fname).encode('utf-8')).hexdigest()[:10]}_{k}.avi"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    z = zipfile.ZipFile(a.zip)
    members = {}  # (official_split, cls, fname) -> zip member name
    for n in z.namelist():
        p = n.strip("/").split("/")
        if len(p) >= 3 and p[-1].lower().endswith(".avi"):
            members[(p[-3], p[-2], p[-1])] = n
    assert members, "no .avi files found in the zip"
    classes = sorted({c for _, c, _ in members})
    assert len(classes) == 2, classes

    train = [(c, f) for s, c, f in members if s == "train"]
    test = [(c, f) for s, c, f in members if s == "val"]  # official val -> test

    # group train clips by source video, then greedily fill val per class up to the target
    groups = collections.defaultdict(list)
    for c, f in train:
        groups[src_id(f)].append((c, f))
    gids = sorted(groups)
    random.Random(a.seed).shuffle(gids)
    per_cls = collections.Counter(c for c, _ in train)
    target = {c: round(a.val_frac * per_cls[c]) for c in classes}
    have = collections.Counter()
    val_ids = set()
    for g in gids:
        cnt = collections.Counter(c for c, _ in groups[g])
        if all(have[c] + cnt[c] <= target[c] for c in cnt):
            val_ids.add(g)
            have.update(cnt)
        if all(have[c] >= target[c] for c in classes):
            break
    split = {"train": sorted(x for x in train if src_id(x[1]) not in val_ids),
             "val": sorted(x for x in train if src_id(x[1]) in val_ids),
             "test": sorted(test)}

    # sanity: no source video in two splits
    ids = {k: {src_id(f) for _, f in v} for k, v in split.items()}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])

    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "splits"), exist_ok=True)
    renamed = []
    for k, v in split.items():
        with open(os.path.join(here, "splits", f"{k}.txt"), "w", encoding="utf-8") as fh:
            fh.writelines(f"{c}/{safe_name(f)}\n" for c, f in v)
        off = "val" if k == "test" else "train"
        for c, f in v:
            if safe_name(f) != f:
                renamed.append(f"{k}/{c}/{safe_name(f)}\t{members[(off, c, f)]}\n")
            dst = os.path.join(a.out, k, c, safe_name(f))
            if os.path.exists(dst):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(members[(off, c, f)]) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
        print(k, len(v), dict(collections.Counter(c for c, _ in v)), "source videos:", len(ids[k]), flush=True)
    with open(os.path.join(here, "splits", "renamed.tsv"), "w", encoding="utf-8") as fh:
        fh.write("new_path\toriginal_zip_member\n")
        fh.writelines(renamed)
    print("renamed (non-ASCII/long names):", len(renamed))


if __name__ == "__main__":
    main()
