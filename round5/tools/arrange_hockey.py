"""Hockey Fights (Kaggle copy, one flat folder data/): fi*.avi = fight, no*.avi = non-fight.
Copies them into SRC/fight and SRC/nonfight so make_split_other.py can read them. Nothing else is changed."""
import glob, os, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
n = {"fight": 0, "nonfight": 0}
for f in sorted(glob.glob(os.path.join(src, "*.avi"))):
    b = os.path.basename(f).lower()
    cls = "fight" if b.startswith("fi") else "nonfight" if b.startswith("no") else None
    assert cls, f"unexpected file name {b}"
    os.makedirs(os.path.join(dst, cls), exist_ok=True); shutil.copyfile(f, os.path.join(dst, cls, os.path.basename(f))); n[cls] += 1
print(n); assert n == {"fight": 500, "nonfight": 500}
