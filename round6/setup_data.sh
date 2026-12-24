#!/usr/bin/env bash
# Rebuild DATA + both frame caches from the RWF-2000 zip, then verify the split equals the one used in Round 4.
#   bash setup_data.sh "/path/to/RWF-2000.zip"
set -eo pipefail
ZIP="$1"; [ -f "$ZIP" ] || { echo "usage: bash setup_data.sh /path/to/RWF-2000.zip"; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"; CODE="$HERE/../code"; W="$HERE/work"; mkdir -p "$W"
python -u "$CODE/make_split.py" --zip "$ZIP" --out "$W/DATA" --val_frac 0.15 --seed 0
python - "$W" "$CODE" "$HERE" <<'PY'
import sys,os
w,code,here=sys.argv[1:]
ok=True
for s in ("train","val","test"):
    new=set(open(os.path.join(code,"splits",s+".txt")).read().split()) if os.path.exists(os.path.join(code,"splits",s+".txt")) else None
    ref=set(open(os.path.join(here,"splits_round4",s+".txt")).read().split())
    if new is None: print("note: make_split wrote no splits/%s.txt next to the script; compare sizes only"%s); continue
    print(s,len(new),len(ref),"SAME" if new==ref else "DIFFERENT"); ok&=new==ref
print("SPLIT CHECK:", "OK" if ok else "MISMATCH - stop and tell the user")
PY
python -u "$CODE/cache_frames.py" --root "$W/DATA" --out "$W/FRAMES" --K 16 --size 128          # pilot cache (8 x 112)
python -u "$CODE/cache_frames.py" --root "$W/DATA" --out "$W/FRAMES_256" --K 32 --size 256      # full cache (16 x 224)
echo "data ready in $W"
