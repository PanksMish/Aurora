"""Compare efficiency_16x224_run1.csv vs run2.csv (Round 5 speed session). Writes speed_run1_vs_run2.csv; prints a table."""
import csv, sys, os
d = sys.argv[1]
r = [{x["method"]: x for x in csv.DictReader(open(os.path.join(d, f"efficiency_16x224_run{i}.csv")))} for i in (1, 2)]
cols = ["cpu_latency_ms_bs1_fp32", "gpu_latency_ms_bs1_fp32", "gpu_latency_ms_bs1_bf16", "gpu_clips_per_s_bs32_bf16"]
out = []
for m in r[0]:
    for c in cols:
        a, b = r[0][m][c], r[1][m][c]
        try:
            a, b = float(a), float(b); out.append([m, c, f"{a:.1f}", f"{b:.1f}", f"{(b-a)/a*100:+.1f}"])
        except ValueError:
            out.append([m, c, a, b, "n/a"])
with open(os.path.join(d, "speed_run1_vs_run2.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["method", "metric", "run1", "run2", "change_%"]); w.writerows(out)
for row in out: print("{:<11} {:<27} {:>10} {:>10} {:>7}".format(*[x if len(x) < 26 else "OOM" for x in row]))
