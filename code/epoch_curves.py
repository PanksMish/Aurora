"""Per-epoch VAL curves from the step logs (train.py prints them but does not save them).

    python epoch_curves.py                      # every round4/step*/step*_log.txt -> <step dir>/epoch_curves.csv
    python epoch_curves.py LOG [LOG ...] --out FILE

Columns: method, seed, epoch, epochs, val_accuracy, status, attempt.
status = complete (the run printed its result line) or unfinished (crashed, stopped, or still running; method/seed
unknown for these, so they are left empty). attempt counts repeated runs of the same method+seed within one log,
because the logs are appended to across restarts; the row with the highest attempt of a complete run is the one in
results_seeds.csv.
"""
import argparse, csv, glob, os, re

EPOCH = re.compile(r"^\s+epoch (\d+)/(\d+) val ([\d.]+)\s*$")
RESULT = re.compile(r"^(\S+) (\d+) \{.*'val_accuracy'")


def parse(path):
    rows, pending, attempts = [], [], {}

    def flush(method="", seed=""):
        status = "complete" if method else "unfinished"
        a = ""
        if method:
            attempts[(method, seed)] = attempts.get((method, seed), 0) + 1
            a = attempts[(method, seed)]
        for ep, n, v in pending:
            rows.append({"method": method, "seed": seed, "epoch": ep, "epochs": n, "val_accuracy": v,
                         "status": status, "attempt": a})
        pending.clear()

    for line in open(path, encoding="utf-8", errors="replace"):
        m = EPOCH.match(line)
        if m:
            ep, n, v = int(m[1]), int(m[2]), float(m[3])
            if pending and ep <= pending[-1][0]:  # a new run started before the last one printed a result
                flush()
            pending.append((ep, n, v))
            continue
        m = RESULT.match(line)
        if m and pending:
            flush(m[1], int(m[2]))
    if pending:
        flush()
    return rows


def write(rows, out):
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, ["method", "seed", "epoch", "epochs", "val_accuracy", "status", "attempt"])
        w.writeheader()
        w.writerows(rows)
    done = {(r["method"], r["seed"]) for r in rows if r["status"] == "complete"}
    unf = sum(r["status"] == "unfinished" for r in rows)
    print(f"wrote {out}: {len(done)} complete runs, {len(rows)} epoch rows, {unf} unfinished-epoch rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.logs:
        write([r for p in a.logs for r in parse(p)], a.out or "epoch_curves.csv")
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        for p in sorted(glob.glob(os.path.join(here, "round4", "step*", "step*_log.txt"))):
            rows = parse(p)
            if rows:
                write(rows, os.path.join(os.path.dirname(p), "epoch_curves.csv"))
