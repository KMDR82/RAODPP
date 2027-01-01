#!/usr/bin/env python3
"""
dataloader_seed_check.py: check whether the seed reaches the training loop (UAVDT).

Compares per-seed final mAP50-95 of runs (workers 0, the reported runs),
runs_deterministic_uavdt (workers 8, deterministic) and runs_workers8_uavdt (workers 8).
A seed-to-seed SD of exactly zero flags runs where the seed had no effect. Reads only
args.yaml and results.csv (no GPU); writes output/figdata/dataloader_seed_check.csv.

    python scripts/dataloader_seed_check.py
"""
import argparse
import csv
import os
import re
import statistics
from pathlib import Path

VARIANTS = [
    ("runs", "the reported runs"),
    ("runs_deterministic_uavdt", "determinism flag on"),
    ("runs_workers8_uavdt", "eight loader workers"),
]
ORDER = ["S640", "S960", "R640", "R960", "R1280"]


def default_root():
    return Path(os.environ.get("RAODPP_ROOT", Path(__file__).resolve().parent.parent))


def read_setting(run_dir, key):
    """One scalar out of a run's args.yaml, without a YAML parser."""
    f = run_dir / "args.yaml"
    if not f.exists():
        return None
    pat = re.compile(rf"^{re.escape(key)}\s*:\s*(.+?)\s*$")
    for line in f.read_text(errors="replace").splitlines():
        m = pat.match(line)
        if m:
            return m.group(1).strip().strip("'\"")
    return None


def final_metric(run_dir):
    """mAP50-95 at the last recorded epoch, and the number of epochs."""
    f = run_dir / "results.csv"
    if not f.exists():
        return None, None
    with f.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None, None
    cols = [c for c in rows[-1] if "mAP50-95" in c]
    if not cols:
        return None, None
    try:
        return float(rows[-1][cols[0]]), len(rows)
    except (TypeError, ValueError):
        return None, len(rows)


def collect(root):
    out = []
    for variant, _ in VARIANTS:
        base = root / "model" / variant
        if not base.is_dir():
            print(f"  absent: {base}")
            continue
        for run in sorted(base.glob("*uavdt*")):
            if not run.is_dir():
                continue
            m = re.match(r"(.+?)_uavdt_s(\d+)$", run.name)
            if not m:
                continue
            cond, seed = m.group(1), m.group(2)
            value, epochs = final_metric(run)
            if value is None:
                continue
            out.append({
                "variant": variant,
                "condition": cond,
                "seed": int(seed),
                "workers": read_setting(run, "workers"),
                "deterministic": read_setting(run, "deterministic"),
                "epochs": epochs,
                "map50_95": value,
            })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=default_root())
    a = ap.parse_args()
    root = a.root
    if not root.is_dir():
        print(f"root is not a directory: {root}")
        return

    print(f"root: {root}\n")
    rows = collect(root)
    if not rows:
        print("no runs found")
        return

    out_dir = root / "output" / "figdata"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "dataloader_seed_check.csv"
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # per variant and condition
    groups = {}
    for r in rows:
        groups.setdefault((r["variant"], r["condition"]), []).append(r)

    print("--- per-seed values ---")
    for variant, label in VARIANTS:
        conds = sorted({c for v, c in groups if v == variant},
                       key=lambda c: ORDER.index(c) if c in ORDER else 99)
        if not conds:
            continue
        settings = groups[(variant, conds[0])][0]
        print(f"\n{variant}  ({label})"
              f"  workers={settings['workers']}"
              f"  deterministic={settings['deterministic']}")
        for cond in conds:
            g = sorted(groups[(variant, cond)], key=lambda r: r["seed"])
            vals = [r["map50_95"] for r in g]
            sd = statistics.stdev(vals) if len(vals) > 1 else float("nan")
            marker = "   <- zero" if len(vals) > 1 and sd == 0.0 else ""
            print(f"  {cond:7s} seeds={[r['seed'] for r in g]}"
                  f"  epochs={[r['epochs'] for r in g]}"
                  f"  mAP={['%.6f' % v for v in vals]}"
                  f"  sd={sd:.6f}{marker}")

    print("\n--- table rows, sample standard deviation over seeds ---")
    print("% Workers & deterministic & " + " & ".join(ORDER) + r" \\")
    for variant, _ in VARIANTS:
        conds = {c for v, c in groups if v == variant}
        if not conds:
            continue
        s = groups[(variant, next(iter(conds)))][0]
        cells = []
        for cond in ORDER:
            g = groups.get((variant, cond))
            if not g or len(g) < 2:
                cells.append("---")
                continue
            sd = statistics.stdev([r["map50_95"] for r in g])
            cells.append(f"${sd:.6f}$")
        print(f"${s['workers']}$ & {s['deterministic']} & " + " & ".join(cells) + r" \\")

    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    main()
