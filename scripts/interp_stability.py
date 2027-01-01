#!/usr/bin/env python3
"""
interp_stability.py: sensitivity of the iso-cost difference to the interpolation.

Repeats the iso-cost comparison leaving out one interior condition at a time, and at grid
densities from 21 to 501 points. Reads output/runs.csv only (no GPU); writes
output/figdata/interp_stability_{dataset}_{cost}.csv and prints the table rows.

    python scripts/interp_stability.py
    python scripts/interp_stability.py --dataset uavdt --cost energy
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Each arm varies one factor from the 640-pixel nano baseline (E0 on VisDrone, R640 on
# UAVDT, same configuration). capacity_mixed varies two factors and is a confound.
ARMS = {
    "visdrone": {
        "resolution":     ["E0", "R960", "R1280", "R1536"],
        "capacity":       ["E0", "S640", "M640", "L640"],
        # P2 model points only (no nano baseline). P1280 is absent from runs.csv, so this
        # arm is a single interpolated segment.
        "p2head":         ["P640", "P960"],
        "capacity_mixed": ["S640", "S960", "S1280"],
    },
    "uavdt": {
        "resolution":     ["R640", "R960", "R1280"],
        "capacity":       ["R640", "S640"],
        "capacity_mixed": ["S640", "S960"],
    },
}
PAIRS = [("resolution", "capacity"), ("resolution", "p2head"),
         ("capacity", "p2head"), ("capacity_mixed", "capacity")]

COST_COLUMN_HINTS = {
    "latency": ["ms_mean", "latency_ms", "latency", "lat_ms"],
    "energy": ["j_per_frame", "energy_j", "energy_per_frame_j", "joules_per_frame"],
    "energy_marginal": ["j_marginal", "energy_marginal_j", "marginal_energy_j",
                        "energy_above_idle_j"],
}
ACC_HINTS = ["mAP50_95", "map50_95", "map5095", "map_50_95", "mAP50-95", "metrics/mAP50-95(B)",
             "map50-95", "map"]
COND_HINTS = ["exp", "condition", "cond", "config", "run", "name", "exp"]
SEED_HINTS = ["seed", "s"]
DS_HINTS = ["dataset", "data", "ds"]


def default_root():
    return Path(os.environ.get("RAODPP_ROOT", Path(__file__).resolve().parent.parent))


def pick(columns, hints, what):
    """First column matching a hint, comparing case and separators loosely."""
    def norm(s):
        return s.lower().replace("_", "").replace("-", "").replace("/", "").replace("(", "").replace(")", "")
    table = {norm(c): c for c in columns}
    for h in hints:
        if norm(h) in table:
            return table[norm(h)]
    for h in hints:
        for n, c in table.items():
            if norm(h) in n:
                return c
    raise SystemExit(
        f"could not find the {what} column among: {list(columns)}\n"
        f"tried: {hints}\n"
        f"Pass the right name with --{what}-col.")


def curve(points):
    """Piecewise-linear accuracy as a function of cost, from measured points."""
    pts = sorted(points, key=lambda t: t[0])
    xs = np.array([p[0] for p in pts], dtype=float)
    ys = np.array([p[1] for p in pts], dtype=float)
    if len(xs) < 2 or not np.all(np.diff(xs) > 0):
        # equal costs would make the curve ambiguous; average the ties
        order = {}
        for x, y in zip(xs, ys):
            order.setdefault(round(float(x), 9), []).append(y)
        xs = np.array(sorted(order), dtype=float)
        ys = np.array([np.mean(order[x]) for x in xs], dtype=float)
    return xs, ys


def gap(df, arm_a, arm_b, conds, acc, cost, seeds, n_grid, overlap="common"):
    """Mean vertical gap between two arms over the budget interval both cover.

    overlap="common" uses the interval shared by all seeds (as in the iso-cost tables);
    "per-seed" uses each seed's own interval. Returns the mean difference over seeds with
    the interval and endpoint differences, or None when the arms share no interval.
    """
    # one curve per seed per arm, over the seeds where both arms were run in full
    built = {}
    for seed in seeds:
        # paired over seeds: a seed counts only if every condition of both arms was run
        needed = set(conds[arm_a]) | set(conds[arm_b])
        have = set(df.loc[df["_seed"] == seed, "_cond"])
        if not needed <= have:
            continue
        legs = {}
        for arm in (arm_a, arm_b):
            pts = []
            for c in conds[arm]:
                row = df[(df["_cond"] == c) & (df["_seed"] == seed)]
                if len(row) == 0:
                    continue
                pts.append((float(row[cost].iloc[0]), float(row[acc].iloc[0])))
            if len(pts) < 2:
                return None
            legs[arm] = curve(pts)
        lo = max(legs[arm_a][0].min(), legs[arm_b][0].min())
        hi = min(legs[arm_a][0].max(), legs[arm_b][0].max())
        if hi > lo:
            built[seed] = (legs, lo, hi)
    if not built:
        return None

    if overlap == "common":
        lo_c = max(v[1] for v in built.values())
        hi_c = min(v[2] for v in built.values())
        if not (hi_c > lo_c):
            return None

    per_seed, lows, highs, ends = [], [], [], []
    for seed, (legs, lo, hi) in built.items():
        if overlap == "common":
            lo, hi = lo_c, hi_c
        grid = np.linspace(lo, hi, n_grid)
        d = np.interp(grid, *legs[arm_a]) - np.interp(grid, *legs[arm_b])
        per_seed.append(float(d.mean()))
        ends.append((float(d[0]), float(d[-1])))
        lows.append(lo)
        highs.append(hi)
    return {
        "diff": float(np.mean(per_seed)),
        "overlap_lo": float(np.mean(lows)),
        "overlap_hi": float(np.mean(highs)),
        "at_lo": float(np.mean([e[0] for e in ends])),
        "at_hi": float(np.mean([e[1] for e in ends])),
        "n_seeds": len(per_seed),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=default_root())
    ap.add_argument("--dataset", default="visdrone", choices=["visdrone", "uavdt"])
    ap.add_argument("--cost", default="latency",
                    choices=["latency", "energy", "energy_marginal"])
    ap.add_argument("--grid", type=int, default=101,
                    help="grid points for the reported comparison")
    ap.add_argument("--overlap", default="common", choices=["common", "per-seed"],
                    help="common: the interval every seed shares (as in the iso-cost "
                         "tables). per-seed: each seed over its own.")
    ap.add_argument("--acc-col"), ap.add_argument("--cost-col")
    ap.add_argument("--cond-col"), ap.add_argument("--seed-col")
    ap.add_argument("--dataset-col")
    a = ap.parse_args()

    runs = a.root / "output" / "runs.csv"
    if not runs.exists():
        sys.exit(f"not found: {runs}")
    df = pd.read_csv(runs)
    print(f"runs.csv: {len(df)} rows, {len(df.columns)} columns")

    acc = a.acc_col or pick(df.columns, ACC_HINTS, "acc")
    cost = a.cost_col or pick(df.columns, COST_COLUMN_HINTS[a.cost], "cost")
    cond = a.cond_col or pick(df.columns, COND_HINTS, "cond")
    seed = a.seed_col or pick(df.columns, SEED_HINTS, "seed")
    dsc = a.dataset_col or pick(df.columns, DS_HINTS, "dataset")
    print(f"  accuracy  : {acc}\n  cost      : {cost}\n  condition : {cond}\n"
          f"  seed      : {seed}\n  dataset   : {dsc}")

    df = df[df[dsc].astype(str).str.lower().str.contains(a.dataset)].copy()
    df["_cond"] = df[cond].astype(str).str.strip()
    df["_seed"] = df[seed]
    df = df.dropna(subset=[acc, cost])
    seeds = sorted(df["_seed"].dropna().unique())
    print(f"  {a.dataset}: {len(df)} rows, seeds {list(seeds)}")
    print(f"  overlap: {a.overlap}\n")

    conds = {k: v for k, v in ARMS[a.dataset].items()}
    present = set(df["_cond"])
    print(f"  conditions in runs.csv: {sorted(present)}")
    for arm, cs in conds.items():
        missing = [c for c in cs if c not in present]
        have = [c for c in cs if c in present]
        note = f"  {arm:16s} {len(have)} of {len(cs)} measured"
        if missing:
            note += f", missing {missing}"
        if len(have) == 2:
            note += "  (two points: one interpolated segment, no interior to drop)"
        print(note)
    print()

    rows = []
    for arm_a, arm_b in PAIRS:
        if arm_a not in conds or arm_b not in conds:
            continue
        base = gap(df, arm_a, arm_b, conds, acc, cost, seeds, a.grid, a.overlap)
        if base is None:
            continue
        print(f"=== {arm_a} - {arm_b} on {a.cost} ===")
        print(f"  all conditions        diff={base['diff']:+.4f}  "
              f"overlap {base['overlap_lo']:.3f}-{base['overlap_hi']:.3f}")
        rows.append({"comparison": f"{arm_a}-{arm_b}", "test": "all conditions",
                     "removed": "", "n_grid": a.grid, **base})

        # 1. leave one interior condition out
        for arm in (arm_a, arm_b):
            interior = conds[arm][1:-1] if len(conds[arm]) > 2 else []
            for c in interior:
                trimmed = dict(conds)
                trimmed[arm] = [x for x in conds[arm] if x != c]
                r = gap(df, arm_a, arm_b, trimmed, acc, cost, seeds, a.grid, a.overlap)
                if r is None:
                    print(f"  without {c:7s}       no overlap")
                    continue
                shift = r["diff"] - base["diff"]
                print(f"  without {c:7s}       diff={r['diff']:+.4f}  "
                      f"shift={shift:+.4f}  overlap "
                      f"{r['overlap_lo']:.3f}-{r['overlap_hi']:.3f}")
                rows.append({"comparison": f"{arm_a}-{arm_b}",
                             "test": "leave-one-out", "removed": c,
                             "n_grid": a.grid, **r})

        # 2. grid density
        for n in (21, 51, 101, 201, 501):
            r = gap(df, arm_a, arm_b, conds, acc, cost, seeds, n, a.overlap)
            if r is None:
                continue
            print(f"  grid {n:4d} points      diff={r['diff']:+.4f}  "
                  f"shift={r['diff'] - base['diff']:+.6f}")
            rows.append({"comparison": f"{arm_a}-{arm_b}", "test": "grid density",
                         "removed": "", "n_grid": n, **r})
        print()

    if not rows:
        sys.exit("nothing comparable; check the condition names printed above")

    out = a.root / "output" / "figdata"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"interp_stability_{a.dataset}_{a.cost}.csv"
    pd.DataFrame(rows).to_csv(f, index=False)

    print("--- table rows: leave-one-out, resolution minus capacity ---")
    for r in rows:
        if r["comparison"] == "resolution-capacity" and r["test"] in (
                "all conditions", "leave-one-out"):
            label = "all conditions" if not r["removed"] else f"without {r['removed']}"
            print(f"{label} & ${r['overlap_lo']:.3f}$--${r['overlap_hi']:.3f}$ & "
                  f"${r['diff']:+.4f}$ & ${r['diff'] / 0.005:+.1f}\\times$ \\\\")
    print(f"\nwrote {f}")


if __name__ == "__main__":
    main()
