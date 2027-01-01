#!/usr/bin/env python3
"""
holm_table.py: Holm-correct the iso-cost comparisons and print the LaTeX table rows.

Reads output/figdata/iso_<dataset>_<cost>_comparison.csv (written by iso_analysis.py),
applies Holm over the pre-registered comparisons of each dataset and prints table rows
ready to paste. Comparisons outside the pre-registered set print as exploratory with no
corrected p-value. The pre-registered sets are fixed by the protocol; do not extend them.

    python scripts/holm_table.py
    python scripts/holm_table.py --dataset uavdt
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIGDATA = ROOT / "output" / "figdata"
COSTS = ["latency", "energy", "energy_marginal"]

# protocol v2.1 C4 for VisDrone; v2.3 for UAVDT (mixed capacity arm, no P2 arm)
PREREGISTERED = {
    "visdrone": [("latency", "resolution", "capacity"),
                 ("energy",  "resolution", "capacity"),
                 ("latency", "resolution", "p2head"),
                 ("energy",  "resolution", "p2head")],
    "uavdt":    [("latency", "resolution", "capacity_mixed"),
                 ("energy",  "resolution", "capacity_mixed")],
}
AXIS = {"latency": "Latency", "energy": "Energy", "energy_marginal": "Marginal"}
UNIT = {"latency": "ms", "energy": "J", "energy_marginal": "J"}
NAME = {"resolution": "resolution", "capacity": "capacity",
        "capacity_mixed": "mixed path", "p2head": "P2 head"}


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values, order preserved."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def load(dataset):
    frames = []
    for cost in COSTS:
        f = FIGDATA / f"iso_{dataset}_{cost}_comparison.csv"
        if not f.exists():
            print(f"  missing: {f.name}")
            continue
        frames.append(pd.read_csv(f))
    if not frames:
        raise SystemExit(
            "no comparison CSV found. Run iso_analysis.py first, then this script.")
    return pd.concat(frames, ignore_index=True)


def fmt_p(v):
    return "$<0.0001$" if v < 0.0001 else f"${v:.4f}$"


def row(r, p_col):
    lo, hi = r.overlap_lo, r.overlap_hi
    u = UNIT[r.cost]
    span = (f"${lo:.3f}$--${hi:.3f}$\\,{u}" if r.cost != "latency"
            else f"${lo:.3f}$--${hi:.3f}$\\,ms")
    d = (f"${r.cohen_d:+.2f}$" if hasattr(r, "cohen_d") and pd.notna(r.cohen_d)
         else "---")
    return (f"{AXIS[r.cost]} & {NAME.get(r.arm_a, r.arm_a)} $-$ "
            f"{NAME.get(r.arm_b, r.arm_b)} & {span} & ${r.diff_mean:+.4f}$ & "
            f"$[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]$ & {d} & {p_col} \\\\")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="both",
                    choices=["visdrone", "uavdt", "both"])
    a = ap.parse_args()
    datasets = ["visdrone", "uavdt"] if a.dataset == "both" else [a.dataset]

    for ds in datasets:
        print(f"\n{'='*72}\n{ds}\n{'='*72}")
        d = load(ds)
        d["key"] = list(zip(d.cost, d.arm_a, d.arm_b))

        pre = PREREGISTERED[ds]
        sel = d[d.key.isin(pre) & (d.comparable == 1)].copy()
        absent = [k for k in pre if k not in set(d[d.comparable == 1].key)]
        if absent:
            print("pre-registered but not comparable on this dataset "
                  "(no overlapping budget):")
            for k in absent:
                print(f"  {k[0]}: {NAME.get(k[1],k[1])} - {NAME.get(k[2],k[2])}")
            print()

        if len(sel):
            sel["p_holm"] = holm(sel.p_raw.values)
            print(f"pre-registered, Holm over M={len(sel)} "
                  f"(the protocol fixed M={len(pre)}; "
                  f"{len(pre)-len(sel)} could not be computed)")
            cols = ["cost", "arm_a", "arm_b", "diff_mean"]
            cols += [c for c in ("diff_sd", "cohen_d") if c in sel.columns]
            cols += ["p_raw", "p_holm"]
            print(sel[cols].to_string(index=False,
                                      float_format=lambda v: f"{v:.4f}"))
            print("\n% --- pre-registered rows")
            for r in sel.itertuples():
                print(row(r, fmt_p(r.p_holm)))

        ex = d[(~d.key.isin(pre)) & (d.comparable == 1)].copy()
        ex = ex.sort_values(["cost", "arm_a", "arm_b"])
        if len(ex):
            print("\n% --- exploratory, not pre-registered, no corrected p-value")
            for r in ex.itertuples():
                print(row(r, "---"))
            print(f"\n(raw p-values for the exploratory rows, for the caption only: "
                  + ", ".join(f"{NAME.get(r.arm_a,r.arm_a)}-{NAME.get(r.arm_b,r.arm_b)} "
                              f"{r.cost} p={r.p_raw:.4f}" for r in ex.itertuples()) + ")")

        bad = d[d.comparable == 0]
        if len(bad):
            print("\nnot comparable (no overlapping budget):")
            for r in bad.itertuples():
                print(f"  {r.cost:16s} {NAME.get(r.arm_a, r.arm_a)} - "
                      f"{NAME.get(r.arm_b, r.arm_b)}")


if __name__ == "__main__":
    main()
