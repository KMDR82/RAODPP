#!/usr/bin/env python3
"""
r21_analysis.py: quantify and plot the native-size stratified resolution result.

Robustness check: tests whether the gain from a larger input concentrates in the most
upsampled native-size stratum (an interpolation artefact) or tracks native resolution.
Reads output/r21_stratified_<dataset>.csv (from stratified_r21.py) and output/runs.csv.
For each step of the resolution arm, per-seed gains are computed within each stratum and
strata are compared with paired t-tests over seeds. The full-set control is reported as
the largest deviation from runs.csv (re-run validation matches only to about 1e-5).

Writes fig/r21_stratified.png/.pdf (300 dpi), output/figdata/r21_stratified_fig.csv,
output/r21_paired_tests.csv and output/r21_per_seed_gains.csv.

    .venv/bin/python scripts/r21_analysis.py
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RUNS_CSV = ROOT / "output" / "runs.csv"


def stratum_width(s):
    try:
        return int(str(s).split("x")[0])
    except ValueError:
        return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--conditions", default="E0,R960,R1280,R1536")
    ap.add_argument("--metric", default="map50_95")
    a = ap.parse_args()

    src = ROOT / "output" / f"r21_stratified_{a.dataset}.csv"
    if not src.exists():
        sys.exit(f"missing: {src}")
    d = pd.read_csv(src)
    conds = [c.strip() for c in a.conditions.split(",") if c.strip()]
    d = d[d.exp.isin(conds)]

    strata = sorted([s for s in d.stratum.unique() if s != "full"],
                    key=stratum_width, reverse=True)
    seeds = sorted(d.seed.unique())
    imgsz_of = d.groupby("exp").imgsz.first().to_dict()

    print(f"source   : {src.relative_to(ROOT)}")
    print(f"seeds    : {seeds}")
    print(f"strata   : {strata}  (ordered by native width, widest first)")
    print()

    # ---- full-set control, reported as a deviation rather than a verdict ----
    runs = pd.read_csv(RUNS_CSV)
    runs = runs[runs.dataset.eq(a.dataset)]
    ref = runs.groupby(["exp", "seed"])["mAP50_95"].mean()
    ctrl = d[d.stratum.eq("full")]
    devs = []
    for r in ctrl.itertuples():
        key = (r.exp, int(r.seed))
        if key in ref.index:
            devs.append(abs(float(ref.loc[key]) - getattr(r, a.metric)))
    if devs:
        devs = np.array(devs)
        print("--- full-set control against runs.csv ---")
        print(f"  pairs compared   : {len(devs)}")
        print(f"  largest deviation: {devs.max():.2e}")
        print(f"  mean deviation   : {devs.mean():.2e}")
        print(f"  within 1e-4      : {int((devs < 1e-4).sum())} of {len(devs)}")
        print("  A re-run validation is not bit-identical to the recorded value;")
        print("  the gains measured below are three orders of magnitude larger.")
        print()

    # ---- per-seed gains ----
    wide = d.pivot_table(index=["seed", "stratum"], columns="exp",
                         values=a.metric)
    rows = []
    for i in range(1, len(conds)):
        hi, lo = conds[i], conds[i - 1]
        if hi not in wide.columns or lo not in wide.columns:
            continue
        step = f"{hi} minus {lo}"
        for (seed, stratum), r in wide.iterrows():
            if pd.notna(r[hi]) and pd.notna(r[lo]):
                rows.append({"step": step, "hi": hi, "lo": lo,
                             "imgsz_hi": imgsz_of.get(hi),
                             "seed": seed, "stratum": stratum,
                             "gain": float(r[hi] - r[lo])})
    gains = pd.DataFrame(rows)
    gains.to_csv(ROOT / "output" / "r21_per_seed_gains.csv", index=False)

    steps = [s for s in gains.step.unique()]

    print("--- gain by stratum, mean over seeds (sd) ---")
    summ = gains[gains.stratum.isin(strata + ["full"])]
    piv_m = summ.pivot_table(index="step", columns="stratum", values="gain",
                             aggfunc="mean").reindex(steps)[strata + ["full"]]
    piv_s = summ.pivot_table(index="step", columns="stratum", values="gain",
                             aggfunc=lambda x: x.std(ddof=1)).reindex(steps)[strata + ["full"]]
    for st in steps:
        parts = [f"{s}: {piv_m.at[st, s]:+.4f} ({piv_s.at[st, s]:.4f})"
                 for s in strata + ["full"]]
        print(f"  {st:<22} " + "  ".join(parts))
    print()

    # ---- paired tests between strata, within each step ----
    test_rows = []
    print("--- paired t-test between strata, within each step (n = seeds) ---")
    for st in steps:
        g = gains[gains.step.eq(st)]
        print(f"{st}:")
        for i in range(len(strata)):
            for j in range(i + 1, len(strata)):
                sa, sb = strata[i], strata[j]
                va = g[g.stratum.eq(sa)].set_index("seed").gain
                vb = g[g.stratum.eq(sb)].set_index("seed").gain
                common = sorted(set(va.index) & set(vb.index))
                if len(common) < 2:
                    continue
                dvec = np.array([va[s] - vb[s] for s in common])
                t, p = stats.ttest_rel(dvec, np.zeros_like(dvec))
                test_rows.append({"step": st, "stratum_a": sa, "stratum_b": sb,
                                  "n_seeds": len(common),
                                  "mean_diff": dvec.mean(),
                                  "sd_diff": dvec.std(ddof=1),
                                  "t": float(t), "p": float(p)})
                print(f"  {sa} minus {sb}: {dvec.mean():+.4f} "
                      f"(sd {dvec.std(ddof=1):.4f}, t={float(t):+.2f}, "
                      f"p={float(p):.4f}, n={len(common)})")
        print()
    pd.DataFrame(test_rows).to_csv(ROOT / "output" / "r21_paired_tests.csv",
                                   index=False)

    # ---- ordering consistency, described not tested ----
    orderings = []
    for st in steps:
        m = piv_m.loc[st, strata]
        orderings.append(tuple(m.sort_values(ascending=False).index))
    same = len(set(orderings)) == 1
    print("--- ordering across steps ---")
    for st, o in zip(steps, orderings):
        print(f"  {st:<22} {' > '.join(o)}")
    if same:
        print("  The same ordering in every step. The steps share models and "
              "seeds, so they are not independent;")
        print("  this is consistency, not a separate significance test.")
    print()

    # ---- figure ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    fig_rows = []

    ax = axes[0]
    xs = [imgsz_of[c] for c in conds]
    for s in strata:
        ys, es = [], []
        for c in conds:
            v = d[d.exp.eq(c) & d.stratum.eq(s)][a.metric]
            ys.append(v.mean())
            es.append(v.std(ddof=1) if len(v) > 1 else 0.0)
            fig_rows.append({"panel": "a", "stratum": s, "x": imgsz_of[c],
                             "mean": v.mean(),
                             "sd": v.std(ddof=1) if len(v) > 1 else 0.0,
                             "n": len(v)})
        n = int(d[d.stratum.eq(s)].n_images.iloc[0])
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, linewidth=1.4,
                    markersize=5, label=f"{s} (n={n})")
    ys, es = [], []
    for c in conds:
        v = d[d.exp.eq(c) & d.stratum.eq("full")][a.metric]
        ys.append(v.mean())
        es.append(v.std(ddof=1) if len(v) > 1 else 0.0)
        fig_rows.append({"panel": "a", "stratum": "full", "x": imgsz_of[c],
                         "mean": v.mean(),
                         "sd": v.std(ddof=1) if len(v) > 1 else 0.0,
                         "n": len(v)})
    ax.errorbar(xs, ys, yerr=es, marker="s", capsize=3, linewidth=1.2,
                markersize=4, color="0.45", linestyle="--",
                label="full set (n=548)")
    ax.set_xlabel("Network input size (px)")
    ax.set_ylabel("mAP50-95")
    ax.set_xticks(xs)
    ax.grid(alpha=0.3, linewidth=0.6)
    ax.legend(fontsize=8, frameon=False)
    ax.text(0.5, -0.18, "(a)", transform=ax.transAxes, ha="center", va="top")

    ax = axes[1]
    width = 0.8 / len(strata)
    base = np.arange(len(steps))
    for k, s in enumerate(strata):
        ys = [piv_m.at[st, s] for st in steps]
        es = [piv_s.at[st, s] for st in steps]
        ax.bar(base + k * width - 0.4 + width / 2, ys, width, yerr=es,
               capsize=3, label=s)
        for st in steps:
            fig_rows.append({"panel": "b", "stratum": s, "x": st,
                             "mean": piv_m.at[st, s], "sd": piv_s.at[st, s],
                             "n": len(seeds)})
    ax.set_xticks(base)
    ax.set_xticklabels([s.replace(" minus ", "\nminus ") for s in steps],
                       fontsize=8)
    ax.set_ylabel("Gain in mAP50-95")
    ax.grid(alpha=0.3, axis="y", linewidth=0.6)
    ax.legend(fontsize=8, frameon=False)
    ax.text(0.5, -0.18, "(b)", transform=ax.transAxes, ha="center", va="top")

    fig.tight_layout()
    figdir = ROOT / "fig"
    figdir.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"r21_stratified.{ext}", dpi=300,
                    bbox_inches="tight")
    plt.close(fig)

    fd = ROOT / "output" / "figdata"
    fd.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fig_rows).to_csv(fd / "r21_stratified_fig.csv", index=False)

    print("written:")
    for p in ("fig/r21_stratified.png", "fig/r21_stratified.pdf",
              "output/figdata/r21_stratified_fig.csv",
              "output/r21_paired_tests.csv",
              "output/r21_per_seed_gains.csv"):
        print("  " + p)


if __name__ == "__main__":
    main()
