#!/usr/bin/env python3
"""
fig_cost_reliability.py: cost-measurement reliability figure.

Compares the per-seed cost measurements (by provenance: original session, or taken at
the end of a training run) with the dedicated four-round measurement campaign, as the
deviation from each configuration's campaign mean: (a) latency, (b) board power,
(c) idle power recorded per condition vs in the campaign.

Inputs: output/runs_single_pass_cost.csv (per-seed cost, single pass) and
output/figdata/cost_repeatability_visdrone.csv (4 rounds x 11 conditions).
Writes fig/cost_reliability.{png,pdf} at 300 dpi and
output/figdata/cost_reliability_fig.csv. Reads only; no GPU.

    .venv/bin/python scripts/fig_cost_reliability.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BEFORE = ROOT / "output" / "runs_single_pass_cost.csv"
CAMPAIGN = ROOT / "output" / "figdata" / "cost_repeatability_visdrone.csv"
OUTFIG = ROOT / "fig" / "cost_reliability"
OUTDATA = ROOT / "output" / "figdata" / "cost_reliability_fig.csv"

DEC_CUTOFF = "2026-12-01"           # runs from here on: cost measured as the
                                    # run finished
C_CAMPAIGN = "#1F3A93"              # focal: the dedicated four-round campaign
C_ORIG = "#8C8C8C"                  # original per-seed measurements
C_TRAIN = "#C0392B"                 # measured at the end of a training run
META = "#6B6B6B"


def main():
    for p in (BEFORE, CAMPAIGN):
        if not p.exists():
            sys.exit(f"missing: {p}")

    rep = pd.read_csv(CAMPAIGN)
    before = pd.read_csv(BEFORE)
    before = before[before.dataset.eq("visdrone")]
    if "timestamp" not in before.columns:
        sys.exit("runs_single_pass_cost.csv has no timestamp column")

    conds = list(rep.groupby("exp").ms_mean.mean().sort_values().index)
    camp = {c: rep[rep.exp.eq(c)] for c in conds}

    rows = []
    for c in conds:
        ref_ms = camp[c].ms_mean.mean()
        ref_pw = camp[c].power_w.mean()
        for r in camp[c].itertuples():
            rows.append(dict(panel="a", exp=c, source="campaign", seed="",
                             value=r.ms_mean, pct=100 * (r.ms_mean / ref_ms - 1)))
            rows.append(dict(panel="b", exp=c, source="campaign", seed="",
                             value=r.power_w, pct=100 * (r.power_w / ref_pw - 1)))
        g = before[before.exp.eq(c)]
        for r in g.itertuples():
            src = ("training-time" if str(r.timestamp) >= DEC_CUTOFF
                   else "original")
            if pd.notna(r.ms_mean):
                rows.append(dict(panel="a", exp=c, source=src, seed=int(r.seed),
                                 value=r.ms_mean,
                                 pct=100 * (r.ms_mean / ref_ms - 1)))
            if pd.notna(r.power_w):
                rows.append(dict(panel="b", exp=c, source=src, seed=int(r.seed),
                                 value=r.power_w,
                                 pct=100 * (r.power_w / ref_pw - 1)))

    idle_pub = (before[before.idle_w.notna()]
                .groupby("exp").idle_w.first())
    idle_pub = idle_pub[idle_pub.index.isin(conds)]
    idle_camp = rep.drop_duplicates(subset=["round", "imgsz"]).idle_w.dropna()
    for e, v in idle_pub.items():
        rows.append(dict(panel="c", exp=e, source="per-condition", seed="",
                         value=v, pct=np.nan))
    for v in idle_camp:
        rows.append(dict(panel="c", exp="", source="campaign", seed="",
                         value=v, pct=np.nan))

    d = pd.DataFrame(rows)
    OUTDATA.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUTDATA, index=False)

    print(f"conditions        : {len(conds)}")
    print(f"campaign rounds   : {sorted(rep['round'].unique().tolist())}")
    for s in ("original", "training-time"):
        n = len(d[(d.panel == 'a') & (d.source == s)])
        print(f"per-seed, {s:<14}: {n} latency points")
    print(f"idle, per-condition: n={len(idle_pub)}, "
          f"{idle_pub.min():.1f} to {idle_pub.max():.1f} W")
    print(f"idle, campaign     : n={len(idle_camp)}, "
          f"{idle_camp.min():.1f} to {idle_camp.max():.1f} W")
    for panel, name in (("a", "latency"), ("b", "power")):
        sub = d[d.panel == panel]
        for s in ("original", "training-time", "campaign"):
            v = sub[sub.source == s].pct.abs()
            if len(v):
                print(f"  {name:<8} {s:<14} max |deviation| {v.max():5.1f}%  "
                      f"median {v.median():4.1f}%")

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 3.0), layout="constrained",
        gridspec_kw=dict(width_ratios=[1, 1, 0.50]))

    style = {
        "original":      dict(marker="o", mfc="none", mec=C_ORIG, ms=4.0,
                              mew=0.9, label="per seed, original session"),
        "training-time": dict(marker="x", mec=C_TRAIN, ms=4.6, mew=1.3,
                              label="per seed, end of training run"),
        "campaign":      dict(marker="o", mfc=C_CAMPAIGN, mec=C_CAMPAIGN,
                              ms=3.2, mew=0, label="four-round campaign"),
    }
    offs = {"original": -0.20, "training-time": -0.20, "campaign": 0.20}

    for ax, panel, ylab in ((axes[0], "a", "Latency deviation (%)"),
                            (axes[1], "b", "Board power deviation (%)")):
        ax.axhline(0, color=META, lw=0.7, zorder=1)
        sub = d[d.panel == panel]
        for i, c in enumerate(conds):
            for src, st in style.items():
                v = sub[(sub.exp == c) & (sub.source == src)].pct.values
                if not len(v):
                    continue
                xs = i + offs[src] + np.linspace(-0.07, 0.07, len(v))
                ax.plot(xs, v, linestyle="none", zorder=3, **st)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds, rotation=60, ha="right")
        ax.set_ylabel(ylab)
        ax.margins(x=0.04)
        ax.grid(axis="y", alpha=0.25, lw=0.6, zorder=0)

    ax = axes[2]
    strips = [("per\ncondition", idle_pub.values, C_ORIG, "none"),
              ("campaign", idle_camp.values, C_CAMPAIGN, C_CAMPAIGN)]
    for i, (name, vals, col, fc) in enumerate(strips):
        xs = i + np.linspace(-0.13, 0.13, len(vals))
        ax.plot(xs, vals, linestyle="none", marker="o", ms=4.0, mew=0.9,
                mec=col, mfc=fc, zorder=3)
        ax.plot([i - 0.24, i + 0.24], [np.median(vals)] * 2, color=col,
                lw=1.6, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([s[0] for s in strips])
    ax.set_ylabel("Idle board power (W)")
    ax.set_xlim(-0.6, 1.6)
    ax.margins(y=0.10)
    ax.grid(axis="y", alpha=0.25, lw=0.6, zorder=0)

    for ax, letter in zip(axes, "abc"):
        ax.set_xlabel(f"({letter})")

    handles = [plt.Line2D([], [], linestyle="none", **st) for st in style.values()]
    fig.legend(handles=handles, loc="outside lower center", ncols=3,
               frameon=False)

    OUTFIG.parent.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUTFIG}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print()
    print(f"written: fig/{OUTFIG.name}.png, fig/{OUTFIG.name}.pdf, "
          f"{OUTDATA.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
