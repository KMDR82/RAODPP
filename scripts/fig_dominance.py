#!/usr/bin/env python3
"""
fig_dominance.py: scatter of the measured dominance pairs (no interpolation).

Reads the dominance CSV written by dominance_table.py (default: the per-condition
stage, output/percond_main/output/figdata/dominance_<dataset>.csv). One panel per cost
axis: accuracy advantage against cost saved (%, relative to the dearer configuration).
Writes fig/dominance_map.{pdf,png} and output/figdata/dominance_map_<dataset>.csv.

    .venv/bin/python scripts/fig_dominance.py
    .venv/bin/python scripts/fig_dominance.py --dataset uavdt
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("RAODPP_ROOT", Path(__file__).resolve().parent.parent))

# cost values as dominance_table.py writes them (not the iso_analysis keys)
AXES = [("latency", "Latency", "ms"),
        ("energy", "Energy", "J/frame"),
        ("marginal energy", "Energy above idle", "J/frame")]
FLOOR = 0.005          # pre-registered practical floor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--src", default=None,
                    help="dominance CSV; default is the per-condition stage output")
    ap.add_argument("--out", default="fig/dominance_map")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    src = Path(a.src) if a.src else (
        a.root / "output" / "percond_main" / "output" / "figdata"
        / ("dominance_%s.csv" % a.dataset))
    if not src.is_file():
        sys.exit("not found: %s\nRun dominance_table.py first, or pass --src." % src)
    d = pd.read_csv(src)
    print("read %s  (%d pairs)" % (src, len(d)))

    # cost saved as a share of the dearer configuration
    d["saving_pct"] = -d["d_cost"] / d["cost_worse"] * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), layout="constrained")

    for i, (key, nice, unit) in enumerate(AXES):
        ax = axes[i]
        sub = d[d["cost"] == key]
        if sub.empty:
            ax.text(0.5, 0.5, "no pairs", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8)
            continue

        # filled: dominant on every seed; hollow: on some seeds only
        full = sub[sub["every_seed"] == 1]
        part = sub[sub["every_seed"] != 1]

        ax.axvline(FLOOR, color="#B00020", lw=0.9, ls="--", zorder=1)
        ax.axhline(0, color="#999999", lw=0.6, zorder=1)

        ax.scatter(full["d_map"], full["saving_pct"], s=34, zorder=3,
                   color="#1F4E79", edgecolor="white", linewidth=0.6)
        if not part.empty:
            ax.scatter(part["d_map"], part["saving_pct"], s=34, zorder=3,
                       facecolor="none", edgecolor="#1F4E79", linewidth=1.0)

        # labels go right of their point; if another point is in the way, below it
        pts = list(sub.itertuples())
        xs = [r.d_map for r in pts]
        ys = [r.saving_pct for r in pts]
        xspan = (max(xs) - min(xs)) or 1.0
        yspan = (max(ys) - min(ys)) or 1.0
        for r in pts:
            blocked = any(
                0 < (o.d_map - r.d_map) < 0.45 * xspan
                and abs(o.saving_pct - r.saving_pct) < 0.15 * yspan
                for o in pts)
            if blocked:
                dx, dy, ha, va = 2, -9, "left", "top"
            else:
                dx, dy, ha, va = 6, 3, "left", "bottom"
            # keep labels right of the practical-floor line
            x_anchor = max(r.d_map, FLOOR) if ha == "left" else r.d_map
            if x_anchor != r.d_map:
                dx = 4
            ax.annotate("%s / %s" % (r.better_label, r.worse_label),
                        (x_anchor, r.saving_pct), textcoords="offset points",
                        xytext=(dx, dy), fontsize=6.0, color="#333333",
                        ha=ha, va=va)

        # room on the right for labels
        ax.set_xlim(min(xs) - 0.12 * xspan, max(xs) + 0.52 * xspan)

        ax.set_xlabel("Accuracy advantage (mAP50-95)", fontsize=8)
        if i == 0:
            ax.set_ylabel("Cost saved (%)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.margins(y=0.20)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

        # panel letter centred below the axis
        ax.text(0.5, -0.30, "(%s) %s" % ("abc"[i], nice), ha="center", va="top",
                transform=ax.transAxes, fontsize=8)

    out = a.root / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(str(out) + "." + ext, dpi=300, bbox_inches="tight")
    plt.close(fig)

    cols = ["cost", "better_label", "worse_label", "d_map", "d_cost", "saving_pct",
            "seeds_dominating", "n_seeds", "every_seed"]
    csv = a.root / "output" / "figdata" / ("dominance_map_%s.csv" % a.dataset)
    d[cols].to_csv(csv, index=False)

    print("wrote %s.pdf and .png" % out)
    print("wrote %s" % csv)
    print()
    print("pairs per axis: %s" % d.groupby("cost").size().to_dict())
    print("below the practical floor of %.3f: %s"
          % (FLOOR, ", ".join("%s/%s on %s (%.4f)"
                              % (r.better_label, r.worse_label, r.cost, r.d_map)
                              for r in d[d["d_map"] < FLOOR].itertuples()) or "none"))
    print("not dominant on every seed: %s"
          % (", ".join("%s/%s on %s (%d of %d)"
                       % (r.better_label, r.worse_label, r.cost,
                          r.seeds_dominating, r.n_seeds)
                       for r in d[d["every_seed"] != 1].itertuples()) or "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
