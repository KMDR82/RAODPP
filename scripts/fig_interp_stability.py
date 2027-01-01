#!/usr/bin/env python3
"""
fig_interp_stability.py: sensitivity of the iso-cost differences to the interpolation.

Reads output/percond_main/output/figdata/interp_stability_<dataset>_<cost>.csv (grid
density swept from 21 to 501 points, and leave-one-condition-out) and draws the
published difference against both tests, one panel per cost axis. Writes
fig/interp_stability.{pdf,png} and output/figdata/interp_stability_map_<dataset>.csv.

    .venv/bin/python scripts/fig_interp_stability.py
    .venv/bin/python scripts/fig_interp_stability.py --dataset uavdt
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("RAODPP_ROOT", Path(__file__).resolve().parent.parent))

AXES = [("latency", "Latency"),
        ("energy", "Energy"),
        ("energy_marginal", "Energy above idle")]

# comparisons, in the order the paper reports them
COMPARISONS = [("resolution-capacity", "Resolution vs capacity"),
               ("resolution-p2head", "Resolution vs P2 head"),
               ("capacity-p2head", "Capacity vs P2 head"),
               ("capacity_mixed-capacity", "Mixed capacity vs capacity")]

FLOOR = 0.005          # pre-registered practical floor
DARK = "#1F4E79"
MUTED = "#8C8C8C"


def load(root, dataset, key):
    src = (root / "output" / "percond_main" / "output" / "figdata"
           / ("interp_stability_%s_%s.csv" % (dataset, key)))
    if not src.is_file():
        sys.exit("not found: %s\nRun the interpolation-stability analysis first." % src)
    import pandas as pd
    d = pd.read_csv(src)
    d["removed"] = d["removed"].fillna("")
    return src, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--out", default="fig/interp_stability")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    data = {}
    for key, _nice in AXES:
        src, d = load(a.root, a.dataset, key)
        print("read %s  (%d rows)" % (src, len(d)))
        data[key] = d

    base = data[AXES[0][0]]

    # row layout is taken from the first axis; all axes must drop the same conditions
    # so the shared y axis lines up
    layout = []
    for comp, nice in COMPARISONS:
        sub = base[base["comparison"] == comp]
        if sub.empty:
            continue
        removed = list(sub[sub["test"] == "leave-one-out"]["removed"])
        for key, _n in AXES:
            other = data[key]
            o = list(other[(other["comparison"] == comp)
                           & (other["test"] == "leave-one-out")]["removed"])
            if o != removed:
                sys.exit("%s drops %s on %s but %s on %s" % (comp, removed,
                                                             AXES[0][0], o, key))
        layout.append({"kind": "header", "label": nice})
        layout.append({"kind": "published", "comparison": comp,
                       "label": "all conditions"})
        for rem in removed:
            layout.append({"kind": "loo", "comparison": comp, "removed": rem,
                           "label": "without %s" % rem})
        layout.append({"kind": "gap", "label": ""})
    layout = layout[:-1]

    height = 0.23 * len(layout) + 1.25
    fig, axes = plt.subplots(1, 3, figsize=(7.2, height), sharey=True,
                             layout="constrained")

    lo = min(d["diff"].min() for d in data.values())
    hi = max(d["diff"].max() for d in data.values())
    pad = 0.08 * (hi - lo)

    summary = []
    for i, (key, nice) in enumerate(AXES):
        ax = axes[i]
        d = data[key]

        ax.axvspan(-FLOOR, FLOOR, color="#000000", alpha=0.07, zorder=0, lw=0)
        ax.axvline(0, color="#999999", lw=0.6, zorder=1)

        for j, row in enumerate(layout):
            if row["kind"] not in ("published", "loo"):
                continue
            comp = row["comparison"]
            if row["kind"] == "published":
                r = d[(d["comparison"] == comp)
                      & (d["test"] == "all conditions")].iloc[0]
                g = d[(d["comparison"] == comp) & (d["test"] == "grid density")]
                # grid-density span through the published value (may be narrower
                # than the marker)
                ax.plot([g["diff"].min(), g["diff"].max()], [j, j],
                        color=DARK, lw=2.6, solid_capstyle="butt", zorder=3)
                ax.plot([r["diff"]], [j], marker="D", ms=4.6, color=DARK,
                        mec="white", mew=0.6, zorder=4)

                # dotted reference line down the leave-one-out rows
                last = j
                for k in range(j + 1, len(layout)):
                    if layout[k]["kind"] != "loo":
                        break
                    last = k
                if last > j:
                    ax.plot([r["diff"], r["diff"]], [j, last], ls=":", lw=0.7,
                            color=DARK, alpha=0.7, zorder=2)

                loo = d[(d["comparison"] == comp) & (d["test"] == "leave-one-out")]
                summary.append({
                    "cost": key, "comparison": comp,
                    "published": r["diff"],
                    "grid_lo": g["diff"].min(), "grid_hi": g["diff"].max(),
                    "loo_lo": loo["diff"].min(), "loo_hi": loo["diff"].max(),
                    "n_grid_values": len(g), "n_dropped": len(loo),
                    "sign_stable": int((loo["diff"] * r["diff"] > 0).all()),
                    "within_floor": int((loo["diff"].abs() < FLOOR).any()),
                })
            else:
                r = d[(d["comparison"] == comp) & (d["test"] == "leave-one-out")
                      & (d["removed"] == row["removed"])].iloc[0]
                ax.plot([r["diff"]], [j], marker="o", ms=4.2, mfc="white",
                        mec=MUTED, mew=1.2, zorder=4)

        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(len(layout) - 0.5, -0.5)
        ax.set_xlabel("Difference in mAP50-95", fontsize=8)
        ax.tick_params(labelsize=7)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)

        # panel letter centred below the axis
        ax.text(0.5, -0.095, "(%s) %s" % ("abc"[i], nice), ha="center", va="top",
                transform=ax.transAxes, fontsize=8)

    axes[0].set_yticks(range(len(layout)))
    axes[0].set_yticklabels([r["label"] for r in layout], fontsize=7)
    for t, row in zip(axes[0].get_yticklabels(), layout):
        if row["kind"] == "header":
            t.set_fontweight("bold")
            t.set_fontsize(7.5)

    out = a.root / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(str(out) + "." + ext, dpi=300, bbox_inches="tight")
    plt.close(fig)

    s = pd.DataFrame(summary)
    s["grid_span"] = s["grid_hi"] - s["grid_lo"]
    s["loo_span"] = s["loo_hi"] - s["loo_lo"]
    csv = a.root / "output" / "figdata" / ("interp_stability_map_%s.csv" % a.dataset)
    csv.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(csv, index=False)

    print("wrote %s.pdf and .png" % out)
    print("wrote %s" % csv)
    print()
    print("widest grid-density span: %.6f (%s, %s)"
          % (s["grid_span"].max(),
             s.loc[s["grid_span"].idxmax(), "comparison"],
             s.loc[s["grid_span"].idxmax(), "cost"]))
    print("widest leave-one-out span: %.4f (%s, %s)"
          % (s["loo_span"].max(),
             s.loc[s["loo_span"].idxmax(), "comparison"],
             s.loc[s["loo_span"].idxmax(), "cost"]))
    flip = s[s["sign_stable"] != 1]
    print("sign flips under deletion: %s"
          % (", ".join("%s on %s" % (r.comparison, r.cost)
                       for r in flip.itertuples()) or "none"))
    near = s[s["within_floor"] == 1]
    print("falls inside the practical floor under deletion: %s"
          % (", ".join("%s on %s" % (r.comparison, r.cost)
                       for r in near.itertuples()) or "none"))
    print()
    for r in s.itertuples():
        print("%-24s %-16s published %+.4f  grid [%+.4f, %+.4f]  drop [%+.4f, %+.4f]"
              % (r.comparison, r.cost, r.published, r.grid_lo, r.grid_hi,
                 r.loo_lo, r.loo_hi))
    return 0


if __name__ == "__main__":
    sys.exit(main())
