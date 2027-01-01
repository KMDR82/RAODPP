#!/usr/bin/env python3
"""
fig_stage_breakdown.py: per-stage composition of per-frame time for each arm.

Reads output/figdata/stage_breakdown.csv (from stage_breakdown.py) and splits the
per-frame time into pre-processing, inference and post-processing, with the change
from E0 per stage. Totals come from the prediction path and sit slightly above the
batch-1 grid latency, so the figure shows composition, not level.
Writes fig/stage_breakdown.{pdf,png} and output/figdata/stage_breakdown_map_<dataset>.csv.

    .venv/bin/python scripts/fig_stage_breakdown.py
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("RAODPP_ROOT", Path(__file__).resolve().parent.parent))

# the paper's arms; S640 is listed under capacity
GROUPS = [("Baseline", ["E0"]),
          ("Resolution", ["R960", "R1280", "R1536"]),
          ("Capacity", ["S640", "M640", "L640"]),
          ("Mixed capacity", ["S960", "S1280"]),
          ("P2 head", ["P640", "P960"])]

STAGES = [("ms_pre", "Pre-processing", "#A8C4DE", "s"),
          ("ms_inference", "Inference", "#1F4E79", "o"),
          ("ms_post", "Post-processing", "#8C8C8C", "^")]

BASE = "E0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--out", default="fig/stage_breakdown")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import pandas as pd

    src = a.root / "output" / "figdata" / "stage_breakdown.csv"
    if not src.is_file():
        sys.exit("not found: %s\nRun stage_breakdown.py first." % src)
    d = pd.read_csv(src)
    d = d[d["dataset"] == a.dataset]
    print("read %s  (%d runs on %s)" % (src, len(d), a.dataset))

    keys = [k for k, _n, _c, _m in STAGES]
    g = d.groupby("exp")
    mean = g[keys + ["ms_total", "detections_per_frame"]].mean()
    sd = g["ms_total"].std()
    n = g.size()

    wanted = [c for _h, cs in GROUPS for c in cs]
    missing = [c for c in wanted if c not in mean.index]
    if missing:
        sys.exit("no rows for: %s" % ", ".join(missing))
    extra = [c for c in mean.index if c not in wanted]
    if extra:
        print("not drawn (not in the paper's arms): %s" % ", ".join(sorted(extra)))
    if BASE not in mean.index:
        sys.exit("no rows for the baseline %s" % BASE)

    # only a condition whose seed count differs from the rest carries it on its label
    usual = n[wanted].mode().iat[0]
    layout = []
    for header, conds in GROUPS:
        layout.append({"kind": "header", "label": header})
        for c in conds:
            label = c if n[c] == usual else "%s (n = %d)" % (c, n[c])
            layout.append({"kind": "cond", "exp": c, "label": label})
        layout.append({"kind": "gap", "label": ""})
    layout = layout[:-1]

    height = 0.23 * len(layout) + 1.6
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, height), sharey=True,
                                   layout="constrained")

    for j, row in enumerate(layout):
        if row["kind"] != "cond":
            continue
        c = row["exp"]
        left = 0.0
        for key, _nice, color, _mk in STAGES:
            ax0.barh(j, mean.loc[c, key], left=left, height=0.62, color=color,
                     edgecolor="white", linewidth=0.5, zorder=3)
            left += mean.loc[c, key]
        ax0.errorbar(mean.loc[c, "ms_total"], j, xerr=sd[c], fmt="none",
                     ecolor="#333333", elinewidth=0.9, capsize=2.0, zorder=4)

        if c == BASE:
            ax1.annotate("reference", (0, j), textcoords="offset points",
                         xytext=(6, 0), va="center", ha="left", fontsize=6.5,
                         color="#777777")
            continue

        # the total change first, as a grey rule, then how the stages make it up
        dtot = mean.loc[c, "ms_total"] - mean.loc[BASE, "ms_total"]
        ax1.plot([0, dtot], [j, j], color="#D0D0D0", lw=3.2,
                 solid_capstyle="butt", zorder=1)
        for key, _nice, color, mk in STAGES:
            ax1.plot([mean.loc[c, key] - mean.loc[BASE, key]], [j], marker=mk,
                     ms=4.6, color=color, mec="white", mew=0.6, zorder=4)

    ax1.axvline(0, color="#999999", lw=0.6, zorder=2)

    ax0.set_xlabel("Time per frame (ms)", fontsize=8)
    ax1.set_xlabel("Change from %s (ms)" % BASE, fontsize=8)
    for i, ax in enumerate((ax0, ax1)):
        ax.set_ylim(len(layout) - 0.5, -0.5)
        ax.tick_params(labelsize=7)
        ax.tick_params(axis="y", length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        # panel letter below the axis, centred
        ax.text(0.5, -0.085,
                "(%s) %s" % ("ab"[i],
                             "Composition" if i == 0 else "Change from the baseline"),
                ha="center", va="top", transform=ax.transAxes, fontsize=8)
    ax0.set_xlim(0, None)

    ax0.set_yticks(range(len(layout)))
    ax0.set_yticklabels([r["label"] for r in layout], fontsize=7)
    for t, row in zip(ax0.get_yticklabels(), layout):
        if row["kind"] == "header":
            t.set_fontweight("bold")
            t.set_fontsize(7.5)

    handles = [Line2D([], [], color=c, ls="none", marker=m, ms=6.5, mec="white",
                      mew=0.6, label=nice) for _k, nice, c, m in STAGES]
    fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False,
               fontsize=7.5, handlelength=2.0)

    out = a.root / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(str(out) + "." + ext, dpi=300, bbox_inches="tight")
    plt.close(fig)

    tab = mean.loc[wanted, keys + ["ms_total", "detections_per_frame"]].copy()
    tab["n_seeds"] = n[wanted]
    tab["sd_total"] = sd[wanted]
    for key, _nice, _c, _m in STAGES:
        tab["d_" + key] = tab[key] - mean.loc[BASE, key]
    tab["d_ms_total"] = tab["ms_total"] - mean.loc[BASE, "ms_total"]
    csv = a.root / "output" / "figdata" / ("stage_breakdown_map_%s.csv" % a.dataset)
    tab.to_csv(csv)

    print("wrote %s.pdf and .png" % out)
    print("wrote %s" % csv)
    print()
    print("%-7s %7s %7s %7s %7s  %s" % ("exp", "pre", "infer", "post", "total",
                                        "share of the change from %s" % BASE))
    for c in wanted:
        r = tab.loc[c]
        if c == BASE:
            print("%-7s %7.3f %7.3f %7.3f %7.3f  baseline"
                  % (c, r["ms_pre"], r["ms_inference"], r["ms_post"], r["ms_total"]))
            continue
        tot = r["d_ms_total"]
        share = "  ".join("%s %+.0f%%" % (nice.split("-")[0].lower(),
                                          100.0 * r["d_" + key] / tot)
                          for key, nice, _c, _m in STAGES) if abs(tot) > 1e-9 else "-"
        print("%-7s %7.3f %7.3f %7.3f %7.3f  %+.2f ms: %s"
              % (c, r["ms_pre"], r["ms_inference"], r["ms_post"], r["ms_total"],
                 tot, share))
    return 0


if __name__ == "__main__":
    sys.exit(main())
