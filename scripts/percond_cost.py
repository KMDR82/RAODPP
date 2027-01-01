#!/usr/bin/env python3
"""
percond_cost.py: rebuild the cost axis from one measurement per condition.

Cost depends on the configuration, not the training seed. For every condition in the
full-grid re-measurement (output/figdata/cost_repeatability_visdrone.csv), the cost
columns of all its seeds are replaced by the four-round mean, every substituted row gets
one campaign-wide idle floor (mean of the distinct idle measurements), and derived columns
are recomputed. Accuracy columns are not touched. output/runs.csv and output/figdata/ are
not modified: iso_analysis.py runs in two staging roots (as published, and substituted),
and the outputs and their diff go to output/percond_cost/.

    .venv/bin/python scripts/percond_cost.py
    .venv/bin/python scripts/percond_cost.py --keep-stage
"""

import argparse
import difflib
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "bin" / "python"
RUNS_CSV = ROOT / "output" / "runs.csv"
REPEAT_CSV = ROOT / "output" / "figdata" / "cost_repeatability_visdrone.csv"
OUT_DIR = ROOT / "output" / "percond_cost"
AXES = ("latency", "energy", "energy_marginal")

COST_COLS = ["ms_mean", "ms_p95", "ms_spread", "power_w", "idle_w"]


def recompute_derived(df, mask):
    ms = df.loc[mask, "ms_mean"]
    pw = df.loc[mask, "power_w"]
    idle = df.loc[mask, "idle_w"]
    df.loc[mask, "fps"] = 1000.0 / ms
    df.loc[mask, "power_marginal_w"] = pw - idle
    df.loc[mask, "j_per_frame"] = pw * ms / 1000.0
    df.loc[mask, "j_marginal"] = (pw - idle) * ms / 1000.0
    return df


def make_stage(path, runs_table):
    if path.exists():
        shutil.rmtree(path)
    (path / "output" / "figdata").mkdir(parents=True)
    shutil.copytree(ROOT / "scripts", path / "scripts",
                    ignore=shutil.ignore_patterns("__pycache__"))
    runs_table.to_csv(path / "output" / "runs.csv", index=False)
    return path


def run_iso(root, cost, dataset):
    cmd = [str(PY), str(root / "scripts" / "iso_analysis.py"),
           "--cost", cost, "--dataset", dataset]
    r = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--keep-stage", action="store_true")
    a = ap.parse_args()

    for p in (PY, RUNS_CSV, REPEAT_CSV, ROOT / "scripts" / "iso_analysis.py"):
        if not Path(p).exists():
            sys.exit(f"missing: {p}")

    runs = pd.read_csv(RUNS_CSV)
    rep = pd.read_csv(REPEAT_CSV)

    need = {"round", "imgsz", "exp", "idle_w", "ms_mean", "power_w"}
    missing = need - set(rep.columns)
    if missing:
        sys.exit(f"{REPEAT_CSV.name} lacks columns {sorted(missing)}")

    agg = {c: (c, "mean") for c in COST_COLS if c in rep.columns and c != "idle_w"}
    agg["rounds"] = ("ms_mean", "size")
    per = rep.groupby("exp").agg(**agg)

    idle_samples = rep.drop_duplicates(subset=["round", "imgsz"])["idle_w"].dropna()
    floor = float(idle_samples.mean())

    print(f"re-measurement : {REPEAT_CSV.name}")
    print(f"rounds         : {sorted(rep['round'].dropna().unique().tolist())}")
    print(f"conditions     : {len(per)}")
    print(f"idle floor     : {floor:.3f} W "
          f"(mean of {len(idle_samples)} measurements, "
          f"{idle_samples.min():.2f} to {idle_samples.max():.2f})")
    print()

    is_ds = runs["dataset"].eq(a.dataset)
    covered = runs["exp"].isin(per.index)
    mask = is_ds & covered

    uncovered = sorted(set(runs.loc[is_ds, "exp"].dropna()) - set(per.index))
    if uncovered:
        print(f"NOT substituted, keeping published cost: {', '.join(uncovered)}")
        print()

    rows = []
    for exp, g in runs.loc[mask].groupby("exp"):
        rows.append({
            "exp": exp,
            "seeds": len(g),
            "ms_pub_lo": g.ms_mean.min(), "ms_pub_hi": g.ms_mean.max(),
            "ms_new": per.at[exp, "ms_mean"],
            "pw_pub_lo": g.power_w.min(), "pw_pub_hi": g.power_w.max(),
            "pw_new": per.at[exp, "power_w"],
            "idle_pub_lo": g.idle_w.min(), "idle_pub_hi": g.idle_w.max(),
        })
    tab = pd.DataFrame(rows).set_index("exp")
    tab["ms_spread_pct"] = 100 * (tab.ms_pub_hi / tab.ms_pub_lo - 1)
    print("--- what the substitution replaces ---")
    print(tab.round(3).to_string())
    print()

    runs_mod = runs.copy()
    for c in COST_COLS:
        if c == "idle_w":
            continue
        if c in per.columns:
            runs_mod.loc[mask, c] = runs_mod.loc[mask, "exp"].map(per[c])
    runs_mod.loc[mask, "idle_w"] = floor
    runs_mod = recompute_derived(runs_mod, mask)

    changed = int(mask.sum())
    print(f"rows rewritten : {changed} of {len(runs)}")
    acc_same = runs["mAP50_95"].equals(runs_mod["mAP50_95"])
    print(f"accuracy column untouched: {acc_same}")
    print()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stage_pub = make_stage(ROOT / "output" / "percond_stage_published", runs)
    stage_new = make_stage(ROOT / "output" / "percond_stage_percond", runs_mod)

    for cost in AXES:
        rc_a, text_a = run_iso(stage_pub, cost, a.dataset)
        rc_b, text_b = run_iso(stage_new, cost, a.dataset)
        (OUT_DIR / f"{cost}_published.txt").write_text(text_a)
        (OUT_DIR / f"{cost}_percond.txt").write_text(text_b)
        print("=" * 72)
        print(f"COST AXIS: {cost}   (exit {rc_a} published / {rc_b} per-condition)")
        print("=" * 72)
        if rc_a or rc_b:
            print(text_a[-2000:])
            print(text_b[-2000:])
            continue
        diff = list(difflib.unified_diff(
            text_a.splitlines(), text_b.splitlines(),
            fromfile="published", tofile="per-condition", lineterm="", n=1))
        if diff:
            print("\n".join(diff))
        else:
            print("no difference")
        print()

    print(f"full outputs written to {OUT_DIR.relative_to(ROOT)}/")
    if a.keep_stage:
        print(f"staging roots kept at {stage_pub.name} and {stage_new.name}")
    else:
        shutil.rmtree(stage_pub)
        shutil.rmtree(stage_new)


if __name__ == "__main__":
    main()
