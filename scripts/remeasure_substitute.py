#!/usr/bin/env python
"""
remeasure_substitute.py: rerun the iso-cost comparisons with costs rebuilt from the re-measurement.

Robustness check. Accuracies are untouched. Each condition's ms_mean, power_w and idle_w
are scaled by the ratio of re-measured to published value; iso_analysis.py then runs on the
published runs.csv and on the rescaled copy in output/remeasure_stage/ (kept with
--keep-stage), and the outputs are diffed per cost axis. Writes
output/figdata/iso_{published,remeasured}_<cost>.txt. The real runs.csv is not modified.

    .venv/bin/python scripts/remeasure_substitute.py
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
PRIMITIVES = ["ms_mean", "power_w", "idle_w"]
COSTS = ["latency", "energy", "energy_marginal"]


def build_ratios(repeat_csv, runs, dataset):
    """condition -> {primitive: measured_mean / published_value_of_that_run}."""
    rep = pd.read_csv(repeat_csv)
    missing = [c for c in ["exp", "run_id"] + PRIMITIVES if c not in rep.columns]
    if missing:
        raise SystemExit(f"{repeat_csv} lacks columns {missing}")

    ratios, notes = {}, []
    for exp, g in rep.groupby("exp"):
        rid = g.run_id.astype(str).iloc[0]
        if g.run_id.astype(str).nunique() != 1:
            notes.append(f"{exp}: re-measurement spans several run_ids, used {rid}")
        pub = runs[runs.run_id.astype(str) == rid]
        if pub.empty:
            notes.append(f"{exp}: run_id {rid} not in runs.csv, condition left unscaled")
            continue
        pub = pub.iloc[0]
        r = {}
        for p in PRIMITIVES:
            denom = float(pub[p])
            if not denom:
                notes.append(f"{exp}: published {p} is zero, left unscaled")
                r = None
                break
            r[p] = float(g[p].mean()) / denom
        if r:
            ratios[exp] = r
    return ratios, notes


def apply_ratios(runs, ratios, dataset):
    out = runs.copy()
    sel_ds = out.dataset == dataset if "dataset" in out.columns else pd.Series(True, index=out.index)
    touched = {}
    for exp, r in ratios.items():
        sel = sel_ds & (out.exp == exp)
        n = int(sel.sum())
        if not n:
            continue
        touched[exp] = n
        for p, factor in r.items():
            out.loc[sel, p] = out.loc[sel, p] * factor
    return out, touched


def make_stage(stage, runs_mod):
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "output" / "figdata").mkdir(parents=True)
    shutil.copytree(ROOT / "scripts", stage / "scripts",
                    ignore=shutil.ignore_patterns("*.Zone.Identifier", "__pycache__"))
    runs_mod.to_csv(stage / "output" / "runs.csv", index=False)
    return stage


def run_iso(root, cost, dataset, tag, out_dir):
    cmd = [str(PY), str(root / "scripts" / "iso_analysis.py"),
           "--cost", cost, "--dataset", dataset]
    r = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True)
    text = r.stdout
    if r.returncode != 0:
        text += "\n[stderr]\n" + r.stderr
    path = out_dir / f"iso_{tag}_{cost}.txt"
    path.write_text(text)
    return r.returncode, text, path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeat-csv", type=Path,
                    default=ROOT / "output" / "figdata" / "cost_repeatability_visdrone.csv")
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--keep-stage", action="store_true")
    a = ap.parse_args()

    runs_csv = ROOT / "output" / "runs.csv"
    for p in (PY, runs_csv, a.repeat_csv, ROOT / "scripts" / "iso_analysis.py"):
        if not p.exists():
            raise SystemExit(f"missing {p}")

    runs = pd.read_csv(runs_csv)
    ratios, notes = build_ratios(a.repeat_csv, runs, a.dataset)
    if not ratios:
        raise SystemExit("no condition could be scaled; check the re-measurement CSV")

    print(f"re-measurement : {a.repeat_csv.name}")
    print(f"conditions     : {len(ratios)}")
    for n in notes:
        print(f"  note: {n}")

    print("\n--- scale factors applied to every seed of each condition ---")
    print(f"{'cond':8s} {'ms_mean':>10s} {'power_w':>10s} {'idle_w':>10s}")
    for exp in sorted(ratios):
        r = ratios[exp]
        print(f"{exp:8s} {r['ms_mean']:10.4f} {r['power_w']:10.4f} {r['idle_w']:10.4f}")

    runs_mod, touched = apply_ratios(runs, ratios, a.dataset)
    print("\nrows rescaled per condition:",
          ", ".join(f"{k}={v}" for k, v in sorted(touched.items())))

    stage = ROOT / "output" / "remeasure_stage"
    make_stage(stage, runs_mod)
    out_dir = ROOT / "output" / "figdata"

    failures = []
    for cost in COSTS:
        rc_a, pub_text, pub_path = run_iso(ROOT, cost, a.dataset, "published", out_dir)
        rc_b, new_text, new_path = run_iso(stage, cost, a.dataset, "remeasured", out_dir)
        print("\n" + "=" * 78)
        print(f"COST AXIS: {cost}")
        print("=" * 78)
        if rc_a or rc_b:
            failures.append(cost)
            print(f"iso_analysis.py exited {rc_a} (published) / {rc_b} (re-measured);"
                  f" see {pub_path.name} and {new_path.name}")
            continue
        diff = list(difflib.unified_diff(
            pub_text.splitlines(), new_text.splitlines(),
            fromfile="published costs", tofile="re-measured costs", lineterm="", n=2))
        if not diff:
            print("identical output")
        else:
            for line in diff:
                print(line)

    print("\n" + "=" * 78)
    print(f"full outputs: {out_dir}/iso_published_*.txt and iso_remeasured_*.txt")
    if failures:
        print(f"axes that did not run: {failures}")
    if a.keep_stage:
        print(f"staging root kept at {stage}")
    else:
        shutil.rmtree(stage)
        print("staging root removed")
    print("Accuracies were not touched. The published cost values in runs.csv are "
          "unchanged.")


if __name__ == "__main__":
    main()
