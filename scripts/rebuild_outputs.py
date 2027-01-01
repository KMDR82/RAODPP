#!/usr/bin/env python3
"""
rebuild_outputs.py: regenerate the tables and figures on the five-seed data with one cost per condition.

For each condition in the December full-grid campaign, the cost columns of every
seed are replaced by that campaign's four-round mean and one campaign-wide idle
floor; derived columns are recomputed and accuracy is untouched. The result is
written to output/runs_percond.csv, and the generators (iso_analysis.py,
holm_table.py, per_seed_table.py, dominance_table.py, make_figures.py) run in a
staging root, output/percond_main/, whose output/runs.csv is that table.
output/runs.csv, fig/ and output/figdata/ are never written; compare the staged
outputs before copying them across. Also prints the grid table body as LaTeX.

Usage:
    .venv/bin/python scripts/rebuild_outputs.py
    .venv/bin/python scripts/rebuild_outputs.py --skip-figures
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "bin" / "python"
RUNS_CSV = ROOT / "output" / "runs.csv"
REPEAT_CSV = ROOT / "output" / "figdata" / "cost_repeatability_visdrone.csv"
DERIVED = ROOT / "output" / "runs_percond.csv"
STAGE = ROOT / "output" / "percond_main"
AXES = ("latency", "energy", "energy_marginal")
COST_COLS = ["ms_mean", "ms_p95", "ms_spread", "power_w"]

# Presentation metadata for the grid table: how each condition is written in
# the manuscript. Not data.
MODEL_AT_SIZE = {
    "E0": "n@640", "S640": "s@640", "M640": "m@640", "L640": "l@640",
    "R960": "n@960", "R1280": "n@1280", "R1536": "n@1536",
    "S960": "s@960", "S1280": "s@1280",
    "P640": "n-p2@640", "P960": "n-p2@960",
}


def build_derived(dataset):
    runs = pd.read_csv(RUNS_CSV)
    rep = pd.read_csv(REPEAT_CSV)

    agg = {c: (c, "mean") for c in COST_COLS if c in rep.columns}
    agg["rounds"] = ("ms_mean", "size")
    per = rep.groupby("exp").agg(**agg)

    idle = rep.drop_duplicates(subset=["round", "imgsz"])["idle_w"].dropna()
    floor = float(idle.mean())

    mask = runs.dataset.eq(dataset) & runs.exp.isin(per.index)
    mod = runs.copy()
    for c in COST_COLS:
        if c in per.columns:
            mod.loc[mask, c] = mod.loc[mask, "exp"].map(per[c])
    mod.loc[mask, "idle_w"] = floor
    ms = mod.loc[mask, "ms_mean"]
    pw = mod.loc[mask, "power_w"]
    mod.loc[mask, "fps"] = 1000.0 / ms
    mod.loc[mask, "power_marginal_w"] = pw - floor
    mod.loc[mask, "j_per_frame"] = pw * ms / 1000.0
    mod.loc[mask, "j_marginal"] = (pw - floor) * ms / 1000.0

    uncovered = sorted(set(runs.loc[runs.dataset.eq(dataset), "exp"].dropna())
                       - set(per.index))
    return runs, mod, per, floor, int(mask.sum()), uncovered


def make_stage(derived):
    if STAGE.exists():
        shutil.rmtree(STAGE)
    (STAGE / "output").mkdir(parents=True)
    (STAGE / "fig").mkdir()
    shutil.copytree(ROOT / "scripts", STAGE / "scripts",
                    ignore=shutil.ignore_patterns("__pycache__"))
    # the figure scripts read figdata files that do not come from runs.csv
    shutil.copytree(ROOT / "output" / "figdata", STAGE / "output" / "figdata")
    derived.to_csv(STAGE / "output" / "runs.csv", index=False)


def run(script, args, capture_to=None):
    cmd = [str(PY), str(STAGE / "scripts" / script)] + args
    r = subprocess.run(cmd, cwd=str(STAGE), capture_output=True, text=True)
    text = (r.stdout or "") + (r.stderr or "")
    if capture_to:
        (STAGE / capture_to).write_text(text)
    tag = "ok " if r.returncode == 0 else "FAIL"
    print(f"  [{tag}] {script} {' '.join(args)}")
    if r.returncode != 0:
        print("        " + "\n        ".join(text.strip().splitlines()[-8:]))
    return r.returncode, text


def grid_latex(mod, dataset, order_by="ms_mean"):
    d = mod[mod.dataset.eq(dataset) & mod.exp.isin(MODEL_AT_SIZE)]
    g = d.groupby("exp").agg(
        n=("mAP50_95", "size"),
        map50=("mAP50", "mean"), map=("mAP50_95", "mean"),
        ms=("ms_mean", "mean"), pw=("power_w", "mean"),
        jt=("j_per_frame", "mean"), jm=("j_marginal", "mean"),
        idle=("idle_w", "mean"),
    ).sort_values(order_by)
    lines = []
    for exp, r in g.iterrows():
        lines.append(
            f"{exp:<5} & {MODEL_AT_SIZE[exp]:<10} & ${r.map50:.4f}$ & "
            f"${r['map']:.4f}$ & ${r.ms:.2f}$ & ${r.pw:.1f}$ & "
            f"${r.jt:.3f}$ & ${r.jm:.3f}$ \\\\")
    return g, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--skip-figures", action="store_true")
    a = ap.parse_args()

    for p in (PY, RUNS_CSV, REPEAT_CSV):
        if not Path(p).exists():
            sys.exit(f"missing: {p}")

    runs, mod, per, floor, n_rows, uncovered = build_derived(a.dataset)
    DERIVED.parent.mkdir(parents=True, exist_ok=True)
    mod.to_csv(DERIVED, index=False)

    print(f"idle floor     : {floor:.3f} W")
    print(f"rows rewritten : {n_rows} of {len(runs)}")
    print(f"accuracy equal : {runs['mAP50_95'].equals(mod['mAP50_95'])}")
    print(f"derived table  : {DERIVED.relative_to(ROOT)}")
    if uncovered:
        print(f"keeping published cost (not in the December campaign): "
              f"{', '.join(uncovered)}")
    print()

    print("building staging root")
    make_stage(mod)
    print(f"  {STAGE.relative_to(ROOT)}")
    print()

    print("running generators")
    failed = []
    for cost in AXES:
        rc, _ = run("iso_analysis.py",
                    ["--cost", cost, "--dataset", a.dataset],
                    capture_to=f"iso_{cost}.txt")
        if rc:
            failed.append(f"iso_analysis {cost}")
    for script, args, cap in (
            ("holm_table.py", ["--dataset", a.dataset], "holm_table.tex"),
            ("per_seed_table.py", ["--dataset", a.dataset], "per_seed_table.txt"),
            ("dominance_table.py", ["--dataset", a.dataset], "dominance_table.txt"),
    ):
        if not (STAGE / "scripts" / script).exists():
            print(f"  [skip] {script} not found")
            continue
        rc, _ = run(script, args, capture_to=cap)
        if rc:
            failed.append(script)
    if not a.skip_figures:
        rc, _ = run("make_figures.py", [], capture_to="make_figures.txt")
        if rc:
            failed.append("make_figures.py")
    print()

    g, lines = grid_latex(mod, a.dataset)
    print("--- grid table, seeds per condition ---")
    print(g[["n", "map50", "map", "ms", "pw", "jt", "jm"]].round(4).to_string())
    print()
    ns = sorted(g.n.unique())
    print(f"seed counts present: {ns}"
          + ("  (the caption must say this)" if len(ns) > 1 else ""))
    print()
    print("--- tab:visdrone-grid body, regenerated ---")
    for ln in lines:
        print(ln)
    print()
    (STAGE / "grid_table_body.tex").write_text("\n".join(lines) + "\n")

    # what moved in the figure data
    print("--- figdata files that changed ---")
    changed = []
    for new in sorted((STAGE / "output" / "figdata").glob("*.csv")):
        old = ROOT / "output" / "figdata" / new.name
        if not old.exists():
            changed.append((new.name, "new"))
        elif old.read_bytes() != new.read_bytes():
            changed.append((new.name, "changed"))
    if changed:
        for name, how in changed:
            print(f"  {how:<8} {name}")
    else:
        print("  none")
    print()

    print(f"everything is under {STAGE.relative_to(ROOT)}/ "
          f"(output/figdata, fig, and the captured text).")
    print("fig/ and output/figdata/ in the project root are untouched.")
    if failed:
        print()
        print("FAILED: " + ", ".join(failed))


if __name__ == "__main__":
    main()
