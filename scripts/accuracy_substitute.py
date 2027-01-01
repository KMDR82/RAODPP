#!/usr/bin/env python
"""
accuracy_substitute.py: rerun the iso-cost analysis with substituted accuracies.

Keeps the cost columns and replaces mAP50_95 (and mAP50) with a revalidate.py output.
Both legs run from one snapshot of output/runs.csv in staging trees, restricted by default
to the runs the substitution covers. Writes output/figdata/iso_acc{base,sub}_<label>_<cost>.txt
and prints their diff. Reads runs.csv only, so it is safe to run while training.

    .venv/bin/python scripts/accuracy_substitute.py \
        --metric-csv output/figdata/revalidate_visdrone_best_maxdet1000.csv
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
FIGDATA = ROOT / "output" / "figdata"
COSTS = ["latency", "energy", "energy_marginal"]

KEY = ["dataset", "exp", "seed"]
# source column -> runs.csv column
METRIC_MAP = {"map50_95": "mAP50_95", "map50": "mAP50"}


def label_from(path):
    name = path.stem
    for prefix in ("revalidate_visdrone_", "revalidate_uavdt_", "revalidate_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    return name or "substituted"


def load_source(path, dataset):
    src = pd.read_csv(path)
    missing = [c for c in KEY if c not in src.columns]
    if missing:
        raise SystemExit(f"{path.name} lacks key columns {missing}")
    if "map50_95" not in src.columns:
        raise SystemExit(f"{path.name} has no map50_95 column")
    src = src[src.dataset == dataset].copy()
    if src.empty:
        raise SystemExit(f"{path.name} holds no rows for dataset {dataset}")
    dups = src.duplicated(subset=KEY).sum()
    if dups:
        raise SystemExit(f"{path.name} has {dups} duplicate dataset/exp/seed rows")
    return src


def check_alignment(snap, src):
    """The source's reported_map50_95 should equal the snapshot's mAP50_95."""
    if "reported_map50_95" not in src.columns:
        return None
    m = snap.merge(src[KEY + ["reported_map50_95"]], on=KEY, how="inner")
    if m.empty:
        return None
    d = (m.mAP50_95 - m.reported_map50_95).abs()
    return len(m), float(d.max()), m.loc[d.idxmax(), ["exp", "seed"]].tolist()


def apply_metric(snap, src):
    out = snap.copy()
    cols = [c for c in METRIC_MAP if c in src.columns]
    idx = out.set_index(KEY).index
    sidx = src.set_index(KEY)
    touched = 0
    for c in cols:
        target = METRIC_MAP[c]
        if target not in out.columns:
            continue
        vals = sidx[c].reindex(idx)
        mask = vals.notna().to_numpy()
        out.loc[mask, target] = vals.to_numpy()[mask]
        if target == "mAP50_95":
            touched = int(mask.sum())
    return out, cols, touched


def make_stage(stage, runs_df):
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "output" / "figdata").mkdir(parents=True)
    shutil.copytree(ROOT / "scripts", stage / "scripts",
                    ignore=shutil.ignore_patterns("*.Zone.Identifier", "__pycache__"))
    runs_df.to_csv(stage / "output" / "runs.csv", index=False)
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
    ap.add_argument("--metric-csv", type=Path, required=True,
                    help="a revalidate.py output carrying map50_95")
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--label", default="",
                    help="name for the substituted leg (default: from the file name)")
    ap.add_argument("--no-restrict", action="store_true",
                    help="keep runs the substitution does not cover (not advised)")
    ap.add_argument("--keep-stage", action="store_true")
    a = ap.parse_args()

    for p in (PY, RUNS_CSV, a.metric_csv, ROOT / "scripts" / "iso_analysis.py"):
        if not p.exists():
            raise SystemExit(f"missing {p}")

    label = a.label or label_from(a.metric_csv)

    # one snapshot, both legs
    snap = pd.read_csv(RUNS_CSV)
    print(f"runs.csv snapshot : {len(snap)} rows")
    print(f"substitution      : {a.metric_csv.name}  (leg name: {label})")

    src = load_source(a.metric_csv, a.dataset)
    print(f"source rows        : {len(src)} for dataset {a.dataset}")

    al = check_alignment(snap, src)
    if al:
        n, worst, where = al
        print(f"alignment check    : {n} rows matched, largest |snapshot - reported| "
              f"= {worst:.6f} (worst at {where[0]} seed {where[1]})")
        if worst > 1e-6:
            print("  note: the source's reported values do not match the snapshot "
                  "exactly (runs retrained since); those rows are dropped unless "
                  "--no-restrict.")

    base = snap
    if not a.no_restrict:
        cand = snap.merge(src[KEY + (["reported_map50_95"]
                                     if "reported_map50_95" in src.columns else [])],
                          on=KEY, how="inner")
        stale = pd.DataFrame(columns=KEY)
        if "reported_map50_95" in cand.columns:
            bad = (cand.mAP50_95 - cand.reported_map50_95).abs() > 1e-6
            stale = cand.loc[bad, KEY]
            cand = cand.loc[~bad]
        keyset = set(map(tuple, cand[KEY].itertuples(index=False)))
        mask = [tuple(t) in keyset for t in snap[KEY].itertuples(index=False)]
        base = snap[mask].copy()
        dropped = len(snap) - len(base)
        print(f"restricted to the substitution's runs: {len(base)} kept, "
              f"{dropped} dropped")
        if len(stale):
            print("  dropped as retrained since the source was produced "
                  "(its reported value no longer matches runs.csv): " +
                  ", ".join(f"{r.exp}/s{r.seed}" for r in stale.itertuples()))
        if dropped:
            gone = snap[[not m for m in mask]]
            g = gone[gone.dataset == a.dataset]
            if len(g):
                print("  dropped on this dataset: " +
                      ", ".join(f"{r.exp}/s{r.seed}" for r in g.itertuples()))

    sub, cols, touched = apply_metric(base, src)
    print(f"columns replaced   : {', '.join(METRIC_MAP[c] for c in cols)}")
    print(f"rows with a new mAP50_95: {touched} of {len(base)}")
    if touched == 0:
        raise SystemExit("nothing was substituted; check the key columns")

    stage_base = ROOT / "output" / "accsub_stage_base"
    stage_sub = ROOT / "output" / "accsub_stage_sub"
    make_stage(stage_base, base)
    make_stage(stage_sub, sub)

    failures = []
    for cost in COSTS:
        rc_a, text_a, path_a = run_iso(stage_base, cost, a.dataset,
                                       f"accbase_{label}", FIGDATA)
        rc_b, text_b, path_b = run_iso(stage_sub, cost, a.dataset,
                                       f"accsub_{label}", FIGDATA)
        print("\n" + "=" * 78)
        print(f"COST AXIS: {cost}   (accuracies: published vs {label})")
        print("=" * 78)
        if rc_a or rc_b:
            failures.append(cost)
            print(f"iso_analysis.py exited {rc_a} (published) / {rc_b} ({label}); "
                  f"see {path_a.name} and {path_b.name}")
            continue
        diff = list(difflib.unified_diff(
            text_a.splitlines(), text_b.splitlines(),
            fromfile="published accuracies", tofile=f"{label} accuracies",
            lineterm="", n=2))
        if not diff:
            print("identical output")
        else:
            for line in diff:
                print(line)

    print("\n" + "=" * 78)
    print(f"full outputs: {FIGDATA}/iso_accbase_{label}_*.txt and "
          f"iso_accsub_{label}_*.txt")
    if failures:
        print(f"axes that did not run: {failures}")
    if a.keep_stage:
        print(f"staging roots kept at {stage_base} and {stage_sub}")
    else:
        shutil.rmtree(stage_base)
        shutil.rmtree(stage_sub)
        print("staging roots removed")
    print("Cost columns were not touched, and runs.csv was only read. The published "
          "accuracies stay as they are; this is a robustness check.")


if __name__ == "__main__":
    main()
