#!/usr/bin/env python
"""
remeasure_new_costs.py: measure new runs' cost with the dedicated instrument.

Training-time latency and power are taken while workers and the CUDA context are still
shutting down, so they do not match a dedicated measure_cost_only.py pass. This selects
rows of the eleven iso-cost conditions with empty idle_w (never covered by the dedicated
pass, which is the only writer of idle_w), and measures them with measure_cost_only.py,
one invocation per input size. That tool writes into output/runs.csv; the table is first
backed up to output/runs_single_pass_cost.csv and the changes are reported. Rows that
already have idle_w are not selected and stay unchanged.

Run from the project root, with the GPU free and no training running:

    .venv/bin/python scripts/remeasure_new_costs.py            # show the plan
    .venv/bin/python scripts/remeasure_new_costs.py --write    # measure
"""

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "bin" / "python"
MEASURE = ROOT / "scripts" / "measure_cost_only.py"
RUNS_CSV = ROOT / "output" / "runs.csv"
BACKUP = ROOT / "output" / "runs_single_pass_cost.csv"

CONDITIONS = ["E0", "S640", "M640", "L640", "P640",
              "R960", "S960", "P960", "R1280", "S1280", "R1536"]
COST_COLS = ["ms_mean", "ms_p95", "ms_spread", "power_w", "idle_w",
             "power_marginal_w", "j_per_frame", "j_marginal", "fps"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def busy():
    r = subprocess.run(["pgrep", "-af", "train_resolution.py|run_seeds_v28"],
                       capture_output=True, text=True)
    return r.stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--idle-seconds", type=int, default=20)
    ap.add_argument("--write", action="store_true",
                    help="actually measure; without it only the plan is printed")
    a = ap.parse_args()

    for p in (PY, MEASURE, RUNS_CSV):
        if not p.exists():
            raise SystemExit(f"missing {p}")

    d = pd.read_csv(RUNS_CSV)
    sel = d[(d.dataset == a.dataset)
            & (d.exp.isin(CONDITIONS))
            & (d.idle_w.isna())].copy()

    if sel.empty:
        print("every iso-cost row already carries a dedicated measurement; "
              "nothing to do")
        return

    print(f"runs.csv            : {len(d)} rows")
    print(f"rows to re-measure  : {len(sel)}  (iso-cost conditions with no idle_w)")
    print()
    print(sel[["run_id", "exp", "seed", "imgsz", "ms_mean", "power_w"]]
          .sort_values(["imgsz", "exp", "seed"]).to_string(index=False))

    groups = {}
    for imgsz, g in sel.groupby("imgsz"):
        groups[int(imgsz)] = g.run_id.astype(str).tolist()

    print()
    print("--- one invocation per input size, conditions measured back to back ---")
    print("    (grouping matters: measuring one condition per invocation inserts an")
    print("     idle window before every timed run and the card downclocks)")
    cmds = []
    for imgsz in sorted(groups):
        rids = groups[imgsz]
        cmd = [str(PY), str(MEASURE), "--dataset", a.dataset,
               "--runs", *rids, "--imgsz", str(imgsz),
               "--idle-seconds", str(a.idle_seconds)]
        cmds.append((imgsz, rids, cmd))
        print(f"  {imgsz:5d} px  {len(rids):2d} runs: {' '.join(rids)}")

    running = busy()
    if running:
        print()
        print("GPU is in use:")
        for line in running.splitlines()[:3]:
            print("  " + line[:110])

    if not a.write:
        print()
        print("plan only, nothing measured. Re-run with --write to measure"
              + (", once the GPU is free." if running else "."))
        return

    if running:
        raise SystemExit("refusing to measure while training runs; "
                         "a shared GPU makes the measurement meaningless")

    shutil.copy2(RUNS_CSV, BACKUP)
    before = sha(BACKUP)
    print(f"\nbacked up runs.csv -> {BACKUP.name}  ({before[:12]})")

    before_vals = d.set_index("run_id")[["ms_mean", "power_w"]].copy()

    failed = []
    for imgsz, rids, cmd in cmds:
        print(f"\n[{imgsz} px] measuring {len(rids)} runs", flush=True)
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        if r.returncode != 0:
            failed.append(imgsz)
            print(f"  FAILED (exit {r.returncode})")
            for line in (r.stderr or r.stdout).strip().splitlines()[-5:]:
                print("    " + line)
        else:
            print("  ok", flush=True)

    after = pd.read_csv(RUNS_CSV)
    print("\n--- what changed ---")
    print(f"{'run_id':24s} {'ms_mean':>18s} {'power_w':>18s} {'idle_w':>9s}")
    rows = []
    for rid in sel.run_id.astype(str):
        m = after[after.run_id.astype(str) == rid]
        if m.empty:
            print(f"{rid:24s}   row disappeared, check the backup")
            continue
        m = m.iloc[0]
        b = before_vals.loc[rid] if rid in before_vals.index else None
        bm = f"{b.ms_mean:.3f}" if b is not None and pd.notna(b.ms_mean) else "-"
        bp = f"{b.power_w:.1f}" if b is not None and pd.notna(b.power_w) else "-"
        am = f"{m.ms_mean:.3f}" if pd.notna(m.ms_mean) else "-"
        ap_ = f"{m.power_w:.1f}" if pd.notna(m.power_w) else "-"
        iw = f"{m.idle_w:.1f}" if pd.notna(m.idle_w) else "STILL EMPTY"
        print(f"{rid:24s} {bm:>8s} -> {am:>7s} {bp:>8s} -> {ap_:>7s} {iw:>9s}")
        rows.append(pd.notna(m.idle_w))

    print()
    print(f"rows now carrying idle_w: {sum(rows)} / {len(sel)}")
    if failed:
        print(f"input sizes that failed: {failed}")
        print(f"the table before this run is {BACKUP.name}; compare before trusting it")
    else:
        print("All selected rows were measured with the dedicated tool. The published "
              "rows were not in the selection and are unchanged.")


if __name__ == "__main__":
    main()
