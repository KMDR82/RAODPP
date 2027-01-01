#!/usr/bin/env python3
"""
cost_repeatability.py: repeatability of the latency and energy measurements.

Runs measure_cost_only.py for N rounds over the same configurations, one invocation per
input-size group (as in the published session), and reports the spread against the published
values. Writes output/figdata/cost_repeatability_{dataset}.csv. Needs an idle GPU.
output/runs.csv is backed up and restored (hash-checked); if interrupted, restore it with
cp output/runs.csv.repeatability_backup output/runs.csv

    python scripts/cost_repeatability.py --rounds 10 --dry-run
    python scripts/cost_repeatability.py --rounds 3 --conditions E0,L640
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

# Both ends of each arm, plus the resolution arm's top point (its own input-size group).
DEFAULT_CONDITIONS = ["E0", "S640", "M640", "L640", "R1536"]
SEED_PREFERENCE = [42, 123, 2024]
CAPTURE = ["ms_mean", "ms_p95", "ms_spread", "power_w", "idle_w",
           "power_marginal_w", "j_per_frame", "j_marginal", "fps"]


def p(*a):
    print(*a, flush=True)


def default_root():
    return Path(os.environ.get("RAODPP_ROOT", Path(__file__).resolve().parent.parent))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def choose_runs(base, dataset, conditions):
    """One run per condition: the first seed that has a row, by preference order."""
    chosen, missing = [], []
    for c in conditions:
        rows = base[(base.dataset.astype(str).str.lower() == dataset) & (base.exp == c)]
        if rows.empty:
            missing.append(c)
            continue
        pick = None
        for s in SEED_PREFERENCE:
            m = rows[rows.seed == s]
            if not m.empty:
                pick = m.iloc[0]
                break
        if pick is None:
            pick = rows.iloc[0]
        chosen.append((c, int(pick.seed), int(pick.imgsz), str(pick.run_id)))
    return chosen, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=default_root())
    ap.add_argument("--dataset", default="visdrone", choices=["visdrone", "uavdt"])
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS))
    ap.add_argument("--idle-seconds", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    root = a.root
    runs_csv = root / "output" / "runs.csv"
    script = root / "scripts" / "measure_cost_only.py"
    python = root / ".venv" / "bin" / "python"
    if not python.exists():
        python = Path(sys.executable)
    for f in (runs_csv, script):
        if not f.exists():
            sys.exit(f"not found: {f}")

    base = pd.read_csv(runs_csv)
    conds = [c.strip() for c in a.conditions.split(",") if c.strip()]
    chosen, missing = choose_runs(base, a.dataset, conds)
    if missing:
        p(f"not in runs.csv for {a.dataset}: {missing}")
    if not chosen:
        sys.exit("nothing to measure")

    # one invocation per input size, so each group is timed back to back on a warm device
    groups = {}
    for cond, seed, imgsz, rid in chosen:
        groups.setdefault(imgsz, []).append((cond, seed, rid))
    order = sorted(groups)

    published = {}
    for cond, seed, imgsz, rid in chosen:
        row = base[base.run_id.astype(str) == rid].iloc[0]
        published[rid] = {k: (float(row[k]) if k in base.columns and pd.notna(row[k])
                              else None) for k in CAPTURE}

    p(f"root       : {root}")
    p(f"dataset    : {a.dataset}")
    p(f"rounds     : {a.rounds}")
    p(f"groups     : " + "; ".join(
        f"{s}px -> {[c for c, _, _ in groups[s]]}" for s in order))
    p(f"runs.csv   : restored after the last round\n")

    if a.dry_run:
        for rnd in range(1, a.rounds + 1):
            for imgsz in order:
                rids = " ".join(r for _, _, r in groups[imgsz])
                p(f"  [round {rnd}] {python} {script} --dataset {a.dataset} "
                  f"--runs {rids} --imgsz {imgsz} --idle-seconds {a.idle_seconds}")
        p("\n(dry run, nothing was measured)")
        return

    backup = runs_csv.with_suffix(".csv.repeatability_backup")
    shutil.copy2(runs_csv, backup)
    before = sha(backup)
    p(f"backed up runs.csv -> {backup}\n")

    rows = []
    try:
        for rnd in range(1, a.rounds + 1):
            for imgsz in order:
                members = groups[imgsz]
                rids = [r for _, _, r in members]
                cmd = [str(python), str(script), "--dataset", a.dataset,
                       "--runs", *rids, "--imgsz", str(imgsz),
                       "--idle-seconds", str(a.idle_seconds)]
                r = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True)
                if r.returncode != 0:
                    p(f"  round {rnd} {imgsz}px: measurement failed")
                    for t in (r.stderr or r.stdout).strip().splitlines()[-4:]:
                        p(f"    {t}")
                    continue
                now = pd.read_csv(runs_csv)
                for pos, (cond, seed, rid) in enumerate(members, start=1):
                    m = now[now.run_id.astype(str) == rid]
                    if m.empty:
                        p(f"  round {rnd} {cond}: no row after measuring")
                        continue
                    rec = {"round": rnd, "imgsz": imgsz, "position_in_group": pos,
                           "exp": cond, "seed": seed, "run_id": rid}
                    for k in CAPTURE:
                        rec[k] = (float(m.iloc[0][k])
                                  if k in m.columns and pd.notna(m.iloc[0][k]) else None)
                    rows.append(rec)
                    p(f"  round {rnd:2d}  {imgsz:>4}px [{pos}/{len(members)}] "
                      f"{cond:6s} {rec['ms_mean']:.3f} ms  "
                      f"{rec['power_w']:6.1f} W  idle {rec['idle_w']:5.1f} W")
    finally:
        shutil.copy2(backup, runs_csv)
        if sha(runs_csv) == before:
            backup.unlink()
            p("\nruns.csv restored and verified; backup removed")
        else:
            p(f"\nrestore did not verify. The original is still at {backup}")

    if not rows:
        sys.exit("no measurement succeeded")

    d = pd.DataFrame(rows)
    out = root / "output" / "figdata"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"cost_repeatability_{a.dataset}.csv"
    d.to_csv(f, index=False)

    p("\n--- idle power per round, by group ---")
    for imgsz in order:
        g = d[(d.imgsz == imgsz) & (d.position_in_group == 1)].sort_values("round")
        vals = g.idle_w.dropna()
        if vals.empty:
            continue
        p(f"  {imgsz}px  " + "  ".join(f"{v:.1f}" for v in vals))
        p(f"  {'':>{len(str(imgsz))}}    mean {vals.mean():.2f}  sd {vals.std(ddof=1):.2f}"
          f"  range {vals.min():.1f}-{vals.max():.1f}")

    p("\n--- spread across rounds, and where the published value sits ---")
    for cond, seed, imgsz, rid in chosen:
        g = d[d.run_id == rid]
        if g.empty:
            continue
        p(f"\n{cond}  seed {seed}  ({len(g)} rounds)")
        for k in ("ms_mean", "power_w", "j_per_frame", "idle_w", "j_marginal"):
            v = g[k].dropna()
            if v.empty:
                continue
            sd = v.std(ddof=1)
            line = (f"  {k:14s} mean {v.mean():9.4f}  sd {sd:7.4f}  "
                    f"cv {100 * sd / max(abs(v.mean()), 1e-12):5.2f}%  "
                    f"[{v.min():.4f}, {v.max():.4f}]")
            pub = published.get(rid, {}).get(k)
            if pub is not None:
                inside = v.min() <= pub <= v.max()
                line += f"  | published {pub:.4f} {'inside' if inside else 'OUTSIDE'}"
            p(line)

    p(f"\nwrote {f}")
    p("This measures whether the instrument repeats. The published values are unchanged.")


if __name__ == "__main__":
    main()
