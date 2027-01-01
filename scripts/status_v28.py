#!/usr/bin/env python
"""
status_v28.py: one-screen status of the five-seed training campaign.

Reads only (logs, run directories, runs.csv, nvidia-smi); safe to run while training.
Reports whether the driver is alive, the current run and its epoch count from
results.csv (more reliable than the driver's estimates), a projected latest finish time
(early stopping may end it sooner), and the GPU state.

    .venv/bin/python scripts/status_v28.py
"""

import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "output" / "logs"
RUNS_DIR = ROOT / "model" / "runs"
RUNS_CSV = ROOT / "output" / "runs.csv"
TOTAL_EPOCHS = 200

RUN_LINE = re.compile(
    r"^\[\s*(\d+)/(\d+)\]\s+(\S+)\s+\(estimated\s+([\d.]+)\s*h\)\s+"
    r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})"
)
DONE_LINE = re.compile(r"over\s+(\d+)\s+of\s+(\d+)\s+runs")


def sh(args):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=15)
        return r.stdout.strip()
    except Exception:
        return ""


def chain_logs():
    """Driver logs, oldest first, so the newest lines win."""
    return sorted(LOGS.glob("chain_seeds*.log"), key=lambda p: p.stat().st_mtime)


def last_matches():
    """The most recent run-start line and the most recent completed-count line."""
    started, counted = None, None
    for log in chain_logs():
        try:
            text = log.read_text(errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            m = RUN_LINE.match(line)
            if m:
                started = (int(m.group(1)), int(m.group(2)), m.group(3),
                           float(m.group(4)),
                           datetime.strptime(m.group(5), "%Y-%m-%d %H:%M:%S"),
                           log.name)
            d = DONE_LINE.search(line)
            if d:
                counted = (int(d.group(1)), int(d.group(2)))
    return started, counted


def epochs_of(run_id):
    f = RUNS_DIR / run_id / "results.csv"
    if not f.exists():
        return None
    try:
        with open(f, errors="ignore") as fh:
            return max(0, sum(1 for _ in fh) - 1)
    except OSError:
        return None


def recorded(run_id):
    if not RUNS_CSV.exists():
        return False
    try:
        with open(RUNS_CSV, errors="ignore") as fh:
            return any(line.startswith(run_id + ",") for line in fh)
    except OSError:
        return False


def main():
    print("RAODpp  seeds-v28  status")
    print("=" * 60)

    driver = sh(["pgrep", "-af", "run_seeds_v28"])
    trainer = sh(["pgrep", "-af", "train_resolution.py"])
    first_trainer = trainer.splitlines()[0] if trainer else ""

    if driver:
        pid = driver.split()[0]
        print(f"  driver         : running (PID {pid})")
    else:
        print("  driver         : STOPPED -> no new run will start after this one")

    started, counted = last_matches()
    if counted:
        print(f"  completed      : {counted[0]} / {counted[1]}")
    if started:
        idx, tot, run_id, est_h, t0, src = started
        print(f"  last started   : [{idx}/{tot}] {run_id}  ({t0:%d %b %H:%M:%S}, {src})")

    if not trainer:
        print("  now            : no training running, GPU idle")
        if started and recorded(started[2]):
            print(f"                   {started[2]} recorded")
    elif started:
        run_id = started[2]
        t0 = started[4]
        ep = epochs_of(run_id)
        now = datetime.now()
        mins = (now - t0).total_seconds() / 60
        print(f"  now            : {run_id}")
        if mins <= 0:
            print("  epoch          : log timestamp is ahead of the clock, cannot "
                  "estimate time")
        elif ep:
            rate = mins / ep
            left = rate * (TOTAL_EPOCHS - ep)
            print(f"  epoch          : {ep} / {TOTAL_EPOCHS}   ({rate:.2f} min/epoch, "
                  f"{mins/60:.2f} h elapsed)")
            print(f"  latest finish  : {now + timedelta(minutes=left):%H:%M} "
                  f"(early stopping may end it sooner)")
        else:
            print(f"  epoch          : no results.csv yet ({mins:.0f} min elapsed)")
        if recorded(run_id):
            print("  note           : row already written, workers may be shutting down")

    gpu = sh(["nvidia-smi",
              "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
              "--format=csv,noheader"])
    print(f"  GPU            : {gpu if gpu else 'nvidia-smi did not respond'}")
    if trainer:
        n = len(trainer.splitlines())
        print(f"  processes      : {n} (main process + dataloader workers)")

    print()
    print("Nothing was changed; this script only reads.")


if __name__ == "__main__":
    main()
