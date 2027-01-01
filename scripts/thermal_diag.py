#!/usr/bin/env python
"""
thermal_diag.py: test whether GPU thermal state or a resident CUDA context explains cost drift.

Runs one cost_repeatability.py round on a cool, idle card and one after a heating load,
sampling temperature, clocks, power, memory, throttle reasons and CUDA processes.
H1: a hot card raises the idle floor and limits clocks. H2: a resident context holds a ~40 W idle.
Writes output/logs/thermal_diag_{samples,procs}.csv and output/figdata/thermal_diag_visdrone.csv.
output/runs.csv is backed up and restored by cost_repeatability.py.

    nohup setsid .venv/bin/python scripts/thermal_diag.py \
        > output/logs/thermal_diag.log 2>&1 &
"""

import argparse
import csv
import math
import shutil
import statistics as st
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "bin" / "python"
SCRIPTS = ROOT / "scripts"
FIGDATA = ROOT / "output" / "figdata"
LOGS = ROOT / "output" / "logs"

REPEAT_SCRIPT = SCRIPTS / "cost_repeatability.py"
REPEAT_CSV = FIGDATA / "cost_repeatability_visdrone.csv"
RUNS_BACKUP = ROOT / "output" / "runs.csv.repeatability_backup"

SAMPLES_CSV = LOGS / "thermal_diag_samples.csv"
PROCS_CSV = LOGS / "thermal_diag_procs.csv"
SUMMARY_CSV = FIGDATA / "thermal_diag_visdrone.csv"

GPU_FIELDS = [
    "temperature.gpu",
    "clocks.sm",
    "clocks.max.sm",
    "power.draw",
    "power.limit",
    "utilization.gpu",
    "memory.used",
    "clocks_throttle_reasons.active",
]

METRICS = ["ms_mean", "power_w", "idle_w", "j_per_frame", "j_marginal"]

HEATER_CODE = r"""
import sys, time, torch
seconds = float(sys.argv[1])
dev = torch.device("cuda")
n = 8192
a = torch.randn(n, n, device=dev, dtype=torch.float16)
b = torch.randn(n, n, device=dev, dtype=torch.float16)
deadline = time.time() + seconds
while time.time() < deadline:
    for _ in range(20):
        c = a @ b
    torch.cuda.synchronize()
print("heater done", flush=True)
"""


# ---------------------------------------------------------------- GPU sampling

def query_gpu():
    """One nvidia-smi sample. Returns a dict, or None if nvidia-smi is unusable."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS),
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
    except Exception:
        return None
    lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
    if not lines:
        return None
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) != len(GPU_FIELDS):
        return None
    out = {}
    for name, raw in zip(GPU_FIELDS, parts):
        if name == "clocks_throttle_reasons.active":
            out[name] = raw
            continue
        try:
            out[name] = float(raw)
        except ValueError:
            out[name] = float("nan")
    return out


def query_procs():
    """Processes currently holding a CUDA context, as a single string."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
    except Exception:
        return "query failed"
    body = r.stdout.strip()
    return body if body else "none"


class Sampler(threading.Thread):
    def __init__(self, interval=0.5, proc_every=10.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.proc_every = proc_every
        self.phase = "init"
        self._stop = threading.Event()
        self.rows = []          # (monotonic, phase, dict)
        self.usable = True

    def stop(self):
        self._stop.set()

    def run(self):
        SAMPLES_CSV.parent.mkdir(parents=True, exist_ok=True)
        fh = open(SAMPLES_CSV, "w", newline="")
        fp = open(PROCS_CSV, "w", newline="")
        w = csv.writer(fh)
        wp = csv.writer(fp)
        w.writerow(["ts", "phase"] + GPU_FIELDS)
        wp.writerow(["ts", "phase", "compute_apps"])
        last_proc = 0.0
        while not self._stop.is_set():
            s = query_gpu()
            now = time.monotonic()
            if s is None:
                self.usable = False
            else:
                w.writerow([datetime.now().isoformat(timespec="seconds"), self.phase]
                           + [s[f] for f in GPU_FIELDS])
                fh.flush()
                self.rows.append((now, self.phase, s))
            if now - last_proc >= self.proc_every:
                wp.writerow([datetime.now().isoformat(timespec="seconds"),
                             self.phase, query_procs()])
                fp.flush()
                last_proc = now
            self._stop.wait(self.interval)
        fh.close()
        fp.close()

    # helpers -------------------------------------------------------------

    def phase_rows(self, phase):
        return [s for (_, ph, s) in self.rows if ph == phase]

    def temps_since(self, phase, seconds):
        cut = time.monotonic() - seconds
        return [s["temperature.gpu"] for (t, ph, s) in self.rows
                if ph == phase and t >= cut and not math.isnan(s["temperature.gpu"])]


def phase_stats(sampler, phase):
    rows = sampler.phase_rows(phase)
    if not rows:
        return {}

    def agg(field, fn):
        vals = [r[field] for r in rows if not math.isnan(r[field])]
        return fn(vals) if vals else float("nan")

    masks = sorted({r["clocks_throttle_reasons.active"] for r in rows})
    return {
        "n": len(rows),
        "temp_mean": agg("temperature.gpu", st.mean),
        "temp_max": agg("temperature.gpu", max),
        "sm_mean": agg("clocks.sm", st.mean),
        "sm_max": agg("clocks.sm", max),
        "power_mean": agg("power.draw", st.mean),
        "mem_mean": agg("memory.used", st.mean),
        "mem_min": agg("memory.used", min),
        "throttle_masks": ",".join(masks),
    }


# ------------------------------------------------------------- measurement

def run_repeat(tag, sampler):
    if not REPEAT_SCRIPT.exists():
        raise SystemExit(f"missing {REPEAT_SCRIPT}")
    cmd = [str(PY), str(REPEAT_SCRIPT), "--rounds", "1"]
    print(f"\n[{tag}] {' '.join(cmd)}", flush=True)
    sampler.phase = tag
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    sys.stdout.flush()
    if r.returncode != 0:
        raise SystemExit(f"cost_repeatability.py failed in phase {tag} "
                         f"(exit {r.returncode}); runs.csv restore is that "
                         f"script's own responsibility, check it before rerunning")
    if not REPEAT_CSV.exists():
        raise SystemExit(f"phase {tag} produced no {REPEAT_CSV}")
    dest = FIGDATA / f"cost_repeatability_visdrone_{tag}.csv"
    shutil.copy2(REPEAT_CSV, dest)
    print(f"[{tag}] measurements copied to {dest.name}", flush=True)
    return dest


def load_measurements(path):
    """condition -> {metric: mean over rows}. Column names are discovered."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    keys = list(rows[0].keys())
    cond_key = "condition" if "condition" in keys else keys[0]
    acc = {}
    for r in rows:
        cond = r[cond_key]
        bucket = acc.setdefault(cond, {m: [] for m in METRICS})
        for m in METRICS:
            if m in r:
                try:
                    bucket[m].append(float(r[m]))
                except (TypeError, ValueError):
                    pass
    out = {}
    for cond, bucket in acc.items():
        out[cond] = {m: st.mean(v) for m, v in bucket.items() if v}
    return out


# ------------------------------------------------------------------ heating

def heat(sampler, max_minutes):
    sampler.phase = "heat"
    seconds = max_minutes * 60.0
    print(f"\n[heat] sustained load, at most {max_minutes:.0f} min "
          f"(stops early once temperature plateaus)", flush=True)
    proc = subprocess.Popen([str(PY), "-c", HEATER_CODE, str(seconds)],
                            cwd=str(ROOT),
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    started = time.monotonic()
    try:
        while proc.poll() is None:
            time.sleep(20)
            elapsed = time.monotonic() - started
            recent = sampler.temps_since("heat", 120)
            cur = recent[-1] if recent else float("nan")
            print(f"[heat] {elapsed/60:5.1f} min   temp {cur:5.1f} C", flush=True)
            if elapsed >= 180 and len(recent) >= 20:
                if max(recent) - min(recent) < 0.75:
                    print("[heat] temperature plateaued, stopping the load",
                          flush=True)
                    break
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    # let the context tear down, but do not let the card cool
    time.sleep(3)


# ------------------------------------------------------------------- report

def fmt(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def report(cold, hot, cold_stats, hot_stats, heat_stats):
    print("\n" + "=" * 78, flush=True)
    print("THERMAL / CONTEXT DIAGNOSTIC", flush=True)
    print("=" * 78, flush=True)

    print("\n--- card state during each phase ---", flush=True)
    for name, s in (("cold", cold_stats), ("heat", heat_stats), ("hot", hot_stats)):
        if not s:
            print(f"  {name:5s}  no samples", flush=True)
            continue
        print(f"  {name:5s}  n={s['n']:4d}  temp {fmt(s['temp_mean'],1)} C "
              f"(max {fmt(s['temp_max'],1)})  SM {fmt(s['sm_mean'],0)} MHz "
              f"(max {fmt(s['sm_max'],0)})  mem {fmt(s['mem_min'],0)}-"
              f"{fmt(s['mem_mean'],0)} MiB", flush=True)
        print(f"         throttle reasons seen: {s['throttle_masks']}", flush=True)

    if not cold or not hot:
        print("\nOnly one phase measured; no comparison to make.", flush=True)
        return []

    print("\n--- cold card vs hot card, same conditions, one round each ---",
          flush=True)
    print("  H1 predicts, for the hot card: higher idle_w, slower ms_mean and",
          flush=True)
    print("  lower power_w on M640/L640, with j_per_frame roughly unchanged.",
          flush=True)

    rows = []
    for cond in sorted(set(cold) & set(hot)):
        print(f"\n{cond}", flush=True)
        for m in METRICS:
            if m not in cold[cond] or m not in hot[cond]:
                continue
            c, h = cold[cond][m], hot[cond][m]
            d = h - c
            pct = (d / c * 100.0) if c else float("nan")
            print(f"  {m:14s} cold {fmt(c)}   hot {fmt(h)}   "
                  f"delta {d:+.4f} ({pct:+.2f}%)", flush=True)
            rows.append({"condition": cond, "metric": m, "cold": c, "hot": h,
                         "delta": d, "pct": pct})
    return rows


def write_summary(rows, cold_stats, hot_stats, heat_stats):
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "phase", "key", "value"])
        for name, s in (("cold", cold_stats), ("heat", heat_stats),
                        ("hot", hot_stats)):
            for k, v in s.items():
                w.writerow(["phase_stat", name, k, v])
        w.writerow([])
        w.writerow(["condition", "metric", "cold", "hot", "delta", "pct"])
        for r in rows:
            w.writerow([r["condition"], r["metric"], f"{r['cold']:.6f}",
                        f"{r['hot']:.6f}", f"{r['delta']:.6f}", f"{r['pct']:.3f}"])
    print(f"\nwrote {SUMMARY_CSV}", flush=True)


# ---------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cool-min", type=float, default=3.0,
                    help="minutes to wait before the cold measurement")
    ap.add_argument("--heat-min", type=float, default=10.0,
                    help="maximum minutes of heating")
    ap.add_argument("--skip-heat", action="store_true",
                    help="run the cold phase only")
    args = ap.parse_args()

    for p in (PY, REPEAT_SCRIPT):
        if not p.exists():
            raise SystemExit(f"missing {p}")
    if RUNS_BACKUP.exists():
        raise SystemExit(
            f"{RUNS_BACKUP} already exists. A previous repeatability run did not "
            f"finish cleanly. Check output/runs.csv against that backup before "
            f"starting, then remove the backup.")

    LOGS.mkdir(parents=True, exist_ok=True)
    FIGDATA.mkdir(parents=True, exist_ok=True)

    # keep the ten-round campaign's results
    if REPEAT_CSV.exists():
        keep = FIGDATA / "cost_repeatability_visdrone_10round.csv"
        if not keep.exists():
            shutil.copy2(REPEAT_CSV, keep)
            print(f"ten-round results preserved as {keep.name}", flush=True)

    sampler = Sampler()
    sampler.start()
    time.sleep(2)
    if not sampler.usable:
        sampler.stop()
        raise SystemExit("nvidia-smi did not return the requested fields; "
                         "cannot run the diagnostic")

    print("pre-flight GPU state:", flush=True)
    s = query_gpu()
    if s:
        for f in GPU_FIELDS:
            print(f"  {f:34s} {s[f]}", flush=True)
    print(f"  processes holding a context:\n    {query_procs()}", flush=True)
    print("\nIf anything other than this script holds a context, note it: a "
          "resident context is hypothesis H2.", flush=True)

    try:
        # ---- cold phase
        sampler.phase = "cool_wait"
        print(f"\n[cool] waiting {args.cool_min:.0f} min with the card idle",
              flush=True)
        time.sleep(args.cool_min * 60.0)
        cold_path = run_repeat("cold", sampler)
        cold = load_measurements(cold_path)
        cold_stats = phase_stats(sampler, "cold")

        hot, hot_stats, heat_stats = {}, {}, {}
        if not args.skip_heat:
            heat(sampler, args.heat_min)
            heat_stats = phase_stats(sampler, "heat")
            hot_path = run_repeat("hot", sampler)
            hot = load_measurements(hot_path)
            hot_stats = phase_stats(sampler, "hot")

        rows = report(cold, hot, cold_stats, hot_stats, heat_stats)
        write_summary(rows, cold_stats, hot_stats, heat_stats)
        print("\nDiagnostic only. Published values are unchanged.", flush=True)
    finally:
        sampler.stop()
        sampler.join(timeout=10)
        print(f"samples: {SAMPLES_CSV}", flush=True)
        print(f"processes: {PROCS_CSV}", flush=True)


if __name__ == "__main__":
    main()
