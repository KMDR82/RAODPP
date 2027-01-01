#!/usr/bin/env python3
"""
revalidate.py: re-evaluate trained checkpoints under a changed evaluation setting.

No retraining. Evaluates last.pt instead of best.pt (--weights last), a raised per-image
detection cap (--max-det, default 300), or counts images reaching 300 detections (--census).
Writes output/figdata/revalidate_{dataset}_{tag}.csv and prints a comparison with runs.csv.
Safe to run beside other GPU work (accuracy does not depend on load).

    python scripts/revalidate.py --weights last
    python scripts/revalidate.py --weights best --max-det 1000
    python scripts/revalidate.py --census
"""
import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

# Evaluation settings frozen with the grid. Anything not listed here is the library
# default recorded in each run's args.yaml.
VAL_DEFAULTS = dict(conf=0.001, iou=0.7, max_det=300, plots=False, batch=1,
                    verbose=False, save_json=False)


def default_root():
    return Path(os.environ.get("RAODPP_ROOT", Path(__file__).resolve().parent.parent))


def read_setting(run_dir, key):
    f = run_dir / "args.yaml"
    if not f.exists():
        return None
    pat = re.compile(rf"^{re.escape(key)}\s*:\s*(.+?)\s*$")
    for line in f.read_text(errors="replace").splitlines():
        m = pat.match(line)
        if m:
            return m.group(1).strip().strip("'\"")
    return None


def val_images_dir(data_yaml):
    """The validation image directory named by a dataset yaml, without a YAML parser."""
    text = Path(data_yaml).read_text(errors="replace")
    base = val = None
    for line in text.splitlines():
        m = re.match(r"^path\s*:\s*(.+?)\s*$", line)
        if m:
            base = m.group(1).strip().strip("'\"")
        m = re.match(r"^val\s*:\s*(.+?)\s*$", line)
        if m:
            val = m.group(1).strip().strip("'\"")
    if val is None:
        return None
    p = Path(val)
    if not p.is_absolute() and base:
        p = Path(base) / val
    return p if p.exists() else None


def runs_for(root, dataset):
    """Every (condition, seed, run directory) the run table lists for this dataset."""
    df = pd.read_csv(root / "output" / "runs.csv")
    df = df[df["dataset"].astype(str).str.lower() == dataset]
    out = []
    for r in df.itertuples():
        d = root / "model" / "runs" / f"{r.exp}_{dataset}_s{int(r.seed)}"
        if d.is_dir():
            out.append((r.exp, int(r.seed), d, float(r.mAP50_95)))
        else:
            print(f"  no run directory for {r.exp} seed {r.seed}: {d}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=default_root())
    ap.add_argument("--dataset", default="visdrone", choices=["visdrone", "uavdt"])
    ap.add_argument("--weights", default="best", choices=["best", "last"])
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--census", action="store_true",
                    help="count validation images that reach 300 detections at a cap of 1000")
    ap.add_argument("--only", default="", help="comma-separated conditions, e.g. E0,R1536")
    a = ap.parse_args()

    root = a.root
    if not (root / "output" / "runs.csv").exists():
        sys.exit(f"not found: {root}/output/runs.csv  (set RAODPP_ROOT or pass --root)")

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics is not importable; activate the project environment first")

    pairs = runs_for(root, a.dataset)
    if a.only:
        keep = {s.strip() for s in a.only.split(",")}
        pairs = [p for p in pairs if p[0] in keep]
    if not pairs:
        sys.exit("nothing to evaluate")

    tag = "census" if a.census else f"{a.weights}_maxdet{a.max_det}"
    print(f"root     : {root}")
    print(f"dataset  : {a.dataset}")
    print(f"weights  : {a.weights}.pt")
    print(f"max_det  : {1000 if a.census else a.max_det}")
    print(f"runs     : {len(pairs)}\n")

    rows = []
    for cond, seed, run_dir, reported in pairs:
        w = run_dir / "weights" / f"{a.weights}.pt"
        if not w.exists():
            print(f"  missing {w.name}: {cond} s{seed}")
            continue
        imgsz = read_setting(run_dir, "imgsz")
        data = read_setting(run_dir, "data")
        if not (imgsz and data):
            print(f"  cannot read args.yaml for {cond} s{seed}")
            continue
        imgsz = int(float(imgsz))
        if not Path(data).exists():
            # the recorded path may come from another machine; fall back to the tree
            guess = root / "dataset" / f"{a.dataset}_raodpp.yaml"
            if not guess.exists():
                print(f"  dataset yaml not found for {cond} s{seed}: {data}")
                continue
            data = str(guess)

        model = YOLO(str(w))
        if a.census:
            images = val_images_dir(data)
            if images is None:
                print(f"  cannot locate the validation images from {data}")
                continue
            # one streamed predict pass, counting detections per image at a raised cap
            n_at_cap = n_images = peak = 0
            for res in model.predict(source=str(images), stream=True, imgsz=imgsz,
                                     conf=0.001, iou=0.7, max_det=1000,
                                     verbose=False, save=False):
                n = len(res.boxes)
                n_images += 1
                peak = max(peak, n)
                if n >= 300:
                    n_at_cap += 1
            rows.append(dict(dataset=a.dataset, exp=cond, seed=seed,
                             images=n_images, images_at_cap=n_at_cap,
                             share_at_cap=round(n_at_cap / max(n_images, 1), 4),
                             max_detections=peak))
            print(f"  {cond:7s} s{seed:<5d} {n_at_cap:4d}/{n_images} images reach 300 "
                  f"(max {peak})")
        else:
            m = model.val(data=data, split="val", imgsz=imgsz,
                          **{**VAL_DEFAULTS, "max_det": a.max_det})
            got = float(m.box.map)
            rows.append(dict(dataset=a.dataset, exp=cond, seed=seed, imgsz=imgsz,
                             weights=a.weights, max_det=a.max_det,
                             map50=round(float(m.box.map50), 6),
                             map50_95=round(got, 6),
                             reported_map50_95=round(reported, 6),
                             delta=round(got - reported, 6)))
            print(f"  {cond:7s} s{seed:<5d} mAP50-95 {got:.4f}  "
                  f"reported {reported:.4f}  delta {got - reported:+.4f}")

    if not rows:
        sys.exit("no run produced a result")

    out_dir = root / "output" / "figdata"
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"revalidate_{a.dataset}_{tag}.csv"
    d = pd.DataFrame(rows)
    d.to_csv(f, index=False)

    if not a.census:
        print("\n--- per condition, mean over seeds ---")
        g = d.groupby("exp").agg(n=("seed", "size"),
                                 new=("map50_95", "mean"),
                                 reported=("reported_map50_95", "mean"),
                                 delta=("delta", "mean")).sort_values("reported")
        for r in g.itertuples():
            print(f"  {r.Index:7s} n={r.n}  {r.new:.4f} vs {r.reported:.4f} "
                  f"reported  ({r.delta:+.4f})")
        print(f"\nlargest single-run shift: {d.delta.abs().max():+.4f}")
        print("Check whether the ordering between arms is unchanged.")

    print(f"\nwrote {f}")


if __name__ == "__main__":
    main()
