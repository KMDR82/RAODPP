#!/usr/bin/env python3
"""
stratified_r21.py: evaluate the resolution arm separately on each native image size.

Robustness check. VisDrone val images are split by native size (from the image headers) and
each stratum is evaluated through the same Ultralytics path, with the full set as a control.
Compare strata within one input size, not with the full-set mAP. Writes
output/r21_strata_visdrone.csv, output/r21_strata/ and output/r21_stratified_visdrone.csv
(appended, completed work is skipped).

    .venv/bin/python scripts/stratified_r21.py --dry-run
    .venv/bin/python scripts/stratified_r21.py
"""

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RUNS_CSV = ROOT / "output" / "runs.csv"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RESULT_COLS = ["exp", "seed", "stratum", "n_images", "imgsz", "max_det",
               "weights", "map50", "map50_95"]


def load_yaml(p):
    with open(p) as f:
        return yaml.safe_load(f)


def resolve_val_images(data_yaml):
    y = load_yaml(data_yaml)
    base = Path(str(y.get("path", "."))).expanduser()
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    entry = y["val"]
    if isinstance(entry, (list, tuple)):
        entries = list(entry)
    else:
        entries = [entry]
    images = []
    for e in entries:
        p = Path(str(e)).expanduser()
        if not p.is_absolute():
            p = base / p
        if p.is_dir():
            images += [q for q in sorted(p.rglob("*")) if q.suffix.lower() in IMG_EXT]
        elif p.suffix.lower() == ".txt":
            for line in p.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                q = Path(line).expanduser()
                if not q.is_absolute():
                    q = base / q
                images.append(q)
        else:
            sys.exit(f"cannot resolve val entry: {p}")
    return y, images


def label_path(img):
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    else:
        return None
    return Path(*parts).with_suffix(".txt")


def count_labels(img):
    lp = label_path(img)
    if lp is None or not lp.exists():
        return ""
    return sum(1 for line in lp.read_text().splitlines() if line.strip())


def build_strata(data_yaml, out_csv, stage_dir, count_lbl):
    y, images = resolve_val_images(data_yaml)
    if not images:
        sys.exit("no validation images found")
    rows = []
    for img in images:
        with Image.open(img) as im:
            w, h = im.size
        rows.append({"image": img.name, "path": str(img), "width": w, "height": h,
                     "stratum": f"{w}x{h}",
                     "n_labels": count_labels(img) if count_lbl else ""})
    d = pd.DataFrame(rows).sort_values(["stratum", "image"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    d.drop(columns=["path"]).to_csv(out_csv, index=False)

    stage_dir.mkdir(parents=True, exist_ok=True)
    yamls = {}
    for stratum, g in d.groupby("stratum"):
        lst = stage_dir / f"val_{stratum}.txt"
        lst.write_text("\n".join(g.path.tolist()) + "\n")
        y2 = dict(y)
        y2["val"] = str(lst.resolve())
        yp = stage_dir / f"data_{stratum}.yaml"
        with open(yp, "w") as f:
            yaml.safe_dump(y2, f, sort_keys=False, allow_unicode=True)
        yamls[stratum] = (yp, len(g))
    return d, yamls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--data-yaml", type=Path,
                    default=ROOT / "dataset" / "visdrone_raodpp.yaml")
    ap.add_argument("--conditions", default="E0,R960,R1280,R1536")
    ap.add_argument("--seeds", default="7,11,42,123,2024")
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--weights", choices=["best", "last"], default="best")
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-label-count", action="store_true")
    ap.add_argument("--no-full", action="store_true",
                    help="skip the full-set control (not recommended)")
    ap.add_argument("--dry-run", action="store_true",
                    help="build the strata and print the plan, touch no GPU")
    a = ap.parse_args()

    if not RUNS_CSV.exists():
        sys.exit(f"missing: {RUNS_CSV}")
    if not a.data_yaml.exists():
        sys.exit(f"missing: {a.data_yaml}")

    conds = [c.strip() for c in a.conditions.split(",") if c.strip()]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]

    runs = pd.read_csv(RUNS_CSV)
    runs = runs[runs.dataset.eq(a.dataset)]
    imgsz_of = {}
    for c in conds:
        v = runs.loc[runs.exp.eq(c), "imgsz"].dropna().unique()
        if len(v) != 1:
            sys.exit(f"{c}: expected one imgsz in runs.csv, found {v}")
        imgsz_of[c] = int(v[0])

    stage = ROOT / "output" / "r21_strata"
    strata_csv = ROOT / "output" / f"r21_strata_{a.dataset}.csv"
    d, yamls = build_strata(a.data_yaml, strata_csv, stage, not a.no_label_count)

    print(f"validation images : {len(d)}")
    print(f"strata written to : {strata_csv.relative_to(ROOT)}")
    print()
    print("--- strata ---")
    summ = d.groupby("stratum").agg(n=("image", "size"))
    for c in conds:
        summ[f"scale@{imgsz_of[c]}"] = [
            round(imgsz_of[c] / max(int(s.split("x")[0]), int(s.split("x")[1])), 3)
            for s in summ.index]
    print(summ.to_string())
    print()
    print("A scale above 1 means the longer edge is interpolated upward.")
    print()

    targets = []
    strat_names = (["full"] if not a.no_full else []) + sorted(yamls)
    for c in conds:
        for s in seeds:
            for st in strat_names:
                targets.append((c, s, st))
    print(f"evaluations planned: {len(targets)} "
          f"({len(conds)} conditions x {len(seeds)} seeds x {len(strat_names)} sets)")

    out_csv = ROOT / "output" / f"r21_stratified_{a.dataset}.csv"
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        done = {(r.exp, int(r.seed), r.stratum) for r in prev.itertuples()}
        print(f"already in {out_csv.name}: {len(done)}")
    todo = [t for t in targets if t not in done]
    print(f"to run now         : {len(todo)}")
    print()

    missing = []
    for c, s, _ in todo:
        w = ROOT / "model" / "runs" / f"{c}_{a.dataset}_s{s}" / "weights" / f"{a.weights}.pt"
        if not w.exists():
            missing.append(str(w.relative_to(ROOT)))
    if missing:
        print("MISSING WEIGHTS:")
        for m in sorted(set(missing)):
            print("  " + m)
        print()

    if a.dry_run:
        print("dry run, nothing evaluated")
        return
    if missing:
        sys.exit("refusing to start with weights missing")
    if not todo:
        print("nothing to do")
        return

    from ultralytics import YOLO

    new_file = not out_csv.exists()
    fh = open(out_csv, "a", newline="")
    wr = csv.DictWriter(fh, fieldnames=RESULT_COLS)
    if new_file:
        wr.writeheader()
        fh.flush()

    for i, (c, s, st) in enumerate(todo, 1):
        wpath = ROOT / "model" / "runs" / f"{c}_{a.dataset}_s{s}" / "weights" / f"{a.weights}.pt"
        data = str(a.data_yaml) if st == "full" else str(yamls[st][0])
        n_img = len(d) if st == "full" else yamls[st][1]
        print(f"[{i}/{len(todo)}] {c} s{s} {st} (n={n_img}, imgsz={imgsz_of[c]})",
              flush=True)
        m = YOLO(str(wpath)).val(
            data=data, imgsz=imgsz_of[c], max_det=a.max_det, batch=1,
            device=a.device, verbose=False, plots=False, save_json=False,
            project=str(ROOT / "output" / "r21_valruns"),
            name=f"{c}_s{s}_{st}", exist_ok=True)
        wr.writerow({"exp": c, "seed": s, "stratum": st, "n_images": n_img,
                     "imgsz": imgsz_of[c], "max_det": a.max_det,
                     "weights": a.weights,
                     "map50": float(m.box.map50), "map50_95": float(m.box.map)})
        fh.flush()
        print(f"      map50_95 = {float(m.box.map):.6f}", flush=True)

    fh.close()

    res = pd.read_csv(out_csv)
    res = res[res.exp.isin(conds) & res.seed.isin(seeds)
              & res.max_det.eq(a.max_det) & res.weights.eq(a.weights)]
    print()
    print("--- mean mAP50-95 over seeds ---")
    piv = res.pivot_table(index="exp", columns="stratum", values="map50_95",
                          aggfunc="mean").reindex(conds)
    print(piv.round(6).to_string())

    if not a.no_full:
        print()
        print("--- full-set control against runs.csv ---")
        rc = runs.set_index(["exp", "seed"])["mAP50_95"]
        chk = res[res.stratum.eq("full")]
        bad = 0
        for r in chk.itertuples():
            ref = rc.get((r.exp, r.seed))
            if ref is None:
                continue
            if abs(ref - r.map50_95) > 1e-6:
                bad += 1
                print(f"  MISMATCH {r.exp} s{r.seed}: "
                      f"runs.csv {ref:.6f} vs here {r.map50_95:.6f}")
        print(f"  {len(chk) - bad} of {len(chk)} reproduce to six decimals")

    print()
    print("--- gain over the next lower input, per stratum ---")
    for i in range(1, len(conds)):
        hi, lo = conds[i], conds[i - 1]
        if hi not in piv.index or lo not in piv.index:
            continue
        print(f"{hi} minus {lo}:")
        for st in piv.columns:
            per_seed = []
            for s in seeds:
                a1 = res[(res.exp == hi) & (res.seed == s) & (res.stratum == st)]
                a0 = res[(res.exp == lo) & (res.seed == s) & (res.stratum == st)]
                if len(a1) and len(a0):
                    per_seed.append(float(a1.map50_95.iloc[0] - a0.map50_95.iloc[0]))
            if per_seed:
                ser = pd.Series(per_seed)
                print(f"  {st:<12} {ser.mean():+.6f}  (sd {ser.std(ddof=1):.6f}, "
                      f"n={len(ser)})")
        print()


if __name__ == "__main__":
    main()
