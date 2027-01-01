#!/usr/bin/env python3
"""
relink_uavdt.py: rewrite the UAVDT image symlinks as relative paths.

convert_uavdt.py creates dataset/uavdt/{train,val}/images as symlinks into the raw
archive (dataset/uavdt_raw/uavdt-dataset). This rewrites them relative to the link's
own directory, so the tree can be moved, e.g.

    dataset/uavdt/val/images/M0203_img000001.jpg
      -> ../../../uavdt_raw/uavdt-dataset/test/img/M0203_img000001.jpg

Label files are not touched. A stale dataset/uavdt/*/labels.cache is removed
(Ultralytics rebuilds it on the next run).

    python scripts/relink_uavdt.py --dry-run
    python scripts/relink_uavdt.py
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("RAODPP_ROOT", Path(__file__).resolve().parent.parent))

# the split as the grid names it -> the directory the raw archive uses
SPLITS = {"val": "test", "train": "train"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    raw = a.root / "dataset" / "uavdt_raw" / "uavdt-dataset"
    if not raw.is_dir():
        sys.exit("raw archive not found: %s\n"
                 "Unpack the UAVDT archive there, or pass --root." % raw)

    total_ok = total_missing = total_same = 0
    for split, raw_split in SPLITS.items():
        img_dir = a.root / "dataset" / "uavdt" / split / "images"
        src_dir = raw / raw_split / "img"
        if not img_dir.is_dir():
            print("%-5s no image directory at %s" % (split, img_dir))
            continue
        if not src_dir.is_dir():
            print("%-5s no raw images at %s" % (split, src_dir))
            continue

        # how far up from the link's directory to dataset/
        rel_prefix = os.path.relpath(src_dir, img_dir)

        ok = missing = same = 0
        for link in sorted(img_dir.iterdir()):
            if not link.is_symlink():
                continue
            target = rel_prefix + "/" + link.name
            if not (src_dir / link.name).exists():
                missing += 1
                if missing <= 3:
                    print("    missing in the archive: %s" % link.name)
                continue
            if os.readlink(link) == target:
                same += 1
                continue
            if not a.dry_run:
                link.unlink()
                link.symlink_to(target)
            ok += 1
        print("%-5s %6d relinked, %6d already relative, %6d missing  (-> %s)"
              % (split, ok, same, missing, rel_prefix))
        total_ok += ok
        total_missing += missing
        total_same += same

        cache = img_dir.parent / "labels.cache"
        if cache.exists():
            print("      stale cache %s" % ("would be removed" if a.dry_run
                                            else "removed"))
            if not a.dry_run:
                cache.unlink()

    print()
    print("%d link(s) %srewritten, %d already relative, %d missing from the archive"
          % (total_ok, "would be " if a.dry_run else "", total_same, total_missing))
    if total_missing:
        print("A missing image means the raw archive is incomplete; the links for it "
              "were left alone.")
    if total_ok and not a.dry_run:
        probe = a.root / "dataset" / "uavdt" / "val" / "images"
        first = next((p for p in sorted(probe.iterdir()) if p.is_symlink()), None)
        if first is not None:
            print("check: %s -> %s  (%s)"
                  % (first.name, os.readlink(first),
                     "resolves" if first.exists() else "STILL BROKEN"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
