#!/usr/bin/env python3
"""
make_overleaf_package.py: assemble a zip of the manuscript that compiles on Overleaf.

Figures are collected from the \\includegraphics paths in the .tex (missing ones stop the
build; unused files in fig/ are listed), plus the bibliography, class and style files.
Writes overleaf_raodpp.zip in the project root, with the manuscript renamed main.tex.

    .venv/bin/python scripts/make_overleaf_package.py --dry-run
    .venv/bin/python scripts/make_overleaf_package.py
"""
import argparse
import datetime
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(os.environ.get("RAODPP_ROOT", Path(__file__).resolve().parent.parent))

SUPPORT = ["references.bib", "cas-dc.cls", "cas-common.sty", "cas-model2-names.bst"]
SUPPORT_DIRS = ["thumbnails"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--tex", default="main_fiveseed.tex")
    ap.add_argument("--out", default="overleaf_raodpp.zip")
    ap.add_argument("--fig-dir", default="fig")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    tex = a.root / a.tex
    if not tex.is_file():
        sys.exit("not found: %s" % tex)
    text = tex.read_text(encoding="utf-8", errors="replace")

    # every figure the document asks for, in the order it asks
    wanted = []
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        p = m.group(1).strip()
        if p not in wanted:
            wanted.append(p)

    print("figures the manuscript calls for: %d" % len(wanted))

    found, missing = [], []
    for p in wanted:
        cand = [a.root / p]
        # a path given without its extension, as graphicx allows
        if not Path(p).suffix:
            cand = [a.root / (p + e) for e in (".pdf", ".png", ".jpg", ".jpeg", ".eps")]
        hit = next((c for c in cand if c.is_file()), None)
        if hit is None:
            missing.append(p)
        else:
            found.append((p, hit))

    for p, hit in found:
        st = hit.stat()
        when = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
        print("  ok      %-34s %7.0f KB  %s" % (p, st.st_size / 1024, when))
    for p in missing:
        print("  MISSING %s" % p)

    # anything in the figure directory the manuscript does not use
    figdir = a.root / a.fig_dir
    used = {h.name for _, h in found}
    if figdir.is_dir():
        unused = sorted(p.name for p in figdir.iterdir()
                        if p.is_file() and p.name not in used)
        if unused:
            print("\nin %s/ but not used by the manuscript: %s"
                  % (a.fig_dir, ", ".join(unused)))

    support, support_missing = [], []
    for name in SUPPORT:
        p = a.root / name
        (support if p.is_file() else support_missing).append(name)
    for d in SUPPORT_DIRS:
        p = a.root / d
        if p.is_dir():
            support.append(d + "/")
        else:
            support_missing.append(d + "/")

    print("\nsupport files: %s" % ", ".join(support))
    if support_missing:
        print("support files NOT found at the project root: %s"
              % ", ".join(support_missing))
        print("  (the class and style files may live beside the submitted manuscript;"
              " pass --root or copy them up)")

    if missing:
        print("\n%d figure(s) missing. Nothing written." % len(missing))
        return 1
    if a.dry_run:
        print("\n(dry run, nothing written)")
        return 0

    out = a.root / a.out
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("main.tex", text)
        for p, hit in found:
            z.write(hit, p)
        for name in SUPPORT:
            p = a.root / name
            if p.is_file():
                z.write(p, name)
        for d in SUPPORT_DIRS:
            p = a.root / d
            if p.is_dir():
                for f in sorted(p.rglob("*")):
                    if f.is_file():
                        z.write(f, str(f.relative_to(a.root)))

    n = len(zipfile.ZipFile(out).namelist())
    print("\nwrote %s  (%d files, %.1f MB)" % (out, n, out.stat().st_size / 1e6))
    print("On Overleaf: New Project, Upload Project, select this zip. main.tex compiles "
          "with pdfLaTeX.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
