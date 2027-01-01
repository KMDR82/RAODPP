# Iso-Latency and Iso-Energy Comparison of Input Resolution and Model Capacity for Real-Time UAV Object Detection

Code, protocol record and measurement data for the manuscript of that title
(IMAVIS-D-26-05667, *Image and Vision Computing*, special issue VSI: VP-NAV).

The study asks a single question: given a fixed, measured budget of wall-clock latency
or of energy per frame on one device, is that budget better spent on input resolution or
on model capacity. Everything here exists to make that comparison checkable.

---

## 1. What is here, and what is not

| Directory | Holds |
|---|---|
| `scripts/` | every script that produced a number in the paper |
| `output/` | the protocol record v1.1 to v2.7, the run table, the environment, the data behind every figure and table |
| `output/figdata/` | one CSV per figure and per table |
| `dataset/` | dataset configuration only |
| `notebooks/` | the exploratory notebooks the study began from |
| `INTERFACES.txt` | the command-line interface of every script, as the code reports it |

**Not included, and why.** The VisDrone and UAVDT images, because they are redistributed
by their own authors under their own terms. The trained checkpoints, about 130 run
directories, because of their size; every metric computed from them is in
`output/runs.csv`. The raw per-detection dumps, `pr_curves.csv` and the
`train_predictions_*.csv` files, about 5.5 GB, which are the input a figure was computed
from rather than a figure's own data. The pretrained starting weights, which the training
library fetches on first use.

---

## 2. Environment

`output/environment.txt` is the exact `pip freeze` of the environment every number was
produced in: Python 3.14.6, `ultralytics==8.4.118`, `torch==2.13.0`, `numpy==2.5.2`,
`pillow==12.3.0`, 138 packages in all. The installed torch build is `2.13.0+cu130`; the
freeze records the version without the local CUDA label.

Measurements were taken on one device, an NVIDIA RTX 4500 Ada Generation with 24 GB,
driver 596.86, under WSL2 Ubuntu on Windows 11. The accuracy numbers are reproducible on
any CUDA device; the latency and energy numbers are properties of that card and will not
reproduce elsewhere (see Section 6.6 of the paper).

```sh
python -m venv .venv
.venv/bin/pip install -r output/environment.txt
```

---

## 3. Where the scripts look for the project

Every script resolves the project root in the same way:

1. `RAODPP_ROOT`, if it is set in the environment;
2. otherwise the directory the script itself sits in, one level up.

So a clone works wherever it is placed, with no environment variable. Set `RAODPP_ROOT`
only to point a checkout at a tree somewhere else, and be aware that it then wins over
the script's own location: a script run out of a copy will read and write the tree the
variable names, not the copy.

---

## 4. Data

**VisDrone.** Obtain VisDrone2019-DET from its authors and point
`dataset/visdrone_raodpp.yaml` at it by editing the `path:` line. The validation split
is 548 images. The study was run with the images on an ext4 filesystem rather than an
NTFS mount, which matters only for dataloader throughput.

**UAVDT.** Obtain the UAVDT archive and unpack it to
`dataset/uavdt_raw/uavdt-dataset/`, which must hold `train/img`, `train/ann`, `test/img`
and `test/ann`. Then:

```sh
.venv/bin/python scripts/convert_uavdt.py          # labels into YOLO format
.venv/bin/python scripts/relink_uavdt.py --dry-run # check the image links
.venv/bin/python scripts/relink_uavdt.py           # make them
```

`convert_uavdt.py` builds `dataset/uavdt/{train,val}/images` as links into the archive.
`relink_uavdt.py` rewrites those links relative to their own directory, so they resolve
wherever the tree is placed; run it after any move. The UAVDT split used here is the
archive's `test` directory as the validation set, 1854 images.

---

## 5. Reproducing the study

The order matters: each stage reads what the one before it wrote. Training is by far the
largest cost, about a week of GPU time for the full grid.

### 5.1 Train

```sh
.venv/bin/python scripts/train_e0.py --seeds 7 11 42 123 2024
.venv/bin/python scripts/train_resolution.py --conditions R960 R1280 R1536 --seeds 7 11 42 123 2024
.venv/bin/python scripts/train_resolution.py --conditions S640 S960 S1280 M640 L640 P640 P960 --seeds 7 11 42 123 2024
.venv/bin/python scripts/train_treatments.py --conditions E1 E2 E3 E4 E5
.venv/bin/python scripts/train_scratch.py --conditions F3 F5
```

The eleven grid conditions are E0, S640, R960, S960, P640, M640, P960, R1280, S1280,
R1536 and L640. Physical batch size is set per condition by what fits in 24 GB;
gradient accumulation holds the effective batch at 64 throughout, so the physical batch
affects only the batch-normalisation statistics. `--workers` and `--deterministic` exist
because the published dataloader configuration suppresses seed sensitivity on UAVDT; see
Table 1 of the paper.

### 5.2 Evaluate and record

```sh
.venv/bin/python scripts/finalize_runs.py --dry-run
.venv/bin/python scripts/finalize_runs.py
```

Each run is validated at batch 1 and appended to `output/runs.csv` as one row. The
architecture is read from the run's own `args.yaml` rather than assumed.

### 5.3 Measure cost

Cost must be measured with the GPU otherwise idle, and never while training is
running: the cost tools back up `output/runs.csv` and restore it at the end, and
training appends to the same file.

```sh
.venv/bin/python scripts/measure_cost_only.py --exp R1536 --imgsz 1536
.venv/bin/python scripts/cost_repeatability.py --rounds 4 --dry-run
.venv/bin/python scripts/cost_repeatability.py --rounds 4
```

`measure_cost_only.py` is the single-pass instrument. `cost_repeatability.py` is the
four-round campaign the paper reports: each condition measured four times with an idle
measurement in each round. The paper takes one cost per condition, the campaign mean,
with a single campaign-wide idle floor; `percond_cost.py` builds that table.

```sh
.venv/bin/python scripts/percond_cost.py
```

### 5.4 Analyse

```sh
.venv/bin/python scripts/iso_analysis.py --cost latency          --dataset visdrone
.venv/bin/python scripts/iso_analysis.py --cost energy           --dataset visdrone
.venv/bin/python scripts/iso_analysis.py --cost energy_marginal  --dataset visdrone
.venv/bin/python scripts/holm_table.py      --dataset both
.venv/bin/python scripts/dominance_table.py --dataset both
.venv/bin/python scripts/per_seed_table.py  --dataset visdrone
```

`rebuild_outputs.py` runs that whole chain and the figures in one go.

### 5.5 Figures

```sh
.venv/bin/python scripts/make_figures.py
.venv/bin/python scripts/make_figures.py --only iso pareto
.venv/bin/python scripts/make_qualitative.py --n 6
.venv/bin/python scripts/fig_dominance.py
.venv/bin/python scripts/fig_interp_stability.py
.venv/bin/python scripts/fig_stage_breakdown.py
```

The last three read the analysis tables rather than the runs, so they are quick and can
be re-run on their own after any change to the comparisons. Each also writes the data
behind it to `output/figdata/`, and `fig_dominance.py` and `fig_interp_stability.py`
take `--dataset uavdt`.

---

## 6. Robustness checks

Each check leaves the published analysis in place:
the substitution scripts build an isolated staging tree and write their outputs there.

**Upsampling.** Does the gain at 1536 px come from interpolation? Evaluate the
resolution arm separately on each native image size.

```sh
.venv/bin/python scripts/stratified_r21.py --dry-run
.venv/bin/python scripts/stratified_r21.py
.venv/bin/python scripts/r21_analysis.py
```

**The detection cap and checkpoint selection.** Re-evaluate every run under
a changed evaluation setting, then substitute those accuracies into the same analysis.

```sh
.venv/bin/python scripts/revalidate.py --census
.venv/bin/python scripts/revalidate.py --weights best --max-det 1000
.venv/bin/python scripts/revalidate.py --weights last
.venv/bin/python scripts/accuracy_substitute.py --metric-csv output/figdata/revalidate_visdrone_best_maxdet1000.csv
.venv/bin/python scripts/accuracy_substitute.py --metric-csv output/figdata/revalidate_visdrone_last_maxdet300.csv
```

Add `--dataset uavdt` to both scripts for the second dataset.

**Interpolation.** Does the piecewise-linear interpolation decide the result?

```sh
.venv/bin/python scripts/interp_stability.py --cost latency
.venv/bin/python scripts/interp_stability.py --cost energy
.venv/bin/python scripts/interp_stability.py --cost energy_marginal
```

**Cost measurement.** The reliability of the cost axis itself, and the
earlier substitution that rebuilt it by per-seed scaling, which `percond_cost.py` has
since superseded.

```sh
.venv/bin/python scripts/fig_cost_reliability.py
.venv/bin/python scripts/remeasure_substitute.py
.venv/bin/python scripts/thermal_diag.py --skip-heat
```

---

## 7. Scripts that take no arguments

Thirty-eight of the fifty-one Python scripts build an argument parser and answer
`--help`. The remaining thirteen do not, and they begin working the moment they are
invoked, with any argument at all, including `--help`. Several are expensive, one
rebuilds a FAISS index and one starts a training run. They are:

`audit_uavdt_classes.py`, `center_and_retrieve.py`, `collect_model_info.py`,
`diag_w8.py`, `embed_and_retrieve.py`, `fig_cost_reliability.py`, `figdata.py`,
`gate_calibration.py`, `res_sweep.py`, `retrieve.py`, `status.py`, `status_v28.py`,
`verify_figures.py`.

`figdata.py` is a module the other scripts import, not a command.
`audit_uavdt_classes.py` needs the raw UAVDT archive, which is not part of this release.
Because of the root resolution in Section 3, running one of these out of a
copy while `RAODPP_ROOT` points elsewhere will write to the tree the variable names.

---

## 8. Which command produced which table or figure

| In the paper | Produced by |
|---|---|
| Table 1, dataloader seed sensitivity | `dataloader_seed_check.py` |
| Table 4, the condition grid | `iso_analysis.py`, three axes |
| Table 5, native-size strata | `stratified_r21.py`, then `r21_analysis.py` |
| Table 8, evaluation robustness | `revalidate.py`, then `accuracy_substitute.py` |
| the Holm table | `holm_table.py` |
| the dominance pairs | `dominance_table.py` |
| the per-seed appendix | `per_seed_table.py` |
| the batch-size comparison | `check_run_configs.py` |
| Figure 1, cost measurement reliability | `fig_cost_reliability.py` |
| Figure 8, the strata | `r21_analysis.py` |
| Figures 9 to 12, the iso-cost curves | `make_figures.py --only pareto iso` |
| Figure 13, the dominance map | `dominance_table.py`, then `fig_dominance.py` |
| Figure 14, interpolation stability | `interp_stability.py`, then `fig_interp_stability.py` |
| Figure 17, qualitative frames | `make_qualitative.py` |
| Figure 18, the stage breakdown | `stage_breakdown.py`, then `fig_stage_breakdown.py` |
| the interpolation stability ranges | `interp_stability.py` |

---

## 9. The protocol record

`output/protocol_v1.1_amendment.md` through `output/protocol_v2.7_amendment.md`, with
`output/protocol_v2.0_isolatency.md`, are the amendments as they were written, in order.
Four comparisons are pre-registered in structure, two arms against resolution on two cost
axes, and Holm correction is taken over those four; everything below the rule in the
comparison table was decided after the results were seen and carries no corrected p-value.
The robustness checks of Section 6 were added after the results were seen and are
reported as such.

---

## 10. Citation

Please cite the paper. If you use the UAVDT or VisDrone data, cite their authors as well.
