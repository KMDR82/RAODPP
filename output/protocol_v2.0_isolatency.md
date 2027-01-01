# RAOD++ → Protocol v2.0: Iso-Latency Study Design

**Date:** 2026-08-17
**Status:** frozen before any run of this study
**Relationship to v1.x:** the v1 protocol (splits, hashes, seeds, statistics, figure-data
pipeline, evaluation on the frozen val split only) is inherited unchanged. Only the
research question and the experiment matrix are new.

---

## B1. Research question

UAV small-object papers report mAP gains from architectural changes, but almost never
control for inference cost. Our own measurement shows the confound is large: taking a
YOLOv8n trained at 640 and evaluating it at 1536 raises mAP50 from 0.3336 to 0.4017 and
mAP50-95 from 0.1866 to 0.2316 (+24% relative) at 5.7 ms/frame, with no retraining.

**Hypothesis H1.** At a fixed latency budget, allocating compute to input resolution
yields a larger accuracy gain than allocating it to model capacity or to an extra
small-object detection head.

H1 is falsifiable: if an architectural arm dominates the resolution arm at equal
measured latency, the hypothesis fails and that is the reported result.

## B2. Why this is the right question for us

Three eliminations already performed under v1.x, all on 10 seeds with pre-registered
statistics, form the evidence chain that motivates H1:

1. **Data-centric enrichment does not help.** E1-E5, 60 runs, all conditions within
   ±0.0025 mAP50-95 of the baseline; K1 FAIL on all three controls. A budget sweep
   (9k → 23k → 33k pasted instances) was flat then harmful.
2. **Confidence miscalibration is not the bottleneck.** Size-conditioned gap spans only
   0.0295 across size bins, and its sign is opposite to the hypothesis; the detector's low
   confidence on small objects is honest, not biased.
3. **Resolution is.** See B1.

Negative results 1 and 2 are reported as part of the argument, not hidden.

## B3. Experiment matrix

All runs: VisDrone2019-DET, frozen split, 200 epochs, patience 30, seeds {42, 123, 2024},
evaluation on val only.

| Phase | Condition | Model | imgsz | Purpose |
|---|---|---|---|---|
| A | R640 | yolov8n | 640 | = E0, already trained (10 seeds) |
| A | R960 | yolov8n | 960 | resolution ladder |
| A | R1280 | yolov8n | 1280 | resolution ladder |
| B | S640 | yolov8s | 640 | capacity arm |
| B | S960 | yolov8s | 960 | capacity arm |
| B | P640 | yolov8n-p2 | 640 | small-object head arm |
| B | P960 | yolov8n-p2 | 960 | small-object head arm |
| C | best-of | - | - | winners extended to 10 seeds |

`nbs` accumulation keeps the effective batch at 64 for every condition, so the per-image
batch is a memory constraint and not a treatment. The per-image batch used at each
resolution is recorded in `runs.csv`.

Estimated GPU time: phase A ~33 h, phase B ~30 h, phase C ~20 h.

## B4. Cost measurement (the axis the field omits)

For every trained model, measured on the same machine, batch size 1 (deployment
realistic), 1000 frames after 100 warm-up frames:

- latency (ms/frame, mean and p95), FPS
- NVML board power (W), energy per frame (J)
- parameters, GFLOPs

Latency is the primary cost axis. Parameters and GFLOPs are reported because the field
reports them, but the manuscript states plainly that they predict latency poorly.

## B5. Analysis plan

- **Pareto front** of mAP50-95 against measured latency across all conditions.
- **Iso-latency comparison**: conditions are grouped into latency bands, and within each
  band the arms are compared with the v1.1 statistics plan (paired t-test across seeds,
  Wilcoxon confirmation, Holm correction, bootstrap CI, effect sizes).
- **Size-stratified**: AP-tiny/small/medium/large per condition, since the mechanism under
  test is specifically about small objects.
- Pre-registered comparisons: R960−S640, R1280−S960, R960−P640, R1280−P960. Four
  comparisons, Holm over four.

**Failure criterion H1:** if in every latency band the architectural arm equals or beats
the resolution arm, H1 is rejected and reported as such.

## B6. Reused assets

Frozen splits and hashes, the 10-seed E0 baseline, the figure-data capture layer, the
statistics script, the size-band evaluation via pycocotools, the calibration diagnosis,
and the full E1-E5 record. Nothing from v1.x is discarded; the enrichment work becomes
the first link of the evidence chain in B2.

## B7. Threats to validity, declared

- Per-image batch varies with resolution; mitigated by `nbs` accumulation and recorded.
- Latency is measured on one desktop GPU, not on an embedded platform. The manuscript
  states this and does not claim edge validation.
- Three seeds in phases A and B; only phase C reaches ten. Confidence intervals are
  reported accordingly and no claim rests on a three-seed difference alone.
- Single primary dataset in phases A-B; a second dataset is required before submission
  (COCO-10% is prepared, ExDark is pending).
