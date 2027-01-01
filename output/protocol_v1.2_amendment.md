# RAOD++: Protocol Amendment v1.2

**Date:** 2026-08-15
**Supersedes:** v1.1 (statistics) and the mining section of v1.0
**Made:** after E0 baseline calibration, **before any E1–E5 comparison was computed.**
No comparison outcome had been observed. All changes below are driven by measurements
recorded in `output/figdata/`.

---

## A5. Mining threshold τ: redefined (supersedes v1.0 §4 "class-adaptive τ")

### What changed

| | v1.0 | v1.2 |
|---|---|---|
| Definition | p-th percentile of each class's confidence distribution | **empirical-precision-calibrated band** |
| Band | `[0.05, τ_class]` | `[τ_low, τ_high]` per class |
| τ_low | - | confidence where detector precision reaches **0.50** |
| τ_high | - | confidence where detector precision reaches **0.90** |
| Sweep | percentile ∈ {15, 25, 35} | τ_low precision target ∈ {0.40, 0.50, 0.60} |

### Why the percentile definition was abandoned

Measured on the E0 baseline (`figdata/tau_class_adaptive.csv`,
`figdata/lowconf_band_analysis.csv`): the 25th-percentile rule placed τ between 0.0705
(bicycle) and 0.1376 (van). The resulting band `[0.05, τ]` had a **precision of 0.215** , 
four out of five mined regions contained no object at IoU ≥ 0.5. The percentiles were
computed over a detection pool of ~1.19 M boxes per seed, which is dominated by the noise
tail, so the percentile tracked the noise floor rather than the model's uncertainty.

### The evidence behind the new definition

Interval-wise precision on the training split, reference seed, 1500 images, 105,255 GT
objects (`figdata/precision_recall_vs_confidence.csv`):

| band | detections | precision |
|---|---|---|
| 0.05–0.075 | 30,209 | 0.21 |
| 0.10–0.15 | 28,484 | 0.34 |
| 0.20–0.25 | 14,184 | 0.49 |
| 0.30–0.40 | 15,789 | 0.67 |
| 0.50–0.60 | 8,606 | 0.89 |
| 0.70–0.80 | 7,775 | 0.98 |

Precision rises monotonically; the genuinely ambiguous region is where it sits between a
coin flip and reliability. Lowering the acceptance threshold from 0.50 to 0.05 raises
recall from 0.322 to 0.670, i.e. **a large mass of real objects is found but ranked low**.
That mass is the target of RAOD++.

### Calibrated band (per class, reference seed)

`figdata/tau_precision_calibrated.csv`; typical band 0.30–0.71, ranging from
people (0.244–0.750) to awning-tricycle (0.464–0.799). Class separation is therefore
retained, which is what justified a class-adaptive threshold in the first place.

### Calibration procedure (frozen)

Calibrated **per seed** on that seed's own E0 predictions over the training split,
class-matched, IoU ≥ 0.5, bins with fewer than 30 detections ignored, then averaged across
the 10 seeds with the seed-to-seed standard deviation reported. Calibration never touches
the validation split.

---

## A6. Crop set construction: Option A (seed-matched)

Each seed mines its own crops using its own E0 model. Rejected alternatives: a single
mining model (seed 42) would pair nine of ten runs with a foreign baseline; consensus
mining adds cross-model box matching complexity for no methodological gain.

Measured cost: ~130,100 crops per seed, ~1.30 M total, ~19.5 GB at 224×224 JPEG,
~2.7 h one-off CLIP embedding on the RTX 4500 Ada. Context margin α = 0.20.

---

## A7. Retrieval gallery: resolves the v1 "external memory" flaw

The original RAOD retrieved from the same pool it trained on while calling it an external
knowledge base. That is corrected here by construction.

- **Primary gallery (VisDrone track): VisDrone2019-DET test-dev**, used *images only*.
  Its labels are never read, and it is never used for evaluation, evaluation remains the
  frozen val split. This gallery is domain-consistent and genuinely disjoint from training.
- **Secondary gallery: the COCO unlabeled pool** (106,560 images, already quarantined in
  notebook 02). Cross-domain, and its use is an ablation axis rather than the main setup.
- **Gallery source therefore becomes an ablation dimension**: same queries, two indices.
  Reported as a table row, not hidden.

The manuscript states plainly that no gallery image is ever evaluated on, and that gallery
labels are never accessed in any condition.

---

## A8. Budget update

| Item | Cost |
|---|---|
| Crop extraction, 10 seeds | ~1 h |
| CLIP embedding, 1.30 M crops | ~2.7 h |
| Gallery inference + embedding (test-dev, COCO) | ~1.5 h |
| FAISS index build | < 15 min |
| **Added to the v1.1 VisDrone estimate (~46 h)** | **~51 h** (v1.0 budget: 73 h) |

---

## A9. Known defect to fix before E1

`scripts/train_e0.py` re-evaluates and re-logs seeds whose training was skipped, producing
duplicate rows in `runs.csv`. Cleaned once; the
E1–E5 runner must check `run_id` against `runs.csv` before appending.

---

## A10. Unchanged

Splits and hashes, evaluation on the frozen val split only, the E0–E5 control matrix, the
equal +20-epoch budget, 10 seeds, paired t-test with Wilcoxon confirmation and Holm
correction, the failure criteria in F2, and the no-hand-typed-numbers rule.
