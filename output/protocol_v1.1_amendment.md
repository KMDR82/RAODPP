# RAOD++: Protocol Amendment v1.1

**Date:** 2026-08-14
**Status of prior version:** v1.0 frozen before any experiment; E0 (VisDrone, 5 seeds) completed under v1.0.
**Amendment made:** after E0 baseline results, **before any E1–E5 comparison was computed.**
No comparison outcome had been observed at the time of this change. This document exists so
the change is auditable rather than silent.

---

## A1. Statistical test plan (supersedes v1.0 §5)

### What changed

| | v1.0 | v1.1 |
|---|---|---|
| Primary test | Wilcoxon signed-rank | **Seed-matched paired t-test** |
| Secondary test | - | Wilcoxon signed-rank (non-parametric confirmation) |
| Seeds | 5 (42, 123, 2024, 7, 3407) | **10** (+ 11, 55, 101, 777, 12345) |
| Correction | Holm over 4 comparisons | unchanged |
| Effect size | Cliff's delta | **Cohen's d (paired) + Cliff's delta** |
| Interval | bootstrap 95% CI (10,000 resamples) | unchanged |

### Why

1. **The v1.0 plan was internally inconsistent.** The two-sided exact Wilcoxon signed-rank
   test with n=5 has a combinatorial floor of p = 2/2^5 = 0.0625. It can never return
   p < 0.05 regardless of effect size, so the pre-registered success criterion
   ("Holm-corrected p < 0.05") was unreachable by construction. This is a property of the
   test, not of the data.
2. **The paired t-test does not have this floor** and is the test recommended for
   seed-based comparisons in the deep-learning methodology literature (Colas et al.,
   *How Many Random Seeds?*, arXiv:1806.08295, which gives guidelines for the t-test and
   the bootstrap CI). Reported practice in vision ranges from 5 runs to 15 runs with a
   paired t-test; RL methodology work warns explicitly against N < 5.
3. **Ten seeds** put the Wilcoxon confirmation into a usable range (exact two-sided
   floor p ≈ 0.002) and exceed common practice, at an affordable cost (see A3).

### Assumption handling

Normality of the paired differences is checked with Shapiro–Wilk and stated in one
sentence in the manuscript. If normality is rejected for a comparison, the Wilcoxon
result is treated as primary for that comparison and this is reported explicitly.

### Guard against trivial significance

Observed E0 seed variance is very small (mAP50-95 std = 0.0011). Low variance makes
practically meaningless differences statistically detectable. Therefore **every
comparison reports the absolute difference and effect size alongside p**, and the
Discussion judges practical relevance separately from statistical significance. A
statistically significant gain below +0.005 mAP50-95 is reported as statistically
detectable but practically negligible.

---

## A2. Metric definitions (clarifies v1.0 §3)

Two evaluators are used and they are **not** interchangeable:

- **Primary metrics** (main table, all statistical tests): ultralytics validator,
  mAP50 and mAP50-95 on the frozen val split. Chosen because the VisDrone comparison
  literature predominantly reports numbers produced by this toolchain.
- **Size-band metrics** (AP-small / medium / large): pycocotools COCOeval, computed by
  `scripts/backfill_figdata.py` from saved weights.

The two differ by construction (matching and interpolation); for E0 seed 42 the
validator reports mAP50-95 = 0.1866 while COCOeval reports AP = 0.1747. Both numbers are
kept, and the manuscript states in a footnote that size-band values come from a different
evaluator and must not be compared row-wise against the primary column.

---

## A3. Budget impact

| Item | Cost |
|---|---|
| E0, 5 additional seeds (full training) | ~10.5 h |
| E1–E5, 10 seeds × +20 epochs | ~10.4 h |
| Component ablation, 4 configs × 10 seeds × +20 epochs | ~8.3 h |
| Sensitivity sweeps (single seed) | ~3 h |
| **VisDrone total (incl. 14 h already spent)** | **~46 h** (v1.0 budget: 73 h) |

Within the frozen budget; no other protocol element is affected.

---

## A4. Unchanged

Splits and their hashes, data cards, the E0–E5 control matrix, the +20-epoch equal-budget
rule, failure criteria (F2/K1–K4), evaluation on the frozen val split only, and the
no-hand-typed-numbers rule all remain exactly as frozen in v1.0.
