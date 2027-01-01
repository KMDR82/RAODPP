# RAOD++: Protocol Amendment v2.3

**Date:** 2026-09-01
**Scope:** training configuration for the UAVDT grid only. VisDrone is unchanged.
**Written before** the re-run finished, and before any UAVDT comparison was computed.

---

## E1. What went wrong

The first UAVDT grid produced an impossible result: for the two YOLOv8s conditions,
S640 and S960, all three seeds gave identical trajectories. Every loss, metric and
learning-rate value in `results.csv` matched to six decimals across seeds; only wall-clock
`time` differed. The `args.yaml` files were identical apart from the seed. The YOLOv8n
conditions on the same dataset did vary by seed, as did every condition on VisDrone.

The problem was found because the three "independent" runs reported the same
mAP$_{50-95}$ to six decimals in `runs.csv`. Had only means been inspected, a standard
deviation of exactly zero would have been reported as a real measurement.

## E2. Diagnosis

Two short diagnostics, YOLOv8s on UAVDT, five to eight epochs, seeds 42 and 123:

| setting | outcome |
|---|---|
| `deterministic=True`, `workers=8` | seeds identical (the original grid) |
| `deterministic=False`, `workers=8` | seeds identical |
| `deterministic=False`, `workers=0` | seeds diverge from the first epoch (0.1334 vs 0.1469) |

The deterministic flag is not the cause. **The dataloader worker count is.** With several
loader workers the sampling order no longer depends on the seed, and for this model on this
dataset no other stochastic source remains, so runs that differ only in seed converge to
the same trajectory. On VisDrone the same setting did not suppress seed variance, which is
why the defect appeared on one dataset only.

Evidence kept: `model/runs_deterministic_uavdt/` (first grid),
`model/runs_workers8_uavdt/` (second grid), and the diagnostic runs.

## E3. Change

The entire UAVDT grid is re-run with `--workers 0 --deterministic false`, so a single
loader setting holds across all of its conditions rather than mixing two. Fifteen runs,
five conditions by three seeds. Measured cost: about 57 s per epoch against roughly 23 s
with eight workers, GPU utilisation dropping to about 70%, so the grid takes on the order
of 24 hours rather than 10.

VisDrone keeps `workers=8`. Seed variance was visible there for every condition, so the
setting did not suppress it, and re-running that grid would cost far more than it would
buy. The two datasets therefore differ in one training-infrastructure setting. This is
stated in the manuscript's limitations rather than left for a reader to notice: the worker
count is not a treatment, but it does affect sample ordering and therefore training
dynamics, as E2 demonstrates.

## E4. Consequence for the analysis

Nothing in the analysis plan changes. The iso-cost procedure, the paired test, the Holm
correction, the bootstrap interval and the 0.005 practical floor all stand as fixed in
v1.1 and v2.0. Only the UAVDT numbers are replaced.

The pre-registered criterion for H2 on the second dataset is unchanged: both directions
must replicate, each clearing the practical floor with a Holm-corrected $p < 0.05$.

## E5. A finding worth reporting in its own right

A reproducibility setting silently removed the variance the study set out to measure, and
it did so on one dataset and one architecture while leaving the others intact. Reporting a
standard deviation of zero across three seeds would have been a measurement artefact
presented as a result. The manuscript reports this explicitly, because seed variance is
routinely quoted in this literature without any check that the seed is actually reaching
the training loop.

## E6. Also observed on UAVDT

Early stopping fires much sooner than on VisDrone, 31 to 99 epochs against 133 to 178, and
for S960 the best epoch was the first. Training and evaluation come from disjoint video
sequences, so their scene distributions differ, and the model appears to fit the training
sequences at the expense of the evaluation ones. This is reported alongside the results,
not corrected.
