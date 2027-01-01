# RAOD++: Protocol Amendment v2.1

**Date:** 2026-08-25
**Supersedes:** the hypothesis and comparison plan of protocol v2.0 (§B1, §B5)
**Written after** the iso-cost analysis was computed. This document records a **rejected
hypothesis** and the finding that replaced it, with an explicit statement of which parts
are pre-registered and which are not.

---

## C1. H1 is rejected

**H1 (protocol v2.0):** at a fixed latency budget, allocating compute to input resolution
yields a larger accuracy gain than allocating it to model capacity or to an extra
small-object head.

**Result:** rejected for capacity. Over the latency range where both arms have real
measurements (5.020–5.358 ms), the capacity arm leads the resolution arm by
**−0.0326 mAP50-95** (bootstrap 95% CI [−0.0396, −0.0224], paired t p = 0.0248, 3 seeds).
The falsification criterion written in v2.0 §B5 is therefore met and reported as such.

H1 holds only against the P2-head arm: +0.0343 [+0.0301, +0.0391], p = 0.0057.

## C2. Why the original pre-registered pairs could not answer the question

The v2.0 pairs (R960−S640, R1280−S960, R960−P640, R1280−P960) assumed the paired
conditions sat at comparable latency. Clean measurement (median of three passes on an idle
GPU, `scripts/measure_cost_only.py`) showed they do not: R1280 runs at 6.61 ms and S960 at
5.61 ms, an 18% budget difference. Comparing them directly hands one arm more compute.

The analysis was therefore redone as a curve comparison: an accuracy-vs-cost curve is built
per arm and per seed, and arms are compared only inside the cost interval where both have
measurements, with no extrapolation (`scripts/iso_analysis.py`). The earlier "H1
SUPPORTED" line produced by `analyze_results.py` was an artefact of pairing conditions at
unequal cost, and of a verdict rule that checked statistical but not practical
significance; both are corrected.

## C3. The finding that replaced it (post-hoc, not pre-registered)

**Which resource is scarce decides the answer.**

| axis | overlap | leader | difference | 95% CI | p |
|---|---|---|---|---|---|
| latency | 5.020–5.358 ms | capacity | −0.0326 | [−0.0396, −0.0224] | 0.0248 |
| energy | 0.474–0.553 J/frame | **resolution** | +0.0489 | [+0.0454, +0.0508] | 0.0013 |
| latency | 5.529–5.935 ms | **resolution** (vs P2) | +0.0343 | [+0.0301, +0.0391] | 0.0057 |
| energy | 0.381–0.553 J/frame | **resolution** (vs P2) | +0.0401 | [+0.0386, +0.0427] | 0.0010 |

Mechanism consistent with the power measurements: raising input resolution barely moves
board power (E0 58.3 W → R960 71.2 W → R1280 85.9 W) because the same weights are reused
over more pixels, whereas raising capacity moves far more weights and activations
(S640 94.7 W → S960 128.1 W). Latency at batch 1 is dominated by fixed overheads
(preprocessing, NMS, Python), so a wider input costs little wall-clock time but the larger
model still pays for its parameters in energy.

**Status of this finding: exploratory.** It emerged after the data were seen. It is not
granted the evidential weight of a pre-registered result, and the manuscript will say so.

## C4. Pre-registered confirmation (written before the confirming runs)

To test C3 as a proper hypothesis rather than an observation:

**H2:** at a fixed *energy* budget, input resolution yields a larger accuracy gain than
model capacity; at a fixed *latency* budget it does not.

Confirmation plan, frozen now:

1. Widen the overlap. Present intervals are narrow (0.34 ms, 0.08 J) because each arm
   spans only two or three points. Add **S1280** (yolov8s @1280) and **R1536**
   (yolov8n @1536), 3 seeds each, so both arms span a common range of roughly
   5–9 ms and 0.3–1.0 J.
2. Re-run `scripts/iso_analysis.py` on both axes over the widened overlap.
3. Confirm on a **second dataset** before any claim is made.
4. Success criterion: the energy-axis lead of resolution and the latency-axis lead of
   capacity both replicate, each with a difference of at least 0.005 mAP50-95 and a
   Holm-corrected p < 0.05 over the four comparisons.

If either direction fails to replicate, C3 is reported as a single-dataset observation
with that failure stated.

## C5. Declared limitations

- Overlap intervals are narrow; C4.1 exists to fix this.
- Three seeds; the protocol asks for ten on any configuration a claim rests on.
- Latency and power are measured on one desktop GPU. At batch 1 this GPU is not saturated
  by a model of this size, so the latency ranking may differ on an embedded platform.
  No edge validation is claimed.
- Energy is board power from NVML, not system wall power.

## C6. Unchanged

Splits and hashes, evaluation on the frozen val split only, the statistics plan of v1.1
(paired t-test, Wilcoxon confirmation, Holm correction, bootstrap CI, the 0.005 practical
floor), and the reporting of the v1.x enrichment results as the first link of the evidence
chain.
