# RAOD++: Protocol Amendment v2.2

**Date:** 2026-08-28
**Records:** the outcome of the pre-registered confirmation plan written in v2.1 §C4,
before the confirming runs had finished.

---

## D1. H2 is supported on VisDrone

**H2 (pre-registered in v2.1 §C4):** at a fixed *energy* budget, input resolution yields a
larger accuracy gain than model capacity; at a fixed *latency* budget it does not.

**Success criterion, as written:** both directions replicate over the widened overlap,
each with a difference of at least 0.005 mAP50-95 and a Holm-corrected p < 0.05 over the
four comparisons.

**Result: met.** Three seeds, curves compared only inside the range where both arms have
measurements, no extrapolation (`scripts/iso_analysis.py`).

| axis | overlap | leader | difference | 95% CI | p | Holm |
|---|---|---|---|---|---|---|
| latency | 5.020–7.013 ms | capacity | −0.0216 | [−0.0219, −0.0210] | 0.0002 | 0.0008 |
| energy | 0.474–0.765 J | **resolution** | +0.0371 | [+0.0360, +0.0378] | 0.0002 | 0.0008 |
| latency vs P2 | 5.529–5.935 ms | **resolution** | +0.0355 | [+0.0301, +0.0391] | 0.0059 | 0.0059 |
| energy vs P2 | 0.381–0.576 J | **resolution** | +0.0398 | [+0.0383, +0.0418] | 0.0007 | 0.0014 |

The widening runs did their job: the comparable range grew from 0.34 ms to 2.0 ms on
latency and from 0.08 J to 0.29 J on energy.

## D2. Conditions

Three seeds each, 200-epoch ceiling, patience 30, frozen val split. Cost measured on an
idle GPU as the median of three batch-1 passes with frames preloaded
(`scripts/measure_cost_only.py`).

| condition | model @ size | mAP50-95 | latency | J/frame |
|---|---|---|---|---|
| E0 | n@640 | 0.1863 ± 0.0015 | 5.00 ms | 0.291 |
| S640 | s@640 | 0.2239 ± 0.0010 | 4.98 ms | 0.471 |
| P640 | n-p2@640 | 0.2077 ± 0.0010 | 5.51 ms | 0.376 |
| R960 | n@960 | 0.2539 ± 0.0010 | 5.50 ms | 0.392 |
| S960 | s@960 | 0.2951 ± 0.0010 | 5.61 ms | 0.719 |
| P960 | n-p2@960 | 0.2667 ± 0.0013 | 6.17 ms | 0.590 |
| R1280 | n@1280 | 0.2985 ± 0.0009 | 6.61 ms | 0.567 |
| R1536 | n@1536 | 0.3249 ± 0.0004 | 7.16 ms | 0.779 |
| S1280 | s@1280 | 0.3360 ± 0.0022 | 7.51 ms | 1.075 |

## D3. Mechanism, and the trend inside the overlap

Board power separates the arms: at its top point the capacity arm draws ~143 W against
~109 W for the resolution arm, and per-frame energy is 1.075 J against 0.779 J. Reusing the
same weights over more pixels costs little extra power; moving more weights and activations
costs a lot. Latency at batch 1 does not reflect this, because a model of this size does not
saturate the GPU and much of the wall-clock time sits in fixed overheads.

The gap narrows as the budget grows: on latency from −0.0314 at 5.02 ms to −0.0101 at
7.01 ms, on energy from +0.0502 at 0.474 J to +0.0229 at 0.765 J. The choice therefore
matters most in the tight-budget regime, which is the regime a UAV actually operates in.

## D4. What is and is not claimed

Claimed: on VisDrone, with real-time YOLOv8-class detectors on one desktop GPU, the answer
to "resolution or capacity" depends on which resource is scarce, and the P2 head loses on
both axes.

Not claimed: that this transfers to other datasets (C4.3 is outstanding), to embedded
hardware (batch-1 latency on an unsaturated desktop GPU may rank differently on a device
where compute is the binding constraint), or to detector families beyond this one.

## D5. Outstanding before submission

1. **Second dataset**, required by C4.3 and by the base protocol; H2 remains a
   single-dataset result until then.
2. Extend the deciding configurations to ten seeds (phase C of protocol v2.0).
3. Re-run `figdata.capture_predictions` for the conditions where it was skipped by OOM;
   the qualitative figures depend on it.
4. Wall-power measurement is not available; energy is NVML board power, stated as such.
