# RAOD++: Protocol Amendment v2.5

**Date:** 2026-09-02
**Trigger:** a pre-submission check of the finished draft,
carried out before submission and before these measurements existed.
**Scope:** the definition of the energy axis, and a claim about the P2 arm that the new
measurements show to be wrong.

---

## G1. Energy was charged for the idle floor

NVML reports total board power, which includes what the card draws while doing nothing.
Measured over a 20-second window with the GPU otherwise unoccupied, the idle floor on this
device is **37.3 W**. The baseline draws 57.3 W in total, so only 19.9 W of that is the
cost of inference; the card being powered on accounts for nearly two thirds.

Energy per frame computed from total board power therefore mixes the cost of running the
detector with the cost of owning the machine, and it does so unequally: a light
configuration sits close to the floor while a heavy one does not. The manuscript did not
say which quantity it meant.

**Change.** `scripts/measure_cost_only.py` now samples idle power before every measurement
session and records, per run, the idle floor, the marginal power above it, and both energy
figures. `scripts/iso_analysis.py` gains a third cost axis, `energy_marginal`. Every cost
number in the manuscript was re-measured in one session under this protocol.

**Effect on the result.** The conclusion holds under both definitions and is stronger under
the marginal one:

| axis | overlap | resolution $-$ capacity | 95% CI | raw $p$ |
|---|---|---|---|---|
| latency | 5.190–6.950 ms | $-0.0248$ | $[-0.0270, -0.0234]$ | 0.0020 |
| energy (total) | 0.477–0.760 J | $+0.0331$ | $[+0.0308, +0.0346]$ | 0.0013 |
| energy (marginal) | 0.258–0.464 J | $+0.0457$ | $[+0.0446, +0.0465]$ | 0.0002 |

**Status of the marginal axis.** It was added *after* the results had been seen, in
response to that check. It is therefore reported as a **robustness check on the
pre-registered energy comparison**, not as a third pre-registered axis, and the
pre-registered verdict continues to rest on total board energy.

## G2. The claim about the P2 head was wrong

The draft stated in the abstract, the results and the conclusion that the added P2
detection head "loses on both axes". Against the resolution arm that is correct on both.
Against the **capacity** arm it is correct on latency only:

| axis | capacity $-$ P2 | leader | raw $p$ |
|---|---|---|---|
| latency | $+0.0662$ | capacity | 0.0042 |
| energy (total) | $-0.0111$ | **P2 head** | 0.0161 |
| energy (marginal) | $-0.0185$ | **P2 head** | 0.0011 |

The P2 head adds computation at high feature-map resolution without adding weights, so its
energy behaviour resembles the resolution arm rather than the capacity arm. That it beats
capacity on energy while losing on latency is the same pattern the paper reports for
resolution, and is consistent with the mechanism it proposes rather than an anomaly.

**Change.** The claim is corrected wherever it appears. The P2 head is now described as
losing to resolution on both axes, and losing to capacity on latency while beating it on
energy.

**How this was missed.** The capacity-versus-P2 comparison is exploratory rather than
pre-registered, and in the earlier measurement session the arms did not overlap on every
axis, so the sentence was written from the comparisons that were available and never
revisited when new measurements made the others computable. Exploratory comparisons are
now re-read whenever the underlying measurements change.

## G3. Consequence for the pre-registered verdicts

None. The four pre-registered comparisons are unchanged in direction and all survive Holm
correction over $M=4$: adjusted $p$ values are 0.0052, 0.0052, 0.0052 and 0.0172. H1
remains rejected; H2 remains supported on VisDrone under the criterion fixed in v2.1, and
not confirmed on UAVDT.

## G4. Outstanding from the pre-submission check

- **P2 range**: the P2 arm still spans only 0.32 ms on the latency axis. Either the claim carries
  that qualifier everywhere, or a third P2 point at 1280 is trained.
- **E0 script**: E0 was trained by a different script from the rest of the resolution arm; the
  `args.yaml` files must be compared field by field and any difference reported.
- **UAVDT costs** were measured in an earlier session without idle sampling, so marginal
  energy is unavailable there. They are re-measured under the current protocol before the
  UAVDT tables are finalised.
