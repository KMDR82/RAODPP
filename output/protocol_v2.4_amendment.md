# RAOD++: Protocol Amendment v2.4

**Date:** 2026-09-02
**Records:** the outcome of the second-dataset confirmation required by v2.1 §C4.3.
**Closes** the experimental phase.

---

## F1. Verdict: H2 is not confirmed on UAVDT

The criterion fixed in v2.1 §C4.4, before the confirming runs finished, was that both
directions replicate, each clearing the 0.005 practical floor with a Holm-corrected
$p < 0.05$. On UAVDT that criterion is **not met**.

| axis | overlap | leader | difference | 95% CI | raw $p$ | Holm ($M=2$) |
|---|---|---|---|---|---|---|
| latency | 4.768–5.203 ms | capacity | $-0.0110$ | $[-0.0211, -0.0053]$ | 0.163 | 0.163 |
| energy | 0.444–0.506 J | resolution | $+0.0148$ | $[+0.0089, +0.0196]$ | 0.043 | 0.085 |

Only two comparisons exist on this dataset because the P2 arm was not run, so Holm
corrects over $M = 2$.

## F2. What did replicate

Both directions match VisDrone: capacity leads on latency, resolution leads on energy. The
magnitudes are of the same order (UAVDT $-0.0110$ / $+0.0148$ against VisDrone
$-0.0216$ / $+0.0371$), and both differences clear the practical floor. What fails is
statistical resolution, not direction.

Two measured reasons:

1. **Seed variance is about seven times higher.** On VisDrone the baseline's seed-to-seed
   standard deviation is 0.0015 mAP$_{50-95}$; on UAVDT it reaches 0.0111 for R640 and
   0.0099 for S640. Training and evaluation come from disjoint video sequences, early
   stopping fires between 33 and 83 epochs against 133–178 on VisDrone, and the runs are
   correspondingly less settled.
2. **The overlap is narrow.** On the energy axis the two arms share only 0.444–0.506 J, a
   window of 0.062 J against 0.29 J on VisDrone, because on this dataset the arms occupy
   largely separate energy regions: resolution spans 0.20–0.52 J and capacity 0.44–0.65 J.

The second point is itself a result: on UAVDT the resolution arm reaches accuracies in an
energy region the capacity arm cannot enter at all.

## F3. Decision: report as measured, do not enlarge the sample

Raising the seed count from three to ten would narrow the standard error by roughly 1.8×
and would likely push the energy comparison below the corrected threshold. That option is
**declined**.

The reason is procedural rather than statistical. The result has already been seen. Adding
seeds now would place "inspected the outcome, then enlarged the sample" in the record, and
no amount of explanation in the manuscript removes the ordering. The same discipline that
made H1's rejection and the enrichment null result credible applies here.

Enlarging the sample would also not fix the binding constraint. More seeds narrow variance;
they do not widen the 0.062 J overlap, which is a property of where the two arms sit on
this dataset.

## F4. How this is reported

The manuscript states that H2 was confirmed on VisDrone under a pre-registered criterion,
and that on UAVDT both directions replicated with comparable magnitudes but did not reach
corrected significance, giving the two measured reasons above. The claim is therefore
bounded: the effect is established on one dataset and directionally consistent on a second,
not established across UAV detection in general.

## F5. Experimental phase closed

No further training runs are planned. Remaining work is figures, the manuscript, and
reference verification.
