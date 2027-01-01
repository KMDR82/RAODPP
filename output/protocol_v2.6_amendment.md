# RAOD++: Protocol Amendment v2.6

**Date:** 2026-09-03
**Trigger:** the open item from v2.5 (the P2 arm spans too narrow an interval) and the
consequence of v2.5 (all costs must be measured under one protocol, with idle power).

---

## H1. Attempt to extend the P2 arm to 1280, and its failure

The P2 arm had two measured points, $640$ and $960$, so its comparisons spanned
$0.32$\,ms on the latency axis. That was judged too narrow to carry the claims
made about the arm, and a third point at $1280$ was attempted.

It could not be trained on this device.

| per-image batch | outcome |
|---|---|
| 6 | exceeded 24 GB during the first epoch |
| 4 | exceeded 24 GB during the first epoch |
| 2 | fitted at 21.8 GB, then failed after 2.2 h with `CUDA error: unspecified launch failure` |

A second attempt at batch 2 was abandoned after the wrapper launched overlapping processes
and the machine became unresponsive; that was an operational error on our side, but the
memory ceiling at batches 6 and 4 was reproducible and is not attributable to it.

**Decision: the arm stays at two points.** A third point obtained at a per-image batch of
$2$, where every other condition used between $8$ and $64$, would not be comparable: the
nominal batch of $64$ is preserved by accumulation, but BatchNorm statistics at a real
batch of $2$ are not those of the rest of the grid. Reporting such a point as if it sat on
the same curve would be worse than reporting two points honestly.

**Consequence for the manuscript.** Every claim about the P2 arm now carries the interval
it was measured over, in the abstract, the introduction, the results and the conclusion.
The comparison intervals are stated explicitly: $0.32$\,ms and $0.19$\,J for the P2 pairs
against $1.76$\,ms and $0.28$\,J for resolution against capacity.

## H2. The failure is itself a reportable result

The P2 variant has **fewer parameters** than the small model, so a reader working from
parameter counts would expect it to be the easier of the two to train at high resolution.
The opposite holds: the small model trains at $1280$ with a per-image batch of $8$, while
the P2 variant exceeds a 24 GB device at $6$ and at $4$.

The extra feature level costs activation memory that the parameter count does not express.
This is the same point the paper makes about latency and energy, applied to a third
quantity, and it is reported in Section~\ref{sec:results:isocost} and
Section~\ref{sec:discussion:conventions} rather than omitted as a failed experiment.

## H3. UAVDT costs re-measured under the v2.5 protocol

All fifteen UAVDT runs were re-measured in one session with idle power sampled before each
condition. Idle readings ranged from $37.8$ to $41.2$\,W across conditions; the spread is
recorded and reported, since the card had not always returned to the same floor between
sessions.

The re-measurement changed the picture on this dataset:

- **Latency**: overlap $5.02$--$5.28$\,ms, capacity ahead by $0.0245$
  ($p = 0.095$ uncorrected).
- **Total energy**: overlap $0.447$--$0.528$\,J, resolution ahead by $0.0112$
  ($p = 0.042$).
- **Marginal energy**: overlap $0.247$--$0.253$\,J, resolution ahead by $0.0175$
  ($p = 0.065$).

An earlier draft of this amendment recorded that the two arms did not overlap at all on the
latency axis. That was wrong, and the cause was ours: the analysis script's arm definition
had lost the 640 condition through a file-synchronisation error, so the resolution arm was
built from two points instead of three and its lower end was missing. The script now warns
when a condition present in `runs.csv` belongs to no arm, and prints the conditions each arm
was built from, so a silently shortened arm is visible rather than inferred.

This sharpens rather than changes the v2.4 verdict. **Both directions match VisDrone** , 
capacity ahead on latency, resolution ahead on both energy definitions, and the latency
difference, $-0.0245$, is almost identical to VisDrone's $-0.0248$. None survives Holm
correction, so H2 remains unconfirmed on this dataset.

The reason is now more specific than "insufficient statistical resolution". The comparable
intervals are $0.26$\,ms, $0.081$\,J and $0.006$\,J, against $1.76$\,ms and $0.28$\,J on
VisDrone: on UAVDT the arms occupy largely disjoint regions of both cost axes. The
condition table shows why. At $4.88$\,ms the resolution arm's 640 point draws $0.277$\,J
while the capacity arm's 640 point draws $0.442$\,J at $4.90$\,ms, $60\%$ more energy at
the same latency, so the arms separate along the energy axis as soon as they are matched
on latency. That separation is reported as a finding rather than as a failure to measure.

## H4. Outstanding

- Resolved: the dropped R640 condition was an arm-definition error, not missing data
  (see above). The manuscript's UAVDT tables are updated with the figures in this
  amendment.
