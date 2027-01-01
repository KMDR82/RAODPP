# RAOD++: Protocol Amendment v2.7

**Date:** 2026-12-15
**Scope:** the definition of the capacity arm, and every analysis change that followed from
correcting it.
**Written retrospectively.** The changes recorded here were made between October and
December 2026, while the manuscript was being revised, and were not documented in a
protocol amendment at the time. That omission is itself recorded here rather than repaired
silently. Each change below carries its own date where the working tree or the manuscript
fixes one.
**Status of every change in this document: made after the results had been seen.** None of
it is pre-registered, and the manuscript says so in Section 7.

---

## J1. The arm named "capacity" varied two factors

The capacity arm as built under v2.0 §B3 and used in v2.1 and v2.2 consisted of S640, S960
and S1280: the small model at three input sizes. It therefore varied **model capacity and
input resolution at the same time**, while the arm it was compared against, the resolution
arm, varied only input resolution. A comparison between them does not isolate the factor
either arm is named for.

This was noticed in October 2026, while the results were being written up, not while the
grid was being designed. The confound is visible in the arm definition itself and required
no new measurement to see.

Its consequence was not cosmetic. Under the mixed arm the latency comparison read
$-0.0216$ (capacity ahead), and the paper's headline was that the answer depends on which
resource is scarce: milliseconds favour capacity, joules favour resolution. That headline
rested on an arm whose advantage came, in part, from the resolution scaling inside it.

## J2. The arm was rebuilt at fixed resolution

The corrected capacity arm holds the input at 640 pixels and varies only the model:
**E0 (n@640), S640 (s@640), M640 (m@640), L640 (l@640)**. M640 and L640 did not exist and
were trained for this purpose, three seeds each, under the training configuration frozen in
v2.0 §B3 with no other change.

The mixed arm is not discarded. It is reported in its own section of the manuscript as
`capacity_mixed`, because the contrast between a confounded arm and an isolated one is a
result in its own right and is the paper's clearest demonstration of why the cost axis has
to be measured rather than assumed.

**Effect on the result.** With the capacity axis isolated, the resolution arm leads on
every axis tested, including latency:

| axis | mixed arm (v2.2) | isolated arm (this amendment) |
|---|---|---|
| latency | $-0.0216$, capacity ahead | $+0.0386$, resolution ahead |
| energy (total) | $+0.0371$, resolution ahead | $+0.0550$, resolution ahead |
| energy (marginal) | not computed | $+0.0582$, resolution ahead |

The latency direction reverses. The energy direction does not, and its magnitude grows.

## J3. What this does to H2

**H2, as pre-registered in v2.1 §C4, was a two-directional claim:** at a fixed energy
budget resolution yields the larger gain, and at a fixed latency budget it does not. The
success criterion in §C4.4 required both directions to replicate.

Correcting the arm reversed the latency direction. **H2 in the form it was registered is
therefore not confirmed**, and cannot be, because one of the two directions it predicted
was an artefact of the arm definition rather than a property of the hardware.

What replaces it is a stronger claim in substance and a weaker one in evidential standing:
under measured cost, resolution leads capacity on latency, on total energy and on marginal
energy. That claim is **exploratory**. It emerged from a corrected design after the results
were seen, and the manuscript reports it as a confirmatory re-analysis rather than as a
pre-registered result (Section 7, Limitations).

The four comparisons in the manuscript's iso-cost table keep the *structure* fixed in v2.1
§C4: the same two arms against resolution, the same two cost axes, Holm over four, and the
0.005 practical floor from v1.1. What changed after the results were seen is the membership
of one arm. The table's caption states this rather than leaving a reader to find it in
Section 7.

## J4. UAVDT gained an isolated capacity arm

On UAVDT the capacity arm available at pre-registration time was the mixed one (S640, S960),
which is why v2.4 reports two comparisons against it. When the resolution arm's 640
condition was restored to the arm definition (the synchronisation defect recorded in v2.6
§H3), R640 and S640 became comparable at a fixed 640 pixels, so an isolated capacity arm
exists on this dataset too, with two measured points.

Those rows are **exploratory and added after the results were seen**. The two pre-registered
UAVDT rows continue to compare against the mixed path, and the manuscript labels them as
such, so the pre-registered and the added comparisons are not mixed in one column.

## J5. The multiplicity correction was recomputed

The Holm-corrected values in the manuscript's iso-cost table were computed once by hand and
were never recomputed when the arms changed. Checking them against the analysis output
showed that two of the four were the raw paired-$t$ values and one matched neither the raw
nor any corrected value.

The cause is structural: `scripts/iso_analysis.py` printed its $p$-values and discarded
them, so nothing downstream could recompute the correction. The fix is also structural.
`scripts/iso_analysis.py` now persists a comparison record per dataset and axis
(`output/figdata/iso_{dataset}_{cost}_comparison.csv`), and `scripts/holm_table.py` reads
those records, applies Holm over the pre-registered set fixed in this protocol and prints
the table rows. The corrected values are 0.0254, 0.0002, 0.0254 and 0.0046.

The pre-registered set is written into `holm_table.py` as a constant so that it cannot be
enlarged to make something significant. Comparisons outside it print without a corrected
$p$-value under an "exploratory" rule in the table.

## J6. An interpolation-free check was added

The iso-cost comparison interpolates between measured conditions, so a reader may ask how
much of the result the interpolation carries. A section was added that answers the question
without any curve: it lists pairs of configurations where one is **both more accurate and
cheaper** than the other, which requires no grid, no interpolation and no statistical model.
Fifteen such pairs exist on VisDrone, and the ordering they give is the same as the
interpolated comparison's.

Added after the results were seen. Source: `scripts/dominance_table.py`, writing
`output/figdata/dominance_{dataset}.csv`.

## J7. Per-seed measurements were published

The manuscript's tables report means over seeds. An appendix was added carrying all forty
per-seed measurements behind them, so that every aggregate in the paper can be recomputed
from the paper itself. Source: `scripts/per_seed_table.py`.

## J8. Cohen's d was removed

The statistics plan frozen in v1.1 §A1 specified Cohen's d (paired) alongside Cliff's delta
as the effect size. Computed on the final comparisons it produced values ranging from 0.2 to
88 across the four pre-registered rows, because the denominator is a standard deviation
estimated from three paired differences and is in some comparisons very small.

An effect size whose value is dominated by the instability of its own denominator reports
the sample size, not the effect. Cohen's d is therefore **not reported**, the omission and
its reason are stated in the methods, and the difference is expressed instead as a multiple
of the 0.005 practical floor fixed in v1.1, a scale the paper measures directly.

This departs from a pre-registered element of the analysis plan. It is recorded here as a
departure rather than presented as the original intent.

## J9. Why these changes are not outcome-driven

Every change in this document was made after the results were seen, which is the weakest
position a methodological change can be in. Two things are offered against it, and neither
is an argument that the ordering does not matter.

First, the correction in J1 and J2 worked against the paper that had already been written.
It invalidated the pre-registered form of H2, removed the "it depends which resource is
scarce" headline that the draft was built around, and required the abstract, the highlights,
five sections and nine figures to be rewritten. A correction made to flatter a result does
not usually cost that much.

Second, the corrections are checkable without trusting the authors. The mixed arm is
reported alongside the isolated one, so a reader can compare them. The dominance pairs in J6
need no model. The per-seed measurements in J7 allow every aggregate to be recomputed. The
multiplicity correction in J5 is now produced by a script from a stored file rather than
typed.

## J10. Unchanged

Splits and their hashes, evaluation on the frozen validation split only, the training
configuration of v2.0 §B3, the cost-measurement protocol of v2.5 (idle power sampled before
every session, median of three batch-one passes on an idle GPU), the paired test, the
bootstrap interval, the Holm procedure, the 0.005 practical floor, and the rule that no
number in the manuscript is typed by hand.
