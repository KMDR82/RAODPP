# RAOD++: Protocol Amendment v1.3

**Date:** 2026-08-15
**Supersedes:** the retrieval section of v1.2
**Made:** after retrieval calibration on the E0 baseline, **before any E1–E5 comparison.**
All changes are driven by measurements in `output/figdata/`.

---

## A11. Embedding centering (new)

CLIP embeddings of small, low-resolution aerial crops occupy a narrow cone: measured mean
cosine similarity between *random* query–gallery pairs was 0.798, against 0.946 for the
retrieved top-1. The two distributions overlap heavily (random p95 = 0.903, matched
p5 = 0.896), which suppresses discrimination exactly where the gallery is thin.

**Frozen rule:** every embedding is centered by subtracting a single mean vector and then
re-normalised to unit length. The mean is computed **from the gallery only**, saved once to
`dataset/embeddings/center_vector.npy`, and applied unchanged to every query set, every
seed and every experiment. Gallery-only centering keeps the transform independent of which
seed produced the queries, so runs stay comparable.

Measured effect (seed 42, k=5):

| variant | micro | macro | bicycle | awning-tricycle | random-pair sim |
|---|---|---|---|---|---|
| uncentered | 0.8616 | 0.5819 | 0.2903 | 0.2950 | 0.798 |
| **gallery mean** | **0.8670** | **0.6214** | **0.3594** | **0.3509** | ~0.000 |
| query+gallery mean | 0.8656 | 0.6192 | 0.3573 | 0.3478 | ~0.000 |

Micro accuracy barely moves; the macro average and the tail classes gain 4–7 points, and
separation between matched and random pairs rises from 0.148 to 0.709.

---

## A12. Retrieval quality metric: corrected baseline

`consistency@k` is the share of queries for which at least one of the k retrieved gallery
crops carries the same predicted class as the query. Both labels are *predicted*, never
ground truth (queries come from the uncertainty band by construction, gallery labels from a
detector used as a region proposer), so the metric is a **lower bound** on semantic
agreement and the manuscript says so.

**Correction to v1.2 reporting.** A single marginal baseline (Σp², measured 0.3881) was
initially used to judge every class. That is wrong: it answers "would two random crops share
a class", not "would a random neighbour match *this* class". The per-class chance level is
1 − (1 − p_c)^k for gallery share p_c. Reported per class from now on:

| class | gallery share | chance@5 | measured | ratio |
|---|---|---|---|---|
| bicycle | 0.003 | 0.015 | 0.357 | 23.8× |
| awning-tricycle | 0.004 | 0.021 | 0.348 | 16.6× |
| tricycle | 0.007 | 0.035 | 0.478 | 13.5× |
| people | 0.018 | 0.087 | 0.483 | 5.6× |
| truck | 0.040 | 0.183 | 0.627 | 3.4× |
| bus | 0.041 | 0.190 | 0.653 | 3.4× |
| motor | 0.064 | 0.281 | 0.740 | 2.6× |
| van | 0.063 | 0.277 | 0.578 | 2.1× |
| pedestrian | 0.171 | 0.607 | 0.942 | 1.6× |
| car | 0.589 | 0.988 | 0.987 | 1.0× |

The pattern matters for the paper's argument: retrieval carries the most information
exactly where the detector is weakest, and none at all for the head class, where it is not
needed. Both halves of that sentence are reported.

---

## A13. Gallery decision

**VisDrone2019-DET test-dev remains the primary gallery** (images only; labels deleted at
extraction and asserted absent; never evaluated on). The tail-class concern raised by raw
consistency numbers was an artefact of the wrong baseline plus the uncentered space; after
A11 and A12 the tail is where retrieval performs best relative to chance.

The COCO unlabeled pool stays an **ablation axis**, not a replacement, and additionally
motivates a tail-augmentation variant: enlarging the gallery for rare classes is reported
as an ablation row rather than folded silently into the main setup.

---

## A14. Defect log

`scripts/retrieve.py` created a zero-filled memory-mapped `.npy` before embedding began and
only wrote the progress marker afterwards. A crash during the first block therefore left a
file that the cache check accepted as complete, producing all-zero embeddings for seeds 42
and 123 and a degenerate retrieval (every query returned gallery id 9). Fixed by writing
the progress marker at creation time; the two affected files were detected by a norm check,
deleted and recomputed. Any future embedding file is verified with a norm check before use.

---

## A15. Unchanged

Splits and hashes, evaluation on the frozen val split only, the E0–E5 matrix, the equal
+20-epoch budget, 10 seeds, paired t-test with Wilcoxon confirmation and Holm correction,
precision-calibrated class-adaptive τ (v1.2 A5), seed-matched crop sets (v1.2 A6), and the
no-hand-typed-numbers rule.
