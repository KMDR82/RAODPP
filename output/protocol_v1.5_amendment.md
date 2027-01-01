# RAOD++: Protocol Amendment v1.5

**Date:** 2026-08-16
**Supersedes:** the U-Paste design specification (§2, §6) and v1.2 A6
**Made:** after enrichment construction, **before any E1–E5 comparison was available.**
At the time of writing only E1 had run (2 seeds), which by design carries no treatment
information.

---

## A18. U-Paste: frozen parameters

| parameter | value | rationale |
|---|---|---|
| paste budget per image | 5 candidates, weighted sampling | ablated over {2, 5, 10} |
| context margin α | 0.20 | retrieval only; **not** transferred when pasting |
| paste region | object box only (tight) | the margin drags gallery background into the scene |
| anchor | a same-class instance already in the image | places objects on plausible surfaces |
| scale source | the anchor's box, ±15% jitter | nearby same-class objects share scale in aerial views |
| placement radius | 0.8–2.0 anchor diagonals | keeps the paste in the anchor's local context |
| max upscaling | 1.5× the gallery object's original box | avoids blurred, upsampled pastes |
| min source object | 16 px shorter side | direct blur control |
| surface check | candidate patch vs the **median of four background patches** around the anchor | see A21 |
| seam check | crop border mean vs target background, tolerance 35 | rejects grass-on-dirt style transfers |
| feather | 8% of the paste's shorter side | scales with the paste |
| gate | reject only a confident contradiction, margin ≥ 0.01 | protocol v1.4 A16 |

Measured on seed 42: 30,112 candidates → 9,331 pastes (31%). Rejections: blur 8,653,
upscale 5,800, seam 3,693, no anchor 1,820, gate 513, no space 568, size 247. Added
instances are ~2.7% of the 343,197 existing boxes.

---

## A19. Visual audit and residual artefacts

Seven rounds of visual inspection were run before any treatment training. Rounds 1–2
exposed pastes on rooftops and blurred upsampled blobs; rounds 3–5 exposed rectangular
collage windows caused by transferring the context margin; rounds 6–7 removed the
remaining blur. Sample images from every round are kept under `fig/upaste_samples_*`.

**Residual artefacts are not claimed to be zero.** A minority of pastes still show a faint
seam, typically near buildings where the surface changes abruptly. The manuscript states
this plainly. The claim it protects is not "the pastes are invisible" but "any benefit is
not an artefact effect", and that claim is carried by the control design:

> E3 uses the identical placement engine, budget, scale rules, filters and therefore the
> identical artefact profile, and differs from E4/E5 **only** in how the neighbour is
> chosen. Any E5 − E3 difference cannot be attributed to compositing artefacts.

---

## A20. E3 redefined: size-matched random selection

Uniform random sampling over the whole gallery produced systematically fewer surviving
pastes than kNN (6,910 vs ~9,300), because random crops fail the blur and upscale filters
more often, while kNN neighbours resemble the query in size as well as semantics. That
asymmetry would confound E5 − E3 with a volume difference.

E3 therefore samples uniformly from gallery crops whose shorter side is ≥ 16 px, i.e. the
subset that could pass the same filters. The control remains random in *semantics*, which
is the variable under test, and is matched in *scale*, which is not. This is reported in
the manuscript rather than described simply as "random".

---

## A21. Defect log (second batch)

1. **Surface reference contaminated by the anchor.** `surface_ok` compared the candidate
   location against a patch centred on the anchor, i.e. against the anchor *object* rather
   than its background. Fixed by taking the median statistics of four patches offset
   around the anchor. This removed the rooftop and wall placements.
2. **Seam check aborted a candidate instead of retrying.** The check is position-dependent;
   failing once caused the candidate to be dropped. Fixed to try other positions in the
   annulus and count `seam` only when all attempts fail.
3. **Script synchronisation errors.** Two rebuilds ran with a stale script because file
   transfers silently failed. From this point every delivered file is verified by MD5 and
   token count before execution.

---

## A22. Treatment training settings

Early stopping is **disabled** (`patience=0`) for E1–E5 so that every condition sees
exactly 20 epochs from the same E0 checkpoint. E0 itself used `patience=30` and converged
between epochs 133 and 178, which is why E1 is expected to be flat: the extra budget has
nothing left to extract. First evidence (seed 42): E0 mAP50-95 = 0.1866 → E1 = 0.1845.

Evaluation always uses the original `visdrone_raodpp.yaml` with `split="val"`. Enriched
images never enter evaluation.

---

## A23. Declared asymmetry between conditions

E2 adds ~2,200 pseudo-label instances per seed while E3–E5 add ~7,000–9,300 pasted
instances. The epoch budget is equal; the number of added instances is not, and cannot be
made equal without distorting one of the conditions. This is stated in the results section
so the comparison is read correctly.
