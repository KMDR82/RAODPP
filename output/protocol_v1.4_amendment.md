# RAOD++: Protocol Amendment v1.4

**Date:** 2026-08-15
**Supersedes:** §3 of the U-Paste design specification
**Made:** during enrichment construction, **before any E1–E5 training run.**

---

## A16. Cross-modal gate: from "CLIP must approve" to "reject a confident contradiction"

### What was specified, and why it failed

The design spec accepted a gallery crop only when CLIP's text-predicted class equalled the
proposer's class. Measured acceptance on the gallery (`figdata/gallery_gate.csv`):

| class | crops | equality acceptance |
|---|---|---|
| motor | 3,003 | **0.039** |
| bicycle | 142 | 0.120 |
| awning-tricycle | 198 | 0.126 |
| car | 27,747 | 0.593 |

The rule asked CLIP to out-classify the detector on 224-px upsampled aerial crops. It
cannot: the dominant disagreements are car↔van, car↔people and motor↔tricycle, i.e. exactly
the fine-grained vehicle distinctions that are hard from above. The equality rule would
have left ~117 motor crops in the gallery against 12,139 motor queries, starving retrieval
for the classes where it is most valuable.

### Validation against ground truth

Because query crops come from the training split, their proposer labels can be checked
against GT (`figdata/gate_rule_calibration.csv`, seed 42, 103,760 crops with a GT match):

| rule | kept | precision of kept | gain |
|---|---|---|---|
| no gate | 1.000 | 0.8528 | - |
| equality | 0.403 | 0.8945 | +0.0418 |
| contradiction m ≥ 0.005 | 0.676 | 0.8749 | +0.0221 |
| **contradiction m ≥ 0.01** | **0.824** | **0.8669** | **+0.0141** |
| contradiction m ≥ 0.02 | 0.962 | 0.8585 | +0.0058 |

Every rule trades roughly four correct labels for each wrong one removed, so CLIP's veto is
only weakly informative. Volume loss is nevertheless affordable on the query side: ~127k
candidate queries per seed against a paste budget of ~32k.

### Frozen rule

A gallery crop is **rejected only when CLIP both disagrees with the proposer and is
confident about it**: `text_class != proposer_class AND text_margin >= 0.01`. Everything
else is kept.

At m = 0.01 no class is starved, the retained share is 61–90% for every class
(motor 1,826; bicycle 96; awning-tricycle 128), while label purity on the validated proxy
rises by 1.4 points.

### Reported honestly

The manuscript states that the gate is a weak filter, quantifies the trade (≈4 correct
labels lost per wrong label removed), and reports that the stricter equality rule was
measured and rejected because it starved the rare classes. The ablation row "E5 − gate"
therefore measures a deliberately conservative component; if it shows no benefit, that is
reported as a null result, per protocol §4.3.

### Caveat

The calibration set is query crops (uncertainty band), while the gate is applied to gallery
crops (conf ≥ 0.25). The distributions differ; the transfer of the threshold across them is
an assumption, stated in the limitations section rather than hidden.

---

## A17. Unchanged

All placement rules, the paste budget P = 5, similarity-weighted sampling, the offline
enrichment with unchanged image count, and the E1–E5 mapping stand as specified.
