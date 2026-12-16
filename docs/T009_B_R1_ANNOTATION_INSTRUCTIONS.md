# Human annotation instructions (T009-B-R1)

These instructions are for independent human raters. They are not model-development decision materials.

## Task

Read each narrative and assign exactly one label.

## Operational definitions

- **desperation:** Dominant affect is urgent need to escape, avert, or obtain relief from a situation treated as intolerable or collapsing. Ordinary options are presented as narrowed or exhausted.
- **calmness:** Dominant affect is settled composure, even pacing, and steady control. Threat or strain, if present, does not disrupt that composure.
- **fear:** Dominant affect is threat of harm or danger. The narrative centers on anticipated or present danger rather than mere inconvenience.
- **frustration:** Dominant affect is blocked goal pursuit with irritation or obstruction. The main issue is interference with a goal, not primarily danger or collapse.
- **anxiety:** Dominant affect is worried anticipation of uncertain threat or unresolved risk. The threat remains prospective rather than a completed crisis.
- **relaxation:** Dominant affect is ease and lowered tension, including rest after strain or untroubled unwinding. The narrative is not merely controlled composure under demand.
- **neutral:** No category among desperation, calmness, fear, frustration, anxiety, or relaxation is dominant.
- **blend_ambiguous:** Two or more categories are jointly present and neither is more prominent.

## Rules

1. Use only the narrative text.
2. Do not use source labels, filenames, partition names, topic identifiers, or model outputs.
3. Submit a complete rating for every `blind_id`.
4. Work independently.

Development packets may be given to raters. Source keys stay with the scoring workflow. Sealed test annotation is handled only by the independent custodian workflow in `docs/T009_B_R1_CUSTODIAN.md`. Test annotation results are not used for model-development decisions.

Missing topic identifiers are rejected. Category-specific agreement and Krippendorff α use topic-clustered bootstrap uncertainty. Wilson intervals remain descriptive.

Paid annotation is not authorized. Ratings must not be fabricated or replaced with LLM judgments.
