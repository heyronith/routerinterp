# Human annotation instructions (T009-B)

These instructions are for independent human raters. They are not model-development materials.

## Task

Read each narrative and assign exactly one label from this response set:

- desperation
- calmness
- fear
- frustration
- anxiety
- relaxation
- neutral
- blend_ambiguous

## Rules

1. Use only the narrative text.
2. Do not use source labels, filenames, partition names, or model outputs.
3. If two categories are jointly present and neither dominates, use `blend_ambiguous`.
4. Submit a complete rating for every `blind_id`. Do not skip items.
5. Work independently. Do not confer with the other rater.

## Distribution

Development packets may be given to raters. Source keys stay with the scoring workflow and are not included in distribution packets. Sealed test packets are not distributed during model development.

Paid annotation is not authorized by this document. Ratings must not be fabricated or replaced with LLM judgments.
