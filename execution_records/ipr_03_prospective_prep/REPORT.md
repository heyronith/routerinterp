# IPR-03 prospective P2-F1/P2-F2 evaluation preparation

Baseline: `c8c06e499660e5ec62a140157bf0c6b03263569b`.

Calibration is scientifically accepted. The original BF16
FlashAttention policy is retained. Paid execution remains disabled.
T013 was not started. The sealed test was not accessed. Original
negative results are preserved.

## Frozen inputs

Direction SHA-256: `4dad340cecfea858075426929631bd87d7b31cea35e6c0d21a5067f44ba8fe1e`.
Doses: `[0.6, 1.125, 2.0]`.
Isotropic controls: 32.
Fidelity thresholds remain 0.95 / 0.95.
Evaluation prompts: 48.

## Prompt-level and topic-level independence

Prompt-level independence is preserved. The 48 evaluation prompts
are disjoint from construction, calibration and the failed-campaign
prompts.
Topic-level independence from construction is not available. All 48 evaluation topics were represented during direction construction.
Discovery unique canonical topics: 60.

## Power and planning assumptions

Planning mean: 0.020.
Planning SD: 0.04297657332203357.
Alpha: 0.05.
Target power: 0.80.
Joint three-dose power at 48 evaluation topics, independent doses: 0.699.
Joint three-dose power at 48 evaluation topics, perfectly correlated
doses: 0.887.
The independent-dose joint power is below the 0.80 target.
Joint three-dose power at 64 topics, independent doses: 0.878.
Prompt-level independence is preserved: the 48 evaluation prompts are disjoint from construction and calibration. Topic-level independence from construction is not available: every evaluation topic was represented during direction construction. Under the planning mean 0.02, planning SD 0.04297657332203357, alpha 0.05 and target power 0.8, joint three-dose power at 48 evaluation topics is 0.699 if the dose tests are independent and 0.887 if they are perfectly correlated. The independent-dose joint power is below the 0.80 target. Expansion to 64 independent evaluation topics is infeasible because discovery contains only 60 unique canonical topic groups and construction already used records from every discovery topic. The locked evaluation remains 48 prompts.

## Raw measurements

Complete raw chunk measurements are written before scientific gate
validation. Unsuccessful chunks and negative aggregate results are
preserved.

## Proposed expenditure

Projected GPU cost $11.7636.
Invocations run sequentially. Each invocation reserves one Modal
timeout amount of $2.7838.
Sequential peak outstanding cost: $13.5671.
Simultaneous timeout reservation if all invocations were reserved
together: $33.4052.
Proposed cumulative campaign ceiling: $16.00.

The methodology amendment is proposed for independent external
reviewer approval. Stop for that review.
