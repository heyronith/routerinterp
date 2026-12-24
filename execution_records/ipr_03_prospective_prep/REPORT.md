# IPR-03 prospective P2-F1/P2-F2 evaluation preparation

Baseline: `f61ef9c736e9c3844a4a1eec5bf2e35f0f3f86f5`.

Calibration is scientifically accepted. The original BF16
FlashAttention policy is retained. Paid execution remains disabled.
T013 was not started. The sealed test was not accessed. Original
negative results are preserved.

## Frozen inputs

Direction SHA-256: `4dad340cecfea858075426929631bd87d7b31cea35e6c0d21a5067f44ba8fe1e`.
Doses: `[0.6, 1.125, 2.0]`.
Isotropic controls: 32.
Fidelity thresholds remain 0.95 / 0.95.

## Power and topic feasibility

Joint three-dose power at 48 independent topics, independence: 0.699.
Joint three-dose power at 64 independent topics, independence: 0.878.
Discovery unique canonical topics: 60.
Unused unique topics after construction/calibration separation: 0.
Sixty-four independent evaluation topics would meet the joint independence power target, but the discovery partition contains only 60 unique canonical topic groups. Construction already used records from every discovery topic, and calibration prompts cannot be reused. Expanding to 64 independent evaluation topics is therefore infeasible without breaking prospective separation. The locked evaluation remains 48 unique topics.

## Proposed expenditure

Projected GPU cost $11.7636; timeout reservation $33.4052 (modal_function_timeout_plus_startup_and_scaledown); proposed ceiling $33.41.

The methodology amendment is proposed for independent external
reviewer approval. Stop for that review.
