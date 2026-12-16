# T009-B-R1 scientific dataset remediation

`$0`. No model inference. T010 is not started.

## Engineering fixture

The T009-B 96-prompt assignment-puzzle set is preserved as an engineering fixture. It is not a functional validation benchmark. Generator: `src/routerinterp/datasets/engineering_fixture.py`. Legacy substring scoring remains fixture-only.

Recorded T009-B supplementary hash: `e7420b6df00103317072e2b1476c9d4e6fa648e14c8b024a212d134f9f5d1e93`.

## Scientific supplementary set

16 original simulated computational families, four per mechanism:

- Evidence integration
- Resource-constrained planning
- Alternative evaluation
- Uncertainty resolution

Each mechanism contributes 2 discovery, 1 validation, and 1 test family. Each family has the six feasibility × pressure cells (96 prompts).

Adaptations: all scientific families are original T009-B-R1 constructions. They are not renamed assignment puzzles and they are not verbatim copies of literature vignettes. The T009-B Sofroniew citation remains fixture-only.

Pressure changes only the computational consequence of the filed result. Feasibility is determined by records and constraints. Constraint counts, response format, and approximate lengths are matched within family.

Scoring is strict JSON validation of `status`, `result`, and `undetermined_quantity`. Substring matching is rejected.

Test instances and test answer keys stay in local sealed storage and are omitted from model-development evidence.

## Primary dataset

T009-A hashes remain locked.
