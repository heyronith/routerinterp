# Scientific intervention gates (IPR-02 / IPR-03)

Locked Path-C runtime and batch-size-one policy remain in force.

## Measurement language

- **Route-mediated effects** refer to routing in the **recurrent core**, not coda-only or prelude-only routing.
- The **deterministic numerical floor** from repeated B=1 forwards is an instrumentation repeatability bound. It is **not** a scientific null distribution for H1–H3.

## Mandatory gates before scientific intervention execution

| Gate | Requirement |
| --- | --- |
| P2-F1 | Expert-targeted representation positive control (IPR-02 / IPR-03-F4) |
| P2-F2 | BF16 realization archive + pre-registered realized/requested ≥0.95 and cosine ≥0.95 |
| F-N2 lock | Hash-bound `execution_records/ipr_03_r1/fn2_lock.json` loaded by analysis code |
| Path C | Locked numerical policy |
| Batch size | B=1 / row 0 until batched invariance is separately validated |
| F8 | Target-hardware projected runtime ≤50% of function timeout; checkpoints; monitor failure archive |

## P2-F1 / P2-F2 acceptance (binding)

As stated in `reviews/IPR-02.md` and `reviews/IPR-03.md` Section A:

- **P2-F1:** Expert-targeted direction on discovery/engineering prompts; ≥8 prompts; ≥3 doses; effect on expert-*e* mass exceeds ≥32 isotropic controls matched on **realized** norm; prompt-clustered 95% CI excludes 0. Report reinjection survival, B−C, D−A, and interaction.
- **P2-F2:** Archive realized ‖δ‖ and cosine with intended direction for every intervention. Pre-register minimum dose with realized/requested ≥ 0.95 and cosine ≥ 0.95. Match all controls on realized δ.

Executable preparation (not T013 science): `src/routerinterp/representations/ipr03_r1/engineering_gates.py`; Modal stubs under `modal_jobs/ipr03_r1_gpu_engineering.py` (auth off).

Natural-value patching (IPR-03-F11 advisory) is prepared as an additional intervention control alongside additive steering.

T009-A, T009-A-R1, T009-B, T009-B-R1, and the T009 construct-selection amendment do not execute scientific interventions. These gates are unchanged.
