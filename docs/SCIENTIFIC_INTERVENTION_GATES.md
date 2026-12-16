# Scientific intervention gates (IPR-02 / T009-A)

Locked Path-C runtime and batch-size-one policy remain in force.

## Measurement language

- **Route-mediated effects** refer to routing in the **recurrent core**, not coda-only or prelude-only routing.
- The **deterministic numerical floor** from repeated B=1 forwards is an instrumentation repeatability bound. It is **not** a scientific null distribution for H1–H3.

## Mandatory gates before scientific intervention execution

| Gate | Requirement |
| --- | --- |
| P2-F1 | Must be satisfied before any scientific intervention execution |
| P2-F2 | Must be satisfied before any scientific intervention execution |
| Path C | Locked numerical policy |
| Batch size | B=1 / row 0 until batched invariance is separately validated |

T009-A, T009-A-R1, T009-B, T009-B-R1, and the T009 construct-selection amendment do not execute scientific interventions. These gates are unchanged.

P2-F1 and P2-F2 acceptance criteria are those in the archived IPR-02 review.
