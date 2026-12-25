# R001 — Pilot budget and reuse

**Campaign:** Functional State–Routing Feedback  
**Baseline:** `757192b268efcb27b96dabcf5f51b260d2aef567`  
**R001 expenditure:** `$0.00`  
**Subsequent pilot ceiling:** `$10.00` total, including deployment overhead, failures and outstanding reservations  
**This document authorizes no spend.**

## 1. Measured basis from the previous campaign

From archived IPR-03-A recovery records:

| Quantity | Value | Source |
| --- | --- | --- |
| GPU | L40S | campaign pins |
| Seconds per forward | `0.7621863453750004` | Path-C calibration pin |
| USD per second | `0.00071196` | measured L40S rate used by the campaign |
| Model load | `44.428648441` s | campaign pin |
| Recovery forwards | 3696 | T013–T016 closeout |
| Recovery settled spend, invocations 0000–0005 | `$4.66478213` | billing settlement itemization |
| All-in settled USD per recovery forward | about `$0.001262` | `4.66478213 / 3696` |
| Cumulative campaign spend including historical FAIL and accidental launch | `$4.71774525` | closeout |
| Outstanding reservations at closeout | `$0` | billing settlement |

A 616-forward recovery invocation settled between `$0.71398413` and `$0.860096`. Sequential timeout reservation used about `$1.50` per invocation. New projections use the more conservative of all-in measured cost and reservation peak.

## 2. Reusable components, unmodified

The following existing components can be reused without modification for a later authorized pilot, subject to audit:

| Component | Location | Reuse |
| --- | --- | --- |
| Architecture mapping and intervention window | `src/routerinterp/architecture/`, `docs/ARCHITECTURE_MAPPING.md` | yes |
| Hooks and routing capture | `src/routerinterp/instrumentation/hooks.py` | yes |
| Causal conditions A–D, clamp and replay | `src/routerinterp/instrumentation/conditions.py`, `routing_override.py` | yes |
| End-of-core capture | `src/routerinterp/representations/capture.py` | yes |
| T011 independent probes | `src/routerinterp/representations/t011/` and frozen `execution_records/t011/probes.json` | infrastructure yes; previous desperation probes are not the new appraisal readout and must be refit on new discovery families |
| Path-C GPU adapter and lifecycle | `src/routerinterp/representations/ipr03_a/`, `modal_jobs/ipr03_a_gpu.py` | yes, with paid flags remaining false until a later task |
| Fail-closed pytest isolation | T017 | yes |
| Fidelity floors cosine/norm ≥ 0.95 | IPR-03-R1 / IPR-03-A | yes |

R001 does not implement a new execution framework. Donor interchange is a scientific operator specification. Any later implementation requires its own authorized task.

## 3. Proposed staged pilot under the $10 ceiling

No stage starts without research-lead approval and user spend approval.

Planning sample used only for cost projection: 48 discovery items and 24 held-out items. No dataset was generated.

| Stage | Purpose | Forward estimate | Cost estimate | Reservation note |
| --- | --- | --- | --- | --- |
| P0 | Capability screen, discovery families only | 48 | `$0.15` all-in | one short invocation, reserve `$1.50` |
| P1 | Discovery and held-out state capture | 72 | `$0.20` | can share a later invocation if authorized |
| P2 | Identification interchange battery | 768 | `$1.10` | held-out bidirectional, same-condition, random-subspace, confound and full-state transfers |
| P3 | Specificity positive control | 192 | `$0.30` | only if P2 identification passes |
| P4 | H1–H3 routing battery, only if earlier gates pass | ≤ 1200 | `$1.70` | only after sequential approval |
| Failures / reruns | one failed invocation | — | `$1.50` reserved | counted against `$10` |
| Unallocated remainder | unused unless a later approval spends it | — | remainder | not a license to expand scope |

All-in cost uses the measured recovery rate of about `$0.001262` per forward. Pin-based compute alone is lower: `0.7621863453750004 × 0.00071196 ≈ $0.000543` per forward, plus model load and the historical 10% checkpoint overhead. Conservative settled total if every stage occurs is about `$3.45`, or about `$4.95` with one failed-invocation reserve. Sequential timeout reservations of about `$1.50` must also remain inside the `$10.00` ceiling at launch. P3 and P4 are not authorized by a successful P2 alone without research-lead approval.

If P0 capability fails, stop. Do not spend P2–P4.

## 4. What is not in this budget

- R001 itself
- sealed-test access
- confirmatory execution
- a new model
- unbounded retries

## 5. Recommendation

The `$10` ceiling is feasible for a sequential identification-first pilot if later approvals are granted. Feasibility of cost is not evidence that the construct is valid.
