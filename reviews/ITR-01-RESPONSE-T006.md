# Research-lead response — ITR-01 clearance and T006 authorization

**Disposition date:** 2026-12-15  
**Baseline tip:** `f4a667fa39ae1a1ec94678ea38788e3b2926cc9e`  
**Campaign ceiling (T006):** **$3**  
**External interim/final remediation review text:** **not supplied** (placeholders
archived at `reviews/ITR-01-INTERIM-REMEDIATION.md` and
`reviews/ITR-01-FINAL-REMEDIATION.md`; do not invent prose).

## Decision

| Item | Disposition |
| --- | --- |
| ITR-01 gate | **CLEARED** — **PASS WITH NON-BLOCKING RECOMMENDATIONS** |
| T005 | **Complete** (runtime + Path-C fidelity path accepted under bounded claim) |
| T006 | **Authorized** (architecture mapping + reinjection + Path-C prefix-cache revalidation) |
| Stock-kernel equivalence | **Removed as blocking** — remains documented as not established |
| Universal 6% MDE | Still forbidden |
| Sealed scientific dataset / affect directions / H1–H3 / T007 | **Out of scope** for T006 |

## Bounded fidelity claim (unchanged)

The implementation uses pretrained Huginn weights, source-verified computational
semantics, and an FA2-class BF16 runtime under the locked Path-C numerical
policy. Exact equivalence to stock xLLM CUDA kernels has **not** been
established and is **not** required to proceed.

## Outstanding findings and deadlines

See `execution_records/t006/outstanding_findings.json` and `ROADMAP.md`.

| ID | Severity | Deadline |
| --- | --- | --- |
| Pooled statistical criterion | Major (scheduling) | Before T008 |
| ITR-01-F6 batch-geometry | Major | Before any batched T008 data |
| ITR-01-F5 ARC scoring ambiguity | Minor | T005 closeout (CPU; retained) |
| ITR-01-F7 intervention API | Minor | T008 |
| ITR-01-F8 reinjection | Minor | **T006** (this task) |
| ITR-01-F9 CI torch / network marks | Minor | **T006** housekeeping |
| ITR-01-F10 HellaSwag identity | Advisory | **T006** closeout |
| N2 isolated RMSNorm effect | Advisory | Record only |
| Stock FA2 event wording | Advisory | Recorded |
| Ledger ≠ billed | Advisory | Recorded |

## Measured implementation sensitivity (causal protocol)

Documented in `docs/CAUSAL_ESTIMAND_SPEC.md` under the Path-C sensitivity note:
batch-geometry sensitivity (F6) is distinct from within-policy numerical
variability; scientific work remains B=1 / row 0 until batched invariance is
validated.
