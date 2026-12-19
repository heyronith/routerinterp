# T011-R2 — Scientific Closeout

- Baseline: `027672fc439e5757a510421856e9ff95da2bfe91`
- Research-lead scientific verdict: **PASS**
- Budget for this closeout: **$0** (no additional compute, GPU, or permutation rerun)
- `CPU_ANALYSIS_AUTHORIZED`: False · `GPU_EXECUTION_AUTHORIZED`: False
- T012: **not started**

## Verdict scope

This PASS covers **representation reproducibility** under the frozen T011-R2
gates on genuine Path-C paired activations. It does **not** establish affect
specificity or causal validity. See `CLAIM_BOUNDARIES.md` /
`claim_boundaries.json`.

## Acceptance (artifact-bound)

Source (preserved in place, not rewritten):
`../cpu_analysis_authorized_run/retrieved/analyze.json`

| Gate | Decision | Headline statistic |
|------|----------|--------------------|
| Activation (hist↔A, hist↔B, A↔B) | pass | overall median cosine = 1.0; CI95 [1.0, 1.0]; N_BOOTSTRAP=2000 |
| Direction (identical-sample pairwise) | pass | median-across-contrasts = 1.0 for each pair |
| Projection (tie-aware Spearman) | pass | median-across-contrasts = 1.0; threshold 0.90 |
| Session probe | pass | OOF AUROC = 0.5; CI95 [0.5, 0.5] (session-indistinguishable) |
| **Unified** | **pass** | every component pass |

Provenance seals:

- Extraction execution SHA: `e0dce79d2adc358718cf2c64917d5ea9e448811c`
- Analysis implementation SHA: `38897068047e0f36d1519cdb5446e1406c842689` (differs)
- `analyze.json` SHA-256: `4d6181f28b6b48b9b8a6894a18aa5172237db02d59c624a645346aec304ff073`
- Genuine retrieved activations: true · synthetic: false · N_BOOTSTRAP: 2000

Machine-readable extract: `acceptance_summary.json`.

## Expenditure reconciliation

Measured Modal object_id billing only (no caller-supplied USD estimates):

| Item | App / run_id | Measured USD |
|------|--------------|-------------:|
| Failed CPU attempt (torch startup) | `ap-tCVxIGt0XEBGrO7SS76tQz` | 0.000352 |
| Authorized CPU success | `ap-rRozoEszhwKepVBlPBFW3J` | 0.017622 |
| **CPU attempts total** | | **0.017974** |
| Paired Path-C extraction (ledger) | `T011-R2-B-paired-path-c-extraction` | 0.238578 |

Within ceilings: CPU envelope $2.50; T011-R2 $15; T011 family $30.
Details: `expenditure_reconciliation.json`.

## Corrected relaunch deviation

Documented in `RELAUNCH_DEVIATION.md` / `relaunch_deviation.json`. Attempt 1
failed before analysis (`ModuleNotFoundError: torch`); reservation released;
one owner-approved corrected relaunch after image pin + CI green produced the
accepted analysis. Not an automatic scientific retry.

## Original evidence preserved

Unmodified primary archives:

- `../cpu_analysis_authorized_run/` (success)
- `../cpu_analysis_attempt1_torch_startup_failure/` (failure)
- `../paired_extraction/` (GPU Path-C)
- Prior protocol / readiness / closeout_correction trees unchanged

## Stop

Scientific closeout complete. Do not start T012 from this task alone; T012
remains the next roadmap item under research-lead authorization. IPR-03 remains
pending after T012.
