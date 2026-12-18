# T011-R2-B — STOP for independent extraction audit

**Remote HEAD:** `530dab15fb1d9b00b5a4df00be05b30145855cce`  
**Pushed commits:** `e0dce79` (authorize + reconciliation), `530dab1` (extraction archive)

## Evidence checklist (on GitHub at HEAD)

| Requirement | Location | Status |
|-------------|----------|--------|
| Complete activation hashes (120/session) | `retrieve.json` → `sessions.*.integrity.binding.activation_hashes` | present |
| Observed runtime metadata | `retrieve.json` bindings + `live_acceptance_a7.json` | L40S / 2.6.0+cu124 / CUDA 12.4 / Path-C |
| Independent container identities | distinct `container_id` + `model_init_id` per session | verified |
| Immutable artifact locations | Modal volume `routerinterp-models` paths under `t011_r2/ap-LsK2EjM5lqXNLPb3Jz3zK1/...`; git evidence under `execution_records/t011_r2/paired_extraction/` | recorded |
| Billing evidence | `billing_post_run.json`, `budget_reconciliation.json`, `billing_raw/` | present |
| Verified termination | `monitor.json` → `stop_evidence.state=STOPPED`, `verified_termination=true` | present |

## Recoverability (no further GPU run)

- **Local:** `execution_records/t011_r2/paired_extraction/activations/` (gitignored tensors; 120 `.npy` each; spot SHA-256 matches checkpoint hashes). See `recoverability.json`.
- **Remote:** same trees on Modal volume `routerinterp-models` at launch-scoped remotes; re-download via `modal volume get` / `command retrieve --state-path ...` (CPU/network only).

## $12.191959 clarification

**T011-family only** (unique Modal `object_id` rows whose descriptions match T011-R1/R2 markers).  
**Not** all-workspace lifetime Modal spend. All-workspace unique total at reconciliation was informational **$34.791105** and is not the $30 gate basis.

## Not done (blocked)

analyze · closeout · relaunch · T012
