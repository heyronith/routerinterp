# T005-B-R4 — Authorized Remote Execution (evidence)

## Authorization

| Field | Value |
|-------|-------|
| Approved commit | `daa7f3ee6a3fa7e5918f4e9010c1be009f38d806` |
| Run ID | `T005-B-image-build-R4` |
| Max budget | **$4.25055** (consumed at launch) |
| Aggregate ceiling | 7200 s |
| Retries | **None** (exact once) |

## Outcome

**Status: `failed_local_client_disconnect`**

| Item | Result |
|------|--------|
| App ID | `ap-w2kdvI0QCi3Xwq19B5XIwH` |
| Created → stopped | 2026-12-13 22:46:17 → 22:49:17 CST (~180 s) |
| Stop reason | Ephemeral app stopped: local client disconnected |
| Ceiling / cancel | Not reached / not invoked |
| Final image ID | **null** |
| Partial image | `im-e6X9x4wVMKCDl18lsA9X05` (early COPY only) |
| FA3 / xLLM / wheels / deps | Not reached / absent |
| Volumes + checkpoint | **Preserved** (`routerinterp-models/moe_huginn/500b`) |
| GPU smoke / T006 | **Not started** |

## Billing

| Metric | Value |
|--------|-------|
| Ledger after | **$13.0473914** (includes R4 $4.25055) |
| Campaign cap (prepared) | $18 |
| Smoke reserve | $4 untouched |
| R3 holdback | $0.4766896 |
| Platform billed before (R3-after baseline) | $5.14 |
| Platform billed after | $5.06 |
| R4 app metered (hourly report) | **$0.00001152** |

## Attempt 0 (non-consuming)

Dirty working tree from premature `execution_records/t005b/r4/` write; `require_verified_git_sha` refused. Runtime moved to `/tmp/t005b_r4_runtime/`; relaunched once under clean tree.

## Evidence paths

- `execution_records/t005b/SUMMARY_R4.json`
- `execution_records/t005b/07_image_build_r4.json`
- `execution_records/t005b/r4/` (logs, monitor, billing, volumes, ledger)
- `research_log/2026-12-13-T005-B-R4-EXEC.md`

## Stop

Independent audit. No automatic retry, smoke, or T006.
