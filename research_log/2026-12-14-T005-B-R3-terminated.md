# Research log — T005-B-R3 terminated (2026-12-14)

## Outcome

- Run id **`T005-B-image-build-R3`** consumed then **terminated** for exceeding the authorized **7200 s** runtime ceiling (~2h 12m elapsed).
- Modal app `ap-XYEkX2uPHV4BlQGX7H2MMG` (`routerinterp-huginn-gpu`) stopped remotely; local client PIDs killed.
- **No image ID.** FA3 hopper wheel still compiling at stop. xLLM / post-validate / H100 smoke **not started**.
- Volumes + checkpoint preserved. Smoke authorization untouched.

## Expenditure

| | USD |
| --- | ---: |
| Campaign | 15.00 |
| App ledger consumed | **8.80** |
| Remaining (ledger) | **~6.20** |
| Platform billed before R3 | 3.21 |
| Platform billed after stop | **5.14** |
| Platform delta | **+1.93** (ephemeral apps; volumes unchanged 71.82) |

## Runtime safeguard failure (root cause)

`execute_image_build` calls `modal.Image.build()` inside `app.run()` without applying `ResourceSpec.max_runtime_seconds` as a Function `timeout` or client watchdog. The 7200 s value is an authorization/planning envelope (`IMAGE_BUILD_ESTIMATE_ONLY`); it does not kill image construction.

## FA3 compile configuration (as authorized)

- gcc-13/g++-13, CUDA 12.8, `TORCH_CUDA_ARCH_LIST=9.0`, `FLASH_ATTENTION_FORCE_BUILD=TRUE`
- `MAX_JOBS=4`, `NVCC_THREADS=4`
- Planning ResourceSpec 8 CPU / 32 GiB **not bound** to Modal image builders

## Status

Stopped for research-lead audit. Do not rebuild/retry/smoke/T006 without new authorization.
Evidence: `execution_records/t005b/06_image_build_r3.json`.
