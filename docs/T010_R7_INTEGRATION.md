# T010-R7 remote integration validation

**Baseline:** `924f0fe7fe19e0ccd9018b3b18bbf54d5e5c5e5d`

T010-R6 reached pretrained extraction and failed because `QCEngine` opened `/configs/dataset_qc.toml`. Remote source lives under `/root/routerinterp`, so a fixed `parents[3]` root resolved to `/`. The overlay attached the Python package and did not attach `configs/`.

T010-R7 resolves the repository root from `ROUTERINTERP_ROOT` or by walking for required config files. Missing required configs fail closed. Default configurations are not substituted.

The T010 Modal image is still built from pinned image `im-9L567yuhHDNcr53kiOtBEC`. Current `routerinterp` and `modal_jobs` source are overlaid. Required runtime files are attached at `/root`:

- `pyproject.toml`
- `configs/dataset.toml`
- `configs/dataset_qc.toml`
- `configs/model.toml`
- `configs/compute.toml`
- `configs/xllm_dependencies.toml`
- `configs/gpu_constraints.txt`

The image does not attach `data/`, sealed test files, `configs/authorizations.toml`, discovery catalogs, or credentials. Discovery smoke rows are supplied in the job payload.

The CPU integration job uses that same image and volume layout. It validates config loading, pinned tokenization, QC, verified NRC VAD covariates, fixture activation capture, artifact persistence, reproduction, and retrieval. It does not load pretrained weights and does not request a GPU.

CPU integration passed on app `ap-AYa487KslVJdxXvUff5qlC`. GPU smoke was not launched. The gate refused launch because T010-R7 GPU paid execution is not authorized, no R7 GPU authorization row is registered, the R6 smoke ID is already consumed, and remaining `$4` headroom cannot cover the smoke envelope.

Evidence: `execution_records/t010_r7/cpu/` and `execution_records/t010_r7/gpu/`.
