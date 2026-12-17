# T010-R7 CPU integration

**Baseline:** `924f0fe7fe19e0ccd9018b3b18bbf54d5e5c5e5d`  
**Implementation / execution commit:** `a4b9568a38a2f1a6fc12936971485b7da5bff6ef`  
**Run ID:** `T010-R7-cpu-integration`  
**Attempt ID:** `283a4061563f4bcf8a733ca9f2edc29a`  
**Outcome:** CPU integration passed on the pinned Modal image and GPU filesystem layout. No GPU job was launched.

## Packaging and filesystem

Remote `repo_root()` resolved to `/root`. Required files were present:

- `/root/pyproject.toml`
- `/root/configs/dataset.toml`
- `/root/configs/dataset_qc.toml`
- `/root/configs/model.toml`
- `/root/configs/compute.toml`
- `/root/configs/xllm_dependencies.toml`
- `/root/configs/gpu_constraints.txt`

`ROUTERINTERP_ROOT` was `/root`. Sealed test files were absent. Authorizations were absent. Discovery catalogs were not attached; smoke rows were supplied in the payload. Default configurations were not substituted.

Pinned image ID remains `im-9L567yuhHDNcr53kiOtBEC`. The job used the same source overlay and volume layout intended for GPU execution.

## Validated pipeline stages

| Check | Result |
| --- | --- |
| Configuration loading | `dataset.toml`, `dataset_qc.toml`, `model.toml`, and `compute.toml` loaded. Hub revision `f1321d5272a11348d5093ad7ab1d310eb9de2e11`, checkpoint `checkpoint_0119210` |
| Tokenization | Six discovery smoke narratives tokenized with the pinned tokenizer. Policy `bos_no_eos`. Tokenizer SHA `e0046eb3a1adc60249aa5310d1adfdb7ae5159f4a22126ac44b260fb424ac944`. No truncation |
| QC | Frozen `QCEngine` loaded from `configs/dataset_qc.toml`. Six records scored |
| VAD covariates | Verified NRC VAD lexicon SHA `42c718817fc91d5c133581b24b0bb31d2b14a0b16edb19bc6ce6ab70343e5a45`. Six records scored; no imputation |
| Fixture activation capture | CPU fixture extracted two primary and one denoising record |
| Artifact persistence | Artifacts written under `t010/attempts/283a4061563f4bcf8a733ca9f2edc29a/cpu_integration` |
| Reproduction | Independent recapture of `p-001` matched last-token hashes |
| Retrieval | Volume download and checksum verification passed |

Pretrained weights were not loaded. CUDA was not required.

## Termination, ledger, billing

Modal app `ap-AYa487KslVJdxXvUff5qlC` stopped. Termination verification is `STOPPED` with matching app ID. Historical T010 through T010-R6 ledger consumes remain `$3.2222704`. The smoke ledger was not consumed for this CPU job.

Immediate Modal billing for the CPU app was unavailable. Unavailable billing is not reported as `$0`. A later billing recheck reports CPU platform billing `$0.00094989`. Estimated envelope was `$0.0894568`.

## Restrictions honored

No automatic retry. Sealed test narratives were not opened. Full extraction remains disabled. T011 was not started. Historical T010 through T010-R6 evidence trees were not rewritten.
