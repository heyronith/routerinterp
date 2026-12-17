# T010-R6 pretrained smoke execution

**Baseline:** `810f01fe1b4ac332b5af258b8f79a5fed94638ba`  
**Authorization/implementation commit / execution commit:** `de4f1d77f3997ec71f07f85b769f7c876e80dd46`  
**Run ID:** `T010-R6-pretrained-extraction-smoke`  
**Attempt ID:** `8652dd2236544f789adb8178d13e1592`  
**Outcome:** GPU function started and failed before any narrative was extracted. Scientific acceptance criteria were not met. No automatic retry.

## Authorization and ledger

A fresh R6 authorization row was registered without resetting historical consumes. Before launch, the original T010 consume of `$0.8055676`, the T010-R2 consume of `$0.8055676`, and the T010-R4 consume of `$0.8055676` remained present. Prior cumulative ledger consume was `$2.4167028`.

Non-compute preflight passed, including live fixture artifact round-trip and checksum match. Authorization for `T010-R6-pretrained-extraction-smoke` was consumed at `$0.8055676`. Cumulative ledger consume is `$3.2222704`, within the `$4` planning budget. Historical consumes were preserved. The ledger was not reset.

## Retrieval and submission

Fixture artifacts were uploaded to `t010/attempts/8652dd2236544f789adb8178d13e1592/retrieval_fixture`, downloaded, and checksum-verified. Retrieval did not execute a GPU job.

Detached app `ap-kyhW5hqIvsQQmbOKYSwY43` was created. The independent monitor acknowledged that app ID. Function call `fc-01MA0WKPNVHR5RPTVRJZ9324HQ` was spawned. Remote logs show the orchestrator entered `run_pretrained_extraction_body` and reached `extract_discovery_partitions`. That call occurs after CUDA load, locked Path C, verified-manifest provenance binding, and `verify_pretrained_checkpoint`. The job then failed while constructing `QCEngine` with `FileNotFoundError: [Errno 2] No such file or directory: '/configs/dataset_qc.toml'`.

`QCEngine` loads `configs/dataset_qc.toml` through `repo_root()`. On the remote worker, attached source lives under `/root/routerinterp`, and `repo_root()` resolves to `/`. The overlay attaches the `routerinterp` Python package and does not attach `configs/`. No narrative extraction started. Independent reproduction did not run.

## Artifacts and scientific acceptance

| Criterion | Result |
| --- | --- |
| Pinned Huginn checkpoint | Control reached extraction after CUDA load and provenance verification; the later QC-config failure occurred before narratives were written |
| Locked Path C, BF16 | Extraction was entered after the locked Path-C switch; no activation vectors were captured |
| Six discovery narratives, eight recurrences, 48 vectors of dimension 1536 | Not extracted. Vectors: `0` |
| Capture-site and pre-reinjection alignment | Not evaluated; no pretrained artifacts |
| Finite activations and checksums | Not evaluated for pretrained outputs |
| Independent reproduction of at least one narrative | Did not run |
| Throughput, peak GPU memory, runtime, storage, expenditure | Extraction metrics are absent. Lifecycle wall time `43.897` s. Ledger consume `$0.8055676`. Immediate platform billing unavailable. Later billing recheck reports R6 platform billing `$0.02273997` |
| Modal application termination | Verified `STOPPED` for `ap-kyhW5hqIvsQQmbOKYSwY43` |

Volume listing after termination shows `extraction/primary` present and empty. Local artifact download produced no activation files.

Configured pinned image ID remains `im-9L567yuhHDNcr53kiOtBEC`. Runtime logs show an overlay image `im-cLqM1s85sVjWx6bycxc05d` built by attaching current source to the existing image.

## Termination, monitor, billing

Independent `modal app info` reports app `ap-kyhW5hqIvsQQmbOKYSwY43` stopped, with function `t010_extraction_orchestrator` on one L40S. Lifecycle termination verification is `STOPPED` with matching app ID. The independent monitor stopped after verified termination. Historical T010 app `ap-6QgHwZbZK9Nlpm9n4zxAhA` and R4 app `ap-dnes2C9ezErxedm2YnXudz` remain `STOPPED`.

The immediate Modal billing query for the R6 app returned an empty row list. Unavailable billing is not reported as `$0`. Ledger consume is not platform billing. A later billing recheck reports R6 platform billing `$0.02273997` and R4 platform billing `$0.02364569`. Historical T010 app billing remains unavailable.

## Restrictions honored

No automatic retry. Full extraction remains disabled. Sealed test narratives were not opened. Direction estimation and T011 were not started. Historical T010 through T010-R5 evidence trees were not rewritten.

## Status

Stop for independent audit.
