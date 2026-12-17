# T010-R4 pretrained smoke execution

**Baseline:** `526e20848e1d935da33d30d19393807f3215a33b`  
**Authorization/implementation commit:** `fce897901ad2798077de8754887735ce8454bde6`  
**Retrieval-correction commit / execution commit:** `02021530a2d07866dfad3dd11725ff0ab4827771`  
**Run ID:** `T010-R4-pretrained-extraction-smoke`  
**Attempt ID:** `6a68a465168b4485b4846e182a8990d1`  
**Outcome:** GPU function started and failed before activation capture. Scientific acceptance criteria were not met. No automatic retry.

## Authorization and ledger

A fresh R4 authorization row was registered without resetting historical consumes. The original T010 consume of `$0.8055676` and the T010-R2 consume of `$0.8055676` remained present.

Pre-submission retrieval first failed on attempt `6415c2d7b4e747c0b14e45c3ebd25a8b` because Modal 1.7 folder `volume get` requires an existing destination directory. That failure occurred before GPU launch. Ledger consumption was unchanged. The failed preflight record is preserved under `execution_records/t010_r4/6415c2d7b4e747c0b14e45c3ebd25a8b/`. The destination-directory check was then corrected and committed.

The subsequent execution passed non-compute preflight, including live fixture artifact round-trip and checksum match. Authorization for `T010-R4-pretrained-extraction-smoke` was consumed at `$0.8055676`. Cumulative ledger consume is `$2.4167028`, within the `$3` planning budget. Historical consumes were preserved. The ledger was not reset.

## Retrieval and submission

Fixture artifacts were uploaded to `t010/attempts/6a68a465168b4485b4846e182a8990d1/retrieval_fixture`, downloaded, and checksum-verified. Retrieval did not execute a GPU job.

Detached app `ap-dnes2C9ezErxedm2YnXudz` was created. The independent monitor acknowledged that app ID. Function call `fc-01MA0PP2ZGFFFKEK77EJX0R0E2` was spawned. The remote job required CUDA, loaded the pretrained shared model in BF16, and applied locked Path C. It then failed in `verify_pretrained_checkpoint` with `NumericalPolicyMismatchError: provenance.checkpoint_id must be a non-empty string`.

`load_huginn_from_artifact` verifies the pinned checkpoint ID during manifest verification and records `manifest_sha256` in load metadata. The returned metadata does not include `checkpoint_id`. Extraction of the six predetermined narratives did not start. Independent reproduction did not run.

## Artifacts and scientific acceptance

| Criterion | Result |
| --- | --- |
| Pinned Huginn checkpoint | Load path reached checkpoint verification after CUDA load; provenance gate then failed |
| Locked Path C, BF16 | Path C was applied before the provenance failure; extraction did not proceed |
| Six discovery narratives, eight recurrences, 48 vectors of dimension 1536 | Not extracted. Vectors: `0` |
| Capture-site and pre-reinjection alignment | Not evaluated; no pretrained artifacts |
| Finite activations and checksums | Not evaluated for pretrained outputs |
| Independent reproduction of at least one narrative | Did not run |
| Throughput, peak GPU memory, runtime, storage, expenditure | Extraction metrics are absent. Lifecycle wall time `47.319` s. Ledger consume `$0.8055676`. Platform billing unavailable |
| Modal application termination | Verified `STOPPED` for `ap-dnes2C9ezErxedm2YnXudz` |

Volume listing after termination shows the attempt extraction directory present and empty. Local artifact download produced no activation files.

Configured pinned image ID remains `im-9L567yuhHDNcr53kiOtBEC`. Runtime logs show an overlay image `im-cL5dx6Za3OYAUCWFmVJl92` built by attaching current source to the existing image.

## Termination, monitor, billing

Independent `modal app info` reports app `ap-dnes2C9ezErxedm2YnXudz` stopped, with function `t010_extraction_orchestrator` on one L40S. Lifecycle termination verification is `STOPPED` with matching app ID. The independent monitor stopped after verified termination. Historical T010 app `ap-6QgHwZbZK9Nlpm9n4zxAhA` remains `STOPPED`.

Modal billing report for today returned an empty row list. Platform billing for the R4 app and the historical T010 app is unavailable. Unavailable billing is not reported as `$0`. Ledger consume is not platform billing.

## Restrictions honored

No automatic retry. Full extraction remains disabled. Sealed test narratives were not opened. Direction estimation and T011 were not started. Historical T010 through T010-R3 evidence trees were not rewritten.

## Status

Stop for independent audit.
