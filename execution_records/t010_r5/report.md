# T010-R5 checkpoint provenance correction

**Baseline:** `9593fcbf9546f38886407e1ff42e440951aef125`  
**Additional paid execution:** not authorized.  
**Outcome:** provenance propagation corrected. No GPU job was launched.

## Correction

T010-R4 failed because loader metadata contained a verified `manifest_sha256` and omitted `checkpoint_id`. T010-R5 reuses the T008 pattern in `modal_jobs/t008_runtime.py`.

After the loaded manifest matches the pinned checkpoint, extraction writes the pinned `checkpoint_id` and `hub_revision` into load metadata, attaches that metadata to the model, and passes it through extraction and independent reproduction.

Binding is refused when the manifest hash is missing or does not match the pinned checkpoint. Missing or incorrect checkpoint identity remains rejected by provenance validation.

## Gate review

The remaining pretrained-only gates were reviewed against the same metadata interface:

- `verify_pretrained_checkpoint` still requires `checkpoint_id` and `manifest_sha256`.
- `capture_end_of_core` verifies the pretrained checkpoint with the supplied load metadata.
- `run_causal_condition` and `assert_pretrained_execution_gates` receive load metadata.
- Extraction partitions, per-record extraction, and independent reproduction receive the same bound metadata.

The loader itself still writes only the verified manifest hash. Identity is attached by the post-verification bind step. The locked Path C numerical policy was not modified.

## Ledger and authorization

Historical ledger consumes were preserved: original T010 `$0.8055676`, T010-R2 `$0.8055676`, T010-R4 `$0.8055676`. Cumulative ledger consume remains `$2.4167028`. This task did not consume authorization and did not launch a paid job.

## Status

Stop for independent audit.
