# T010-R5 checkpoint provenance correction

**Status:** implemented. Additional paid execution is not authorized.  
**Baseline:** `9593fcbf9546f38886407e1ff42e440951aef125`

T010-R4 failed because `load_huginn_from_artifact` records a verified `manifest_sha256` and does not write `checkpoint_id`. T010-R5 reuses the T008 propagation pattern: after the loaded manifest matches the pinned checkpoint, the extraction body writes the pinned `checkpoint_id` and `hub_revision` into load metadata, attaches that metadata to the model, and passes it through extraction and independent reproduction.

Provenance validation remains fail-closed. Missing or incorrect checkpoint identity is still rejected. The locked Path C numerical policy is unchanged.

Evidence: `execution_records/t010_r5/`.
