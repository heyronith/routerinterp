# Data

Local datasets and caches belong here. They are gitignored except specification docs.

- `DATASET_SPEC.md` — T004 sampling, QC, and provenance specification.
- T009-A acquires the pinned narrative files locally under `data/raw/` and writes prepared partitions under `data/prepared/`. Those artifacts are **not** committed.
- Test narratives are stored only in `data/prepared/test_sealed/` and must not be loaded by discovery or calibration code.
- Manifests and hashes without test text: `execution_records/t009_a/`.
- T009-A-R1 integrity and remediation evidence: `execution_records/t009_a_r1/`.
- T009-B supplementary scenarios, annotation workflow, and integrity terminology: `execution_records/t009_b/`.
- Development loaders are discovery-only by default. Test isolation is procedural, not cryptographic.

Human annotation execution and T010 remain unauthorized. No paid annotation is authorized. AI-based annotation is not human validation. Primary representations after the T009 construct amendment are desperation and relaxation.
