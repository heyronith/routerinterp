# ITR-01-R3-A — Behavioral Completion

**Baseline:** `6b60b5eaa6aad1f639c791f661df0485ac44cf25`  
**Authorization:** additional campaign maximum **$3** (CPU preflight ≤$0.15 + Path-C B=1 GPU ≤$2.85). No stock xLLM installation, differential rerun, automatic retry, full benchmark rerun, threshold relaxation, or T006.

## Scope

1. Enforce complete matched sequence shapes, B=1, row 0, and the locked Path-C numerical policy; verify actual PyTorch version and checkpoint provenance.
2. Validate the exact staged Modal environment with a CPU-only remote preflight (dataset + archived prediction hashes, tokenizer, dependency imports, resolved paths). Do not allocate GPU until this passes.
3. Persist behavioral results incrementally with observable volume commits.
4. Execute the original 500-item Path-C B=1 behavioral carryover study under a fresh authorization.
5. Preserve separate 99% agreement gates for HellaSwag, ARC natural, and ARC frozen.
6. Archive all per-item results, coverage, execution provenance, billing evidence, and verified termination.
7. Require green GitHub CI.

If any scientific gate fails, archive and stop.

## Evidence

`execution_records/itr01_r3a/`
