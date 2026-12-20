# IPR-03-R4.1 — Production Integration Corrections

- Baseline: `cb828be96a7c0768153cf49b193778dd83eb484b`
- Prep spend: **$0**
- Paid authorization: **disabled**
- IPR-03 gate: **NOT CLEARED**
- T013: **not started**
- Sealed-test data: **not accessed**
- Paid benchmarking and empirical execution: **not run**

Historical IPR-03-R4 evidence under `execution_records/ipr_03_r4/` is preserved.

## Corrections

### GPU instrumentation

`PathCEngineeringAdapter` uses the T007 `run_causal_condition` API.

- The carried state is read from `end_of_core_pre_intervention` at the selected intervention iteration and the last story token.
- Every condition receives `token_positions=[last_story_token]`, and the recorded intervention positions are checked against that policy.
- The realized BF16 perturbation is the difference between the actual `post_intervention_state` and `pre_intervention_state` at the selected token.
- `RoutingIndex` is parsed as `(stage, iteration, physical_layer_id)`. Malformed keys are refused.
- Expert-weight profiles are dense over all experts, so unselected experts contribute zero.
- Reinjection survival is measured from the next input-injection boundary, comparing condition B with condition A before and after injection.
- Controls are matched separately for each prompt against that prompt's carried state, and the executed control's realized norm is checked.
- Unsuccessful realization and unmatched controls fail the campaign.
- The pack runs under `torch.inference_mode()`.
- `tests/test_ipr03_r41_acceptance.py` executes this adapter on the instrumented miniature Huginn model from `build_tiny_huginn`.

### Execution and benchmarking

- CPU and GPU benchmark launch functions check benchmark authorization and then enter `execute_lifecycle`. Unauthorized launches still refuse before any remote contact.
- The CPU benchmark times `run_single_contrast`, including nested logistic, TF-IDF, bag-of-words, residualized direction, paired bootstrap and permutations, at hidden dimension 1536.
- GPU work is divided into prompt/dose units and CPU work into contrast/iteration units. Each chunk is limited to 50% of the timeout. `chunking_authorized` is not used.
- When the full workload exceeds 50% of one invocation's timeout, the worker requires separately assigned chunk invocations and combines completed chunk checkpoints.
- Lifecycle orchestration records a T011-R2 ledger reservation, uses the T011-R2 expenditure watchdog and aggregate watchdog, attempts termination, records measured app billing through `measure_app_billing`, retrieves outputs and hashes retrieved artifacts.
- A polling exception attempts termination and writes `failures/monitor_failure.json` and `failures/lifecycle_failure.json`.

### Provenance and scientific locks

- Production manifests must match the committed T010-B-R1 primary discovery extraction records: record identity, category, topic, text hash and last-token activation values at each required iteration.
- Fixture manifests are accepted only through the explicit `fixture_inputs=True` argument. Payload flags cannot grant fixture privileges, and the production GPU worker refuses fixture-loader flags.
- Production requires iterations 0, 1, 2, 3, 4, 5 and 7, 120 records in each required category, bootstrap count 2000, at least 200 permutations, and eligible session provenance.
- `require_runtime_gate=False` is refused.
- The R4.1 methodology lock omits a precomputed lexical ensemble hash. Actual lexical ensemble hashes are required in the empirical artifact lock. A placeholder hash that is present is still refused.
- Natural-contrast matching is computed from authenticated committed discovery records and token IDs. Caller-supplied `natural_contrast_summaries` are refused.

## Acceptance

`tests/test_ipr03_r41_acceptance.py` covers the miniature Huginn adapter, malformed routing keys, wrong iteration and token captures, mismatched control norms, unsuccessful realization, unauthorized fixtures, corrupted manifests, production iteration coverage, methodology and artifact locks, polling failures and authorized benchmark lifecycle paths with a mocked Modal backend.

## Unresolved criteria

- Natural-contrast routing shifts are not computed from routing traces in this checkout. The committed T012 routing manifest identifies volume routing files, but those trace files are not committed locally. The artifact records `routing_status: routing_traces_not_available_locally` unless authenticated trace files are supplied and checked against manifest hashes.
- Target-hardware benchmark execution, Modal CPU analysis and Path-C GPU P2 measurements remain unexecuted because the budget is $0 and paid execution is unauthorized.
- Deferred findings F5, F7(iv), and F10–F13 remain outside this correction.
- IPR-03 remains uncleared.
