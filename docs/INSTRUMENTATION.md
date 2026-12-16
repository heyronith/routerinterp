# Causal instrumentation (T007)

Local, `$0` implementation of precisely indexed hooks, single-shot end-of-core interventions, and causal conditions A–D. **T007-R1** adds fail-closed routing overrides and fixture/Path-C separation. **T007-R2** enforces live module backends / BF16 / provenance (not cfg alone), extends the engineering positive control to downstream hidden-state effects with zero-bias negatives and frozen T008 acceptance criteria, and strengthens causal-pack acceptance. **T008-A** prepares pretrained validation (production preflight, campaign suite, statistical preregistration, Modal readiness) without paid launch. See `docs/T007_R1_CORRECTION_REPORT.md`, `docs/T007_R2_CORRECTION_REPORT.md`, and `docs/T008_A_PREPARE.md`.

## Module map

| Module | Role |
| --- | --- |
| `src/routerinterp/instrumentation/hooks.py` | Injection decomposition; retained / injected / `D`; injection-equation verify; routing snapshots |
| `src/routerinterp/instrumentation/intervention.py` | Single-shot additive intervention on end-of-core carried state, indexed by token positions |
| `src/routerinterp/instrumentation/routing_override.py` | Primary (`indices_and_weights`) and secondary (`indices_only`) clamps; `tokens_per_expert` recompute helpers |
| `src/routerinterp/instrumentation/conditions.py` | Conditions A–D; causal pack; clamp-to-self / replay-to-self identity checks |
| `src/routerinterp/instrumentation/geometry.py` | Matched input encoding, tensor geometry, recurrent init, numerical-policy and intervention-window gates |
| `src/routerinterp/instrumentation/positive_control.py` | Predetermined T008 engineering positive-control recipe (expert 0 / +5; mandatory zero-bias) |
| `src/routerinterp/validation/` | T008-A preflight, campaign, preregistration, estimate, prepare |
| `modal_jobs/t008_runtime.py` | Detached CPU preflight + L40S validation (wired; not launched in T008-A) |
| `src/routerinterp/runtime/moe.py` | `fixed_indices` / `fixed_scores` overrides; recomputes `tokens_per_expert` after every override |
| `src/routerinterp/runtime/huginn.py` | Layer loop hooks for routing overrides and representation trajectories |

## Indexed hooks

For each causal forward the instrumentation records:

- **End-of-core carried state** after every recurrent iteration (`end_of_core_states[iteration]`).
- **Pre-injection / post-injection** states at each reinjection boundary.
- **Retained** (`D ⊙ h`) and **injected** (`dt · (W e)`) contributions, plus the full diagonal retention vector `D`.
- **Router logits**, expert **indices**, normalized **scores**, and **`tokens_per_expert`** keyed by `(stage, iteration, layer_id)`.
- **Subsequent representation trajectories** at primary measurement layers (pretrained: layers 8–10; fixtures: first three recurrent layers).

Injection equation check (T006 follow-up):

```text
h' = exp(−dt · a) ⊙ h + dt · (W e)
```

`verify_injection_against_captured` recomputes `h'` from the captured pre-injection state and compares it to the captured post-injection tensor.

## Single-shot intervention

`apply_end_of_core_intervention` mutates carried state once at the architectural end-of-core site (physical layer **19** on Huginn-500B; `loop_end_layer − 1` on tiny fixtures). Callers index by:

- recurrent **iteration** (`intervention_iteration`);
- **token positions** (list, tensor, slice, or all tokens).

The intervention is additive and single-shot: it is not re-applied on later iterations.

## Causal conditions

| Condition | Representation | Routing |
| --- | --- | --- |
| **A** | Clean | Free |
| **B** | Intervened | Free |
| **C** | Intervened | Baseline (A) routing clamped on iterations after the intervention |
| **D** | Clean | Intervention (B) routing replayed on iterations after the intervention |

Primary clamp mode freezes indices **and** weights (`fixed_indices` + `fixed_scores`). Secondary mode freezes indices only and re-derives weights from current logits. Every override path recomputes `tokens_per_expert` from the active indices.

Estimands exposed by `run_causal_pack`: `B−A`, `C−A`, `B−C`, `D−A`, `(B−C)−(D−A)`.

## Matched execution contract

Causal packs enforce:

- identical token encoding across A–D;
- complete `B×L×D` embed / recurrent-init geometry;
- identical hashed-normal recurrent initialization policy;
- locked Path-C numerical policy with **intervention batching disabled**;
- intervention window with ≥2 subsequent recurrent iterations.

## Prefix-cache adoption (T006 follow-up)

Blanket `prefix_cache_optimization_allowed = False`. Cache may be used only for T006-validated `(kind, completed_recurrences, seq_len)` tuples via `assert_prefix_cache_config_allowed`. Expanded equivalence across diverse natural-text inputs and multiple recurrence boundaries is prepared in T008-A for authorized execution.

Validated kinds (T006): `h1_three_layer` and `h2_full_tail` at `completed_recurrences=4` and sequence lengths `{32, 128, 256}`.

## T008 engineering positive control

`engineering_positive_control_spec()` freezes control id `T008-eng-router-logit-bias-v1`: expert **0**, logit bias **+5**, primary measurement window layers 8–10 after the end-of-core (layer 19) intervention boundary. Zero-bias negative control is mandatory. CPU-fixture execution is available; pretrained Path-C validation awaits authorized T008 launch.

## T008-A statistical preregistration

Prompt-clustered pooled routing-disagreement analysis replaces the prospectively retired per-site 2× floor. Zero-denominator ⇒ exact-zero disagreement. No universal 6% detection floor. See `execution_records/t008_a/statistical_preregistration.json`.

## Tests

`tests/test_t007.py` (CPU fixtures): hook correctness, injection-equation verify, single-shot semantics, clamp-to-self, replay-to-self, A–D pack, `tokens_per_expert` recompute, invalid overrides, mismatched geometry, cache isolation / validated-config gate, archived diagonal `D`, positive-control prep metadata.

`tests/test_t008_a.py`: Path-C cfg refresh, mandatory zero-bias, complete records, pretrained fixture rejection, preregistration, campaign smoke, Modal prepare (no launch).

## Explicit non-goals (T007 / T008-A)

Paid Modal / GPU execution (T008-A); intervention batching; sealed scientific dataset; affect-direction estimation; H1–H3 hypothesis tests; T009.
