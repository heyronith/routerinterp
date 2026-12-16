"""Causal conditions A–D execution (T007-R1)."""

from __future__ import annotations

from typing import Any, Literal

import torch
from torch import Tensor

from routerinterp.architecture.mapping import END_OF_CORE_PHYSICAL_LAYER
from routerinterp.instrumentation.geometry import (
    assert_abcd_shared_encoding,
    assert_causal_runtime_policy,
    assert_complete_tensor_geometry,
    assert_intervention_window,
    assert_matched_causal_inputs,
    is_cpu_fixture_model,
)
from routerinterp.instrumentation.hooks import (
    InstrumentationRecord,
    enrich_injection_boundaries,
    snapshot_routing,
    verify_injection_against_captured,
)
from routerinterp.instrumentation.intervention import apply_end_of_core_intervention
from routerinterp.instrumentation.routing_override import (
    ClampMode,
    RoutingOverrideError,
    clamp_coverage,
    override_dicts_for_iteration,
    verify_targeted_route_reproduction,
    verify_untargeted_sites_free,
)
from routerinterp.runtime.huginn import HuginnMinimal, RoutingIndex, hashed_normal_state
from routerinterp.runtime.moe import RoutingTrace

CausalCondition = Literal["A", "B", "C", "D"]


def _default_clamp_layers(model: HuginnMinimal) -> list[int]:
    return list(range(model.cfg.loop_start_layer, model.cfg.loop_end_layer))


def _resolve_overrides(
    *,
    model: HuginnMinimal,
    condition: CausalCondition,
    iteration: int,
    intervention_iteration: int,
    clamp_mode: ClampMode,
    baseline_routing: dict[RoutingIndex, RoutingTrace] | None,
    replay_routing: dict[RoutingIndex, RoutingTrace] | None,
    clamp_layer_ids: list[int],
) -> tuple[dict[int, Tensor] | None, dict[int, Tensor] | None, set[tuple[int, int]]]:
    """Routing overrides apply only on iterations *after* the intervention site."""
    if iteration <= intervention_iteration:
        return None, None, set()
    if condition == "C":
        if baseline_routing is None:
            raise ValueError("condition C requires baseline_routing from A")
        idx, scores = override_dicts_for_iteration(
            baseline_routing,
            iteration=iteration,
            mode=clamp_mode,
            layer_ids=clamp_layer_ids,
            n_experts=model.cfg.num_experts,
            topk=model.cfg.num_activated_experts,
        )
        return idx, scores, {(iteration, lid) for lid in idx}
    if condition == "D":
        if replay_routing is None:
            raise ValueError("condition D requires replay_routing from B")
        idx, scores = override_dicts_for_iteration(
            replay_routing,
            iteration=iteration,
            mode=clamp_mode,
            layer_ids=clamp_layer_ids,
            n_experts=model.cfg.num_experts,
            topk=model.cfg.num_activated_experts,
        )
        return idx, scores, {(iteration, lid) for lid in idx}
    return None, None, set()


def _resolve_logit_bias(
    *,
    iteration: int,
    intervention_iteration: int,
    apply_logit_bias: bool,
    logit_bias_by_layer: dict[int, Tensor] | None,
) -> dict[int, Tensor] | None:
    if not apply_logit_bias or logit_bias_by_layer is None:
        return None
    if iteration <= intervention_iteration:
        return None
    return logit_bias_by_layer


@torch.inference_mode()
def run_causal_condition(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    condition: CausalCondition,
    intervention_iteration: int = 0,
    representation_delta: Tensor | None = None,
    token_positions: Tensor | list[int] | slice | None = None,
    clamp_mode: ClampMode = "indices_and_weights",
    baseline_routing: dict[RoutingIndex, RoutingTrace] | None = None,
    replay_routing: dict[RoutingIndex, RoutingTrace] | None = None,
    clamp_layer_ids: list[int] | None = None,
    identical_batch_init: bool = True,
    capture_trajectory_layers: tuple[int, ...] | None = None,
    apply_logit_bias: bool = False,
    logit_bias_by_layer: dict[int, Tensor] | None = None,
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
) -> InstrumentationRecord:
    """Run one causal condition with full instrumentation hooks."""
    runtime = assert_causal_runtime_policy(
        model,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    window = assert_intervention_window(
        model, intervention_iteration=intervention_iteration
    )
    if tokens.ndim != 2:
        raise ValueError("tokens must be B×L")
    if (
        condition in {"B", "C"}
        and representation_delta is None
        and not apply_logit_bias
    ):
        raise ValueError(
            f"condition {condition} requires representation_delta "
            "or apply_logit_bias"
        )
    if condition in {"A", "D"} and representation_delta is not None:
        raise ValueError(f"condition {condition} must not apply representation_delta")
    if condition in {"A", "D"} and apply_logit_bias:
        raise ValueError(f"condition {condition} must not apply logit bias")

    layers = (
        list(clamp_layer_ids)
        if clamp_layer_ids is not None
        else _default_clamp_layers(model)
    )
    if not layers:
        raise RoutingOverrideError("clamp_layer_ids resolved empty")

    if capture_trajectory_layers is not None:
        traj_layers = list(capture_trajectory_layers)
    else:
        traj_layers = list(window["primary_measurement_layers"])

    hidden = model.embed(tokens)
    seq_len = tokens.shape[1]
    freqs_cis = model.rope.get_freqs_cis(0, seq_len, hidden.device)
    routing: dict[RoutingIndex, RoutingTrace] = {}
    boundaries: list[Any] = []
    trajectory: dict[RoutingIndex, Tensor] = {}
    overrides_applied_sites: set[tuple[int, int]] = set()

    hidden = model._run_layers(
        range(model.cfg.loop_start_layer),
        hidden,
        freqs_cis,
        stage="prelude",
        iteration=0,
        routing=routing,
        state_trajectory=trajectory,
    )
    input_embeds = hidden
    state = hashed_normal_state(
        input_embeds,
        model_dim=model.cfg.model_dim,
        identical_batch_init=identical_batch_init,
    )
    assert_complete_tensor_geometry(
        input_embeds=input_embeds, recurrent_init=state, model=model
    )
    recurrent_init = state.detach().clone()
    end_of_core: dict[int, Tensor] = {}
    end_of_core_pre: dict[int, Tensor] = {}
    intervention_meta: dict[str, Any] | None = None
    intervened = False
    application_count = 0

    for it in range(model.cfg.loop_times):
        fixed_idx, fixed_scores, applied = _resolve_overrides(
            model=model,
            condition=condition,
            iteration=it,
            intervention_iteration=intervention_iteration,
            clamp_mode=clamp_mode,
            baseline_routing=baseline_routing,
            replay_routing=replay_routing,
            clamp_layer_ids=layers,
        )
        overrides_applied_sites |= applied
        bias = _resolve_logit_bias(
            iteration=it,
            intervention_iteration=intervention_iteration,
            apply_logit_bias=apply_logit_bias,
            logit_bias_by_layer=logit_bias_by_layer,
        )
        state = model._recur(
            state,
            input_embeds,
            freqs_cis,
            iteration=it,
            routing=routing,
            record_boundaries=boundaries,
            fixed_indices_by_layer=fixed_idx,
            fixed_scores_by_layer=fixed_scores,
            logit_bias_by_layer=bias,
            state_trajectory=trajectory,
        )
        end_of_core_pre[it] = state.detach().clone()
        end_of_core[it] = end_of_core_pre[it]
        if (
            not intervened
            and representation_delta is not None
            and it == intervention_iteration
        ):
            state, intervention_meta = apply_end_of_core_intervention(
                state,
                representation_delta,
                token_positions=token_positions,
                physical_layer=(
                    END_OF_CORE_PHYSICAL_LAYER
                    if not is_cpu_fixture_model(model)
                    else model.cfg.loop_end_layer - 1
                ),
            )
            end_of_core[it] = state.detach().clone()
            intervened = True
            application_count = int(intervention_meta["application_count"])

    hidden = model._run_layers(
        range(model.cfg.loop_end_layer, model.cfg.num_layers),
        state,
        freqs_cis,
        stage="coda",
        iteration=0,
        routing=routing,
        state_trajectory=trajectory,
    )
    logits = model.output(model.final_norm(hidden)).float()

    inj_records = enrich_injection_boundaries(model, boundaries, input_embeds)
    filtered_traj = {
        k: v
        for k, v in trajectory.items()
        if k[0] == "recurrent" and int(k[2]) in traj_layers
    }
    if intervention_meta is not None:
        intervention_meta = {
            **intervention_meta,
            "application_count": application_count,
        }
    record = InstrumentationRecord(
        condition=condition,
        input_embeds=input_embeds.detach().clone(),
        recurrent_init=recurrent_init,
        end_of_core_states=end_of_core,
        injection_records=inj_records,
        routing=routing,
        state_trajectory=filtered_traj,
        logits=logits,
        intervention_applied=intervened,
        intervention_iteration=intervention_iteration if intervened else None,
        token_positions=(
            intervention_meta.get("token_positions") if intervention_meta else None
        ),
        clamp_mode=clamp_mode if condition in {"C", "D"} else None,
        extras={
            "intervention_window": window,
            "intervention_meta": intervention_meta,
            "end_of_core_pre_intervention": end_of_core_pre,
            "identical_batch_init": identical_batch_init,
            "n_routing_keys": len(routing),
            "logical_layer_applications": model.logical_layer_count(),
            "runtime_policy": runtime,
            "clamp_layer_ids": layers,
            "overrides_applied_sites": sorted(overrides_applied_sites),
            "apply_logit_bias": apply_logit_bias,
            "application_count": application_count,
            "load_meta": load_meta,
            "load_meta_propagated": load_meta is not None,
            "final_hidden": hidden.detach().clone(),
        },
    )
    return record


def _targeted_keys(
    *,
    intervention_iteration: int,
    loop_times: int,
    layer_ids: list[int],
) -> list[RoutingIndex]:
    keys: list[RoutingIndex] = []
    for it in range(intervention_iteration + 1, loop_times):
        for lid in layer_ids:
            keys.append(("recurrent", it, int(lid)))
    return keys


def _free_sites(
    *,
    model: HuginnMinimal,
    intervention_iteration: int,
    targeted_layers: list[int],
) -> list[tuple[int, int]]:
    """Sites that must remain unclamped: pre-intervention iters + non-target layers."""
    sites: list[tuple[int, int]] = []
    all_layers = _default_clamp_layers(model)
    targeted = set(int(x) for x in targeted_layers)
    for it in range(model.cfg.loop_times):
        for lid in all_layers:
            if it <= intervention_iteration or lid not in targeted:
                sites.append((it, lid))
    return sites


@torch.inference_mode()
def run_causal_pack(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    intervention_iteration: int = 0,
    representation_delta: Tensor,
    token_positions: Tensor | list[int] | slice | None = None,
    clamp_mode: ClampMode = "indices_and_weights",
    clamp_layer_ids: list[int] | None = None,
    identical_batch_init: bool = True,
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute A→B→C→D with matched encoding and shared intervention delta."""
    matched = assert_matched_causal_inputs(
        {"A": tokens, "B": tokens, "C": tokens, "D": tokens},
        identical_batch_init=identical_batch_init,
    )
    layers = (
        list(clamp_layer_ids)
        if clamp_layer_ids is not None
        else _default_clamp_layers(model)
    )
    a = run_causal_condition(
        model,
        tokens,
        condition="A",
        intervention_iteration=intervention_iteration,
        identical_batch_init=identical_batch_init,
        clamp_layer_ids=layers,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    b = run_causal_condition(
        model,
        tokens,
        condition="B",
        intervention_iteration=intervention_iteration,
        representation_delta=representation_delta,
        token_positions=token_positions,
        identical_batch_init=identical_batch_init,
        clamp_layer_ids=layers,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    baseline = snapshot_routing(a.routing)
    replay = snapshot_routing(b.routing)
    c = run_causal_condition(
        model,
        tokens,
        condition="C",
        intervention_iteration=intervention_iteration,
        representation_delta=representation_delta,
        token_positions=token_positions,
        clamp_mode=clamp_mode,
        baseline_routing=baseline,
        clamp_layer_ids=layers,
        identical_batch_init=identical_batch_init,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    d = run_causal_condition(
        model,
        tokens,
        condition="D",
        intervention_iteration=intervention_iteration,
        clamp_mode=clamp_mode,
        replay_routing=replay,
        clamp_layer_ids=layers,
        identical_batch_init=identical_batch_init,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )

    shared = assert_abcd_shared_encoding({"A": a, "B": b, "C": c, "D": d})
    targeted = _targeted_keys(
        intervention_iteration=intervention_iteration,
        loop_times=model.cfg.loop_times,
        layer_ids=layers,
    )
    c_repro = verify_targeted_route_reproduction(
        observed=c.routing, source=baseline, targeted_keys=targeted, mode=clamp_mode
    )
    d_repro = verify_targeted_route_reproduction(
        observed=d.routing, source=replay, targeted_keys=targeted, mode=clamp_mode
    )
    targeted_sites = {(int(it), int(lid)) for _, it, lid in targeted}
    free_sites = _free_sites(
        model=model,
        intervention_iteration=intervention_iteration,
        targeted_layers=layers,
    )
    c_sites = set(tuple(x) for x in c.extras["overrides_applied_sites"])
    d_sites = set(tuple(x) for x in d.extras["overrides_applied_sites"])
    free_check = verify_untargeted_sites_free(
        overrides_applied_sites=c_sites,
        targeted_sites=targeted_sites,
        free_sites=free_sites,
    )
    free_check_d = verify_untargeted_sites_free(
        overrides_applied_sites=d_sites,
        targeted_sites=targeted_sites,
        free_sites=free_sites,
    )

    coverage = clamp_coverage(
        baseline=baseline, intervened=replay, clamp_keys=targeted
    )
    inj_checks_by_condition = {
        name: [
            verify_injection_against_captured(model, rec, rec_obj.input_embeds)
            for rec in rec_obj.injection_records
        ]
        for name, rec_obj in (("A", a), ("B", b), ("C", c), ("D", d))
    }
    injection_ok = all(
        chk["ok"]
        for checks in inj_checks_by_condition.values()
        for chk in checks
    )
    routing_complete = all(
        r.extras["n_routing_keys"] == model.logical_layer_count()
        for r in (a, b, c, d)
    )

    # Intervention semantics required for B and C (representation pack).
    app_b = int(b.extras.get("application_count", 0))
    app_c = int(c.extras.get("application_count", 0))
    application_count_ok = app_b == 1 and app_c == 1
    meta_b = b.extras.get("intervention_meta") or {}
    meta_c = c.extras.get("intervention_meta") or {}
    isolation_ok = bool(meta_b.get("selected_token_isolation")) and bool(
        meta_c.get("selected_token_isolation")
    )
    pre_a = a.extras["end_of_core_pre_intervention"][intervention_iteration]
    pre_b = b.extras["end_of_core_pre_intervention"][intervention_iteration]
    pre_c = c.extras["end_of_core_pre_intervention"][intervention_iteration]
    pre_intervention_equality = {
        "A_vs_B": bool(torch.equal(pre_a, pre_b)),
        "A_vs_C": bool(torch.equal(pre_a, pre_c)),
        "ok": bool(torch.equal(pre_a, pre_b) and torch.equal(pre_a, pre_c)),
    }
    intervention_checks = {
        "application_count": {
            "B": app_b,
            "C": app_c,
            "ok": application_count_ok,
        },
        "selected_token_isolation": {
            "B": bool(meta_b.get("selected_token_isolation")),
            "C": bool(meta_c.get("selected_token_isolation")),
            "ok": isolation_ok,
        },
        "pre_intervention_equality": pre_intervention_equality,
        "injection_verification_all_conditions": {
            "ok": injection_ok,
            "by_condition": {
                k: all(c["ok"] for c in v)
                for k, v in inj_checks_by_condition.items()
            },
        },
    }
    ok = (
        routing_complete
        and injection_ok
        and c_repro["ok"]
        and d_repro["ok"]
        and free_check["ok"]
        and free_check_d["ok"]
        and shared["ok"]
        and application_count_ok
        and isolation_ok
        and pre_intervention_equality["ok"]
    )
    return {
        "ok": ok,
        "matched_inputs": matched,
        "shared_encoding": shared,
        "conditions": {"A": a, "B": b, "C": c, "D": d},
        "clamp_coverage": coverage,
        "clamp_mode": clamp_mode,
        "injection_equation_checks": inj_checks_by_condition["A"],
        "injection_equation_checks_by_condition": inj_checks_by_condition,
        "intervention_checks": intervention_checks,
        "route_reproduction": {"C_vs_A": c_repro, "D_vs_B": d_repro},
        "untargeted_free": {"C": free_check, "D": free_check_d},
        "estimands_available": ["B-A", "C-A", "B-C", "D-A", "(B-C)-(D-A)"],
    }


def _compare_routing_maps(
    left: dict[RoutingIndex, RoutingTrace],
    right: dict[RoutingIndex, RoutingTrace],
    *,
    mode: ClampMode,
) -> dict[str, Any]:
    if set(left) != set(right):
        return {
            "ok": False,
            "reason": "key_set_mismatch",
            "only_left": sorted(set(left) - set(right))[:20],
            "only_right": sorted(set(right) - set(left))[:20],
        }
    mismatches = 0
    for key, ltr in left.items():
        rtr = right[key]
        if not torch.equal(ltr.indices, rtr.indices):
            mismatches += 1
            continue
        if mode == "indices_and_weights" and not torch.equal(ltr.scores, rtr.scores):
            mismatches += 1
            continue
        if mode == "indices_only":
            # scores may differ under indices_only when state differs; for
            # identity checks state matches so scores should match too.
            if not torch.equal(ltr.scores, rtr.scores):
                mismatches += 1
    return {"ok": mismatches == 0, "n_keys": len(left), "n_mismatches": mismatches}


def _compare_state_maps(
    left: dict[Any, Tensor],
    right: dict[Any, Tensor],
) -> dict[str, Any]:
    if set(left) != set(right):
        return {"ok": False, "reason": "key_set_mismatch"}
    err = 0.0
    for key in left:
        err = max(
            err,
            float((left[key].float() - right[key].float()).abs().max().item()),
        )
    return {"ok": err == 0.0, "max_abs_err": err, "n_keys": len(left)}


@torch.inference_mode()
def clamp_to_self_identity(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    intervention_iteration: int = 0,
    clamp_mode: ClampMode = "indices_and_weights",
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Baseline clamp-to-self across all routing keys and hidden checkpoints."""
    zero = torch.zeros(
        model.cfg.model_dim,
        device=tokens.device,
        dtype=next(model.parameters()).dtype,
    )
    pack_a = run_causal_condition(
        model,
        tokens,
        condition="A",
        intervention_iteration=intervention_iteration,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    c = run_causal_condition(
        model,
        tokens,
        condition="C",
        intervention_iteration=intervention_iteration,
        representation_delta=zero,
        clamp_mode=clamp_mode,
        baseline_routing=snapshot_routing(pack_a.routing),
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    routing_cmp = _compare_routing_maps(pack_a.routing, c.routing, mode=clamp_mode)
    eoc_cmp = _compare_state_maps(pack_a.end_of_core_states, c.end_of_core_states)
    traj_cmp = _compare_state_maps(pack_a.state_trajectory, c.state_trajectory)
    logits_err = float(
        (pack_a.logits.float() - c.logits.float()).abs().max().item()  # type: ignore[union-attr]
    )
    ok = (
        routing_cmp["ok"]
        and eoc_cmp["ok"]
        and traj_cmp["ok"]
        and logits_err == 0.0
    )
    return {
        "ok": ok,
        "routing": routing_cmp,
        "end_of_core_states": eoc_cmp,
        "state_trajectory": traj_cmp,
        "logits_max_abs_err": logits_err,
        "clamp_mode": clamp_mode,
        "note": "zero-delta clamp-to-self identity over all keys/checkpoints",
    }


@torch.inference_mode()
def replay_to_self_identity(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    intervention_iteration: int = 0,
    clamp_mode: ClampMode = "indices_and_weights",
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay-to-self across all routing keys and hidden-state checkpoints."""
    a = run_causal_condition(
        model,
        tokens,
        condition="A",
        intervention_iteration=intervention_iteration,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    d = run_causal_condition(
        model,
        tokens,
        condition="D",
        intervention_iteration=intervention_iteration,
        clamp_mode=clamp_mode,
        replay_routing=snapshot_routing(a.routing),
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    routing_cmp = _compare_routing_maps(a.routing, d.routing, mode=clamp_mode)
    eoc_cmp = _compare_state_maps(a.end_of_core_states, d.end_of_core_states)
    traj_cmp = _compare_state_maps(a.state_trajectory, d.state_trajectory)
    logits_err = float(
        (a.logits.float() - d.logits.float()).abs().max().item()  # type: ignore[union-attr]
    )
    ok = (
        routing_cmp["ok"]
        and eoc_cmp["ok"]
        and traj_cmp["ok"]
        and logits_err == 0.0
    )
    return {
        "ok": ok,
        "routing": routing_cmp,
        "end_of_core_states": eoc_cmp,
        "state_trajectory": traj_cmp,
        "logits_max_abs_err": logits_err,
        "clamp_mode": clamp_mode,
        "note": "replay-to-self identity (D replays A) over all keys/checkpoints",
    }
