"""Executable T008 instrumentation validation campaign (prepare + CPU smoke).

GPU pretrained execution is prepared but not launched in T008-A.
"""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import Tensor

from routerinterp.architecture.prefix_cache_path_c import validate_prefix_cache_exact
from routerinterp.architecture.reinjection import verify_injection_equation
from routerinterp.fidelity.differential_harness import site_identity_disagreement_rate
from routerinterp.fidelity.numerical_policy import POLICY_ID
from routerinterp.instrumentation.conditions import (
    clamp_to_self_identity,
    replay_to_self_identity,
    run_causal_condition,
    run_causal_pack,
)
from routerinterp.instrumentation.hooks import (
    assert_complete_measurement_records,
    enrich_injection_boundaries,
    verify_injection_against_captured,
)
from routerinterp.instrumentation.positive_control import (
    ENGINEERING_POSITIVE_CONTROL_ID,
    engineering_representation_delta,
    run_engineering_positive_control,
)
from routerinterp.runtime.huginn import HuginnMinimal
from routerinterp.validation.t008_preregistration import (
    N_REPEATS_ROUTING_STABILITY,
    engineering_intervention_window_doc,
    suite_sample_sizes,
)


def _max_abs(a: Tensor, b: Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


@torch.inference_mode()
def hooked_vs_unhooked_equality(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    identical_batch_init: bool = True,
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare hooked causal execution against the original runtime.

    Original runtime: ``model(..., return_intermediates=True)``.
    Hooked causal: condition-A instrumentation path.
    Compares logits, final hidden, routing identities, and normalized weights.
    Also checks unhooked logits match both paths.
    """
    unhooked_logits = model(tokens, return_intermediates=False)
    original = model(tokens, return_intermediates=True)
    assert isinstance(unhooked_logits, Tensor)
    assert isinstance(original, dict)
    causal = run_causal_condition(
        model,
        tokens,
        condition="A",
        intervention_iteration=0,
        identical_batch_init=identical_batch_init,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )

    logits_orig = original["logits"]
    logits_causal = causal.logits
    assert logits_causal is not None
    logits_vs_unhooked = bool(torch.equal(unhooked_logits, logits_orig))
    logits_causal_eq = bool(torch.equal(logits_orig, logits_causal))

    orig_routing = original["routing"]
    indices_exact = True
    weights_exact = True
    if set(orig_routing.keys()) != set(causal.routing.keys()):
        indices_exact = False
        weights_exact = False
    else:
        for key in orig_routing:
            if not torch.equal(orig_routing[key].indices, causal.routing[key].indices):
                indices_exact = False
            if not torch.equal(orig_routing[key].scores, causal.routing[key].scores):
                weights_exact = False

    # Hidden: end-of-core vs post-recurrence state; coda hidden vs original hidden.
    state_after = original.get("state_after_recurrences")
    eoc_max_abs = 0.0
    eoc_eq = False
    if state_after is not None and causal.end_of_core_states:
        last_it = max(causal.end_of_core_states)
        eoc = causal.end_of_core_states[last_it]
        if eoc.shape == state_after.shape:
            eoc_max_abs = _max_abs(eoc, state_after)
            eoc_eq = eoc_max_abs == 0.0
    causal_final = causal.extras.get("final_hidden")
    orig_final = original.get("hidden")
    final_max_abs = 0.0
    final_eq = False
    if causal_final is not None and orig_final is not None:
        if causal_final.shape == orig_final.shape:
            final_max_abs = _max_abs(causal_final, orig_final)
            final_eq = final_max_abs == 0.0
    hidden_eq = eoc_eq and final_eq

    ok = (
        logits_vs_unhooked
        and logits_causal_eq
        and indices_exact
        and weights_exact
        and hidden_eq
        and _max_abs(unhooked_logits, logits_causal) == 0.0
    )
    return {
        "ok": ok,
        "logits_unhooked_vs_original_exact": logits_vs_unhooked,
        "logits_causal_vs_original_exact": logits_causal_eq,
        "logits_max_abs_causal_vs_unhooked": _max_abs(unhooked_logits, logits_causal),
        "routing_indices_exact": indices_exact,
        "routing_normalized_weights_exact": weights_exact,
        "hidden_states_exact": hidden_eq,
        "end_of_core_vs_state_after_max_abs": eoc_max_abs,
        "final_hidden_max_abs": final_max_abs,
        "n_routing_sites": len(causal.routing),
        "identical_batch_init": identical_batch_init,
        "load_meta_propagated": load_meta is not None,
        "compared_fields": [
            "logits",
            "hidden_states",
            "routing_indices",
            "normalized_weights",
        ],
    }


@torch.inference_mode()
def routing_stability_b1(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    n_repeats: int = 5,
) -> dict[str, Any]:
    """Repeated B=1 forwards must yield identical routing decisions."""
    if tokens.shape[0] != 1:
        raise ValueError("routing stability requires B=1")
    from routerinterp.validation.t008_pooled import pool_observed_repeat_floor

    refs: list[dict[Any, Any]] = []
    for _ in range(n_repeats):
        out = model(tokens, return_intermediates=True)
        assert isinstance(out, dict)
        refs.append(out["routing"])
    base = refs[0]
    all_exact = True
    per_repeat: list[dict[str, Any]] = []
    for i, routing in enumerate(refs[1:], start=1):
        if set(routing.keys()) != set(base.keys()):
            all_exact = False
            per_repeat.append({"repeat": i, "ok": False, "reason": "key_mismatch"})
            continue
        site_ok = True
        n_dis = 0
        n_tok = 0
        for key in base:
            d = site_identity_disagreement_rate(base[key].indices, routing[key].indices)
            n_dis += int(d["n_disagree"])
            n_tok += int(d["n_tokens"])
            if not torch.equal(base[key].indices, routing[key].indices):
                site_ok = False
            if not torch.equal(base[key].scores, routing[key].scores):
                site_ok = False
        all_exact = all_exact and site_ok and n_dis == 0
        per_repeat.append(
            {
                "repeat": i,
                "ok": site_ok and n_dis == 0,
                "n_disagree": n_dis,
                "n_tokens": n_tok,
            }
        )
    observed_floor = pool_observed_repeat_floor(refs)
    return {
        "ok": all_exact and bool(observed_floor.get("ok")),
        "n_repeats": n_repeats,
        "batch_size": 1,
        "per_repeat": per_repeat,
        "observed_floor": observed_floor,
        "require_exact_identity": True,
        "preregistered_repeats": N_REPEATS_ROUTING_STABILITY,
    }


@torch.inference_mode()
def clamp_and_replay_identity(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    intervention_iteration: int = 0,
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    clamp = clamp_to_self_identity(
        model,
        tokens,
        intervention_iteration=intervention_iteration,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    replay = replay_to_self_identity(
        model,
        tokens,
        intervention_iteration=intervention_iteration,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    return {
        "ok": bool(clamp.get("ok")) and bool(replay.get("ok")),
        "clamp_to_self": clamp,
        "replay_to_self": replay,
        "load_meta_propagated": load_meta is not None,
    }


@torch.inference_mode()
def complete_abcd_causal_execution(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    intervention_iteration: int = 0,
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    delta = engineering_representation_delta(model, scale=0.05, seed=1)
    pack = run_causal_pack(
        model,
        tokens,
        intervention_iteration=intervention_iteration,
        representation_delta=delta,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    records_ok = True
    record_reports: dict[str, Any] = {}
    for label in ("A", "B", "C", "D"):
        rec = pack["conditions"][label]
        report = assert_complete_measurement_records(
            rec, context=f"causal_{label}"
        )
        record_reports[label] = report
        records_ok = records_ok and bool(report["ok"])
    load_ok = all(
        bool(pack["conditions"][lab].extras.get("load_meta_propagated"))
        for lab in ("A", "B", "C", "D")
    ) or load_meta is None
    return {
        "ok": bool(pack.get("ok", True)) and records_ok and load_ok,
        "estimands_present": list(pack.get("estimands_available") or []),
        "measurement_records": record_reports,
        "complete_finite_records": records_ok,
        "load_meta_propagated_all_conditions": load_ok,
    }


@torch.inference_mode()
def reinjection_equation_verification(
    model: HuginnMinimal,
    tokens: Tensor,
) -> dict[str, Any]:
    out = model(tokens, return_intermediates=True)
    assert isinstance(out, dict)
    boundaries = out["injection_boundaries"]
    embeds = out["input_embeds"]
    records = enrich_injection_boundaries(model, boundaries, embeds)
    rows: list[dict[str, Any]] = []
    all_ok = True
    for rec in records:
        captured = verify_injection_against_captured(model, rec, embeds)
        live = verify_injection_equation(
            model.input_injection,
            rec.before_injection,
            embeds,
            bf16_atol=2e-2,
        )
        row_ok = bool(captured["ok"]) and bool(live.get("ok", True))
        all_ok = all_ok and row_ok
        rows.append({"iteration": rec.iteration, "captured": captured, "live": live})
    return {"ok": all_ok and bool(rows), "boundaries": rows}


@torch.inference_mode()
def predetermined_positive_control(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    intervention_iteration: int = 0,
    allow_cpu_fixture: bool = True,
    load_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run frozen expert-0 / +5 bias control (CPU fixture or pretrained)."""
    result = run_engineering_positive_control(
        model,
        tokens,
        intervention_iteration=intervention_iteration,
        target_expert_id=0,
        logit_bias=5.0,
        run_zero_bias_control=True,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    window = engineering_intervention_window_doc()
    return {
        "ok": bool(result.get("ok")),
        "control_id": ENGINEERING_POSITIVE_CONTROL_ID,
        "target_expert_id": 0,
        "logit_bias": 5.0,
        "result": result,
        "engineering_intervention_window": window,
        "zero_bias_mandatory": True,
    }


@torch.inference_mode()
def prefix_cache_equivalence(
    model: HuginnMinimal,
    tokens_by_len: dict[int, Tensor],
    *,
    completed_recurrences: tuple[int, ...] = (2, 4),
) -> dict[str, Any]:
    """Prefix-cache vs uncached across lengths and recurrence boundaries."""
    rows: list[dict[str, Any]] = []
    all_ok = True
    loop_times = int(model.cfg.loop_times)
    for cr in completed_recurrences:
        if cr >= loop_times:
            continue
        for seq_len, tokens in sorted(tokens_by_len.items()):
            for kind in ("h1_three_layer", "h2_full_tail"):
                rep = validate_prefix_cache_exact(
                    model,
                    tokens,
                    kind=kind,  # type: ignore[arg-type]
                    completed_recurrences=cr,
                )
                ok = bool(rep.get("exact_agreement"))
                all_ok = all_ok and ok
                rows.append(
                    {
                        "kind": kind,
                        "completed_recurrences": cr,
                        "seq_len": seq_len,
                        "exact_agreement": ok,
                        "detail": {
                            "exact_agreement": rep.get("exact_agreement"),
                            "ok": rep.get("ok"),
                            "expert_identities_and_weights_ok": (
                                (rep.get("expert_identities_and_weights") or {}).get(
                                    "ok"
                                )
                            ),
                            "hidden_exact": (rep.get("hidden_states") or {}).get(
                                "exact"
                            ),
                            "logits_exact": (rep.get("final_logits") or {}).get(
                                "exact"
                            ),
                        },
                    }
                )
    return {
        "ok": all_ok and bool(rows),
        "n_comparisons": len(rows),
        "comparisons": rows,
        "diverse_natural_text_inputs": True,
        "multiple_recurrence_boundaries": list(completed_recurrences),
    }


@torch.inference_mode()
def throughput_and_peak_memory(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    warmup: int = 1,
    timed: int = 2,
) -> dict[str, Any]:
    """Hooked vs unhooked throughput and optional peak GPU memory."""
    device = tokens.device
    use_cuda = device.type == "cuda" and torch.cuda.is_available()

    def _run(hooked: bool) -> dict[str, float]:
        for _ in range(warmup):
            _ = model(tokens, return_intermediates=hooked)
        if use_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(timed):
            _ = model(tokens, return_intermediates=hooked)
        if use_cuda:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        n_tokens = int(tokens.numel()) * timed
        peak = None
        if use_cuda:
            peak = torch.cuda.max_memory_allocated(device) / (1024**3)
        return {
            "elapsed_s": elapsed,
            "tokens_per_sec": n_tokens / max(elapsed, 1e-9),
            "peak_gpu_memory_gib": peak if peak is not None else float("nan"),
        }

    unhooked = _run(False)
    hooked = _run(True)
    return {
        "ok": True,
        "unhooked": unhooked,
        "hooked": hooked,
        "cuda": use_cuda,
        "seq_len": int(tokens.shape[1]),
        "batch_size": int(tokens.shape[0]),
    }


def campaign_suite_plan() -> dict[str, Any]:
    """Declare the full validation suite for research-lead approval."""
    return {
        "task_id": "T008",
        "prepare_task_id": "T008-A-R2",
        "policy_id": POLICY_ID,
        "tests": [
            "hooked_vs_unhooked_equality",
            "routing_stability_b1",
            "clamp_and_replay_identity",
            "complete_abcd_causal_execution",
            "reinjection_equation_verification",
            "predetermined_positive_control",
            "prefix_cache_equivalence",
            "throughput_and_peak_memory",
        ],
        "positive_control": {
            "control_id": ENGINEERING_POSITIVE_CONTROL_ID,
            "target_expert_id": 0,
            "logit_bias": 5.0,
            "window": engineering_intervention_window_doc(),
        },
        "intervention_batching_enabled": False,
        "cpu_fixture_allowance_in_pretrained": False,
        "paid_execution_in_t008_a": False,
        "routing_stability_repeats": N_REPEATS_ROUTING_STABILITY,
        "suite_sample_sizes": suite_sample_sizes(),
        "ok": True,
    }


@torch.inference_mode()
def run_cpu_fixture_campaign_smoke(
    model: HuginnMinimal,
    tokens: Tensor,
) -> dict[str, Any]:
    """Deterministic CPU-fixture smoke covering every campaign test family."""
    results: dict[str, Any] = {}
    results["hooked_vs_unhooked"] = hooked_vs_unhooked_equality(model, tokens)
    results["routing_stability_b1"] = routing_stability_b1(
        model, tokens, n_repeats=N_REPEATS_ROUTING_STABILITY
    )
    results["clamp_replay"] = clamp_and_replay_identity(model, tokens)
    results["abcd"] = complete_abcd_causal_execution(model, tokens)
    results["reinjection"] = reinjection_equation_verification(model, tokens)
    results["positive_control"] = predetermined_positive_control(model, tokens)
    # Tiny fixtures: short recurrence set + single length.
    results["prefix_cache"] = prefix_cache_equivalence(
        model,
        {int(tokens.shape[1]): tokens},
        completed_recurrences=(1,) if model.cfg.loop_times > 1 else (),
    )
    results["throughput_memory"] = throughput_and_peak_memory(
        model, tokens, warmup=0, timed=1
    )
    ok = all(bool(v.get("ok")) for v in results.values())
    return {
        "ok": ok,
        "runtime_mode": "cpu_fixture_smoke",
        "results": results,
        "campaign_plan": campaign_suite_plan(),
        "note": (
            "CPU-fixture smoke only; pretrained Path-C campaign requires "
            "authorized L40S execution after research-lead approval."
        ),
    }


class MandatoryGateFailure(RuntimeError):
    """Raised to stop the campaign immediately on a failed mandatory gate."""

    def __init__(self, gate: str, detail: dict[str, Any]):
        self.gate = gate
        self.detail = detail
        super().__init__(f"mandatory gate failed: {gate}")


def verify_prompt_coverage(
    catalog: dict[str, Any],
    completed_prompt_ids: list[str],
) -> dict[str, Any]:
    """Require complete coverage of the preregistered 32-prompt catalog."""
    expected = [p["prompt_id"] for p in catalog["prompts"]]
    got = list(completed_prompt_ids)
    missing = sorted(set(expected) - set(got))
    extra = sorted(set(got) - set(expected))
    by_bin: dict[int, int] = {}
    for p in catalog["prompts"]:
        if p["prompt_id"] in got:
            by_bin[int(p["seq_bin"])] = by_bin.get(int(p["seq_bin"]), 0) + 1
    ok = not missing and not extra and len(got) == len(expected)
    return {
        "ok": ok,
        "n_expected": len(expected),
        "n_completed": len(got),
        "missing": missing,
        "extra": extra,
        "coverage_by_bin": {str(k): v for k, v in sorted(by_bin.items())},
        "complete": ok,
    }


@torch.inference_mode()
def run_prompt_validation_cell(
    model: HuginnMinimal,
    prompt: dict[str, Any],
    tokens: Tensor,
    *,
    allow_cpu_fixture: bool,
    load_meta: dict[str, Any] | None,
    stop_on_gate_failure: bool = True,
) -> dict[str, Any]:
    """Run per-prompt mandatory gates; optionally stop immediately on failure."""
    from routerinterp.validation.t008_pooled import (
        compare_to_numerical_floor,
        pool_routing_disagreement_within_prompt,
    )
    from routerinterp.validation.t008_preregistration import (
        N_REPEATS_ROUTING_STABILITY as _N_REPEATS,
    )

    cell: dict[str, Any] = {
        "prompt_id": prompt["prompt_id"],
        "seq_bin": prompt["seq_bin"],
        "text_sha256": prompt["text_sha256"],
        "token_ids_sha256": prompt["token_ids_sha256"],
    }
    hooked = hooked_vs_unhooked_equality(
        model,
        tokens,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    cell["hooked_vs_original"] = hooked
    if stop_on_gate_failure and not hooked.get("ok"):
        raise MandatoryGateFailure("hooked_vs_original", hooked)

    # Identity pooled disagreement: original vs causal A must be exact zero.
    original = model(tokens, return_intermediates=True)
    assert isinstance(original, dict)
    causal = run_causal_condition(
        model,
        tokens,
        condition="A",
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    pooled = pool_routing_disagreement_within_prompt(
        original["routing"], causal.routing
    )
    # Exact-zero identity gate is independent of the observed numerical floor.
    identity_cmp = compare_to_numerical_floor(
        treatment_pooled_rate=pooled.get("pooled_rate"),
        floor_pooled_rate=0.0,
        treatment_denominator=pooled.get("pooled_denominator"),
        floor_denominator=pooled.get("pooled_denominator"),
        identity_contrast=True,
    )
    cell["pooled_identity"] = {"pool": pooled, "identity_comparison": identity_cmp}
    if stop_on_gate_failure and not identity_cmp.get("passed"):
        raise MandatoryGateFailure("pooled_identity", cell["pooled_identity"])

    stability = routing_stability_b1(
        model, tokens, n_repeats=_N_REPEATS
    )
    cell["routing_stability_b1"] = stability
    if stop_on_gate_failure and not stability.get("ok"):
        raise MandatoryGateFailure("routing_stability_b1", stability)
    if stop_on_gate_failure and int(stability.get("n_repeats") or 0) != _N_REPEATS:
        raise MandatoryGateFailure(
            "routing_stability_repeats",
            {"n_repeats": stability.get("n_repeats"), "required": _N_REPEATS},
        )

    observed_floor = stability.get("observed_floor") or {}
    floor_cmp = compare_to_numerical_floor(
        treatment_pooled_rate=pooled.get("pooled_rate"),
        floor_pooled_rate=observed_floor.get("pooled_rate"),
        treatment_denominator=pooled.get("pooled_denominator"),
        floor_denominator=observed_floor.get("pooled_denominator"),
        identity_contrast=False,
    )
    cell["observed_numerical_floor"] = {
        "floor": observed_floor,
        "treatment_pool": pooled,
        "floor_comparison": floor_cmp,
        "synthetic_zero_floor": False,
    }
    if stop_on_gate_failure and not floor_cmp.get("passed"):
        raise MandatoryGateFailure(
            "observed_numerical_floor", cell["observed_numerical_floor"]
        )

    clamp = clamp_and_replay_identity(
        model,
        tokens,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    cell["clamp_replay"] = clamp
    if stop_on_gate_failure and not clamp.get("ok"):
        raise MandatoryGateFailure("clamp_replay", clamp)

    abcd = complete_abcd_causal_execution(
        model,
        tokens,
        allow_cpu_fixture=allow_cpu_fixture,
        load_meta=load_meta,
    )
    cell["abcd"] = abcd
    if stop_on_gate_failure and not abcd.get("ok"):
        raise MandatoryGateFailure("abcd", abcd)

    reinj = reinjection_equation_verification(model, tokens)
    cell["reinjection"] = reinj
    if stop_on_gate_failure and not reinj.get("ok"):
        raise MandatoryGateFailure("reinjection", reinj)

    cell["ok"] = True
    return cell


def assert_campaign_matches_preregistration(
    catalog: dict[str, Any],
    prereg: dict[str, Any],
) -> dict[str, Any]:
    """Integration check: executable catalog matches locked prereg."""
    sel = prereg["prompt_selection"]
    errors: list[str] = []
    if int(catalog["n_prompts"]) != int(sel["n_prompts"]):
        errors.append("n_prompts mismatch")
    if list(catalog["seq_bins"]) != list(sel["seq_bins"]):
        errors.append("seq_bins mismatch")
    if int(catalog["seed"]) != int(sel["seed"]):
        errors.append("seed mismatch")
    per_bin = int(catalog["prompts_per_bin"])
    expected_per_bin = int(sel.get("prompts_per_bin") or sel["per_bin_minimum"])
    if per_bin != expected_per_bin:
        errors.append(
            f"prompts_per_bin mismatch: catalog={per_bin} prereg={expected_per_bin}"
        )
    for b in catalog["seq_bins"]:
        n = sum(1 for p in catalog["prompts"] if int(p["seq_bin"]) == int(b))
        if n != per_bin:
            errors.append(f"bin {b} has {n} prompts; expected {per_bin}")
    if prereg.get("retired_per_site_2x_criterion_reinstated") is not False:
        errors.append("2x reinstated")
    if prereg.get("universal_6pct_detection_floor_imposed") is not False:
        errors.append("6pct floor imposed")
    pos = prereg["positive_control_acceptance"]
    if int(pos["target_expert_id"]) != 0 or float(pos["logit_bias"]) != 5.0:
        errors.append("positive control params drifted")
    repeats = int(sel.get("routing_stability_repeats") or 0)
    if repeats != N_REPEATS_ROUTING_STABILITY:
        errors.append("routing_stability_repeats mismatch")
    sizes = prereg.get("suite_sample_sizes") or {}
    if int(sizes.get("per_prompt_identity_prompts") or 0) != int(sel["n_prompts"]):
        errors.append("suite identity sample size mismatch")
    pos_n = int((sizes.get("positive_control") or {}).get("n_prompts") or 0)
    cache_n = int((sizes.get("prefix_cache_validation") or {}).get("n_prompts") or 0)
    if pos_n < 1:
        errors.append("positive-control sample size undocumented")
    if cache_n < 1:
        errors.append("cache-validation sample size undocumented")
    return {
        "ok": not errors,
        "errors": errors,
        "catalog_sha256": catalog.get("catalog_sha256"),
        "prereg_id": prereg.get("prereg_id"),
        "n_prompts": catalog.get("n_prompts"),
        "prompts_per_bin": per_bin,
        "routing_stability_repeats": repeats,
        "suite_sample_sizes": sizes,
    }
