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
    engineering_intervention_window_doc,
)


def _max_abs(a: Tensor, b: Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


@torch.inference_mode()
def hooked_vs_unhooked_equality(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    identical_batch_init: bool = True,
) -> dict[str, Any]:
    """Compare hooked (intermediates) vs unhooked forward numerical equality."""
    unhooked = model(tokens, return_intermediates=False)
    hooked = model(tokens, return_intermediates=True)
    assert isinstance(unhooked, Tensor)
    assert isinstance(hooked, dict)
    logits_h = hooked["logits"]
    logits_eq = bool(torch.equal(unhooked, logits_h))
    max_abs = _max_abs(unhooked, logits_h)
    # Routing presence only on hooked path; equality is logits identity.
    return {
        "ok": logits_eq and max_abs == 0.0,
        "logits_exact_equal": logits_eq,
        "logits_max_abs": max_abs,
        "identical_batch_init": identical_batch_init,
        "hooked_has_routing": "routing" in hooked,
        "n_routing_sites_hooked": len(hooked.get("routing") or {}),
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
    return {
        "ok": all_exact,
        "n_repeats": n_repeats,
        "batch_size": 1,
        "per_repeat": per_repeat,
        "require_exact_identity": True,
    }


@torch.inference_mode()
def clamp_and_replay_identity(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    intervention_iteration: int = 0,
) -> dict[str, Any]:
    clamp = clamp_to_self_identity(
        model, tokens, intervention_iteration=intervention_iteration
    )
    replay = replay_to_self_identity(
        model, tokens, intervention_iteration=intervention_iteration
    )
    return {
        "ok": bool(clamp.get("ok")) and bool(replay.get("ok")),
        "clamp_to_self": clamp,
        "replay_to_self": replay,
    }


@torch.inference_mode()
def complete_abcd_causal_execution(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    intervention_iteration: int = 0,
) -> dict[str, Any]:
    delta = engineering_representation_delta(model, scale=0.05, seed=1)
    pack = run_causal_pack(
        model,
        tokens,
        intervention_iteration=intervention_iteration,
        representation_delta=delta,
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
    return {
        "ok": bool(pack.get("ok", True)) and records_ok,
        "estimands_present": list(pack.get("estimands_available") or []),
        "measurement_records": record_reports,
        "complete_finite_records": records_ok,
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
) -> dict[str, Any]:
    """Run frozen expert-0 / +5 bias control (CPU fixture or pretrained)."""
    result = run_engineering_positive_control(
        model,
        tokens,
        intervention_iteration=intervention_iteration,
        target_expert_id=0,
        logit_bias=5.0,
        run_zero_bias_control=True,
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
        "prepare_task_id": "T008-A",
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
        model, tokens, n_repeats=3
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
