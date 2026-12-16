"""T008 pretrained validation job body (prepared; not launched in T008-A)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from routerinterp.fidelity.differential_job import validate_l40s_bf16_placement
from routerinterp.fidelity.numerical_policy import (
    POLICY_ID,
    apply_locked_path_c,
    locked_policy_dict,
)
from routerinterp.fidelity.path_switching import apply_computational_path
from routerinterp.instrumentation.geometry import (
    assert_cfg_matches_actual_modules,
    assert_pretrained_execution_gates,
)
from routerinterp.runtime.flash_backend import require_flash_attention_backend
from routerinterp.runtime.huginn import HuginnMinimal
from routerinterp.validation.t008_campaign import (
    campaign_suite_plan,
    clamp_and_replay_identity,
    complete_abcd_causal_execution,
    hooked_vs_unhooked_equality,
    predetermined_positive_control,
    prefix_cache_equivalence,
    reinjection_equation_verification,
    routing_stability_b1,
    throughput_and_peak_memory,
)
from routerinterp.validation.t008_estimate import (
    COMPLETED_RECURRENCES_SET,
    SEQUENCE_LENGTHS,
)
from routerinterp.validation.t008_preregistration import statistical_preregistration


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def enforce_production_runtime(
    model: HuginnMinimal,
    *,
    load_meta: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Exact torch/L40S/BF16/FlashAttention + Path-C cfg refresh + no fixtures."""
    placement = validate_l40s_bf16_placement(device=device, dtype=dtype)
    # Force Path-C then refresh cfg metadata (in-place switch).
    switched = apply_locked_path_c(model)
    cfg_match = assert_cfg_matches_actual_modules(model)
    if not switched["path_switch"].get("cfg_metadata_refreshed"):
        # Defense in depth if older path_switching is attached.
        apply_computational_path(model, "C")
        cfg_match = assert_cfg_matches_actual_modules(model)
    flash = require_flash_attention_backend(context="t008_production")
    gates = assert_pretrained_execution_gates(
        model,
        load_meta=load_meta,
        require_cuda_torch_build=True,
    )
    return {
        "ok": True,
        "placement": placement,
        "path_c": switched,
        "cfg_matches_modules": cfg_match,
        "flash_backend": flash,
        "pretrained_gates": gates,
        "cpu_fixture_allowance": False,
        "policy_id": POLICY_ID,
    }


@torch.inference_mode()
def run_t008_validation_campaign(
    model: HuginnMinimal,
    *,
    tokens_by_len: dict[int, Tensor],
    device: torch.device,
    load_meta: dict[str, Any],
    out_dir: Path,
    git_commit_sha: str,
    on_durable_flush: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Full pretrained validation body for authorized L40S execution."""
    dtype = next(model.parameters()).dtype
    runtime = enforce_production_runtime(
        model, load_meta=load_meta, device=device, dtype=dtype
    )
    # Prefer mid-length natural-text tokens for identity / positive-control.
    primary_len = (
        128
        if 128 in tokens_by_len
        else sorted(tokens_by_len.keys())[len(tokens_by_len) // 2]
    )
    tokens = tokens_by_len[primary_len]

    results: dict[str, Any] = {}
    results["hooked_vs_unhooked"] = hooked_vs_unhooked_equality(model, tokens)
    write_json(out_dir / "hooked_vs_unhooked.json", results["hooked_vs_unhooked"])
    if on_durable_flush:
        on_durable_flush()

    results["routing_stability_b1"] = routing_stability_b1(model, tokens, n_repeats=5)
    write_json(out_dir / "routing_stability_b1.json", results["routing_stability_b1"])
    if on_durable_flush:
        on_durable_flush()

    results["clamp_replay"] = clamp_and_replay_identity(model, tokens)
    write_json(out_dir / "clamp_replay_identity.json", results["clamp_replay"])
    if on_durable_flush:
        on_durable_flush()

    results["abcd"] = complete_abcd_causal_execution(model, tokens)
    write_json(out_dir / "abcd_causal.json", results["abcd"])
    if on_durable_flush:
        on_durable_flush()

    results["reinjection"] = reinjection_equation_verification(model, tokens)
    write_json(out_dir / "reinjection_verify.json", results["reinjection"])
    if on_durable_flush:
        on_durable_flush()

    results["positive_control"] = predetermined_positive_control(model, tokens)
    write_json(out_dir / "positive_control.json", results["positive_control"])
    if on_durable_flush:
        on_durable_flush()

    results["prefix_cache"] = prefix_cache_equivalence(
        model,
        tokens_by_len,
        completed_recurrences=COMPLETED_RECURRENCES_SET,
    )
    write_json(out_dir / "prefix_cache_equivalence.json", results["prefix_cache"])
    if on_durable_flush:
        on_durable_flush()

    results["throughput_memory"] = throughput_and_peak_memory(model, tokens)
    write_json(out_dir / "throughput_memory.json", results["throughput_memory"])
    if on_durable_flush:
        on_durable_flush()

    ok = all(bool(v.get("ok")) for v in results.values()) and bool(runtime["ok"])
    summary = {
        "task_id": "T008",
        "ok": ok,
        "git_commit_sha": git_commit_sha,
        "policy_id": POLICY_ID,
        "locked_policy": locked_policy_dict(),
        "runtime_enforcement": runtime,
        "primary_seq_len": primary_len,
        "sequence_lengths": list(SEQUENCE_LENGTHS),
        "results": {k: {"ok": v.get("ok")} for k, v in results.items()},
        "detail_paths": {
            "hooked_vs_unhooked": "hooked_vs_unhooked.json",
            "routing_stability_b1": "routing_stability_b1.json",
            "clamp_replay": "clamp_replay_identity.json",
            "abcd": "abcd_causal.json",
            "reinjection": "reinjection_verify.json",
            "positive_control": "positive_control.json",
            "prefix_cache": "prefix_cache_equivalence.json",
            "throughput_memory": "throughput_memory.json",
        },
        "campaign_plan": campaign_suite_plan(),
        "statistical_preregistration": statistical_preregistration(),
        "intervention_batching_enabled": False,
        "cpu_fixture_allowance": False,
        "no_sealed_dataset": True,
        "no_H1_H3_tests": True,
        "no_T009": True,
    }
    write_json(out_dir / "summary.json", summary)
    if on_durable_flush:
        on_durable_flush()
    return summary
