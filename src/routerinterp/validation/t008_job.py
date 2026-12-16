"""T008 pretrained validation job body (T008-A-R2 launch readiness)."""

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
    MandatoryGateFailure,
    campaign_suite_plan,
    predetermined_positive_control,
    prefix_cache_equivalence,
    run_prompt_validation_cell,
    throughput_and_peak_memory,
    verify_prompt_coverage,
)
from routerinterp.validation.t008_estimate import (
    COMPLETED_RECURRENCES_SET,
    SEQUENCE_LENGTHS,
)
from routerinterp.validation.t008_pooled import (
    aggregate_prompt_clustered_rates,
    prompt_clustered_floor_comparison,
)
from routerinterp.validation.t008_preregistration import statistical_preregistration
from routerinterp.validation.t008_prompts import (
    build_prompt_catalog,
    tokens_for_prompt,
    verify_catalog_against_committed,
)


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
    switched = apply_locked_path_c(model)
    cfg_match = assert_cfg_matches_actual_modules(model)
    if not switched["path_switch"].get("cfg_metadata_refreshed"):
        apply_computational_path(model, "C")
        cfg_match = assert_cfg_matches_actual_modules(model)
    flash = require_flash_attention_backend(context="t008_production")
    gates = assert_pretrained_execution_gates(
        model,
        load_meta=load_meta,
        require_cuda_torch_build=True,
    )
    model.load_meta = dict(load_meta)  # type: ignore[attr-defined]
    return {
        "ok": True,
        "placement": placement,
        "path_c": switched,
        "cfg_matches_modules": cfg_match,
        "flash_backend": flash,
        "pretrained_gates": gates,
        "cpu_fixture_allowance": False,
        "load_meta_attached": True,
        "policy_id": POLICY_ID,
    }


@torch.inference_mode()
def run_t008_validation_campaign(
    model: HuginnMinimal,
    *,
    device: torch.device,
    load_meta: dict[str, Any],
    out_dir: Path,
    git_commit_sha: str,
    catalog: dict[str, Any] | None = None,
    tokens_by_len: dict[int, Tensor] | None = None,
    on_durable_flush: Callable[[], None] | None = None,
    stop_on_gate_failure: bool = True,
    paid_execution_authorized: bool = False,
) -> dict[str, Any]:
    """Full pretrained 32-prompt validation with durable per-prompt checkpoints."""
    del tokens_by_len  # catalog-driven; retained for API compatibility
    dtype = next(model.parameters()).dtype
    runtime = enforce_production_runtime(
        model, load_meta=load_meta, device=device, dtype=dtype
    )
    cat = catalog or build_prompt_catalog()
    catalog_check = verify_catalog_against_committed(cat)
    write_json(out_dir / "catalog_sha256_verification.json", catalog_check)
    if on_durable_flush:
        on_durable_flush()
    if not catalog_check.get("ok"):
        raise RuntimeError(
            "remote prompt catalog does not match committed SHA-256; "
            f"refusing to score: {catalog_check}"
        )
    ckpt_root = out_dir / "prompt_checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    completed: list[str] = []
    prompt_rows: list[dict[str, Any]] = []
    identity_pools: list[dict[str, Any]] = []
    floor_rows: list[dict[str, Any]] = []
    treatment_floor_rows: list[dict[str, Any]] = []
    stopped: dict[str, Any] | None = None

    try:
        for prompt in cat["prompts"]:
            tokens = tokens_for_prompt(prompt, device=device)
            assert isinstance(tokens, Tensor)
            cell = run_prompt_validation_cell(
                model,
                prompt,
                tokens,
                allow_cpu_fixture=False,
                load_meta=load_meta,
                stop_on_gate_failure=stop_on_gate_failure,
            )
            completed.append(prompt["prompt_id"])
            prompt_rows.append(cell)
            pool = cell["pooled_identity"]["pool"]
            identity_pools.append(
                {
                    "prompt_id": prompt["prompt_id"],
                    "pooled_rate": pool.get("pooled_rate"),
                    "pooled_denominator": pool.get("pooled_denominator"),
                    "pooled_disagreements": pool.get("pooled_disagreements"),
                    "status": pool.get("status"),
                }
            )
            obs = (cell.get("observed_numerical_floor") or {}).get("floor") or {}
            floor_rows.append(
                {
                    "prompt_id": prompt["prompt_id"],
                    "pooled_rate": obs.get("pooled_rate"),
                    "pooled_denominator": obs.get("pooled_denominator"),
                    "pooled_disagreements": obs.get("pooled_disagreements"),
                    "status": obs.get("status"),
                    "synthetic_zero_floor": False,
                }
            )
            treatment_floor_rows.append(
                {
                    "prompt_id": prompt["prompt_id"],
                    "pooled_rate": pool.get("pooled_rate"),
                    "pooled_denominator": pool.get("pooled_denominator"),
                    "pooled_disagreements": pool.get("pooled_disagreements"),
                    "status": pool.get("status"),
                }
            )
            write_json(ckpt_root / f"{prompt['prompt_id']}.json", cell)
            if on_durable_flush:
                on_durable_flush()
    except MandatoryGateFailure as exc:
        stopped = {
            "gate": exc.gate,
            "detail": exc.detail,
            "completed_before_stop": list(completed),
        }
        write_json(out_dir / "stop_on_gate_failure.json", stopped)
        if on_durable_flush:
            on_durable_flush()

    coverage = verify_prompt_coverage(cat, completed)
    write_json(out_dir / "coverage.json", coverage)
    if on_durable_flush:
        on_durable_flush()

    suite_results: dict[str, Any] = {}
    if stopped is None:
        mid = next(p for p in cat["prompts"] if int(p["seq_bin"]) == 128)
        mid_tokens = tokens_for_prompt(mid, device=device)
        suite_results["positive_control"] = predetermined_positive_control(
            model,
            mid_tokens,
            allow_cpu_fixture=False,
            load_meta=load_meta,
        )
        write_json(
            out_dir / "positive_control.json", suite_results["positive_control"]
        )
        if stop_on_gate_failure and not suite_results["positive_control"].get("ok"):
            stopped = {
                "gate": "positive_control",
                "detail": suite_results["positive_control"],
                "completed_before_stop": list(completed),
            }
            write_json(out_dir / "stop_on_gate_failure.json", stopped)

    if stopped is None:
        by_len: dict[int, Tensor] = {}
        for b in SEQUENCE_LENGTHS:
            sample = next(p for p in cat["prompts"] if int(p["seq_bin"]) == int(b))
            by_len[int(b)] = tokens_for_prompt(sample, device=device)
        suite_results["prefix_cache"] = prefix_cache_equivalence(
            model,
            by_len,
            completed_recurrences=COMPLETED_RECURRENCES_SET,
        )
        write_json(
            out_dir / "prefix_cache_equivalence.json", suite_results["prefix_cache"]
        )
        if stop_on_gate_failure and not suite_results["prefix_cache"].get("ok"):
            stopped = {
                "gate": "prefix_cache",
                "detail": suite_results["prefix_cache"],
                "completed_before_stop": list(completed),
            }
            write_json(out_dir / "stop_on_gate_failure.json", stopped)

    if stopped is None:
        mid = next(p for p in cat["prompts"] if int(p["seq_bin"]) == 128)
        suite_results["throughput_memory"] = throughput_and_peak_memory(
            model, tokens_for_prompt(mid, device=device)
        )
        write_json(
            out_dir / "throughput_memory.json", suite_results["throughput_memory"]
        )

    pooled_agg = aggregate_prompt_clustered_rates(identity_pools)
    clustered_identity = prompt_clustered_floor_comparison(
        identity_pools,
        identity_pools,
        identity_contrast=True,
    )
    clustered_floor = prompt_clustered_floor_comparison(
        treatment_floor_rows,
        floor_rows,
        identity_contrast=False,
    )
    write_json(
        out_dir / "pooled_routing_disagreement.json",
        {
            "aggregate": pooled_agg,
            "clustered_identity": clustered_identity,
            "clustered_observed_floor": clustered_floor,
            "synthetic_zero_floor": False,
            "numerical_floor_source": "observed_repeated_forward_disagreement",
            "identity_exact_zero_gate_preserved": True,
        },
    )
    if on_durable_flush:
        on_durable_flush()

    ok = (
        stopped is None
        and bool(coverage.get("ok"))
        and bool(clustered_identity.get("ok"))
        and bool(clustered_floor.get("ok"))
        and bool(catalog_check.get("ok"))
        and bool(runtime["ok"])
        and all(bool(v.get("ok", True)) for v in suite_results.values())
    )
    summary = {
        "task_id": "T008",
        "prepare_task_id": "T008-A-R2",
        "ok": ok,
        "git_commit_sha": git_commit_sha,
        "policy_id": POLICY_ID,
        "locked_policy": locked_policy_dict(),
        "runtime_enforcement": runtime,
        "catalog_sha256": cat.get("catalog_sha256"),
        "catalog_sha256_verification": catalog_check,
        "n_prompts": cat.get("n_prompts"),
        "coverage": coverage,
        "stopped": stopped,
        "pooled_aggregate": pooled_agg,
        "clustered_identity": {
            "ok": clustered_identity.get("ok"),
            "n_passed": clustered_identity.get("n_passed"),
        },
        "clustered_observed_floor": {
            "ok": clustered_floor.get("ok"),
            "n_passed": clustered_floor.get("n_passed"),
            "synthetic_zero_floor": False,
        },
        "suite": {k: {"ok": v.get("ok")} for k, v in suite_results.items()},
        "campaign_plan": campaign_suite_plan(),
        "statistical_preregistration": statistical_preregistration(),
        "intervention_batching_enabled": False,
        "cpu_fixture_allowance": False,
        "stop_on_gate_failure": stop_on_gate_failure,
        "durable_prompt_checkpoints": str(ckpt_root),
        "n_prompt_rows": len(prompt_rows),
        "no_sealed_dataset": True,
        "no_H1_H3_tests": True,
        "no_T009": True,
        "paid_execution_authorized": bool(paid_execution_authorized),
    }
    write_json(out_dir / "summary.json", summary)
    if on_durable_flush:
        on_durable_flush()
    return summary
