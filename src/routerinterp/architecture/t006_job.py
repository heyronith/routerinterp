"""T006 Path-C GPU scientific body: map, reinjection, prefix-cache."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from routerinterp.architecture.mapping import (
    build_execution_map,
    empirical_router_execution_trace,
    routers_potentially_influenced_by_prior_state,
)
from routerinterp.architecture.natural_tokens import (
    natural_tokens_by_length,
    natural_tokens_report,
)
from routerinterp.architecture.prefix_cache_path_c import revalidate_h1_h2_path_c
from routerinterp.architecture.reinjection import characterize_reinjection_multi_length
from routerinterp.architecture.t006_estimate import SEQUENCE_LENGTHS
from routerinterp.fidelity.numerical_policy import (
    POLICY_ID,
    apply_locked_path_c,
    assert_optimizations_disabled,
    assert_rmsnorm_parameters_bf16,
    locked_policy_dict,
)
from routerinterp.fidelity.tokenizer_prompts import ensure_pinned_tokenizer
from routerinterp.models.pins import load_huginn_pins
from routerinterp.runtime.huginn import HuginnMinimal


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return {
            "_tensor": True,
            "shape": list(obj.shape),
            "dtype": str(obj.dtype),
        }
    if isinstance(obj, float):
        return float(obj)
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    return str(obj)


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def archive_numerical_policy_enforcement(
    model: HuginnMinimal,
    *,
    out_dir: Path,
) -> dict[str, Any]:
    """Archive actual Path-C enforcement output for this pretrained execution."""
    switched = apply_locked_path_c(model)
    rms = assert_rmsnorm_parameters_bf16(model)
    opt = assert_optimizations_disabled(
        intervention_batching=False,
        prefix_cache=False,
        context="t006_pretrained_execution",
    )
    payload = {
        "policy_id": POLICY_ID,
        "locked_policy": locked_policy_dict(),
        "apply_locked_path_c": switched,
        "rmsnorm_bf16_assertions": rms,
        "optimizations_disabled": opt,
        "model_path_label": getattr(model.cfg, "path_label", None),
        "attention_backend": getattr(model.cfg, "attention_backend", None),
        "rmsnorm_affine_gain_mode": getattr(
            model.cfg, "rmsnorm_affine_gain_mode", None
        ),
        "ok": True,
    }
    write_json(out_dir / "numerical_policy_enforcement.json", payload)
    return payload


def run_t006_characterization(
    model: HuginnMinimal,
    *,
    device: torch.device,
    out_dir: Path,
    git_commit_sha: str,
    on_durable_flush: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute architecture mapping, F8 reinjection, and Path-C cache revalidation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    policy = archive_numerical_policy_enforcement(model, out_dir=out_dir)
    if on_durable_flush:
        on_durable_flush()

    execution_map = build_execution_map(model.cfg)
    reachable = routers_potentially_influenced_by_prior_state(model.cfg)
    write_json(out_dir / "execution_map.json", execution_map)
    write_json(out_dir / "routers_prior_state_reachability.json", reachable)
    if on_durable_flush:
        on_durable_flush()

    tok = ensure_pinned_tokenizer()
    tokens_by_length = natural_tokens_by_length(
        SEQUENCE_LENGTHS, tokenizer=tok, device=device
    )
    write_json(
        out_dir / "natural_tokens_report.json",
        natural_tokens_report(tokens_by_length),
    )

    # Empirical router trace at seq=32 (full 112 logical apps).
    trace = empirical_router_execution_trace(model, tokens_by_length[32])
    write_json(out_dir / "router_execution_trace.json", trace)
    if on_durable_flush:
        on_durable_flush()

    reinjection = characterize_reinjection_multi_length(
        model, tokens_by_length, bf16_atol=2e-2
    )
    write_json(out_dir / "reinjection_characterization.json", reinjection)
    if on_durable_flush:
        on_durable_flush()

    cache = revalidate_h1_h2_path_c(
        model, tokens_by_length, measure_throughput=True
    )
    write_json(out_dir / "prefix_cache_revalidation.json", cache)
    if on_durable_flush:
        on_durable_flush()

    pins = load_huginn_pins()
    peak_mem = None
    if device.type == "cuda":
        peak_mem = int(torch.cuda.max_memory_allocated(device))

    summary = {
        "task_id": "T006",
        "ok": True,
        "git_commit_sha": git_commit_sha,
        "policy_id": POLICY_ID,
        "policy_enforcement_ok": bool(policy.get("ok")),
        "sandwich_ok": bool(execution_map["sandwich_verified"]["ok"]),
        "logical_112_ok": bool(
            execution_map["logical_layer_applications_expected_112"]
        ),
        "end_of_core_layer_19_ok": bool(
            execution_map["end_of_core_intervention_site"]["verified"]
        ),
        "router_trace_ok": bool(trace.get("ok")),
        "reinjection_ok": bool(reinjection.get("ok")),
        "prefix_cache_all_exact": bool(cache.get("all_exact_agreement")),
        "prefix_cache_adoption": bool(cache.get("prefix_cache_adoption")),
        "prefix_cache_remains_disabled": not bool(cache.get("prefix_cache_adoption")),
        "intervention_batching_enabled": False,
        "reachability_only_causal_influence_not_demonstrated": True,
        "checkpoint_id": pins.checkpoint_id,
        "hub_revision": pins.hub_revision,
        "wall_seconds": time.perf_counter() - t0,
        "peak_gpu_memory_bytes": peak_mem,
        "sequence_lengths": list(SEQUENCE_LENGTHS),
        "no_sealed_dataset": True,
        "no_H1_H3_tests": True,
        "no_T007": True,
    }
    write_json(out_dir / "SUMMARY.json", summary)
    if on_durable_flush:
        on_durable_flush()
    return summary
