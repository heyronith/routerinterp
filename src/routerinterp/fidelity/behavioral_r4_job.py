"""Path-C enforced full-benchmark scoring bodies (ITR-01-R4).

Reuses S2-I checkpointed scoring loops under the locked numerical policy.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from torch import nn

from routerinterp.fidelity.behavioral_acceptance import (
    evaluate_arc_easy_behavioral,
    evaluate_hellaswag_behavioral,
)
from routerinterp.fidelity.behavioral_r4_estimate import GPU_RUN_ID, PINNED_TORCH_CUDA
from routerinterp.fidelity.datasets import ARC_EASY_N_FULL, HELLASWAG_N_FULL
from routerinterp.fidelity.full_sweep_job import (
    accept_arc_easy_full_result,
    accept_hellaswag_full_result,
    make_arc_easy_store,
    make_hellaswag_store,
    run_arc_easy_paired_checkpointed,
    run_hellaswag_checkpointed,
)
from routerinterp.fidelity.hellaswag import EncodeTokenizer
from routerinterp.fidelity.numerical_policy import (
    POLICY_ID,
    SCIENTIFIC_BATCH_SIZE,
    SCIENTIFIC_ROW_INDEX,
    apply_locked_path_c,
    assert_optimizations_disabled,
    bounded_fidelity_claim,
    locked_policy_dict,
)
from routerinterp.fidelity.reporting import (
    accuracy_ci_from_details,
    paired_intervention_effects,
)
from routerinterp.runtime.huginn import HuginnMinimal

CHECKPOINT_VOLUME_SUBDIR = "eval_checkpoints/itr01_r4"


def r4_checkpoint_root(volume_mount: str | Path, *, benchmark: str) -> Path:
    root = Path(volume_mount) / CHECKPOINT_VOLUME_SUBDIR / benchmark
    root.mkdir(parents=True, exist_ok=True)
    return root


def enforce_path_c(model: nn.Module) -> dict[str, Any]:
    assert_optimizations_disabled(
        intervention_batching=False,
        prefix_cache=False,
        context="itr01_r4_full_behavioral",
    )
    if not isinstance(model, HuginnMinimal):
        raise TypeError("locked path-C enforcement requires HuginnMinimal")
    return apply_locked_path_c(model)


def run_hellaswag_path_c(
    model: nn.Module,
    *,
    tokenizer: EncodeTokenizer,
    items: list[dict[str, Any]],
    checkpoint_root: Path,
    dataset_sha256: str,
    git_commit_sha: str,
    device: Any,
    on_durable_flush: Callable[[], None] | None = None,
    run_id: str = GPU_RUN_ID,
) -> dict[str, Any]:
    policy_meta = enforce_path_c(model)
    store = make_hellaswag_store(
        checkpoint_root,
        dataset_sha256=dataset_sha256,
        n_expected=HELLASWAG_N_FULL,
        git_commit_sha=git_commit_sha,
        run_id=f"{run_id}-hellaswag",
        on_durable_flush=on_durable_flush,
        flush_every=8,
    )
    # Bind Path-C policy into manifest provenance via store already created;
    # record policy alongside scoring result.
    scored = run_hellaswag_checkpointed(
        model,
        tokenizer=tokenizer,
        items=items,
        store=store,
        device=device,
    )
    accept_hellaswag_full_result(scored, expected_n=HELLASWAG_N_FULL)
    behavioral = evaluate_hellaswag_behavioral(float(scored["acc"]))
    details = scored.get("details") or []
    ci = accuracy_ci_from_details(
        [{"acc": float(r["acc"]), "index": int(r["index"])} for r in details]
    )
    return {
        **scored,
        "behavioral_acceptance": behavioral,
        "behavioral_thresholds_passed": bool(behavioral["ok"]),
        "wilson_ci_95": ci,
        "path_c_enforcement": policy_meta,
        "numerical_policy": locked_policy_dict(),
        "bounded_fidelity_claim": bounded_fidelity_claim(),
        "scientific_batch_size": SCIENTIFIC_BATCH_SIZE,
        "scientific_row_index": SCIENTIFIC_ROW_INDEX,
        "policy_id": POLICY_ID,
        "pinned_torch_cuda": PINNED_TORCH_CUDA,
        "scoring_protocol": "hellaswag_native_acc_max_text_len_256",
    }


def run_arc_easy_paired_path_c(
    model: nn.Module,
    *,
    tokenizer: EncodeTokenizer,
    items: list[dict[str, Any]],
    checkpoint_root: Path,
    dataset_sha256: str,
    git_commit_sha: str,
    device: Any,
    on_durable_flush: Callable[[], None] | None = None,
    run_id: str = GPU_RUN_ID,
) -> dict[str, Any]:
    policy_meta = enforce_path_c(model)
    store = make_arc_easy_store(
        checkpoint_root,
        dataset_sha256=dataset_sha256,
        n_expected=ARC_EASY_N_FULL,
        git_commit_sha=git_commit_sha,
        run_id=f"{run_id}-arc-easy",
        on_durable_flush=on_durable_flush,
        flush_every=8,
    )
    scored = run_arc_easy_paired_checkpointed(
        model,
        tokenizer=tokenizer,
        items=items,
        store=store,
        device=device,
    )
    accept_arc_easy_full_result(scored, expected_n=ARC_EASY_N_FULL)
    behavioral = evaluate_arc_easy_behavioral(float(scored["delta_pp"]))
    baseline = scored.get("baseline") or {}
    frozen = scored.get("frozen") or {}
    b_details = baseline.get("details") or []
    f_details = frozen.get("details") or []
    paired = paired_intervention_effects(b_details, f_details)
    paired_slim = {k: v for k, v in paired.items() if k != "item_deltas_pp"}
    return {
        **scored,
        "behavioral_acceptance": behavioral,
        "behavioral_thresholds_passed": bool(behavioral["ok"]),
        "paired_statistics": paired_slim,
        "baseline_wilson_ci_95": accuracy_ci_from_details(b_details),
        "frozen_wilson_ci_95": accuracy_ci_from_details(f_details),
        "path_c_enforcement": policy_meta,
        "numerical_policy": locked_policy_dict(),
        "bounded_fidelity_claim": bounded_fidelity_claim(),
        "scientific_batch_size": SCIENTIFIC_BATCH_SIZE,
        "scientific_row_index": SCIENTIFIC_ROW_INDEX,
        "policy_id": POLICY_ID,
        "pinned_torch_cuda": PINNED_TORCH_CUDA,
        "scoring_protocol": "appendix_c_paired_baseline_vs_frozen",
    }
