"""Checkpointed Path-C B=1 behavioral carryover body (ITR-01-R3-A)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from routerinterp.fidelity.behavioral_carryover import (
    AGREEMENT_MIN,
    evaluate_carryover_agreement_gates,
    load_archived_predictions_index,
    select_behavioral_subset,
)
from routerinterp.fidelity.behavioral_r3a_estimate import (
    GPU_RUN_ID,
    PINNED_TORCH_CUDA,
)
from routerinterp.fidelity.behavioral_r3a_preflight import (
    verify_checkpoint_provenance_pins,
    verify_torch_report,
)
from routerinterp.fidelity.behavioral_scoring import (
    _load_archived_pred_map,
    _pred_from_nlls,
    load_archived_frozen_pred_map,
    score_choices_b1,
)
from routerinterp.fidelity.datasets import (
    acquire_arc_easy,
    acquire_hellaswag,
    load_normalized_jsonl,
)
from routerinterp.fidelity.frozen_expert import (
    parse_arc_easy_row,
    render_arc_easy_example,
)
from routerinterp.fidelity.hellaswag import (
    parse_hellaswag_row,
    render_hellaswag_example,
)
from routerinterp.fidelity.item_checkpoint import (
    CheckpointManifest,
    ItemCheckpointStore,
)
from routerinterp.fidelity.numerical_policy import (
    POLICY_ID,
    SCIENTIFIC_BATCH_SIZE,
    SCIENTIFIC_ROW_INDEX,
    apply_locked_path_c,
    assert_matched_contrast_geometry,
    assert_optimizations_disabled,
    assert_scientific_batch_geometry,
    bounded_fidelity_claim,
    locked_policy_dict,
)
from routerinterp.fidelity.tokenizer_prompts import ensure_pinned_tokenizer
from routerinterp.models.pins import load_huginn_pins
from routerinterp.runtime.huginn import HuginnMinimal


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _assert_choice_batch_geometry(
    choices: list[Any],
    *,
    device: torch.device,
    context: str,
) -> None:
    """Every choice is scored at B=1 / row 0 under matched 2-D token shapes."""
    rows: list[Tensor] = []
    for i, choice in enumerate(choices):
        tokens = torch.tensor([choice.input_ids], dtype=torch.long, device=device)
        assert_scientific_batch_geometry(
            tokens,
            expected_batch=SCIENTIFIC_BATCH_SIZE,
            expected_row=SCIENTIFIC_ROW_INDEX,
            context=f"{context}:choice{i}",
        )
        if tokens.ndim != 2 or tokens.shape[0] != 1:
            raise RuntimeError(
                f"{context}:choice{i}: expected shape (1, T), got {tuple(tokens.shape)}"
            )
        rows.append(tokens)
    # Matched batch/row/policy across first two choices when present.
    if len(rows) >= 2:
        assert_matched_contrast_geometry(
            tokens_a=rows[0],
            tokens_b=rows[1],
            row_a=SCIENTIFIC_ROW_INDEX,
            row_b=SCIENTIFIC_ROW_INDEX,
            context=f"{context}:matched_choices",
        )


def _carryover_manifest(
    *,
    dataset_sha256: str,
    git_commit_sha: str,
    run_id: str,
    n_expected: int,
) -> CheckpointManifest:
    pins = load_huginn_pins()
    return CheckpointManifest(
        benchmark="itr01_r3a_path_c_b1_carryover",
        split="subset",
        n_expected=n_expected,
        dataset_sha256=dataset_sha256,
        protocol_id="ITR-01-R3-A-path-C-B1-v1",
        item_id_field="item_key",
        deterministic_order="sorted_item_key",
        freeze_expert_identities=None,
        seed=20261214,
        model_revision=pins.hub_revision,
        model_checkpoint_id=pins.checkpoint_id,
        scoring_protocol="path_c_b1_per_choice",
        git_commit_sha=git_commit_sha,
        run_id=run_id,
        execution_provenance={
            "policy_id": POLICY_ID,
            "path_id": "C",
            "batch_size": SCIENTIFIC_BATCH_SIZE,
            "row_index": SCIENTIFIC_ROW_INDEX,
            "pinned_torch_cuda": PINNED_TORCH_CUDA,
        },
    )


def run_path_c_b1_carryover_checkpointed(
    model: nn.Module,
    *,
    device: torch.device,
    checkpoint_root: Path,
    git_commit_sha: str,
    run_id: str = GPU_RUN_ID,
    tokenizer=None,
    on_durable_flush: Callable[[], None] | None = None,
    enforce_locked_path: bool = True,
    require_cuda_torch_pin: bool = True,
) -> dict[str, Any]:
    """Score the 500-item subset with per-item durable checkpoints + volume flush."""
    assert_optimizations_disabled(
        intervention_batching=False,
        prefix_cache=False,
        context="itr01_r3a_carryover",
    )
    torch_report = verify_torch_report(require_cuda_pin=require_cuda_torch_pin)
    if not torch_report.get("ok"):
        raise RuntimeError(f"torch pin failed: {torch_report}")
    provenance = verify_checkpoint_provenance_pins()

    policy_meta: dict[str, Any] = {"policy_id": POLICY_ID}
    if enforce_locked_path:
        if not isinstance(model, HuginnMinimal):
            raise TypeError("locked path-C enforcement requires HuginnMinimal")
        policy_meta = apply_locked_path_c(model)

    tok = tokenizer or ensure_pinned_tokenizer()
    subset = select_behavioral_subset()
    hs_meta = acquire_hellaswag()
    arc_meta = acquire_arc_easy()
    hs_rows = load_normalized_jsonl(Path(hs_meta["normalized_jsonl"]))
    arc_rows = load_normalized_jsonl(Path(arc_meta["normalized_jsonl"]))

    archived = load_archived_predictions_index()
    hs_arch = _load_archived_pred_map(Path(archived["hellaswag_results"]))
    arc_arch = _load_archived_pred_map(Path(archived["arc_easy_paired_results"]))
    arc_froz_arch = load_archived_frozen_pred_map(
        Path(archived["arc_easy_paired_results"])
    )

    hs_idxs = list(subset["hellaswag_indices"])
    arc_idxs = list(subset["arc_easy_indices"])
    items: list[dict[str, Any]] = []
    for idx in hs_idxs:
        items.append(
            {
                "item_key": f"hellaswag:{idx}",
                "benchmark": "hellaswag",
                "index": idx,
            }
        )
    for idx in arc_idxs:
        items.append(
            {
                "item_key": f"arc_easy:{idx}",
                "benchmark": "arc_easy",
                "index": idx,
            }
        )

    dataset_sha256 = _sha256_text(
        json.dumps(
            {
                "hs": hs_meta["normalized_sha256"],
                "arc": arc_meta["normalized_sha256"],
                "selection": subset["selection_sha256"],
                "archived_hs": archived.get("hellaswag_sha256"),
                "archived_arc": archived.get("arc_easy_sha256"),
            },
            sort_keys=True,
        )
    )
    manifest = _carryover_manifest(
        dataset_sha256=dataset_sha256,
        git_commit_sha=git_commit_sha,
        run_id=run_id,
        n_expected=len(items),
    )
    store = ItemCheckpointStore(
        Path(checkpoint_root),
        manifest=manifest,
        on_durable_flush=on_durable_flush,
        flush_every=1,
    )

    pending = store.pending_items(items)
    for item in pending:
        key = str(item["item_key"])
        idx = int(item["index"])
        if item["benchmark"] == "hellaswag":
            arch_pred = hs_arch.get(str(idx))
            if arch_pred is None:
                raise RuntimeError(
                    f"missing archived HellaSwag prediction for index={idx}; "
                    "self-substitution is forbidden"
                )
            ex = parse_hellaswag_row(hs_rows[idx], index=idx)
            choices, label = render_hellaswag_example(ex, tok)
            _assert_choice_batch_geometry(
                choices, device=device, context=f"hellaswag:{idx}"
            )
            nlls = score_choices_b1(model, choices, device=device)
            row = _pred_from_nlls(nlls, label)
            store.append_result(
                {
                    "item_key": key,
                    "benchmark": "hellaswag",
                    "index": idx,
                    "label": label,
                    "pred": row["pred"],
                    "nlls": nlls,
                    "archived_pred": arch_pred,
                    "batch_size": SCIENTIFIC_BATCH_SIZE,
                    "row_index": SCIENTIFIC_ROW_INDEX,
                    "policy_id": POLICY_ID,
                }
            )
        else:
            if str(idx) not in arc_arch:
                raise RuntimeError(
                    f"missing archived ARC-Easy baseline prediction for index={idx}"
                )
            if str(idx) not in arc_froz_arch:
                raise RuntimeError(
                    f"missing archived ARC-Easy frozen prediction for index={idx}"
                )
            ex = parse_arc_easy_row(arc_rows[idx], index=idx)
            choices, label = render_arc_easy_example(ex, tok)
            _assert_choice_batch_geometry(
                choices, device=device, context=f"arc_easy:{idx}"
            )
            nll_nat = score_choices_b1(
                model, choices, device=device, freeze_expert_identities=False
            )
            nll_froz = score_choices_b1(
                model, choices, device=device, freeze_expert_identities=True
            )
            nat = _pred_from_nlls(nll_nat, label)
            froz = _pred_from_nlls(nll_froz, label)
            store.append_result(
                {
                    "item_key": key,
                    "benchmark": "arc_easy",
                    "index": idx,
                    "label": label,
                    "natural": nat,
                    "frozen": froz,
                    "archived_baseline_pred": arc_arch[str(idx)],
                    "archived_frozen_pred": arc_froz_arch[str(idx)],
                    "batch_size": SCIENTIFIC_BATCH_SIZE,
                    "row_index": SCIENTIFIC_ROW_INDEX,
                    "policy_id": POLICY_ID,
                }
            )

    store.flush_durable()
    expected_ids = [str(i["item_key"]) for i in items]
    coverage = store.coverage_report(expected_ids)
    completed = store.load_completed()

    hs_preds: list[int] = []
    hs_arch_preds: list[int] = []
    arc_nat: list[int] = []
    arc_froz: list[int] = []
    arc_arch_nat: list[int] = []
    arc_arch_froz: list[int] = []
    details_hs: list[dict[str, Any]] = []
    details_arc: list[dict[str, Any]] = []
    for item in items:
        key = str(item["item_key"])
        row = completed.get(key)
        if row is None:
            continue
        if item["benchmark"] == "hellaswag":
            hs_preds.append(int(row["pred"]))
            hs_arch_preds.append(int(row["archived_pred"]))
            details_hs.append(row)
        else:
            arc_nat.append(int(row["natural"]["pred"]))
            arc_froz.append(int(row["frozen"]["pred"]))
            arc_arch_nat.append(int(row["archived_baseline_pred"]))
            arc_arch_froz.append(int(row["archived_frozen_pred"]))
            details_arc.append(row)

    gates = evaluate_carryover_agreement_gates(
        hellaswag_preds_a=hs_arch_preds,
        hellaswag_preds_b=hs_preds,
        arc_natural_preds_a=arc_arch_nat,
        arc_natural_preds_b=arc_nat,
        arc_frozen_preds_a=arc_arch_froz,
        arc_frozen_preds_b=arc_froz,
    )
    ok_coverage = bool(coverage.get("complete_dataset_coverage"))
    ok_scientific = bool(gates.get("ok")) and ok_coverage
    return {
        "schema": "itr01_r3a_path_c_b1_carryover_v1",
        "task_id": "ITR-01-R3-A",
        "run_id": run_id,
        "git_commit_sha": git_commit_sha,
        "path_id": "C",
        "scoring": "b1_per_choice",
        "subset_selection_sha256": subset.get("selection_sha256"),
        "n_hellaswag": len(hs_idxs),
        "n_arc_easy": len(arc_idxs),
        "agreement_min": AGREEMENT_MIN,
        "archived_vs_path_c_b1": gates,
        "coverage": coverage,
        "ok_coverage": ok_coverage,
        "ok_scientific": ok_scientific,
        "stop_on_gate_failure": True,
        "numerical_policy": locked_policy_dict(),
        "bounded_fidelity_claim": bounded_fidelity_claim(),
        "path_c_enforcement": policy_meta,
        "torch": torch_report,
        "checkpoint_provenance_pins": provenance,
        "manifest": manifest.to_dict(),
        "checkpoint_root": str(checkpoint_root),
        "hellaswag_details": details_hs,
        "arc_details": details_arc,
        "volume_flush_observed": on_durable_flush is not None,
        "ok": ok_scientific,
    }
