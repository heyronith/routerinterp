"""Path-C-only B=1 behavioral carryover scoring (ITR-01-R3).

Scores choices individually at B=1 under the locked numerical policy and
compares predictions to archived S2-J labels. Self-substitution is forbidden.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from routerinterp.fidelity.behavioral_carryover import (
    AGREEMENT_MIN,
    evaluate_carryover_agreement_gates,
    load_archived_predictions_index,
    select_behavioral_subset,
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
from routerinterp.fidelity.numerical_policy import (
    POLICY_ID,
    SCIENTIFIC_BATCH_SIZE,
    SCIENTIFIC_ROW_INDEX,
    apply_locked_path_c,
    assert_optimizations_disabled,
    assert_scientific_batch_geometry,
    bounded_fidelity_claim,
    locked_policy_dict,
)
from routerinterp.fidelity.tokenizer_prompts import ensure_pinned_tokenizer
from routerinterp.runtime.huginn import HuginnMinimal


def run_path_c_b1_carryover_scoring(
    model: nn.Module,
    *,
    device: torch.device,
    tokenizer=None,
    subset: dict[str, Any] | None = None,
    max_items: int | None = None,
    enforce_locked_path: bool = True,
) -> dict[str, Any]:
    """Score preregistered subset under path C, B=1 only; gate vs archived preds."""
    assert_optimizations_disabled(
        intervention_batching=False,
        prefix_cache=False,
        context="behavioral_path_c_carryover",
    )
    policy_meta: dict[str, Any] = {"policy_id": POLICY_ID}
    if enforce_locked_path:
        if not isinstance(model, HuginnMinimal):
            raise TypeError("locked path-C enforcement requires HuginnMinimal")
        policy_meta = apply_locked_path_c(model)

    tok = tokenizer or ensure_pinned_tokenizer()
    subset = subset or select_behavioral_subset()
    hs_meta = acquire_hellaswag()
    arc_meta = acquire_arc_easy()
    hs_rows = load_normalized_jsonl(Path(hs_meta["normalized_jsonl"]))
    arc_rows = load_normalized_jsonl(Path(arc_meta["normalized_jsonl"]))

    hs_idxs = list(subset["hellaswag_indices"])
    arc_idxs = list(subset["arc_easy_indices"])
    if max_items is not None:
        hs_idxs = hs_idxs[: max(0, max_items // 2)]
        arc_idxs = arc_idxs[: max(0, max_items - len(hs_idxs))]

    archived = load_archived_predictions_index()
    hs_arch = _load_archived_pred_map(Path(archived["hellaswag_results"]))
    arc_arch = _load_archived_pred_map(Path(archived["arc_easy_paired_results"]))
    arc_froz_arch = load_archived_frozen_pred_map(
        Path(archived["arc_easy_paired_results"])
    )

    hs_preds: list[int] = []
    hs_arch_preds: list[int] = []
    hs_details: list[dict[str, Any]] = []
    for idx in hs_idxs:
        arch_pred = hs_arch.get(str(idx))
        if arch_pred is None:
            raise RuntimeError(
                f"missing archived HellaSwag prediction for index={idx}; "
                "self-substitution is forbidden"
            )
        ex = parse_hellaswag_row(hs_rows[idx], index=idx)
        choices, label = render_hellaswag_example(ex, tok)
        # Geometry check on a representative choice tensor shape.
        probe = torch.tensor([choices[0].input_ids], dtype=torch.long, device=device)
        assert_scientific_batch_geometry(
            probe,
            expected_batch=SCIENTIFIC_BATCH_SIZE,
            expected_row=SCIENTIFIC_ROW_INDEX,
            context="hellaswag_b1",
        )
        nlls = score_choices_b1(model, choices, device=device)
        row = _pred_from_nlls(nlls, label)
        hs_preds.append(row["pred"])
        hs_arch_preds.append(arch_pred)
        hs_details.append(
            {
                "index": idx,
                "label": label,
                "pred": row["pred"],
                "nlls": nlls,
                "archived_pred": arch_pred,
                "batch_size": SCIENTIFIC_BATCH_SIZE,
                "row_index": SCIENTIFIC_ROW_INDEX,
            }
        )

    arc_nat_preds: list[int] = []
    arc_froz_preds: list[int] = []
    arc_arch_nat: list[int] = []
    arc_arch_froz: list[int] = []
    arc_details: list[dict[str, Any]] = []
    for idx in arc_idxs:
        if str(idx) not in arc_arch:
            raise RuntimeError(
                f"missing archived ARC-Easy baseline prediction for index={idx}; "
                "self-substitution is forbidden"
            )
        if str(idx) not in arc_froz_arch:
            raise RuntimeError(
                f"missing archived ARC-Easy frozen prediction for index={idx}; "
                "self-substitution is forbidden"
            )
        ex = parse_arc_easy_row(arc_rows[idx], index=idx)
        choices, label = render_arc_easy_example(ex, tok)
        nll_nat = score_choices_b1(
            model, choices, device=device, freeze_expert_identities=False
        )
        nll_froz = score_choices_b1(
            model, choices, device=device, freeze_expert_identities=True
        )
        nat = _pred_from_nlls(nll_nat, label)
        froz = _pred_from_nlls(nll_froz, label)
        arc_nat_preds.append(nat["pred"])
        arc_froz_preds.append(froz["pred"])
        arc_arch_nat.append(arc_arch[str(idx)])
        arc_arch_froz.append(arc_froz_arch[str(idx)])
        arc_details.append(
            {
                "index": idx,
                "label": label,
                "natural": nat,
                "frozen": froz,
                "archived_baseline_pred": arc_arch[str(idx)],
                "archived_frozen_pred": arc_froz_arch[str(idx)],
                "batch_size": SCIENTIFIC_BATCH_SIZE,
                "row_index": SCIENTIFIC_ROW_INDEX,
            }
        )

    gates = evaluate_carryover_agreement_gates(
        hellaswag_preds_a=hs_arch_preds,
        hellaswag_preds_b=hs_preds,
        arc_natural_preds_a=arc_arch_nat,
        arc_natural_preds_b=arc_nat_preds,
        arc_frozen_preds_a=arc_arch_froz,
        arc_frozen_preds_b=arc_froz_preds,
    )
    return {
        "schema": "itr01_r3_path_c_b1_carryover_v1",
        "task_id": "ITR-01-R3",
        "path_id": "C",
        "scoring": "b1_per_choice",
        "subset_selection_sha256": subset.get("selection_sha256"),
        "n_hellaswag": len(hs_idxs),
        "n_arc_easy": len(arc_idxs),
        "agreement_min": AGREEMENT_MIN,
        "archived_vs_path_c_b1": gates,
        "ok_scientific": bool(gates.get("ok")),
        "ok_coverage": len(hs_idxs) + len(arc_idxs)
        == int(subset.get("n_hellaswag", 0)) + int(subset.get("n_arc_easy", 0)),
        "stop_on_gate_failure": True,
        "numerical_policy": locked_policy_dict(),
        "bounded_fidelity_claim": bounded_fidelity_claim(),
        "path_c_enforcement": policy_meta,
        "hellaswag_details": hs_details,
        "arc_details": arc_details,
        "archived_index": {
            "exists": archived.get("exists"),
            "hellaswag_sha256": archived.get("hellaswag_sha256"),
            "arc_easy_sha256": archived.get("arc_easy_sha256"),
        },
        "provenance_fields": [
            "per_item_nlls",
            "predictions",
            "labels",
            "coverage",
            "numerical_policy",
            "subset_selection_sha256",
            "git_commit_sha",
        ],
        "ok": bool(gates.get("ok"))
        and (
            len(hs_idxs) + len(arc_idxs)
            == int(subset.get("n_hellaswag", 0)) + int(subset.get("n_arc_easy", 0))
        ),
    }


def slim_carryover_result(result: dict[str, Any]) -> dict[str, Any]:
    """Drop bulky per-item NLL arrays for SUMMARY while preserving gates."""
    drop = {"hellaswag_details", "arc_details"}
    out = {k: v for k, v in result.items() if k not in drop}
    out["hellaswag_details_n"] = len(result.get("hellaswag_details") or [])
    out["arc_details_n"] = len(result.get("arc_details") or [])
    out["details_archived_separately"] = True
    return out


def write_item_results_jsonl(result: dict[str, Any], path: Path) -> str:
    """Persist per-item NLLs / preds / labels for provenance."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in result.get("hellaswag_details") or []:
            handle.write(
                json.dumps({"benchmark": "hellaswag", **row}, sort_keys=True) + "\n"
            )
        for row in result.get("arc_details") or []:
            handle.write(
                json.dumps({"benchmark": "arc_easy", **row}, sort_keys=True) + "\n"
            )
    return str(path)
