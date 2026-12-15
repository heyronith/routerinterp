"""Actual 500-item behavioral scoring under both protocols (ITR-01-R2).

HellaSwag + ARC-Easy (natural and frozen) under:
- upstream batched choices (B = n_choices, identical_batch_init=False)
- runtime B=1 per choice

Compares against archived S2-J predictions when available.
"""

from __future__ import annotations

import json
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
    ChoiceTokens,
    accuracy_from_choice_nll,
    continuation_token_nll,
    parse_hellaswag_row,
    render_hellaswag_example,
)
from routerinterp.fidelity.scoring import IGNORE_INDEX
from routerinterp.fidelity.tokenizer_prompts import ensure_pinned_tokenizer


def _pad_choices(
    choices: list[ChoiceTokens],
) -> tuple[Tensor, Tensor]:
    max_len = max(len(c.input_ids) for c in choices)
    input_rows: list[list[int]] = []
    target_rows: list[list[int]] = []
    for c in choices:
        pad = max_len - len(c.input_ids)
        input_rows.append(c.input_ids + [0] * pad)
        target_rows.append(c.target_ids + [IGNORE_INDEX] * pad)
    return (
        torch.tensor(input_rows, dtype=torch.long),
        torch.tensor(target_rows, dtype=torch.long),
    )


@torch.inference_mode()
def score_choices_b1(
    model: nn.Module,
    choices: list[ChoiceTokens],
    *,
    device: torch.device,
    freeze_expert_identities: bool = False,
) -> list[float]:
    nlls: list[float] = []
    for choice in choices:
        tokens = torch.tensor([choice.input_ids], dtype=torch.long, device=device)
        targets = torch.tensor([choice.target_ids], dtype=torch.long, device=device)
        kwargs: dict[str, Any] = {}
        if freeze_expert_identities:
            kwargs["freeze_expert_identities_after_first_iteration"] = True
        out = model(tokens, **kwargs)
        logits = out["logits"] if isinstance(out, dict) else out
        nll, _ = continuation_token_nll(logits, targets)
        nlls.append(float(nll[0].item()))
    return nlls


@torch.inference_mode()
def score_choices_upstream_batched(
    model: nn.Module,
    choices: list[ChoiceTokens],
    *,
    device: torch.device,
    freeze_expert_identities: bool = False,
) -> list[float]:
    """Score all choices as one batch (upstream-style; choice k gets batch term k)."""
    tokens, targets = _pad_choices(choices)
    tokens = tokens.to(device)
    targets = targets.to(device)
    kwargs: dict[str, Any] = {"identical_batch_init": False}
    if freeze_expert_identities:
        kwargs["freeze_expert_identities_after_first_iteration"] = True
    out = model(tokens, **kwargs)
    logits = out["logits"] if isinstance(out, dict) else out
    nll, _ = continuation_token_nll(logits, targets)
    return [float(x) for x in nll.detach().cpu().tolist()]


def _pred_from_nlls(nlls: list[float], label: int) -> dict[str, Any]:
    pred = int(min(range(len(nlls)), key=lambda i: nlls[i]))
    return {
        "pred": pred,
        "label": label,
        "nll": nlls,
        "acc": accuracy_from_choice_nll(nlls, label),
    }


def _load_archived_pred_map(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = str(row.get("index", row.get("item_id")))
            if "pred" in row:
                out[key] = int(row["pred"])
            elif "baseline_pred" in row:
                out[key] = int(row["baseline_pred"])
    return out


def run_behavioral_subset_scoring(
    model: nn.Module,
    *,
    device: torch.device,
    tokenizer=None,
    subset: dict[str, Any] | None = None,
    max_items: int | None = None,
) -> dict[str, Any]:
    """Score the registered ~500-item subset under both protocols + ARC conditions."""
    tok = tokenizer or ensure_pinned_tokenizer()
    subset = subset or select_behavioral_subset()
    hs_meta = acquire_hellaswag()
    arc_meta = acquire_arc_easy()
    hs_rows = load_normalized_jsonl(Path(hs_meta["normalized_jsonl"]))
    arc_rows = load_normalized_jsonl(Path(arc_meta["normalized_jsonl"]))

    hs_idxs = list(subset["hellaswag_indices"])
    arc_idxs = list(subset["arc_easy_indices"])
    if max_items is not None:
        # Deterministic trim for smoke tests only.
        hs_idxs = hs_idxs[: max(0, max_items // 2)]
        arc_idxs = arc_idxs[: max(0, max_items - len(hs_idxs))]

    archived = load_archived_predictions_index()
    hs_arch = _load_archived_pred_map(Path(archived["hellaswag_results"]))
    arc_arch = _load_archived_pred_map(Path(archived["arc_easy_paired_results"]))
    arc_froz_arch_map = load_archived_frozen_pred_map(
        Path(archived["arc_easy_paired_results"])
    )

    hs_b1: list[int] = []
    hs_up: list[int] = []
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
        nll_b1 = score_choices_b1(model, choices, device=device)
        nll_up = score_choices_upstream_batched(model, choices, device=device)
        r_b1 = _pred_from_nlls(nll_b1, label)
        r_up = _pred_from_nlls(nll_up, label)
        hs_b1.append(r_b1["pred"])
        hs_up.append(r_up["pred"])
        hs_arch_preds.append(arch_pred)
        hs_details.append(
            {
                "index": idx,
                "b1": r_b1,
                "upstream_batched": r_up,
                "archived_pred": arch_pred,
            }
        )

    arc_nat_b1: list[int] = []
    arc_nat_up: list[int] = []
    arc_froz_b1: list[int] = []
    arc_froz_up: list[int] = []
    arc_arch_nat: list[int] = []
    arc_arch_froz: list[int] = []
    arc_details: list[dict[str, Any]] = []

    for idx in arc_idxs:
        if str(idx) not in arc_arch:
            raise RuntimeError(
                f"missing archived ARC-Easy baseline prediction for index={idx}; "
                "self-substitution is forbidden"
            )
        if str(idx) not in arc_froz_arch_map:
            raise RuntimeError(
                f"missing archived ARC-Easy frozen prediction for index={idx}; "
                "self-substitution is forbidden"
            )
        ex = parse_arc_easy_row(arc_rows[idx], index=idx)
        choices, label = render_arc_easy_example(ex, tok)

        nll_nat_b1 = score_choices_b1(
            model, choices, device=device, freeze_expert_identities=False
        )
        nll_nat_up = score_choices_upstream_batched(
            model, choices, device=device, freeze_expert_identities=False
        )
        nll_froz_b1 = score_choices_b1(
            model, choices, device=device, freeze_expert_identities=True
        )
        nll_froz_up = score_choices_upstream_batched(
            model, choices, device=device, freeze_expert_identities=True
        )
        nat_b1 = _pred_from_nlls(nll_nat_b1, label)
        nat_up = _pred_from_nlls(nll_nat_up, label)
        froz_b1 = _pred_from_nlls(nll_froz_b1, label)
        froz_up = _pred_from_nlls(nll_froz_up, label)
        arc_nat_b1.append(nat_b1["pred"])
        arc_nat_up.append(nat_up["pred"])
        arc_froz_b1.append(froz_b1["pred"])
        arc_froz_up.append(froz_up["pred"])

        arc_arch_nat.append(arc_arch[str(idx)])
        arc_arch_froz.append(arc_froz_arch_map[str(idx)])

        arc_details.append(
            {
                "index": idx,
                "natural_b1": nat_b1,
                "natural_upstream": nat_up,
                "frozen_b1": froz_b1,
                "frozen_upstream": froz_up,
                "archived_baseline_pred": arc_arch[str(idx)],
                "archived_frozen_pred": arc_froz_arch_map[str(idx)],
            }
        )

    # Protocol comparison gates (B=1 vs upstream).
    protocol_gates = evaluate_carryover_agreement_gates(
        hellaswag_preds_a=hs_b1,
        hellaswag_preds_b=hs_up,
        arc_natural_preds_a=arc_nat_b1,
        arc_natural_preds_b=arc_nat_up,
        arc_frozen_preds_a=arc_froz_b1,
        arc_frozen_preds_b=arc_froz_up,
    )
    # Archived vs corrected B=1.
    archived_gates = evaluate_carryover_agreement_gates(
        hellaswag_preds_a=hs_arch_preds,
        hellaswag_preds_b=hs_b1,
        arc_natural_preds_a=arc_arch_nat,
        arc_natural_preds_b=arc_nat_b1,
        arc_frozen_preds_a=arc_arch_froz,
        arc_frozen_preds_b=arc_froz_b1,
    )

    return {
        "schema": "itr01_behavioral_scoring_v1",
        "subset_selection_sha256": subset.get("selection_sha256"),
        "n_hellaswag": len(hs_idxs),
        "n_arc_easy": len(arc_idxs),
        "agreement_min": AGREEMENT_MIN,
        "protocol_b1_vs_upstream": protocol_gates,
        "archived_vs_b1": archived_gates,
        "ok_scientific": bool(protocol_gates.get("ok"))
        and bool(archived_gates.get("ok")),
        "ok_coverage": len(hs_idxs) + len(arc_idxs)
        == int(subset.get("n_hellaswag", 0)) + int(subset.get("n_arc_easy", 0)),
        "hellaswag_details_n": len(hs_details),
        "arc_details_n": len(arc_details),
        # Keep full details for archive; callers may slim for SUMMARY.
        "hellaswag_details": hs_details,
        "arc_details": arc_details,
        "archived_index": {
            "exists": archived.get("exists"),
            "hellaswag_sha256": archived.get("hellaswag_sha256"),
            "arc_easy_sha256": archived.get("arc_easy_sha256"),
        },
    }


def load_archived_frozen_pred_map(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = str(row.get("index", row.get("item_id")))
            if "frozen_pred" in row:
                out[key] = int(row["frozen_pred"])
    return out
