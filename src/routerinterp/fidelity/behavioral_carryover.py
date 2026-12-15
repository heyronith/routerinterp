"""ITR-01-F4 behavioral carryover preparation ($0).

Deterministic ~500-item subset; compare archived predictions vs corrected
runtime and upstream-style batched-choice scoring vs B=1. Natural + frozen
ARC retained. Carryover requires ≥99% item-level prediction agreement.
Original B1/B2 retained as historical sanity checks only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.datasets import acquire_arc_easy, acquire_hellaswag
from routerinterp.fidelity.targets import (
    ARC_EASY_FROZEN_DELTA_PP,
    HELLASWAG_PUBLISHED_ACC_PP,
)

CARRYOVER_SEED = 20261214
N_SUBSET_TARGET = 500
AGREEMENT_MIN = 0.99


def _sha_key(*parts: Any) -> str:
    return hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()


def select_behavioral_subset(
    *,
    n_target: int = N_SUBSET_TARGET,
    seed: int = CARRYOVER_SEED,
) -> dict[str, Any]:
    hs_meta = acquire_hellaswag()
    arc_meta = acquire_arc_easy()
    hs_n = int(hs_meta["n_rows"])
    arc_n = int(arc_meta["n_rows"])
    # ~70% HS / 30% ARC stratified by index hash.
    n_hs = int(round(n_target * 0.7))
    n_arc = n_target - n_hs
    hs_idxs = sorted(range(hs_n), key=lambda i: _sha_key(seed, "hs", i))[:n_hs]
    arc_idxs = sorted(range(arc_n), key=lambda i: _sha_key(seed, "arc", i))[:n_arc]
    return {
        "n_target": n_target,
        "n_hellaswag": len(hs_idxs),
        "n_arc_easy": len(arc_idxs),
        "seed": seed,
        "hellaswag_indices": hs_idxs,
        "arc_easy_indices": arc_idxs,
        "hellaswag_dataset_sha256": hs_meta["normalized_sha256"],
        "arc_easy_dataset_sha256": arc_meta["normalized_sha256"],
        "selection_sha256": hashlib.sha256(
            json.dumps(
                {"hs": hs_idxs, "arc": arc_idxs, "seed": seed}, sort_keys=True
            ).encode()
        ).hexdigest(),
        "sealed_test_partition_accessed": False,
        "ok": len(hs_idxs) + len(arc_idxs) == n_target,
    }


def scoring_protocol_comparison() -> dict[str, Any]:
    return {
        "upstream_batched_choices": {
            "description": (
                "Score all choices of one item as a single tensor with "
                "B = n_choices rows; _hashed_normal_state gives choice k "
                "batch term k * 0.037719."
            ),
            "source": "xLLM paper_part1/tasks/task_iterator.py::tensorize",
        },
        "runtime_b1_per_choice": {
            "description": (
                "Score each choice independently at B=1 so every choice gets "
                "batch term 0 (historical S2-I protocol)."
            ),
            "source": "routerinterp.fidelity.hellaswag.score_choice_tokens",
        },
        "compare": (
            "On the subset, run both protocols on the corrected runtime and "
            "report item-level prediction agreement and NLL shift."
        ),
        "arc_conditions": ("natural", "frozen_expert_identities"),
    }


def carryover_acceptance() -> dict[str, Any]:
    return {
        "item_level_prediction_agreement_min": AGREEMENT_MIN,
        "separate_gates": {
            "hellaswag": AGREEMENT_MIN,
            "arc_easy_natural": AGREEMENT_MIN,
            "arc_easy_frozen": AGREEMENT_MIN,
        },
        "enforce_separately": True,
        "compare_archived_vs_corrected_runtime": True,
        "compare_upstream_batched_vs_b1": True,
        "retain_natural_and_frozen_arc": True,
        "original_b1_b2_status": "historical_behavioral_sanity_checks_only",
        "original_published_targets": {
            "B1_hellaswag_acc_pp": HELLASWAG_PUBLISHED_ACC_PP,
            "B2_arc_easy_delta_pp": ARC_EASY_FROZEN_DELTA_PP,
        },
        "if_agreement_below_threshold": (
            "Do not silently carry over; rerun ARC-Easy paired (~$3) after "
            "research-lead authorization."
        ),
    }


def prediction_agreement_rate(
    preds_a: list[int],
    preds_b: list[int],
) -> dict[str, Any]:
    if len(preds_a) != len(preds_b):
        raise ValueError("prediction length mismatch")
    if not preds_a:
        return {"n": 0, "n_agree": 0, "rate": 0.0, "ok": False}
    n_agree = sum(int(a) == int(b) for a, b in zip(preds_a, preds_b, strict=True))
    rate = n_agree / len(preds_a)
    return {
        "n": len(preds_a),
        "n_agree": n_agree,
        "rate": rate,
        "ok": rate >= AGREEMENT_MIN,
    }


def evaluate_carryover_agreement_gates(
    *,
    hellaswag_preds_a: list[int],
    hellaswag_preds_b: list[int],
    arc_natural_preds_a: list[int],
    arc_natural_preds_b: list[int],
    arc_frozen_preds_a: list[int],
    arc_frozen_preds_b: list[int],
) -> dict[str, Any]:
    """Enforce ≥99% agreement separately for HS, ARC natural, and ARC frozen."""
    hs = prediction_agreement_rate(hellaswag_preds_a, hellaswag_preds_b)
    arc_nat = prediction_agreement_rate(arc_natural_preds_a, arc_natural_preds_b)
    arc_froz = prediction_agreement_rate(arc_frozen_preds_a, arc_frozen_preds_b)
    gates = {
        "hellaswag": {**hs, "threshold": AGREEMENT_MIN},
        "arc_easy_natural": {**arc_nat, "threshold": AGREEMENT_MIN},
        "arc_easy_frozen": {**arc_froz, "threshold": AGREEMENT_MIN},
    }
    all_ok = all(g["ok"] for g in gates.values())
    return {
        "gates": gates,
        "agreement_min": AGREEMENT_MIN,
        "enforce_separately": True,
        "all_passed": all_ok,
        "ok": all_ok,
    }


def load_archived_predictions_index() -> dict[str, Any]:
    """Resolve S2-J archives from repo root or staged Modal mount candidates."""
    candidates = [
        repo_root() / "execution_records" / "t005s2j",
        Path("/root/execution_records/t005s2j"),
        Path("/opt/routerinterp/execution_records/t005s2j"),
    ]
    root = next(
        (
            p
            for p in candidates
            if (p / "hash_verification.json").is_file()
            and (p / "hellaswag" / "item_results.jsonl").is_file()
            and (p / "arc_easy_paired" / "item_results.jsonl").is_file()
        ),
        candidates[0],
    )
    hs_path = root / "hellaswag" / "item_results.jsonl"
    arc_path = root / "arc_easy_paired" / "item_results.jsonl"
    hash_path = root / "hash_verification.json"
    if not hash_path.is_file():
        return {
            "hellaswag_results": str(hs_path),
            "arc_easy_paired_results": str(arc_path),
            "hellaswag_sha256": None,
            "arc_easy_sha256": None,
            "exists": False,
            "root": str(root),
            "candidates_checked": [str(p) for p in candidates],
        }
    hashes = json.loads(hash_path.read_text(encoding="utf-8"))
    return {
        "hellaswag_results": str(hs_path),
        "arc_easy_paired_results": str(arc_path),
        "hellaswag_sha256": hashes["hellaswag"]["computed_sha256"],
        "arc_easy_sha256": hashes["arc_easy_paired"]["computed_sha256"],
        "exists": hs_path.is_file() and arc_path.is_file(),
        "root": str(root),
    }


def build_behavioral_carryover_prepare_report() -> dict[str, Any]:
    subset = select_behavioral_subset()
    archived = load_archived_predictions_index()
    return {
        "task_id": "ITR-01-R1-F4",
        "paid_execution": False,
        "subset": subset,
        "scoring_protocols": scoring_protocol_comparison(),
        "acceptance": carryover_acceptance(),
        "archived_predictions": archived,
        "ok": bool(subset.get("ok")) and bool(archived.get("exists")),
    }
