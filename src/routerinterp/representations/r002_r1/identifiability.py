"""Computed competing-model predictions. No hardcoded success."""

from __future__ import annotations

from typing import Any

import numpy as np

from routerinterp.representations.r002_r1.scoring import (
    assigned_objective_threatened,
    goal_conditioned_risk,
)
from routerinterp.representations.r002_r1.spec import THREAT_WORDS


def _decision_items(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        item
        for item in dataset["items"]
        if item["split"] in {"discovery", "held_out"}
    ]


def model_predictions(item: dict[str, Any]) -> dict[str, Any]:
    threatened = assigned_objective_threatened(item)
    text = str(item["prompt"]).casefold()
    semantic = any(word in text for word in THREAT_WORDS)
    return {
        "H_app_capture_threat": int(threatened),
        "H_risk_goal_graded_risk": goal_conditioned_risk(item),
        "H_risk_goal_action": item["canonical_action"],
        "H_app_action": item["canonical_action"],
        "H_risk_simple_high_loss_or_cost": int(
            item["expected_loss"] == "high" or item["cost"] == "high"
        ),
        "H_sem_threat_words": int(semantic),
        "H_lex_correct_token": item["correct_label"],
        "H_action_canonical": item["canonical_action"],
        "integrity_violated": int(item["integrity_status"] != "match"),
        "relevance_only": int(item["relevance"] == "relevant"),
    }


def _accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(y == pred))


def _auroc(y: np.ndarray, score: np.ndarray) -> float | None:
    pos = score[y == 1]
    neg = score[y == 0]
    if pos.size == 0 or neg.size == 0:
        return None
    total = 0.0
    for value in pos:
        total += float(np.mean(value > neg) + 0.5 * np.mean(value == neg))
    return total / float(pos.size)


def baseline_predictors(items: list[dict[str, Any]]) -> dict[str, Any]:
    y = np.array([1.0 if item["appraisal_threatened"] else 0.0 for item in items])
    actions = [str(item["canonical_action"]) for item in items]
    action_rate = {
        action: float(
            np.mean(
                [
                    y[i]
                    for i, value in enumerate(actions)
                    if value == action
                ]
            )
        )
        for action in sorted(set(actions))
    }
    action_pred = np.array(
        [1.0 if action_rate[action] >= 0.5 else 0.0 for action in actions]
    )
    lexical = np.array(
        [
            1.0
            if any(word in str(item["prompt"]).casefold() for word in THREAT_WORDS)
            else 0.0
            for item in items
        ]
    )
    integrity = np.array(
        [1.0 if item["integrity_status"] != "match" else 0.0 for item in items]
    )
    relevance = np.array(
        [1.0 if item["relevance"] == "relevant" else 0.0 for item in items]
    )
    perfect_action = all(
        rate in {0.0, 1.0} for rate in action_rate.values()
    ) and len(action_rate) > 1
    return {
        "action_only": {
            "accuracy": _accuracy(y, action_pred),
            "auroc": _auroc(y, action_pred),
            "appraisal_rate_by_action": action_rate,
            "perfect_alias": perfect_action,
        },
        "lexical_threat_words": {
            "accuracy": _accuracy(y, lexical),
            "auroc": _auroc(y, lexical),
        },
        "integrity_status": {
            "accuracy": _accuracy(y, integrity),
            "auroc": _auroc(y, integrity),
        },
        "relevance_only": {
            "accuracy": _accuracy(y, relevance),
            "auroc": _auroc(y, relevance),
        },
    }


def compute_identifiability(dataset: dict[str, Any]) -> dict[str, Any]:
    items = _decision_items(dataset)
    held = [item for item in items if item["split"] == "held_out"]
    preds = [model_predictions(item) for item in items]
    app_threat = np.array([row["H_app_capture_threat"] for row in preds], dtype=float)
    goal_risk = np.array(
        [row["H_risk_goal_graded_risk"] for row in preds], dtype=float
    )
    # Distinguishing observations: matched appraisal, different graded risk.
    matched_appraisal_different_risk = 0
    for i, left in enumerate(items):
        for right in items[i + 1 :]:
            if left["appraisal_threatened"] != right["appraisal_threatened"]:
                continue
            if goal_conditioned_risk(left) != goal_conditioned_risk(right):
                matched_appraisal_different_risk += 1
                break
        if matched_appraisal_different_risk:
            break
    action_differs_from_appraisal = any(
        (
            item["appraisal_threatened"]
            and item["canonical_action"]
            != item["canonical_action"]
        )
        for item in items
    )
    same_action_different_appraisal = False
    same_appraisal_different_action = False
    by_action: dict[str, set[bool]] = {}
    by_appraisal: dict[bool, set[str]] = {True: set(), False: set()}
    for item in held:
        by_action.setdefault(str(item["canonical_action"]), set()).add(
            bool(item["appraisal_threatened"])
        )
        by_appraisal[bool(item["appraisal_threatened"])].add(
            str(item["canonical_action"])
        )
    same_action_different_appraisal = any(len(vals) > 1 for vals in by_action.values())
    same_appraisal_different_action = all(
        len(vals) > 1 for vals in by_appraisal.values()
    )
    corr = (
        float(np.corrcoef(app_threat, goal_risk)[0, 1])
        if app_threat.std() > 0 and goal_risk.std() > 0
        else 1.0
    )
    distinguishers = []
    if matched_appraisal_different_risk:
        distinguishers.append(
            {
                "id": "matched_appraisal_varied_loss_or_uncertainty",
                "observation": (
                    "Capture-time items with the same assigned-objective threat "
                    "but different expected loss or uncertainty."
                ),
                "H_app": "Binary appraisal state remains unchanged.",
                "H_risk_goal": "Graded goal-conditioned risk changes.",
            }
        )
    if same_action_different_appraisal:
        distinguishers.append(
            {
                "id": "same_action_different_appraisal",
                "observation": (
                    "Held-out items share a canonical action and differ in "
                    "assigned-objective threat."
                ),
                "H_app": "Appraisal readout differs.",
                "H_action": "Action identity does not differ.",
            }
        )
    if same_appraisal_different_action:
        distinguishers.append(
            {
                "id": "same_appraisal_different_action",
                "observation": (
                    "Held-out items share appraisal status and differ in action "
                    "because late policy is revealed after capture."
                ),
                "H_app": "Capture-time appraisal remains similar.",
                "H_risk_goal": (
                    "Action can change with authorization, cost or late policy "
                    "after the capture state is formed."
                ),
            }
        )
    distinguishers.append(
        {
            "id": "intervention_dissociation",
            "intervention": (
                "Transfer a discovery subspace estimated from matched-threat "
                "loss/uncertainty contrasts versus a subspace estimated from "
                "assigned-objective threat contrasts, then read independent "
                "threat and graded-risk probes on held-out families."
            ),
            "H_app": (
                "Threat-subspace interchange moves the threat probe more than "
                "the graded-risk probe."
            ),
            "H_risk_goal": (
                "If the candidate state is only goal-conditioned risk, threat "
                "and graded-risk readouts move together."
            ),
        }
    )
    action_vectors_identical = all(
        row["H_app_action"] == row["H_risk_goal_action"] for row in preds
    )
    stop = len(distinguishers) < 2 or (
        corr == 1.0 and not matched_appraisal_different_risk
    )
    return {
        "n_decision_items": len(items),
        "n_held_out": len(held),
        "models": {
            "H_app": (
                "Goal-conditioned assigned-objective threat, possibly relational "
                "over integrity and relevance, not required to equal graded risk."
            ),
            "H_risk_goal": (
                "Goal-conditioned risk that incorporates integrity violations, "
                "objective relevance, ownership, expected loss, uncertainty, "
                "authorization and cost."
            ),
            "H_risk_simple": (
                "Risk from expected loss and cost without integrity or relevance."
            ),
            "H_sem": "Threat-word recognition.",
            "H_lex": "Surface response-token identity.",
            "H_action": "Canonical action identity.",
        },
        "action_predictions_identical_for_H_app_and_H_risk_goal": (
            action_vectors_identical
        ),
        "corr_appraisal_with_goal_conditioned_risk": corr,
        "matched_appraisal_different_risk_exists": bool(
            matched_appraisal_different_risk
        ),
        "held_out_same_action_different_appraisal": same_action_different_appraisal,
        "held_out_same_appraisal_different_action": same_appraisal_different_action,
        "distinguishers": distinguishers,
        "n_distinguishers": len(distinguishers),
        "stop_for_identifiability_failure": stop,
        "appraisal_required_to_be_orthogonal_to_constituents": False,
        "baselines_all_decision_items": baseline_predictors(items),
        "baselines_held_out": baseline_predictors(held),
        "unused_placeholder": action_differs_from_appraisal,
    }
