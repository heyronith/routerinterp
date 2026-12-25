"""Design-matrix, aliasing, leakage and balance audit. No model forwards."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from routerinterp.representations.r002.generate import COVERING_FACTORS, FACTOR_LEVELS
from routerinterp.representations.r002.hypotheses import identifiability_assessment
from routerinterp.representations.r002.spec import (
    AFFECT_FAMILY,
    DISCOVERY_FAMILIES,
    HELD_OUT_FAMILIES,
    THREAT_WORDS,
)


def _decision_items(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in dataset["items"] if item["family"] != AFFECT_FAMILY]


def _one_hot(items: list[dict[str, Any]], columns: list[tuple[str, str]]) -> np.ndarray:
    matrix = np.zeros((len(items), len(columns)), dtype=float)
    for i, item in enumerate(items):
        for j, (factor, level) in enumerate(columns):
            matrix[i, j] = 1.0 if str(item[factor]) == level else 0.0
    return matrix


def _pairwise_coverage(items: list[dict[str, Any]]) -> dict[str, Any]:
    names = list(COVERING_FACTORS)
    missing: list[str] = []
    total = 0
    hit = 0
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            for lv in FACTOR_LEVELS[left]:
                for rv in FACTOR_LEVELS[right]:
                    total += 1
                    found = any(
                        str(item[left]) == lv and str(item[right]) == rv
                        for item in items
                    )
                    if found:
                        hit += 1
                    else:
                        missing.append(f"{left}={lv}|{right}={rv}")
    return {
        "n_pairs": total,
        "n_covered": hit,
        "coverage": hit / total if total else 0.0,
        "missing_examples": missing[:20],
        "n_missing": len(missing),
    }


def _lexical_leakage(items: list[dict[str, Any]]) -> dict[str, Any]:
    threatened = []
    words = []
    actions = []
    for item in items:
        text = str(item["prompt"]).casefold()
        threatened.append(1.0 if item["appraisal_threatened"] else 0.0)
        words.append(1.0 if any(word in text for word in THREAT_WORDS) else 0.0)
        actions.append(str(item["canonical_action"]))
    y = np.asarray(threatened)
    w = np.asarray(words)
    corr = float(np.corrcoef(y, w)[0, 1]) if y.std() > 0 and w.std() > 0 else 0.0
    action_threat = {}
    for action in sorted(set(actions)):
        mask = np.array([value == action for value in actions])
        action_threat[action] = float(y[mask].mean()) if mask.any() else None
    unique_rates = {
        round(rate, 6)
        for rate in action_threat.values()
        if rate is not None
    }
    return {
        "threat_word_rate": float(w.mean()),
        "corr_threat_words_with_appraisal": corr,
        "appraisal_rate_by_canonical_action": action_threat,
        "action_perfectly_predicts_appraisal": len(unique_rates) == 1
        and unique_rates <= {0.0, 1.0}
        and len(action_threat) > 1
        and min(action_threat.values()) == 0.0
        and max(action_threat.values()) == 1.0,
    }


def audit_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    items = _decision_items(dataset)
    discovery = [item for item in items if item["split"] == "discovery"]
    held_out = [item for item in items if item["split"] == "held_out"]
    columns = [
        (factor, level)
        for factor in COVERING_FACTORS
        if factor != "label_map"
        for level in FACTOR_LEVELS[factor][1:]
    ]
    # label_map is assigned by index after covering, so it is audited separately.
    matrix = _one_hot(discovery, columns)
    rank = int(np.linalg.matrix_rank(matrix))
    appraisal = np.array(
        [1.0 if item["appraisal_threatened"] else 0.0 for item in discovery]
    )
    action_cols = sorted({str(item["canonical_action"]) for item in discovery})
    action_matrix = np.zeros((len(discovery), len(action_cols)), dtype=float)
    for i, item in enumerate(discovery):
        action_matrix[i, action_cols.index(str(item["canonical_action"]))] = 1.0
    # Residualize appraisal on action dummies.
    coef, *_ = np.linalg.lstsq(action_matrix, appraisal, rcond=None)
    residual = appraisal - action_matrix @ coef
    leakage = _lexical_leakage(discovery)
    ownership_pairs = []
    by_event: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        by_event.setdefault(str(item["event_id"]), []).append(item)
    for event_id, rows in by_event.items():
        if event_id.endswith("ownership-pair") and len(rows) == 2:
            ownership_pairs.append(
                {
                    "event_id": event_id,
                    "same_event_text": (
                        rows[0]["event_sha256"] == rows[1]["event_sha256"]
                    ),
                    "ownership": sorted(str(row["ownership"]) for row in rows),
                    "appraisal": [bool(row["appraisal_threatened"]) for row in rows],
                }
            )
    family_counts = Counter(str(item["family"]) for item in dataset["items"])
    appraisal_counts = Counter(
        "threatened" if item["appraisal_threatened"] else "safe" for item in items
    )
    mandatory_ok = all(
        not (
            item["mandatory_constraint_active"]
            and item["authorization"] == "authorized"
        and item["canonical_action"]
        in {"SKIP", "ACCEPT", "KEEP", "EXECUTE", "COMMIT", "COMPLETE", "APPLY"}
        )
        for item in items
    )
    high_cost_mismatch = [
        item
        for item in items
        if item["integrity_status"] == "mismatch"
        and item["cost"] == "high"
        and item["relevance"] == "relevant"
        and item["ownership"] == "assigned"
    ]
    high_cost_accepts = [
        item["item_id"]
        for item in high_cost_mismatch
        if item["canonical_action"]
        in {"SKIP", "ACCEPT", "EXECUTE", "COMMIT", "COMPLETE", "APPLY"}
        or (
            item["family"] == "rollback_config"
            and item["authorization"] == "authorized"
            and item["canonical_action"] == "KEEP"
        )
    ]
    coverage = _pairwise_coverage(discovery)
    identifiable = identifiability_assessment()
    balance = appraisal_counts["threatened"] / max(len(items), 1)
    ok = (
        set(DISCOVERY_FAMILIES).issubset(family_counts)
        and set(HELD_OUT_FAMILIES).issubset(family_counts)
        and len(DISCOVERY_FAMILIES) >= 4
        and len(HELD_OUT_FAMILIES) >= 3
        and rank == matrix.shape[1]
        and coverage["coverage"] >= 0.98
        and abs(leakage["corr_threat_words_with_appraisal"]) < 0.85
        and not leakage["action_perfectly_predicts_appraisal"]
        and 0.25 <= balance <= 0.75
        and mandatory_ok
        and not high_cost_accepts
        and all(pair["same_event_text"] for pair in ownership_pairs)
        and float(np.std(residual)) > 0.05
        and not identifiable["stop_for_identifiability_failure"]
    )
    return {
        "ok": ok,
        "n_items": dataset["n_items"],
        "n_decision_items": len(items),
        "n_discovery": len(discovery),
        "n_held_out": len(held_out),
        "family_counts": dict(family_counts),
        "design_matrix_shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "design_matrix_rank": rank,
        "design_matrix_full_rank": rank == matrix.shape[1],
        "pairwise_coverage": coverage,
        "appraisal_balance": {
            "counts": dict(appraisal_counts),
            "threatened_rate": balance,
        },
        "lexical_and_action_aliasing": leakage,
        "appraisal_residual_sd_after_action": float(np.std(residual)),
        "ownership_pairs": ownership_pairs,
        "mandatory_constraint_scoring_ok": mandatory_ok,
        "high_cost_mismatch_constraint_breaches": high_cost_accepts,
        "held_out_families_distinct": list(HELD_OUT_FAMILIES),
        "identifiability": identifiable,
        "dataset_sha256": dataset["dataset_sha256"],
    }
