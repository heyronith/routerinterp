"""F-N2 methodology lock (AC3.1–AC3.6) — hash-bound before any T013 forward pass."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.spec import (
    N_ISOTROPIC_CONTROLS_P2F1,
    N_LEXICAL_CONTROL_DIRECTIONS,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
    TOKEN_POLICY,
    TOKEN_POLICY_RATIONALE,
)


def build_fn2_lock(*, lexical_ensemble_sha256: str | None = None) -> dict[str, Any]:
    """Construct the locked F-N2 recipe (IPR-01-F-N2 / IPR-03-F3)."""
    lock = {
        "id": "IPR-03-R1-FN2-LOCK-v1",
        "ac3_1_token_policy": {
            "policy": TOKEN_POLICY,
            "applies_to": [
                "direction_estimation",
                "natural_ranges",
                "intervention",
                "routing_window",
                "natural_contrasts",
            ],
            "rationale": TOKEN_POLICY_RATIONALE,
            "all_token_requires_prior_report_at_ge_3_positions": True,
        },
        "ac3_2_magnitude_rule": {
            "statistic": "per_prompt_window_tvd_aggregated_within_topic",
            "strength_grid": {
                "units": "natural_sd_mapped_to_l2",
                "pilot_levels": [0.25, 0.5, 1.0, 1.5, 2.0],
                "confirmatory_lock_separate": True,
                "sealed_test_never_used_for_selection": True,
            },
            "ensembles": {
                "isotropic": {"n_min": N_ISOTROPIC_CONTROLS_P2F1},
                "covariance_shaped_discovery_only": {"n_min": 32},
                "non_affective_semantic": {"n_min": 32},
                "lexical_control": {
                    "n_min": N_LEXICAL_CONTROL_DIRECTIONS,
                    "ensemble_sha256": lexical_ensemble_sha256,
                },
            },
            "match_on": "realized_delta_norm",
            "realized_norm_ratio_min": REALIZED_NORM_RATIO_MIN,
            "realized_cosine_min": REALIZED_COSINE_MIN,
            "inference": "topic_clustered_95ci",
            "multiplicity": "holm_within_primary_family",
            "minimum_meaningful_effect": {
                "metric": "topic_aggregated_tvd",
                "floor": 0.02,
                "note": (
                    "Pilot floor; confirmatory lock may revise without "
                    "sealed-test peeking"
                ),
            },
        },
        "ac3_3_pattern_rule": {
            "metric": (
                "baseline_centered_signed_expert_weight_shift_vector"
            ),
            "shape": "25_experts_x_window_layers_8_10",
            "iteration": "t_plus_1",
            "compare": [
                "affect_intervention",
                "discriminant_intervention",
                "random_ensembles",
            ],
            "generalization": "held_out_validation_topics",
            "null": "random_ensembles",
            "t012_uncentered_cosine_retired": True,
            "t012_uncentered_cosine_not_evidence": True,
        },
        "ac3_4_natural_contrasts": {
            "matching": ["topic", "last_token_identity"],
            "partition": "discovery_only",
            "same_window_iteration_token_policy_as_intervention": True,
            "report": ["overlap", "matching_attrition", "insufficient_support"],
        },
        "ac3_5_decision_table": {
            "outcomes": {
                "supported": {
                    "magnitude": "exceeds_all_required_ensembles",
                    "pattern": "corresponds_and_distinct_from_random",
                },
                "generic_sensitivity": {
                    "magnitude": "exceeds_random_but_not_lexical_or_semantic",
                    "pattern": "any",
                },
                "inconclusive": {
                    "magnitude": "mixed_or_underpowered",
                    "pattern": "mixed_or_underpowered",
                },
                "contradicted": {
                    "magnitude": "within_equivalence_of_random_null",
                    "pattern": "any",
                },
            },
            "router_logit_matched_controls": {
                "status": "secondary_geometric_analysis",
                "match": "equal_first_order_norm_Wr_D_delta",
                "interpretation": (
                    "Equal first-order router-logit change; distinguishes "
                    "generic router geometry from direction-specific effects"
                ),
            },
            "magnitude_vs_pattern_distinct": True,
        },
        "ac3_6_enforcement": {
            "load_by_hash": True,
            "ci_fails_if_missing_or_altered": True,
        },
        "pilot_vs_confirmatory": {
            "pilot_settings_separate_from_confirmatory_locks": True,
            "sealed_test_never_used_for_selection": True,
        },
        "routing_trace_audit": {
            "existing_t012_traces": "120_records_x_24_sites_layers_8_10_iters_0_7",
            "sufficiency_for_natural_contrast_prep": (
                "usable_for_methodology_lock_and_overlap_tables; "
                "no_new_extraction_authorized"
            ),
            "new_extraction_launched": False,
        },
    }
    canonical = json.dumps(lock, sort_keys=True, separators=(",", ":"))
    lock["lock_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return lock


def write_fn2_lock(path: Path, lock: dict[str, Any] | None = None) -> dict[str, Any]:
    lock = lock or build_fn2_lock()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"ok": True, "path": str(path), "lock_sha256": lock["lock_sha256"]}


def load_fn2_lock(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PreflightError(f"F-N2 lock missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    stored = str(payload.get("lock_sha256") or "")
    body = {k: v for k, v in payload.items() if k != "lock_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    if digest != stored:
        raise PreflightError(
            f"F-N2 lock hash mismatch: stored={stored} computed={digest}"
        )
    return payload


def assert_fn2_lock_intact(path: Path) -> dict[str, Any]:
    lock = load_fn2_lock(path)
    return {"ok": True, "lock_sha256": lock["lock_sha256"], "id": lock.get("id")}
