"""Versioned methodology and artifact-lock amendments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prelaunch.residualizer import (
    CONDITIONAL_EXCHANGEABILITY,
)
from routerinterp.representations.ipr03_prelaunch.spec import (
    CANONICAL_MANIFEST_SHA256,
    ENGINEERING_DOSE_GRID,
    EQUIVALENCE_BOUNDS,
    HISTORICAL_ARTIFACT_LOCK_SHA256,
    HISTORICAL_METHODOLOGY_LOCK_SHA256,
    MAGNITUDE_FLOOR,
    MINIMUM_ENGINEERING_DOSE,
    NATURAL_SD_STRENGTH_GRID,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
)
from routerinterp.representations.ipr03_r2.fn2_ops import body_digest


def build_methodology_amendment(
    *,
    control_manifest: dict[str, Any],
) -> dict[str, Any]:
    ensembles = control_manifest["ensembles"]
    lock = {
        "id": "IPR-03-PRELAUNCH-METHODOLOGY-AMENDMENT-v1",
        "supersedes_for_t013_only": (
            "execution_records/ipr_03_r4_1/methodology_lock.json"
        ),
        "historical_methodology_lock_sha256": HISTORICAL_METHODOLOGY_LOCK_SHA256,
        "historical_lock_rewritten": False,
        "ac3_1_token_policy": "last_story_token",
        "ac3_2_magnitude_rule": {
            "statistic": "per_prompt_window_tvd_aggregated_within_topic",
            "strength_grid": {
                "units": "natural_sd_mapped_to_l2",
                "pilot_levels": list(NATURAL_SD_STRENGTH_GRID),
            },
            "ensembles": {
                name: {
                    "n": meta["n_directions"],
                    "ensemble_sha256": meta["ensemble_sha256"],
                }
                for name, meta in ensembles.items()
            },
            "match_on": "realized_delta_norm",
            "inference": "paired_topic_clustered_95ci",
            "multiplicity": "holm_within_primary_family",
            "minimum_meaningful_effect": {
                "metric": "topic_aggregated_tvd",
                "floor": MAGNITUDE_FLOOR,
            },
            "equivalence_bounds": list(EQUIVALENCE_BOUNDS),
            "equivalence_requires_interval_contained_in_bounds": True,
            "failure_to_reject_does_not_establish_equivalence": True,
        },
        "ac3_3_pattern_rule": {
            "metric": "baseline_centered_signed_expert_mass_shift",
            "window": "t_plus_1_layers_8_10",
            "correspondence": "signed_cosine_to_frozen_discovery_natural_target",
            "uncertainty": "paired_topic_resampling",
            "random_reference": "random_control_distribution",
            "requires_positive_correspondence": True,
            "requires_superiority_over_random_and_discriminant": True,
            "unregistered_thresholds_removed": ["0.9", "0.05"],
            "inconclusive_when": [
                "missing_support",
                "zero_norm_target",
                "insufficient_precision",
            ],
        },
        "ac3_4_natural_contrasts": {
            "partition": "discovery_only",
            "matching": ["topic", "last_token_identity"],
            "report": ["overlap", "matching_attrition", "unsupported_strata"],
            "length_sensitivity": True,
        },
        "ac3_5_decision_table": {
            "basis": "statistical_outcomes",
            "outcomes": [
                "supported",
                "generic_sensitivity",
                "inconclusive",
                "contradicted",
            ],
        },
        "ac3_6_enforcement": {
            "load_by_hash": True,
            "tag_before_t013": True,
            "tag_created_by_this_task": False,
        },
        "validation_generalization": {
            "partition": "held_out_validation_topics",
            "fit_directions_on_validation": False,
            "select_thresholds_on_validation": False,
            "executed": False,
        },
        "residualizer_permutation": {
            "cached_residualizer_accepted": True,
            "nuisance_fit_label_independent": True,
            "nuisance_fit_training_fold_only": True,
            "direction_reestimated_each_permutation": True,
            "conditional_exchangeability": CONDITIONAL_EXCHANGEABILITY,
        },
        "f4_engineering": {
            "dose_grid": list(ENGINEERING_DOSE_GRID),
            "minimum_engineering_dose": MINIMUM_ENGINEERING_DOSE,
            "realized_norm_ratio_min": REALIZED_NORM_RATIO_MIN,
            "realized_cosine_min": REALIZED_COSINE_MIN,
            "retrospective_dose_increase_forbidden": True,
            "preserve_rejected_realizations": True,
        },
    }
    lock["lock_sha256"] = body_digest(lock)
    return lock


def build_artifact_lock_amendment(
    *,
    methodology_lock_sha256: str,
    control_manifest_sha256: str,
) -> dict[str, Any]:
    lock = {
        "id": "IPR-03-PRELAUNCH-ARTIFACT-LOCK-AMENDMENT-v1",
        "canonical_manifest_sha256": CANONICAL_MANIFEST_SHA256,
        "historical_artifact_lock_sha256": HISTORICAL_ARTIFACT_LOCK_SHA256,
        "historical_canonical_manifest_rewritten": False,
        "canonical_directions_accepted": True,
        "regenerate_directions": False,
        "load_requires_exact_hash": True,
        "methodology_amendment_sha256": methodology_lock_sha256,
        "control_manifest_sha256": control_manifest_sha256,
    }
    canonical = json.dumps(
        {k: v for k, v in lock.items() if k != "lock_sha256"},
        sort_keys=True,
        separators=(",", ":"),
    )
    lock["lock_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return lock


def enforce_methodology_amendment(
    path: Path,
    *,
    expected_sha256: str,
) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = body_digest(payload)
    if digest != payload.get("lock_sha256") or digest != expected_sha256:
        raise PreflightError("methodology amendment digest mismatch")
    if payload.get("historical_lock_rewritten") is not False:
        raise PreflightError("methodology amendment rewrote historical lock")
    return {"ok": True, "lock_sha256": digest}
