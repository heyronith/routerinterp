"""Historical record corrections required by C5–C6."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.dose import load_target_direction
from routerinterp.representations.ipr03_a.readout import readout_distinctness_report
from routerinterp.representations.ipr03_a.spec import (
    CALIBRATION_PATH_C_SD,
    DESPERATION_ONLY_DISCOVERY_SD,
    EXPECTED_DISCOVERY_SD,
    FN2_LOCK_FILE_SHA256,
    FN2_LOCK_PATH,
    FN2_LOCK_SHA256,
    NATURAL_CONTRAST_CONTENT_SHA256,
    NATURAL_CONTRAST_FILE_SHA256,
    NATURAL_CONTRAST_PATH,
    NATURAL_CONTRAST_SOURCE_MANIFEST_SHA256,
    ORIGINAL_PROSPECTIVE_CLOSEOUT,
    ORIGINAL_PROSPECTIVE_SPEND_USD,
    RELATIVE_DOSE_CLOSEOUT,
    RELATIVE_DOSE_SPEND_USD,
)
from routerinterp.representations.ipr03_r5.canonical_directions import sha256_file


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PreflightError(f"{path} is not a JSON object")
    return payload


def historical_record_corrections(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    prospective = _load_json(base / ORIGINAL_PROSPECTIVE_CLOSEOUT)
    relative = _load_json(base / RELATIVE_DOSE_CLOSEOUT)
    natural_path = base / NATURAL_CONTRAST_PATH
    if sha256_file(natural_path) != NATURAL_CONTRAST_FILE_SHA256:
        raise PreflightError("natural-contrast file hash differs from the pin")
    natural = _load_json(natural_path)
    if natural.get("natural_contrast_sha256") != NATURAL_CONTRAST_CONTENT_SHA256:
        raise PreflightError("natural-contrast content hash differs from the pin")
    if natural.get("source_manifest_sha256") != NATURAL_CONTRAST_SOURCE_MANIFEST_SHA256:
        raise PreflightError(
            "natural-contrast source-manifest hash differs from the pin"
        )
    lock = _load_json(base / FN2_LOCK_PATH)
    if lock.get("lock_sha256") != FN2_LOCK_SHA256:
        raise PreflightError("F-N2 lock hash differs from the pin")
    if sha256_file(base / FN2_LOCK_PATH) != FN2_LOCK_FILE_SHA256:
        raise PreflightError("F-N2 lock file hash differs from the pin")
    readout = readout_distinctness_report(base)
    dose_ratio = EXPECTED_DISCOVERY_SD / DESPERATION_ONLY_DISCOVERY_SD
    load_target_direction(base)
    return {
        "ok": True,
        "historical_failures": {
            "prospective": {
                "outcome": prospective.get("outcome") or "FAIL",
                "failure_class": prospective.get("failure_class") or "numerical",
                "measured_usd": ORIGINAL_PROSPECTIVE_SPEND_USD,
                "closeout": ORIGINAL_PROSPECTIVE_CLOSEOUT,
                "preserved": True,
            },
            "relative_dose": {
                "outcome": relative.get("outcome") or "FAIL",
                "failure_class": relative.get("failure_class") or "integrity_failure",
                "measured_usd": RELATIVE_DOSE_SPEND_USD,
                "closeout": RELATIVE_DOSE_CLOSEOUT,
                "cause": "missing 16 calibration carried-state chunks",
                "preserved": True,
            },
        },
        "conditional_recovery_history": {
            "deployment_only_recovery_launch_rejected": True,
            "one_attempt_rule": True,
            "relative_dose_evaluation_started": bool(
                relative.get("evaluation_started")
            ),
            "not_rewritten_as_success": True,
        },
        "p2f1_versus_h1": {
            "historical_p2f1": (
                "IPR-02 P2-F1 is an expert-targeted representation positive "
                "control: a direction built to move expert e, at least 8 prompts, "
                "at least 3 doses, and at least 32 realized-norm-matched "
                "isotropic controls."
            ),
            "confirmatory_h1_fn2": (
                "Confirmatory H1/F-N2 is affect-direction TVD versus isotropic, "
                "covariance-shaped, semantic and lexical ensembles, plus "
                "discriminant-pattern specificity, with n_min = 32."
            ),
            "exploratory_control_reporting": (
                "This pilot records 4-draw control comparisons. It does not "
                "treat those comparisons as F-N2 PASS or as a P2-F1 result."
            ),
            "fn2_lock_unmodified": True,
        },
        "activation_space_probe_cosine": readout,
        "natural_contrast_reference": {
            "path": NATURAL_CONTRAST_PATH,
            "file_sha256": NATURAL_CONTRAST_FILE_SHA256,
            "content_sha256": NATURAL_CONTRAST_CONTENT_SHA256,
            "source_manifest_sha256": NATURAL_CONTRAST_SOURCE_MANIFEST_SHA256,
            "partition": natural.get("partition"),
            "matching_attrition_disclosed": True,
            "used_as": "discovery-only reference pattern",
        },
        "dose_heterogeneity": {
            "locked_dose_l2": EXPECTED_DISCOVERY_SD,
            "all_category_discovery_sd": EXPECTED_DISCOVERY_SD,
            "desperation_only_discovery_sd": DESPERATION_ONLY_DISCOVERY_SD,
            "calibration_path_c_sd": CALIBRATION_PATH_C_SD,
            "dose_over_desperation_only_sd": dose_ratio,
            "dose_over_calibration_sd": EXPECTED_DISCOVERY_SD / CALIBRATION_PATH_C_SD,
        },
        "desperation_context_limitations": {
            "sample_category": "desperation",
            "n_prompts": 24,
            "n_topics": 12,
            "generalization": (
                "The pilot estimates intervention effects on already "
                "desperation-labelled validation prompts. It does not estimate "
                "category-general effects or a within-sample "
                "desperation-versus-other natural contrast."
            ),
            "intervention_iteration": 0,
            "h2_h3_readout_iteration": 2,
            "iteration_0_limitation": (
                "Intervention remains locked at end-of-core iteration 0. "
                "A null at this site is not evidence about later, stronger "
                "end-of-core representations."
            ),
        },
        "confirmatory_claims": False,
        "ipr03_cleared": False,
        "paid_execution_authorized": False,
    }
