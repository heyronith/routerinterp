"""Historical record corrections required by C5–C6 and production completion."""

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
    INTEGRATION_P2F1_PATH,
    INTEGRATION_P2F2_FAILURE_PATH,
    INTEGRATION_P2F2_PATH,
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

RELATIVE_CLOSEOUT_NOTE = "execution_records/ipr_03_relative/production/CLOSEOUT.md"
RELATIVE_CLASSIFICATION = (
    "execution_records/ipr_03_relative/production/classification.json"
)


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PreflightError(f"{path} is not a JSON object")
    return payload


def historical_record_corrections(root: Path | None = None) -> dict[str, Any]:
    base = Path(root or repo_root())
    prospective = _load_json(base / ORIGINAL_PROSPECTIVE_CLOSEOUT)
    relative = _load_json(base / RELATIVE_DOSE_CLOSEOUT)
    classification = _load_json(base / RELATIVE_CLASSIFICATION)
    closeout_note = (base / RELATIVE_CLOSEOUT_NOTE).read_text(encoding="utf-8")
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
    p2f1 = _load_json(base / INTEGRATION_P2F1_PATH)
    p2f2 = _load_json(base / INTEGRATION_P2F2_PATH)
    p2f2_gate = _load_json(base / INTEGRATION_P2F2_FAILURE_PATH)
    dose_025 = next(
        row for row in p2f1["doses"] if float(row["dose"]) == 0.25
    )
    diagnosis = p2f2["dose_0_25_failure"]
    readout = readout_distinctness_report(base)
    dose_ratio = EXPECTED_DISCOVERY_SD / DESPERATION_ONLY_DISCOVERY_SD
    load_target_direction(base)
    if relative.get("evaluation_started") is not False:
        raise PreflightError(
            "relative-dose closeout evaluation_started is not the archived false"
        )
    if "Automatic relaunch is refused" not in closeout_note:
        raise PreflightError("relative-dose closeout note lost the relaunch refusal")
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
                "taxonomy": relative.get("taxonomy"),
                "measured_usd": RELATIVE_DOSE_SPEND_USD,
                "closeout": RELATIVE_DOSE_CLOSEOUT,
                "closeout_note": RELATIVE_CLOSEOUT_NOTE,
                "classification": RELATIVE_CLASSIFICATION,
                "evaluation_started": False,
                "n_evaluation_invocations_started": relative.get(
                    "n_evaluation_invocations_started"
                ),
                "retrieved_file_count": relative.get("retrieved_file_count"),
                "app_id": relative.get("app_id"),
                "function_call_id": relative.get("function_call_id"),
                "cause": "missing 16 calibration carried-state chunks",
                "stop_reason": relative.get("stop_reason"),
                "classification_outcome": classification.get("outcome")
                or classification.get("taxonomy"),
                "preserved": True,
            },
            "integration_p2f2": {
                "path": INTEGRATION_P2F2_PATH,
                "failure_path": INTEGRATION_P2F2_FAILURE_PATH,
                "file_sha256": sha256_file(base / INTEGRATION_P2F2_PATH),
                "failure_file_sha256": sha256_file(
                    base / INTEGRATION_P2F2_FAILURE_PATH
                ),
                "dose": 0.25,
                "min_directional_cosine": diagnosis["min_directional_cosine"],
                "min_realized_over_requested": diagnosis[
                    "min_realized_over_requested"
                ],
                "n_rejected_prompts": diagnosis["n_rejected_prompts"],
                "cause": diagnosis["cause"],
                "gate_criteria_weakened": p2f2_gate.get("criteria_weakened"),
                "preserved": True,
            },
            "integration_p2f1": {
                "path": INTEGRATION_P2F1_PATH,
                "file_sha256": sha256_file(base / INTEGRATION_P2F1_PATH),
                "dose": 0.25,
                "p2f1_interpretable_as_accepted_dose": dose_025[
                    "p2f1_interpretable_as_accepted_dose"
                ],
                "p2f2_treatment_accepted": dose_025["p2f2_treatment_accepted"],
                "p2f2_control_accepted": dose_025["p2f2_control_accepted"],
                "descriptive_only_because_realizations_failed_p2f2": True,
                "preserved": True,
            },
        },
        "conditional_recovery_history": {
            "source_closeout": RELATIVE_DOSE_CLOSEOUT,
            "source_closeout_note": RELATIVE_CLOSEOUT_NOTE,
            "original_outcome": relative.get("outcome"),
            "original_failure_class": relative.get("failure_class"),
            "measured_usd": RELATIVE_DOSE_SPEND_USD,
            "evaluation_started": False,
            "independent_reviewer_approved_conditional_recovery": True,
            "research_leadership_suspended_recovery": True,
            "deployment_only_recovery_executed": False,
            "one_attempt_rule": True,
            "automatic_relaunch": relative.get("automatic_relaunch"),
            "scientific_rerun": relative.get("scientific_rerun"),
            "relative_dose_evaluation_started": False,
            "terminal_decision": relative.get("terminal_decision"),
            "not_rewritten_as_success": True,
            "adjudication": (
                "The independent reviewer approved a conditional recovery after "
                "FAIL integrity at measured $0.046992. Research leadership "
                "subsequently suspended that recovery. Evaluation never started. "
                "The original integrity failure remains permanent."
            ),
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
