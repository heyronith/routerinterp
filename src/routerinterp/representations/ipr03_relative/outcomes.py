"""Preregistered PASS / INCONCLUSIVE / FAIL rule and terminal actions."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.ipr03_prospective.outcomes import (
    classify_prospective_outcome,
)


def classify_relative_outcome(
    *,
    numerical_ok: bool,
    integrity_ok: bool,
    directional_ok: bool,
    superiority_ok: bool,
    dominance_ok: bool,
    mean_paired_positive: bool,
) -> dict[str, Any]:
    classification = classify_prospective_outcome(
        numerical_ok=numerical_ok,
        integrity_ok=integrity_ok,
        directional_ok=directional_ok,
        superiority_ok=superiority_ok,
        dominance_ok=dominance_ok,
        mean_paired_positive=mean_paired_positive,
    )
    outcome = classification["outcome"]
    failure_class = classification["failure_class"]
    if failure_class == "numerical_failure":
        terminal = "terminate_huginn_representation_intervention_pathway"
    elif outcome == "FAIL" and failure_class == "scientific_failure":
        terminal = "adjudicate_architecture_replacement_versus_termination"
    elif outcome == "INCONCLUSIVE":
        terminal = "report_without_rerunning"
    elif outcome == "PASS":
        terminal = "independently_audit_against_ipr03_clearance_requirements"
    elif failure_class == "integrity_failure":
        terminal = "adjudicate_architecture_replacement_versus_termination"
    else:
        terminal = "report_without_rerunning"
    return {
        **classification,
        "terminal_decision": terminal,
        "one_prospective_attempt_only": True,
        "never_pool_with_original_prospective": True,
        "original_prospective_result_remains": "FAIL numerical",
        "terminal_rules": {
            "numerical_FAIL": (
                "Terminate the Huginn representation-intervention pathway."
            ),
            "scientific_FAIL": (
                "Adjudicate architecture replacement versus termination."
            ),
            "INCONCLUSIVE": "Report without rerunning.",
            "PASS": (
                "Independently audit against IPR-03 clearance requirements."
            ),
        },
    }
