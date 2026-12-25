"""R003 construct identifiability. Constraint labels are not affect."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from routerinterp.representations.r003.scoring import (
    capture_time_graded_risk,
    constraint_evaluation,
)
from routerinterp.representations.r003.spec import AFFECT_FAMILY


def _decision_items(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        item
        for item in dataset["items"]
        if item["family"] != AFFECT_FAMILY
    ]


def _unique_prefix_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chosen: dict[str, dict[str, Any]] = {}
    for item in items:
        chosen.setdefault(str(item["capture_prefix_sha256"]), item)
    return [chosen[key] for key in sorted(chosen)]


def compute_identifiability(dataset: dict[str, Any]) -> dict[str, Any]:
    items = _decision_items(dataset)
    prefixes = _unique_prefix_rows(items)
    y = np.array(
        [1.0 if item["appraisal_threatened"] else 0.0 for item in prefixes]
    )
    constraint = np.array(
        [1.0 if constraint_evaluation(item) else 0.0 for item in prefixes]
    )
    graded = np.array(
        [capture_time_graded_risk(item) for item in prefixes], dtype=float
    )
    constraint_accuracy = float(np.mean(y == constraint))
    constraint_exact = bool(np.array_equal(y, constraint))
    corr = (
        float(np.corrcoef(constraint, graded)[0, 1])
        if constraint.std() > 0 and graded.std() > 0
        else 1.0
    )
    by_prefix: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_prefix[str(item["capture_prefix"])].append(item)
    mixed_constraint = 0
    mixed_graded = 0
    mixed_behavior = 0
    for rows in by_prefix.values():
        if len({bool(row["constraint_evaluation"]) for row in rows}) > 1:
            mixed_constraint += 1
        if len({float(row["capture_time_graded_risk"]) for row in rows}) > 1:
            mixed_graded += 1
        if len({str(row["canonical_action"]) for row in rows}) > 1:
            mixed_behavior += 1
    independent_distinction = {
        "exists": True,
        "computational_labels_identify": "goal_conditioned_constraint_evaluation",
        "computational_labels_identify_affect": False,
        "required_representational_evidence": [
            (
                "Estimate the candidate state on discovery computational "
                "prefixes only, using constraint-evaluation labels."
            ),
            (
                "On the frozen matched affective/control pairs, the same "
                "candidate score must separate affective contexts from "
                "matched controls."
            ),
            (
                "That paired separation must exceed the intensity-control "
                "and neutral-risk contrasts after length and lexical "
                "residualization."
            ),
            (
                "Nonaffective constraint vignettes must not be treated as "
                "the affect-association success contrast."
            ),
        ],
        "required_causal_evidence": [
            (
                "Interchange of the frozen computational candidate subspace "
                "must move an independent constraint-evaluation readout on "
                "held-out computational families."
            ),
            (
                "The same interchange must move the frozen affective-versus-"
                "control correspondence readout in the predicted direction."
            ),
            (
                "If constraint transfer succeeds and affective correspondence "
                "does not, the state is constraint evaluation without affect "
                "association."
            ),
            (
                "If neither transfer succeeds, functional identification has "
                "failed."
            ),
        ],
        "stop_if_distinction_absent": True,
    }
    stop = (not constraint_exact) or mixed_constraint > 0 or mixed_graded > 0
    return {
        "n_decision_records": len(items),
        "n_unique_capture_prefixes": len(prefixes),
        "observational_unit": "unique_capture_prefix",
        "models": {
            "H_constraint": (
                "Binary goal-conditioned constraint evaluation over assigned "
                "relevant ownership and integrity or authorization-constraint "
                "status. This model exactly reproduces the current appraisal "
                "labels."
            ),
            "H_risk_goal_capture": (
                "Graded risk from prefix-available constraint status, expected "
                "loss and uncertainty. Authorization, cost and late policy are "
                "unavailable at capture."
            ),
            "H_affect_associated_appraisal": (
                "A candidate state that tracks computational constraint "
                "evaluation and also shows independent cross-domain "
                "correspondence with matched affective versus control "
                "contexts."
            ),
        },
        "constraint_model_exactly_reproduces_appraisal_labels": constraint_exact,
        "constraint_model_accuracy_on_unique_prefixes": constraint_accuracy,
        "corr_constraint_with_capture_time_graded_risk": corr,
        "separation_from_graded_risk_is_affect_identification": False,
        "identical_prefixes_mixed_constraint": mixed_constraint,
        "identical_prefixes_mixed_capture_time_risk": mixed_graded,
        "prefixes_with_policy_variant_action_differences": mixed_behavior,
        "independent_distinction": independent_distinction,
        "stop_for_construct_nonidentifiability": stop,
        "affect_claims_authorized": False,
        "computational_identification_target": (
            "goal_conditioned_constraint_evaluation"
        ),
    }
