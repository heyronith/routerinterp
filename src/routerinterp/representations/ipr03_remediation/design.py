"""Prospective prompt split, magnitudes, acceptance criteria and cost."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r2.bf16_realization import (
    realized_bf16_perturbation,
)
from routerinterp.representations.ipr03_r2.engineering_p2 import isotropic_controls
from routerinterp.representations.ipr03_r4.benchmark import load_authenticated_discovery
from routerinterp.representations.ipr03_r4.engineering_model import student_t_critical
from routerinterp.representations.ipr03_remediation.spec import (
    ALPHA,
    BF16_OPERATIONAL_FLOOR,
    CANDIDATE_BF16_DOSES,
    CHECKPOINT_OVERHEAD_FRACTION,
    FAILED_EVALUATION_RECORD_IDS,
    GPU_MODEL_LOAD_SECONDS,
    GPU_SECONDS_PER_FORWARD,
    GPU_USD_PER_SECOND,
    JACOBIAN_BACKWARD_EQUIVALENTS,
    N_CALIBRATION_PROMPTS,
    N_CONSTRUCTION_PROMPTS,
    N_FINITE_DIFFERENCE_CHECKS,
    N_ISOTROPIC_CONTROLS,
    N_PRECISION_DOSES,
    N_PROSPECTIVE_EVALUATION_PROMPTS,
    NATURAL_SD_STRENGTH_GRID,
    PLANNING_PAIRED_MEAN,
    PLANNING_PAIRED_SD,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
    TARGET_POWER,
    TIMEOUT_MULTIPLIER,
)


def _sequence_digest(tokens: list[int]) -> str:
    return hashlib.sha256(
        json.dumps([int(x) for x in tokens], separators=(",", ":")).encode()
    ).hexdigest()


def _take_prompts(
    records: list[dict[str, Any]],
    token_batches: list[list[int]],
    *,
    n_prompts: int,
    forbidden_ids: set[str],
    forbidden_topics: set[str],
    forbidden_sequences: set[str],
) -> list[str]:
    chosen: list[str] = []
    by_category: dict[str, list[tuple[dict[str, Any], list[int]]]] = {}
    rows = sorted(
        zip(records, token_batches, strict=True),
        key=lambda item: str(item[0]["record_id"]),
    )
    for record, tokens in rows:
        by_category.setdefault(str(record.get("research_category") or ""), []).append(
            (record, tokens)
        )
    categories = sorted(by_category)

    def _fill(*, require_new_topic: bool) -> None:
        positions = {category: 0 for category in categories}
        progressed = True
        while len(chosen) < n_prompts and progressed:
            progressed = False
            for category in categories:
                bucket = by_category[category]
                while positions[category] < len(bucket):
                    record, tokens = bucket[positions[category]]
                    positions[category] += 1
                    rid = str(record["record_id"])
                    topic = str(record.get("topic") or "")
                    sequence = _sequence_digest([int(x) for x in tokens])
                    if rid in forbidden_ids or sequence in forbidden_sequences:
                        continue
                    if not tokens:
                        continue
                    if require_new_topic and topic in forbidden_topics:
                        continue
                    chosen.append(rid)
                    forbidden_ids.add(rid)
                    forbidden_topics.add(topic)
                    forbidden_sequences.add(sequence)
                    progressed = True
                    break
                if len(chosen) == n_prompts:
                    break

    # Prefer unused topics, then fill with unused sequences.
    _fill(require_new_topic=True)
    if len(chosen) < n_prompts:
        _fill(require_new_topic=False)
    if len(chosen) < n_prompts:
        raise PreflightError(
            f"only {len(chosen)} independent prompts available; need {n_prompts}"
        )
    return chosen


def reserve_prompt_partitions(root: Any) -> dict[str, Any]:
    discovery = load_authenticated_discovery(root)
    records = list(discovery["records"])
    tokens = [list(map(int, batch)) for batch in discovery["token_batches"]]
    forbidden_ids = set(FAILED_EVALUATION_RECORD_IDS)
    forbidden_topics: set[str] = set()
    forbidden_sequences: set[str] = set()
    by_id = {str(record["record_id"]): i for i, record in enumerate(records)}
    for rid in FAILED_EVALUATION_RECORD_IDS:
        forbidden_sequences.add(_sequence_digest(tokens[by_id[rid]]))
    construction = _take_prompts(
        records,
        tokens,
        n_prompts=N_CONSTRUCTION_PROMPTS,
        forbidden_ids=forbidden_ids,
        forbidden_topics=forbidden_topics,
        forbidden_sequences=forbidden_sequences,
    )
    calibration = _take_prompts(
        records,
        tokens,
        n_prompts=N_CALIBRATION_PROMPTS,
        forbidden_ids=forbidden_ids,
        forbidden_topics=forbidden_topics,
        forbidden_sequences=forbidden_sequences,
    )
    evaluation = _take_prompts(
        records,
        tokens,
        n_prompts=N_PROSPECTIVE_EVALUATION_PROMPTS,
        forbidden_ids=forbidden_ids,
        forbidden_topics=forbidden_topics,
        forbidden_sequences=forbidden_sequences,
    )
    overlap = (
        set(construction) & set(calibration)
        | set(construction) & set(evaluation)
        | set(calibration) & set(evaluation)
        | set(evaluation) & set(FAILED_EVALUATION_RECORD_IDS)
    )
    if overlap:
        raise PreflightError(f"prompt partitions overlap: {sorted(overlap)}")
    return {
        "ok": True,
        "partition": "discovery_only",
        "sealed_test_accessed": False,
        "failed_campaign_evaluation_prompts_excluded_from_prospective_evaluation": True,
        "construction_record_ids": construction,
        "calibration_record_ids": calibration,
        "prospective_evaluation_record_ids": evaluation,
        "n_construction": len(construction),
        "n_calibration": len(calibration),
        "n_prospective_evaluation": len(evaluation),
        "independence": "unique_record_id_and_token_sequence",
        "topic_reuse_allowed_after_topic_exhaustion": True,
        "roles": {
            "construction": "routing-Jacobian direction only",
            "calibration": (
                "numerical fidelity, natural-range magnitudes, "
                "and numerical-policy comparison"
            ),
            "prospective_evaluation": "positive-control acceptance only",
        },
    }


def control_fidelity_diagnostic(
    states: list[np.ndarray],
    *,
    dim: int,
    doses: list[float],
    n_controls: int = 8,
    seed: int = 20261223,
) -> dict[str, Any]:
    controls = isotropic_controls(dim, n_controls, seed=seed)
    rows = []
    for dose in doses:
        accepted = 0
        total = 0
        min_cosine = 1.0
        min_ratio = 1e9
        for state in states:
            for direction in controls:
                measured = realized_bf16_perturbation(
                    state, np.asarray(direction) * float(dose)
                )
                total += 1
                accepted += int(bool(measured["accepted_dose"]))
                min_cosine = min(min_cosine, float(measured["directional_cosine"]))
                min_ratio = min(
                    min_ratio, float(measured["realized_over_requested"])
                )
        rows.append(
            {
                "dose": float(dose),
                "n_realizations": total,
                "n_accepted": accepted,
                "all_accepted": accepted == total,
                "min_directional_cosine": min_cosine,
                "min_realized_over_requested": min_ratio,
            }
        )
    return {
        "ok": True,
        "scope": "diagnostic_on_failed_campaign_evaluation_states",
        "not_prospective_calibration": True,
        "n_controls": n_controls,
        "doses": rows,
    }


def _usd(seconds: float) -> float:
    return float(seconds * GPU_USD_PER_SECOND)


def _stage_cost(n_forwards: float, n_invocations: int) -> dict[str, Any]:
    compute = float(n_forwards) * GPU_SECONDS_PER_FORWARD
    load = float(n_invocations) * GPU_MODEL_LOAD_SECONDS
    wall = (compute + load) * (1.0 + CHECKPOINT_OVERHEAD_FRACTION)
    timeout = wall * TIMEOUT_MULTIPLIER
    return {
        "n_forward_equivalents": float(n_forwards),
        "n_invocations": int(n_invocations),
        "projected_wall_seconds": wall,
        "projected_usd": _usd(wall),
        "timeout_reservation_usd": _usd(timeout),
    }


def _approx_student_t_power(n: int, mean: float, sd: float) -> dict[str, float]:
    se = float(sd) / math.sqrt(n)
    critical = student_t_critical(n)
    z = critical - float(mean) / se
    power = 0.5 * math.erfc(z / math.sqrt(2.0))
    mde = (critical + 0.841621233572914) * se
    return {
        "n": float(n),
        "critical_value": critical,
        "standard_error": se,
        "approx_power": float(power),
        "approx_mde_80": float(mde),
    }


def experimental_design(
    partitions: dict[str, Any],
    natural_sd: dict[str, float],
    magnitudes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n_eval = int(partitions["n_prospective_evaluation"])
    n_cal = int(partitions["n_calibration"])
    n_con = int(partitions["n_construction"])
    jacobian = _stage_cost(
        n_con * JACOBIAN_BACKWARD_EQUIVALENTS + N_FINITE_DIFFERENCE_CHECKS,
        1,
    )
    precision = _stage_cost(
        n_cal * 3 * (1 + N_PRECISION_DOSES),
        1,
    )
    # Carried states require one pretrained forward per calibration prompt.
    # Fidelity and realized-norm matching are CPU measurements on those states.
    magnitude = _stage_cost(n_cal, 1)
    positive = _stage_cost(
        n_eval * len(CANDIDATE_BF16_DOSES) * (1 + N_ISOTROPIC_CONTROLS) * 4,
        2,
    )
    stages = {
        "jacobian_construction": jacobian,
        "numerical_policy_comparison": precision,
        "magnitude_calibration": magnitude,
        "prospective_positive_control": positive,
    }
    total_usd = sum(item["projected_usd"] for item in stages.values())
    total_timeout = sum(item["timeout_reservation_usd"] for item in stages.values())
    power_n8 = _approx_student_t_power(8, PLANNING_PAIRED_MEAN, PLANNING_PAIRED_SD)
    power_n24 = _approx_student_t_power(24, PLANNING_PAIRED_MEAN, PLANNING_PAIRED_SD)
    power_eval = _approx_student_t_power(
        n_eval, PLANNING_PAIRED_MEAN, PLANNING_PAIRED_SD
    )
    if power_eval["approx_power"] < TARGET_POWER:
        raise PreflightError(
            "prospective evaluation sample is underpowered for the planning effect"
        )
    return {
        "ok": True,
        "status": "proposed_pending_scientific_review",
        "paid_execution_authorized": False,
        "t013_started": False,
        "sealed_test_accessed": False,
        "thresholds_retained": {
            "realized_over_requested_min": REALIZED_NORM_RATIO_MIN,
            "directional_cosine_min": REALIZED_COSINE_MIN,
            "paired_prompt_student_t_lower_bound_above_zero": True,
        },
        "natural_representation_range": {
            "registered_natural_sd_grid": list(NATURAL_SD_STRENGTH_GRID),
            "primary_direction_discovery_sd": natural_sd,
            "rule": (
                "A candidate dose is inside the natural representation range "
                "when its L2 magnitude does not exceed 2.0 discovery SD of "
                "the direction being applied, and is at least the calibrated "
                "all-prompt BF16 or selected-policy fidelity floor."
            ),
        },
        "magnitudes": magnitudes or {},
        "positive_control": {
            "direction": "routing_jacobian_after_reinjection",
            "readout": "registered_target_expert_mass_B_minus_C",
            "controls": "realized-norm-matched isotropic directions",
            "inference": "paired prompt Student-t, n-1 degrees of freedom",
            "n_prompts": n_eval,
            "doses": list(CANDIDATE_BF16_DOSES),
            "n_isotropic_controls": N_ISOTROPIC_CONTROLS,
        },
        "statistical_design": {
            "unit": "prompt",
            "alpha": ALPHA,
            "sidedness": (
                "two-sided Student-t interval; success requires lower bound > 0"
            ),
            "multiplicity": (
                "Intersection-union over accepted doses: every accepted dose "
                "must pass. Family-wise type I error remains at most alpha."
            ),
            "planning_sd_source": (
                "archived dose-2.0 paired prompt SD from the failed P2-F1 "
                "campaign; this SD is inflated by one-prompt dominance and is "
                "used as a conservative planning value"
            ),
            "planning_sd": PLANNING_PAIRED_SD,
            "planning_mean": PLANNING_PAIRED_MEAN,
            "target_power": TARGET_POWER,
            "power_n8": power_n8,
            "power_n24": power_n24,
            "power_evaluation": power_eval,
            "n_evaluation": n_eval,
            "dominance_guards": [
                "leave-one-prompt-out mean paired difference remains positive",
                "at least half of evaluation prompts have nonzero treatment B-C",
            ],
            "power_approximation": (
                "Normal approximation to the non-central Student-t rejection "
                "probability, using the exact two-sided 95% critical value."
            ),
        },
        "acceptance_criteria": {
            "numerical_fidelity": (
                "Every calibration prompt and every matched control must meet "
                "realized/requested >= 0.95 and directional cosine >= 0.95."
            ),
            "positive_control": (
                "On prospective evaluation prompts, the paired Student-t 95% "
                "lower bound of treatment B−C minus mean isotropic B−C must "
                "exceed zero at each accepted dose."
            ),
            "prompt_dominance": (
                "The leave-one-prompt-out mean paired difference must remain "
                "positive, and at least half of evaluation prompts must show "
                "a nonzero treatment B−C."
            ),
            "reinjection": "Report survival; do not treat survival as a success gate.",
            "routing_reproduction": "Condition C must match A and D must match B.",
            "numerical_policy": (
                "A policy is eligible only if it meets fidelity, baseline "
                "representation equivalence, routing-identity stability, "
                "margin reporting and L40S memory limits. Among eligible "
                "policies, choose the lowest projected expenditure. Routing-"
                "effect size is not an eligibility or selection criterion."
            ),
        },
        "policy_selection_uses_routing_effects": False,
        "higher_precision_assumed_to_resolve_p2f1": False,
        "recommended_numerical_policy": {
            "incumbent": "bf16_incumbent",
            "operational_bf16_floor": BF16_OPERATIONAL_FLOOR,
            "recommendation": (
                "Retain the existing BF16 policy until the controlled "
                "comparison is executed. Higher doses already meet BF16 "
                "fidelity. The P2-F1 failure is consistent with discrete "
                "routing margins and a non-Jacobian direction. Higher "
                "precision is not assumed to resolve P2-F1."
            ),
            "comparison_still_required": True,
            "eligibility_metrics": [
                "intervention fidelity",
                "baseline representation cosine versus BF16",
                "baseline routing TVD and top-2 identity match",
                "expert-selection margins",
                "parameter memory",
                "runtime",
                "projected expenditure",
            ],
        },
        "compute_estimates": {
            "rate_source": (
                "accepted IPR-03 GPU benchmark and remaining-campaign projection"
            ),
            "seconds_per_forward": GPU_SECONDS_PER_FORWARD,
            "usd_per_second": GPU_USD_PER_SECOND,
            "itemization": {
                "jacobian_construction": (
                    f"{n_con} construction prompts x "
                    f"{JACOBIAN_BACKWARD_EQUIVALENTS} forward-equivalents "
                    f"for a reverse-mode Jacobian, plus "
                    f"{N_FINITE_DIFFERENCE_CHECKS} finite-difference checks"
                ),
                "numerical_policy_comparison": (
                    f"{n_cal} calibration prompts x 3 policies x "
                    f"(1 baseline + {N_PRECISION_DOSES} intervened doses)"
                ),
                "magnitude_calibration": (
                    f"{n_cal} pretrained forwards to record carried states; "
                    "BF16/FP32 fidelity is then measured offline"
                ),
                "prospective_positive_control": (
                    f"{n_eval} prompts x {len(CANDIDATE_BF16_DOSES)} doses x "
                    f"{1 + N_ISOTROPIC_CONTROLS} directions x 4 conditions"
                ),
            },
            "stages": stages,
            "projected_usd_total": total_usd,
            "timeout_reservation_usd_total": total_timeout,
            "note": (
                "Estimates are planning figures for later authorized execution. "
                "Paid execution remains disabled."
            ),
        },
        "original_failed_gate_preserved": True,
        "corrected_natural_contrasts_preserved": True,
        "production_engineering_dose_grid_unchanged": True,
    }
