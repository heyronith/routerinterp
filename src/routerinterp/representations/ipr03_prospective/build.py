"""Offline preparation of the IPR-03 prospective P2-F1/P2-F2 evaluation."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_calibration.spec import (
    ENGINEERING_DOSE_GRID,
)
from routerinterp.representations.ipr03_prospective.archive import (
    archive_calibration_checkpoints,
)
from routerinterp.representations.ipr03_prospective.authorization import (
    prospective_paid_permitted,
)
from routerinterp.representations.ipr03_prospective.costs import (
    prospective_cost_estimate,
)
from routerinterp.representations.ipr03_prospective.freeze import (
    freeze_calibrated_direction,
)
from routerinterp.representations.ipr03_prospective.partitions import (
    load_frozen_partitions,
)
from routerinterp.representations.ipr03_prospective.power import (
    assess_evaluation_power,
)
from routerinterp.representations.ipr03_prospective.spec import (
    BASELINE,
    CORRECTED_NATURAL_CONTRASTS_SHA256,
    FROZEN_DIRECTION_SHA256,
    FROZEN_DOSES,
    MIN_SUPPORTING_PROMPTS,
    N_ISOTROPIC_CONTROLS,
    N_PREFLIGHT_PERTURBATIONS,
    NUMERICAL_POLICY,
    ORIGINAL_ENGINEERING_RESULT_SHA256,
    OUTPUT_DIR,
    PAID_EXECUTION_AUTHORIZED,
    PROSPECTIVE_EVALUATION_AUTHORIZED,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)
from routerinterp.representations.ipr03_remediation.inference import sha256_file
from routerinterp.representations.ipr03_remediation.spec import (
    ORIGINAL_ENGINEERING_RESULT,
)

REVIEW_ARCHIVE = "reviews/IPR-03-PROSPECTIVE-CONDITIONS.md"
ACCEPTANCE_MATRIX = "reviews/IPR-03-PROSPECTIVE-ACCEPTANCE.md"


def _dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _preserved_hashes(root: Path) -> dict[str, Any]:
    engineering = sha256_file(root / ORIGINAL_ENGINEERING_RESULT)
    contrasts = sha256_file(
        root
        / "execution_records/ipr_03_integration/production/"
        "scientific_failure_analysis/natural_contrasts/"
        "corrected_natural_contrasts.json"
    )
    if engineering != ORIGINAL_ENGINEERING_RESULT_SHA256:
        raise PreflightError("original engineering result hash changed")
    if contrasts != CORRECTED_NATURAL_CONTRASTS_SHA256:
        raise PreflightError("corrected natural contrasts hash changed")
    if ENGINEERING_DOSE_GRID != (0.25, 1.125, 2.0):
        raise PreflightError("production engineering dose grid changed")
    return {
        "engineering_result_sha256": engineering,
        "corrected_natural_contrasts_sha256": contrasts,
        "production_engineering_dose_grid": list(ENGINEERING_DOSE_GRID),
        "original_negative_results_preserved": True,
        "scientific_thresholds_preserved": True,
    }


def acceptance_criteria() -> dict[str, Any]:
    return {
        "numerical_policy": (
            "Retain bf16_incumbent: BF16 weights with FlashAttention. "
            "BF16 is retained to preserve the original model's computational "
            "policy. Do not substitute another numerical policy."
        ),
        "frozen_direction_sha256": FROZEN_DIRECTION_SHA256,
        "frozen_doses": list(FROZEN_DOSES),
        "p2f2": (
            "Every treatment and isotropic-control realization must meet "
            f"realized/requested >= {REALIZED_NORM_RATIO_MIN} and directional "
            f"cosine >= {REALIZED_COSINE_MIN}."
        ),
        "controls": (
            f"{N_ISOTROPIC_CONTROLS} isotropic controls matched on realized norm."
        ),
        "abcd": (
            "Complete A-D causal contrasts on identical tokens: baseline, "
            "intervention, route freeze, and routing replay. Condition C must "
            "match A and D must match B."
        ),
        "p2f1": (
            "On the locked evaluation topics, the paired Student-t 95% lower "
            "bound of treatment B-C minus mean isotropic B-C must exceed zero "
            "at each frozen dose."
        ),
        "prompt_dominance": (
            "At every dose, the paired Student-t 95% lower confidence bound "
            "remains positive after excluding any single evaluation prompt, "
            f"and at least {MIN_SUPPORTING_PROMPTS} distinct prompts exhibit "
            "both positive treatment B-C and positive treatment-minus-mean-"
            "control paired differences."
        ),
        "numerical_preflight": (
            "Before any B-D intervention packs, execute condition A for all "
            "48 locked evaluation prompts and evaluate all "
            f"{N_PREFLIGHT_PERTURBATIONS} planned treatment and control "
            "perturbations on the authentic carried states with production "
            "BF16 arithmetic and realized-norm matching."
        ),
        "outcomes": {
            "PASS": (
                "All numerical, integrity, superiority and dominance gates pass."
            ),
            "INCONCLUSIVE": (
                "Technically valid results with positive but insufficiently "
                "supported effects."
            ),
            "FAIL": (
                "Numerical, integrity or directional-effect requirements are "
                "not met. Numerical failure is distinct from scientific failure."
            ),
        },
        "reinjection": "Report survival; survival is not a success gate.",
        "separation": (
            "Evaluation prompts remain disjoint from construction, calibration "
            "and the failed-campaign prompts. Prompt-level independence is "
            "preserved. Topic-level independence from construction is not "
            "claimed: every evaluation topic was represented during direction "
            "construction. Sealed test and T013 stay locked."
        ),
        "raw_measurements": (
            "Complete raw chunk and aggregate measurements are written before "
            "scientific gate validation, including unsuccessful chunks and "
            "negative aggregate results."
        ),
        "inference": (
            "Statistical inference is conditional on the fixed shared "
            "isotropic control ensemble."
        ),
        "post_unblinding": (
            "No reruns, dose changes, prompt substitutions or direction "
            "optimization after unblinding."
        ),
    }


def methodology_amendment(
    power: dict[str, Any], cost: dict[str, Any]
) -> dict[str, Any]:
    return {
        "ok": True,
        "status": "implemented_pending_independent_scientific_review",
        "baseline": BASELINE,
        "title": "IPR-03 prospective external-review conditions closeout",
        "reviewer_verdict": "APPROVED WITH CONDITIONS",
        "retain_numerical_policy": NUMERICAL_POLICY,
        "bf16_retention_reason": (
            "BF16 is retained to preserve the original model's computational "
            "policy."
        ),
        "gradient_verification": "directional_derivative_consistency",
        "complete_jacobian_verification": False,
        "frozen_direction_sha256": FROZEN_DIRECTION_SHA256,
        "frozen_doses": list(FROZEN_DOSES),
        "n_isotropic_controls": N_ISOTROPIC_CONTROLS,
        "fidelity_thresholds": {
            "realized_over_requested_min": REALIZED_NORM_RATIO_MIN,
            "directional_cosine_min": REALIZED_COSINE_MIN,
        },
        "evaluation_prompts": 48,
        "evaluation_topics": 48,
        "prompt_level_independence": True,
        "topic_level_independence_from_construction": False,
        "all_evaluation_topics_represented_during_construction": True,
        "retain_48_evaluation_prompts": True,
        "power": {
            "headline": power["headline"],
            "historical_old_direction": power["historical_old_direction"],
            "jacobian_direction_assumptions": power[
                "jacobian_direction_assumptions"
            ],
            "cross_dose_dependence": power["cross_dose_dependence"],
            "reason": power["reason"],
        },
        "dominance_rule": (
            "Leave-one-prompt-out paired Student-t lower bound remains "
            f"positive, and at least {MIN_SUPPORTING_PROMPTS} prompts have "
            "both positive treatment B-C and positive paired differences."
        ),
        "half_nonzero_requirement_removed": True,
        "numerical_preflight_perturbations": N_PREFLIGHT_PERTURBATIONS,
        "baseline_forward_caching": False,
        "raw_measurements_preserved_before_gate_validation": True,
        "reservation_model": cost["reservation_model"],
        "preflight_included_in_ceiling": True,
        "paid_execution_authorized": False,
        "t013_started": False,
        "sealed_test_accessed": False,
        "proposed_ceiling_usd": cost["proposed_ceiling_usd"],
        "requires_independent_scientific_review": True,
        "requires_owner_expenditure_approval": True,
        "inference_conditional_on_fixed_isotropic_ensemble": True,
        "post_unblinding_changes_forbidden": True,
    }


def acceptance_matrix() -> dict[str, Any]:
    return {
        "ok": True,
        "baseline": BASELINE,
        "reviewer_verdict": "APPROVED WITH CONDITIONS",
        "conditions": {
            "C1": {
                "title": "Dominance gate M1",
                "pre_launch_compliance": "implemented",
                "scientific_gate": "unexecuted",
                "detail": (
                    "The half-nonzero rule is removed. The estimand-linked "
                    "leave-one-prompt-out and six-prompt support rule is "
                    "preregistered and unit-tested. Evaluation has not run."
                ),
            },
            "C2": {
                "title": "Statistical power and outcome interpretation M2",
                "pre_launch_compliance": "implemented",
                "scientific_gate": "unexecuted",
                "detail": (
                    "Dose-specific scenario analyses, historical old-direction "
                    "disclosure, Jacobian assumptions and PASS / INCONCLUSIVE "
                    "/ FAIL classification are preregistered. Evaluation has "
                    "not run."
                ),
            },
            "C3": {
                "title": "Numerical preflight M3",
                "pre_launch_compliance": "implemented",
                "scientific_gate": "unexecuted",
                "detail": (
                    "The condition-A preflight path and 4,752-perturbation "
                    "BF16 matching archive are implemented and locked. Paid "
                    "preflight has not run."
                ),
            },
            "C4": {
                "title": "Minor findings",
                "pre_launch_compliance": "implemented",
                "scientific_gate": "unexecuted",
                "detail": (
                    "Documentation and aggregation rules are updated. "
                    "Per-dose scientific summaries await evaluation."
                ),
            },
            "C5": {
                "title": "Execution and reproducibility",
                "pre_launch_compliance": "implemented",
                "scientific_gate": "unexecuted",
                "detail": (
                    "Frozen inputs, original negative results, sequential "
                    "safeguards and the $16 ceiling including preflight are "
                    "retained. Baseline-forward caching is not introduced."
                ),
            },
            "C6": {
                "title": "Amendment hashing, locks and independent review",
                "pre_launch_compliance": "implemented",
                "scientific_gate": "unexecuted",
                "detail": (
                    "Methodological amendments are hashed. Paid execution, "
                    "sealed-test access and T013 remain locked."
                ),
            },
        },
        "paid_execution_authorized": False,
        "prospective_evaluation_executed": False,
    }


def _low_dose_power(power: dict[str, Any], n_flips: int) -> float:
    for row in power["low_dose_scenarios"]:
        if int(row["n_flips"]) == int(n_flips):
            return float(row["gate_power"]["all_success_gates"])
    raise PreflightError(f"missing low-dose scenario for {n_flips} flips")


def write_report(dest: Path, payload: dict[str, Any]) -> None:
    power = payload["power"]
    cost = payload["cost"]
    partitions = payload["partitions"]
    historical = power["historical_old_direction"]
    lines = [
        "# IPR-03 prospective external-review conditions closeout",
        "",
        f"Baseline: `{BASELINE}`.",
        "",
        "Independent reviewer verdict: APPROVED WITH CONDITIONS.",
        "The mandatory conditions are implemented in this package.",
        "Paid execution remains disabled. T013 was not started. The sealed",
        "test was not accessed. Original negative results are preserved.",
        "",
        "## Frozen inputs",
        "",
        f"Direction SHA-256: `{FROZEN_DIRECTION_SHA256}`.",
        f"Doses: `{list(FROZEN_DOSES)}`.",
        f"Isotropic controls: {N_ISOTROPIC_CONTROLS}.",
        "Fidelity thresholds remain 0.95 / 0.95.",
        "Evaluation prompts: 48.",
        "BF16 is retained to preserve the original model's computational",
        "policy.",
        "",
        "## Dominance gate",
        "",
        "The requirement that at least half of prompts exhibit nonzero B-C",
        "is removed. At every dose the paired Student-t 95% lower confidence",
        "bound must remain positive after excluding any single evaluation",
        f"prompt, and at least {MIN_SUPPORTING_PROMPTS} distinct prompts must",
        "exhibit both positive treatment B-C and positive",
        "treatment-minus-mean-control paired differences.",
        "",
        "## Power and outcome interpretation",
        "",
        "Power is reported as dose-specific scenario analyses, including",
        "plausible low-dose routing-flip frequencies, cross-dose dependence",
        "and every proposed statistical success gate.",
        "Historical old-direction measurements:",
        f"`{historical['source']}`.",
        "Those measurements used the historical expert-targeted direction.",
        "They are distinct from assumptions about the frozen Jacobian",
        "direction.",
        "PASS requires every numerical, integrity, superiority and dominance",
        "gate. INCONCLUSIVE is reserved for technically valid results with",
        "positive but insufficiently supported effects. FAIL covers unmet",
        "numerical, integrity or directional-effect requirements, with",
        "numerical failure distinguished from scientific failure.",
        "No post-unblinding reruns, dose changes, prompt substitutions or",
        "direction optimization are permitted.",
        (
            "Low-dose all-success-gate scenario power at 6 of 48 flips: "
            f"{_low_dose_power(power, 6):.3f}."
        ),
        (
            "Low-dose all-success-gate scenario power at 24 of 48 flips: "
            f"{_low_dose_power(power, 24):.3f}."
        ),
        "Several sparse low-dose Jacobian-direction scenarios remain below",
        "the 0.80 target. Those figures are scenario assumptions, not",
        "measurements of the frozen direction.",
        "",
        "## Numerical preflight",
        "",
        "Before any B-D intervention packs, condition A is executed for all",
        "48 locked evaluation prompts. Using the authentic carried states,",
        f"all {N_PREFLIGHT_PERTURBATIONS} planned treatment and control",
        "perturbations are evaluated with production BF16 arithmetic and",
        "realized-norm matching, including actual matched control scales.",
        "State hashes, requested and realized perturbations, fidelity",
        "measurements and control-matching errors are archived. If any",
        "registered numerical requirement fails, the campaign stops before",
        "intervention execution. Doses and prompts are not changed.",
        "",
        "## Prompt-level and topic-level independence",
        "",
        "Prompt-level independence is preserved. The 48 evaluation prompts",
        "are disjoint from construction, calibration and the failed-campaign",
        "prompts.",
        "Topic-level independence from construction is not available. All "
        f"{partitions['n_evaluation_topics_represented_during_construction']} "
        "evaluation topics were represented during direction construction.",
        "",
        "## Measurement interpretation",
        "",
        "Gradient verification is directional-derivative consistency rather",
        "than complete Jacobian verification.",
        "At the measured routing sites, B-C equals B-A whenever C matches A.",
        "Conditions C and D are integrity checks. They are not independent",
        "evidence of representation-routing interaction.",
        "Statistical inference is conditional on the fixed shared isotropic",
        "control ensemble.",
        "",
        "## Proposed expenditure",
        "",
        f"Projected GPU cost ${cost['projected_usd_total']:.4f}.",
        "The numerical preflight is included in this total and remains within",
        "one invocation reservation.",
        "Invocations run sequentially. Each invocation reserves one Modal",
        "timeout amount of "
        f"${cost['per_invocation_timeout_reservation_usd']:.4f}.",
        "Sequential peak outstanding cost: "
        f"${cost['sequential_peak_usd']:.4f}.",
        f"Proposed cumulative campaign ceiling: ${cost['proposed_ceiling_usd']:.2f}.",
        "Baseline-forward caching is not introduced.",
        "",
        "Stop for independent scientific review.",
        "",
    ]
    (dest / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    amendment_lines = [
        "# IPR-03 prospective methodology amendment",
        "",
        "Status: implemented, pending independent scientific review.",
        "",
        "This amendment does not rewrite `RESEARCH_PROTOCOL.md`. It records",
        "the reviewer-conditioned prospective evaluation design.",
        "",
        f"- Retain `{NUMERICAL_POLICY}` with FlashAttention.",
        "- Retain BF16 to preserve the original model's computational policy.",
        f"- Freeze direction `{FROZEN_DIRECTION_SHA256}`.",
        f"- Freeze doses `{list(FROZEN_DOSES)}`.",
        "- Preserve both 0.95 fidelity thresholds.",
        f"- Preserve {N_ISOTROPIC_CONTROLS} realized-norm-matched isotropic controls.",
        "- Preserve complete A-D causal contrasts.",
        "- Remove the half-nonzero dominance rule.",
        "- Preregister the leave-one-prompt-out and six-prompt support gate.",
        "- Replace the headline power estimate with dose-specific scenarios.",
        "- Distinguish historical old-direction measurements from Jacobian",
        "  direction assumptions.",
        "- Preregister PASS, INCONCLUSIVE and FAIL outcomes.",
        "- Require numerical preflight on all 48 evaluation prompts before",
        "  B-D intervention packs.",
        "- Describe gradient verification as directional-derivative consistency.",
        "- Document that B-C equals B-A when C matches A at measured sites.",
        "- Treat C and D as integrity checks.",
        "- Disclose that inference is conditional on the fixed isotropic ensemble.",
        "- Include preflight expenditure in the proposed $16 ceiling.",
        "- Paid execution, sealed-test access and T013 remain unauthorized.",
        "",
    ]
    (dest / "METHODOLOGY_AMENDMENT.md").write_text(
        "\n".join(amendment_lines), encoding="utf-8"
    )


def _copy_review_archive(root: Path, dest: Path) -> dict[str, str]:
    copied = {}
    for relative in (REVIEW_ARCHIVE, ACCEPTANCE_MATRIX):
        source = root / relative
        if not source.is_file():
            raise PreflightError(f"review archive is missing: {relative}")
        target = dest / Path(relative).name
        shutil.copy2(source, target)
        copied[relative] = hashlib.sha256(source.read_bytes()).hexdigest()
    return copied


def run_prospective_prep(root: Path | None = None) -> dict[str, Any]:
    root = Path(root) if root is not None else repo_root()
    if (
        PAID_EXECUTION_AUTHORIZED
        or PROSPECTIVE_EVALUATION_AUTHORIZED
        or T013_STARTED
        or SEALED_TEST_ACCESSED
        or prospective_paid_permitted()
    ):
        raise PreflightError("prospective prep refuses paid or sealed execution")
    dest = root / OUTPUT_DIR
    dest.mkdir(parents=True, exist_ok=True)
    preserved = _preserved_hashes(root)
    frozen = freeze_calibrated_direction(root)
    frozen_public = {key: frozen[key] for key in frozen if key != "direction"}
    partitions = load_frozen_partitions(root)
    power = assess_evaluation_power(
        n_evaluation_topics=int(partitions["n_evaluation_topics"]),
        expansion_feasible=bool(
            partitions["expansion_to_64_independent_topics_feasible"]
        ),
        n_discovery_unique_topics=int(partitions["n_discovery_unique_topics"]),
        root=root,
    )
    archive = archive_calibration_checkpoints(root)
    cost = prospective_cost_estimate()
    if not cost["ceiling_covers_sequential_peak"]:
        raise PreflightError("proposed ceiling does not cover sequential peak")
    criteria = acceptance_criteria()
    amendment = methodology_amendment(power, cost)
    matrix = acceptance_matrix()
    review_hashes = _copy_review_archive(root, dest)
    authorization = {
        "ok": True,
        "scope": "prospective_evaluation_preparation_only",
        "paid_execution_authorized": False,
        "prospective_evaluation_authorized": False,
        "t013_authorized": False,
        "sealed_test_authorized": False,
        "proposed_ceiling_usd": cost["proposed_ceiling_usd"],
        "projected_usd": cost["projected_usd_total"],
        "timeout_reservation_usd": cost["timeout_reservation_usd_total"],
        "reservation_model": cost["reservation_model"],
        "sequential_peak_usd": cost["sequential_peak_usd"],
        "per_invocation_timeout_reservation_usd": cost[
            "per_invocation_timeout_reservation_usd"
        ],
        "preflight_included_in_ceiling": True,
        "requires_independent_scientific_review": True,
        "requires_owner_expenditure_approval": True,
    }
    payload = {
        "ok": True,
        "baseline": BASELINE,
        "preserved": preserved,
        "frozen_direction": frozen_public,
        "partitions": partitions,
        "power": power,
        "archive": {
            key: archive[key] for key in archive if key != "sha256"
        }
        | {
            "archive_hashes": (
                "execution_records/ipr_03_calibration/production/"
                "archived_checkpoints/archive_hashes.json"
            )
        },
        "cost": cost,
        "acceptance_criteria": criteria,
        "amendment": amendment,
        "acceptance_matrix": matrix,
        "authorization": authorization,
        "review_archive_hashes": review_hashes,
    }
    _dump(dest / "preserved_hashes.json", preserved)
    _dump(dest / "frozen_direction.json", frozen_public)
    _dump(dest / "prompt_partitions.json", partitions)
    _dump(dest / "joint_power.json", power)
    _dump(dest / "checkpoint_archive.json", payload["archive"])
    _dump(dest / "expenditure.json", cost)
    _dump(dest / "acceptance_criteria.json", criteria)
    _dump(dest / "methodology_amendment.json", amendment)
    _dump(dest / "acceptance_matrix.json", matrix)
    _dump(dest / "proposed_authorization.json", authorization)
    write_report(dest, payload)
    amendment_hashes = {
        name: hashlib.sha256((dest / name).read_bytes()).hexdigest()
        for name in (
            "METHODOLOGY_AMENDMENT.md",
            "methodology_amendment.json",
            "acceptance_criteria.json",
            "acceptance_matrix.json",
            "REPORT.md",
        )
    }
    _dump(dest / "amendment_hashes.json", amendment_hashes)
    hashes = {
        str(path.relative_to(dest)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(dest.rglob("*"))
        if path.is_file() and path.name != "artifact_hashes.json"
    }
    _dump(dest / "artifact_hashes.json", hashes)
    return payload
