"""Offline preparation of the IPR-03 prospective P2-F1/P2-F2 evaluation."""

from __future__ import annotations

import hashlib
import json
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
    N_ISOTROPIC_CONTROLS,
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
            "Do not substitute another numerical policy."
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
            "The leave-one-prompt-out mean paired difference must remain "
            "positive, and at least half of evaluation prompts must show a "
            "nonzero treatment B-C."
        ),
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
    }


def methodology_amendment(
    power: dict[str, Any], cost: dict[str, Any]
) -> dict[str, Any]:
    return {
        "ok": True,
        "status": "proposed_pending_independent_reviewer_approval",
        "baseline": BASELINE,
        "title": "IPR-03 prospective P2-F1/P2-F2 evaluation amendment",
        "retain_numerical_policy": NUMERICAL_POLICY,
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
        "expansion_to_64_assessed": True,
        "expansion_to_64_feasible": power[
            "expansion_feasible_without_breaking_separation"
        ],
        "retain_48_evaluation_prompts": True,
        "below_target_joint_power": power["below_target_joint_power"],
        "power": {
            "current_joint_independent": power["current"][
                "joint_three_dose_independent"
            ],
            "current_joint_perfectly_correlated": power["current"][
                "joint_three_dose_perfectly_correlated"
            ],
            "candidate_64_joint_independent": power["candidate_64"][
                "joint_three_dose_independent"
            ],
            "planning_assumptions": power["planning_assumptions"],
            "reason": power["reason"],
        },
        "raw_measurements_preserved_before_gate_validation": True,
        "reservation_model": cost["reservation_model"],
        "paid_execution_authorized": False,
        "t013_started": False,
        "sealed_test_accessed": False,
        "proposed_ceiling_usd": cost["proposed_ceiling_usd"],
        "requires_independent_external_review": True,
        "requires_owner_expenditure_approval": True,
    }


def write_report(dest: Path, payload: dict[str, Any]) -> None:
    power = payload["power"]
    cost = payload["cost"]
    partitions = payload["partitions"]
    lines = [
        "# IPR-03 prospective P2-F1/P2-F2 evaluation preparation",
        "",
        f"Baseline: `{BASELINE}`.",
        "",
        "Calibration is scientifically accepted. The original BF16",
        "FlashAttention policy is retained. Paid execution remains disabled.",
        "T013 was not started. The sealed test was not accessed. Original",
        "negative results are preserved.",
        "",
        "## Frozen inputs",
        "",
        f"Direction SHA-256: `{FROZEN_DIRECTION_SHA256}`.",
        f"Doses: `{list(FROZEN_DOSES)}`.",
        f"Isotropic controls: {N_ISOTROPIC_CONTROLS}.",
        "Fidelity thresholds remain 0.95 / 0.95.",
        "Evaluation prompts: 48.",
        "",
        "## Prompt-level and topic-level independence",
        "",
        "Prompt-level independence is preserved. The 48 evaluation prompts",
        "are disjoint from construction, calibration and the failed-campaign",
        "prompts.",
        "Topic-level independence from construction is not available. All "
        f"{partitions['n_evaluation_topics_represented_during_construction']} "
        "evaluation topics were represented during direction construction.",
        "Discovery unique canonical topics: "
        f"{partitions['n_discovery_unique_topics']}.",
        "",
        "## Power and planning assumptions",
        "",
        "Planning mean: "
        f"{power['planning_assumptions']['planning_mean']:.3f}.",
        "Planning SD: "
        f"{power['planning_assumptions']['planning_sd']}.",
        f"Alpha: {power['planning_assumptions']['alpha']}.",
        f"Target power: {power['planning_assumptions']['target_power']:.2f}.",
        "Joint three-dose power at 48 evaluation topics, independent doses: "
        f"{power['current']['joint_three_dose_independent']:.3f}.",
        "Joint three-dose power at 48 evaluation topics, perfectly correlated",
        "doses: "
        f"{power['current']['joint_three_dose_perfectly_correlated']:.3f}.",
        "The independent-dose joint power is below the 0.80 target.",
        "Joint three-dose power at 64 topics, independent doses: "
        f"{power['candidate_64']['joint_three_dose_independent']:.3f}.",
        power["reason"],
        "",
        "## Raw measurements",
        "",
        "Complete raw chunk measurements are written before scientific gate",
        "validation. Unsuccessful chunks and negative aggregate results are",
        "preserved.",
        "",
        "## Proposed expenditure",
        "",
        f"Projected GPU cost ${cost['projected_usd_total']:.4f}.",
        "Invocations run sequentially. Each invocation reserves one Modal",
        "timeout amount of "
        f"${cost['per_invocation_timeout_reservation_usd']:.4f}.",
        "Sequential peak outstanding cost: "
        f"${cost['sequential_peak_usd']:.4f}.",
        "Simultaneous timeout reservation if all invocations were reserved",
        f"together: ${cost['timeout_reservation_usd_total']:.4f}.",
        f"Proposed cumulative campaign ceiling: ${cost['proposed_ceiling_usd']:.2f}.",
        "",
        "The methodology amendment is proposed for independent external",
        "reviewer approval. Stop for that review.",
        "",
    ]
    (dest / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    amendment_lines = [
        "# IPR-03 prospective methodology amendment",
        "",
        "Status: proposed, pending independent external reviewer approval.",
        "",
        "This amendment does not rewrite `RESEARCH_PROTOCOL.md`. It records",
        "the calibrated prospective evaluation design for reviewer approval.",
        "",
        f"- Retain `{NUMERICAL_POLICY}` with FlashAttention.",
        f"- Freeze direction `{FROZEN_DIRECTION_SHA256}`.",
        f"- Freeze doses `{list(FROZEN_DOSES)}`.",
        "- Preserve both 0.95 fidelity thresholds.",
        f"- Preserve {N_ISOTROPIC_CONTROLS} realized-norm-matched isotropic controls.",
        "- Preserve complete A-D causal contrasts.",
        "- Distinguish prompt-level independence from topic-level independence.",
        "- Evaluation prompts remain disjoint from construction and calibration.",
        "- All evaluation topics were represented during direction construction.",
        "- Disclose below-target joint power and the planning assumptions.",
        "- Assessed expansion from 48 to 64 evaluation topics.",
        "- Retain 48 locked evaluation prompts because 64 independent",
        "  topics are unavailable without breaking prospective separation.",
        "- Preserve complete raw measurements before scientific gate validation.",
        "- Authorize sequential invocation reservations under a proposed",
        "  $16 cumulative campaign ceiling.",
        "- Paid execution, sealed-test access and T013 remain unauthorized.",
        "",
    ]
    (dest / "METHODOLOGY_AMENDMENT.md").write_text(
        "\n".join(amendment_lines), encoding="utf-8"
    )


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
    )
    archive = archive_calibration_checkpoints(root)
    cost = prospective_cost_estimate()
    if not cost["ceiling_covers_sequential_peak"]:
        raise PreflightError("proposed ceiling does not cover sequential peak")
    criteria = acceptance_criteria()
    amendment = methodology_amendment(power, cost)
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
        "authorization": authorization,
    }
    _dump(dest / "preserved_hashes.json", preserved)
    _dump(dest / "frozen_direction.json", frozen_public)
    _dump(dest / "prompt_partitions.json", partitions)
    _dump(dest / "joint_power.json", power)
    _dump(dest / "checkpoint_archive.json", payload["archive"])
    _dump(dest / "expenditure.json", cost)
    _dump(dest / "acceptance_criteria.json", criteria)
    _dump(dest / "methodology_amendment.json", amendment)
    _dump(dest / "proposed_authorization.json", authorization)
    write_report(dest, payload)
    hashes = {
        str(path.relative_to(dest)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(dest.rglob("*"))
        if path.is_file() and path.name != "artifact_hashes.json"
    }
    _dump(dest / "artifact_hashes.json", hashes)
    return payload
