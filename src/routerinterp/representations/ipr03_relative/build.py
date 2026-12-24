"""Offline preparation of the IPR-03 relative-dose successor experiment."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_calibration.spec import (
    ENGINEERING_DOSE_GRID,
)
from routerinterp.representations.ipr03_prospective.archive import (
    archive_calibration_checkpoints,
)
from routerinterp.representations.ipr03_relative.authorization import (
    relative_paid_permitted,
)
from routerinterp.representations.ipr03_relative.costs import relative_cost_estimate
from routerinterp.representations.ipr03_relative.doses import (
    authenticate_calibration_median,
    quantify_natural_range_relationship,
)
from routerinterp.representations.ipr03_relative.freeze import (
    freeze_calibrated_direction,
)
from routerinterp.representations.ipr03_relative.partitions import (
    load_frozen_partitions,
)
from routerinterp.representations.ipr03_relative.power import (
    assess_relative_evaluation_power,
)
from routerinterp.representations.ipr03_relative.spec import (
    BASELINE,
    CALIBRATION_MEDIAN_NORM,
    CAMPAIGN_ID,
    CORRECTED_NATURAL_CONTRASTS_SHA256,
    FROZEN_DIRECTION_SHA256,
    INDEPENDENT_PRELAUNCH_REVIEW_CLEARED,
    MIN_SUPPORTING_PROMPTS,
    N_ISOTROPIC_CONTROLS,
    N_PREFLIGHT_PERTURBATIONS,
    NUMERICAL_POLICY,
    ORIGINAL_ABSOLUTE_DOSES,
    ORIGINAL_ENGINEERING_RESULT_SHA256,
    ORIGINAL_PROSPECTIVE_CLASSIFICATION,
    ORIGINAL_PROSPECTIVE_CLOSEOUT,
    OUTPUT_DIR,
    PAID_EXECUTION_AUTHORIZED,
    RANGE_CONSTRAINT_REVISION_APPROVED,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
    RELATIVE_DOSES,
    RELATIVE_EVALUATION_AUTHORIZED,
    REVIEW_ARCHIVE,
    REVIEW_EVIDENCE_DIR,
    REVIEW_MARKDOWN_SHA256,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)
from routerinterp.representations.ipr03_remediation.inference import sha256_file
from routerinterp.representations.ipr03_remediation.spec import (
    ORIGINAL_ENGINEERING_RESULT,
)

ORIGINAL_CLASSIFICATION_SHA256 = (
    "edbd2a719cd99ef1ad6982108c8a800109e8f868ca47807e9999893fc23d153e"
)
ORIGINAL_PREP_REPORT_SHA256 = (
    "75cdbadca1336152bc9e996381317a44e59ff1444b9577759da680b9576b50c2"
)
ORIGINAL_PREP_AMENDMENT_SHA256 = (
    "a7e53fcb0f39bd37069f635883ecc22b2dcde18d911bac41f0262a995e136c56"
)
RETIRED_EVAL_STATES = (
    "execution_records/ipr_03_prospective/production/"
    "IPR-03-prospective-preflight/retrieved/"
    "IPR-03-prospective-preflight/carried_states.json"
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
    classification = sha256_file(root / ORIGINAL_PROSPECTIVE_CLASSIFICATION)
    closeout = json.loads(
        (root / ORIGINAL_PROSPECTIVE_CLOSEOUT).read_text(encoding="utf-8")
    )
    original_report = sha256_file(
        root / "execution_records/ipr_03_prospective_prep/REPORT.md"
    )
    original_amendment = sha256_file(
        root / "execution_records/ipr_03_prospective_prep/METHODOLOGY_AMENDMENT.md"
    )
    if engineering != ORIGINAL_ENGINEERING_RESULT_SHA256:
        raise PreflightError("original engineering result hash changed")
    if contrasts != CORRECTED_NATURAL_CONTRASTS_SHA256:
        raise PreflightError("corrected natural contrasts hash changed")
    if classification != ORIGINAL_CLASSIFICATION_SHA256:
        raise PreflightError("original prospective classification hash changed")
    if original_report != ORIGINAL_PREP_REPORT_SHA256:
        raise PreflightError("original prospective prep report hash changed")
    if original_amendment != ORIGINAL_PREP_AMENDMENT_SHA256:
        raise PreflightError("original prospective methodology amendment changed")
    if closeout.get("outcome") != "FAIL" or closeout.get("failure_class") != (
        "numerical_failure"
    ):
        raise PreflightError(
            "original prospective FAIL numerical result was not preserved"
        )
    if ENGINEERING_DOSE_GRID != (0.25, 1.125, 2.0):
        raise PreflightError("production engineering dose grid changed")
    return {
        "engineering_result_sha256": engineering,
        "corrected_natural_contrasts_sha256": contrasts,
        "original_prospective_classification_sha256": classification,
        "original_prospective_prep_report_sha256": original_report,
        "original_prospective_prep_amendment_sha256": original_amendment,
        "original_prospective_outcome": "FAIL",
        "original_prospective_failure_class": "numerical_failure",
        "production_engineering_dose_grid": list(ENGINEERING_DOSE_GRID),
        "calibration_ineligibility_of_dose_0_25_preserved": True,
        "original_negative_results_preserved": True,
        "never_pool_original_and_successor": True,
        "scientific_thresholds_preserved": True,
    }


def _retired_evaluation_norms(root: Path) -> list[float]:
    payload = json.loads((root / RETIRED_EVAL_STATES).read_text(encoding="utf-8"))
    return [
        float(np.linalg.norm(np.asarray(row["carried_state"], dtype=np.float64)))
        for row in payload["states"]
    ]


def acceptance_criteria() -> dict[str, Any]:
    return {
        "numerical_policy": (
            "Retain bf16_incumbent: BF16 weights with FlashAttention."
        ),
        "frozen_direction_sha256": FROZEN_DIRECTION_SHA256,
        "relative_doses": list(RELATIVE_DOSES),
        "calibration_median_norm": CALIBRATION_MEDIAN_NORM,
        "original_absolute_doses": list(ORIGINAL_ABSOLUTE_DOSES),
        "rounded_percentages_registered": False,
        "p2f2": (
            "Every treatment and isotropic-control realization must meet "
            f"realized/requested >= {REALIZED_NORM_RATIO_MIN} and directional "
            f"cosine >= {REALIZED_COSINE_MIN}."
        ),
        "controls": (
            f"{N_ISOTROPIC_CONTROLS} isotropic controls matched on realized norm."
        ),
        "abcd": "Complete A-D causal contrasts on identical tokens.",
        "p2f1": (
            "Paired Student-t 95% lower bound of treatment B-C minus mean "
            "isotropic B-C must exceed zero at each relative dose."
        ),
        "prompt_dominance": (
            "Leave-one-prompt-out lower bound remains positive and at least "
            f"{MIN_SUPPORTING_PROMPTS} prompts support the effect."
        ),
        "numerical_preflight": (
            "Authenticated numerical preflight on all 48 evaluation prompts "
            f"and {N_PREFLIGHT_PERTURBATIONS} perturbations must complete "
            "before intervention execution. Evaluation carried states must "
            "match the authenticated preflight hashes."
        ),
        "range_constraint": (
            "Quantify relative absolute doses against the historical natural-"
            "range cap. Do not clip or silently relax. Any revised range "
            "constraint requires explicit external approval."
        ),
        "prompt_reuse": (
            "Retain all 48 evaluation prompts. Disclose prior numerical-state "
            "exposure and distinguish it from routing-outcome exposure."
        ),
        "terminal_rule": {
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
        "one_prospective_attempt_only": True,
        "never_pool_with_original_prospective": True,
    }


def methodology_amendment(
    *,
    power: dict[str, Any],
    cost: dict[str, Any],
    median: dict[str, Any],
    range_relationship: dict[str, Any],
    partitions: dict[str, Any],
) -> dict[str, Any]:
    return {
        "ok": True,
        "status": "implemented_pending_independent_prelaunch_review",
        "baseline": BASELINE,
        "campaign_id": CAMPAIGN_ID,
        "title": "IPR-03 relative-dose successor experiment",
        "retain_numerical_policy": NUMERICAL_POLICY,
        "frozen_direction_sha256": FROZEN_DIRECTION_SHA256,
        "relative_doses": list(RELATIVE_DOSES),
        "calibration_median_norm": median["calibration_median_norm"],
        "relative_dose_derivation": median["relative_dose_derivation"],
        "rounded_percentages_registered": False,
        "n_isotropic_controls": N_ISOTROPIC_CONTROLS,
        "fidelity_thresholds": {
            "realized_over_requested_min": REALIZED_NORM_RATIO_MIN,
            "directional_cosine_min": REALIZED_COSINE_MIN,
        },
        "evaluation_prompts": 48,
        "retain_all_48_evaluation_prompts": True,
        "prior_numerical_state_exposure": partitions["prior_numerical_state_exposure"],
        "prior_routing_outcome_exposure": partitions["prior_routing_outcome_exposure"],
        "reuse_disclosure": partitions["reuse_disclosure"],
        "range_relationship": {
            "natural_cap_l2": range_relationship["natural_cap_l2"],
            "clipping_applied": False,
            "range_constraint_silently_relaxed": False,
            "calibration_states_exceed_natural_cap": range_relationship[
                "calibration_states_exceed_natural_cap"
            ],
            "explicit_external_approval_required": True,
            "range_constraint_revision_approved": False,
        },
        "power": {
            "headline": power["headline"],
            "relative_to_absolute_correspondence": power[
                "relative_to_absolute_correspondence"
            ],
            "reason": power["reason"],
        },
        "numerical_preflight_perturbations": N_PREFLIGHT_PERTURBATIONS,
        "authenticated_preflight_required_before_intervention": True,
        "carried_state_consistency_required": True,
        "paid_execution_authorized": False,
        "relative_evaluation_authorized": False,
        "t013_started": False,
        "sealed_test_accessed": False,
        "proposed_ceiling_usd": cost["proposed_ceiling_usd"],
        "requires_independent_prelaunch_review": True,
        "requires_owner_expenditure_approval": True,
        "requires_range_constraint_approval": True,
        "never_pool_with_original_prospective": True,
        "one_prospective_attempt_only": True,
    }


def write_report(dest: Path, payload: dict[str, Any]) -> None:
    cost = payload["cost"]
    median = payload["median"]
    ranges = payload["range_relationship"]
    partitions = payload["partitions"]
    cal = ranges["calibration_design_basis"]
    diagnostic = ranges["retired_evaluation_states_diagnostic_only"]
    lines = [
        "# IPR-03 relative-dose successor experiment",
        "",
        f"Baseline: `{BASELINE}`.",
        f"Campaign: `{CAMPAIGN_ID}`.",
        "",
        "This package separately preregisters a relative-dose BF16 engineering",
        "experiment. The original prospective result remains FAIL numerical",
        "and is never pooled with this successor.",
        "Paid execution remains disabled. T013 was not started. The sealed",
        "test was not accessed.",
        "",
        "## Relative doses",
        "",
        f"Authenticated calibration median norm: `{CALIBRATION_MEDIAN_NORM}`.",
        "Relative doses retain full numerical precision:",
        f"`{list(RELATIVE_DOSES)}`.",
        "Rounded percentages from the numerical-failure review are not",
        "registered.",
        "Original absolute doses used in the derivation: "
        f"`{list(ORIGINAL_ABSOLUTE_DOSES)}`.",
        f"Median authentication matched: {median['ok']}.",
        "",
        "## Frozen methodology preserved",
        "",
        f"Direction SHA-256: `{FROZEN_DIRECTION_SHA256}`.",
        "BF16 FlashAttention policy retained.",
        f"{N_ISOTROPIC_CONTROLS} isotropic controls, realized-norm matching,",
        "A-D contrasts, statistical gates and both 0.95 fidelity thresholds",
        "are preserved.",
        "",
        "## Evaluation prompts and exposure",
        "",
        "All 48 evaluation prompts are retained.",
        partitions["reuse_disclosure"],
        "Prior numerical-state exposure is distinct from routing-outcome",
        "exposure. Diagnostic relative-dose fidelity on retired evaluation",
        "states is not a successor gate.",
        "",
        "## Natural-range relationship",
        "",
        f"Historical natural-range cap: `{ranges['natural_cap_l2']}`.",
        "The historical rule applied that cap to whole strength levels.",
        "Relative dosing makes the absolute L2 dose prompt-dependent.",
        "No clipping or silent relaxation is applied.",
        (
            "Calibration design-basis maxima: "
            + ", ".join(
                f"rho {row['relative_dose']}: {row['absolute_dose_max']}"
                for row in cal
            )
            + "."
        ),
        (
            "Calibration states above the natural-range cap: "
            + ", ".join(
                f"rho {row['relative_dose']}: {row['n_above_natural_cap']}"
                for row in cal
            )
            + "."
        ),
        (
            "Retired evaluation-state diagnostic maxima: "
            + ", ".join(
                f"rho {row['relative_dose']}: {row['absolute_dose_max']}"
                for row in diagnostic
            )
            + "."
        ),
        "Any revised range constraint requires explicit external approval.",
        "Launch remains blocked until that approval and independent",
        "pre-launch review are recorded.",
        "",
        "## Preflight and carried-state consistency",
        "",
        "Authenticated numerical preflight must complete on all 48 prompts",
        "before intervention execution. Evaluation carried-state hashes must",
        "match the authenticated preflight hashes.",
        "",
        "## Terminal decision rule",
        "",
        "Numerical FAIL terminates the Huginn representation-intervention",
        "pathway. Scientific FAIL adjudicates architecture replacement versus",
        "termination. INCONCLUSIVE is reported without rerunning. PASS is",
        "independently audited against IPR-03 clearance requirements.",
        "One prospective attempt only.",
        "",
        "## Proposed expenditure",
        "",
        f"Projected GPU cost ${cost['projected_usd_total']:.4f}.",
        "Sequential peak outstanding cost: "
        f"${cost['sequential_peak_usd']:.4f}.",
        f"Proposed cumulative campaign ceiling: ${cost['proposed_ceiling_usd']:.2f}.",
        "The original prospective spend of $0.05078277 is historical and is",
        "not pooled into this successor ceiling.",
        "Revised expenditure verification remains required.",
        "",
        "Stop for independent pre-launch review.",
        "",
    ]
    (dest / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    amendment_lines = [
        "# IPR-03 relative-dose methodology amendment",
        "",
        "Status: implemented, pending independent pre-launch review.",
        "",
        "This amendment does not rewrite `RESEARCH_PROTOCOL.md`.",
        "",
        f"- Campaign identity `{CAMPAIGN_ID}`.",
        f"- Derive relative doses from median `{CALIBRATION_MEDIAN_NORM}`.",
        f"- Register full-precision relative doses `{list(RELATIVE_DOSES)}`.",
        "- Do not register rounded percentages.",
        f"- Freeze direction `{FROZEN_DIRECTION_SHA256}`.",
        "- Preserve BF16 FlashAttention, 32 controls, realized-norm matching,",
        "  A-D contrasts, statistical gates and both 0.95 thresholds.",
        "- Retain all 48 evaluation prompts with exposure disclosure.",
        "- Quantify relative doses against the historical natural-range cap.",
        "- Do not clip or silently relax the range constraint.",
        "- Require authenticated preflight and carried-state consistency.",
        "- Preserve historical negative results and never pool experiments.",
        "- Preregister the terminal decision rule and one-attempt stop.",
        "- Preserve the proposed $16 ceiling pending revised verification.",
        "- Paid execution, sealed-test access and T013 remain unauthorized.",
        "",
    ]
    (dest / "METHODOLOGY_AMENDMENT.md").write_text(
        "\n".join(amendment_lines), encoding="utf-8"
    )


def _copy_review_archive(root: Path, dest: Path) -> dict[str, str]:
    copied = {}
    source = root / REVIEW_ARCHIVE
    if not source.is_file():
        raise PreflightError(f"review archive is missing: {REVIEW_ARCHIVE}")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != REVIEW_MARKDOWN_SHA256:
        raise PreflightError("numerical-failure review hash drifted")
    shutil.copy2(source, dest / source.name)
    copied[REVIEW_ARCHIVE] = digest
    evidence = root / REVIEW_EVIDENCE_DIR
    if not evidence.is_dir():
        raise PreflightError("review evidence directory is missing")
    target_dir = dest / "review_evidence"
    target_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(evidence.iterdir()):
        if path.is_file():
            shutil.copy2(path, target_dir / path.name)
            copied[f"{REVIEW_EVIDENCE_DIR}/{path.name}"] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return copied


def methodology_hash(root: Path) -> str:
    files = [
        "src/routerinterp/representations/ipr03_relative/spec.py",
        "src/routerinterp/representations/ipr03_relative/doses.py",
        "src/routerinterp/representations/ipr03_relative/campaign.py",
        "src/routerinterp/representations/ipr03_relative/preflight.py",
        "src/routerinterp/representations/ipr03_relative/worker.py",
        "src/routerinterp/representations/ipr03_relative/aggregate.py",
        "src/routerinterp/representations/ipr03_relative/outcomes.py",
        "src/routerinterp/representations/ipr03_relative/authorization.py",
        "src/routerinterp/representations/ipr03_relative/supervise.py",
        "src/routerinterp/representations/ipr03_r4/engineering_model.py",
        "modal_jobs/ipr03_relative_gpu.py",
    ]
    digest = hashlib.sha256()
    for relative in files:
        digest.update(relative.encode())
        digest.update((root / relative).read_bytes())
    return digest.hexdigest()


def run_relative_prep(root: Path | None = None) -> dict[str, Any]:
    root = Path(root) if root is not None else repo_root()
    if (
        PAID_EXECUTION_AUTHORIZED
        or RELATIVE_EVALUATION_AUTHORIZED
        or RANGE_CONSTRAINT_REVISION_APPROVED
        or INDEPENDENT_PRELAUNCH_REVIEW_CLEARED
        or T013_STARTED
        or SEALED_TEST_ACCESSED
        or relative_paid_permitted()
    ):
        raise PreflightError("relative-dose prep refuses paid or sealed execution")
    dest = root / OUTPUT_DIR
    dest.mkdir(parents=True, exist_ok=True)
    preserved = _preserved_hashes(root)
    frozen = freeze_calibrated_direction(root)
    frozen_public = {key: frozen[key] for key in frozen if key != "direction"}
    partitions = load_frozen_partitions(root)
    median = authenticate_calibration_median(root)
    range_relationship = quantify_natural_range_relationship(
        root, retired_evaluation_norms=_retired_evaluation_norms(root)
    )
    power = assess_relative_evaluation_power(
        n_evaluation_topics=int(partitions["n_evaluation_topics"]),
        expansion_feasible=bool(
            partitions["expansion_to_64_independent_topics_feasible"]
        ),
        n_discovery_unique_topics=int(partitions["n_discovery_unique_topics"]),
        root=root,
    )
    archive = archive_calibration_checkpoints(root)
    cost = relative_cost_estimate()
    if not cost["ceiling_covers_sequential_peak"]:
        raise PreflightError("proposed ceiling does not cover sequential peak")
    criteria = acceptance_criteria()
    amendment = methodology_amendment(
        power=power,
        cost=cost,
        median=median,
        range_relationship=range_relationship,
        partitions=partitions,
    )
    review_hashes = _copy_review_archive(root, dest)
    method_hash = methodology_hash(root)
    authorization = {
        "ok": True,
        "scope": "relative_dose_successor_preparation_only",
        "campaign_id": CAMPAIGN_ID,
        "artifact_namespace": OUTPUT_DIR,
        "methodology_hash": method_hash,
        "paid_execution_authorized": False,
        "relative_evaluation_authorized": False,
        "range_constraint_revision_approved": False,
        "independent_prelaunch_review_cleared": False,
        "t013_authorized": False,
        "sealed_test_authorized": False,
        "proposed_ceiling_usd": cost["proposed_ceiling_usd"],
        "projected_usd": cost["projected_usd_total"],
        "sequential_peak_usd": cost["sequential_peak_usd"],
        "requires_independent_prelaunch_review": True,
        "requires_owner_expenditure_approval": True,
        "requires_range_constraint_approval": True,
        "launch_blocked": True,
    }
    payload = {
        "ok": True,
        "baseline": BASELINE,
        "campaign_id": CAMPAIGN_ID,
        "preserved": preserved,
        "frozen_direction": frozen_public,
        "partitions": partitions,
        "median": median,
        "range_relationship": range_relationship,
        "power": power,
        "archive": {key: archive[key] for key in archive if key != "sha256"},
        "cost": cost,
        "acceptance_criteria": criteria,
        "amendment": amendment,
        "authorization": authorization,
        "review_archive_hashes": review_hashes,
        "methodology_hash": method_hash,
    }
    _dump(dest / "preserved_hashes.json", preserved)
    _dump(dest / "frozen_direction.json", frozen_public)
    _dump(dest / "prompt_partitions.json", partitions)
    _dump(dest / "relative_doses.json", median)
    _dump(dest / "range_relationship.json", range_relationship)
    _dump(dest / "joint_power.json", power)
    _dump(dest / "checkpoint_archive.json", payload["archive"])
    _dump(dest / "expenditure.json", cost)
    _dump(dest / "acceptance_criteria.json", criteria)
    _dump(dest / "methodology_amendment.json", amendment)
    _dump(dest / "proposed_authorization.json", authorization)
    _dump(dest / "methodology_hash.json", {"sha256": method_hash})
    write_report(dest, payload)
    amendment_hashes = {
        name: hashlib.sha256((dest / name).read_bytes()).hexdigest()
        for name in (
            "METHODOLOGY_AMENDMENT.md",
            "methodology_amendment.json",
            "acceptance_criteria.json",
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
