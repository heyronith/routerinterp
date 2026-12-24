"""Offline preparation of the IPR-03 calibration campaign."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_calibration.authorization import (
    calibration_paid_permitted,
)
from routerinterp.representations.ipr03_calibration.comparison import (
    compare_numerical_policies,
)
from routerinterp.representations.ipr03_calibration.costs import (
    calibration_cost_estimate,
)
from routerinterp.representations.ipr03_calibration.doses import (
    select_prospective_doses,
)
from routerinterp.representations.ipr03_calibration.jacobian import (
    construct_policy_direction,
    isolate_gradient_verification,
    verify_policy_gradient,
)
from routerinterp.representations.ipr03_calibration.numerical import (
    apply_execution_settings,
    apply_policy_dtype,
    freeze_model_parameters,
    snapshot_authenticated_weights,
    verify_attention_backend_compatibility,
)
from routerinterp.representations.ipr03_calibration.partitions import (
    reserve_topic_aware_partitions,
)
from routerinterp.representations.ipr03_calibration.power import (
    assess_joint_three_dose_power,
)
from routerinterp.representations.ipr03_calibration.spec import (
    BASELINE,
    CORRECTED_NATURAL_CONTRASTS_SHA256,
    ENGINEERING_DOSE_GRID,
    NUMERICAL_POLICIES,
    ORIGINAL_ENGINEERING_RESULT_SHA256,
    OUTPUT_DIR,
    PAID_EXECUTION_AUTHORIZED,
    PROSPECTIVE_EVALUATION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
    T013_STARTED,
)
from routerinterp.representations.ipr03_r4.benchmark import load_authenticated_discovery
from routerinterp.representations.ipr03_remediation.inference import sha256_file
from routerinterp.representations.ipr03_remediation.spec import (
    ORIGINAL_ENGINEERING_RESULT,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn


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


def _fixture_validation() -> dict[str, Any]:
    settings = apply_execution_settings()
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    freeze = freeze_model_parameters(model)
    snapshot = snapshot_authenticated_weights(model)
    attention = {}
    for policy in NUMERICAL_POLICIES:
        apply_policy_dtype(model, policy)
        attention[policy] = verify_attention_backend_compatibility(
            model, policy=policy
        )
    rng = np.random.Generator(np.random.PCG64(20261223))
    tokens = [rng.integers(0, cfg.vocab_size, size=12).tolist() for _ in range(2)]
    constructed = {
        policy: construct_policy_direction(
            model, tokens, policy=policy, target_expert=0
        )
        for policy in NUMERICAL_POLICIES
    }
    verification = [
        verify_policy_gradient(
            model, tokens[0], policy=policy, target_expert=0
        )
        for policy in NUMERICAL_POLICIES
    ]
    gradient_gate = isolate_gradient_verification(verification)
    comparison = compare_numerical_policies(
        model,
        tokens,
        constructed["bf16_incumbent"]["direction"],
        dose=0.60,
        directions={
            policy: row["direction"] for policy, row in constructed.items()
        },
        policies=NUMERICAL_POLICIES,
    )
    return {
        "ok": True,
        "scope": "cpu_fixture_validation_of_implementation",
        "pretrained_execution_performed": False,
        "settings": settings,
        "freeze": freeze,
        "authenticated_snapshot": snapshot,
        "attention_backend_compatibility": attention,
        "verification": verification,
        "gradient_gate": gradient_gate,
        "comparison": {
            "baseline_equivalence": comparison["baseline_equivalence"],
            "peak_memory": comparison["peak_memory"],
        },
        "constructed_policies": sorted(constructed),
        "all_policy_gradients_agreed": all(row["agreed"] for row in verification),
    }


def write_report(dest: Path, payload: dict[str, Any]) -> None:
    cost = payload["cost"]
    power = payload["power"]
    partitions = payload["partitions"]
    lines = [
        "# IPR-03 calibration-campaign production path",
        "",
        f"Baseline: `{BASELINE}`.",
        "",
        "Paid execution remains disabled. The 48-prompt prospective evaluation",
        "is locked. T013 was not started. Original negative results and",
        "scientific thresholds are preserved.",
        "",
        "## Scope",
        "",
        "This package prepares pretrained routing-Jacobian construction,",
        "numerical-policy comparison and magnitude calibration under each",
        "eligible numerical policy. It does not authorize or execute the",
        "prospective positive-control evaluation. Offline dose rows are a",
        "fidelity diagnostic on the frozen expert-targeted direction.",
        "Jacobian-direction doses remain pending authorized pretrained",
        "construction.",
        "",
        "## Partitions",
        "",
        "Topic independence uses canonical research topic groups "
        f"({partitions['canonical_topic_group']}).",
        f"Construction prompts: {partitions['n_construction']} "
        f"({partitions['n_construction_topics']} canonical topic groups).",
        f"Calibration prompts: {partitions['n_calibration']} "
        f"({partitions['n_calibration_topics']} canonical topic groups).",
        f"Locked evaluation prompts: {partitions['n_prospective_evaluation']} "
        f"({partitions['n_evaluation_topics']} canonical topic groups).",
        "",
        "## Joint three-dose power",
        "",
        "Topic-clustered per-dose power: "
        f"{power['topic_clustered_power']['approx_power']:.3f}.",
        "Joint power if doses are independent: "
        f"{power['joint_three_dose_independent']:.3f}.",
        "Joint power if doses are perfectly correlated: "
        f"{power['joint_three_dose_perfectly_correlated']:.3f}.",
        "",
        "## Numerical policies",
        "",
        "Four configurations are compared: BF16 with FlashAttention;",
        "BF16 with the FP32-compatible eager backend; selective FP32 with",
        "that backend; and full FP32 with that backend. Policy-specific",
        "compatibility, OOM and gradient failures are isolated.",
        "",
        "## Proposed calibration expenditure",
        "",
        f"Projected GPU cost ${cost['projected_usd_total']:.4f}; "
        f"timeout reservation ${cost['timeout_reservation_usd_total']:.4f} "
        f"({cost['timeout_reservation_source']}); "
        f"proposed ceiling ${cost['proposed_ceiling_usd']:.2f}.",
        "",
        "Stop for scientific review and owner authorization.",
        "",
    ]
    (dest / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_calibration_prep(root: Path | None = None) -> dict[str, Any]:
    root = Path(root) if root is not None else repo_root()
    if (
        PAID_EXECUTION_AUTHORIZED
        or PROSPECTIVE_EVALUATION_AUTHORIZED
        or T013_STARTED
        or SEALED_TEST_ACCESSED
        or calibration_paid_permitted()
    ):
        raise PreflightError("calibration prep refuses paid or sealed execution")
    dest = root / OUTPUT_DIR
    dest.mkdir(parents=True, exist_ok=True)
    preserved = _preserved_hashes(root)
    partitions = reserve_topic_aware_partitions(root)
    power = assess_joint_three_dose_power(
        n_prompts=int(partitions["n_prospective_evaluation"]),
        n_topics=int(partitions["n_evaluation_topics"]),
    )
    discovery = load_authenticated_discovery(root)
    by_id = {
        str(record["record_id"]): i
        for i, record in enumerate(discovery["records"])
    }
    features = np.asarray(discovery["features_by_iter"][0], dtype=np.float64)
    cal_states = [
        features[by_id[rid]].reshape(-1)
        for rid in partitions["calibration_record_ids"]
    ]
    # Dose selection on the frozen expert-targeted direction is a fidelity
    # diagnostic only. Jacobian-direction doses remain pending construction.
    from routerinterp.representations.ipr03_remediation.spec import SELECTION_EVIDENCE

    selection = json.loads((root / SELECTION_EVIDENCE).read_text(encoding="utf-8"))
    expert = np.asarray(selection["direction"], dtype=np.float64).reshape(-1)
    expert = expert / float(np.linalg.norm(expert))
    expert_sd = float((features @ expert).std(ddof=1))
    dose_diagnostic = select_prospective_doses(
        cal_states,
        expert,
        policy="bf16_incumbent",
        discovery_sd=expert_sd,
    )
    fixture = _fixture_validation()
    cost = calibration_cost_estimate()
    if not cost["ceiling_covers_timeout_reservation"]:
        raise PreflightError("proposed ceiling does not cover timeout reservation")
    authorization = {
        "ok": True,
        "scope": "initial_calibration_campaign_only",
        "paid_execution_authorized": False,
        "prospective_evaluation_authorized": False,
        "t013_authorized": False,
        "proposed_ceiling_usd": cost["proposed_ceiling_usd"],
        "projected_usd": cost["projected_usd_total"],
        "timeout_reservation_usd": cost["timeout_reservation_usd_total"],
        "requires_independent_scientific_review": True,
        "requires_owner_expenditure_approval": True,
    }
    payload = {
        "ok": True,
        "baseline": BASELINE,
        "preserved": preserved,
        "partitions": partitions,
        "power": power,
        "dose_diagnostic": dose_diagnostic,
        "fixture": fixture,
        "cost": cost,
        "authorization": authorization,
    }
    _dump(dest / "preserved_hashes.json", preserved)
    _dump(dest / "prompt_partitions.json", partitions)
    _dump(dest / "joint_power.json", power)
    _dump(dest / "dose_diagnostic.json", dose_diagnostic)
    _dump(dest / "fixture_validation.json", fixture)
    _dump(dest / "expenditure.json", cost)
    _dump(dest / "proposed_authorization.json", authorization)
    write_report(dest, payload)
    hashes = {
        str(path.relative_to(dest)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(dest.rglob("*"))
        if path.is_file() and path.name != "artifact_hashes.json"
    }
    _dump(dest / "artifact_hashes.json", hashes)
    return payload
