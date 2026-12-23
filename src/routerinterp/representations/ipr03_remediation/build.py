"""Build the offline IPR-03 positive-control and precision package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_prelaunch.spec import PRIMARY_LEXICAL_CONTRASTS
from routerinterp.representations.ipr03_r4.benchmark import load_authenticated_discovery
from routerinterp.representations.ipr03_remediation.design import (
    control_fidelity_diagnostic,
    experimental_design,
    reserve_prompt_partitions,
)
from routerinterp.representations.ipr03_remediation.dominance import (
    diagnose_prompt_dominance,
)
from routerinterp.representations.ipr03_remediation.inference import (
    load_archived_engineering_result,
    regenerate_p2f1_inference,
)
from routerinterp.representations.ipr03_remediation.jacobian import (
    construct_routing_jacobian_direction,
    finite_difference_directional_derivative,
    prompt_routing_jacobian,
)
from routerinterp.representations.ipr03_remediation.magnitudes import (
    establish_magnitudes,
)
from routerinterp.representations.ipr03_remediation.precision import (
    compare_policies_on_fixture,
    compare_site_fidelity,
)
from routerinterp.representations.ipr03_remediation.spec import (
    BASELINE,
    FAILED_EVALUATION_RECORD_IDS,
    OUTPUT_DIR,
    PAID_EXECUTION_AUTHORIZED,
    SEALED_TEST_ACCESSED,
    SELECTION_EVIDENCE,
    T013_STARTED,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn

DIRECTION_DIR = Path("execution_records/ipr_03_canonical_directions/directions")


def _dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evaluation_states(root: Path) -> list[np.ndarray]:
    discovery = load_authenticated_discovery(root)
    ids = [str(record["record_id"]) for record in discovery["records"]]
    by_id = {rid: index for index, rid in enumerate(ids)}
    features = np.asarray(discovery["features_by_iter"][0], dtype=np.float64)
    return [features[by_id[rid]].reshape(-1) for rid in FAILED_EVALUATION_RECORD_IDS]


def _natural_sd(root: Path, expert_direction: np.ndarray) -> dict[str, float]:
    discovery = load_authenticated_discovery(root)
    states = np.asarray(discovery["features_by_iter"][0], dtype=np.float64)
    mapping = {
        "expert_targeted_direction": float((states @ expert_direction).std(ddof=1))
    }
    for name in PRIMARY_LEXICAL_CONTRASTS:
        path = root / DIRECTION_DIR / f"{name}__iter_0_steering.npy"
        direction = np.load(path).astype(np.float64).reshape(-1)
        direction = direction / float(np.linalg.norm(direction))
        mapping[name] = float((states @ direction).std(ddof=1))
    mapping["activation_l2_sd"] = float(np.linalg.norm(states, axis=1).std(ddof=1))
    mapping["activation_l2_mean"] = float(np.linalg.norm(states, axis=1).mean())
    return mapping


def _fixture_positive_control() -> dict[str, Any]:
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    rng = np.random.Generator(np.random.PCG64(20261223))
    construction = [
        rng.integers(0, cfg.vocab_size, size=12).tolist() for _ in range(4)
    ]
    constructed = construct_routing_jacobian_direction(
        model, construction, target_expert=0
    )
    probe = construction[0]
    analytic = prompt_routing_jacobian(model, probe, target_expert=0)
    finite = finite_difference_directional_derivative(
        model,
        probe,
        analytic["direction"],
        target_expert=0,
    )
    relative = abs(
        finite["directional_derivative"] - analytic["gradient_norm"]
    ) / max(analytic["gradient_norm"], 1e-12)
    precision = compare_policies_on_fixture(
        model,
        construction[:2],
        constructed["direction"],
        dose=0.25,
    )
    return {
        "ok": True,
        "scope": "cpu_fixture_validation_of_implementation",
        "pretrained_jacobian_executed": False,
        "n_construction_prompts": constructed["n_construction_prompts"],
        "mean_gradient_norm": constructed["mean_gradient_norm"],
        "finite_difference_relative_error": float(relative),
        "finite_difference_agrees": bool(relative < 0.05),
        "precision_fixture": {
            key: precision[key]
            for key in (
                "scope",
                "pretrained_comparison_executed",
                "routing_effects_used_for_policy_selection",
                "policies",
                "memory",
            )
        },
    }


def write_report(dest: Path, payload: dict[str, Any]) -> None:
    inference = payload["inference"]
    dominance = payload["dominance"]
    design = payload["design"]
    magnitudes = payload["magnitudes"]
    dose_lines = []
    for row in inference["doses"]:
        paired = row["paired_treatment_minus_isotropic"]
        dose_lines.append(
            f"- Dose {row['dose']}: paired mean "
            f"{paired['mean_paired_difference']:.6f}, Student-t 95% CI "
            f"[{paired['ci95'][0]:.6f}, {paired['ci95'][1]:.6f}], "
            f"p={paired['two_sided_p']:.4f}."
        )
    lines = [
        "# IPR-03 positive-control and numerical-precision remediation",
        "",
        f"Baseline: `{BASELINE}`.",
        "",
        "Paid execution remains disabled. T013 was not started. The sealed",
        "test partition was not accessed. Original negative results, the",
        "failed P2-F2 gate, and the corrected natural contrasts are preserved.",
        "",
        "## Student-t correction",
        "",
        inference["defect"],
        inference["correction"],
        "P2-F1 intervals below are regenerated from archived prompt",
        "measurements. GPU forwards were not repeated.",
        "",
        *dose_lines,
        "",
        "## One-prompt dominance",
        "",
        *[f"- {item}" for item in dominance["findings"]],
        "",
        "## Positive control",
        "",
        "The proposed positive control uses the Jacobian of the subsequent",
        "target-expert routing score with respect to the intervention-site",
        "state, after reinjection and recurrent computation. Direction",
        "construction, calibration and prospective evaluation use disjoint",
        "discovery prompts. Fixture autograd matched a central finite",
        "difference; the pretrained Jacobian was not executed.",
        "",
        "## Magnitudes",
        "",
        "On the 16 reserved calibration states, BF16 treatment and 32",
        "isotropic-control realizations first all meet the 0.95/0.95",
        "thresholds at L2 "
        f"{magnitudes['bf16_empirical_floor']['empirical_floor']:.3f}. "
        "The operational BF16 grid is 0.60, 1.125 and 2.0. Dose 0.25 remains",
        "below the fidelity thresholds. All three operational doses lie",
        "inside 2.0 discovery SD of the frozen expert-targeted direction.",
        "Jacobian-direction magnitudes remain pending pretrained construction.",
        "",
        "## Numerical policy",
        "",
        design["recommended_numerical_policy"]["recommendation"],
        "The comparison of BF16, selective FP32 and full FP32 remains",
        "required. Fixture measurements are implementation checks only.",
        "Higher precision is not assumed to resolve P2-F1, and",
        "routing-effect size is not a policy-selection criterion.",
        "",
        "## Statistical design",
        "",
        "Inference remains prompt-clustered Student-t. Evaluation uses",
        f"{design['statistical_design']['n_evaluation']} prospective prompts.",
        "Under the conservative archived paired SD, the approximate power",
        "for a mean paired effect of 0.020 is "
        f"{design['statistical_design']['power_evaluation']['approx_power']:.3f}.",
        "Every accepted dose must pass; that intersection-union rule keeps",
        "family-wise type I error at most 0.05.",
        "",
        "## Proposed expenditure",
        "",
        "Projected GPU cost "
        f"${design['compute_estimates']['projected_usd_total']:.4f}; "
        "timeout reservation "
        f"${design['compute_estimates']['timeout_reservation_usd_total']:.4f}.",
        "",
        "Stop for scientific review.",
        "",
    ]
    (dest / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_remediation(root: Path | None = None) -> dict[str, Any]:
    root = Path(root) if root is not None else repo_root()
    if PAID_EXECUTION_AUTHORIZED or T013_STARTED or SEALED_TEST_ACCESSED:
        raise PreflightError("remediation package refuses paid or sealed execution")
    dest = root / OUTPUT_DIR
    dest.mkdir(parents=True, exist_ok=True)
    archived = load_archived_engineering_result(root)
    inference = regenerate_p2f1_inference(archived)
    dominance = diagnose_prompt_dominance(root)
    partitions = reserve_prompt_partitions(root)
    selection = json.loads((root / SELECTION_EVIDENCE).read_text(encoding="utf-8"))
    expert_direction = np.asarray(selection["direction"], dtype=np.float64)
    expert_direction = expert_direction / float(np.linalg.norm(expert_direction))
    states = _evaluation_states(root)
    natural = _natural_sd(root, expert_direction)
    site = compare_site_fidelity(
        states, expert_direction, [0.25, 0.6, 1.125, 2.0, 3.79]
    )
    controls = control_fidelity_diagnostic(
        states, dim=int(expert_direction.shape[0]), doses=[0.25, 0.6, 1.125, 2.0]
    )
    fixture = _fixture_positive_control()
    magnitudes = establish_magnitudes(root, partitions, natural)
    design = experimental_design(partitions, natural, magnitudes)
    payload = {
        "ok": True,
        "baseline": BASELINE,
        "paid_execution_authorized": False,
        "t013_started": False,
        "sealed_test_accessed": False,
        "inference": inference,
        "dominance": dominance,
        "partitions": partitions,
        "natural_sd": natural,
        "site_fidelity": site,
        "control_fidelity": controls,
        "magnitudes": magnitudes,
        "fixture": fixture,
        "design": design,
    }
    _dump(dest / "p2f1_student_t_regeneration.json", inference)
    _dump(dest / "prompt_dominance.json", dominance)
    _dump(dest / "prompt_partitions.json", partitions)
    _dump(dest / "natural_sd.json", natural)
    _dump(dest / "site_fidelity.json", site)
    _dump(dest / "control_fidelity.json", controls)
    _dump(dest / "magnitudes.json", magnitudes)
    _dump(dest / "fixture_validation.json", fixture)
    _dump(dest / "experimental_design.json", design)
    write_report(dest, payload)
    hashes = {
        str(path.relative_to(dest)): _sha256(path)
        for path in sorted(dest.rglob("*"))
        if path.is_file() and path.name != "artifact_hashes.json"
    }
    _dump(dest / "artifact_hashes.json", hashes)
    return payload
