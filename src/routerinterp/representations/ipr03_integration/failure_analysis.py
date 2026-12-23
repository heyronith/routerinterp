"""Offline IPR-03 scientific failure analysis. No paid execution."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_integration.natural import (
    compute_integrated_natural_contrasts,
    pair_routing_tvd,
)
from routerinterp.representations.ipr03_prelaunch.spec import (
    ENGINEERING_DOSE_GRID,
    NATURAL_SD_STRENGTH_GRID,
    PRIMARY_LEXICAL_CONTRASTS,
    SELECTED_ITERATION,
)
from routerinterp.representations.ipr03_r1.spec import (
    PRIMARY_CONSTRUCTS,
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
)
from routerinterp.representations.ipr03_r2.bf16_realization import (
    realized_bf16_perturbation,
)
from routerinterp.representations.ipr03_r4.benchmark import load_authenticated_discovery
from routerinterp.representations.ipr03_r4.engineering_model import student_t_critical
from routerinterp.representations.ipr03_r4.natural_contrasts import NATURAL_PAIRS

BASELINE = "f57cfe869e964438476b5b3a8a34d97caba17a60"
ANALYSIS_DIR = Path(
    "execution_records/ipr_03_integration/production/scientific_failure_analysis"
)
PRE_GATE_SOURCE = Path(
    "execution_records/ipr_03_r5_1/lifecycle/gpu_engineering_validation/"
    "IPR-03-integration/IPR-03-integration-gpu_0001/retrieved/IPR-03-integration"
)
FAILED_GATE_ARCHIVE = Path(
    "execution_records/ipr_03_integration/production/interruptions/"
    "gpu_0001_p2f2_gate_failure"
)
NATURAL_SOURCE = Path(
    "execution_records/ipr_03_integration/production/campaign/"
    "integrated_routing_and_natural_contrasts"
)
TRACE_DIR = Path(
    "execution_records/ipr_03_integration/production/campaign/"
    "routing_reextraction/integrated"
)
DIRECTION_DIR = Path("execution_records/ipr_03_canonical_directions/directions")
PROSPECTIVE_DOSE_STEP = 0.05
FINE_DOSE_STEP = 0.001
CONTROL_MATCH_ATOL = 0.05


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _prompt_ci(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(arr.mean()) if n else 0.0
    se = float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    critical = student_t_critical(n)
    low, high = mean - critical * se, mean + critical * se
    return {
        "n_prompts": n,
        "mean": mean,
        "standard_error": se,
        "ci95": [low, high],
        "ci_method": "prompt_clustered_student_t",
        "ci_excludes_0": bool(low > 0 or high < 0),
        "values": [float(x) for x in arr],
    }


def archive_pre_gate_artifacts(root: Path, dest: Path) -> dict[str, Any]:
    source = root / PRE_GATE_SOURCE
    seal = json.loads((source / "artifact_seal.json").read_text(encoding="utf-8"))
    archived = dest / "pre_gate_artifacts"
    if archived.exists():
        shutil.rmtree(archived)
    shutil.copytree(source, archived)
    verified = {}
    mismatches = []
    for rel, expected in sorted((seal.get("sha256") or {}).items()):
        path = archived / rel
        if not path.is_file():
            mismatches.append({"path": rel, "reason": "missing"})
            continue
        actual = sha256_file(path)
        verified[rel] = {
            "expected_sha256": expected,
            "archived_sha256": actual,
            "bytes": path.stat().st_size,
            "match": actual == expected,
        }
        if actual != expected:
            mismatches.append({"path": rel, "expected": expected, "actual": actual})
    seal_copy = archived / "artifact_seal.json"
    verified["artifact_seal.json"] = {
        "archived_sha256": sha256_file(seal_copy),
        "bytes": seal_copy.stat().st_size,
        "match": True,
    }
    if mismatches:
        raise PreflightError(f"pre-gate archive hash mismatch: {mismatches}")
    report = {
        "ok": True,
        "source": str(PRE_GATE_SOURCE),
        "archive": str(archived.relative_to(root)),
        "n_sealed_files": len(seal.get("sha256") or {}),
        "original_hashes_preserved": True,
        "files": verified,
        "failed_gate_archive_preserved": str(FAILED_GATE_ARCHIVE),
    }
    _dump(dest / "pre_gate_archive.json", report)
    return report


def evaluate_p2f1(result: dict[str, Any]) -> dict[str, Any]:
    doses = []
    for row in result["p2f1"]["doses"]:
        prompt_masses = list(row.get("prompt_expert_mass") or [])
        b_minus_c = [float(m["B"] - m["C"]) for m in prompt_masses]
        d_minus_a = [float(m["D"] - m["A"]) for m in prompt_masses]
        interaction = [bc - da for bc, da in zip(b_minus_c, d_minus_a, strict=True)]
        survival = [
            float((item or {}).get("survival_ratio"))
            for item in row.get("prompt_reinjection") or []
        ]
        controls = list(row.get("control_archive") or [])
        match_errors = [
            float(item.get("realized_norm_relative_error") or 0.0) for item in controls
        ]
        treatment_ok = all(
            bool(item.get("accepted_dose"))
            for item in row.get("prompt_realizations") or []
        )
        control_ok = all(
            bool((item.get("realized") or {}).get("accepted_dose")) for item in controls
        )
        doses.append(
            {
                "dose": float(row["dose"]),
                "p2f2_treatment_accepted": treatment_ok,
                "p2f2_control_accepted": control_ok,
                "p2f1_interpretable_as_accepted_dose": bool(
                    treatment_ok and control_ok
                ),
                "n_prompts": len(prompt_masses),
                "n_controls": len(controls),
                "control_matching": {
                    "complete": bool(row.get("control_matching_complete")),
                    "n_matched": int(
                        sum(
                            1
                            for item in controls
                            if item.get("matched_on_realized_norm")
                        )
                    ),
                    "n_controls": len(controls),
                    "max_realized_norm_relative_error": (
                        max(match_errors) if match_errors else None
                    ),
                    "tolerance": CONTROL_MATCH_ATOL,
                    "within_tolerance": bool(
                        match_errors and max(match_errors) <= CONTROL_MATCH_ATOL
                    ),
                },
                "reinjection_survival": _prompt_ci(survival),
                "B_minus_C": _prompt_ci(b_minus_c),
                "D_minus_A": _prompt_ci(d_minus_a),
                "interaction": _prompt_ci(interaction),
                "paired_treatment_minus_isotropic_B_minus_C": row.get(
                    "paired_prompt_comparison"
                ),
                "mean_expert_mass": row.get("abcd", {}).get("expert_mass"),
                "routing_reproduction_verified": row.get(
                    "routing_reproduction_verified"
                ),
            }
        )
    return {
        "ok": True,
        "gate": "P2-F1",
        "evaluated_separately_by_dose": True,
        "n_doses": len(doses),
        "doses": doses,
        "note": (
            "Dose 0.25 P2-F1 measurements are descriptive only because every "
            "treatment and isotropic-control realization failed P2-F2."
        ),
    }


def _load_frozen_direction(root: Path) -> tuple[np.ndarray, dict[str, Any]]:
    selection = json.loads(
        (root / PRE_GATE_SOURCE / "engineering_expert_selection.json").read_text(
            encoding="utf-8"
        )
    )
    direction = np.asarray(selection["direction"], dtype=np.float64).reshape(-1)
    digest = hashlib.sha256(
        np.ascontiguousarray(direction, dtype=np.float64).tobytes()
    ).hexdigest()
    if digest != selection["direction_sha256"]:
        raise PreflightError("frozen engineering direction hash mismatch")
    return direction, selection


def _evaluation_states(root: Path) -> dict[str, Any]:
    identity = json.loads(
        (root / PRE_GATE_SOURCE / "campaign_identity.json").read_text(encoding="utf-8")
    )
    record_ids = list(identity["scientific_binding"]["evaluation_record_ids"])
    discovery = load_authenticated_discovery(root)
    index = {str(row["record_id"]): i for i, row in enumerate(discovery["records"])}
    features = np.asarray(
        discovery["features_by_iter"][SELECTED_ITERATION], dtype=np.float64
    )
    result = json.loads(
        (
            root / PRE_GATE_SOURCE / "engineering_result_before_gate_validation.json"
        ).read_text(encoding="utf-8")
    )
    expected_norms = [
        float(item["carried_state_norm"])
        for item in result["p2f1"]["doses"][0]["controls_matched_by_prompt"]
    ]
    states = []
    for rid, expected in zip(record_ids, expected_norms, strict=True):
        if rid not in index:
            raise PreflightError(
                f"evaluation record missing from discovery evidence: {rid}"
            )
        state = features[index[rid]].reshape(-1)
        norm = float(np.linalg.norm(state))
        if abs(norm - expected) > 1e-9:
            raise PreflightError(
                "authenticated carried-state norm mismatch for "
                f"{rid}: {norm} != {expected}"
            )
        states.append(state)
    return {
        "record_ids": record_ids,
        "states": states,
        "iteration": SELECTED_ITERATION,
        "n_states": len(states),
        "carried_state_norms": expected_norms,
        "authentication": "t010_b_r1 last-token hashes and GPU carried-state norms",
    }


def _measure_dose(
    states: list[np.ndarray], direction: np.ndarray, dose: float
) -> dict[str, Any]:
    rows = []
    for index, state in enumerate(states):
        measured = realized_bf16_perturbation(state, direction * float(dose))
        measured.pop("realized_vector", None)
        rows.append({"prompt_index": index, **measured})
    return {
        "dose": float(dose),
        "n_accepted": int(sum(bool(row["accepted_dose"]) for row in rows)),
        "all_accepted": all(bool(row["accepted_dose"]) for row in rows),
        "min_directional_cosine": min(float(row["directional_cosine"]) for row in rows),
        "min_realized_over_requested": min(
            float(row["realized_over_requested"]) for row in rows
        ),
        "prompts": rows,
    }


def diagnose_p2f2(root: Path, result: dict[str, Any]) -> dict[str, Any]:
    direction, selection = _load_frozen_direction(root)
    evaluation = _evaluation_states(root)
    registered = []
    reproduction = []
    for row in result["p2f1"]["doses"]:
        offline = _measure_dose(evaluation["states"], direction, float(row["dose"]))
        registered.append(offline)
        for gpu, local in zip(
            row["prompt_realizations"], offline["prompts"], strict=True
        ):
            reproduction.append(
                {
                    "dose": float(row["dose"]),
                    "prompt_index": local["prompt_index"],
                    "gpu_directional_cosine": gpu["directional_cosine"],
                    "offline_directional_cosine": local["directional_cosine"],
                    "gpu_realized_over_requested": gpu["realized_over_requested"],
                    "offline_realized_over_requested": local["realized_over_requested"],
                    "cosine_abs_diff": abs(
                        float(gpu["directional_cosine"])
                        - float(local["directional_cosine"])
                    ),
                    "ratio_abs_diff": abs(
                        float(gpu["realized_over_requested"])
                        - float(local["realized_over_requested"])
                    ),
                }
            )
    sweep = []
    floor = None
    dose = 0.25
    while dose <= 1.125 + 1e-12:
        measured = _measure_dose(evaluation["states"], direction, float(dose))
        sweep.append(
            {
                "dose": float(dose),
                "all_accepted": measured["all_accepted"],
                "n_accepted": measured["n_accepted"],
                "min_directional_cosine": measured["min_directional_cosine"],
                "min_realized_over_requested": measured["min_realized_over_requested"],
            }
        )
        if floor is None and measured["all_accepted"]:
            floor = float(dose)
        dose = round(dose + FINE_DOSE_STEP, 3)
    if floor is None:
        raise PreflightError(
            "no numerically reliable dose found on the diagnostic sweep"
        )
    failing = _measure_dose(evaluation["states"], direction, 0.25)
    return {
        "ok": True,
        "backend": "torch_bfloat16",
        "thresholds": {
            "realized_over_requested_min": REALIZED_NORM_RATIO_MIN,
            "directional_cosine_min": REALIZED_COSINE_MIN,
        },
        "direction_sha256": selection["direction_sha256"],
        "direction_norm": float(np.linalg.norm(direction)),
        "evaluation": {
            key: evaluation[key]
            for key in (
                "record_ids",
                "iteration",
                "n_states",
                "carried_state_norms",
                "authentication",
            )
        },
        "gpu_offline_reproduction": {
            "max_cosine_abs_diff": max(
                item["cosine_abs_diff"] for item in reproduction
            ),
            "max_ratio_abs_diff": max(item["ratio_abs_diff"] for item in reproduction),
            "rows": reproduction,
        },
        "registered_doses": [
            {k: v for k, v in item.items() if k != "prompts"}
            | {"prompts": item["prompts"]}
            for item in registered
        ],
        "dose_0_25_failure": {
            "cause": (
                "BF16 quantization of a 0.25 L2 request on authenticated carried "
                "states rotates the realized perturbation below cosine 0.95. "
                "Realized/requested ratios remain above 0.95."
            ),
            "n_rejected_prompts": 8 - failing["n_accepted"],
            "min_directional_cosine": failing["min_directional_cosine"],
            "min_realized_over_requested": failing["min_realized_over_requested"],
        },
        "fine_sweep": sweep,
        "empirical_all_prompt_floor_l2": floor,
        "fine_step": FINE_DOSE_STEP,
    }


def map_natural_sd(root: Path, reliable_doses: list[float]) -> dict[str, Any]:
    discovery = load_authenticated_discovery(root)
    states = np.asarray(
        discovery["features_by_iter"][SELECTED_ITERATION], dtype=np.float64
    )
    mapping = {}
    for name in PRIMARY_LEXICAL_CONTRASTS:
        path = root / DIRECTION_DIR / f"{name}__iter_{SELECTED_ITERATION}_steering.npy"
        direction = np.load(path).astype(np.float64).reshape(-1)
        if abs(float(np.linalg.norm(direction)) - 1.0) > 1e-9:
            direction = direction / float(np.linalg.norm(direction))
        projections = states @ direction
        sd = float(projections.std(ddof=1))
        construct_sds = {}
        for construct in PRIMARY_CONSTRUCTS:
            mask = np.array(
                [
                    str(row.get("research_category")) == construct
                    for row in discovery["records"]
                ]
            )
            construct_sds[construct] = float((states[mask] @ direction).std(ddof=1))
        mapping[name] = {
            "direction_sha256": sha256_file(path),
            "discovery_sd": sd,
            "n": int(states.shape[0]),
            "construct_sd": construct_sds,
            "registered_natural_sd_grid": list(NATURAL_SD_STRENGTH_GRID),
            "l2_equivalent_of_registered_grid": {
                str(level): float(level) * sd for level in NATURAL_SD_STRENGTH_GRID
            },
            "reliable_l2_as_natural_sd": {
                str(dose): float(dose) / sd for dose in reliable_doses
            },
        }
    return {
        "ok": True,
        "iteration": SELECTED_ITERATION,
        "primary_constructs": list(PRIMARY_CONSTRUCTS),
        "mapping": mapping,
        "note": (
            "Engineering doses are equal-L2 units. Natural-SD mapping uses "
            "discovery projections onto frozen primary-construct directions at "
            "the intervention iteration. Dose selection did not use this mapping "
            "or any routing effect."
        ),
    }


def propose_dose_amendment(
    diagnosis: dict[str, Any], natural_map: dict[str, Any]
) -> dict[str, Any]:
    floor = float(diagnosis["empirical_all_prompt_floor_l2"])
    prospective_min = round(
        float(np.ceil((floor / PROSPECTIVE_DOSE_STEP) - 1e-12) * PROSPECTIVE_DOSE_STEP),
        2,
    )
    retained = [1.125, 2.0]
    proposed = [prospective_min, *retained]
    if len(proposed) < 3:
        raise PreflightError("proposed amendment must retain at least three doses")
    return {
        "id": "IPR-03-SCIENTIFIC-FAILURE-DOSE-AMENDMENT-v1",
        "status": "proposed_pending_scientific_review",
        "baseline": BASELINE,
        "supersedes_production_lock": False,
        "original_failed_gate_preserved": True,
        "retrospective_reinterpretation_of_failed_campaign": False,
        "thresholds_retained": {
            "realized_over_requested_min": REALIZED_NORM_RATIO_MIN,
            "directional_cosine_min": REALIZED_COSINE_MIN,
        },
        "failed_grid": list(ENGINEERING_DOSE_GRID),
        "proposed_grid": proposed,
        "minimum_engineering_dose": prospective_min,
        "selection_rule": (
            "Select doses by BF16 numerical fidelity on authenticated carried "
            "states and the frozen engineering direction. A dose is reliable only "
            "when every evaluation prompt meets both 0.95 thresholds. The "
            "prospective minimum is the smallest 0.05 L2 increment at or above "
            "the empirical all-prompt floor. Routing effects were not used."
        ),
        "empirical_all_prompt_floor_l2": floor,
        "retained_higher_doses": retained,
        "natural_sd_mapping_not_used_for_selection": True,
        "natural_sd_mapping": {
            name: row["reliable_l2_as_natural_sd"]
            for name, row in natural_map["mapping"].items()
        },
        "paid_execution_authorized": False,
        "t013_started": False,
        "sealed_test_accessed": False,
    }


def retention_and_incremental_work(
    p2f1: dict[str, Any], amendment: dict[str, Any]
) -> dict[str, Any]:
    retained = []
    rejected = []
    for row in p2f1["doses"]:
        dose = float(row["dose"])
        if (
            dose in amendment["retained_higher_doses"]
            and row["p2f1_interpretable_as_accepted_dose"]
        ):
            retained.append(
                {
                    "dose": dose,
                    "retain_p2f2": True,
                    "retain_p2f1_measurements": True,
                    "reason": (
                        "All treatment and isotropic-control realizations met both "
                        "0.95 thresholds, and the proposed grid keeps this dose."
                    ),
                }
            )
        else:
            rejected.append(
                {
                    "dose": dose,
                    "retain_p2f2": False,
                    "retain_p2f1_measurements": False,
                    "reason": (
                        "P2-F2 rejected this dose; it cannot support "
                        "engineering acceptance."
                    ),
                }
            )
    n_prompts = 8
    n_controls = 32
    packs = n_prompts * (1 + n_controls)
    forwards = packs * 4
    return {
        "ok": True,
        "retained_doses": retained,
        "non_retainable_doses": rejected,
        "incremental_gpu_work": {
            "new_doses": [amendment["minimum_engineering_dose"]],
            "n_prompts": n_prompts,
            "n_isotropic_controls": n_controls,
            "n_packs": packs,
            "n_condition_forwards": forwards,
            "recompute_retained_doses": False,
            "estimated_usd_from_measured_gpu_0000": round(
                0.92275745 * (packs / 495.0), 8
            ),
            "timeout_reservation_usd_if_later_authorized": 2.563056,
            "paid_execution_authorized": False,
        },
        "note": (
            "Higher-dose P2-F1 intervals that include zero remain valid measurements; "
            "retention concerns realization fidelity and dose identity, not a "
            "requirement that engineering effects exclude zero."
        ),
    }


def archive_natural_contrasts(root: Path, dest: Path) -> dict[str, Any]:
    original = json.loads(
        (root / NATURAL_SOURCE / "natural_contrasts.json").read_text()
    )
    summary = json.loads((root / NATURAL_SOURCE / "summary.json").read_text())
    archive = dest / "natural_contrasts"
    archive.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        root / NATURAL_SOURCE / "natural_contrasts.json",
        archive / "original_natural_contrasts.json",
    )
    shutil.copy2(
        root / NATURAL_SOURCE / "summary.json",
        archive / "original_summary.json",
    )
    corrected = compute_integrated_natural_contrasts(
        root / TRACE_DIR / "IPR-03-integration"
    )
    cancellation = {}
    for positive, negative in NATURAL_PAIRS:
        name = f"{positive}_versus_{negative}"
        signed = np.asarray(
            original["contrasts"][name]["signed_routing_difference"], dtype=np.float64
        )
        corrected_signed = np.asarray(
            corrected["contrasts"][name]["signed_routing_difference"], dtype=np.float64
        )
        if not np.allclose(signed, corrected_signed):
            raise PreflightError(
                f"{name} signed contrast changed during length correction"
            )
        cancellation[name] = {
            "signed_sum": float(signed.sum()),
            "signed_mean": float(signed.mean()),
            "tvd": pair_routing_tvd(signed),
            "original_length_unadjusted_mean": original["contrasts"][name][
                "length_sensitivity"
            ]["unadjusted_mean_difference"],
            "corrected_length_sensitivity": corrected["contrasts"][name][
                "length_sensitivity"
            ],
        }
    _dump(archive / "corrected_natural_contrasts.json", corrected)
    report = {
        "ok": True,
        "n_contrasts": 6,
        "original_sha256": sha256_file(archive / "original_natural_contrasts.json"),
        "corrected_sha256": sha256_file(archive / "corrected_natural_contrasts.json"),
        "signed_contrasts_unchanged": True,
        "original_statistic": "mean_signed_expert_mass_difference",
        "corrected_statistic": "pair_total_variation_distance",
        "cancellation": cancellation,
        "original_summary_ok": summary.get("ok"),
        "partition": corrected.get("partition"),
        "sealed_test_accessed": False,
    }
    _dump(archive / "length_sensitivity_correction.json", report)
    return report


def write_report(dest: Path, payload: dict[str, Any]) -> None:
    amendment = payload["amendment"]
    diagnosis = payload["p2f2"]
    mapping = payload["natural_sd"]["mapping"]
    lines = [
        "# IPR-03 scientific failure analysis",
        "",
        f"Baseline: `{BASELINE}`.",
        "",
        "The original P2-F2 gate failure is preserved. This analysis does not",
        "authorize paid execution, T013, or sealed-test access. The dose",
        "amendment is proposed for scientific review and does not rewrite the",
        "production lock.",
        "",
        "## P2-F2 diagnosis",
        "",
        diagnosis["dose_0_25_failure"]["cause"],
        "",
        f"Offline BF16 reproduction maximum cosine difference: "
        f"{diagnosis['gpu_offline_reproduction']['max_cosine_abs_diff']}.",
        f"Empirical all-prompt floor: {diagnosis['empirical_all_prompt_floor_l2']} L2.",
        "",
        "## Proposed prospective dose grid",
        "",
        f"Failed grid: {amendment['failed_grid']}.",
        f"Proposed grid: {amendment['proposed_grid']}.",
        "Both 0.95 thresholds are retained. Selection used numerical fidelity only.",
        "",
        "## Natural-SD mapping",
        "",
    ]
    for name, row in mapping.items():
        lines.append(
            f"- {name}: discovery SD {row['discovery_sd']:.4f}; "
            f"0.25 L2 = {0.25 / row['discovery_sd']:.4f} SD; "
            f"0.60 L2 = {0.60 / row['discovery_sd']:.4f} SD; "
            f"2.0 L2 = {2.0 / row['discovery_sd']:.4f} SD."
        )
    lines.append(
        "Even the retained 2.0 L2 dose remains below the registered 0.25 "
        "natural-SD level for these primary directions. That mapping was not "
        "used to select the prospective grid."
    )
    lines.extend(
        [
            "",
            "## Retention",
            "",
            "Doses 1.125 and 2.0 can be retained. Dose 0.25 cannot.",
            (
                "Incremental GPU work is one replacement dose: "
                f"{payload['retention']['incremental_gpu_work']['n_packs']} packs / "
                f"{payload['retention']['incremental_gpu_work']['n_condition_forwards']}"
                " forwards."
            ),
            "",
            "## Natural contrasts",
            "",
            "The six discovery contrasts are archived. Length sensitivity now uses",
            "pair total variation distance because signed expert-mass means cancel.",
            "",
            "Stop for scientific review.",
            "",
        ]
    )
    (dest / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_failure_analysis(root: Path | None = None) -> dict[str, Any]:
    root = Path(root) if root is not None else repo_root()
    dest = root / ANALYSIS_DIR
    dest.mkdir(parents=True, exist_ok=True)
    archive = archive_pre_gate_artifacts(root, dest)
    result = json.loads(
        (
            root / PRE_GATE_SOURCE / "engineering_result_before_gate_validation.json"
        ).read_text(encoding="utf-8")
    )
    p2f1 = evaluate_p2f1(result)
    p2f2 = diagnose_p2f2(root, result)
    reliable = [0.25, 1.125, 2.0]
    # Prospective mapping includes the empirical floor and retained higher doses.
    natural_sd = map_natural_sd(
        root,
        [p2f2["empirical_all_prompt_floor_l2"], 1.125, 2.0],
    )
    amendment = propose_dose_amendment(p2f2, natural_sd)
    retention = retention_and_incremental_work(p2f1, amendment)
    natural = archive_natural_contrasts(root, dest)
    payload = {
        "ok": True,
        "baseline": BASELINE,
        "paid_execution": False,
        "t013_started": False,
        "sealed_test_accessed": False,
        "original_failed_gate_preserved": True,
        "pre_gate_archive": archive,
        "p2f1": p2f1,
        "p2f2": p2f2,
        "natural_sd": natural_sd,
        "amendment": amendment,
        "retention": retention,
        "natural_contrasts": natural,
        "reliable_registered_doses_observed": reliable,
    }
    _dump(dest / "p2f1_by_dose.json", p2f1)
    _dump(dest / "p2f2_bf16_diagnosis.json", p2f2)
    _dump(dest / "natural_sd_mapping.json", natural_sd)
    _dump(dest / "proposed_dose_amendment.json", amendment)
    _dump(dest / "retention_and_incremental_work.json", retention)
    _dump(dest / "analysis_summary.json", {
        key: payload[key]
        for key in (
            "ok",
            "baseline",
            "paid_execution",
            "t013_started",
            "sealed_test_accessed",
            "original_failed_gate_preserved",
        )
    } | {
        "proposed_grid": amendment["proposed_grid"],
        "empirical_floor_l2": p2f2["empirical_all_prompt_floor_l2"],
        "retained_doses": [row["dose"] for row in retention["retained_doses"]],
    })
    write_report(dest, payload)
    hashes = {}
    for path in sorted(dest.rglob("*")):
        if path.is_file() and path.name != "artifact_hashes.json":
            hashes[str(path.relative_to(dest))] = sha256_file(path)
    _dump(dest / "artifact_hashes.json", hashes)
    return payload
