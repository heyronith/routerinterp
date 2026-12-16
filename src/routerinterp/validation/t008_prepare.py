"""Write T008-A prepare artifacts (local; $0; no paid launch)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget_types import repo_root
from routerinterp.fidelity.monitored_launch import monitored_launch_protocol
from routerinterp.fidelity.numerical_policy import locked_policy_dict
from routerinterp.validation.t008_campaign import campaign_suite_plan
from routerinterp.validation.t008_estimate import (
    PINNED_IMAGE_ID,
    TASK_ID,
    campaign_cost_plan,
    cpu_preflight_cost_plan,
    gpu_t008_cost_plan,
)
from routerinterp.validation.t008_preflight import (
    build_cpu_preflight_report,
    finalize_preflight_report,
)
from routerinterp.validation.t008_preregistration import (
    engineering_intervention_window_doc,
    statistical_preregistration,
    suite_sample_sizes,
)

EVIDENCE_DIR = Path("execution_records/t008_a_r2")
HISTORICAL_T008_A_DIR = Path("execution_records/t008_a")
HISTORICAL_T008_A_R1_DIR = Path("execution_records/t008_a_r1")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def construct_execution_plan() -> dict[str, Any]:
    """Complete execution plan for research-lead approval (no launch)."""
    from routerinterp.validation.t008_estimate import workload_runtime_seconds
    from routerinterp.validation.t008_prompts import build_prompt_catalog

    campaign = campaign_cost_plan()
    local_pre = finalize_preflight_report(build_cpu_preflight_report())
    prereg = statistical_preregistration()
    catalog = build_prompt_catalog()
    return {
        "task_id": TASK_ID,
        "prepare_task_id": "T008-A-R2",
        "status": "prepared_awaiting_research_lead_approval",
        "paid_launch_authorized": False,
        "historical_t008_a_preserved": str(HISTORICAL_T008_A_DIR),
        "historical_t008_a_r1_preserved": str(HISTORICAL_T008_A_R1_DIR),
        "prompt_catalog_sha256": catalog["catalog_sha256"],
        "n_prompts": catalog["n_prompts"],
        "prompts_per_bin": catalog["prompts_per_bin"],
        "suite_sample_sizes": suite_sample_sizes(),
        "workload": workload_runtime_seconds(),
        "genuinely_detached_modal": True,
        "independent_watchdog": True,
        "termination_verification_on_exceptions": True,
        "catalog_sha256_verified_before_scoring": True,
        "routing_stability_repeats": 5,
        "observed_repeat_floor": True,
        "identity_exact_zero_gate_preserved": True,
        "stop_on_mandatory_gate_failure": True,
        "durable_per_prompt_checkpoints": True,
        "cpu_app_name": "routerinterp-cpu-t008-preflight",
        "gpu_app_name": "routerinterp-pytorch-l40s-t008",
        "existing_image_id": PINNED_IMAGE_ID,
        "campaign": campaign,
        "cpu_preflight_plan": cpu_preflight_cost_plan(),
        "gpu_plan": gpu_t008_cost_plan(),
        "local_cpu_preflight": {
            "ok": local_pre.get("ok"),
            "report_sha256": local_pre.get("report_sha256"),
        },
        "statistical_preregistration": prereg,
        "campaign_suite": campaign_suite_plan(),
        "engineering_intervention_window": engineering_intervention_window_doc(),
        "monitor_protocol": monitored_launch_protocol(),
        "numerical_policy": locked_policy_dict(),
        "execution_procedure": {
            "1_cpu_remote_preflight": (
                "Activate CPU approval; run detached Modal CPU preflight; "
                "require ok before GPU"
            ),
            "2_assert_checkpoint": "Host assert_checkpoint_acquired before GPU",
            "3_detached_l40s": (
                "Activate GPU approval; start monitor + aggregate watchdog; "
                "hydrate volume; remote job with durable volume checkpoints"
            ),
            "4_termination_verify": (
                "Stop Modal app and verify terminal state before accepting result"
            ),
            "5_no_retries": "no_automatic_retries",
        },
        "requires_cpu_preflight_before_gpu": True,
        "intervention_batching_enabled": False,
        "no_sealed_dataset": True,
        "no_affect_direction_estimation": True,
        "no_H1_H3_tests": True,
        "no_T009": True,
        "retired_2x_reinstated": False,
        "universal_6pct_floor_imposed": False,
        "ok": (
            bool(campaign.get("ok"))
            and bool(local_pre.get("ok"))
            and bool(prereg.get("ok"))
        ),
    }


def write_prepare_artifacts(out_dir: Path | None = None) -> dict[str, Any]:
    from routerinterp.validation.t008_campaign import (
        assert_campaign_matches_preregistration,
    )
    from routerinterp.validation.t008_estimate import workload_runtime_seconds
    from routerinterp.validation.t008_prompts import (
        archive_prompt_catalog,
        build_prompt_catalog,
        verify_catalog_against_committed,
    )

    out = out_dir or (repo_root() / EVIDENCE_DIR)
    out.mkdir(parents=True, exist_ok=True)
    plan = construct_execution_plan()
    campaign = campaign_cost_plan()
    preflight = finalize_preflight_report(build_cpu_preflight_report())
    prereg = statistical_preregistration()
    catalog = build_prompt_catalog()
    catalog_check = verify_catalog_against_committed(catalog)
    archived = archive_prompt_catalog(out, catalog=catalog)
    match = assert_campaign_matches_preregistration(catalog, prereg)
    _write_json(out / "execution_plan.json", plan)
    _write_json(out / "campaign_cost_plan.json", campaign)
    _write_json(out / "workload_runtime.json", workload_runtime_seconds())
    _write_json(out / "local_cpu_preflight.json", preflight)
    _write_json(out / "statistical_preregistration.json", prereg)
    _write_json(out / "campaign_suite_plan.json", campaign_suite_plan())
    _write_json(
        out / "engineering_intervention_window.json",
        engineering_intervention_window_doc(),
    )
    _write_json(out / "locked_numerical_policy.json", locked_policy_dict())
    _write_json(out / "monitor_protocol.json", monitored_launch_protocol())
    _write_json(out / "campaign_matches_preregistration.json", match)
    _write_json(out / "catalog_sha256_verification.json", catalog_check)
    _write_json(out / "suite_sample_sizes.json", suite_sample_sizes())
    summary = {
        "task_id": "T008-A-R2",
        "status": "prepare_complete",
        "paid_launch_authorized": False,
        "ok": (
            bool(plan.get("ok"))
            and bool(match.get("ok"))
            and bool(archived.get("ok"))
            and bool(catalog_check.get("ok"))
        ),
        "campaign_ceiling_usd": campaign["campaign_ceiling_usd"],
        "campaign_within_ceiling": bool(campaign.get("within_campaign_ceiling")),
        "requires_expenditure_approval": True,
        "prereg_id": prereg["prereg_id"],
        "prompt_catalog_sha256": catalog["catalog_sha256"],
        "n_prompts": catalog["n_prompts"],
        "prompts_per_bin": catalog["prompts_per_bin"],
        "positive_control_id": engineering_intervention_window_doc()["control_id"],
        "target_expert_id": 0,
        "logit_bias": 5.0,
        "historical_t008_a_preserved": True,
        "historical_t008_a_r1_preserved": True,
        "intervention_batching_enabled": False,
        "genuinely_detached_modal": True,
        "independent_watchdog": True,
        "termination_verification_on_exceptions": True,
        "catalog_sha256_verified_before_scoring": True,
        "routing_stability_repeats": 5,
        "observed_repeat_floor": True,
        "identity_exact_zero_gate_preserved": True,
        "stop_on_mandatory_gate_failure": True,
        "no_sealed_dataset": True,
        "no_H1_H3_tests": True,
        "no_T009": True,
        "artifacts": sorted(p.name for p in out.glob("*.json")),
    }
    _write_json(out / "SUMMARY.json", summary)
    return summary
