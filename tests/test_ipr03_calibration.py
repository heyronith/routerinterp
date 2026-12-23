"""IPR-03 calibration-campaign production-path tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from modal_jobs.ipr03_calibration_gpu import launch_detached_gpu_calibration

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_calibration.authorization import (
    calibration_paid_permitted,
    refuse_prospective_evaluation,
    refuse_t013,
    require_calibration_authorized,
)
from routerinterp.representations.ipr03_calibration.comparison import (
    evaluate_baseline_equivalence,
)
from routerinterp.representations.ipr03_calibration.costs import (
    calibration_cost_estimate,
)
from routerinterp.representations.ipr03_calibration.doses import (
    select_prospective_doses,
)
from routerinterp.representations.ipr03_calibration.jacobian import (
    construct_policy_direction,
    verify_policy_gradient,
)
from routerinterp.representations.ipr03_calibration.lifecycle import (
    launch_calibration_campaign,
)
from routerinterp.representations.ipr03_calibration.numerical import (
    apply_execution_settings,
    freeze_model_parameters,
)
from routerinterp.representations.ipr03_calibration.partitions import (
    reserve_topic_aware_partitions,
)
from routerinterp.representations.ipr03_calibration.power import (
    assess_joint_three_dose_power,
)
from routerinterp.representations.ipr03_calibration.spec import (
    ENGINEERING_DOSE_GRID,
    OUTPUT_DIR,
    PAID_EXECUTION_AUTHORIZED,
    PROSPECTIVE_EVALUATION_AUTHORIZED,
)
from routerinterp.representations.ipr03_calibration.worker import (
    load_calibration_model,
    run_calibration_worker,
)
from routerinterp.representations.ipr03_prelaunch.spec import (
    ENGINEERING_DOSE_GRID as PRODUCTION_GRID,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn

ROOT = repo_root()


class _MockBackend:
    contacted_modal = False

    def __init__(self, *, billing: dict | None = None) -> None:
        self.billing = billing if billing is not None else {"measured_usd": 0.12}

    def spawn(self, payload):
        del payload
        return {"app_id": "ap-calibration", "function_call_id": "fc-calibration"}

    def poll_call(self, function_call_id: str):
        del function_call_id
        return {"ok": True, "stages_completed": ["jacobian_construction"]}

    def stop_app(self, app_id: str):
        return {"ok": True, "verified": True, "app_id": app_id}

    def capture_billing(self, app_id: str):
        del app_id
        return dict(self.billing)


def test_paid_execution_and_evaluation_remain_locked() -> None:
    assert PAID_EXECUTION_AUTHORIZED is False
    assert PROSPECTIVE_EVALUATION_AUTHORIZED is False
    assert calibration_paid_permitted() is False
    with pytest.raises(PreflightError, match="paid execution is not authorized"):
        require_calibration_authorized()
    with pytest.raises(PreflightError, match="prospective evaluation remains locked"):
        refuse_prospective_evaluation()
    with pytest.raises(PreflightError, match="T013 remains unauthorized"):
        refuse_t013()
    assert ENGINEERING_DOSE_GRID == PRODUCTION_GRID == (0.25, 1.125, 2.0)


def test_topic_aware_partitions_are_disjoint() -> None:
    partitions = reserve_topic_aware_partitions(ROOT)
    construction = set(partitions["construction_record_ids"])
    calibration = set(partitions["calibration_record_ids"])
    evaluation = set(partitions["prospective_evaluation_record_ids"])
    assert construction.isdisjoint(calibration)
    assert construction.isdisjoint(evaluation)
    assert calibration.isdisjoint(evaluation)
    assert partitions["n_evaluation_topics"] == 48
    assert partitions["n_calibration_topics"] >= 12
    assert partitions["n_construction_topics"] >= 24
    assert partitions["prospective_evaluation_locked"] is True


def test_frozen_parameters_and_tf32_settings() -> None:
    settings = apply_execution_settings()
    assert settings["requested"]["tf32_matmul_allowed"] is False
    assert settings["requested"]["float32_matmul_precision"] == "highest"
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    frozen = freeze_model_parameters(model)
    assert frozen["any_parameter_requires_grad"] is False
    tokens = [3, 1, 4, 1, 5, 9, 2, 6]
    constructed = construct_policy_direction(
        model, [tokens], policy="full_fp32", target_expert=0
    )
    assert constructed["parameters_frozen"] is True
    verified = verify_policy_gradient(
        model, tokens, policy="full_fp32", target_expert=0
    )
    assert verified["parameters_frozen"] is True
    assert verified["relative_error"] < 0.05


def test_baseline_equivalence_thresholds_are_explicit() -> None:
    summary = {
        "bf16_incumbent": {
            "mean_baseline_state_cosine_vs_bf16": 1.0,
            "top2_identity_match_rate_vs_bf16": 1.0,
            "mean_baseline_routing_tvd_vs_bf16": 0.0,
            "mean_selection_margin": 0.2,
        },
        "selective_fp32_intervention_pathway": {
            "mean_baseline_state_cosine_vs_bf16": 0.995,
            "top2_identity_match_rate_vs_bf16": 1.0,
            "mean_baseline_routing_tvd_vs_bf16": 0.01,
            "mean_selection_margin": 0.2,
        },
        "full_fp32": {
            "mean_baseline_state_cosine_vs_bf16": 0.5,
            "top2_identity_match_rate_vs_bf16": 0.5,
            "mean_baseline_routing_tvd_vs_bf16": 0.2,
            "mean_selection_margin": 0.2,
        },
    }
    result = evaluate_baseline_equivalence(summary)
    assert result["policies"]["bf16_incumbent"]["eligible_on_baseline_equivalence"]
    assert result["policies"]["full_fp32"]["eligible_on_baseline_equivalence"] is False
    assert result["routing_effects_used"] is False
    assert result["thresholds"]["baseline_state_cosine_min"] == 0.99


def test_dose_selection_uses_fidelity_and_natural_range() -> None:
    rng = np.random.Generator(np.random.PCG64(0))
    states = [rng.normal(size=32) * 10.0 for _ in range(4)]
    direction = rng.normal(size=32)
    selected = select_prospective_doses(
        states,
        direction,
        policy="fp32",
        discovery_sd=10.0,
        n_controls=4,
    )
    assert selected["routing_effects_used"] is False
    assert 0.25 in selected["eligible_doses"]
    bf16 = select_prospective_doses(
        states,
        direction,
        policy="bf16_incumbent",
        discovery_sd=10.0,
        n_controls=4,
    )
    assert bf16["production_engineering_dose_grid_unchanged"] is True
    assert bf16["routing_effects_used"] is False


def test_joint_power_accounts_for_topics() -> None:
    clustered = assess_joint_three_dose_power(n_prompts=48, n_topics=6)
    unique = assess_joint_three_dose_power(n_prompts=48, n_topics=48)
    assert clustered["conservative_effective_n"] == 6
    assert unique["topic_clustered_power"]["approx_power"] > clustered[
        "topic_clustered_power"
    ]["approx_power"]
    assert unique["joint_three_dose_independent"] < unique[
        "topic_clustered_power"
    ]["approx_power"]


def test_production_loader_refuses_payload_fixture_privileges() -> None:
    with pytest.raises(PreflightError, match="fixture privileges"):
        load_calibration_model({"allow_test_fixture_loader": True})
    with pytest.raises(PreflightError, match="model_path"):
        load_calibration_model({})
    with pytest.raises(PreflightError, match="paid execution is not authorized"):
        launch_detached_gpu_calibration({"model_path": "/unused"})


def test_pretrained_loader_uses_authenticated_path_c(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)

    class _Adapter:
        def __init__(self) -> None:
            self.model = model
            self.load_meta = {"checkpoint": "authenticated"}

    called: dict[str, str] = {}

    def _load(path: str) -> _Adapter:
        called["path"] = path
        return _Adapter()

    monkeypatch.setattr(
        "routerinterp.representations.ipr03_calibration.worker."
        "load_verified_path_c_engineering_model",
        _load,
    )
    loaded, meta = load_calibration_model({"model_path": "/authenticated-checkpoint"})
    assert called["path"] == "/authenticated-checkpoint"
    assert loaded is model
    assert meta["authenticated_checkpoint"] is True
    assert meta["pretrained"] is True
    assert all(not param.requires_grad for param in loaded.parameters())


def test_fixture_worker_and_locked_evaluation(tmp_path: Path) -> None:
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    result = run_calibration_worker(
        {"output_dir": str(tmp_path / "worker"), "root": str(ROOT)},
        fixture_model=model,
        require_paid_authorization=False,
    )
    assert result["pretrained"] is False
    assert result["prospective_evaluation_executed"] is False
    assert result["parameters_frozen"] is True
    resumed = run_calibration_worker(
        {
            "output_dir": str(tmp_path / "worker"),
            "root": str(ROOT),
            "resume_authorized": True,
        },
        fixture_model=model,
        require_paid_authorization=False,
    )
    assert resumed["jacobian"]["n_resumed_prompts"] == 2
    assert (tmp_path / "worker" / "monitor.json").is_file()
    assert (tmp_path / "worker" / "checkpoints" / "checkpoint_manifest.json").is_file()
    with pytest.raises(PreflightError, match="prospective evaluation remains locked"):
        run_calibration_worker(
            {
                "output_dir": str(tmp_path / "locked"),
                "root": str(ROOT),
                "stage": "prospective_positive_control",
            },
            fixture_model=model,
            require_paid_authorization=False,
        )


def test_lifecycle_reconciles_billing_and_refuses_missing(tmp_path: Path) -> None:
    launched = launch_calibration_campaign(
        payload={"stage": "jacobian_construction"},
        backend=_MockBackend(),
        output_dir=tmp_path / "ok",
        require_paid_authorization=False,
    )
    assert launched["measured_usd"] == 0.12
    assert launched["prospective_evaluation_locked"] is True
    resumed = launch_calibration_campaign(
        payload={"stage": "jacobian_construction", "resume_authorized": True},
        backend=_MockBackend(),
        output_dir=tmp_path / "ok",
        require_paid_authorization=False,
    )
    assert resumed["resumed"] is True
    assert resumed["measured_usd"] == 0.12
    with pytest.raises(PreflightError, match="billing is missing"):
        launch_calibration_campaign(
            payload={"stage": "jacobian_construction"},
            backend=_MockBackend(billing={"measured_usd": None}),
            output_dir=tmp_path / "missing",
            require_paid_authorization=False,
        )


def test_prep_artifacts_and_ceiling() -> None:
    cost = calibration_cost_estimate()
    assert cost["prospective_evaluation_included"] is False
    assert cost["ceiling_covers_timeout_reservation"] is True
    dest = ROOT / OUTPUT_DIR
    authorization = json.loads((dest / "proposed_authorization.json").read_text())
    preserved = json.loads((dest / "preserved_hashes.json").read_text())
    assert authorization["paid_execution_authorized"] is False
    assert authorization["proposed_ceiling_usd"] == 2.0
    assert preserved["original_negative_results_preserved"] is True
    assert preserved["production_engineering_dose_grid"] == [0.25, 1.125, 2.0]
