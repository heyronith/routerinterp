"""IPR-03 calibration-campaign production-path tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from modal_jobs.ipr03_calibration_gpu import GPU_SPEC, launch_detached_gpu_calibration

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
    require_gradient_verification,
    verify_policy_gradient,
)
from routerinterp.representations.ipr03_calibration.lifecycle import (
    launch_calibration_campaign,
)
from routerinterp.representations.ipr03_calibration.numerical import (
    apply_execution_settings,
    apply_policy_dtype,
    freeze_model_parameters,
    snapshot_authenticated_weights,
    verify_attention_backend_compatibility,
    verify_native_checkpoint_precision,
)
from routerinterp.representations.ipr03_calibration.partitions import (
    canonical_topic_group,
    reserve_topic_aware_partitions,
)
from routerinterp.representations.ipr03_calibration.power import (
    assess_joint_three_dose_power,
)
from routerinterp.representations.ipr03_calibration.spec import (
    ENGINEERING_DOSE_GRID,
    GPU_SCALEDOWN_WINDOW_SECONDS,
    GPU_STARTUP_OVERHEAD_SECONDS,
    GPU_TIMEOUT_SECONDS,
    NUMERICAL_POLICIES,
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
    """Mock only the external Modal transport."""

    contacted_modal = False

    def __init__(
        self,
        *,
        billing: dict | None = None,
        volume_src: Path | None = None,
        poll_hook=None,
        poll_error: Exception | None = None,
        stop_verified: bool = True,
        commit_ok: bool = True,
        spawn_error: Exception | None = None,
    ) -> None:
        self.billing = billing if billing is not None else {"measured_usd": 0.12}
        self.volume_src = volume_src
        self.poll_hook = poll_hook
        self.poll_error = poll_error
        self.stop_verified = stop_verified
        self.commit_ok = commit_ok
        self.spawn_error = spawn_error
        self.spawned = False
        self.polled = False
        self.stopped = False
        self.retrieved = False
        self.committed = False

    def spawn(self, payload):
        del payload
        if self.spawn_error is not None:
            raise self.spawn_error
        self.spawned = True
        return {"app_id": "ap-calibration", "function_call_id": "fc-calibration"}

    def poll_call(self, function_call_id: str, *, timeout_seconds=None):
        del function_call_id, timeout_seconds
        self.polled = True
        if self.poll_hook is not None:
            self.poll_hook()
        if self.poll_error is not None:
            raise self.poll_error
        return {"ok": True, "stages_completed": ["jacobian_construction"]}

    def volume_get(self, remote: str, dest: Path) -> dict:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        src = self.volume_src
        if src is None:
            (dest / "result.json").write_text(
                json.dumps(
                    {
                        "ok": True,
                        "prospective_evaluation_executed": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (dest / "evidence_hashes.json").write_text("{}\n", encoding="utf-8")
            (dest / "monitor.json").write_text(
                '{"status": "complete"}\n', encoding="utf-8"
            )
            ckpt = dest / "checkpoints"
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "checkpoint_manifest.json").write_text(
                '{"chunks": []}\n', encoding="utf-8"
            )
            evidence = dest / "policy_evidence" / "bf16_incumbent"
            evidence.mkdir(parents=True, exist_ok=True)
            (evidence / "direction.json").write_text("{}\n", encoding="utf-8")
        else:
            for path in Path(src).rglob("*"):
                if path.is_file():
                    target = dest / path.relative_to(src)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(path.read_bytes())
        self.retrieved = True
        return {"returncode": 0, "remote": remote, "dest": str(dest)}

    def volume_commit(self):
        self.committed = True
        return {"ok": self.commit_ok, "committed": self.commit_ok}

    def stop_app(self, app_id: str):
        self.stopped = True
        return {
            "ok": self.stop_verified,
            "verified": self.stop_verified,
            "verified_termination": self.stop_verified,
            "app_id": app_id,
        }

    def capture_billing(self, app_id: str):
        return {**self.billing, "app_id": app_id}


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
    assert partitions["topic_independence_unit"] == "canonical_research_topic_group"
    assert partitions["canonical_topic_group"] == "sha256(topic_or_scenario_family)"


def test_canonical_topic_groups_ignore_record_id_text() -> None:
    record = {
        "record_id": "ep-discovery-anxiety-11ddec92-014925bd0109",
        "topic": "A person finds out they were adopted through a DNA test",
    }
    group = canonical_topic_group(record)
    assert (
        canonical_topic_group(
            {
                "record_id": record["record_id"],
                "topic_or_scenario_family": record["topic"],
            }
        )
        == group
    )
    with pytest.raises(PreflightError, match="does not match"):
        canonical_topic_group(
            {
                "record_id": record["record_id"],
                "topic": "a person finds out they were adopted through a dna test",
            }
        )


def test_frozen_parameters_and_tf32_settings() -> None:
    settings = apply_execution_settings()
    assert settings["requested"]["tf32_matmul_allowed"] is False
    assert settings["requested"]["float32_matmul_precision"] == "highest"
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    freeze_model_parameters(model)
    snapshot_authenticated_weights(model)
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
    require_gradient_verification([verified])


def test_fp32_policy_restores_authenticated_checkpoint_precision() -> None:
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    original = {
        name: tensor.detach().cpu().clone()
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers())
        if tensor.is_floating_point() and not tensor.is_complex()
    }
    snapshot_authenticated_weights(model)
    apply_policy_dtype(model, "bf16_incumbent")
    rounded = False
    for name, tensor in model.named_parameters():
        if name in original and tensor.is_floating_point() and not tensor.is_complex():
            if not torch.equal(tensor.detach().cpu().float(), original[name]):
                rounded = True
                break
    assert rounded is True
    meta = apply_policy_dtype(model, "full_fp32")
    assert meta["upcast_from_runtime_bf16_weights"] is False
    assert meta["fp32_source"] == "authenticated_checkpoint_snapshot"
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if name in original:
            torch.testing.assert_close(
                tensor.detach().cpu().float(), original[name], rtol=0, atol=0
            )


def test_gradient_verification_gate_is_enforced() -> None:
    with pytest.raises(PreflightError, match="gradient verification gate failed"):
        require_gradient_verification(
            [{"policy": "full_fp32", "agreed": False}]
        )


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
        "bf16_fp32_compatible_attention": {
            "mean_baseline_state_cosine_vs_bf16": 0.999,
            "top2_identity_match_rate_vs_bf16": 1.0,
            "mean_baseline_routing_tvd_vs_bf16": 0.0,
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
    assert result["policies"]["bf16_fp32_compatible_attention"][
        "eligible_on_baseline_equivalence"
    ]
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
    assert bf16["treatment_and_controls_checked_against_registered_thresholds"] is True
    assert bf16["thresholds"]["realized_over_requested_min"] == 0.95
    assert bf16["thresholds"]["directional_cosine_min"] == 0.95
    eager_bf16 = select_prospective_doses(
        states,
        direction,
        policy="bf16_fp32_compatible_attention",
        discovery_sd=10.0,
        n_controls=4,
    )
    assert eager_bf16["policy"] == "bf16_fp32_compatible_attention"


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


def test_discovery_inputs_are_packaged_for_remote_execution() -> None:
    from modal_jobs.ipr03_calibration_gpu import packaged_discovery_inputs

    packaged = packaged_discovery_inputs()
    remotes = {item[1] for item in packaged}
    assert "/root/execution_records/t010_b_r1/artifacts/extraction/primary" in remotes
    assert (
        "/root/execution_records/ipr_03_r4_2/inputs/discovery_texts.json" in remotes
    )
    assert (
        "/root/execution_records/ipr_03_r4_2/inputs/committed_evidence_manifest.json"
        in remotes
    )
    for relative, _remote, kind in packaged:
        path = ROOT / relative
        assert path.is_dir() if kind == "directory" else path.is_file()


def test_production_loader_refuses_payload_fixture_privileges() -> None:
    with pytest.raises(PreflightError, match="fixture privileges"):
        load_calibration_model({"allow_test_fixture_loader": True})
    with pytest.raises(PreflightError, match="model_path"):
        load_calibration_model({})
    with pytest.raises(PreflightError, match="paid execution is not authorized"):
        launch_detached_gpu_calibration({"model_path": "/unused"})


def test_native_checkpoint_precision_is_verified_before_conversion(
    tmp_path: Path,
) -> None:
    from safetensors.torch import save_file

    artifact = tmp_path / "native"
    artifact.mkdir()
    save_file(
        {"weight": torch.ones(2, 2, dtype=torch.bfloat16)},
        artifact / "model.safetensors",
    )
    verified = verify_native_checkpoint_precision(artifact)
    assert verified["verified_before_bf16_conversion"] is True
    assert verified["conversion_applied"] is False
    assert verified["native_floating_dtypes"] == ["BF16"]
    save_file(
        {"weight": torch.ones(2, 2, dtype=torch.float32)},
        artifact / "model.safetensors",
    )
    with pytest.raises(PreflightError, match="before any BF16 conversion"):
        verify_native_checkpoint_precision(artifact)


def test_fp32_attention_backend_compatibility() -> None:
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    eager = verify_attention_backend_compatibility(model, policy="full_fp32")
    assert eager["compatible"] is True
    for module in model.modules():
        if hasattr(module, "attention_backend"):
            module.attention_backend = "sdpa_flash"
    with pytest.raises(PreflightError, match="FLASH_ATTENTION"):
        verify_attention_backend_compatibility(model, policy="full_fp32")
    bf16 = verify_attention_backend_compatibility(model, policy="bf16_incumbent")
    assert bf16["compatible"] is True
    apply_policy_dtype(model, "full_fp32")
    restored = verify_attention_backend_compatibility(model, policy="full_fp32")
    assert restored["compatible"] is True
    apply_policy_dtype(model, "bf16_incumbent")
    incumbent = apply_policy_dtype(model, "bf16_incumbent")
    assert incumbent["attention"]["requested_backend"] == "sdpa_flash"


def test_pretrained_loader_uses_authenticated_path_c(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from safetensors.torch import save_file

    artifact = tmp_path / "authenticated-checkpoint"
    artifact.mkdir()
    save_file(
        {"weight": torch.ones(2, 2, dtype=torch.bfloat16)},
        artifact / "model.safetensors",
    )
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.bfloat16)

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
    loaded, meta = load_calibration_model({"model_path": str(artifact)})
    assert called["path"] == str(artifact)
    assert loaded is model
    assert meta["authenticated_checkpoint"] is True
    assert meta["pretrained"] is True
    native = meta["native_checkpoint_precision"]
    assert native["verified_before_bf16_conversion"] is True
    assert meta["authenticated_snapshot"]["source"] == "authenticated_checkpoint_load"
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
    assert result["hardcoded_bf16_direction"] is False
    assert set(result["jacobian"]) == set(NUMERICAL_POLICIES)
    assert result["gradient_gate"]["all_agreed"] is True
    for policy in NUMERICAL_POLICIES:
        evidence = tmp_path / "worker" / "policy_evidence" / policy
        assert (evidence / "direction.json").is_file()
        assert (evidence / "gradient_verification.json").is_file()
        assert (evidence / "runtime_and_memory.json").is_file()
        dtype_meta = result["jacobian"][policy]["dtype"]
        assert dtype_meta["upcast_from_runtime_bf16_weights"] is False
    for policy in result["eligible_policies"]:
        assert (
            tmp_path / "worker" / "policy_evidence" / policy / "fidelity.json"
        ).is_file()
        assert policy in result["dose_selection"]
    resumed = run_calibration_worker(
        {
            "output_dir": str(tmp_path / "worker"),
            "root": str(ROOT),
            "resume_authorized": True,
        },
        fixture_model=model,
        require_paid_authorization=False,
    )
    assert resumed["jacobian"]["bf16_incumbent"]["n_resumed_prompts"] == 2
    assert resumed["checkpoint_recovery"]["ok"] is True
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


def test_checkpoint_recovery_rejects_hash_mismatch(tmp_path: Path) -> None:
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    output = tmp_path / "worker"
    run_calibration_worker(
        {"output_dir": str(output), "root": str(ROOT)},
        fixture_model=model,
        require_paid_authorization=False,
    )
    chunk = next((output / "checkpoints").glob("chunk_jacobian_bf16_incumbent_*.json"))
    payload = json.loads(chunk.read_text(encoding="utf-8"))
    payload["sha256"] = "0" * 64
    chunk.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(PreflightError, match="checkpoint hash mismatch"):
        run_calibration_worker(
            {
                "output_dir": str(output),
                "root": str(ROOT),
                "resume_authorized": True,
            },
            fixture_model=model,
            require_paid_authorization=False,
        )


def test_lifecycle_reconciles_billing_and_refuses_missing(tmp_path: Path) -> None:
    output = tmp_path / "ok"
    backend = _MockBackend()

    def _identity_before_poll() -> None:
        identity = json.loads((output / "launch_identity.json").read_text())
        assert identity["persisted_before_monitoring"] is True
        assert identity["app_id"] == "ap-calibration"

    backend.poll_hook = _identity_before_poll
    launched = launch_calibration_campaign(
        payload={"stage": "jacobian_construction"},
        backend=backend,
        output_dir=output,
        require_paid_authorization=False,
        stage_ledger=tmp_path / "stage_ledger.json",
        project_ledger=tmp_path / "project_ledger.json",
    )
    cost = calibration_cost_estimate()
    assert launched["measured_usd"] == 0.12
    assert launched["prospective_evaluation_locked"] is True
    assert launched["identity_persisted_before_monitoring"] is True
    assert launched["reservation_usd"] == cost["timeout_reservation_usd_total"]
    assert launched["reservation_usd"] <= cost["proposed_ceiling_usd"]
    assert (output / "retrieved" / "result.json").is_file()
    stage = json.loads((tmp_path / "stage_ledger.json").read_text())
    project = json.loads((tmp_path / "project_ledger.json").read_text())
    invocation = stage["campaigns"]["IPR-03-calibration"]["invocations"][
        "IPR-03-calibration-gpu"
    ]
    assert invocation["status"] == "settled"
    assert invocation["settled_usd"] == 0.12
    assert project["consumed"]["IPR-03-calibration-gpu"] == 0.12
    resumed = launch_calibration_campaign(
        payload={"stage": "jacobian_construction", "resume_authorized": True},
        backend=_MockBackend(),
        output_dir=output,
        require_paid_authorization=False,
        stage_ledger=tmp_path / "stage_ledger.json",
        project_ledger=tmp_path / "project_ledger.json",
    )
    assert resumed["resumed"] is True
    assert resumed["measured_usd"] == 0.12
    with pytest.raises(PreflightError, match="billing is missing"):
        launch_calibration_campaign(
            payload={"stage": "jacobian_construction"},
            backend=_MockBackend(billing={"measured_usd": None}),
            output_dir=tmp_path / "missing",
            require_paid_authorization=False,
            stage_ledger=tmp_path / "missing_stage.json",
            project_ledger=tmp_path / "missing_project.json",
        )


def test_complete_production_contract_with_mocked_modal_transport(
    tmp_path: Path,
) -> None:
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    worker_dir = tmp_path / "volume"
    worker_result = run_calibration_worker(
        {"output_dir": str(worker_dir), "root": str(ROOT)},
        fixture_model=model,
        require_paid_authorization=False,
    )
    output = tmp_path / "lifecycle"
    launched = launch_calibration_campaign(
        payload={
            "stage": "jacobian_construction",
            "output_dir": str(worker_dir),
            "root": str(ROOT),
        },
        backend=_MockBackend(volume_src=worker_dir),
        output_dir=output,
        require_paid_authorization=False,
        stage_ledger=tmp_path / "stage_ledger.json",
        project_ledger=tmp_path / "project_ledger.json",
    )
    retrieved = json.loads((output / "retrieved" / "result.json").read_text())
    assert worker_result["ok"] is True
    assert retrieved["prospective_evaluation_executed"] is False
    assert retrieved["hardcoded_bf16_direction"] is False
    assert set(retrieved["jacobian"]) == set(NUMERICAL_POLICIES)
    assert launched["retrieve"]["n_files"] >= 1
    assert launched["stop"]["verified"] is True
    assert (output / "launch_identity.json").is_file()
    assert (output / "billing_settlement.json").is_file()
    assert PAID_EXECUTION_AUTHORIZED is False


def _assert_failure_cleanup(
    output: Path, backend: _MockBackend, tmp_path: Path
) -> None:
    assert backend.stopped is True
    assert backend.retrieved is True
    assert (output / "stop_and_verify.json").is_file()
    assert (output / "retrieve.json").is_file()
    assert (output / "billing.json").is_file()
    stage = json.loads((tmp_path / "stage_ledger.json").read_text())
    project = json.loads((tmp_path / "project_ledger.json").read_text())
    invocation = stage["campaigns"]["IPR-03-calibration"]["invocations"][
        "IPR-03-calibration-gpu"
    ]
    assert invocation["status"] == "settled"
    assert invocation["settled_usd"] == 0.12
    assert project["consumed"]["IPR-03-calibration-gpu"] == 0.12


def test_monitoring_exception_still_terminates_and_reconciles(tmp_path: Path) -> None:
    volume = tmp_path / "volume"
    volume.mkdir()
    (volume / "partial.json").write_text('{"ok": false}\n', encoding="utf-8")
    backend = _MockBackend(
        volume_src=volume,
        poll_error=RuntimeError("monitor exploded"),
    )
    output = tmp_path / "monitor"
    with pytest.raises(PreflightError, match="failed during monitoring"):
        launch_calibration_campaign(
            payload={"stage": "jacobian_construction"},
            backend=backend,
            output_dir=output,
            require_paid_authorization=False,
            stage_ledger=tmp_path / "stage_ledger.json",
            project_ledger=tmp_path / "project_ledger.json",
        )
    _assert_failure_cleanup(output, backend, tmp_path)
    assert (output / "failures" / "monitor_failure.json").is_file()
    assert (output / "retrieved" / "partial.json").is_file()


def test_monitoring_timeout_still_terminates_and_reconciles(tmp_path: Path) -> None:
    volume = tmp_path / "volume"
    volume.mkdir()
    (volume / "timeout.json").write_text('{"status": "timeout"}\n', encoding="utf-8")
    backend = _MockBackend(
        volume_src=volume,
        poll_error=TimeoutError("poll exceeded timeout"),
    )
    output = tmp_path / "timeout"
    with pytest.raises(PreflightError, match="failed during monitoring"):
        launch_calibration_campaign(
            payload={"stage": "jacobian_construction"},
            backend=backend,
            output_dir=output,
            require_paid_authorization=False,
            stage_ledger=tmp_path / "stage_ledger.json",
            project_ledger=tmp_path / "project_ledger.json",
        )
    _assert_failure_cleanup(output, backend, tmp_path)
    failure = json.loads((output / "failures" / "monitor_failure.json").read_text())
    assert failure["error"]["type"] == "TimeoutError"
    assert (output / "retrieved" / "timeout.json").is_file()


def test_scientific_gate_failure_still_terminates_and_reconciles(
    tmp_path: Path,
) -> None:
    volume = tmp_path / "volume"
    fail_dir = volume / "failures"
    fail_dir.mkdir(parents=True)
    (fail_dir / "worker_failure.json").write_text(
        json.dumps(
            {
                "ok": False,
                "error": {
                    "type": "PreflightError",
                    "message": "gradient verification gate failed",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    backend = _MockBackend(
        volume_src=volume,
        poll_error=PreflightError("gradient verification gate failed"),
    )
    output = tmp_path / "gate"
    with pytest.raises(PreflightError, match="failed during monitoring"):
        launch_calibration_campaign(
            payload={"stage": "jacobian_construction"},
            backend=backend,
            output_dir=output,
            require_paid_authorization=False,
            stage_ledger=tmp_path / "stage_ledger.json",
            project_ledger=tmp_path / "project_ledger.json",
        )
    _assert_failure_cleanup(output, backend, tmp_path)
    retrieved = json.loads(
        (output / "retrieved" / "failures" / "worker_failure.json").read_text()
    )
    assert retrieved["ok"] is False


def test_worker_persists_scientific_gate_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)

    def _fail(*_args, **_kwargs):
        return {
            "ok": True,
            "policy": _kwargs.get("policy") or "full_fp32",
            "agreed": False,
            "relative_error": 1.0,
        }

    monkeypatch.setattr(
        "routerinterp.representations.ipr03_calibration.worker."
        "verify_policy_gradient",
        _fail,
    )
    output = tmp_path / "worker"
    with pytest.raises(
        PreflightError, match="no numerical policy passed gradient verification"
    ):
        run_calibration_worker(
            {"output_dir": str(output), "root": str(ROOT)},
            fixture_model=model,
            require_paid_authorization=False,
        )
    failure = json.loads((output / "failures" / "worker_failure.json").read_text())
    assert failure["ok"] is False
    assert "gradient verification" in failure["error"]["message"]


def test_prep_artifacts_and_ceiling() -> None:
    cost = calibration_cost_estimate()
    assert cost["prospective_evaluation_included"] is False
    assert cost["ceiling_covers_timeout_reservation"] is True
    assert cost["timeout_reservation_source"] == "planned_timeout_multiplier"
    assert cost["actual_timeout_seconds"] == (
        GPU_TIMEOUT_SECONDS
        + GPU_STARTUP_OVERHEAD_SECONDS
        + GPU_SCALEDOWN_WINDOW_SECONDS
    )
    assert GPU_SPEC.max_runtime_seconds == GPU_TIMEOUT_SECONDS
    assert GPU_SPEC.startup_overhead_seconds == GPU_STARTUP_OVERHEAD_SECONDS
    assert GPU_SPEC.scaledown_window_seconds == GPU_SCALEDOWN_WINDOW_SECONDS
    dest = ROOT / OUTPUT_DIR
    authorization = json.loads((dest / "proposed_authorization.json").read_text())
    preserved = json.loads((dest / "preserved_hashes.json").read_text())
    partitions = json.loads((dest / "prompt_partitions.json").read_text())
    assert authorization["paid_execution_authorized"] is False
    assert authorization["proposed_ceiling_usd"] == 4.0
    assert preserved["original_negative_results_preserved"] is True
    assert preserved["production_engineering_dose_grid"] == [0.25, 1.125, 2.0]
    assert partitions["topic_independence_unit"] == "canonical_research_topic_group"


def test_four_policy_configurations_and_backends() -> None:
    assert NUMERICAL_POLICIES == (
        "bf16_incumbent",
        "bf16_fp32_compatible_attention",
        "selective_fp32_intervention_pathway",
        "full_fp32",
    )
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    snapshot_authenticated_weights(model)
    incumbent = apply_policy_dtype(model, "bf16_incumbent")
    eager_bf16 = apply_policy_dtype(model, "bf16_fp32_compatible_attention")
    selective = apply_policy_dtype(model, "selective_fp32_intervention_pathway")
    full = apply_policy_dtype(model, "full_fp32")
    assert incumbent["attention"]["requested_backend"] == "sdpa_flash"
    assert eager_bf16["attention"]["requested_backend"] == "eager"
    assert selective["attention"]["applied_backend"] == "eager"
    assert full["target_dtype"] == "torch.float32"
    assert full["attention"]["applied_backend"] == "eager"


def test_policy_failures_are_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    original = construct_policy_direction

    def _construct(model, tokens, *, policy, target_expert, **kwargs):
        if policy == "full_fp32":
            raise RuntimeError("CUDA out of memory")
        return original(
            model, tokens, policy=policy, target_expert=target_expert, **kwargs
        )

    monkeypatch.setattr(
        "routerinterp.representations.ipr03_calibration.worker."
        "construct_policy_direction",
        _construct,
    )
    result = run_calibration_worker(
        {"output_dir": str(tmp_path / "oom"), "root": str(ROOT)},
        fixture_model=model,
        require_paid_authorization=False,
    )
    assert result["ok"] is True
    assert "full_fp32" in result["policy_failures"]
    assert result["policy_failures"]["full_fp32"]["kind"] == "oom"
    assert "full_fp32" not in result["eligible_policies"]
    assert result["eligible_policies"]
    assert "bf16_incumbent" in result["jacobian"]

    def _incompatible(model, *, policy):
        if policy == "selective_fp32_intervention_pathway":
            raise PreflightError("attention backend incompatible")
        from routerinterp.representations.ipr03_calibration.numerical import (
            verify_attention_backend_compatibility as _verify,
        )

        return _verify(model, policy=policy)

    monkeypatch.setattr(
        "routerinterp.representations.ipr03_calibration.worker."
        "verify_attention_backend_compatibility",
        _incompatible,
    )
    isolated = run_calibration_worker(
        {"output_dir": str(tmp_path / "compat"), "root": str(ROOT)},
        fixture_model=build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32),
        require_paid_authorization=False,
    )
    assert isolated["ok"] is True
    assert isolated["policy_failures"]["selective_fp32_intervention_pathway"][
        "kind"
    ] == "compatibility"
    assert isolated["eligible_policies"]


def test_eligibility_requires_three_valid_doses(tmp_path: Path) -> None:
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    result = run_calibration_worker(
        {"output_dir": str(tmp_path / "worker"), "root": str(ROOT)},
        fixture_model=model,
        require_paid_authorization=False,
    )
    for policy in result["eligible_policies"]:
        selected = result["dose_selection"][policy]
        assert selected["three_dose_selection_complete"] is True
        assert len(selected["selected_doses"]) == 3
        assert selected["thresholds"]["directional_cosine_min"] == 0.95
        assert selected["thresholds"]["realized_over_requested_min"] == 0.95
        runtime = json.loads(
            (
                tmp_path
                / "worker"
                / "policy_evidence"
                / policy
                / "runtime_and_memory.json"
            ).read_text()
        )
        assert "synchronized_runtime_seconds" in runtime
        assert "peak_memory" in runtime
        assert runtime["baseline_equivalence"] is not None
        stages = (runtime["peak_memory"] or {}).get("stages") or {}
        assert {"construction", "verification", "comparison", "calibration"} <= set(
            stages
        )
    assert result["comparison"]["reference_policy"] == "bf16_incumbent"


def test_budget_refuses_duplicate_launch_and_invocation_reuse(
    tmp_path: Path,
) -> None:
    output = tmp_path / "dup"
    launch_calibration_campaign(
        payload={"stage": "jacobian_construction"},
        backend=_MockBackend(),
        output_dir=output,
        require_paid_authorization=False,
        stage_ledger=tmp_path / "stage_ledger.json",
        project_ledger=tmp_path / "project_ledger.json",
    )
    with pytest.raises(PreflightError, match="already complete"):
        launch_calibration_campaign(
            payload={"stage": "jacobian_construction"},
            backend=_MockBackend(),
            output_dir=output,
            require_paid_authorization=False,
            stage_ledger=tmp_path / "stage_ledger.json",
            project_ledger=tmp_path / "project_ledger.json",
        )
    with pytest.raises(PreflightError, match="already settled|already consumed"):
        launch_calibration_campaign(
            payload={
                "stage": "jacobian_construction",
                "invocation_id": "IPR-03-calibration-gpu",
            },
            backend=_MockBackend(),
            output_dir=tmp_path / "reuse",
            require_paid_authorization=False,
            stage_ledger=tmp_path / "stage_ledger.json",
            project_ledger=tmp_path / "project_ledger.json",
        )


def test_outstanding_reservation_cannot_bypass_ceiling(tmp_path: Path) -> None:
    cost = calibration_cost_estimate()
    stage = tmp_path / "stage_ledger.json"
    stage.write_text(
        json.dumps(
            {
                "campaigns": {
                    "IPR-03-calibration": {
                        "invocations": {
                            "IPR-03-calibration-other": {
                                "reserved_usd": cost["proposed_ceiling_usd"],
                                "settled_usd": None,
                                "status": "reserved",
                            }
                        }
                    }
                },
                "committed_usd": cost["proposed_ceiling_usd"],
                "ceiling_usd": cost["proposed_ceiling_usd"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(PreflightError, match="ceiling"):
        launch_calibration_campaign(
            payload={
                "stage": "jacobian_construction",
                "invocation_id": "IPR-03-calibration-gpu",
            },
            backend=_MockBackend(),
            output_dir=tmp_path / "ceil",
            require_paid_authorization=False,
            stage_ledger=stage,
            project_ledger=tmp_path / "project_ledger.json",
        )


def test_end_to_end_production_contract_failure_paths(tmp_path: Path) -> None:
    with pytest.raises(PreflightError, match="failed during monitoring"):
        launch_calibration_campaign(
            payload={"stage": "jacobian_construction"},
            backend=_MockBackend(poll_error=TimeoutError("poll exceeded timeout")),
            output_dir=tmp_path / "timeout",
            require_paid_authorization=False,
            stage_ledger=tmp_path / "timeout_stage.json",
            project_ledger=tmp_path / "timeout_project.json",
        )
    interrupted = _MockBackend(spawn_error=RuntimeError("spawn interrupted"))
    with pytest.raises(RuntimeError, match="spawn interrupted"):
        launch_calibration_campaign(
            payload={"stage": "jacobian_construction"},
            backend=interrupted,
            output_dir=tmp_path / "interrupted",
            require_paid_authorization=False,
            stage_ledger=tmp_path / "interrupted_stage.json",
            project_ledger=tmp_path / "interrupted_project.json",
        )
    with pytest.raises(PreflightError, match="already reserved|duplicate"):
        launch_calibration_campaign(
            payload={"stage": "jacobian_construction"},
            backend=_MockBackend(),
            output_dir=tmp_path / "interrupted-retry",
            require_paid_authorization=False,
            stage_ledger=tmp_path / "interrupted_stage.json",
            project_ledger=tmp_path / "interrupted_project.json",
        )
    incomplete = tmp_path / "incomplete_volume"
    incomplete.mkdir()
    (incomplete / "result.json").write_text(
        json.dumps({"ok": True, "prospective_evaluation_executed": False}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(PreflightError, match="incomplete"):
        launch_calibration_campaign(
            payload={"stage": "jacobian_construction"},
            backend=_MockBackend(volume_src=incomplete),
            output_dir=tmp_path / "incomplete",
            require_paid_authorization=False,
            stage_ledger=tmp_path / "incomplete_stage.json",
            project_ledger=tmp_path / "incomplete_project.json",
        )
    with pytest.raises(PreflightError, match="billing is missing"):
        launch_calibration_campaign(
            payload={"stage": "jacobian_construction"},
            backend=_MockBackend(billing={"measured_usd": None}),
            output_dir=tmp_path / "nobill",
            require_paid_authorization=False,
            stage_ledger=tmp_path / "nobill_stage.json",
            project_ledger=tmp_path / "nobill_project.json",
        )
    cfg = tiny_fixture_config(loop_times=3)
    model = build_tiny_huginn(seed=0, cfg=cfg, dtype=torch.float32)
    worker_dir = tmp_path / "corrupt"
    run_calibration_worker(
        {"output_dir": str(worker_dir), "root": str(ROOT)},
        fixture_model=model,
        require_paid_authorization=False,
    )
    chunk = next(
        (worker_dir / "checkpoints").glob("chunk_jacobian_bf16_incumbent_*.json")
    )
    payload = json.loads(chunk.read_text(encoding="utf-8"))
    payload["sha256"] = "0" * 64
    chunk.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(PreflightError, match="checkpoint hash mismatch"):
        run_calibration_worker(
            {
                "output_dir": str(worker_dir),
                "root": str(ROOT),
                "resume_authorized": True,
            },
            fixture_model=model,
            require_paid_authorization=False,
        )
