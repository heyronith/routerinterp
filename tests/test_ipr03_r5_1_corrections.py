"""IPR-03-R5.1 acceptance checks for production corrections."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root

ROOT = repo_root()
TRACE_DIR = Path("/tmp/ipr03_r5_volume/T012-B-routing-extraction-pilot")
FROZEN = ROOT / "execution_records/ipr_03_r5_1/engineering_expert_selection.json"


def _stages():
    spec = importlib.util.spec_from_file_location(
        "ipr03_r5_stages", ROOT / "modal_jobs/ipr03_r5_stages.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_frozen_selection_meets_discovery_criteria():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert frozen["selection_scope"] == "discovery_only"
    assert frozen["engineering_intervention_iteration"] == 0
    assert frozen["routing_measurement_iteration"] == 1
    assert frozen["layers"] == [8, 9, 10]
    assert frozen["token_policy"] == "last_story_token"
    assert frozen["n_experts_evaluated"] == 25
    assert len(frozen["candidates"]) == 25
    assert len(frozen["evaluation_record_ids"]) >= 8
    assert frozen["evaluation_reserved_before_selection"] is True
    assert not set(frozen["evaluation_record_ids"]) & set(
        frozen["selection_record_ids"]
    )
    eligible = [row for row in frozen["candidates"] if row["eligible"]]
    assert eligible
    for row in eligible:
        assert row["n_routed"] >= 20
        assert row["n_unrouted"] >= 20
        assert row["n_routed_topics"] >= 5
        assert row["n_unrouted_topics"] >= 5
    expected = sorted(
        eligible,
        key=lambda row: (-row["minimum_class_support"], row["expert_id"]),
    )[0]
    assert frozen["selected_expert_id"] == expected["expert_id"] == 4
    assert "retrospective" in frozen["trace_hash_provenance"]
    body = {k: v for k, v in frozen.items() if k != "selection_sha256"}
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()
    assert digest == frozen["selection_sha256"]
    direction = np.asarray(frozen["direction"], dtype=np.float64)
    assert (
        hashlib.sha256(np.ascontiguousarray(direction).tobytes()).hexdigest()
        == frozen["direction_sha256"]
    )


@pytest.mark.skipif(not TRACE_DIR.is_dir(), reason="downloaded T012 traces unavailable")
def test_selection_reproduces_frozen_evidence_and_refuses_ineligible(monkeypatch):
    from routerinterp.representations.ipr03_r5 import expert_selection

    selection = expert_selection.select_engineering_expert(trace_dir=TRACE_DIR)
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert selection["selection_sha256"] == frozen["selection_sha256"]
    monkeypatch.setattr(expert_selection, "MIN_CLASS_RECORDS", 1000)
    with pytest.raises(PreflightError, match="no eligible engineering expert"):
        expert_selection.select_engineering_expert(trace_dir=TRACE_DIR)


@pytest.mark.skipif(not TRACE_DIR.is_dir(), reason="downloaded T012 traces unavailable")
def test_authentication_refuses_caller_expert_and_changed_evaluation():
    from routerinterp.representations.ipr03_r4.benchmark import (
        load_authenticated_discovery,
    )
    from routerinterp.representations.ipr03_r5.engineering_inputs import (
        authenticate_engineering_inputs,
    )

    data = load_authenticated_discovery()
    payload = {
        "activations": data["features_by_iter"][0].tolist(),
        "activation_record_ids": [r["record_id"] for r in data["records"]],
    }
    with pytest.raises(PreflightError, match="caller-supplied target expert"):
        authenticate_engineering_inputs(
            {**payload, "target_expert": 0},
            trace_dir=TRACE_DIR,
            intervention_iteration=0,
        )
    with pytest.raises(PreflightError, match="reserved before"):
        authenticate_engineering_inputs(
            {**payload, "evaluation_record_ids": payload["activation_record_ids"][:8]},
            trace_dir=TRACE_DIR,
            intervention_iteration=0,
        )
    with pytest.raises(PreflightError, match="fixed at 0"):
        authenticate_engineering_inputs(
            {
                **payload,
                "activations": data["features_by_iter"][1].tolist(),
            },
            trace_dir=TRACE_DIR,
            intervention_iteration=1,
        )
    result = authenticate_engineering_inputs(
        payload, trace_dir=TRACE_DIR, intervention_iteration=0
    )
    assert result["selected_expert_id"] == 4
    assert result["routing_label_evidence"]["target_expert_id"] == 4


def test_cost_models_use_measurements_and_component_calibration():
    from routerinterp.representations.ipr03_r2.cost_model import (
        estimate_gpu_engineering_cost,
    )
    from routerinterp.representations.ipr03_r5.costs import (
        calibration_plan,
        cpu_component_estimate,
        measured_gpu_engineering_cost,
    )

    gpu = estimate_gpu_engineering_cost()
    assert gpu["obsolete_prior_seconds_per_forward_used"] is False
    assert gpu["seconds_per_forward"] == pytest.approx(0.7621863453750004)
    assert gpu["gpu_forward_units"] == 3168
    assert gpu["projected_wall_seconds"] == pytest.approx(
        measured_gpu_engineering_cost()["projected_wall_seconds"]
    )
    assert gpu["projected_wall_seconds"] < 5000
    cpu = cpu_component_estimate()
    assert cpu["complete_benchmark_duration_used_as_permutation_rate"] is False
    assert cpu["calibration_required"] is True
    assert cpu["projected_wall_seconds"] is None
    plan = calibration_plan()
    assert plan["checkpointable"] is True
    assert plan["paid_execution_authorized"] is False
    source = (ROOT / "modal_jobs/ipr03_r5_stages.py").read_text(encoding="utf-8")
    assert "529.816062352 / 2.0" not in source


def test_calibration_components_are_checkpointed_and_resumable(tmp_path, monkeypatch):
    from routerinterp.representations.ipr03_r5 import calibration
    from routerinterp.representations.ipr03_r5.calibration import (
        CALIBRATION_COMPONENTS,
        derive_component_rates,
        run_calibration,
    )

    calls = []
    clock = {"now": 0.0}
    monkeypatch.setattr(calibration.time, "perf_counter", lambda: clock["now"])

    def runner(component):
        calls.append(component["component_id"])
        clock["now"] += (
            10.0
            + float(component["n_bootstrap"])
            + 2.0 * float(component["n_permutations"])
        )

    with pytest.raises(PreflightError, match="cancelled"):
        run_calibration(
            {
                "output_dir": str(tmp_path),
                "campaign_id": "cal",
                "invocation_id": "one",
                "assigned_component": CALIBRATION_COMPONENTS[0]["component_id"],
                "resume_authorized": True,
            },
            unit_runner=runner,
        )
    assert calls == []
    assert derive_component_rates is not None
    rates = derive_component_rates(
        {
            "bootstrap_32_perm_0": 42.0,
            "bootstrap_128_perm_0": 138.0,
            "bootstrap_32_perm_2": 46.0,
            "bootstrap_32_perm_8": 58.0,
        }
    )
    assert rates["seconds_per_bootstrap_replicate"] == pytest.approx(1.0)
    assert rates["seconds_per_permutation"] == pytest.approx(2.0)
    assert rates["seconds_per_fixed_component"] == pytest.approx(10.0)


def test_stage_limits_and_cumulative_budgets(tmp_path):
    from routerinterp.representations.ipr03_r5.campaign import (
        bind_campaign_checkpoints,
        campaign_output_path,
        invocation_reservation,
        reserve_invocation,
        stage_limits,
    )

    limits = stage_limits()
    assert limits["routing_trace_audit"]["timeout_seconds"] == 1800
    assert limits["routing_trace_audit"]["ceiling_usd"] == 0.63
    assert invocation_reservation("routing_trace_audit", None) == 0.63
    with pytest.raises(PreflightError, match="exceeds"):
        invocation_reservation("routing_trace_audit", 0.64)
    assert (
        limits["routing_reextraction"]["timeout_seconds"] / 3600 * 2.563056
        <= limits["routing_reextraction"]["ceiling_usd"]
    )
    first = reserve_invocation(
        "routing_trace_audit",
        campaign_id="audit-campaign",
        invocation_id="audit-1",
        reservation_usd=0.40,
        ledger_dir=tmp_path,
    )
    assert first["output_path"] == campaign_output_path(
        "routing_trace_audit", "audit-campaign"
    )
    with pytest.raises(PreflightError, match="cumulative"):
        reserve_invocation(
            "routing_trace_audit",
            campaign_id="audit-campaign",
            invocation_id="audit-2",
            reservation_usd=0.30,
            ledger_dir=tmp_path,
        )
    with pytest.raises(PreflightError, match="already exists"):
        reserve_invocation(
            "routing_trace_audit",
            campaign_id="audit-campaign",
            invocation_id="audit-1",
            reservation_usd=0.10,
            ledger_dir=tmp_path,
        )
    assert campaign_output_path("gpu_engineering_validation", "camp") == (
        campaign_output_path("gpu_engineering_validation", "camp")
    )
    output = tmp_path / "campaign"
    bind_campaign_checkpoints(
        output,
        stage="gpu_engineering_validation",
        campaign_id="camp",
        invocation_id="inv-1",
        resume=False,
    )
    (output / "checkpoints").mkdir()
    with pytest.raises(PreflightError, match="resume authorization"):
        bind_campaign_checkpoints(
            output,
            stage="gpu_engineering_validation",
            campaign_id="camp",
            invocation_id="inv-2",
            resume=False,
        )
    bind_campaign_checkpoints(
        output,
        stage="gpu_engineering_validation",
        campaign_id="camp",
        invocation_id="inv-2",
        resume=True,
    )
    assert sorted(p.stem for p in (output / "invocations").glob("*.json")) == [
        "inv-1",
        "inv-2",
    ]
    with pytest.raises(PreflightError, match="resume identity"):
        bind_campaign_checkpoints(
            output,
            stage="gpu_engineering_validation",
            campaign_id="other",
            invocation_id="inv-3",
            resume=True,
        )


def test_final_retrieval_distinguishes_campaign_and_invocation(tmp_path):
    from routerinterp.representations.ipr03_r4.benchmark import write_artifact_seal
    from routerinterp.representations.ipr03_r5.campaign import (
        bind_campaign_checkpoints,
    )
    from routerinterp.representations.ipr03_r5.lifecycle import (
        verify_retrieved_stage_artifacts,
    )

    remote = "ipr03_r5_1/gpu_engineering_validation/camp"
    directory = tmp_path / "camp"
    directory.mkdir()
    bind_campaign_checkpoints(
        directory,
        stage="gpu_engineering_validation",
        campaign_id="camp",
        invocation_id="inv-2",
        resume=True,
    )
    (directory / "summary.json").write_text(
        json.dumps(
            {
                "run_id": "camp",
                "campaign_id": "camp",
                "invocation_id": "inv-2",
                "output_path": remote,
                "complete": True,
            }
        )
    )
    write_artifact_seal(directory)
    verified = verify_retrieved_stage_artifacts(
        tmp_path,
        run_id="inv-2",
        remote_volume_path=remote,
        campaign_id="camp",
    )
    assert verified["run_identity"]["campaign_id"] == "camp"
    assert verified["run_identity"]["invocation_ids"] == ["inv-2"]
    assert "summary.json" in verified["final_artifacts"]
    with pytest.raises(PreflightError, match="invocation"):
        verify_retrieved_stage_artifacts(
            tmp_path,
            run_id="inv-9",
            remote_volume_path=remote,
            campaign_id="camp",
        )


@pytest.mark.parametrize(
    "stage",
    [
        "cpu_statistical_analysis",
        "gpu_engineering_validation",
        "routing_trace_audit",
        "cpu_production_statistics_calibration",
        "routing_reextraction",
    ],
)
def test_production_entry_points_refuse_unauthorized_execution(stage):
    stages = _stages()
    with pytest.raises(PreflightError):
        stages.launch_stage(
            stage,
            run_id="invocation",
            campaign_id="campaign",
            reservation_usd=0.10,
        )
    with pytest.raises((SystemExit, PreflightError)):
        stages.main(
            [
                "--stage",
                stage,
                "--campaign-id",
                "campaign",
                "--invocation-id",
                "invocation",
                "--reservation-usd",
                "0.10",
            ]
        )


def test_stage_workers_refuse_without_authorization(tmp_path):
    stages = _stages()
    for worker in (
        stages.cpu_stage_worker,
        stages.gpu_stage_worker,
        stages.routing_trace_audit_worker,
        stages.calibration_stage_worker,
        stages.reextraction_stage_worker,
    ):
        with pytest.raises(PreflightError):
            worker(
                {
                    "campaign_id": "campaign",
                    "invocation_id": "invocation",
                    "run_id": "campaign",
                    "output_dir": str(tmp_path),
                }
            )


def test_reextraction_targets_and_authorization():
    from routerinterp.representations.ipr03_r5.reextraction import (
        reextraction_permitted,
        reextraction_targets,
        run_targeted_reextraction,
    )

    plan = reextraction_targets()
    assert plan["n_targets"] == 600
    assert plan["targets_by_category"]["anxiety"] == 120
    assert plan["targets_by_category"]["fear"] == 120
    assert not set(plan["target_record_ids"]) & set(plan["existing_record_ids"])
    assert reextraction_permitted() is False
    with pytest.raises(PreflightError, match="separate authorization"):
        run_targeted_reextraction({})


def test_reextraction_serializes_numpy_routing_arrays(tmp_path):
    from routerinterp.representations.ipr03_r4.integrity import (
        load_committed_discovery_evidence,
    )
    from routerinterp.representations.ipr03_r5.reextraction import (
        activation_reference,
        reextraction_targets,
        run_targeted_reextraction,
    )
    from routerinterp.representations.ipr03_r5.routing import dense_last_token_weights

    evidence = load_committed_discovery_evidence()
    target = reextraction_targets()["target_record_ids"][0]
    n_tokens = len(evidence[target].get("token_ids") or []) or 4

    def extractor(record, run_id):
        del run_id
        rid = record["record_id"]
        acts = np.stack(
            [
                np.asarray(
                    evidence[rid]["iterations"][i]["last_token_values"],
                    dtype=np.float64,
                )
                for i in range(8)
            ]
        )
        weights = np.zeros((1, n_tokens, 2), dtype=np.float64)
        weights[..., 0] = 0.6
        weights[..., 1] = 0.4
        indices = np.zeros((1, n_tokens, 2), dtype=np.int64)
        indices[..., 1] = 1
        sites = {
            f"iter{iteration}_layer{layer}": {
                "iteration": iteration,
                "layer": layer,
                "expert_indices": indices.copy(),
                "routing_weights": weights.copy(),
            }
            for iteration in range(8)
            for layer in (8, 9, 10)
        }
        return {
            "activations": acts,
            "routing": {"sites": sites},
            "text_sha256": evidence[rid]["text_sha256"],
            "n_tokens": n_tokens,
        }

    output = tmp_path / "reextraction"
    result = run_targeted_reextraction(
        {
            "output_dir": str(output),
            "existing_trace_dir": str(tmp_path / "existing"),
            "record_ids": [target],
            "campaign_id": "rex-numpy",
        },
        extract_fn=extractor,
    )
    assert result["n_extracted_this_invocation"] == 1
    trace = json.loads((output / f"{target}.routing.json").read_text(encoding="utf-8"))
    weights = trace["routing"]["sites"]["iter1_layer8"]["routing_weights"]
    assert isinstance(weights, list)
    dense = dense_last_token_weights(
        trace, iteration=1, token_position=n_tokens - 1
    )
    assert dense.shape == (3, 25)
    assert activation_reference(evidence[target]) == trace["activation_sha256"]


@pytest.mark.skipif(not TRACE_DIR.is_dir(), reason="downloaded T012 traces unavailable")
def test_reextraction_and_manifest_integration_preserve_existing_traces(tmp_path):
    from routerinterp.representations.ipr03_r4.integrity import (
        load_committed_discovery_evidence,
    )
    from routerinterp.representations.ipr03_r5.reextraction import (
        activation_reference,
        integrate_routing_manifests,
        reextraction_targets,
        run_targeted_reextraction,
    )

    existing = tmp_path / "existing"
    shutil.copytree(TRACE_DIR, existing)
    before = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in existing.iterdir()
        if path.is_file()
    }
    evidence = load_committed_discovery_evidence()
    template = json.loads(
        next(existing.glob("*.routing.json")).read_text(encoding="utf-8")
    )
    target = reextraction_targets()["target_record_ids"][0]

    def extractor(record, run_id):
        rid = record["record_id"]
        acts = np.stack(
            [
                np.asarray(
                    evidence[rid]["iterations"][i]["last_token_values"],
                    dtype=np.float64,
                )
                for i in range(8)
            ]
        )
        assert (
            hashlib.sha256(np.ascontiguousarray(acts).tobytes()).hexdigest()
            == activation_reference(evidence[rid])
        )
        n_tokens = len(evidence[rid].get("token_ids") or [])
        routing = json.loads(json.dumps(template["routing"]))
        for site in routing["sites"].values():
            for key in ("expert_indices", "routing_weights"):
                values = np.asarray(site[key])
                repeats = int(np.ceil(n_tokens / values.shape[-2]))
                site[key] = np.concatenate(
                    [values] * repeats, axis=-2
                )[..., :n_tokens, :].tolist()
        return {
            "activations": acts,
            "routing": routing,
            "text_sha256": evidence[rid]["text_sha256"],
            "n_tokens": n_tokens,
        }

    output = tmp_path / "reextraction"
    result = run_targeted_reextraction(
        {
            "output_dir": str(output),
            "existing_trace_dir": str(existing),
            "record_ids": [target],
            "campaign_id": "rex",
        },
        extract_fn=extractor,
    )
    assert result["n_extracted_this_invocation"] == 1
    integrated = integrate_routing_manifests(
        existing_trace_dir=existing,
        reextraction_dir=output,
        integrated_dir=tmp_path / "integrated",
    )
    assert integrated["n_records"] == 121
    manifest = json.loads(Path(integrated["integrated_manifest"]).read_text())
    assert manifest["records"][target]["routing_hash_provenance"] == (
        "recorded_at_reextraction_time"
    )
    existing_rows = [
        row
        for row in manifest["records"].values()
        if row["source"] == "t012_existing_trace"
    ]
    assert len(existing_rows) == 120
    assert all(
        row["routing_hash_provenance"] == "retrospective_audit_hash"
        for row in existing_rows
    )
    after = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in existing.iterdir()
        if path.is_file()
    }
    assert before == after

    from routerinterp.representations.ipr03_r4.natural_contrasts import (
        compute_natural_contrasts,
    )

    discovery = load_committed_discovery_evidence()
    records = [
        {
            "record_id": rid,
            "research_category": row["research_category"],
            "topic": row["topic"],
            "partition": "discovery",
        }
        for rid, row in sorted(discovery.items())
    ]
    natural = compute_natural_contrasts(
        records,
        [""] * len(records),
        fixture_inputs=False,
        trace_dir=tmp_path / "integrated",
        intervention_iteration=0,
    )
    assert natural["n_routing_traces"] == 121


def test_complete_workload_and_paired_inference_validation():
    from routerinterp.representations.ipr03_r2.gpu_worker import (
        validate_complete_p2_workload,
        verify_measurement_expert,
    )
    from routerinterp.representations.ipr03_r4.engineering_model import (
        paired_prompt_comparison,
    )

    paired = paired_prompt_comparison(
        [1.0, 1.2, 0.9, 1.1, 1.3, 0.8, 1.0, 1.15],
        [[0.1] * 32 for _ in range(8)],
    )
    assert paired["unit"] == "prompt"
    assert paired["ci_method"] == "paired_prompt_student_t"
    assert paired["degrees_of_freedom"] == 7

    mass = {"A": 0.1, "B": 0.2, "C": 0.1, "D": 0.1}

    def archive(kind, expert=4):
        return {
            "kind": kind,
            "conditions": ["A", "B", "C", "D"],
            "expert_mass": mass,
            "target_expert": expert,
            "intervention_iteration": 0,
            "condition_C_realization": {
                "realized_norm": 1.0,
                "directional_cosine": 1.0,
                "accepted_dose": True,
            },
            "routing_reproduction": {"ok": True},
        }

    def result(n_controls=32):
        rows = []
        for dose in np.linspace(0.25, 2.0, 3):
            rows.append(
                {
                    "dose": float(dose),
                    "prompt_archive": [archive("treatment") for _ in range(8)],
                    "control_archive": [
                        archive("isotropic_control") for _ in range(8 * n_controls)
                    ],
                    "prompt_realizations": [{"accepted_dose": True}] * 8,
                    "paired_prompt_comparison": paired_prompt_comparison(
                        [1.0] * 8, [[0.1] * n_controls for _ in range(8)]
                    ),
                }
            )
        return {
            "n_engineering_packs": 8 * 3 * (1 + n_controls),
            "n_condition_forwards": 8 * 3 * (1 + n_controls) * 4,
            "p2f1": {
                "n_prompts": 8,
                "n_isotropic_controls": n_controls,
                "doses": rows,
            },
            "p2f2": {"realizations": [{"accepted_dose": True}] * 3},
        }

    assert validate_complete_p2_workload(result())["ok"] is True
    with pytest.raises(PreflightError):
        validate_complete_p2_workload(result(n_controls=4))
    incomplete = result()
    incomplete["p2f1"]["doses"][0]["control_archive"].pop()
    with pytest.raises(PreflightError, match="control archives"):
        validate_complete_p2_workload(incomplete)
    assert verify_measurement_expert(result(), 4)["observed_experts"] == [4]
    mixed = result()
    mixed["p2f1"]["doses"][1]["control_archive"][0]["target_expert"] = 0
    with pytest.raises(PreflightError, match="selected expert"):
        verify_measurement_expert(mixed, 4)


@pytest.mark.skipif(not TRACE_DIR.is_dir(), reason="downloaded T012 traces unavailable")
def test_production_gpu_entry_point_propagates_selected_expert(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from routerinterp.representations.ipr03_r2 import gpu_worker
    from routerinterp.representations.ipr03_r4 import engineering_model
    from routerinterp.representations.ipr03_r4.chunking import build_chunk_plan
    from routerinterp.representations.ipr03_r5.costs import (
        measured_gpu_engineering_cost,
    )
    from routerinterp.runtime.config import tiny_fixture_config
    from routerinterp.runtime.fixtures import build_tiny_huginn

    miniature = build_tiny_huginn(
        cfg=tiny_fixture_config(
            loop_times=4,
            model_dim=1536,
            num_experts=25,
            vocab_size=250000,
            num_heads=8,
            num_kv_heads=2,
        )
    )
    adapter = engineering_model.PathCEngineeringAdapter(
        model=miniature,
        load_meta={"fixture": "miniature_huginn"},
        allow_cpu_fixture=True,
    )
    monkeypatch.setattr(gpu_worker, "gpu_engineering_permitted", lambda: True)
    monkeypatch.setattr(
        gpu_worker,
        "load_verified_path_c_engineering_model",
        lambda model_path: adapter,
    )
    output = tmp_path / "gpu"
    payload = {
        "output_dir": str(output),
        "use_pretrained": True,
        "model_path": "/fixture",
        "routing_trace_dir": str(TRACE_DIR),
        "campaign_id": "gpu-campaign",
        "invocation_id": "gpu-1",
        "output_path": "ipr03_r5_1/gpu_engineering_validation/gpu-campaign",
    }
    for key, value in {
        "n_prompts": 4,
        "n_doses": 2,
        "n_controls": 4,
        "seed": 3,
    }.items():
        with pytest.raises(PreflightError):
            gpu_worker.gpu_engineering_worker({**payload, key: value})
    cost = measured_gpu_engineering_cost()
    plan = build_chunk_plan(
        unit_ids=[f"dose_{di}_prompt_{pi}" for di in range(3) for pi in range(8)],
        projected_seconds=float(cost["projected_wall_seconds"]),
        timeout_seconds=float(cost["timeout_seconds"]),
    )
    result = {}
    rejection = None
    try:
        for index, chunk in enumerate(plan["chunks"]):
            result = gpu_worker.gpu_engineering_worker(
                {
                    **payload,
                    "invocation_id": f"gpu-{index + 1}",
                    "assigned_chunk": chunk["chunk_id"],
                    "resume_authorized": index > 0,
                }
            )
    except PreflightError as exc:
        if (
            "P2-F2 realization rejected" not in str(exc)
            and "P2-F2 realizations are incomplete or rejected" not in str(exc)
        ):
            raise
        rejection = str(exc)
    assert adapter.target_expert == 4
    assert adapter.intervention_iteration == 0
    selection = json.loads((output / "engineering_expert_selection.json").read_text())
    assert selection["selected_expert_id"] == 4
    assert selection["selection_sha256"] == json.loads(FROZEN.read_text())[
        "selection_sha256"
    ]
    if rejection is not None:
        failure = json.loads((output / "failures" / "worker_failure.json").read_text())
        assert (
            "P2-F2 realization rejected" in failure["error"]["message"]
            or "P2-F2 realizations are incomplete or rejected"
            in failure["error"]["message"]
        )
        saved = output / "engineering_result_before_gate_validation.json"
        if saved.is_file():
            recorded = json.loads(saved.read_text())
            rejected = [
                item
                for row in recorded["p2f1"]["doses"]
                for item in row.get("rejected_realizations") or []
            ]
            assert rejected
        return
    assert result["n_engineering_packs"] == 792
    assert result["n_condition_forwards"] == 3168
    assert adapter.target_expert == 4
    assert adapter.intervention_iteration == 0
    engineering = json.loads((output / "engineering.json").read_text())
    assert engineering["selected_expert_id"] == 4
    assert engineering["workload_validation"]["ok"] is True
    assert engineering["measurement_expert_consistency"]["observed_experts"] == [4]
    assert engineering["input_authentication"]["selected_expert_id"] == 4
    selection = json.loads((output / "engineering_expert_selection.json").read_text())
    assert selection["selection_sha256"] == json.loads(FROZEN.read_text())[
        "selection_sha256"
    ]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["campaign_id"] == "gpu-campaign"
    assert summary["selected_expert_id"] == 4
    for row in engineering["p2f1"]["doses"]:
        assert row["paired_prompt_comparison"]["n_prompts"] == 8
        assert row["paired_prompt_comparison"]["unit"] == "prompt"
    (tmp_path / "production_gpu_entry_point.json").write_text(
        json.dumps(
            {
                "n_engineering_packs": result["n_engineering_packs"],
                "n_condition_forwards": result["n_condition_forwards"],
                "selected_expert_id": engineering["selected_expert_id"],
            }
        )
    )


def test_paid_authorization_and_ledger_unchanged():
    from routerinterp.representations.ipr03_r4 import spec

    assert spec.PAID_EXECUTION_AUTHORIZED is False
    assert spec.CPU_ANALYSIS_AUTHORIZED is False
    assert spec.GPU_ENGINEERING_AUTHORIZED is False
    assert spec.HARDWARE_BENCHMARK_AUTHORIZED is False
    ledger_path = ROOT / "results/budget_ledger.json"
    if ledger_path.is_file():
        ledger = json.loads(ledger_path.read_text())
        audit_run = "IPR-03-R5_2-routing-trace-audit"
        audit_cost = float(ledger["consumed"].get(audit_run, 0.0))
        assert audit_cost <= 0.63
        production_run = "IPR-03-R5_3-production-1"
        production_cost = float(ledger["consumed"].get(production_run, 0.0))
        assert production_cost <= 1.266048
        campaign_run = "IPR-03-R5_5-production-1"
        campaign_cost = float(ledger["consumed"].get(campaign_run, 0.0))
        assert campaign_cost <= 15.0
        recovery_run = "IPR-03-R5_6-production-1"
        recovery_cost = float(ledger["consumed"].get(recovery_run, 0.0))
        assert recovery_cost <= 14.99957818
        completion_run = "IPR-03-R5_7-production-1"
        completion_cost = float(ledger["consumed"].get(completion_run, 0.0))
        assert completion_cost <= 13.28611446
        remaining_consumed = {
            key: float(value)
            for key, value in ledger["consumed"].items()
            if str(key).startswith("IPR-03-integration")
        }
        remaining_reserved = {
            key: float(value)
            for key, value in ledger["reserved"].items()
            if str(key).startswith("IPR-03-integration")
        }
        assert ledger["consumed_usd"] == pytest.approx(
            29.60358935
            + audit_cost
            + production_cost
            + campaign_cost
            + recovery_cost
            + completion_cost
            + float(ledger["consumed"].get("IPR-03-R5_8-production-1", 0.0))
            + float(ledger["consumed"].get("IPR-03-R5_9-production-1", 0.0))
            + sum(remaining_consumed.values())
        )
        unexpected_reserved = {
            key: value
            for key, value in ledger["reserved"].items()
            if key not in remaining_reserved
        }
        assert unexpected_reserved == {}
    else:
        # The local ledger is excluded from version control.
        assert not ledger_path.exists()
