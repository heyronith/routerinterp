"""IPR-03-R4.1 production integration acceptance checks. Budget: $0."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import routerinterp.representations.ipr03_r2.authorization as auth
import routerinterp.representations.ipr03_r2.gpu_worker as gpu_worker
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.engineering_model import (
    PathCEngineeringAdapter,
    dense_routing_profile,
    parse_routing_index,
    run_p2_engineering_campaign,
)
from routerinterp.representations.ipr03_r4.integrity import (
    build_committed_manifest,
    committed_evidence_digest,
    load_committed_discovery_evidence,
    verify_input_integrity,
)
from routerinterp.representations.ipr03_r4.lifecycle import (
    MockExternalBackend,
    execute_lifecycle,
)
from routerinterp.representations.ipr03_r4.locks import (
    build_artifact_lock,
    enforce_methodology_lock,
    write_methodology_lock,
)
from routerinterp.runtime.config import tiny_fixture_config
from routerinterp.runtime.fixtures import build_tiny_huginn

ROOT = Path(__file__).resolve().parents[1]


def _adapter(**kwargs):
    model = build_tiny_huginn(cfg=tiny_fixture_config(loop_times=4))
    return PathCEngineeringAdapter(
        model=model,
        load_meta={"fixture": "miniature_huginn"},
        allow_cpu_fixture=True,
        intervention_iteration=0,
        **kwargs,
    )


def test_path_c_adapter_on_miniature_huginn_uses_t007_captures():
    pytest.importorskip("torch")
    adapter = _adapter()
    direction = np.zeros(64)
    direction[0] = 1.0
    tokens = list(range(1, 13))
    out = adapter.run_abcd_pack(
        tokens=tokens, direction=direction, dose=1.0, prompt_index=0
    )
    assert out["source"] == "path_c_run_causal_condition"
    assert out["inference_mode"] is True
    assert out["token_policy"] == "last_story_token"
    assert out["token_positions"] == [len(tokens) - 1]
    assert out["intervention_iteration"] == 0
    assert out["realized"]["backend"] == "actual_pre_post_intervention_tensors_bf16"
    assert out["realized"]["accepted_dose"] is True
    assert out["n_condition_forwards_in_pack"] == 4
    assert adapter.n_condition_forwards == 4
    assert len(out["carried_state"]) == 64
    profile = np.asarray(out["expert_weight_profiles"]["B"])
    assert profile.shape == (3, 4)
    assert np.any(profile == 0.0)
    assert out["reinjection"]["boundary_iteration"] == 1
    assert out["reinjection"]["boundary"] == "input_injection_before_and_after"
    assert out["reinjection"]["retained_matches_after_injection"] is True


def test_malformed_routing_keys_are_refused():
    with pytest.raises(PreflightError, match="malformed"):
        parse_routing_index((0, 8))
    with pytest.raises(PreflightError, match="malformed"):
        parse_routing_index(("unknown", 1, 8))
    with pytest.raises(PreflightError, match="malformed"):
        dense_routing_profile(
            {(1, 8): object()},
            iteration=1,
            layers=(8,),
            token_position=0,
            n_experts=4,
        )


def test_routing_index_uses_stage_iteration_and_physical_layer():
    assert parse_routing_index(("recurrent", 1, 8)) == ("recurrent", 1, 8)


def test_wrong_iteration_capture_is_refused(monkeypatch):
    pytest.importorskip("torch")
    import routerinterp.instrumentation.conditions as conditions

    original = conditions.run_causal_condition

    def shifted(*args, **kwargs):
        record = original(*args, **kwargs)
        pre = record.extras.get("end_of_core_pre_intervention") or {}
        if 0 in pre:
            pre = dict(pre)
            pre[1] = pre.pop(0)
            record.extras["end_of_core_pre_intervention"] = pre
        return record

    monkeypatch.setattr(conditions, "run_causal_condition", shifted)
    adapter = _adapter()
    direction = np.zeros(64)
    direction[0] = 1.0
    with pytest.raises(PreflightError, match="selected intervention iteration"):
        adapter.run_abcd_pack(
            tokens=list(range(1, 13)), direction=direction, dose=1.0, prompt_index=0
        )


def test_wrong_token_capture_is_refused(monkeypatch):
    pytest.importorskip("torch")
    import routerinterp.instrumentation.conditions as conditions

    original = conditions.run_causal_condition

    def wrong_position(*args, **kwargs):
        record = original(*args, **kwargs)
        meta = record.extras.get("intervention_meta")
        if meta:
            record.extras["intervention_meta"] = {**meta, "token_positions": [0]}
        return record

    monkeypatch.setattr(conditions, "run_causal_condition", wrong_position)
    adapter = _adapter()
    direction = np.zeros(64)
    direction[0] = 1.0
    with pytest.raises(PreflightError, match="token positions"):
        adapter.run_abcd_pack(
            tokens=list(range(1, 13)), direction=direction, dose=1.0, prompt_index=0
        )


def test_miniature_campaign_matches_controls_per_prompt():
    pytest.importorskip("torch")
    adapter = _adapter()
    rng = np.random.default_rng(1)
    result = run_p2_engineering_campaign(
        adapter,
        activations=rng.normal(size=(20, 64)),
        routed_to_expert=rng.random(20) > 0.5,
        token_batches=[list(range(1 + i, 13 + i)) for i in range(8)],
        doses=[0.5, 1.0, 1.5],
        n_controls=2,
        enforce_full_grid=False,
    )
    for row in result["p2f1"]["doses"]:
        assert row["realized"]["accepted_dose"] is True
        assert len(row["controls_matched_by_prompt"]) == 8
        assert all(item["n_matched"] == 2 for item in row["controls_matched_by_prompt"])
        norms = {
            round(item["carried_state_norm"], 8)
            for item in row["controls_matched_by_prompt"]
        }
        assert len(norms) > 1
        assert row["reinjection"]["boundary"] == "input_injection_before_and_after"


def test_mismatched_control_perturbation_norm_is_refused():
    pytest.importorskip("torch")
    adapter = _adapter()
    original = adapter.run_abcd_pack
    calls = {"n": 0}

    def mismatched(**kwargs):
        out = original(**kwargs)
        calls["n"] += 1
        if calls["n"] > 1:
            out = dict(out)
            out["realized"] = {**out["realized"], "realized_norm": 1e-6}
        return out

    adapter.run_abcd_pack = mismatched
    rng = np.random.default_rng(2)
    result = run_p2_engineering_campaign(
        adapter,
        activations=rng.normal(size=(20, 64)),
        routed_to_expert=rng.random(20) > 0.5,
        token_batches=[list(range(1 + i, 13 + i)) for i in range(8)],
        doses=[1.0],
        n_controls=1,
        enforce_full_grid=False,
    )
    row = result["p2f1"]["doses"][0]
    assert row["control_matching_complete"] is False
    assert all(
        item["matched_on_realized_norm"] is False for item in row["control_archive"]
    )


def test_unsuccessful_realization_is_refused():
    pytest.importorskip("torch")
    adapter = _adapter()
    original = adapter.run_abcd_pack

    def rejected(**kwargs):
        out = original(**kwargs)
        out = dict(out)
        out["realized"] = {**out["realized"], "accepted_dose": False}
        return out

    adapter.run_abcd_pack = rejected
    rng = np.random.default_rng(3)
    result = run_p2_engineering_campaign(
        adapter,
        activations=rng.normal(size=(20, 64)),
        routed_to_expert=rng.random(20) > 0.5,
        token_batches=[list(range(1 + i, 13 + i)) for i in range(8)],
        doses=[1.0],
        n_controls=1,
        enforce_full_grid=False,
    )
    row = result["p2f1"]["doses"][0]
    assert row["realized"]["accepted_dose"] is False
    assert len(row["rejected_realizations"]) == 16
    assert all(
        item["realized"]["accepted_dose"] is False for item in row["prompt_archive"]
    )


def test_unauthorized_fixture_loader_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_worker, "gpu_engineering_permitted", lambda: True)
    with pytest.raises(PreflightError, match="fixture loader"):
        gpu_worker.gpu_engineering_worker(
            {
                "output_dir": str(tmp_path),
                "use_pretrained": True,
                "allow_test_fixture_loader": True,
            }
        )


def test_production_refuses_fixture_manifest():
    payload = {
        "records": [{"record_id": "x", "partition": "discovery"}],
        "texts": ["x"],
        "topics": ["t"],
        "features_by_iter": {"0": [[0.0]]},
        "committed_manifest": build_committed_manifest(
            [{"record_id": "x"}], ["x"], {"0": np.zeros((1, 1))}
        ),
    }
    with pytest.raises(PreflightError, match="fixture"):
        verify_input_integrity(payload)


def _production_payload():
    evidence = load_committed_discovery_evidence()
    source = ROOT / "data/prepared/development/records.jsonl"
    texts_by_id = {}
    if source.is_file():
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("record_id") in evidence:
                texts_by_id[row["record_id"]] = row.get("raw_text") or row.get("text")
    ids = sorted(evidence)
    records, texts, topics = [], [], []
    features = {str(it): [] for it in (0, 1, 2, 3, 4, 5, 7)}
    for rid in ids:
        ref = evidence[rid]
        records.append(
            {
                "record_id": rid,
                "research_category": ref["research_category"],
                "topic": ref["topic"],
                "partition": "discovery",
                "session": "discovery",
            }
        )
        texts.append(texts_by_id.get(rid, ""))
        topics.append(ref["topic"])
        for it in features:
            features[it].append(ref["iterations"][int(it)]["last_token_values"])
    manifest = {
        "input_mode": "production",
        "record_ids": ids,
        "text_hashes": {rid: evidence[rid]["text_sha256"] for rid in ids},
        "activation_hashes": {
            it: {
                rid: hashlib.sha256(
                    np.ascontiguousarray(np.asarray(row, dtype=np.float64)).tobytes()
                ).hexdigest()
                for rid, row in zip(ids, values, strict=True)
            }
            for it, values in features.items()
        },
        "committed_evidence_sha256": committed_evidence_digest(),
    }
    return {
        "records": records,
        "texts": texts,
        "topics": topics,
        "features_by_iter": features,
        "committed_manifest": manifest,
    }, bool(texts_by_id)


def test_production_manifest_authenticates_committed_evidence():
    payload, have_text = _production_payload()
    if not have_text:
        pytest.skip("discovery source text is not present in this checkout")
    result = verify_input_integrity(payload)
    assert result["production_authenticated"] is True
    assert result["n_records"] == 840
    assert result["iterations"] == [0, 1, 2, 3, 4, 5, 7]
    assert set(result["category_counts"].values()) == {120}


def test_corrupted_manifest_is_refused():
    payload, _ = _production_payload()
    payload["committed_manifest"] = dict(payload["committed_manifest"])
    payload["committed_manifest"]["committed_evidence_sha256"] = "0" * 64
    with pytest.raises(PreflightError, match="authenticated"):
        verify_input_integrity(payload)


def test_production_iteration_coverage_is_enforced():
    payload, have_text = _production_payload()
    if not have_text:
        pytest.skip("discovery source text is not present in this checkout")
    payload["features_by_iter"] = {
        k: v for k, v in payload["features_by_iter"].items() if k != "7"
    }
    with pytest.raises(PreflightError, match="iteration coverage"):
        verify_input_integrity(payload)


def test_methodology_lock_does_not_require_precomputed_ensemble_hash(tmp_path):
    path = tmp_path / "methodology_lock.json"
    written = write_methodology_lock(path)
    lock = json.loads(path.read_text())
    lexical = lock["ac3_2_magnitude_rule"]["ensembles"]["lexical_control"]
    assert "ensemble_sha256" not in lexical
    result = enforce_methodology_lock(
        path, expected_sha256=written["methodology_lock_sha256"]
    )
    assert result["ok"] is True


def test_artifact_lock_requires_actual_ensemble_hash():
    with pytest.raises(PreflightError, match="actual ensemble hash"):
        build_artifact_lock(
            methodology_lock_sha256="a" * 64,
            direction_exports={},
            lexical_ensembles={"desperation": {"ok": False}},
        )


def test_polling_failure_attempts_stop_and_archives_failure(tmp_path, monkeypatch):
    import routerinterp.execution.approvals as approvals

    monkeypatch.setattr(approvals, "ledger_path", lambda: tmp_path / "ledger.json")
    monkeypatch.setattr(auth, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(auth, "CPU_ANALYSIS_AUTHORIZED", True)
    monkeypatch.setenv(auth.PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.CPU_ANALYSIS_EXECUTE_ENV, "1")
    backend = MockExternalBackend(poll_error=RuntimeError("poll failed"))
    with pytest.raises(PreflightError, match="monitoring"):
        execute_lifecycle(
            kind="cpu",
            payload={},
            backend=backend,
            output_dir=tmp_path / "life",
            run_id="r41-poll-failure",
        )
    assert backend.stopped == ["ap-mock-ipr03-r4"]
    assert (tmp_path / "life/failures/monitor_failure.json").is_file()
    assert (tmp_path / "life/failures/lifecycle_failure.json").is_file()
    assert (tmp_path / "life/stop_and_verify.json").is_file()
    reservation = json.loads((tmp_path / "life/reservation.json").read_text())
    assert reservation["reserved"] is True
    ledger = json.loads((tmp_path / "ledger.json").read_text())
    assert "r41-poll-failure" in ledger["reserved"]


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_authorized_benchmark_launch_uses_lifecycle(kind, tmp_path, monkeypatch):
    from modal_jobs import ipr03_r4_cpu_benchmark as cb
    from modal_jobs import ipr03_r4_gpu_benchmark as gb

    import routerinterp.execution.approvals as approvals

    monkeypatch.setattr(approvals, "ledger_path", lambda: tmp_path / "ledger.json")
    monkeypatch.setattr(auth, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(auth, "HARDWARE_BENCHMARK_AUTHORIZED", True)
    monkeypatch.setenv(auth.PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.BENCHMARK_EXECUTE_ENV, "1")
    volume = tmp_path / "remote"
    volume.mkdir()
    from routerinterp.representations.ipr03_r4.benchmark import (
        output_path,
        write_artifact_seal,
    )

    remote = output_path(kind, f"r41-{kind}-benchmark")
    (volume / "benchmark.json").write_text(
        json.dumps(
            {"ok": True, "run_id": f"r41-{kind}-benchmark", "output_path": remote}
        )
        + "\n"
    )
    write_artifact_seal(volume)
    backend = MockExternalBackend(
        call_results={"fc-mock-ipr03-r4": {"ok": True}},
        volume_trees={remote: volume},
    )
    module = cb if kind == "cpu" else gb
    launch = (
        module.launch_detached_cpu_benchmark
        if kind == "cpu"
        else module.launch_detached_gpu_benchmark
    )
    out = launch(
        {"run_id": f"r41-{kind}-benchmark"},
        backend=backend,
        output_dir=tmp_path / kind,
    )
    assert out["lifecycle_complete"] is True
    assert out["verified_termination"] is True
    assert out["billing"]["measured_usd"] == 0.0
    assert out["artifact_integrity"]["ok"] is True


def test_cpu_benchmark_measures_nested_analysis_at_discovery_dimension():

    from modal_jobs.ipr03_r4_cpu_benchmark import benchmark_nested_analysis

    out = benchmark_nested_analysis(
        n_records=56, dim=1536, n_permutations=1, n_bootstrap=4
    )
    assert out["workload"] == "nested_contrast_analysis"
    assert out["dim"] == 1536
    assert out["n_records"] == 56
    assert out["ok"] is True
    assert out["measured_seconds_per_nested_unit"] > 0
    assert out["residualized_direction_present"] is True
    assert "residualized_direction" in out["includes"]


def test_historical_r4_evidence_is_preserved():
    for name in (
        "REPORT.md",
        "FINDING_MATRIX.json",
        "SUPERSESSION_NOTICE.md",
        "methodology_lock.json",
    ):
        assert (ROOT / "execution_records/ipr_03_r4" / name).is_file()
    assert (
        ROOT
        / "execution_records/ipr_03_r3/audit_archive/evidence"
        / "test_ipr03_r2_readiness.py"
    ).is_file()
