"""T012-B production router-visibility tests ($0 mocked / synthetic)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t012.alignment import (
    synthesize_aligned_routing_bundle,
)
from routerinterp.representations.t012.authorization import (
    build_auth_payload,
    paid_gpu_extraction_permitted,
    verify_worker_authorization,
)
from routerinterp.representations.t012.controls import control_specifications
from routerinterp.representations.t012.envelope import projected_resource_envelope
from routerinterp.representations.t012.estimands import (
    estimand_lock_document,
    holm_bonferroni,
    per_record_tvd_magnitude,
)
from routerinterp.representations.t012.execute_production import (
    archive_protocol_before_analysis,
    build_production_gates_report,
    run_authorized_branch_isolated,
)
from routerinterp.representations.t012.magnitude_discriminant import mean_expert_mass
from routerinterp.representations.t012.mock_modal import MockModalBackend
from routerinterp.representations.t012.observational import (
    run_synthetic_observational_verification,
    synthesize_observational_records,
)
from routerinterp.representations.t012.routing_capture import (
    expected_routing_keys,
    verify_checkpoint_routing_semantics,
)
from routerinterp.representations.t012.spec import (
    ACCEPTANCE,
    BASELINE,
    CLAIM_BOUNDARIES,
    COMBINED_MAXIMUM_USD,
    CPU_ANALYSIS_EXECUTE_ENV,
    N_BOOTSTRAP,
    N_EXPERTS_HUGINN,
    N_ROUTING_SITES,
    PAID_EXECUTE_ENV,
    PAID_EXECUTION_AUTHORIZED,
    ROUTING_WINDOW_LAYERS,
    TASK_ID,
    TOP_K,
)


def test_task_baseline_and_expert_pins() -> None:
    assert TASK_ID == "T012-B"
    assert BASELINE == "cc32e203d11785314301a6181da584d70c073812"
    assert N_EXPERTS_HUGINN == 25
    assert TOP_K == 2
    assert N_ROUTING_SITES == 24
    assert ROUTING_WINDOW_LAYERS == (8, 9, 10)
    assert N_BOOTSTRAP == 2000
    assert PAID_EXECUTION_AUTHORIZED is False
    assert paid_gpu_extraction_permitted() is False
    assert COMBINED_MAXIMUM_USD == 6.5


def test_estimand_retires_entropy() -> None:
    lock = estimand_lock_document()
    assert "entropy" in lock["resolution"]["retired"]
    assert "tvd" in lock["resolution"]["primary_per_record_magnitude_scalar"]
    assert lock["temporal_diagnostics_not_negative_controls"] is True


def test_routing_keys_and_semantics() -> None:
    keys = expected_routing_keys()
    assert len(keys) == 24
    assert keys[0] == ("recurrent", 0, 8)
    assert keys[-1] == ("recurrent", 7, 10)
    ok = verify_checkpoint_routing_semantics(
        n_experts_observed=25, top_k_observed=2
    )
    assert ok["ok"] is True
    with pytest.raises(ValueError):
        verify_checkpoint_routing_semantics(
            n_experts_observed=128, top_k_observed=2
        )


def test_alignment_uses_huginn_expert_count() -> None:
    bundle = synthesize_aligned_routing_bundle()
    assert bundle["n_experts"] == 25
    assert len(bundle["sites"]) == 24


def test_tvd_magnitude_and_controls_split() -> None:
    bundle = synthesize_aligned_routing_bundle(n_tokens=4, seed=3)
    site = next(iter(bundle["sites"].values()))
    mass = mean_expert_mass(
        site["expert_indices"], site["routing_weights"], n_experts=25
    )
    tvd = per_record_tvd_magnitude(
        site["expert_indices"],
        site["routing_weights"],
        mass,
        n_experts=25,
    )
    assert tvd == pytest.approx(0.0)
    controls = control_specifications()
    for name in ACCEPTANCE["negative_controls_prespecified"]:
        assert name in controls["negative_controls"]
    for name in ACCEPTANCE["temporal_diagnostics_prespecified"]:
        assert name in controls["temporal_diagnostics"]
        assert controls["temporal_diagnostics"][name]["expected_near_null"] is False
    assert "same_iteration_t_to_t" not in controls["negative_controls"]


def test_planted_null_confounded_regression() -> None:
    obs = run_synthetic_observational_verification(n_bootstrap=80)
    assert obs["ok"] is True
    assert obs["entropy_retired"] is True
    assert "primary_t_to_t_plus_1" in obs
    assert "temporal_diagnostics" in obs
    assert "same_iteration_t_to_t" in obs["temporal_diagnostics"]
    assert "same_iteration_t_to_t" not in obs["negative_controls"]
    suites = obs["regression_suites"]
    assert suites["planted_signal_recovery"]["ok"] is True
    assert suites["null_signal"]["ok"] is True
    planted = synthesize_observational_records(plant_signal=True)
    null = synthesize_observational_records(plant_signal=False, seed=1)
    assert planted["planted_signal"] is True
    assert null["planted_signal"] is False


def test_holm_and_claim_boundaries() -> None:
    multi = holm_bonferroni([True, False, True], family_size=3)
    assert multi["n_rejected_unadjusted"] == 2
    assert CLAIM_BOUNDARIES["observational_only"] is True
    assert ACCEPTANCE["observational_association"][
        "null_association_is_valid_scientific_result"
    ]


def test_envelope_combined_maximum() -> None:
    env = projected_resource_envelope()
    assert env["combined_maximum_usd"] == 6.5
    assert env["paid_execution_authorized"] is False
    assert env["extraction_gpu"]["projected_usd"]["conservative_envelope_usd"] >= 4.0


def test_auth_refuses_without_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PAID_EXECUTE_ENV, raising=False)
    assert paid_gpu_extraction_permitted() is False
    auth = build_auth_payload(
        git_commit_sha="a" * 40,
        run_id="test-run",
        paid_execution_authorized=True,
    )
    with pytest.raises(PreflightError):
        verify_worker_authorization(auth)


def test_authorized_branch_isolated_mocked(tmp_path: Path) -> None:
    result = run_authorized_branch_isolated(
        root=repo_root(),
        tmp_output=tmp_path / "isolated",
        n_bootstrap=32,
    )
    assert result["ok"] is True
    assert result["contacted_modal"] is False
    assert result["mock_extraction"]["ok"] is True
    assert result["mock_analysis"]["ok"] is True
    assert PAID_EXECUTE_ENV not in os.environ
    assert CPU_ANALYSIS_EXECUTE_ENV not in os.environ


def test_mock_modal_gpu_cpu_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import routerinterp.representations.t012.authorization as auth_mod
    import routerinterp.representations.t012.spec as spec_mod

    monkeypatch.setattr(spec_mod, "GPU_ROUTING_EXTRACTION_AUTHORIZED", True)
    monkeypatch.setattr(spec_mod, "CPU_ROUTING_ANALYSIS_AUTHORIZED", True)
    monkeypatch.setattr(spec_mod, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(auth_mod, "GPU_ROUTING_EXTRACTION_AUTHORIZED", True)
    monkeypatch.setattr(auth_mod, "CPU_ROUTING_ANALYSIS_AUTHORIZED", True)
    monkeypatch.setattr(auth_mod, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setenv(PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(CPU_ANALYSIS_EXECUTE_ENV, "1")

    backend = MockModalBackend()
    from routerinterp.representations.t011_r2.pilot_catalog import (
        load_pilot_extraction_rows,
    )
    from routerinterp.representations.t012.execute_modal import build_gpu_payload

    rows = load_pilot_extraction_rows(repo_root())[:4]
    payload = build_gpu_payload(
        git_commit_sha="b" * 40,
        records=rows,
        output_remote="t012/mock",
    )
    # Point output to tmp
    payload["output_dir"] = str(tmp_path / "gpu_out")
    launch = backend.launch_gpu(payload)
    assert launch["mocked"] is True
    poll = backend.poll_call(launch["function_call_id"])
    assert poll["status"] == "success"
    stop = backend.stop_app(launch["app_id"])
    assert stop["verified"] is True
    assert backend.contacted_modal is False


def test_protocol_archive_and_gates(tmp_path: Path) -> None:
    protocol = archive_protocol_before_analysis(tmp_path / "protocol")
    assert protocol["archived_before_genuine_analysis"] is True
    assert (tmp_path / "protocol" / "PROTOCOL_ARCHIVED.md").is_file()
    # Ephemeral evidence dir — never rewrite committed production gates.
    report = build_production_gates_report(
        root=repo_root(), evidence_dir=tmp_path / "gates_evidence"
    )
    assert report["ok"] is True
    assert report["protocol_archived"] is True
    assert report["authorized_branch_isolated"]["contacted_modal"] is False
    # Committed production gates are immutable after first write.
    frozen = build_production_gates_report(root=repo_root())
    assert frozen.get("overwrite_refused") is True
