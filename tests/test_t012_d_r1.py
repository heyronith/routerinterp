"""T012-D-R1 readiness tests ($0; no paid Modal)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t012.authorization_d import (
    REQUIRE_CALIBRATION_ACCEPTANCE_FOR_ANALYSIS,
    build_auth_payload,
    cpu_analysis_permitted,
    verify_worker_authorization,
)
from routerinterp.representations.t012.calibration_d import (
    run_calibration_suite,
    write_calibration_acceptance,
)
from routerinterp.representations.t012.execute_modal_d import (
    launch_calibration_live,
    launch_cpu_analysis_live,
    recover_monitor_from_launch_state,
    retrieve_and_seal,
)
from routerinterp.representations.t012.execute_t012_d_r1 import (
    run_t012_d_r1_prep,
    verify_leverage_balanced_not_inconclusive,
)
from routerinterp.representations.t012.mock_modal_d import MockModalBackendD
from routerinterp.representations.t012.rank_regression import (
    MAX_CLUSTER_LEVERAGE_SHARE,
    cluster_robust_se_focus,
    ols_focus_coefficient,
)
from routerinterp.representations.t012.readiness_d import (
    READINESS_BASELINE,
    justify_resource_envelope,
    reserve_t012_d_launch,
    verify_green_ci_at_sha,
)
from routerinterp.representations.t012.spec_d import (
    CALIBRATION_AUTHORIZED,
    CALIBRATION_RUN_ID,
    CPU_ANALYSIS_AUTHORIZED,
    N_NULL_RESAMPLES_TARGET,
    PAID_EXECUTION_AUTHORIZED,
    ROUTING_ANALYSIS_RUN_ID,
)


def test_leverage_balanced_design_conclusive() -> None:
    result = verify_leverage_balanced_not_inconclusive()
    assert result["ok"] is True
    assert result["unreliable_inference"] is False
    assert result["max_cluster_leverage_share"] < MAX_CLUSTER_LEVERAGE_SHARE
    # Absolute tr(H_c) would exceed 0.5; share-based measure must not.
    rng = np.random.Generator(np.random.PCG64(1))
    n_topics, n_per = 15, 8
    n = n_topics * n_per
    x = rng.normal(size=n)
    xn = rng.normal(size=(n, 8))
    y = x + 0.1 * rng.normal(size=n)
    clusters = np.asarray([f"t{i // n_per}" for i in range(n)])
    full = ols_focus_coefficient(y, x, xn)
    se = cluster_robust_se_focus(
        design=full["design"],
        residuals=full["residuals"],
        clusters=clusters,
        focus_col=1,
    )
    assert se["max_cluster_leverage"] > 0.5
    assert se["unreliable_inference"] is False


def test_calibration_suite_scenarios_present() -> None:
    suite = run_calibration_suite(
        mode="unit", n_sims=3, n_resamples=24, n_family_reps=1
    )
    assert suite["ok"] is True
    assert suite["declares_calibration_success"] is False
    for key in (
        "pure_null",
        "planted_association",
        "off_contrast_signal",
        "topic_confound",
        "depth_confound",
        "lexical_confound",
        "previous_routing_confound",
        "autocorr_heteroskedasticity_hetero_topic",
        "all_null_nine_test_family",
        "mixed_null_nine_test_family",
        "missing_duplicate_corrupted_nonfinite_inputs",
    ):
        assert key in suite["scenarios"]
    assert "reject_rate_mc_se" in suite["scenarios"]["pure_null"]
    assert "fwer_mc_se" in suite["scenarios"]["all_null_nine_test_family"]
    assert suite["hypothesis_family_unchanged"] is True


def test_analysis_requires_calibration_acceptance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert REQUIRE_CALIBRATION_ACCEPTANCE_FOR_ANALYSIS is True
    import routerinterp.representations.t012.authorization_d as auth_d
    import routerinterp.representations.t012.execute_modal_d as modal_d
    import routerinterp.representations.t012.readiness_d as ready

    monkeypatch.setattr(auth_d, "CPU_ANALYSIS_AUTHORIZED", True)
    monkeypatch.setattr(auth_d, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setenv("T012_D_PAID_EXECUTE", "1")
    monkeypatch.setenv("T012_D_CPU_ANALYSIS_EXECUTE", "1")
    corr = tmp_path / "t012_d"
    corr.mkdir()
    monkeypatch.setattr(modal_d, "correction_dir", lambda _root=None: corr)
    monkeypatch.setattr(ready, "correction_dir", lambda _root=None: corr)
    assert cpu_analysis_permitted(root=repo_root()) is False

    # With acceptance override, permitted.
    assert (
        cpu_analysis_permitted(
            acceptance_override={
                "accepted": True,
                "declares_calibration_success": True,
            }
        )
        is True
    )


def test_modal_lifecycle_with_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import routerinterp.execution.approvals as approvals
    import routerinterp.representations.t012.authorization_d as auth_d
    import routerinterp.representations.t012.execute_modal_d as modal_d
    import routerinterp.representations.t012.readiness_d as ready

    ledger = tmp_path / "ledger.json"
    approvals.Ledger(reserved={}, consumed={}, source_path=ledger).save()
    monkeypatch.setattr(approvals, "ledger_path", lambda: ledger)
    monkeypatch.setattr(ready, "ledger_path", lambda: ledger)

    monkeypatch.setattr(auth_d, "CALIBRATION_AUTHORIZED", True)
    monkeypatch.setattr(auth_d, "PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(auth_d, "CPU_ANALYSIS_AUTHORIZED", True)
    monkeypatch.setenv("T012_D_PAID_EXECUTE", "1")
    monkeypatch.setenv("T012_D_CALIBRATION_EXECUTE", "1")
    monkeypatch.setenv("T012_D_CPU_ANALYSIS_EXECUTE", "1")

    corr = tmp_path / "t012_d"
    corr.mkdir()
    monkeypatch.setattr(modal_d, "correction_dir", lambda _root=None: corr)
    monkeypatch.setattr(ready, "correction_dir", lambda _root=None: corr)

    backend = MockModalBackendD()
    mock_ci = {
        "ok": True,
        "conclusion": "success",
        "url": "https://example.test/ci",
    }
    cal = launch_calibration_live(
        root=repo_root(),
        backend=backend,
        allow_dirty=True,
        allow_mock_ci=True,
        mock_ci=mock_ci,
    )
    assert cal["ok"] is True
    assert cal["ci"]["ok"] is True
    assert CALIBRATION_RUN_ID in json.loads(ledger.read_text())["reserved"]

    mon = recover_monitor_from_launch_state(
        launch_state_path=corr / "modal_cpu_calibration" / "launch_state.json",
        backend=backend,
    )
    assert mon["ok"] is True
    retrieved = corr / "modal_cpu_calibration" / "retrieved"
    retrieve_and_seal(
        backend=backend,
        remote="mock-cal",
        retrieved_dir=retrieved,
        git_commit_sha=cal["state"]["git_commit_sha"],
        billing=mon.get("billing"),
        calibration=True,
    )
    # Seal a synthetic acceptance so analysis gate opens.
    from routerinterp.representations.t012.calibration_d import (
        REQUIRED_ACCEPTANCE_CHECKS,
        REQUIRED_CALIBRATION_SCENARIOS,
    )

    write_calibration_acceptance(
        corr / "modal_cpu_calibration" / "acceptance.json",
        suite_result={
            "declares_calibration_success": True,
            "scientific_checks_passed": True,
            "suite": "modal_full",
            "checks": {k: True for k in REQUIRED_ACCEPTANCE_CHECKS},
            "missing_scenarios": [],
            "scenarios": {k: {} for k in REQUIRED_CALIBRATION_SCENARIOS},
        },
        git_commit_sha=cal["state"]["git_commit_sha"],
        artifact_seal={"ok": True},
        routing_provenance={"ok": True},
    )

    # Analysis launch still needs full payload builders; stub payload path via mock
    # by writing acceptance and monkeypatching build to avoid 120-file integrity.
    def _fake_payload(*, git_commit_sha: str, root=None, **_k):
        auth = build_auth_payload(
            git_commit_sha=git_commit_sha,
            run_id=ROUTING_ANALYSIS_RUN_ID,
            calibration=False,
        )
        return {
            **auth,
            "routing_dir": "/tmp/mock",
            "activations_dir": "/tmp/mock",
            "output_dir": "/tmp/mock_out",
            "n_null_resamples": N_NULL_RESAMPLES_TARGET,
            "texts": {"r0": "x"},
            "calibration_acceptance": {
                "accepted": True,
                "declares_calibration_success": True,
            },
            "committed_manifest": {
                "n_records": 1,
                "record_ids": ["r0"],
                "records": {},
            },
        }

    monkeypatch.setattr(modal_d, "build_cpu_analysis_payload", _fake_payload)
    launched = launch_cpu_analysis_live(
        root=repo_root(),
        backend=backend,
        allow_dirty=True,
        allow_mock_ci=True,
        mock_ci=mock_ci,
    )
    assert launched["ok"] is True
    assert launched["state"]["reservation"]["reserved_usd"] > 0
    assert ROUTING_ANALYSIS_RUN_ID in json.loads(ledger.read_text())["reserved"]


def test_ci_gate_and_envelope() -> None:
    ci = verify_green_ci_at_sha(
        "a" * 40,
        allow_mock=True,
        mock_result={"ok": True, "conclusion": "success", "url": "u"},
    )
    assert ci["ok"] is True
    env = justify_resource_envelope(n_bench_iters=1)
    assert env["ok"] is True
    assert env["combined_envelope_usd"] == 7.0
    assert "justification" in env


def test_auth_flags_gpu_off() -> None:
    from routerinterp.representations.t012.spec_d import GPU_REEXTRACTION_AUTHORIZED

    assert GPU_REEXTRACTION_AUTHORIZED is False
    assert READINESS_BASELINE.startswith("30e87bc")
    # Paid CPU flags may be True only during authorized T012-D-R2 execution.
    _ = (CPU_ANALYSIS_AUTHORIZED, PAID_EXECUTION_AUTHORIZED, CALIBRATION_AUTHORIZED)


def test_worker_auth_requires_acceptance(monkeypatch: pytest.MonkeyPatch) -> None:
    import routerinterp.representations.t012.authorization_d as auth_d

    monkeypatch.setattr(auth_d, "CPU_ANALYSIS_AUTHORIZED", True)
    monkeypatch.setattr(auth_d, "PAID_EXECUTION_AUTHORIZED", True)
    sha = "b" * 40
    auth = build_auth_payload(
        git_commit_sha=sha, run_id=ROUTING_ANALYSIS_RUN_ID, calibration=False
    )
    with pytest.raises(PreflightError):
        verify_worker_authorization({**auth, "paid_execution_authorized": True})
    verify_worker_authorization(
        {
            **auth,
            "paid_execution_authorized": True,
            "calibration_acceptance": {
                "accepted": True,
                "declares_calibration_success": True,
            },
        }
    )


def test_r1_prep_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import routerinterp.representations.t012.execute_t012_d_r1 as prep

    corr = tmp_path / "t012_d"
    corr.mkdir()
    monkeypatch.setattr(prep, "correction_dir", lambda _root=None: corr)
    summary = run_t012_d_r1_prep(root=repo_root())
    assert summary["ok"] is True
    assert summary["prep_spend_usd"] == 0.0
    assert summary["paid_refused"] is True
    assert (corr / "r1_readiness" / "REPORT.md").is_file()
    assert (corr / "r1_readiness" / "resource_envelope_justification.json").is_file()
    assert summary["unresolved_findings"] == []


def test_manifest_falls_back_when_activations_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import routerinterp.representations.t012.integrity_d as integ

    real_is_file = Path.is_file

    def _is_file(self: Path) -> bool:  # noqa: N802
        if self.suffix == ".npy" and "activations" in str(self):
            return False
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", _is_file)
    manifest = integ.build_routing_activation_manifest(repo_root())
    assert manifest["ok"] is True
    assert manifest.get("loaded_from_committed_prep_manifest") is True
    assert manifest["n_records"] == 120


def test_reserve_duplicate_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import routerinterp.execution.approvals as approvals
    import routerinterp.representations.t012.readiness_d as ready

    ledger = tmp_path / "ledger.json"
    approvals.Ledger(reserved={}, consumed={}, source_path=ledger).save()
    monkeypatch.setattr(ready, "ledger_path", lambda: ledger)
    reserve_t012_d_launch(run_id="run-a", amount_usd=1.0)
    with pytest.raises(PreflightError):
        reserve_t012_d_launch(run_id="run-a", amount_usd=1.0)
