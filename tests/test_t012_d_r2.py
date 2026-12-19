"""T012-D-R2 closeout tests ($0 until authorized Modal run)."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.datasets.paths import repo_root
from routerinterp.representations.t012.calibration_d import (
    REQUIRED_CALIBRATION_SCENARIOS,
    run_calibration_suite,
    write_calibration_acceptance,
)
from routerinterp.representations.t012.execute_t012_d_r2 import (
    READINESS_BASELINE,
    archive_calibration_failure,
    run_t012_d_r2_prep,
)
from routerinterp.representations.t012.readiness_d import (
    calibration_acceptance_satisfied,
    justify_resource_envelope,
    seal_calibration_artifacts,
    verify_routing_input_provenance,
)
from routerinterp.representations.t012.spec_d import (
    AMENDMENT_ID,
    CALIBRATION_AUTHORIZED,
    CPU_ANALYSIS_AUTHORIZED,
    GPU_REEXTRACTION_AUTHORIZED,
    PAID_EXECUTION_AUTHORIZED,
    STATISTICAL_AMENDMENT,
)


def test_baseline_auth_and_amendment() -> None:
    assert READINESS_BASELINE.startswith("2eb9cb9")
    assert PAID_EXECUTION_AUTHORIZED is False
    assert CALIBRATION_AUTHORIZED is False
    assert CPU_ANALYSIS_AUTHORIZED is False
    assert GPU_REEXTRACTION_AUTHORIZED is False
    assert STATISTICAL_AMENDMENT["id"] == AMENDMENT_ID
    assert STATISTICAL_AMENDMENT["exploratory"] is True


def test_mc_bounded_checks_cover_all_scenarios() -> None:
    suite = run_calibration_suite(
        mode="unit", n_sims=2, n_resamples=16, n_family_reps=1
    )
    assert set(REQUIRED_CALIBRATION_SCENARIOS) <= set(suite["scenarios"])
    assert "mc_bounds" in suite
    assert "hetero_autocorr_control" in suite["checks"]
    assert suite["checks"]["all_required_scenarios_present"] is True
    assert suite["declares_calibration_success"] is False
    assert suite["hypothesis_family_unchanged"] is True


def test_acceptance_requires_all_scenarios_and_seal(tmp_path: Path) -> None:
    suite = run_calibration_suite(
        mode="unit", n_sims=2, n_resamples=16, n_family_reps=1
    )
    # Force a modal-style declare for seal wiring only.
    forced = {
        **suite,
        "declares_calibration_success": True,
        "scientific_checks_passed": True,
        "checks": {k: True for k in suite["checks"]},
        "missing_scenarios": [],
    }
    cal_dir = tmp_path / "cal"
    cal_dir.mkdir()
    (cal_dir / "calibration.json").write_text("{}", encoding="utf-8")
    seal = seal_calibration_artifacts(
        retrieved_dir=cal_dir, git_commit_sha="a" * 40
    )
    prov = verify_routing_input_provenance(root=repo_root())
    acc = write_calibration_acceptance(
        cal_dir / "acceptance.json",
        suite_result=forced,
        git_commit_sha="a" * 40,
        artifact_seal=seal,
        routing_provenance=prov,
    )
    assert acc["accepted"] is True
    assert acc["all_required_scenarios_enforced"] is True
    # Copy to canonical path via monkeypatch in consumer tests; here check fields.
    assert acc["artifact_seal"]["ok"] is True
    assert acc["routing_provenance"]["ok"] is True


def test_acceptance_rejects_incomplete_checks(tmp_path: Path) -> None:
    suite = run_calibration_suite(
        mode="unit", n_sims=2, n_resamples=16, n_family_reps=1
    )
    incomplete = {
        **suite,
        "declares_calibration_success": True,
        "scientific_checks_passed": True,
        "checks": {"pure_null_type_I": True},  # incomplete family
        "missing_scenarios": ["planted_association"],
    }
    acc = write_calibration_acceptance(
        tmp_path / "acceptance.json",
        suite_result=incomplete,
        git_commit_sha="b" * 40,
    )
    assert acc["accepted"] is False


def test_production_envelope_reconcile() -> None:
    env = justify_resource_envelope(n_bench_iters=1, production_size=True)
    assert env["ok"] is True
    assert env["reconciled"] is True
    assert env["benchmark"]["production_size"] is True
    assert env["combined_envelope_usd"] == 7.0


def test_provenance_and_failure_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import routerinterp.representations.t012.execute_t012_d_r2 as r2

    monkeypatch.setattr(r2, "correction_dir", lambda _root=None: tmp_path / "t012_d")
    prov = verify_routing_input_provenance(root=repo_root())
    assert prov["ok"] is True
    fail = archive_calibration_failure(
        root=repo_root(), reason="unit_test_failure_archive"
    )
    assert fail["failed"] is True
    assert fail["no_retry"] is True


def test_r2_prep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import routerinterp.representations.t012.execute_t012_d_r2 as r2

    corr = tmp_path / "t012_d"
    corr.mkdir()
    monkeypatch.setattr(r2, "correction_dir", lambda _root=None: corr)
    summary = run_t012_d_r2_prep(root=repo_root())
    assert summary["ok"] is True
    assert summary["prep_spend_usd"] == 0.0
    assert summary["unresolved_findings"] == []
    assert (corr / "r2_closeout" / "REPORT.md").is_file()


def test_disk_acceptance_gate_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import routerinterp.representations.t012.readiness_d as ready

    monkeypatch.setattr(ready, "correction_dir", lambda _root=None: tmp_path)
    path = tmp_path / "modal_cpu_calibration" / "acceptance.json"
    from routerinterp.representations.t012.calibration_d import (
        REQUIRED_ACCEPTANCE_CHECKS,
    )

    write_calibration_acceptance(
        path,
        suite_result={
            "declares_calibration_success": True,
            "scientific_checks_passed": True,
            "checks": {k: True for k in REQUIRED_ACCEPTANCE_CHECKS},
            "missing_scenarios": [],
            "scenarios": {k: {} for k in REQUIRED_CALIBRATION_SCENARIOS},
        },
        git_commit_sha="c" * 40,
        artifact_seal={"ok": True},
        routing_provenance={"ok": True},
    )
    assert calibration_acceptance_satisfied(repo_root()) is True
