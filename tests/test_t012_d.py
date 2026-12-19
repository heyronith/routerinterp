"""T012-D remediation tests ($0; no Modal paid execution)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.contrasts import contrast_mask_and_labels
from routerinterp.representations.t012.authorization_d import (
    cpu_analysis_permitted,
    verify_worker_authorization,
)
from routerinterp.representations.t012.calibration_d import run_calibration_smoke
from routerinterp.representations.t012.controls_d import semantic_orthogonal_to_affect
from routerinterp.representations.t012.execute_t012_d import (
    refuse_paid_execution,
    run_authorized_branch_isolated_mocked,
    run_t012_d_prep,
    synthesize_smoke_inputs,
)
from routerinterp.representations.t012.inference_d import (
    monte_carlo_p,
    null_restricted_wild_cluster_bootstrap_t,
    primary_multiplicity,
    stream_seed,
)
from routerinterp.representations.t012.integrity_d import (
    corrected_expenditure_attribution,
    verify_protocol_chronology_d,
    verify_seals_and_claims,
)
from routerinterp.representations.t012.rank_regression import (
    fit_adjusted_rank_regression,
    tie_aware_ranks_within_groups,
)
from routerinterp.representations.t012.sample_d import assert_contrast_sample
from routerinterp.representations.t012.spec_d import (
    BASELINE,
    CPU_ANALYSIS_AUTHORIZED,
    EXPECTED_N_RECORDS,
    N_PRIMARY_TESTS,
    PAID_EXECUTION_AUTHORIZED,
    PROTOCOL_AUTHORITATIVE_COMMIT,
    STATISTICAL_AMENDMENT,
    T012_B_ATTRIBUTABLE_USD,
    TASK_ID,
)


def test_pins_and_auth_off() -> None:
    assert TASK_ID == "T012-D"
    assert BASELINE == "45455d89bbf69eccc61e949a8c04e3d4fd4645b5"
    assert PROTOCOL_AUTHORITATIVE_COMMIT.startswith("b9457e3")
    assert N_PRIMARY_TESTS == 9
    assert STATISTICAL_AMENDMENT["exploratory"] is True
    from routerinterp.representations.t012.spec_d import (
        CALIBRATION_AUTHORIZED,
        GPU_REEXTRACTION_AUTHORIZED,
    )

    assert GPU_REEXTRACTION_AUTHORIZED is False
    assert CPU_ANALYSIS_AUTHORIZED is False
    assert PAID_EXECUTION_AUTHORIZED is False
    assert CALIBRATION_AUTHORIZED is False
    assert cpu_analysis_permitted() is False
    assert abs(T012_B_ATTRIBUTABLE_USD - 0.138474) < 1e-9


def test_contrast_masks_required() -> None:
    cats = (
        ["desperation"] * 30
        + ["relaxation"] * 30
        + ["calmness"] * 30
        + ["frustration"] * 30
    )
    topics = [f"topic_{i % 15}" for i in range(120)]
    ids = [f"r{i}" for i in range(120)]
    for contrast, expected in EXPECTED_N_RECORDS.items():
        sample = assert_contrast_sample(
            contrast=contrast,
            categories=cats,
            topics=topics,
            record_ids=ids,
        )
        assert sample["n_records"] == expected
        mask, _ = contrast_mask_and_labels(cats, contrast)
        assert int(mask.sum()) == expected


def test_stream_seed_stable_and_distinct() -> None:
    a = stream_seed("c/layer8", "wild_cluster_t")
    b = stream_seed("c/layer8", "wild_cluster_t")
    c = stream_seed("c/layer9", "wild_cluster_t")
    assert a == b
    assert a != c


def test_wild_cluster_and_holm() -> None:
    rng = np.random.Generator(np.random.PCG64(0))
    n = 80
    x = rng.normal(size=n)
    y = 0.8 * x + 0.1 * rng.normal(size=n)
    topics = np.asarray([f"t{i % 10}" for i in range(n)])
    xn = rng.normal(size=(n, 2))
    inf = null_restricted_wild_cluster_bootstrap_t(
        y=y,
        x_focus=x,
        x_nuisance=xn,
        clusters=topics,
        n_resamples=200,
        seed=1,
        allow_test_resamples=True,
    )
    assert inf.get("pseudo_p") is False
    assert (inf.get("bootstrap_p") is not None) or bool(inf.get("inconclusive"))
    multi = primary_multiplicity(
        [0.001] + [0.5] * 8, inconclusive_flags=[False] * 9
    )
    assert multi["n_rejected_holm"] >= 1
    # inconclusive cannot reject
    multi_i = primary_multiplicity(
        [0.001] + [0.5] * 8, inconclusive_flags=[True] + [False] * 8
    )
    assert multi_i["n_rejected_holm"] == 0
    assert monte_carlo_p(0, 10) == pytest.approx(1 / 11)


def test_rank_regression_and_semantic_orthogonal() -> None:
    rng = np.random.Generator(np.random.PCG64(2))
    # 10 topics × 4 records × 7 t => multiple obs per topic×t cell
    n_topics, n_per, n_t = 10, 4, 7
    n = n_topics * n_per * n_t
    topics = []
    t_index = []
    for ti in range(n_topics):
        for _ri in range(n_per):
            for t in range(n_t):
                topics.append(f"t{ti}")
                t_index.append(t)
    t_index = np.asarray(t_index, dtype=np.int64)
    x = rng.normal(size=n)
    y = x + rng.normal(size=n) * 0.2
    pcs = rng.normal(size=(n, 2))
    fit = fit_adjusted_rank_regression(
        y_raw=y,
        x_raw=x,
        t_index=t_index,
        topics=topics,
        lexical_pcs=pcs,
        y_prev=rng.normal(size=n),
        allow_nuisance_column_drop=True,
    )
    assert fit["ok"] is True
    ranks = tie_aware_ranks_within_groups(
        np.array([1.0, 1.0, 2.0]), np.array([0, 0, 0])
    )
    assert ranks[0] == ranks[1]
    affect = [rng.normal(size=16) for _ in range(3)]
    for i, a in enumerate(affect):
        affect[i] = a / np.linalg.norm(a)
    acts = rng.normal(size=(40, 16))
    sem = semantic_orthogonal_to_affect(acts, affect, n_directions=4)
    assert sem["max_abs_cos_to_affect"] < 0.25


def test_texts_fail_closed_and_auth_refuse(monkeypatch: pytest.MonkeyPatch) -> None:
    from routerinterp.representations.t012.analysis_d import (
        analyze_t012_d_observational,
    )

    inputs = synthesize_smoke_inputs(n_records=24, n_topics=6)
    with pytest.raises(PreflightError):
        analyze_t012_d_observational(
            records=inputs["records"],
            activations=inputs["activations"],
            directions=inputs["directions"],
            topics=inputs["topics"],
            categories=inputs["categories"],
            texts={},
            n_null_resamples=32,
            allow_test_resamples=True,
        )
    refuse = refuse_paid_execution()
    assert refuse["refused"] is True
    auth = {
        "paid_execution_authorized": True,
        "git_commit_sha": "a" * 40,
        "run_id": "x",
        "auth_token": "bad",
    }
    with pytest.raises(PreflightError):
        verify_worker_authorization(auth)


def test_integrity_chronology_seals_billing() -> None:
    chron = verify_protocol_chronology_d(repo_root())
    assert chron["ok"] is True
    assert chron["protocol_before_launch"] is True
    seals = verify_seals_and_claims(repo_root())
    assert seals["original_modal_analyze"]["holm_rejected_any_layer"] is False
    assert seals["original_modal_analyze"]["post_hoc_refetch"] is True
    assert seals["patched_artifacts"]["routing_analysis/retrieved/analyze.json"][
        "post_hoc_modified"
    ]
    exp = corrected_expenditure_attribution(repo_root())
    assert exp["ok"] is True
    assert exp["corrected_t012_b_attributable_usd"] == pytest.approx(0.138474)


def test_calibration_smoke_and_isolated(tmp_path: Path) -> None:
    cal = run_calibration_smoke(n_sims=4, n_resamples=32)
    assert cal["ok"] is True
    assert cal["declares_calibration_success"] is False
    assert cal["input_corruption_guards"]["non_finite"]["ok"] is True
    isolated = run_authorized_branch_isolated_mocked(tmp_path / "iso")
    assert isolated["ok"] is True
    assert isolated["contacted_modal"] is False
    assert isolated["n_primary_tests"] == N_PRIMARY_TESTS


def test_prep_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import routerinterp.representations.t012.execute_t012_d as exec_mod

    tmp_corr = tmp_path / "t012_d"
    tmp_corr.mkdir()
    monkeypatch.setattr(exec_mod, "correction_dir", lambda _root=None: tmp_corr)
    # supersession writes next to production — allow real path
    summary = run_t012_d_prep(root=repo_root())
    assert summary["ok"] is True
    assert summary["paid_refused"] is True
    assert summary["exploratory"] is True
    assert (tmp_corr / "prep" / "amendment" / "STATISTICAL_AMENDMENT.md").is_file()
    assert (tmp_corr / "prep" / "F1_F11_REMEDIATION_MATRIX.md").is_file()
    # supersession notice beside production REPORT
    notice = (
        repo_root()
        / "execution_records"
        / "t012"
        / "production"
        / "T012_B_ASSOCIATION_CLAIM_SUPERSEDED.md"
    )
    assert notice.is_file()


def test_modal_d_lifecycle_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import routerinterp.execution.approvals as approvals
    import routerinterp.representations.t012.authorization_d as auth_d
    import routerinterp.representations.t012.execute_modal_d as modal_d
    import routerinterp.representations.t012.readiness_d as ready
    from routerinterp.representations.t012.calibration_d import (
        write_calibration_acceptance,
    )
    from routerinterp.representations.t012.mock_modal_d import MockModalBackendD

    ledger = tmp_path / "ledger.json"
    approvals.Ledger(reserved={}, consumed={}, source_path=ledger).save()
    monkeypatch.setattr(approvals, "ledger_path", lambda: ledger)
    monkeypatch.setattr(ready, "ledger_path", lambda: ledger)

    monkeypatch.setenv("T012_D_PAID_EXECUTE", "1")
    monkeypatch.setenv("T012_D_CPU_ANALYSIS_EXECUTE", "1")
    monkeypatch.setattr(auth_d, "CPU_ANALYSIS_AUTHORIZED", True)
    monkeypatch.setattr(auth_d, "PAID_EXECUTION_AUTHORIZED", True)

    corr = tmp_path / "t012_d"
    corr.mkdir()
    monkeypatch.setattr(modal_d, "correction_dir", lambda _root=None: corr)
    monkeypatch.setattr(ready, "correction_dir", lambda _root=None: corr)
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
        git_commit_sha="c" * 40,
        artifact_seal={"ok": True},
        routing_provenance={"ok": True},
    )

    def _fake_payload(*, git_commit_sha: str, root=None, **_k):
        from routerinterp.representations.t012.authorization_d import build_auth_payload
        from routerinterp.representations.t012.spec_d import (
            N_NULL_RESAMPLES_TARGET,
            ROUTING_ANALYSIS_RUN_ID,
        )

        auth = build_auth_payload(
            git_commit_sha=git_commit_sha,
            run_id=ROUTING_ANALYSIS_RUN_ID,
            calibration=False,
        )
        return {
            **auth,
            "n_null_resamples": N_NULL_RESAMPLES_TARGET,
            "calibration_acceptance": {
                "accepted": True,
                "declares_calibration_success": True,
            },
        }

    monkeypatch.setattr(modal_d, "build_cpu_analysis_payload", _fake_payload)
    backend = MockModalBackendD()
    launched = modal_d.launch_cpu_analysis_live(
        root=repo_root(),
        backend=backend,
        allow_dirty=True,
        allow_mock_ci=True,
        mock_ci={"ok": True, "conclusion": "success", "url": "u"},
    )
    assert launched["ok"] is True
    assert backend.contacted_modal is False
    state_path = corr / "modal_cpu_analysis" / "launch_state.json"
    assert state_path.is_file()

    mon = modal_d.recover_monitor_from_launch_state(
        launch_state_path=state_path, backend=backend
    )
    assert mon.get("ok") is True or mon.get("status") == "success" or "billing" in mon

    retrieved = corr / "modal_cpu_analysis" / "retrieved"
    backend.retrieve("mock", retrieved)
    seal = modal_d.seal_analysis_artifacts(
        retrieved_dir=retrieved,
        git_commit_sha=launched["state"]["git_commit_sha"],
        billing=mon.get("billing"),
    )
    assert seal["ok"] is True
    assert seal["post_hoc_refetch"] is False
    assert (retrieved / "artifact_seal.json").is_file()

    monkeypatch.setattr(auth_d, "CPU_ANALYSIS_AUTHORIZED", False)
    with pytest.raises(PreflightError):
        modal_d.launch_cpu_analysis_live(
            root=repo_root(),
            backend=backend,
            allow_dirty=True,
            allow_mock_ci=True,
            mock_ci={"ok": True, "conclusion": "success"},
        )
