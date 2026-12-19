"""T011-R2-D: R2-F1–F5 closeout/analysis remediation and CPU prep ($0)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from routerinterp.execution.approvals import Ledger
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.analysis import compare_projection_pairs
from routerinterp.representations.t011_r2.closeout import (
    append_measured_cost_to_ledger,
    assert_closeout_consistency,
    gpu_jobs_executed_from_launch,
    match_extraction_against_committed_seal,
    require_billing_for_gpu_jobs,
    verify_closeout_artifact_seals,
    write_stage_artifact,
)
from routerinterp.representations.t011_r2.command import cmd_closeout
from routerinterp.representations.t011_r2.command import main as command_main
from routerinterp.representations.t011_r2.cpu_analysis_prep import (
    build_cpu_analysis_preparation_report,
    projected_analysis_cpu_envelope,
)
from routerinterp.representations.t011_r2.expenditure import (
    archived_billing_raw_paths,
    expenditure_separation_report,
    load_archived_billing_unique,
)
from routerinterp.representations.t011_r2.spec import (
    EXECUTION_SHA_T011_R2_B,
    GPU_EXECUTION_AUTHORIZED,
    N_BOOTSTRAP,
    N_ITERATIONS,
    PAIRED_EXTRACTION_SEAL_COMMIT,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
    TASK_ID,
)


def test_task_id_and_gpu_still_disabled() -> None:
    assert TASK_ID == "T011-R2-D-R2"
    assert GPU_EXECUTION_AUTHORIZED is False
    assert PAIRED_EXTRACTION_SEAL_COMMIT.startswith("530dab1")


def _session(tmp_path: Path, sid: str, sha: str, app: str) -> dict:
    return {
        "dest": str(tmp_path / "activations" / sid),
        "integrity": {
            "execution_sha": sha,
            "binding": {
                "execution_sha": sha,
                "launch_id": app,
                "activation_hashes": {},
            },
        },
    }


def _sealed_gpu_artifacts(tmp_path: Path, *, sha: str = "abc123") -> Path:
    arts = tmp_path / "arts"
    app = "ap-test"
    acts = tmp_path / "activations"
    launch = {
        "ok": True,
        "app_id": app,
        "launch_id": app,
        "run_id": "SYNTH-closeout",
        "git_commit_sha": sha,
        "launch": {"app_id": app, "git_commit_sha": sha},
    }
    monitor = {
        "ok": True,
        "app_id": app,
        "verified_termination": True,
        "stop_evidence": {"app_id": app, "state": "STOPPED", "verified": True},
    }
    retrieve = {
        "ok": True,
        "genuine_artifacts": True,
        "synthetic": False,
        "output_root": str(acts),
        "sessions": {
            PROPOSED_SESSION_A: _session(tmp_path, PROPOSED_SESSION_A, sha, app),
            PROPOSED_SESSION_B: _session(tmp_path, PROPOSED_SESSION_B, sha, app),
        },
    }
    analyze = {
        "ok": True,
        "synthetic": False,
        "genuine_retrieved_activations": True,
        "n_bootstrap": N_BOOTSTRAP,
        "activations_root": str(acts),
        "execution_sha": sha,
        "unified_decision": "inconclusive",
    }
    for stage, payload in (
        ("launch", launch),
        ("monitor", monitor),
        ("retrieve", retrieve),
        ("analyze", analyze),
    ):
        write_stage_artifact(arts, stage, payload)
    return arts


def test_r2_f1_refuses_nested_only_app_id(tmp_path: Path) -> None:
    launch = {
        "ok": True,
        "launch": {"launch_id": "ap-SYNTH", "git_commit_sha": "s"},
    }
    assert gpu_jobs_executed_from_launch(launch) is True
    monitor = {
        "ok": True,
        "app_id": "ap-SYNTH",
        "verified_termination": True,
        "stop_evidence": {"app_id": "ap-SYNTH"},
    }
    retrieve = {
        "ok": True,
        "genuine_artifacts": True,
        "synthetic": False,
        "output_root": str(tmp_path / "a"),
        "sessions": {
            PROPOSED_SESSION_A: _session(tmp_path, PROPOSED_SESSION_A, "s", "ap-SYNTH"),
            PROPOSED_SESSION_B: _session(tmp_path, PROPOSED_SESSION_B, "s", "ap-SYNTH"),
        },
    }
    analyze = {
        "ok": True,
        "synthetic": False,
        "genuine_retrieved_activations": True,
        "n_bootstrap": N_BOOTSTRAP,
        "activations_root": str(tmp_path / "a"),
        "execution_sha": "s",
    }
    with pytest.raises(PreflightError, match="top-level app_id"):
        assert_closeout_consistency(
            launch=launch, monitor=monitor, retrieve=retrieve, analyze=analyze
        )


def test_r2_f1_refuses_launch_ok_false_with_app_id() -> None:
    launch = {"ok": False, "app_id": "ap-x", "git_commit_sha": "s"}
    assert gpu_jobs_executed_from_launch(launch) is True


def test_r2_f1_billing_rejects_inf_bool_and_wrong_app() -> None:
    with pytest.raises(PreflightError, match="finite"):
        require_billing_for_gpu_jobs(
            gpu_jobs_executed=True,
            billing={"source": "x", "measured_usd": "inf", "app_id": "ap-x"},
            launch_app_id="ap-x",
        )
    with pytest.raises(PreflightError, match="boolean"):
        require_billing_for_gpu_jobs(
            gpu_jobs_executed=True,
            billing={"source": "x", "measured_usd": True, "app_id": "ap-x"},
            launch_app_id="ap-x",
        )
    with pytest.raises(PreflightError, match="does not match"):
        require_billing_for_gpu_jobs(
            gpu_jobs_executed=True,
            billing={"source": "x", "measured_usd": 0.1, "app_id": "ap-OTHER"},
            launch_app_id="ap-x",
        )


def test_r2_f1_cli_refuses_synthetic_analyze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arts = _sealed_gpu_artifacts(tmp_path)
    analyze = json.loads((arts / "analyze.json").read_text())
    analyze["synthetic"] = True
    analyze["genuine_retrieved_activations"] = False
    write_stage_artifact(arts, "analyze", analyze)
    billing = tmp_path / "b.json"
    billing.write_text(
        json.dumps({"source": "t", "measured_usd": 0.1, "app_id": "ap-test"}) + "\n"
    )
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.command.require_verified_git_sha",
        lambda allow_dirty=False: ("deadbeef", "clean"),
    )
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(tmp_path / "ledger.json"))
    Ledger(reserved={}, consumed={}).save(tmp_path / "ledger.json")
    with pytest.raises(PreflightError, match="synthetic|consistency"):
        command_main(
            [
                "closeout",
                "--artifact-dir",
                str(arts),
                "--billing-json",
                str(billing),
            ]
        )


def test_r2_f2_committed_seal_matches_archive() -> None:
    from routerinterp.datasets.paths import repo_root

    pe = (
        repo_root()
        / "execution_records"
        / "t011_r2"
        / "paired_extraction"
    )
    report = match_extraction_against_committed_seal(pe)
    assert report["matched"] is True
    assert report["commit"].startswith("530dab1")


def test_r2_f2_analyze_seal_required_for_historical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from routerinterp.datasets.paths import repo_root

    pe = repo_root() / "execution_records/t011_r2/paired_extraction"
    arts = tmp_path / "arts"
    arts.mkdir()
    for name in ("launch.json", "monitor.json", "retrieve.json"):
        shutil.copyfile(pe / name, arts / name)
    # Missing analyze artifact/seal → refuse
    with pytest.raises(PreflightError, match="analyze.json|stage_hashes"):
        verify_closeout_artifact_seals(arts)
    retrieve = json.loads((arts / "retrieve.json").read_text())
    analyze = {
        "ok": True,
        "synthetic": False,
        "genuine_retrieved_activations": True,
        "n_bootstrap": N_BOOTSTRAP,
        "activations_root": retrieve.get("dest_root"),
        "execution_sha": EXECUTION_SHA_T011_R2_B,
        "unified_decision": "inconclusive",
    }
    write_stage_artifact(arts, "analyze", analyze)
    seals = verify_closeout_artifact_seals(arts)
    assert seals["mode"] == "git_committed_extraction_plus_runtime_analyze"
    assert seals["ok"] is True


def test_r2_f3_expenditure_includes_post_run() -> None:
    paths = archived_billing_raw_paths()
    assert any(p.name.endswith("post_run.json") for p in paths)
    unique = load_archived_billing_unique()
    report = expenditure_separation_report(billing_unique=unique)
    assert report["t011_r2_attributable_usd"]["already_spent_usd"] == pytest.approx(
        0.238578
    )
    assert report["t011_family_attributable_usd"]["already_spent_usd"] == pytest.approx(
        12.430538
    )
    assert report["project_lifetime_workspace_unique_usd"][
        "already_spent_usd"
    ] == pytest.approx(35.029683)


def test_r2_f3_ledger_append_uses_isolated_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from routerinterp.representations.t011_r2 import closeout as closeout_mod

    ledger_file = tmp_path / "isolated.json"
    Ledger(reserved={}, consumed={}).save(ledger_file)
    monkeypatch.setattr(closeout_mod, "ledger_path", lambda: ledger_file)
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_file))
    out = append_measured_cost_to_ledger(
        run_id="T011-R2-D-isolated-test", amount_usd=0.01
    )
    assert out["ok"] is True
    assert "T011-R2-D-isolated-test" in Ledger.load(ledger_file).consumed
    # Real workspace ledger (gitignored) must not gain this test row when present.
    workspace = Path(__file__).resolve().parents[1] / "results" / "budget_ledger.json"
    if workspace.is_file():
        workspace_ledger = json.loads(workspace.read_text())
        assert "T011-R2-D-isolated-test" not in workspace_ledger.get("consumed", {})
        assert "T011-R2-C-test" not in workspace_ledger.get("consumed", {})
    # Isolated path must differ from the default workspace ledger location.
    assert ledger_file.resolve() != workspace.resolve()


def test_r2_f4_inconclusive_when_undefined_iterations() -> None:
    left = np.full((12, N_ITERATIONS), np.nan)
    right = np.full((12, N_ITERATIONS), np.nan)
    topics = [f"t{i % 3}" for i in range(12)]
    # Make only 7 iterations defined.
    left[:, :7] = np.arange(12)[:, None]
    right[:, :7] = left[:, :7] + 0.01
    result = compare_projection_pairs(
        left,
        right,
        topics=topics,
        pair_name="sim",
        seed=1,
        n_bootstrap=2000,
    )
    assert result["n_defined_iterations"] == 7
    assert result["decision"] == "inconclusive"
    assert result["insufficient_precision"] is True


def test_r2_f4_reports_valid_counts() -> None:
    rng = np.random.default_rng(0)
    left = rng.normal(size=(30, N_ITERATIONS))
    right = left + rng.normal(scale=0.05, size=left.shape)
    topics = [f"t{i % 5}" for i in range(30)]
    result = compare_projection_pairs(
        left, right, topics=topics, pair_name="sim", seed=0, n_bootstrap=2000
    )
    assert result["n_defined_iterations"] == N_ITERATIONS
    assert result["n_valid_bootstrap_replicates"] == 2000
    assert result["bootstrap"]["n_valid_bootstrap_replicates"] == 2000


def test_r2_f5_successful_closeout_records_shas_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from routerinterp.representations.t011_r2 import closeout as closeout_mod

    arts = _sealed_gpu_artifacts(tmp_path)
    ledger_file = tmp_path / "ledger.json"
    Ledger(reserved={}, consumed={}).save(ledger_file)
    monkeypatch.setattr(closeout_mod, "ledger_path", lambda: ledger_file)
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_file))
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.command.require_verified_git_sha",
        lambda allow_dirty=False: ("deadbeef", "clean"),
    )
    billing = {
        "source": "modal_billing_unique",
        "measured_usd": 0.238578,
        "app_id": "ap-test",
    }
    result = cmd_closeout(
        artifact_dir=arts,
        billing=billing,
        require_artifacts=True,
        append_ledger=True,
    )
    assert result["gpu_jobs_executed"] is True
    assert result["consistency"]["ok"] is True
    assert result["stage_hashes"]["ok"] is True


def test_cpu_analysis_prep_zero_budget(tmp_path: Path) -> None:
    from routerinterp.representations.t011_r2.spec import CPU_ANALYSIS_AUTHORIZED

    envelope = projected_analysis_cpu_envelope()
    assert envelope["paid_execution_authorized"] is bool(CPU_ANALYSIS_AUTHORIZED)
    assert envelope["preparation_budget_usd"] == 0.0
    assert envelope["gpu"] is None
    assert envelope["projected_usd"]["conservative_envelope_usd"] > 0
    report = build_cpu_analysis_preparation_report(fixture_dir=tmp_path / "fix")
    # Preparation report never claims a paid Modal run occurred.
    assert report["paid_modal_execution"] is False
    assert report["genuine_analysis_executed"] is False
    assert report["local_synthetic_fixture"]["ok"] is True
    assert math.isfinite(report["local_synthetic_fixture"]["observed_median"])
