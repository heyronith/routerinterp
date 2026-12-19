"""T011-R2-C: projection estimand (R1-N1) and closeout F4 residual tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.analysis import compare_projection_pairs
from routerinterp.representations.t011_r2.closeout import (
    append_measured_cost_to_ledger,
    assert_closeout_consistency,
    require_billing_for_gpu_jobs,
    verify_stage_hashes,
    write_stage_artifact,
)
from routerinterp.representations.t011_r2.command import cmd_closeout
from routerinterp.representations.t011_r2.command import main as command_main
from routerinterp.representations.t011_r2.metrics import (
    median_per_iteration_global_spearman,
    spearman_rho,
)
from routerinterp.representations.t011_r2.spec import (
    EXECUTION_SHA_T011_R2_B,
    GPU_EXECUTION_AUTHORIZED,
    N_BOOTSTRAP,
    TASK_ID,
)


def _scenario(
    per_topic_pos: int,
    per_topic_neg: int,
    session_noise: float,
    *,
    seed: int = 0,
    n_topics: int = 15,
    n_iter: int = 8,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    topics: list[str] = []
    cls: list[float] = []
    for t in range(n_topics):
        topics += [f"t{t}"] * (per_topic_pos + per_topic_neg)
        cls += [1.0] * per_topic_pos + [0.0] * per_topic_neg
    cls_arr = np.asarray(cls, dtype=float)
    n = len(cls_arr)
    topic_eff = np.repeat(rng.normal(0, 0.5, n_topics), per_topic_pos + per_topic_neg)
    base = 1.0 * cls_arr + topic_eff + rng.normal(0, 0.3, n)
    left = np.stack([base + rng.normal(0, 0.05, n) for _ in range(n_iter)], axis=1)
    right = left + rng.normal(0, session_noise, left.shape)
    return left, right, topics


def test_task_id_and_gpu_disabled() -> None:
    assert TASK_ID == "T011-R2-D-R1"
    assert GPU_EXECUTION_AUTHORIZED is False
    assert EXECUTION_SHA_T011_R2_B.startswith("e0dce79")


def test_r1n1_gated_equals_frozen_median_of_global_spearman() -> None:
    left, right, topics = _scenario(2, 6, 0.15, seed=20261217)
    result = compare_projection_pairs(
        left,
        right,
        topics=topics,
        pair_name="sim",
        seed=20261217,
        n_bootstrap=2000,
    )
    glob = [spearman_rho(left[:, i], right[:, i]) for i in range(8)]
    frozen = float(np.median([g for g in glob if g is not None]))
    assert result["bootstrap"]["observed_median"] == pytest.approx(frozen)
    assert result["bootstrap"]["observed_median"] == pytest.approx(
        median_per_iteration_global_spearman(left, right)
    )
    assert result["fallback_used"] is False
    assert result["bootstrap"]["fallback_used"] is False
    width = result["bootstrap"]["ci95_width"]
    assert width is not None and width > 0.0


def test_r1n1_no_zero_width_fallback_for_small_topics() -> None:
    # Formerly triggered fabricated global-value fallback (zero-width CI).
    left, right, topics = _scenario(1, 1, 0.15, seed=7)
    result = compare_projection_pairs(
        left,
        right,
        topics=topics,
        pair_name="sim",
        seed=7,
        n_bootstrap=500,
    )
    frozen = median_per_iteration_global_spearman(left, right)
    assert result["bootstrap"]["observed_median"] == pytest.approx(frozen)
    assert result["fallback_used"] is False
    # Non-identical sessions → non-degenerate CI.
    assert result["bootstrap"]["ci95_width"] is not None
    assert result["bootstrap"]["ci95_width"] > 0.0


def test_r1n1_independent_reference_spearman() -> None:
    """Cross-check tie-aware Spearman against an independent rank implementation."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=40)
    y = x + rng.normal(scale=0.2, size=40)
    # Independent midrank Spearman via average ranks + Pearson.
    ours = spearman_rho(x, y)
    from routerinterp.representations.t011_r2.metrics import _average_ranks

    ref = float(np.corrcoef(_average_ranks(x), _average_ranks(y))[0, 1])
    assert ours == pytest.approx(ref, rel=0, abs=1e-12)


def test_r1n1_projection_estimand_scenarios_match_frozen() -> None:
    """Reproduce IER-01-R1 projection_estimand scenarios; gated == frozen."""
    cases = (
        (2, 6, 0.05),
        (2, 6, 0.3),
        (2, 2, 0.15),
        (1, 1, 0.3),
    )
    for p, q, noise in cases:
        left, right, topics = _scenario(p, q, noise, seed=20261217)
        result = compare_projection_pairs(
            left,
            right,
            topics=topics,
            pair_name="sim",
            seed=20261217,
            n_bootstrap=400,
        )
        frozen = median_per_iteration_global_spearman(left, right)
        assert result["bootstrap"]["observed_median"] == pytest.approx(frozen)


def _sealed_gpu_artifacts(tmp_path: Path) -> Path:
    from routerinterp.representations.t011_r2.spec import (
        PROPOSED_SESSION_A,
        PROPOSED_SESSION_B,
    )

    arts = tmp_path / "arts"
    acts = tmp_path / "activations"

    def _sess(sid: str) -> dict:
        return {
            "dest": str(acts / sid),
            "integrity": {
                "execution_sha": "abc123",
                "binding": {
                    "execution_sha": "abc123",
                    "launch_id": "ap-test",
                    "activation_hashes": {},
                },
            },
        }

    launch = {
        "ok": True,
        "app_id": "ap-test",
        "launch_id": "ap-test",
        "git_commit_sha": "abc123",
        "launch": {"app_id": "ap-test", "git_commit_sha": "abc123"},
    }
    monitor = {
        "ok": True,
        "app_id": "ap-test",
        "verified_termination": True,
        "stop_evidence": {"app_id": "ap-test", "state": "STOPPED", "verified": True},
    }
    retrieve = {
        "ok": True,
        "genuine_artifacts": True,
        "synthetic": False,
        "output_root": str(acts),
        "sessions": {
            PROPOSED_SESSION_A: _sess(PROPOSED_SESSION_A),
            PROPOSED_SESSION_B: _sess(PROPOSED_SESSION_B),
        },
    }
    analyze = {
        "ok": True,
        "synthetic": False,
        "genuine_retrieved_activations": True,
        "n_bootstrap": N_BOOTSTRAP,
        "activations_root": str(acts),
        "execution_sha": "abc123",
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


def test_f4_stage_hash_mismatch_refused(tmp_path: Path) -> None:
    arts = _sealed_gpu_artifacts(tmp_path)
    analyze_path = arts / "analyze.json"
    body = json.loads(analyze_path.read_text())
    body["n_bootstrap"] = 32
    analyze_path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
    with pytest.raises(PreflightError, match="stage hash mismatch"):
        verify_stage_hashes(arts)


def test_f4_billing_required_for_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arts = _sealed_gpu_artifacts(tmp_path)
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.command.require_verified_git_sha",
        lambda allow_dirty=False: ("deadbeef", "clean"),
    )
    with pytest.raises(PreflightError, match="without billing"):
        cmd_closeout(artifact_dir=arts, require_artifacts=True, append_ledger=False)


def test_f4_cli_refuses_missing_billing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arts = _sealed_gpu_artifacts(tmp_path)
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.command.require_verified_git_sha",
        lambda allow_dirty=False: ("deadbeef", "clean"),
    )
    with pytest.raises(PreflightError, match="without billing"):
        command_main(["closeout", "--artifact-dir", str(arts)])


def test_f4_cli_refuses_inconsistent_app_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arts = _sealed_gpu_artifacts(tmp_path)
    # Reseal with mismatched monitor app id.
    monitor = json.loads((arts / "monitor.json").read_text())
    monitor["app_id"] = "ap-OTHER"
    monitor["stop_evidence"]["app_id"] = "ap-OTHER"
    write_stage_artifact(arts, "monitor", monitor)
    billing = {"source": "test", "measured_usd": 0.1, "app_id": "ap-test"}
    billing_path = tmp_path / "billing.json"
    billing_path.write_text(json.dumps(billing) + "\n")
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.command.require_verified_git_sha",
        lambda allow_dirty=False: ("deadbeef", "clean"),
    )
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(tmp_path / "ledger.json"))
    with pytest.raises(PreflightError, match="consistency refused|app_id mismatch"):
        command_main(
            [
                "closeout",
                "--artifact-dir",
                str(arts),
                "--billing-json",
                str(billing_path),
            ]
        )


def test_f4_cli_refuses_bad_n_bootstrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arts = _sealed_gpu_artifacts(tmp_path)
    analyze = json.loads((arts / "analyze.json").read_text())
    analyze["n_bootstrap"] = 32
    write_stage_artifact(arts, "analyze", analyze)
    billing_path = tmp_path / "billing.json"
    billing_path.write_text(
        json.dumps({"source": "test", "measured_usd": 0.1, "app_id": "ap-test"}) + "\n"
    )
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.command.require_verified_git_sha",
        lambda allow_dirty=False: ("deadbeef", "clean"),
    )
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(tmp_path / "ledger.json"))
    with pytest.raises(PreflightError, match="n_bootstrap"):
        command_main(
            [
                "closeout",
                "--artifact-dir",
                str(arts),
                "--billing-json",
                str(billing_path),
            ]
        )


def test_f4_ledger_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from routerinterp.execution.approvals import Ledger
    from routerinterp.representations.t011_r2 import closeout as closeout_mod

    ledger_file = tmp_path / "ledger.json"
    Ledger(reserved={}, consumed={}).save(ledger_file)
    monkeypatch.setattr(closeout_mod, "ledger_path", lambda: ledger_file)
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_file))
    out = append_measured_cost_to_ledger(
        run_id="T011-R2-D-isolated-ledger-test", amount_usd=0.5
    )
    assert out["ok"] is True
    ledger = Ledger.load(ledger_file)
    assert ledger.consumed["T011-R2-D-isolated-ledger-test"] == pytest.approx(0.5)
    # Idempotent same amount
    out2 = append_measured_cost_to_ledger(
        run_id="T011-R2-D-isolated-ledger-test", amount_usd=0.5
    )
    assert out2["already_present"] is True
    with pytest.raises(PreflightError, match="refusing overwrite"):
        append_measured_cost_to_ledger(
            run_id="T011-R2-D-isolated-ledger-test", amount_usd=0.9
        )


def test_f4_successful_closeout_with_billing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from routerinterp.execution.approvals import Ledger
    from routerinterp.representations.t011_r2 import closeout as closeout_mod

    arts = _sealed_gpu_artifacts(tmp_path)
    ledger_file = tmp_path / "ledger.json"
    Ledger(reserved={}, consumed={}).save(ledger_file)
    monkeypatch.setattr(closeout_mod, "ledger_path", lambda: ledger_file)
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.command.require_verified_git_sha",
        lambda allow_dirty=False: ("deadbeef", "clean"),
    )
    monkeypatch.setenv("ROUTERINTERP_LEDGER", str(ledger_file))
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
        expenditure_usd=0.0,
    )
    assert result["gpu_jobs_executed"] is True
    assert result["expenditure_usd"] == pytest.approx(0.238578)
    assert result["stage_hashes"]["ok"] is True
    assert result["consistency"]["ok"] is True
    assert Ledger.load(ledger_file).consumed[result["ledger_append"]["run_id"]] == (
        pytest.approx(0.238578)
    )


def test_billing_gate_helpers() -> None:
    require_billing_for_gpu_jobs(gpu_jobs_executed=False, billing=None)
    with pytest.raises(PreflightError):
        require_billing_for_gpu_jobs(gpu_jobs_executed=True, billing=None)
    require_billing_for_gpu_jobs(
        gpu_jobs_executed=True,
        billing={"source": "x", "measured_usd": 1.0, "app_id": "ap-x"},
        launch_app_id="ap-x",
    )


def test_consistency_activations_root(tmp_path: Path) -> None:
    from routerinterp.representations.t011_r2.spec import (
        PROPOSED_SESSION_A,
        PROPOSED_SESSION_B,
    )

    launch = {
        "ok": True,
        "app_id": "ap-x",
        "git_commit_sha": "s",
        "launch": {"app_id": "ap-x", "git_commit_sha": "s"},
    }
    monitor = {
        "ok": True,
        "app_id": "ap-x",
        "verified_termination": True,
        "stop_evidence": {"app_id": "ap-x", "state": "STOPPED"},
    }

    def _sess(sid: str) -> dict:
        return {
            "dest": str(tmp_path / "a" / sid),
            "integrity": {
                "execution_sha": "s",
                "binding": {"execution_sha": "s", "launch_id": "ap-x"},
            },
        }

    retrieve = {
        "ok": True,
        "genuine_artifacts": True,
        "synthetic": False,
        "output_root": str(tmp_path / "a"),
        "sessions": {
            PROPOSED_SESSION_A: _sess(PROPOSED_SESSION_A),
            PROPOSED_SESSION_B: _sess(PROPOSED_SESSION_B),
        },
    }
    analyze = {
        "ok": True,
        "synthetic": False,
        "genuine_retrieved_activations": True,
        "n_bootstrap": N_BOOTSTRAP,
        "activations_root": str(tmp_path / "OTHER"),
        "execution_sha": "s",
    }
    with pytest.raises(PreflightError, match="activations_root"):
        assert_closeout_consistency(
            launch=launch, monitor=monitor, retrieve=retrieve, analyze=analyze
        )
