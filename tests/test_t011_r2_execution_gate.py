"""T011-R2-A-R3 integrated execution gate tests ($0; no GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.authorization import (
    build_auth_payload,
    mint_auth_token,
    verify_worker_authorization,
)
from routerinterp.representations.t011_r2.command import (
    cmd_launch,
    cmd_preflight,
    run_full_command_path,
)
from routerinterp.representations.t011_r2.mock_modal import run_mocked_paired_lifecycle
from routerinterp.representations.t011_r2.pilot_catalog import (
    PILOT_FIXTURE_RELPATH,
    load_pilot_extraction_rows,
    load_pilot_fixture_rows,
)
from routerinterp.representations.t011_r2.pins import (
    expected_runtime_identity,
    verify_observed_runtime_properties,
    verify_runtime_identity,
)
from routerinterp.representations.t011_r2.safeguards import (
    CancelToken,
    ExpenditureWatchdog,
    estimate_pilot_expenditure,
)
from routerinterp.representations.t011_r2.spec import (
    EXTRACTION_PINS,
    HISTORICAL_PLANNING_CEILING_USD,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PROPOSED_SESSION_A,
    TASK_ID,
)


def test_spec_ceiling_and_task() -> None:
    assert TASK_ID == "T011-R2-D-R2"
    assert PILOT_PLANNING_CEILING_USD == 15.0
    assert HISTORICAL_PLANNING_CEILING_USD == 1.69
    est = estimate_pilot_expenditure()
    assert est["paired_sessions_envelope_usd"] < PILOT_PLANNING_CEILING_USD
    assert est["within_retained_ceiling"] is True
    assert est["paired_sessions_envelope_usd"] == pytest.approx(3.4455992)


def test_pilot_fixture_loads_without_development_jsonl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from routerinterp.datasets import isolation as iso

    monkeypatch.setattr(
        iso,
        "development_path",
        lambda: Path("/nonexistent/records.jsonl"),
    )
    rows = load_pilot_extraction_rows(repo_root(), cross_check_development=False)
    assert len(rows) == PILOT_N_RECORDS
    assert all(r.get("raw_text") for r in rows)
    fixture = load_pilot_fixture_rows(repo_root())
    assert len(fixture) == PILOT_N_RECORDS
    assert (repo_root() / PILOT_FIXTURE_RELPATH).is_file()


def test_observed_runtime_rejects_mismatch() -> None:
    good = {
        "checkpoint_hash": EXTRACTION_PINS["checkpoint_hash"],
        "checkpoint_id": EXTRACTION_PINS["checkpoint_id"],
        "hub_revision": EXTRACTION_PINS["hub_revision"],
        "tokenizer_json_sha256": EXTRACTION_PINS["tokenizer_json_sha256"],
        "dtype": EXTRACTION_PINS["dtype"],
        "policy_id": EXTRACTION_PINS["policy_id"],
        "n_recurrences": EXTRACTION_PINS["n_recurrences"],
        "batch_size": EXTRACTION_PINS["batch_size"],
        "special_token_policy": EXTRACTION_PINS["special_token_policy"],
    }
    assert verify_observed_runtime_properties(good)["ok"] is True
    bad = dict(good)
    bad["checkpoint_hash"] = "1" * 64
    with pytest.raises(PreflightError, match="observed runtime property mismatch"):
        verify_observed_runtime_properties(bad)
    assert verify_runtime_identity(expected_runtime_identity())["ok"] is True


def test_auth_propagation_positive_and_negative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from routerinterp.representations.t011_r2.spec import AUTH_PROPAGATION_ENV

    monkeypatch.delenv(AUTH_PROPAGATION_ENV, raising=False)
    auth = build_auth_payload(
        git_commit_sha="abc",
        run_id="run-a",
        paid_execution_authorized=True,
    )
    assert auth["auth_token"] == mint_auth_token(
        git_commit_sha="abc", run_id="run-a"
    )
    with pytest.raises(PreflightError, match="not active"):
        verify_worker_authorization(auth)
    monkeypatch.setattr(
        "routerinterp.representations.t011_r2.authorization.GPU_EXECUTION_AUTHORIZED",
        True,
    )
    monkeypatch.setenv("T011_R2_PAID_EXECUTE", "1")
    monkeypatch.delenv(AUTH_PROPAGATION_ENV, raising=False)
    assert verify_worker_authorization(auth)["ok"] is True
    bad = dict(auth)
    bad["auth_token"] = "f" * 64
    with pytest.raises(PreflightError, match="token mismatch"):
        verify_worker_authorization(bad)


def test_expenditure_watchdog_trips() -> None:
    token = CancelToken()
    wd = ExpenditureWatchdog(
        ceiling_usd=10.0,
        already_spent_usd=0.0,
        projected_envelope_usd=3.0,
        cancel_token=token,
    )
    wd.record(0.0, stage="start")
    with pytest.raises(PreflightError, match="watchdog trip"):
        # Force accrual above ceiling while envelope was pre-approved.
        wd.projected_envelope_usd = 0.0
        wd.record(11.0, stage="overrun")
    assert token.cancelled is True
    with pytest.raises(PreflightError, match="exceeds ceiling"):
        ExpenditureWatchdog(
            ceiling_usd=1.0,
            already_spent_usd=0.8,
            projected_envelope_usd=0.5,
            cancel_token=CancelToken(),
        )


def test_mocked_modal_positive_interrupt_and_negative(tmp_path: Path) -> None:
    rows = load_pilot_extraction_rows(repo_root())
    positive = run_mocked_paired_lifecycle(
        records=rows,
        output_root=tmp_path / "pos",
        git_commit_sha="sha-pos",
        paid=False,
    )
    assert positive["ok"] is True
    assert positive["contacted_modal"] is False
    assert positive["volume_commits"] > 0
    ckpt = json.loads(
        (tmp_path / "pos" / PROPOSED_SESSION_A / "checkpoint.json").read_text()
    )
    binding = ckpt["binding"]
    assert binding["execution_sha"] == "sha-pos"
    assert binding["activation_hashes"]
    assert binding["text_hashes"]
    assert binding["record_ids"]
    assert binding["run_id"]

    interrupted = run_mocked_paired_lifecycle(
        records=rows,
        output_root=tmp_path / "intr",
        git_commit_sha="sha-intr",
        paid=False,
        interrupt_after=3,
    )
    assert interrupted["ok"] is False
    assert "mocked_interrupt" in interrupted["error"]

    negative = run_mocked_paired_lifecycle(
        records=rows,
        output_root=tmp_path / "neg",
        git_commit_sha="sha-neg",
        paid=False,
        fail_spawn=True,
    )
    assert negative["ok"] is False
    assert "spawn failed" in negative["error"]


def test_command_launch_refused_and_full_path(tmp_path: Path) -> None:
    pre = cmd_preflight(repo_root(), already_spent_usd=0.0)
    assert "expenditure_estimate" in pre
    assert pre.get("working_tree") in {"clean", "dirty"}
    launch = cmd_launch(repo_root(), already_spent_usd=0.0)
    assert launch["refused"] is True
    payload = run_full_command_path(
        repo_root(), tmp_output=tmp_path, n_bootstrap=8
    )
    assert payload["launch"]["refused"] is True
    assert payload["paired_disk"]["independent_processes"] is True
    assert payload["mock_production_refused"]["ok"] is True
    assert payload["retrieve"]["genuine_artifacts"] is False
    assert payload["retrieve"]["synthetic"] is True
    assert payload["analyze"]["synthetic"] is True
    assert payload["closeout"]["stop_for_independent_audit"] is True
    assert "unified_decision" in payload["analyze"]
