"""T017 archived-evidence synthesis. No paid execution or sealed-test access."""

from __future__ import annotations

import json

import pytest
from modal_jobs.ipr03_a_gpu import launch_detached_gpu_pilot

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.authorization import (
    refuse_ipr03_clearance,
    refuse_sealed_test,
)
from routerinterp.representations.ipr03_a.closeout import collect_retrieved_prompts
from routerinterp.representations.ipr03_a.spec import (
    IPR03_CLEARED,
    PAID_EXECUTION_AUTHORIZED,
    RECOVERY_OUTPUT_DIR,
    SEALED_TEST_ACCESSED,
)
from routerinterp.representations.t017.synthesis import (
    authenticate_invocation_hashes,
    reproduce_registered_estimands,
    verify_numerical_and_mechanical_integrity,
    verify_sample_membership,
)


def test_t017_authentication_reproduces_registered_estimands() -> None:
    hashes = authenticate_invocation_hashes()
    assert hashes["ok"] is True
    assert hashes["n_invocations"] == 6
    prompts = collect_retrieved_prompts(repo_root() / RECOVERY_OUTPUT_DIR)
    sample = verify_sample_membership(prompts)
    integrity = verify_numerical_and_mechanical_integrity(prompts)
    reproduced = reproduce_registered_estimands(prompts)
    assert sample["n_prompts"] == 24
    assert sample["sealed_test_accessed"] is False
    assert integrity["mechanical_ok"] == 1200
    assert integrity["tvd_C_is_zero"] == 1200
    assert reproduced["matched_archived_analysis"] is True
    registered = reproduced["full"]
    assert registered["h1_treatment_tvd"]["primary"]["mean"] == pytest.approx(
        0.06325276692708333
    )
    assert registered["h2_B_minus_C"]["primary"]["low"] < 0.0
    assert registered["h2_D_minus_A"]["primary"]["low"] < 0.0
    assert registered["h3_odd_control_relative"]["primary"]["low"] < 0.0
    summary = json.loads(
        (repo_root() / "execution_records/t017/summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["task"] == "T017"
    assert summary["additional_expenditure_usd"] == 0.0
    assert summary["confirmatory_protocol_activated"] is False
    assert summary["sealed_test_accessed"] is False
    assert summary["ipr03_cleared"] is False


def test_t017_does_not_open_sealed_test_or_clear_ipr03() -> None:
    assert SEALED_TEST_ACCESSED is False
    assert IPR03_CLEARED is False
    assert PAID_EXECUTION_AUTHORIZED is False
    with pytest.raises(PreflightError, match="sealed-test"):
        refuse_sealed_test()
    with pytest.raises(PreflightError, match="uncleared"):
        refuse_ipr03_clearance()


def test_pytest_refuses_gpu_launch_even_if_paid_env_is_reinjected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IPR03_R4_PAID_EXECUTE", "1")
    monkeypatch.setenv("IPR03_A_PAID_EXECUTE", "1")
    monkeypatch.setenv("ROUTERINTERP_TEST_ISOLATION", "1")
    with pytest.raises(PreflightError, match="fail-closed"):
        launch_detached_gpu_pilot(
            {"invocation_id": "IPR-03-A-exploratory-pilot-gpu_0000"}
        )
