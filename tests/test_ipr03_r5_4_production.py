"""IPR-03-R5.4 pre-launch checks for the first production-analysis chunk."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

from routerinterp.execution.budget import PreflightError

ROOT = Path(__file__).resolve().parents[1]


def test_residualized_direction_proxy_is_distinguished_from_logistic_probe():
    from routerinterp.representations.ipr03_r2 import nine_contrast

    source = inspect.getsource(nine_contrast.run_single_contrast)
    assert '"genuine_residualized_logistic_probe": False' in source
    assert '"satisfies_residualized_logistic_probe_criterion": False' in source
    assert '"result_kind": "residualized_direction_score_proxy"' in source
    assert '"status": "not_computed"' in source
    normalized = " ".join(source.split())
    joined = normalized.replace('" "', "")
    assert "does not satisfy the residualized logistic-probe criterion" in joined


def test_production_authorization_scope_is_first_chunk_only():
    from routerinterp.representations.ipr03_r5 import production_authorization as auth

    assert auth.FIRST_PRODUCTION_CHUNK_AUTHORIZED is False
    assert auth.FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED is False
    record = auth.authorization_record()
    assert record["assigned_chunk"] == "chunk_0000"
    assert record["invocation_id"] == "IPR-03-R5_3-production-1"
    assert record["owner_authorized_reservation_usd"] == 1.266048
    assert record["automatic_retries"] == 0
    assert record["max_containers"] == 1
    assert record["n_bootstrap"] == 2000
    assert record["n_permutations"] == 200


def test_disabled_authorization_refuses_the_first_invocation(monkeypatch):
    from routerinterp.representations.ipr03_r4.spec import PAID_EXECUTE_ENV
    from routerinterp.representations.ipr03_r5 import production_authorization as auth

    monkeypatch.setenv(PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.PRODUCTION_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.PRODUCTION_INVOCATION_ENV, auth.AUTHORIZED_INVOCATION_ID)
    assert not auth.first_production_chunk_permitted(
        invocation_id=auth.AUTHORIZED_INVOCATION_ID,
        campaign_id=auth.AUTHORIZED_CAMPAIGN_ID,
        assigned_chunk="chunk_0000",
        selected_iteration=0,
    )
    with pytest.raises(PreflightError, match="production analysis refused"):
        auth.require_first_production_chunk_authorized(
            {
                "invocation_id": auth.AUTHORIZED_INVOCATION_ID,
                "campaign_id": auth.AUTHORIZED_CAMPAIGN_ID,
                "assigned_chunk": "chunk_0000",
                "selected_iteration": 0,
            }
        )


def test_authorization_refuses_other_invocations_and_chunks(monkeypatch):
    from routerinterp.representations.ipr03_r4.spec import PAID_EXECUTE_ENV
    from routerinterp.representations.ipr03_r5 import production_authorization as auth

    monkeypatch.setattr(auth, "FIRST_PRODUCTION_CHUNK_AUTHORIZED", True)
    monkeypatch.setattr(auth, "FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setenv(PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.PRODUCTION_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.PRODUCTION_INVOCATION_ENV, auth.AUTHORIZED_INVOCATION_ID)
    allowed = {
        "invocation_id": auth.AUTHORIZED_INVOCATION_ID,
        "campaign_id": auth.AUTHORIZED_CAMPAIGN_ID,
        "assigned_chunk": "chunk_0000",
        "selected_iteration": 0,
    }
    assert auth.first_production_chunk_permitted(**allowed)
    for change in (
        {"invocation_id": "IPR-03-R5_3-production-2"},
        {"campaign_id": "another-campaign"},
        {"assigned_chunk": "chunk_0001"},
        {"resume": True},
        {"selected_iteration": 1},
    ):
        assert not auth.first_production_chunk_permitted(**{**allowed, **change})


def test_missing_execution_sha_is_refused(monkeypatch, tmp_path):
    from routerinterp.representations.ipr03_r2 import cpu_worker
    from routerinterp.representations.ipr03_r4.spec import PAID_EXECUTE_ENV
    from routerinterp.representations.ipr03_r5 import production_authorization as auth

    monkeypatch.setattr(auth, "FIRST_PRODUCTION_CHUNK_AUTHORIZED", True)
    monkeypatch.setattr(auth, "FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setenv(PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.PRODUCTION_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.PRODUCTION_INVOCATION_ENV, auth.AUTHORIZED_INVOCATION_ID)
    with pytest.raises(PreflightError, match="execution git SHA"):
        cpu_worker.cpu_analysis_worker(
            {
                "output_dir": str(tmp_path),
                "campaign_id": auth.AUTHORIZED_CAMPAIGN_ID,
                "invocation_id": auth.AUTHORIZED_INVOCATION_ID,
                "assigned_chunk": "chunk_0000",
                "selected_iteration": 0,
            },
            fixture_inputs=False,
        )


def test_unit_timing_rejects_changed_checkpoint(tmp_path):
    from routerinterp.representations.ipr03_r5.runtime_measurement import (
        load_unit_timing,
        write_unit_timing,
    )

    unit = "fear_versus_other_affect__iter_0"
    checkpoint = tmp_path / f"chunk_{unit}.json"
    checkpoint.write_text(json.dumps({"ok": True}) + "\n")
    write_unit_timing(
        tmp_path,
        unit_id=unit,
        seconds=12.5,
        n_bootstrap=2000,
        n_permutations=200,
        binding_sha256="binding",
        execution_git_sha="a" * 40,
        invocation_id="IPR-03-R5_3-production-1",
        campaign_id="IPR-03-R5_3-production",
    )
    loaded = load_unit_timing(tmp_path, unit_id=unit, binding_sha256="binding")
    assert loaded["seconds"] == 12.5
    checkpoint.write_text(json.dumps({"ok": True, "changed": True}) + "\n")
    with pytest.raises(PreflightError, match="checkpoint hash"):
        load_unit_timing(tmp_path, unit_id=unit, binding_sha256="binding")


def test_production_launch_uses_one_container_and_no_retries():
    sys.path.insert(0, str(ROOT))
    source = (ROOT / "modal_jobs/ipr03_r5_stages.py").read_text()
    block = source.split('if stage == "cpu_statistical_analysis":\n        kwargs')[1]
    block = block.split("function_env")[0]
    assert '["retries"] = 0' in block
    assert 'kwargs["max_containers"] = 1' in block
    assert "open_detached_app_context(app)" in source


def test_lifecycle_accepts_restricted_first_chunk_authorization(monkeypatch):
    from routerinterp.representations.ipr03_r4 import lifecycle
    from routerinterp.representations.ipr03_r4.spec import PAID_EXECUTE_ENV
    from routerinterp.representations.ipr03_r5 import production_authorization as auth

    monkeypatch.setattr(auth, "FIRST_PRODUCTION_CHUNK_AUTHORIZED", True)
    monkeypatch.setattr(auth, "FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED", True)
    monkeypatch.setenv(PAID_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.PRODUCTION_EXECUTE_ENV, "1")
    monkeypatch.setenv(auth.PRODUCTION_INVOCATION_ENV, auth.AUTHORIZED_INVOCATION_ID)
    lifecycle._authorize("cpu")

    monkeypatch.setenv(auth.PRODUCTION_INVOCATION_ENV, "another-invocation")
    with pytest.raises(PreflightError, match="not authorized"):
        lifecycle._authorize("cpu")

    monkeypatch.setenv(auth.PRODUCTION_INVOCATION_ENV, auth.AUTHORIZED_INVOCATION_ID)
    monkeypatch.setattr(auth, "FIRST_PRODUCTION_CHUNK_AUTHORIZED", False)
    with pytest.raises(PreflightError, match="not authorized"):
        lifecycle._authorize("cpu")

    with pytest.raises(PreflightError):
        lifecycle._authorize("gpu")
