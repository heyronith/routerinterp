"""T011-R2-A-R2 production readiness verification ($0; no GPU)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.activations import (
    ActivationSchemaError,
    activations_from_extract_artifact,
    stack_capture_iterations,
)
from routerinterp.representations.t011_r2.execute_modal import (
    expected_runtime_identity,
    launch_modal_extraction,
    make_realistic_mock_extract,
    picklable_mock_extract_factory,
    run_paired_sessions,
    run_session_extraction,
)
from routerinterp.representations.t011_r2.historical_loader import (
    load_historical_pilot_activations,
)
from routerinterp.representations.t011_r2.pilot_catalog import (
    PilotIdentityError,
    load_pilot_extraction_rows,
)
from routerinterp.representations.t011_r2.safeguards import (
    CancelToken,
    assert_cumulative_budget,
    estimate_pilot_expenditure,
)
from routerinterp.representations.t011_r2.session_lifecycle import (
    simulate_independent_lifecycles_for_tests,
)
from routerinterp.representations.t011_r2.spec import (
    N_ITERATIONS,
    PILOT_N_RECORDS,
    PILOT_PLANNING_CEILING_USD,
    PROPOSED_SESSION_A,
    REQUIRED_MODEL_DIM,
    TASK_ID,
)


def _fake_capture(*, n_iter: int = 8, dim: int = 1536, missing: int | None = None):
    rng = np.random.Generator(np.random.PCG64(0))
    iterations = []
    for i in range(n_iter):
        if missing is not None and i == missing:
            continue
        iterations.append(
            {
                "recurrent_iteration": i,
                "last_token_values": rng.normal(size=dim).tolist(),
            }
        )
    return {"iterations": iterations}


def test_stack_capture_requires_eight_by_1536() -> None:
    stacked = stack_capture_iterations(_fake_capture())
    assert stacked.shape == (8, 1536)
    with pytest.raises(ActivationSchemaError, match="expected 8"):
        stack_capture_iterations(_fake_capture(n_iter=7))
    with pytest.raises(ActivationSchemaError, match="dimension"):
        stack_capture_iterations(_fake_capture(dim=16))
    with pytest.raises(ActivationSchemaError, match="expected 8"):
        stack_capture_iterations(_fake_capture(missing=3))


def test_adapter_refuses_fabricated_top_level_fields() -> None:
    with pytest.raises(ActivationSchemaError, match="fabricated"):
        activations_from_extract_artifact(
            {"activations_by_iteration": np.zeros((8, 1536))}
        )
    with pytest.raises(ActivationSchemaError, match="fabricated"):
        activations_from_extract_artifact({"activation": np.zeros(1536)})
    artifact = {"capture": _fake_capture()}
    arr = activations_from_extract_artifact(artifact)
    assert arr.shape == (N_ITERATIONS, REQUIRED_MODEL_DIM)


def test_pilot_catalog_join_and_hash_gate() -> None:
    rows = load_pilot_extraction_rows(repo_root())
    assert len(rows) == PILOT_N_RECORDS
    assert all("raw_text" in r for r in rows)
    assert all(r.get("pilot_text_sha256") for r in rows)
    # Corrupt hash must fail.
    bad = dict(rows[0])
    from routerinterp.representations.t011_r2.pilot_catalog import (
        verify_artifact_text_hash,
    )

    with pytest.raises(PilotIdentityError):
        verify_artifact_text_hash(
            {"record_id": bad["record_id"], "text_sha256": "0" * 64},
            expected_text_sha256=str(bad["pilot_text_sha256"]),
        )


def test_historical_loader_real_8x1536() -> None:
    hist = load_historical_pilot_activations(repo_root())
    assert hist["n_records"] == PILOT_N_RECORDS
    sample = next(iter(hist["activations"].values()))
    assert sample.shape == (N_ITERATIONS, REQUIRED_MODEL_DIM)
    assert np.isfinite(sample).all()


def test_budget_and_cumulative_safeguards() -> None:
    est = estimate_pilot_expenditure()
    assert est["n_gpu_extractions"] == 240
    assert "paired_sessions_envelope_usd" in est
    with pytest.raises(PreflightError, match="exceeds ceiling"):
        assert_cumulative_budget(
            projected_usd=PILOT_PLANNING_CEILING_USD,
            already_spent_usd=0.01,
            ceiling_usd=PILOT_PLANNING_CEILING_USD,
        )
    with pytest.raises(PreflightError, match="Non-finite|Missing|Invalid"):
        assert_cumulative_budget(projected_usd=math.nan)


def test_cancel_preserves_partial_results(tmp_path: Path) -> None:
    rows = load_pilot_extraction_rows(repo_root())[:5]
    # Pad is not allowed by run_session_extraction (requires 120). Use full set
    # with early cancel instead.
    rows = load_pilot_extraction_rows(repo_root())
    token = CancelToken()
    extract = make_realistic_mock_extract(seed=1)
    calls = {"n": 0}

    def wrapped(record, session_id):
        calls["n"] += 1
        if calls["n"] >= 3:
            token.cancel("test_interrupt")
        return extract(record, session_id)

    wrapped.is_mock = True  # type: ignore[attr-defined]
    lifecycle = simulate_independent_lifecycles_for_tests()[PROPOSED_SESSION_A]
    with pytest.raises(PreflightError, match="test_interrupt"):
        run_session_extraction(
            session_id=PROPOSED_SESSION_A,
            records=rows,
            runtime_identity=expected_runtime_identity(),
            extract_fn=wrapped,
            lifecycle_meta=lifecycle,
            output_dir=tmp_path / "session_a",
            cancel_token=token,
            paid_execution_authorized=False,
        )
    ckpt = json.loads((tmp_path / "session_a" / "checkpoint.json").read_text())
    assert ckpt["n_completed"] >= 2
    assert ckpt["status"] in {"cancelled", "interrupted"}
    assert any((tmp_path / "session_a").glob("*.npy"))


def test_wrong_runtime_identity_rejected() -> None:
    identity = expected_runtime_identity()
    identity = dict(identity)
    identity["checkpoint_hash"] = "1" * 64
    rows = load_pilot_extraction_rows(repo_root())
    lifecycle = simulate_independent_lifecycles_for_tests()[PROPOSED_SESSION_A]
    with pytest.raises(PreflightError, match="pin mismatch"):
        run_session_extraction(
            session_id=PROPOSED_SESSION_A,
            records=rows,
            runtime_identity=identity,
            extract_fn=make_realistic_mock_extract(),
            lifecycle_meta=lifecycle,
            paid_execution_authorized=False,
        )


def test_independent_process_paired_sessions(tmp_path: Path) -> None:
    rows = load_pilot_extraction_rows(repo_root())
    paired = run_paired_sessions(
        records=rows,
        extract_factory=picklable_mock_extract_factory,
        runtime_identity=expected_runtime_identity(),
        output_root=tmp_path,
        require_independent_processes=True,
    )
    assert paired["independent_processes"] is True
    pids = paired["lifecycle_validation"]["pids"]
    assert pids[PROPOSED_SESSION_A] != pids[
        "t011_r2_session_b_controlled"
    ]
    arr = next(iter(paired["sessions"][PROPOSED_SESSION_A]["activations"].values()))
    assert arr.shape == (N_ITERATIONS, REQUIRED_MODEL_DIM)


def test_launch_refused_under_zero_budget() -> None:
    with pytest.raises(PreflightError, match="not authorized"):
        launch_modal_extraction(root=repo_root(), projected_usd=0.0)
    assert TASK_ID == "T011-R2-A-R2"


def test_production_path_verification_end_to_end(tmp_path: Path) -> None:
    from routerinterp.representations.t011_r2.execute_production import (
        run_production_path_verification,
    )

    payload = run_production_path_verification(
        repo_root(),
        n_bootstrap=16,
        tmp_output=tmp_path,
    )
    assert payload["pilot_rows_n"] == PILOT_N_RECORDS
    assert payload["historical"]["shape_checked"] == (
        N_ITERATIONS,
        REQUIRED_MODEL_DIM,
    )
    assert payload["paired_extraction"]["independent_processes"] is True
    assert payload["identity_gate"]["ok"] is True
    assert payload["launch_refused_under_zero_budget"] is True
    assert "unified_decision" in payload["analysis"]
    # Historical is real; A/B are mocks — scientific decision need not pass.
    assert payload["analysis"]["unified_decision"] in {
        "pass",
        "fail",
        "inconclusive",
    }
