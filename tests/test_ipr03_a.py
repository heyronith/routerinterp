"""IPR-03-A amendment preparation tests. No paid execution."""

from __future__ import annotations

import json

import numpy as np
import pytest

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.authorization import (
    refuse_ipr03_clearance,
    refuse_paid_execution,
    refuse_positive_control_resume,
    refuse_sealed_test,
    refuse_t013,
)
from routerinterp.representations.ipr03_a.build import run_ipr03_a_prep
from routerinterp.representations.ipr03_a.costs import (
    exploratory_cost_estimate,
    n_directions,
)
from routerinterp.representations.ipr03_a.dose import lock_exploratory_dose
from routerinterp.representations.ipr03_a.packaging import verify_remote_packaging
from routerinterp.representations.ipr03_a.readout import (
    historical_raw_coef_cosine,
    mean_probe_steering_cosine,
    score_independent_readout,
)
from routerinterp.representations.ipr03_a.sampling import (
    load_validation_membership,
    select_exploratory_sample,
)
from routerinterp.representations.ipr03_a.spec import (
    BASELINE,
    EXPECTED_DISCOVERY_SD,
    EXPLORATORY_ENSEMBLE_SIZE,
    EXPLORATORY_PILOT_AUTHORIZED,
    FN2_LOCK_FILE_SHA256,
    FN2_LOCK_PATH,
    FN2_LOCK_SHA256,
    IPR03_CLEARED,
    PAID_EXECUTION_AUTHORIZED,
    PLANNING_CEILING_USD,
    SAMPLE_RECORD_IDS_SHA256,
    SEALED_TEST_ACCESSED,
    SUSPENDED_JACOBIAN_DIRECTION_SHA256,
    T013_STARTED,
    TARGET_DIRECTION_FILE_SHA256,
    VALIDATION_TOPIC_LIST_SHA256,
)
from routerinterp.representations.ipr03_r5.canonical_directions import sha256_file


def test_locks_remain_closed() -> None:
    assert BASELINE == "79910f6c04d3a8325ec1c3788d51e3ff485f5101"
    assert PAID_EXECUTION_AUTHORIZED is False
    assert EXPLORATORY_PILOT_AUTHORIZED is False
    assert T013_STARTED is False
    assert SEALED_TEST_ACCESSED is False
    assert IPR03_CLEARED is False
    with pytest.raises(PreflightError, match="paid execution"):
        refuse_paid_execution()
    with pytest.raises(PreflightError, match="T013"):
        refuse_t013()
    with pytest.raises(PreflightError, match="sealed-test"):
        refuse_sealed_test()
    with pytest.raises(PreflightError, match="suspended"):
        refuse_positive_control_resume()
    with pytest.raises(PreflightError, match="uncleared"):
        refuse_ipr03_clearance()


def test_validation_sample_is_authenticated_and_outcome_independent() -> None:
    membership = load_validation_membership()
    sample = select_exploratory_sample()
    assert membership["topic_list_sha256"] == VALIDATION_TOPIC_LIST_SHA256
    assert sample["n_prompts"] == 24
    assert sample["n_sample_topics"] == 12
    assert sample["record_ids_sha256"] == SAMPLE_RECORD_IDS_SHA256
    assert sample["intervention_outcomes_inspected"] is False
    assert sample["sealed_test_accessed"] is False
    assert all(
        rid.startswith("ep-validation-desperation-") for rid in sample["record_ids"]
    )
    assert len(set(sample["selected_topics"])) == 12


def test_dose_is_discovery_locked_and_cpu_bf16_realizes() -> None:
    dose = lock_exploratory_dose()
    assert dose["discovery"]["sd"] == pytest.approx(EXPECTED_DISCOVERY_SD)
    assert dose["dose_l2"] == pytest.approx(EXPECTED_DISCOVERY_SD)
    assert dose["jacobian_discovery_sd_transferred"] is False
    assert dose["routing_outcomes_used"] is False
    assert dose["cpu_bf16_calibration_realization"]["all_accepted"] is True
    assert dose["cpu_bf16_calibration_realization"]["min_cosine"] >= 0.95
    assert dose["cpu_bf16_calibration_realization"]["min_norm_ratio"] >= 0.95
    assert TARGET_DIRECTION_FILE_SHA256 != SUSPENDED_JACOBIAN_DIRECTION_SHA256


def test_independent_readout_is_distinct_from_intervention() -> None:
    raw = historical_raw_coef_cosine()
    assert raw == pytest.approx(0.5586161256058029)
    cosine = mean_probe_steering_cosine()
    assert abs(cosine) < 0.95
    assert cosine == pytest.approx(0.4191631217876781)
    state = np.zeros(1536, dtype=np.float64)
    scored = score_independent_readout(state, iteration=2)
    assert scored["n_folds"] == 5
    assert scored["orientation"] == "positive_toward_desperation"


def test_cost_fits_planning_ceiling_without_dropping_families() -> None:
    cost = exploratory_cost_estimate()
    assert n_directions() == 1 + 5 * EXPLORATORY_ENSEMBLE_SIZE + 4
    assert cost["projected_usd_total"] <= PLANNING_CEILING_USD
    assert cost["sequential_peak_usd"] <= PLANNING_CEILING_USD
    assert cost["include_t015"] is True
    assert cost["include_t016"] is True
    assert cost["paid_execution_authorized"] is False
    assert cost["n_forward_equivalents"] == 24 * 154
    assert cost["proposed_function_timeout_seconds"] == 1800.0


def test_packaging_includes_calibration_chunks_and_excludes_sealed_test() -> None:
    packaging = verify_remote_packaging()
    assert packaging["ok"] is True
    assert packaging["n_calibration_carried_chunks"] == 16
    assert packaging["sealed_test_data_forbidden"] is True
    joined = " ".join(packaging["required_files"])
    assert "test_sealed" not in joined
    lock = json.loads((repo_root() / FN2_LOCK_PATH).read_text(encoding="utf-8"))
    assert lock["lock_sha256"] == FN2_LOCK_SHA256
    assert sha256_file(repo_root() / FN2_LOCK_PATH) == FN2_LOCK_FILE_SHA256


def test_prep_writes_evidence_and_does_not_start_t013() -> None:
    summary = run_ipr03_a_prep()
    assert summary["ok"] is True
    assert summary["t013_started"] is False
    assert summary["ipr03_cleared"] is False
    evidence = repo_root() / "execution_records" / "ipr_03_a" / "summary.json"
    written = json.loads(evidence.read_text(encoding="utf-8"))
    assert written["paid_execution_authorized"] is False
