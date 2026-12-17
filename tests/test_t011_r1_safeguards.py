"""Regression tests for T011-R1 phase-aware spend safeguards."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from routerinterp.representations.t011_r1.expenditure import (
    reconcile_t011_r1_expenditure,
)
from routerinterp.representations.t011_r1.safeguards import (
    CloudSafeguards,
    SafeguardConfig,
    SafeguardStop,
    estimate_phase_usd,
    rate_usd_per_sec,
)
from routerinterp.representations.t011_r1.spec import MODAL_PLANNING_CEILING_USD
from routerinterp.representations.t011_r1.volume_store import clear_commit_hooks


@pytest.fixture(autouse=True)
def _clear_hooks() -> None:
    clear_commit_hooks()
    yield
    clear_commit_hooks()


def test_historical_spend_not_double_counted(tmp_path: Path) -> None:
    """Defect: already_spent was both subtracted from ceiling and re-added."""
    cfg = SafeguardConfig(
        ceiling_usd=30.0,
        already_spent_usd=9.01,
        startup_overhead_seconds=0.0,
        scaledown_overhead_seconds=0.0,
    )
    sg = CloudSafeguards(tmp_path, cfg)
    # Immediately after init, projected = historical + startup(0) + serial partial.
    projected = sg.projected_spent()
    assert projected >= 9.01
    assert projected < 9.02  # tiny serial partial only
    assert sg.cfg.ceiling_usd == 30.0
    report = sg.check(stage="serial")
    assert report["double_count_historical"] is False
    assert report["already_spent_usd"] == 9.01
    # Remaining headroom uses cumulative ceiling, not already-reduced ceiling.
    assert report["remaining_headroom_usd"] == pytest.approx(30.0 - projected)


def test_phase_aware_worker_burn_lower_than_full_allocation(
    tmp_path: Path,
) -> None:
    """Defect: estimator charged 128 workers for all wall time."""
    cfg = SafeguardConfig(
        ceiling_usd=30.0,
        already_spent_usd=9.01,
        startup_overhead_seconds=0.0,
        scaledown_overhead_seconds=0.0,
    )
    serial_rate = rate_usd_per_sec(cfg, n_workers=0.0)
    full_rate = rate_usd_per_sec(cfg, n_workers=128.0)
    assert full_rate > serial_rate * 10

    sg = CloudSafeguards(tmp_path, cfg)
    sg.begin_phase("serial", n_workers=0.0)
    # Simulate 1000s of coordinator-only work.
    serial_usd = estimate_phase_usd(cfg, duration_seconds=1000.0, n_workers=0.0)
    wave_usd = estimate_phase_usd(cfg, duration_seconds=1000.0, n_workers=128.0)
    assert serial_usd < wave_usd
    # Naive full-allocation over 1000s serial + 1000s wave would be 2*wave.
    naive = 2.0 * wave_usd
    phase_aware = serial_usd + wave_usd
    assert phase_aware < naive
    assert phase_aware + cfg.already_spent_usd < cfg.ceiling_usd


def test_ceiling_uses_cumulative_not_remaining(tmp_path: Path) -> None:
    """Defect: spawn passed remaining_ceiling as ceiling_usd."""
    cfg = SafeguardConfig(
        ceiling_usd=MODAL_PLANNING_CEILING_USD,
        already_spent_usd=9.01,
        startup_overhead_seconds=60.0,
        scaledown_overhead_seconds=10.0,
    )
    sg = CloudSafeguards(tmp_path, cfg)
    assert sg.cfg.ceiling_usd == 30.0
    # Even with historical spend, a short serial phase must not trip the ceiling.
    sg.check(stage="startup")
    assert sg.projected_spent() < 30.0


def test_scaledown_overhead_accrues_once(tmp_path: Path) -> None:
    cfg = SafeguardConfig(
        ceiling_usd=30.0,
        already_spent_usd=0.0,
        startup_overhead_seconds=0.0,
        scaledown_overhead_seconds=10.0,
    )
    sg = CloudSafeguards(tmp_path, cfg)
    before = sg.run_accrued_usd
    sg.begin_phase("permutation_map", n_workers=128.0)
    sg.begin_phase("serial", n_workers=0.0)
    after = sg.run_accrued_usd
    expected_scaledown = estimate_phase_usd(
        cfg, duration_seconds=10.0, n_workers=128.0
    )
    assert after - before >= expected_scaledown * 0.99
    assert any(row["phase"] == "scaledown_overhead" for row in sg.phase_log)


def test_stop_flag_and_runtime_still_fire(tmp_path: Path) -> None:
    from routerinterp.representations.t011_r1.checkpoints import stop_flag_path

    cfg = SafeguardConfig(
        ceiling_usd=30.0,
        already_spent_usd=0.0,
        max_runtime_seconds=0.0,
        startup_overhead_seconds=0.0,
    )
    sg = CloudSafeguards(tmp_path, cfg)
    with pytest.raises(SafeguardStop, match="max runtime"):
        sg.check(stage="runtime")

    cfg2 = SafeguardConfig(
        ceiling_usd=30.0,
        already_spent_usd=0.0,
        max_runtime_seconds=86400.0,
        startup_overhead_seconds=0.0,
    )
    sg2 = CloudSafeguards(tmp_path, cfg2)
    stop_flag_path(tmp_path).write_text("stop\n", encoding="utf-8")
    with pytest.raises(SafeguardStop, match="stop flag"):
        sg2.check(stage="stop")


def test_launch_never_understates_reconciled_spend() -> None:
    source = inspect.getsource(
        __import__(
            "routerinterp.representations.t011_r1.execute_modal",
            fromlist=["launch_detached_modal_cpu"],
        ).launch_detached_modal_cpu
    )
    assert "max(float(already_spent_usd), reconciled)" in source


def test_expenditure_reconciliation_no_double_count_flag() -> None:
    root = Path(".")
    closeout = (
        root
        / "execution_records"
        / "t011_r1"
        / "closeout"
        / "FAILURE_CLOSEOUT.json"
    )
    if not closeout.is_file():
        pytest.skip("closeout unavailable")
    report = reconcile_t011_r1_expenditure(root, use_live_billing=False)
    assert report["planning_ceiling_usd"] == 30.0
    assert report["double_count_into_phase_accrual"] is False
    assert report["cumulative_spent_usd"] > 0
    assert report["remaining_headroom_usd"] == pytest.approx(
        30.0 - report["cumulative_spent_usd"]
    )
