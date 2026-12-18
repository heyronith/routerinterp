"""Regression tests for permutation-map stage accounting and addendum helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.representations.t011_r1.safeguards import (
    CloudSafeguards,
    SafeguardConfig,
    estimate_phase_usd,
    rate_usd_per_sec,
)
from routerinterp.representations.t011_r1.volume_store import clear_commit_hooks


@pytest.fixture(autouse=True)
def _clear_hooks() -> None:
    clear_commit_hooks()
    yield
    clear_commit_hooks()


def test_permutation_map_stage_name_recognized() -> None:
    assert CloudSafeguards.is_permutation_map_stage("permutation_map")
    assert CloudSafeguards.is_permutation_map_stage("coordinator.permutation_map")
    assert CloudSafeguards.is_permutation_map_stage("rvc.iteration_3.permutation_map")
    assert not CloudSafeguards.is_permutation_map_stage("serial")
    assert not CloudSafeguards.is_permutation_map_stage(
        "relaxation_versus_calmness.start"
    )


def test_bare_permutation_map_check_does_not_zero_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defect: stage 'permutation_map' did not match '*.permutation_map'."""
    cfg = SafeguardConfig(
        ceiling_usd=30.0,
        already_spent_usd=9.0,
        startup_overhead_seconds=0.0,
        scaledown_overhead_seconds=0.0,
    )
    clock = {"t": 1000.0}

    def fake_perf() -> float:
        return clock["t"]

    monkeypatch.setattr(
        "routerinterp.representations.t011_r1.safeguards.time.perf_counter",
        fake_perf,
    )
    sg = CloudSafeguards(tmp_path, cfg)
    sg.begin_phase("permutation_map", n_workers=128.0)
    # Advance through a realistic Modal permutation wave (~10 minutes).
    clock["t"] += 600.0
    report = sg.check(stage="permutation_map")
    assert report["phase_workers"] == 128.0
    assert report["phase"] == "permutation_map"
    # Accrual must reflect full-wave burn, not serial.
    expected = estimate_phase_usd(cfg, duration_seconds=600.0, n_workers=128.0)
    # this_run includes active partial; flush by leaving wave.
    sg.begin_phase("serial", n_workers=0.0)
    assert sg.run_accrued_usd >= expected * 0.99
    serial_only = estimate_phase_usd(cfg, duration_seconds=600.0, n_workers=0.0)
    assert sg.run_accrued_usd > serial_only * 5


def test_dotted_permutation_map_preserves_workers_for_realistic_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = SafeguardConfig(
        ceiling_usd=30.0,
        already_spent_usd=9.0,
        startup_overhead_seconds=0.0,
        scaledown_overhead_seconds=10.0,
    )
    clock = {"t": 0.0}

    def fake_perf() -> float:
        return clock["t"]

    monkeypatch.setattr(
        "routerinterp.representations.t011_r1.safeguards.time.perf_counter",
        fake_perf,
    )
    sg = CloudSafeguards(tmp_path, cfg)
    sg.begin_phase("coordinator.permutation_map", n_workers=128.0)
    clock["t"] += 570.0  # measured RVC iter perm wall ~570-620s
    sg.check(stage="coordinator.permutation_map")
    assert sg.phase_workers == 128.0
    before = sg.this_run_usd()
    clock["t"] += 30.0
    mid = sg.this_run_usd()
    assert mid > before
    wave_rate = rate_usd_per_sec(cfg, n_workers=128.0)
    assert (mid - before) == pytest.approx(30.0 * wave_rate, rel=1e-6)
    sg.begin_phase("serial", n_workers=0.0)
    # Scaledown overhead charged once when leaving the wave.
    assert any(row["phase"] == "scaledown_overhead" for row in sg.phase_log)


def test_non_map_stage_still_returns_to_serial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = SafeguardConfig(
        ceiling_usd=30.0,
        already_spent_usd=0.0,
        startup_overhead_seconds=0.0,
        scaledown_overhead_seconds=0.0,
    )
    clock = {"t": 0.0}
    monkeypatch.setattr(
        "routerinterp.representations.t011_r1.safeguards.time.perf_counter",
        lambda: clock["t"],
    )
    sg = CloudSafeguards(tmp_path, cfg)
    sg.begin_phase("permutation_map", n_workers=64.0)
    clock["t"] += 10.0
    sg.check(stage="relaxation_versus_calmness.iteration_0.complete")
    assert sg.phase_workers == 0.0
