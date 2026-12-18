"""T011-R2-B budget reconciliation and dual-ceiling regression tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.expenditure import (
    T011_FAMILY_DESCRIPTION_MARKERS,
    T011_R2_DESCRIPTION_MARKERS,
    assert_dual_budget_gates,
    billing_rows_from_saved_reports,
    filter_unique_by_markers,
    project_already_spent_usd,
    reconcile_project_expenditure,
    sum_unique_usd,
    t011_r2_already_spent_usd,
    unique_billing_by_object,
)
from routerinterp.representations.t011_r2.spec import (
    PILOT_PLANNING_CEILING_USD,
    PROJECT_CUMULATIVE_CEILING_USD,
)


def _saved_billing_paths() -> list[Path]:
    raw = (
        repo_root()
        / "execution_records"
        / "t011_r2"
        / "paired_extraction"
        / "billing_raw"
    )
    paths = [
        raw / "ronithworks_2026-12.json",
        raw / "heyronith_2026-12.json",
    ]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        pytest.skip(f"billing raw missing: {missing}")
    return paths


def test_unique_billing_deduplicates_object_ids() -> None:
    rows = [
        {
            "object_id": "ap-AAA",
            "description": "routerinterp-t011-r1-cpu",
            "cost": "1.5",
            "resource": "CPU",
            "_profile": "ronithworks",
        },
        {
            "object_id": "ap-AAA",
            "description": "routerinterp-t011-r1-cpu",
            "cost": "0.5",
            "resource": "Memory",
            "_profile": "ronithworks",
        },
        {
            "object_id": "ap-BBB",
            "description": "routerinterp-pytorch-l40s-t010-extraction",
            "cost": "9.0",
            "resource": "L40S",
            "_profile": "ronithworks",
        },
    ]
    unique = unique_billing_by_object(rows)
    assert unique["ap-AAA"]["cost_usd"] == pytest.approx(2.0)
    assert sum_unique_usd(unique) == pytest.approx(11.0)
    assert len(unique) == 2
    # Resource-split rows for one object_id collapse to one unique entry.
    assert set(unique["ap-AAA"]["resources"]) == {"CPU", "Memory"}


def test_scoped_expenditure_excludes_other_tasks() -> None:
    rows = [
        {
            "object_id": "ap-R1",
            "description": "routerinterp-t011-r1-cpu",
            "cost": "12.0",
            "_profile": "ronithworks",
        },
        {
            "object_id": "ap-R2",
            "description": "routerinterp-pytorch-l40s-t011-r2-extraction",
            "cost": "1.0",
            "_profile": "ronithworks",
        },
        {
            "object_id": "ap-T010",
            "description": "routerinterp-pytorch-l40s-t010-extraction",
            "cost": "5.0",
            "_profile": "ronithworks",
        },
    ]
    unique = unique_billing_by_object(rows)
    r2 = t011_r2_already_spent_usd(
        billing_unique=unique, include_reservations=False
    )
    project = project_already_spent_usd(
        billing_unique=unique, include_reservations=False
    )
    assert r2["already_spent_usd"] == pytest.approx(1.0)
    assert project["already_spent_usd"] == pytest.approx(13.0)
    assert "ap-T010" not in project["by_object_usd"]
    assert "ap-T010" not in r2["by_object_usd"]


def test_dual_gates_pass_and_fail() -> None:
    unique = unique_billing_by_object(
        [
            {
                "object_id": "ap-R1",
                "description": "routerinterp-t011-r1-cpu",
                "cost": "12.0",
                "_profile": "ronithworks",
            }
        ]
    )
    ok = assert_dual_budget_gates(projected_usd=3.4456, billing_unique=unique)
    assert ok["ok"] is True
    assert ok["gate_t011_r2"]["ceiling_usd"] == PILOT_PLANNING_CEILING_USD
    assert ok["gate_project"]["ceiling_usd"] == PROJECT_CUMULATIVE_CEILING_USD

    too_much = unique_billing_by_object(
        [
            {
                "object_id": "ap-R1",
                "description": "routerinterp-t011-r1-cpu",
                "cost": "28.0",
                "_profile": "ronithworks",
            }
        ]
    )
    with pytest.raises(PreflightError, match="exceeds ceiling"):
        assert_dual_budget_gates(projected_usd=3.4456, billing_unique=too_much)

    r2_too_much = unique_billing_by_object(
        [
            {
                "object_id": "ap-R2",
                "description": "routerinterp-pytorch-l40s-t011-r2-extraction",
                "cost": "14.0",
                "_profile": "ronithworks",
            }
        ]
    )
    with pytest.raises(PreflightError, match="exceeds ceiling"):
        assert_dual_budget_gates(
            projected_usd=3.4456, billing_unique=r2_too_much
        )


def test_unresolved_billing_marks_uncertain() -> None:
    payload = reconcile_project_expenditure(
        fetch_payload={
            "ok": False,
            "uncertain": True,
            "profiles": ["ronithworks"],
            "start": "2026-12-01",
            "end": None,
            "reports": [
                {
                    "ok": False,
                    "profile": "ronithworks",
                    "rows": [],
                    "parse_error": "boom",
                }
            ],
        }
    )
    assert payload["ok"] is False
    assert payload["uncertain"] is True


def test_saved_workspace_billing_reconciles_under_both_ceilings() -> None:
    paths = _saved_billing_paths()
    rows = billing_rows_from_saved_reports(paths)
    unique = unique_billing_by_object(rows)
    family = filter_unique_by_markers(unique, T011_FAMILY_DESCRIPTION_MARKERS)
    r2 = filter_unique_by_markers(unique, T011_R2_DESCRIPTION_MARKERS)
    assert sum_unique_usd(r2) == pytest.approx(0.0)
    assert sum_unique_usd(family) == pytest.approx(12.19196, rel=1e-5)
    gates = assert_dual_budget_gates(
        projected_usd=3.4455992, billing_unique=unique
    )
    assert gates["ok"] is True
    # Informational: all-workspace unique exceeds $30, but is not the gate basis.
    assert sum_unique_usd(unique) > PROJECT_CUMULATIVE_CEILING_USD


def test_duplicate_cumulative_billing_uses_unique_object_not_envelopes() -> None:
    """Authorization envelopes must not be summed as already_spent.

    Historical T011-R1 billed spend equals the ledger consume for that run_id.
    Summing all ledger envelopes (T010 smokes + T011-R1) double-counts relative
    to the $30 *current* T011-family billing ceiling and incorrectly blocks.
    """
    paths = _saved_billing_paths()
    unique = unique_billing_by_object(billing_rows_from_saved_reports(paths))
    project = project_already_spent_usd(
        billing_unique=unique, include_reservations=False
    )
    # Unique attributable T011-family billing.
    assert project["already_spent_usd"] == pytest.approx(12.19196, rel=1e-5)
    # Naïve envelope sum from the preserved ledger snapshot.
    ledger = json.loads(
        (
            repo_root()
            / "execution_records"
            / "t011_r2"
            / "paired_extraction"
            / "ledger_original_preserved.json"
        ).read_text(encoding="utf-8")
    )
    envelope_sum = float(sum(ledger["consumed"].values()))
    assert envelope_sum == pytest.approx(27.9204842, rel=1e-5)
    # Envelope sum + pilot would exceed $30; unique billing + pilot must pass.
    envelope = 3.4455992
    assert envelope_sum + envelope > PROJECT_CUMULATIVE_CEILING_USD
    gates = assert_dual_budget_gates(projected_usd=envelope, billing_unique=unique)
    assert gates["ok"] is True
    assert gates["gate_project"]["cumulative_usd"] < PROJECT_CUMULATIVE_CEILING_USD


def test_unresolved_reservation_counts_toward_ceilings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from routerinterp.execution import approvals as approvals_mod
    from routerinterp.execution.approvals import Ledger

    ledger_file = tmp_path / "budget_ledger.json"
    Ledger(
        consumed={}, reserved={"T011-R2-B-paired-path-c-extraction": 3.4456}
    ).save(ledger_file)
    monkeypatch.setattr(approvals_mod, "ledger_path", lambda: ledger_file)

    unique = unique_billing_by_object(
        [
            {
                "object_id": "ap-R2",
                "description": "routerinterp-pytorch-l40s-t011-r2-extraction",
                "cost": "1.0",
                "_profile": "ronithworks",
            }
        ]
    )
    scoped = t011_r2_already_spent_usd(
        billing_unique=unique, include_reservations=True
    )
    assert scoped["billed_usd"] == pytest.approx(1.0)
    assert scoped["reserved_usd"] == pytest.approx(3.4456)
    assert scoped["already_spent_usd"] == pytest.approx(4.4456)
