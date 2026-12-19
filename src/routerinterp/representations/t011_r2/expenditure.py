"""T011-R2 expenditure helpers: unique Modal billing, scoped ceilings.

Research-lead rules (T011-R2-B budget amendment):
- $30 is the *current* cumulative execution ceiling (not lifetime project budget).
- $15 is cumulative T011-R2 expenditure only.
- Actual spend is unique attributable Modal billing by object_id, not summed
  authorization envelopes in ``results/budget_ledger.json``.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import Ledger
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.spec import (
    PILOT_PLANNING_CEILING_USD,
    PROJECT_CUMULATIVE_CEILING_USD,
    TASK_ID,
)

T011_R2_DESCRIPTION_MARKERS = (
    "t011-r2",
    "t011_r2",
    "routerinterp-pytorch-l40s-t011-r2",
)
T011_FAMILY_DESCRIPTION_MARKERS = (
    "t011-r1",
    "t011_r1",
    "t011-r2",
    "t011_r2",
    "routerinterp-t011-r1",
    "routerinterp-pytorch-l40s-t011-r2",
)
DEFAULT_BILLING_PROFILES = ("ronithworks", "heyronith")


def _modal_bin() -> str:
    from routerinterp.representations.execute_t010_smoke import _modal_bin

    return _modal_bin()


def fetch_modal_billing_report(
    *,
    profile: str,
    start: str = "2026-12-01",
    end: str | None = None,
    resolution: str = "d",
    show_resources: bool = True,
) -> dict[str, Any]:
    """Read-only Modal billing report for one workspace profile."""
    cmd = [
        _modal_bin(),
        "billing",
        "report",
        "--profile",
        profile,
        "--start",
        start,
        "--resolution",
        resolution,
        "--json",
    ]
    if end:
        cmd.extend(["--end", end])
    if show_resources:
        cmd.append("--show-resources")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    rows: list[dict[str, Any]] = []
    parse_error = None
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout)
            if isinstance(parsed, list):
                rows = [r for r in parsed if isinstance(r, dict)]
            else:
                parse_error = f"unexpected JSON type {type(parsed).__name__}"
        except json.JSONDecodeError as exc:
            parse_error = f"{type(exc).__name__}: {exc}"
    return {
        "profile": profile,
        "cmd": cmd,
        "returncode": int(proc.returncode),
        "stderr": (proc.stderr or "")[-4000:],
        "rows": rows,
        "n_rows": len(rows),
        "parse_error": parse_error,
        "ok": proc.returncode == 0 and parse_error is None,
    }


def fetch_all_workspace_billing(
    *,
    profiles: Iterable[str] = DEFAULT_BILLING_PROFILES,
    start: str = "2026-12-01",
    end: str | None = None,
    resolution: str = "d",
) -> dict[str, Any]:
    reports = [
        fetch_modal_billing_report(
            profile=p, start=start, end=end, resolution=resolution
        )
        for p in profiles
    ]
    ok = all(bool(r.get("ok")) for r in reports)
    return {
        "ok": ok,
        "profiles": list(profiles),
        "start": start,
        "end": end,
        "resolution": resolution,
        "reports": reports,
        "uncertain": not ok,
    }


def fetch_recent_hourly_workspace_billing(
    *,
    profiles: Iterable[str] = DEFAULT_BILLING_PROFILES,
    start: str | None = None,
    end: str | None = None,
) -> dict[str, Any]:
    """Hourly billing for a short recent window (same-day app closeout).

    Modal daily aggregates can omit same-day ``object_id`` rows; hourly with a
    short start window surfaces them without double-counting long daily history.
    """
    from datetime import UTC, datetime, timedelta

    if start is None:
        start = (datetime.now(UTC) - timedelta(days=2)).strftime("%Y-%m-%d")
    return fetch_all_workspace_billing(
        profiles=profiles, start=start, end=end, resolution="h"
    )


def _row_cost(row: Mapping[str, Any]) -> float:
    return float(row.get("cost") or 0.0)


def _row_object_id(row: Mapping[str, Any]) -> str:
    return str(row.get("object_id") or "").strip() or "unknown"


def _row_description(row: Mapping[str, Any]) -> str:
    return str(row.get("description") or "")


def _matches_markers(description: str, markers: tuple[str, ...]) -> bool:
    text = description.lower()
    return any(marker in text for marker in markers)


def dedupe_billing_rows(
    rows: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Collapse overlapping exports by (object_id, interval_start, resource)."""
    by_key: dict[tuple[str, str | None, str], dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        key = (
            _row_object_id(row),
            str(row.get("interval_start")) if row.get("interval_start") else None,
            str(row.get("resource") or ""),
        )
        enriched = dict(row)
        by_key[key] = enriched
    return list(by_key.values())


def unique_billing_by_object(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Deduplicate spend by Modal object_id (app id).

    Overlapping archived exports (month + post-run) are first collapsed by
    ``(object_id, interval_start, resource)`` so the same charge is not summed
    twice (R2-F3).
    """
    by: dict[str, dict[str, Any]] = {}
    for row in dedupe_billing_rows(rows):
        oid = _row_object_id(row)
        cost = _row_cost(row)
        desc = _row_description(row)
        entry = by.setdefault(
            oid,
            {
                "object_id": oid,
                "cost_usd": 0.0,
                "descriptions": set(),
                "resources": set(),
                "profiles": set(),
            },
        )
        entry["cost_usd"] = float(entry["cost_usd"]) + cost
        entry["descriptions"].add(desc)
        if row.get("resource"):
            entry["resources"].add(str(row["resource"]))
        if row.get("_profile"):
            entry["profiles"].add(str(row["_profile"]))
    out: dict[str, dict[str, Any]] = {}
    for oid, entry in sorted(by.items()):
        out[oid] = {
            "object_id": oid,
            "cost_usd": round(float(entry["cost_usd"]), 6),
            "descriptions": sorted(entry["descriptions"]),
            "resources": sorted(entry["resources"]),
            "profiles": sorted(entry["profiles"]),
        }
    return out


def flatten_billing_rows(fetch_payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for report in fetch_payload.get("reports") or []:
        profile = str(report.get("profile") or "")
        for row in report.get("rows") or []:
            if not isinstance(row, dict):
                continue
            enriched = dict(row)
            enriched["_profile"] = profile
            rows.append(enriched)
    return rows


def filter_unique_by_markers(
    unique: Mapping[str, Mapping[str, Any]],
    markers: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for oid, entry in unique.items():
        descs = " ".join(entry.get("descriptions") or [])
        if _matches_markers(descs, markers):
            out[oid] = dict(entry)
    return out


def sum_unique_usd(unique: Mapping[str, Mapping[str, Any]]) -> float:
    return round(sum(float(v.get("cost_usd") or 0.0) for v in unique.values()), 6)


def ledger_reservations_usd(*, prefix: str | None = None) -> float:
    ledger = Ledger.load()
    if prefix is None:
        return round(float(sum(ledger.reserved.values())), 6)
    total = 0.0
    for key, value in ledger.reserved.items():
        if str(key).startswith(prefix):
            total += float(value)
    return round(total, 6)


def t011_r2_already_spent_usd(
    *,
    billing_unique: Mapping[str, Mapping[str, Any]] | None = None,
    include_reservations: bool = True,
) -> dict[str, Any]:
    """T011-R2-scoped already spent from unique billing (+ optional reservations)."""
    if billing_unique is None:
        raise PreflightError(
            "t011_r2_already_spent_usd requires reconciled billing_unique"
        )
    scoped = filter_unique_by_markers(billing_unique, T011_R2_DESCRIPTION_MARKERS)
    billed = sum_unique_usd(scoped)
    reserved = (
        ledger_reservations_usd(prefix="T011-R2") if include_reservations else 0.0
    )
    return {
        "scope": "T011-R2",
        "billed_usd": billed,
        "reserved_usd": reserved,
        "already_spent_usd": round(billed + reserved, 6),
        "by_object_usd": {k: v["cost_usd"] for k, v in scoped.items()},
        "n_objects": len(scoped),
        "ceiling_usd": float(PILOT_PLANNING_CEILING_USD),
    }


def project_already_spent_usd(
    *,
    billing_unique: Mapping[str, Mapping[str, Any]] | None = None,
    include_reservations: bool = True,
) -> dict[str, Any]:
    """Current $30 ceiling already spent: unique T011-family billing."""
    if billing_unique is None:
        raise PreflightError(
            "project_already_spent_usd requires reconciled billing_unique"
        )
    scoped = filter_unique_by_markers(
        billing_unique, T011_FAMILY_DESCRIPTION_MARKERS
    )
    billed = sum_unique_usd(scoped)
    reserved = ledger_reservations_usd(prefix="T011") if include_reservations else 0.0
    return {
        "scope": "T011_current_execution_ceiling",
        "billed_usd": billed,
        "reserved_usd": reserved,
        "already_spent_usd": round(billed + reserved, 6),
        "by_object_usd": {k: v["cost_usd"] for k, v in scoped.items()},
        "n_objects": len(scoped),
        "ceiling_usd": float(PROJECT_CUMULATIVE_CEILING_USD),
        "attribution": (
            "Unique Modal object_id costs whose descriptions match T011-R1/R2 "
            "markers; authorization envelopes are not summed."
        ),
    }


def reconcile_project_expenditure(
    *,
    fetch_payload: Mapping[str, Any] | None = None,
    profiles: Iterable[str] = DEFAULT_BILLING_PROFILES,
    start: str = "2026-12-01",
    end: str | None = None,
) -> dict[str, Any]:
    """Build attributable unique-billing reconciliation for dual ceilings."""
    from routerinterp.representations.t011_r2.safeguards import (
        assert_cumulative_budget,
        estimate_pilot_expenditure,
    )

    fetch = fetch_payload or fetch_all_workspace_billing(
        profiles=profiles, start=start, end=end
    )
    if fetch.get("uncertain"):
        return {
            "ok": False,
            "uncertain": True,
            "error": "one or more Modal billing fetches failed or were unparsable",
            "fetch": fetch,
            "task": TASK_ID,
        }
    rows = flatten_billing_rows(fetch)
    unique_all = unique_billing_by_object(rows)
    t011_r2 = t011_r2_already_spent_usd(billing_unique=unique_all)
    project = project_already_spent_usd(billing_unique=unique_all)
    envelope = float(
        estimate_pilot_expenditure()["paired_sessions_envelope_usd"]
    )
    try:
        gate_t011_r2 = assert_cumulative_budget(
            projected_usd=envelope,
            already_spent_usd=t011_r2["already_spent_usd"],
            ceiling_usd=PILOT_PLANNING_CEILING_USD,
        )
        t011_r2_ok = True
        t011_r2_error = None
    except PreflightError as exc:
        gate_t011_r2 = None
        t011_r2_ok = False
        t011_r2_error = str(exc)
    try:
        gate_project = assert_cumulative_budget(
            projected_usd=envelope,
            already_spent_usd=project["already_spent_usd"],
            ceiling_usd=PROJECT_CUMULATIVE_CEILING_USD,
        )
        project_ok = True
        project_error = None
    except PreflightError as exc:
        gate_project = None
        project_ok = False
        project_error = str(exc)

    workspace_total = sum_unique_usd(unique_all)
    return {
        "ok": bool(t011_r2_ok and project_ok and not fetch.get("uncertain")),
        "uncertain": bool(fetch.get("uncertain")),
        "task": TASK_ID,
        "source": "modal_billing_unique_object_id",
        "fetch": {
            "ok": fetch.get("ok"),
            "profiles": fetch.get("profiles"),
            "start": fetch.get("start"),
            "end": fetch.get("end"),
            "n_rows": len(rows),
            "report_ok": [bool(r.get("ok")) for r in (fetch.get("reports") or [])],
        },
        "workspace_unique_total_usd": workspace_total,
        "workspace_unique_n_objects": len(unique_all),
        "workspace_unique_note": (
            "All-workspace unique object totals are informational and are NOT "
            "the $30 current execution ceiling basis (not lifetime budget)."
        ),
        "t011_r2": t011_r2,
        "project_current_ceiling": project,
        "envelope_usd": envelope,
        "gates": {
            "t011_r2_15": {
                "ok": t011_r2_ok,
                "error": t011_r2_error,
                "result": gate_t011_r2,
            },
            "project_30": {
                "ok": project_ok,
                "error": project_error,
                "result": gate_project,
            },
        },
        "ledger_preserved": True,
        "ledger_note": (
            "results/budget_ledger.json authorization envelopes are preserved "
            "and are not used as the already_spent basis for these gates."
        ),
        "by_object_all_usd": {
            k: v["cost_usd"] for k, v in unique_all.items()
        },
        "billing_unique": unique_all,
    }


def assert_dual_budget_gates(
    *,
    projected_usd: float,
    billing_unique: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Refuse launch unless both independent cumulative ceilings pass."""
    from routerinterp.representations.t011_r2.safeguards import assert_cumulative_budget

    t011_r2 = t011_r2_already_spent_usd(billing_unique=billing_unique)
    project = project_already_spent_usd(billing_unique=billing_unique)
    g15 = assert_cumulative_budget(
        projected_usd=projected_usd,
        already_spent_usd=t011_r2["already_spent_usd"],
        ceiling_usd=PILOT_PLANNING_CEILING_USD,
    )
    g30 = assert_cumulative_budget(
        projected_usd=projected_usd,
        already_spent_usd=project["already_spent_usd"],
        ceiling_usd=PROJECT_CUMULATIVE_CEILING_USD,
    )
    return {
        "ok": True,
        "t011_r2": t011_r2,
        "project_current_ceiling": project,
        "gate_t011_r2": g15,
        "gate_project": g30,
        "projected_usd": float(projected_usd),
    }


def refresh_expenditure_snapshot(
    *,
    fetch_payload: Mapping[str, Any] | None = None,
    billing_unique: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Refresh attributable spend from Modal billing (or an injected snapshot).

    Production must pass a live ``fetch_payload`` or omit both args to load the
    archived unique billing. Callers must not invent already-spent figures.
    """
    if billing_unique is None:
        if fetch_payload is not None:
            if fetch_payload.get("uncertain") or not fetch_payload.get("ok", True):
                raise PreflightError(
                    "refusing reservation: Modal billing refresh uncertain/failed"
                )
            billing_unique = unique_billing_by_object(
                flatten_billing_rows(fetch_payload)
            )
        else:
            billing_unique = load_archived_billing_unique()
    sep = expenditure_separation_report(billing_unique=billing_unique)
    return {
        "ok": True,
        "billing_unique": dict(billing_unique),
        "t011_r2_already_spent_usd": float(
            sep["t011_r2_attributable_usd"]["already_spent_usd"]
        ),
        "t011_family_already_spent_usd": float(
            sep["t011_family_attributable_usd"]["already_spent_usd"]
        ),
        "separation": sep,
        "source": "refreshed_modal_or_archived_unique_billing",
    }


def measure_app_billing(
    app_id: str,
    *,
    fetch_payload: Mapping[str, Any] | None = None,
    billing_unique: Mapping[str, Mapping[str, Any]] | None = None,
    require_present: bool = True,
) -> dict[str, Any]:
    """Return measured spend for one Modal app_id from unique object billing.

    Never accepts a caller-supplied USD estimate — only billing rows keyed by
    ``object_id`` / ``app_id``. When a live fetch misses the app under daily
    resolution, retries a short hourly window (same-day apps).
    """
    app_id = str(app_id)
    if not app_id:
        raise PreflightError("measure_app_billing requires app_id")
    source = "modal_billing_unique_object_id"
    if billing_unique is None:
        if fetch_payload is None:
            fetch_payload = fetch_all_workspace_billing()
        if fetch_payload.get("uncertain") or not fetch_payload.get("ok", True):
            raise PreflightError(
                f"Modal billing fetch failed/uncertain for app_id={app_id}"
            )
        billing_unique = unique_billing_by_object(flatten_billing_rows(fetch_payload))
        if app_id not in billing_unique:
            hourly = fetch_recent_hourly_workspace_billing()
            if hourly.get("uncertain") or not hourly.get("ok", True):
                raise PreflightError(
                    f"Modal hourly billing fetch failed/uncertain for app_id={app_id}"
                )
            billing_unique = unique_billing_by_object(flatten_billing_rows(hourly))
            source = "modal_billing_unique_object_id_hourly_recent"
    entry = billing_unique.get(app_id)
    if entry is None:
        if require_present:
            raise PreflightError(
                f"no Modal billing rows for app_id={app_id}; "
                "refusing caller-supplied expenditure substitute"
            )
        return {
            "ok": False,
            "app_id": app_id,
            "measured_usd": None,
            "present": False,
            "source": source,
        }
    measured = float(entry.get("cost_usd") or 0.0)
    return {
        "ok": True,
        "app_id": app_id,
        "measured_usd": measured,
        "present": True,
        "unique_entry": dict(entry),
        "source": source,
        "uncertain": False,
    }


def reserve_t011_r2_launch(
    *,
    run_id: str,
    amount_usd: float,
) -> dict[str, Any]:
    """Record an outstanding reservation without consuming or resetting history."""
    from routerinterp.execution.approvals import exclusive_ledger, ledger_path

    target = ledger_path()
    with exclusive_ledger(target):
        ledger = Ledger.load(target)
        if run_id in ledger.consumed:
            raise PreflightError(f"run_id already consumed: {run_id}")
        if run_id in ledger.reserved:
            raise PreflightError(f"run_id already reserved: {run_id}")
        ledger.reserved[run_id] = float(amount_usd)
        ledger.save(target)
    return {
        "ok": True,
        "run_id": run_id,
        "reserved_usd": float(amount_usd),
        "ledger_path": str(target),
    }


def billing_rows_from_saved_reports(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Load previously archived billing JSON lists (for offline tests)."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise PreflightError(f"billing file is not a list: {path}")
        profile = Path(path).name.split("_")[0]
        for row in payload:
            if isinstance(row, dict):
                enriched = dict(row)
                enriched["_profile"] = profile
                rows.append(enriched)
    return rows


def archived_billing_raw_paths() -> list[Path]:
    """Month exports plus post-run billing (R2-F3 expenditure reconciliation)."""
    from routerinterp.datasets.paths import repo_root
    from routerinterp.representations.t011_r2.spec import (
        EVIDENCE_DIRNAME,
        PAIRED_EXTRACTION_DIRNAME,
    )

    raw = (
        repo_root()
        / "execution_records"
        / EVIDENCE_DIRNAME
        / PAIRED_EXTRACTION_DIRNAME
        / "billing_raw"
    )
    paths = [
        raw / "ronithworks_2026-12.json",
        raw / "heyronith_2026-12.json",
        raw / "ronithworks_post_run.json",
        raw / "heyronith_post_run.json",
    ]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise PreflightError(
            "archived Modal billing raw missing; reconcile before launch: "
            + ", ".join(str(p) for p in missing)
        )
    return paths


def load_archived_billing_unique() -> dict[str, dict[str, Any]]:
    """Load unique object_id billing from the attributable reconciliation archive."""
    rows = billing_rows_from_saved_reports(archived_billing_raw_paths())
    return unique_billing_by_object(rows)


def expenditure_separation_report(
    *,
    billing_unique: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Separate T011-family, lifetime workspace, reservations, and envelopes.

    Authorization envelopes in ``results/budget_ledger.json`` are provenance only
    and are never treated as attributable Modal spend for ceiling gates.
    """
    from routerinterp.representations.t011_r2.safeguards import ledger_already_spent_usd

    unique = billing_unique or load_archived_billing_unique()
    t011_r2 = t011_r2_already_spent_usd(billing_unique=unique)
    t011_family = project_already_spent_usd(billing_unique=unique)
    workspace_total = sum_unique_usd(unique)
    ledger = Ledger.load()
    return {
        "t011_r2_attributable_usd": t011_r2,
        "t011_family_attributable_usd": t011_family,
        "project_lifetime_workspace_unique_usd": {
            "already_spent_usd": workspace_total,
            "n_objects": len(unique),
            "note": (
                "Unique object_id total across reconciled workspace profiles; "
                "informational lifetime figure, not the $30 current T011 ceiling."
            ),
        },
        "outstanding_reservations_usd": {
            "all": ledger_reservations_usd(),
            "t011_prefix": ledger_reservations_usd(prefix="T011"),
            "t011_r2_prefix": ledger_reservations_usd(prefix="T011-R2"),
            "reserved": dict(ledger.reserved),
        },
        "authorization_envelopes_usd": {
            "consumed_sum": float(sum(ledger.consumed.values())),
            "helper_ledger_already_spent_usd": float(ledger_already_spent_usd()),
            "consumed": dict(ledger.consumed),
            "note": (
                "Authorization envelopes are historical planning/consume rows; "
                "they must not be summed as Modal-attributable spend for dual gates."
            ),
        },
        "ceilings": {
            "t011_r2_usd": float(PILOT_PLANNING_CEILING_USD),
            "project_current_t011_family_usd": float(PROJECT_CUMULATIVE_CEILING_USD),
        },
    }
