"""Mandatory routing-integrity preflight for routing-dependent GPU stages."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r5.audit_verification import (
    FROZEN_LOCAL_AUDIT,
    FROZEN_SELECTION,
    SELECTION_FIELDS,
    compare_retrospective_hashes,
    compare_selection,
)

FROZEN_LOCAL_AUDIT_SHA256 = (
    "4c37192a4c2397363e29258fda4b8bb24e4f312b71b3feb2d1eb671741c20316"
)
FROZEN_SELECTION_SHA256 = (
    "1ec48d7d197bde2180c333421f8c1dee60c61e821d7e475e5f52f7428a6f6e7b"
)
EXPECTED_TRACES = 120


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_hashes(directory: Path) -> dict[str, str]:
    if not directory.is_dir():
        return {}
    return {
        str(path.relative_to(directory)): _sha(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def routing_integrity_preflight(
    trace_dir: Path,
    *,
    root: Path,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Require the remote traces and selection to match the frozen evidence."""
    from routerinterp.representations.ipr03_r5.expert_selection import (
        frozen_selection_record,
        select_engineering_expert,
    )
    from routerinterp.representations.ipr03_r5.routing import (
        audit_routing_trace_directory,
    )

    trace_dir = Path(trace_dir)
    root = Path(root)
    frozen_audit_path = root / FROZEN_LOCAL_AUDIT
    frozen_selection_path = root / FROZEN_SELECTION
    for path, expected, label in (
        (frozen_audit_path, FROZEN_LOCAL_AUDIT_SHA256, "frozen local routing audit"),
        (frozen_selection_path, FROZEN_SELECTION_SHA256, "frozen expert selection"),
    ):
        if not path.is_file():
            raise PreflightError(f"{label} is missing: {path}")
        if _sha(path) != expected:
            raise PreflightError(f"{label} does not match its pinned file hash")

    before = _file_hashes(trace_dir)
    frozen_audit = json.loads(frozen_audit_path.read_text(encoding="utf-8"))
    frozen_selection = json.loads(frozen_selection_path.read_text(encoding="utf-8"))
    audit = audit_routing_trace_directory(trace_dir, intervention_iteration=0)
    selection = frozen_selection_record(select_engineering_expert(trace_dir=trace_dir))
    after = _file_hashes(trace_dir)

    hashes = compare_retrospective_hashes(audit, frozen_audit)
    selection_comparison = compare_selection(
        selection, frozen_selection, source="routing_integrity_preflight"
    )
    verified = sum(row.get("status") == "verified" for row in audit.get("records", []))
    problems = []
    if audit.get("n_manifest_records") != EXPECTED_TRACES:
        problems.append("manifest record count differs from 120")
    if (
        audit.get("n_routing_files_present") != EXPECTED_TRACES
        or verified != EXPECTED_TRACES
    ):
        problems.append("not all 120 routing traces are present and verified")
    if not audit.get("ok"):
        problems.append("routing trace audit reported integrity failures")
    if audit.get("manifest_files_missing") or audit.get("files_absent_from_manifest"):
        problems.append("routing trace files differ from the manifest")
    if not hashes["all_match"] or hashes["matching_records"] != EXPECTED_TRACES:
        problems.append(
            "retrospective routing hashes differ from the frozen local audit"
        )
    if not selection_comparison["all_match"]:
        problems.append(
            "expert selection differs from frozen evidence: "
            + ", ".join(selection_comparison["mismatched_fields"])
        )
    if selection.get("selected_expert_id") != 4:
        problems.append("selected engineering expert is not expert 4")
    if before != after:
        problems.append("existing routing traces changed during the preflight")

    result = {
        "ok": not problems,
        "problems": problems,
        "trace_directory": str(trace_dir),
        "n_manifest_records": audit.get("n_manifest_records"),
        "n_routing_files_present": audit.get("n_routing_files_present"),
        "verified_records": verified,
        "retrospective_hash_comparison": {
            key: value for key, value in hashes.items() if key != "records"
        },
        "selection_comparison": {
            **selection_comparison,
            "compared_fields": list(SELECTION_FIELDS),
        },
        "frozen_local_audit_sha256": _sha(frozen_audit_path),
        "frozen_selection_sha256": _sha(frozen_selection_path),
        "existing_traces_unchanged": before == after,
        "n_trace_directory_files": len(before),
        "category_counts": audit.get("category_counts"),
        "missing_natural_categories": audit.get("missing_natural_categories"),
        "hash_provenance": "computed_during_retrospective_audit",
        "standalone_r5_2_modal_audit": "failed; this preflight does not relabel it",
    }
    if output_dir is not None:
        output_dir = Path(output_dir)
        if output_dir.resolve() == trace_dir.resolve() or (
            trace_dir.resolve() in output_dir.resolve().parents
        ):
            raise PreflightError("preflight output must be outside the trace directory")
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "routing_integrity_preflight.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
    if problems:
        raise PreflightError(
            "routing integrity preflight failed: " + "; ".join(problems)
        )
    return result
