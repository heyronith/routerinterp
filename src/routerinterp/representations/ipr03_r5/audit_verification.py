"""Compare the Modal routing audit with frozen local evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

FROZEN_LOCAL_AUDIT = Path("execution_records/ipr_03_r5/routing_trace_local_audit.json")
FROZEN_SELECTION = Path(
    "execution_records/ipr_03_r5_1/engineering_expert_selection.json"
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare_retrospective_hashes(
    remote_audit: dict[str, Any], frozen_audit: dict[str, Any]
) -> dict[str, Any]:
    remote = {row["record_id"]: row for row in remote_audit.get("records", [])}
    frozen = {row["record_id"]: row for row in frozen_audit.get("records", [])}
    rows = []
    for rid in sorted(set(remote) | set(frozen)):
        remote_row = remote.get(rid, {})
        frozen_row = frozen.get(rid, {})
        remote_hash = remote_row.get("retrospective_routing_sha256")
        frozen_hash = frozen_row.get("retrospective_routing_sha256")
        rows.append(
            {
                "record_id": rid,
                "remote_status": remote_row.get("status"),
                "frozen_status": frozen_row.get("status"),
                "remote_sha256": remote_hash,
                "frozen_sha256": frozen_hash,
                "match": bool(remote_hash)
                and remote_hash == frozen_hash
                and remote_row.get("status") == frozen_row.get("status"),
                "remote_hash_provenance": remote_row.get("hash_provenance"),
                "frozen_hash_provenance": frozen_row.get("hash_provenance"),
            }
        )
    return {
        "frozen_records": len(frozen),
        "remote_records": len(remote),
        "remote_verified_records": sum(
            row.get("status") == "verified" for row in remote.values()
        ),
        "matching_records": sum(row["match"] for row in rows),
        "mismatches": [row["record_id"] for row in rows if not row["match"]],
        "missing_from_remote": sorted(set(frozen) - set(remote)),
        "unexpected_in_remote": sorted(set(remote) - set(frozen)),
        "all_match": bool(rows) and all(row["match"] for row in rows),
        "hash_provenance": "computed_during_retrospective_audit",
        "records": rows,
    }


SELECTION_FIELDS = (
    "selected_expert_id",
    "selected_support",
    "candidates",
    "eligibility",
    "evaluation_record_ids",
    "evaluation_token_sequence_sha256",
    "selection_record_ids",
    "direction",
    "direction_sha256",
    "direction_activation_iteration",
    "selection_sha256",
    "routing_labels",
    "trace_hashes",
    "routing_manifest_sha256",
    "routing_measurement_iteration",
    "engineering_intervention_iteration",
    "layers",
    "token_policy",
    "selection_rule",
    "selection_scope",
    "n_experts_evaluated",
    "disjoint_selection_and_evaluation",
    "evaluation_reserved_before_selection",
)


def compare_selection(
    reproduced: dict[str, Any], frozen: dict[str, Any], *, source: str
) -> dict[str, Any]:
    fields = {
        field: {
            "match": reproduced.get(field) == frozen.get(field),
            "reproduced_present": field in reproduced,
            "frozen_present": field in frozen,
        }
        for field in SELECTION_FIELDS
    }
    return {
        "source": source,
        "selected_expert_id": reproduced.get("selected_expert_id"),
        "frozen_selected_expert_id": frozen.get("selected_expert_id"),
        "selected_support": reproduced.get("selected_support"),
        "n_evaluation_prompts": len(reproduced.get("evaluation_record_ids") or []),
        "direction_sha256": reproduced.get("direction_sha256"),
        "selection_sha256": reproduced.get("selection_sha256"),
        "fields": fields,
        "mismatched_fields": [
            field for field, result in fields.items() if not result["match"]
        ],
        "all_match": all(result["match"] for result in fields.values()),
        "expert_4_reproduced": reproduced.get("selected_expert_id") == 4,
    }


def verify_audit_outputs(
    root: Path,
    retrieved_dir: Path,
    *,
    execution_git_sha: str,
    local_trace_dir: Path | None = None,
) -> dict[str, Any]:
    root = Path(root)
    retrieved_dir = Path(retrieved_dir)
    frozen_audit_path = root / FROZEN_LOCAL_AUDIT
    frozen_selection_path = root / FROZEN_SELECTION
    frozen_before = {
        str(FROZEN_LOCAL_AUDIT): _sha(frozen_audit_path),
        str(FROZEN_SELECTION): _sha(frozen_selection_path),
    }
    frozen_audit = _load(frozen_audit_path)
    frozen_selection = _load(frozen_selection_path)
    remote_audit = _load(retrieved_dir / "routing_trace_audit.json")
    remote_selection = _load(retrieved_dir / "engineering_expert_selection.json")

    from routerinterp.representations.ipr03_r4.benchmark import verify_artifact_seal

    seal = verify_artifact_seal(retrieved_dir)
    hashes = compare_retrospective_hashes(remote_audit, frozen_audit)
    selections = [
        compare_selection(
            remote_selection, frozen_selection, source="modal_routing_audit_output"
        )
    ]
    if local_trace_dir is not None and Path(local_trace_dir).is_dir():
        from routerinterp.representations.ipr03_r5.expert_selection import (
            frozen_selection_record,
            select_engineering_expert,
        )

        local_reproduction = frozen_selection_record(
            select_engineering_expert(trace_dir=Path(local_trace_dir))
        )
        selections.append(
            compare_selection(
                local_reproduction,
                frozen_selection,
                source=f"local recomputation from {local_trace_dir}",
            )
        )

    invocation_path = (
        retrieved_dir / "invocations" / f"{remote_audit.get('invocation_id')}.json"
    )
    invocation = _load(invocation_path) if invocation_path.is_file() else {}
    identity = {
        "execution_git_sha_expected": execution_git_sha,
        "audit_execution_git_sha": remote_audit.get("execution_git_sha"),
        "selection_execution_git_sha": remote_selection.get("execution_git_sha"),
        "execution_git_sha_matches": (
            remote_audit.get("execution_git_sha") == execution_git_sha
            and remote_selection.get("execution_git_sha") == execution_git_sha
        ),
        "campaign_id": remote_audit.get("campaign_id"),
        "invocation_id": remote_audit.get("invocation_id"),
        "run_id": remote_audit.get("run_id"),
        "output_path": remote_audit.get("output_path"),
        "invocation_record": invocation,
    }
    integrity = remote_audit.get("existing_trace_integrity") or {}
    frozen_after = {
        str(FROZEN_LOCAL_AUDIT): _sha(frozen_audit_path),
        str(FROZEN_SELECTION): _sha(frozen_selection_path),
    }
    missing_records = [
        row.get("record_id")
        for row in remote_audit.get("records", [])
        if row.get("status") != "verified"
    ]
    return {
        "artifact_seal": seal,
        "trace_verification": {
            "expected_routing_traces": frozen_audit.get("n_manifest_records"),
            "n_manifest_records": remote_audit.get("n_manifest_records"),
            "n_routing_files_present": remote_audit.get("n_routing_files_present"),
            "n_activation_files_present": remote_audit.get(
                "n_activation_files_present"
            ),
            "manifest_files_missing": remote_audit.get("manifest_files_missing"),
            "files_absent_from_manifest": remote_audit.get(
                "files_absent_from_manifest"
            ),
            "schema_or_integrity_failures": remote_audit.get(
                "schema_or_integrity_failures"
            ),
            "records_not_verified": missing_records,
            "audit_ok": remote_audit.get("ok"),
            "all_120_verified": (
                remote_audit.get("n_manifest_records") == 120
                and remote_audit.get("n_routing_files_present") == 120
                and hashes["remote_verified_records"] == 120
                and not missing_records
            ),
        },
        "retrospective_hash_comparison": hashes,
        "selection_reproduction": selections,
        "coverage": {
            "category_counts": remote_audit.get("category_counts"),
            "discovery_category_counts": remote_audit.get("discovery_category_counts"),
            "missing_natural_categories": remote_audit.get(
                "missing_natural_categories"
            ),
            "n_natural_category_records_without_trace": remote_audit.get(
                "n_natural_category_records_without_trace"
            ),
            "natural_category_records_without_trace": remote_audit.get(
                "natural_category_records_without_trace"
            ),
        },
        "integrity_limitations": {
            "hash_statement": remote_audit.get("hash_statement"),
            "records_without_original_extraction_time_routing_seal": sum(
                not row.get("original_extraction_time_routing_seal", False)
                for row in remote_audit.get("records", [])
            ),
        },
        "existing_trace_integrity": {
            "n_files_before": integrity.get("n_files_before"),
            "n_files_after": integrity.get("n_files_after"),
            "unchanged": integrity.get("unchanged"),
        },
        "run_identity": identity,
        "frozen_artifacts": {
            "sha256_before_comparison": frozen_before,
            "sha256_after_comparison": frozen_after,
            "unchanged": frozen_before == frozen_after,
            "replaced": False,
        },
    }
