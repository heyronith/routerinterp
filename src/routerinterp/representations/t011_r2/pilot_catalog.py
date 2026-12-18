"""Join the frozen 120-record pilot to discovery catalogs with hash gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.representations.catalog import (
    assert_discovery_row,
    load_extraction_catalogs,
    narrative_text,
)
from routerinterp.representations.identity import sha256_text
from routerinterp.representations.spec import PRIMARY_POOL
from routerinterp.representations.t011.io import refuse_test_path_open
from routerinterp.representations.t011_r2.spec import (
    EVIDENCE_DIRNAME,
    PILOT_N_RECORDS,
)


class PilotIdentityError(ValueError):
    """Raised when pilot record identity or text hashes fail verification."""


def load_pilot_manifest(root: Path) -> dict[str, Any]:
    path = root / "execution_records" / EVIDENCE_DIRNAME / "sample_pilot.json"
    if not path.is_file():
        raise PilotIdentityError(f"pilot sample missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list) or len(records) != PILOT_N_RECORDS:
        raise PilotIdentityError(
            f"pilot must retain {PILOT_N_RECORDS} records; "
            f"found {0 if not isinstance(records, list) else len(records)}"
        )
    return payload


def load_pilot_extraction_rows(root: Path) -> list[dict[str, Any]]:
    """Return discovery catalog rows for the frozen pilot, hash-verified.

    Does not open sealed test partitions. Each row includes ``raw_text`` suitable
    for Path-C ``extract_one``.
    """
    refuse_test_path_open()
    pilot = load_pilot_manifest(root)
    catalogs = load_extraction_catalogs(require_full_count=True)
    by_id = {str(row["record_id"]): row for row in catalogs[PRIMARY_POOL]}
    joined: list[dict[str, Any]] = []
    for entry in pilot["records"]:
        record_id = str(entry["record_id"])
        if record_id not in by_id:
            raise PilotIdentityError(f"pilot record missing from catalog: {record_id}")
        row = dict(by_id[record_id])
        assert_discovery_row(row, pool=PRIMARY_POOL)
        text = narrative_text(row)
        computed = sha256_text(text)
        expected = entry.get("text_sha256")
        if not expected:
            raise PilotIdentityError(f"pilot entry missing text_sha256: {record_id}")
        if computed != expected:
            raise PilotIdentityError(
                f"text_sha256 mismatch for {record_id}: "
                f"catalog/computed {computed} != pilot {expected}"
            )
        # Preserve pilot metadata for analysis stratification.
        row["pilot_text_sha256"] = expected
        row["pilot_original_session"] = entry.get("original_session")
        row["pilot_topic"] = entry.get("topic")
        row["research_category"] = entry.get(
            "research_category", row.get("research_category")
        )
        joined.append(row)
    if len({str(r["record_id"]) for r in joined}) != PILOT_N_RECORDS:
        raise PilotIdentityError("duplicate record_id after pilot join")
    return joined


def verify_artifact_text_hash(
    artifact: dict[str, Any],
    *,
    expected_text_sha256: str,
) -> None:
    observed = artifact.get("text_sha256")
    if observed != expected_text_sha256:
        raise PilotIdentityError(
            f"artifact text_sha256 mismatch for {artifact.get('record_id')}: "
            f"{observed} != {expected_text_sha256}"
        )
