"""Join the frozen 120-record pilot to discovery catalogs with hash gates.

CI and offline environments lack ``data/prepared/development/records.jsonl``
(gitignored). The committed fixture
``tests/fixtures/t011_r2_pilot_discovery_rows.json`` carries the frozen pilot
discovery rows only (no sealed test content). When the full development
catalog is present, an optional cross-check verifies fixture identity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.datasets.isolation import development_path
from routerinterp.datasets.paths import repo_root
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

PILOT_FIXTURE_RELPATH = Path("tests/fixtures/t011_r2_pilot_discovery_rows.json")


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


def load_pilot_fixture_rows(root: Path | None = None) -> list[dict[str, Any]]:
    """Load the committed frozen-pilot discovery fixture (CI-safe)."""
    base = root or repo_root()
    path = base / PILOT_FIXTURE_RELPATH
    if not path.is_file():
        raise PilotIdentityError(f"pilot discovery fixture missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list) or len(records) != PILOT_N_RECORDS:
        raise PilotIdentityError(
            f"pilot fixture must contain {PILOT_N_RECORDS} records; "
            f"found {0 if not isinstance(records, list) else len(records)}"
        )
    cleaned: list[dict[str, Any]] = []
    for row in records:
        assert_discovery_row(row, pool=PRIMARY_POOL)
        narrative_text(row)
        cleaned.append(dict(row))
    return cleaned


def _cross_check_against_development_catalog(
    fixture_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """When development data exists, verify fixture texts match the catalog."""
    if not development_path().is_file():
        return {
            "checked": False,
            "reason": "development_catalog_absent",
        }
    catalogs = load_extraction_catalogs(require_full_count=True)
    by_id = {str(row["record_id"]): row for row in catalogs[PRIMARY_POOL]}
    mismatches: list[str] = []
    for row in fixture_rows:
        rid = str(row["record_id"])
        if rid not in by_id:
            mismatches.append(f"missing:{rid}")
            continue
        catalog_text = narrative_text(by_id[rid])
        if catalog_text != narrative_text(row):
            mismatches.append(f"text_mismatch:{rid}")
    if mismatches:
        raise PilotIdentityError(
            "pilot fixture diverges from development catalog: "
            + ", ".join(mismatches[:5])
        )
    return {
        "checked": True,
        "n_records": len(fixture_rows),
        "source": "development_catalog_cross_check",
    }


def load_pilot_extraction_rows(
    root: Path,
    *,
    cross_check_development: bool = True,
) -> list[dict[str, Any]]:
    """Return discovery rows for the frozen pilot, hash-verified.

    Uses the committed pilot fixture so CI never needs sealed or full
    development JSONL. Does not open sealed test partitions.
    """
    refuse_test_path_open()
    pilot = load_pilot_manifest(root)
    fixture_rows = load_pilot_fixture_rows(root)
    if cross_check_development:
        _cross_check_against_development_catalog(fixture_rows)
    by_id = {str(row["record_id"]): row for row in fixture_rows}
    joined: list[dict[str, Any]] = []
    for entry in pilot["records"]:
        record_id = str(entry["record_id"])
        if record_id not in by_id:
            raise PilotIdentityError(f"pilot record missing from fixture: {record_id}")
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
                f"fixture/computed {computed} != pilot {expected}"
            )
        row["pilot_text_sha256"] = expected
        row["pilot_original_session"] = entry.get("original_session")
        row["pilot_topic"] = entry.get("topic")
        row["research_category"] = entry.get(
            "research_category", row.get("research_category")
        )
        row["text_sha256"] = expected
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
