"""Authenticate launch-payload validation texts without opening sealed test."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from routerinterp.datasets.isolation import development_path
from routerinterp.datasets.sample import canonical_jsonl_hash
from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_a.sampling import select_exploratory_sample
from routerinterp.representations.ipr03_a.spec import (
    DEVELOPMENT_HASH_PIN,
    N_PROMPTS,
    SAMPLE_RECORD_IDS_SHA256,
)


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def authenticate_validation_prompts(
    payload: dict[str, Any],
    *,
    root: Path | None = None,
) -> list[dict[str, Any]]:
    if payload.get("sealed_test") or payload.get("test_texts"):
        raise PreflightError("exploratory pilot refuses sealed-test access")
    sample = select_exploratory_sample(root)
    if sample["record_ids_sha256"] != SAMPLE_RECORD_IDS_SHA256:
        raise PreflightError("sample record-id hash differs from the pin")
    supplied = payload.get("validation_prompts")
    if not isinstance(supplied, list) or not supplied:
        raise PreflightError(
            "production worker requires authenticated validation prompt texts"
        )
    by_id: dict[str, dict[str, Any]] = {}
    for row in supplied:
        record_id = str(row.get("record_id") or "")
        text = row.get("text")
        if not record_id or not isinstance(text, str) or not text:
            raise PreflightError("validation prompt payload is incomplete")
        if record_id.startswith("ep-test-") or "test_sealed" in record_id:
            raise PreflightError("sealed-test record id present in launch payload")
        by_id[record_id] = {"record_id": record_id, "text": text}
    authenticated = []
    for record in sample["records"]:
        record_id = str(record["record_id"])
        if record_id not in by_id:
            raise PreflightError(
                f"launch payload omits locked validation prompt {record_id}"
            )
        text = by_id[record_id]["text"]
        digest = _sha_text(text)
        if digest != str(record["text_hash"]):
            raise PreflightError(
                f"validation text hash differs from membership for {record_id}"
            )
        authenticated.append(
            {
                "record_id": record_id,
                "topic": str(record["topic_or_scenario_family"]),
                "text": text,
                "text_sha256": digest,
            }
        )
    if len(authenticated) != N_PROMPTS:
        raise PreflightError("authenticated validation prompt count is not 24")
    return authenticated


def development_records_path(root: Path | None = None) -> Path:
    env = os.environ.get("ROUTERINTERP_DEVELOPMENT_RECORDS")
    if env:
        return Path(env)
    if root is not None:
        candidate = Path(root) / "data" / "prepared" / "development" / "records.jsonl"
        if candidate.is_file():
            return candidate
    return development_path()


def load_development_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise PreflightError(f"development records are missing: {path}")
    if "test_sealed" in str(path):
        raise PreflightError("sealed-test access remains unauthorized")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("partition") == "test":
                raise PreflightError("sealed test partition refused")
            rows.append(row)
    if canonical_jsonl_hash(rows) != DEVELOPMENT_HASH_PIN:
        raise PreflightError("development dataset hash differs from the pin")
    return rows


def load_authenticated_validation_prompts(
    *,
    root: Path | None = None,
    records_path: Path | None = None,
) -> list[dict[str, Any]]:
    path = Path(records_path or development_records_path(root or repo_root()))
    rows = load_development_records(path)
    by_id = {}
    for row in rows:
        if row.get("partition") != "validation":
            continue
        record_id = str(row.get("record_id") or "")
        text = row.get("raw_text")
        if record_id and isinstance(text, str) and text:
            by_id[record_id] = {"record_id": record_id, "text": text}
    return authenticate_validation_prompts(
        {"validation_prompts": list(by_id.values())},
        root=root,
    )


def redacted_validation_prompts(
    prompts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "record_id": row["record_id"],
            "text_sha256": row.get("text_sha256")
            or hashlib.sha256(str(row["text"]).encode("utf-8")).hexdigest(),
        }
        for row in prompts
    ]
