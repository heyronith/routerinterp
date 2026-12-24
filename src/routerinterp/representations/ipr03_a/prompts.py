"""Authenticate launch-payload validation texts without opening sealed test."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_a.sampling import select_exploratory_sample
from routerinterp.representations.ipr03_a.spec import (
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
