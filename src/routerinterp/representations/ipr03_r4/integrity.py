"""Discovery input integrity.

Production inputs are authenticated against committed T010-B-R1 extraction
records. Fixture inputs use a separate privilege that the payload cannot grant.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.spec import (
    ANALYSIS_ITERATIONS,
    EXPECTED_CATEGORY_COUNT,
    REQUIRED_CATEGORIES,
)

COMMITTED_EXTRACTION_ROOT = Path(
    "execution_records/t010_b_r1/artifacts/extraction/primary"
)


def _sha_text(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


def _sha_row(row: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()


def _manifest_digest(manifest: dict[str, Any]) -> str:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


@lru_cache(maxsize=1)
def load_committed_discovery_evidence() -> dict[str, dict[str, Any]]:
    """Load primary discovery records authenticated by the pinned manifest.

    Authentication uses the pinned manifest and file hashes. It does not invoke
    Git, so it works in the packaged Modal runtime.
    """
    from routerinterp.representations.ipr03_r4.benchmark import (
        DISCOVERY_RECORDS,
        load_manifest_authenticated_evidence,
        runtime_root,
    )

    root = runtime_root()
    directory = root / COMMITTED_EXTRACTION_ROOT
    if not directory.is_dir():
        raise PreflightError(f"committed discovery evidence missing: {directory}")
    evidence = load_manifest_authenticated_evidence(root)
    if len(evidence) != DISCOVERY_RECORDS:
        raise PreflightError(
            f"committed discovery evidence contains {len(evidence)} records, "
            f"expected {DISCOVERY_RECORDS}"
        )
    for rid, row in evidence.items():
        if row.get("partition") != "discovery" or row.get("pool") != "primary":
            raise PreflightError(f"record {rid} is not primary discovery evidence")
    return evidence


def _check_common(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    required = ("records", "texts", "topics", "features_by_iter", "committed_manifest")
    missing = [k for k in required if k not in payload]
    if missing:
        raise PreflightError(f"CPU worker missing inputs: {missing}")
    records = payload["records"]
    texts = payload["texts"]
    topics = payload["topics"]
    if not (len(records) == len(texts) == len(topics)):
        raise PreflightError("records/texts/topics length mismatch")
    ids = [str(r.get("record_id") or "") for r in records]
    if any(not i for i in ids):
        raise PreflightError("every record requires record_id")
    if len(ids) != len(set(ids)):
        raise PreflightError("duplicate record_ids")
    for r in records:
        part = str(r.get("partition") or "").lower()
        if part != "discovery":
            raise PreflightError(f"non-discovery partition refused: {part!r}")
        if r.get("session_eligible") is False or str(
            r.get("scientific_eligibility") or ""
        ).lower() in {"unsupported", "ineligible"}:
            raise PreflightError(
                f"session provenance ineligible for {r.get('record_id')}"
            )
    committed = payload["committed_manifest"]
    if not isinstance(committed, dict):
        raise PreflightError("committed_manifest must be a dict")
    expected_ids = [str(x) for x in committed.get("record_ids") or []]
    if not expected_ids:
        raise PreflightError("committed_manifest.record_ids required")
    if ids != expected_ids:
        raise PreflightError("record_ids do not match committed_manifest order")
    return records, ids


def _check_features(
    payload: dict[str, Any],
    ids: list[str],
    committed: dict[str, Any],
) -> None:
    features = payload["features_by_iter"]
    n = len(ids)
    act_hashes_all = committed.get("activation_hashes")
    if not isinstance(act_hashes_all, dict):
        raise PreflightError("committed activation_hashes required")
    for k, arr in features.items():
        a = np.asarray(arr, dtype=np.float64)
        if a.shape[0] != n:
            raise PreflightError(f"features_by_iter[{k}] n={a.shape[0]} != {n}")
        if not np.isfinite(a).all():
            raise PreflightError(f"non-finite features at iteration {k}")
        act_hashes = act_hashes_all.get(str(k))
        if not isinstance(act_hashes, dict):
            raise PreflightError(f"activation_hashes missing for iteration {k}")
        for i, rid in enumerate(ids):
            expected = act_hashes.get(rid)
            if expected is None:
                raise PreflightError(f"missing activation hash {rid} iter {k}")
            if expected != _sha_row(a[i]):
                raise PreflightError(f"activation hash mismatch {rid} iter {k}")


def _fixture_integrity(payload: dict[str, Any]) -> dict[str, Any]:
    records, ids = _check_common(payload)
    committed = payload["committed_manifest"]
    if committed.get("input_mode") != "fixture":
        raise PreflightError("fixture manifest must declare input_mode=fixture")
    text_hashes = committed.get("text_hashes")
    if not isinstance(text_hashes, dict):
        raise PreflightError("committed text_hashes required")
    for i, rid in enumerate(ids):
        if text_hashes.get(rid) != _sha_text(str(payload["texts"][i])):
            raise PreflightError(f"text hash mismatch for {rid}")
    cats = [
        str(r.get("research_category") or r.get("category") or "").lower()
        for r in records
    ]
    counts = Counter(cats)
    expected_n = int(committed.get("expected_category_count") or 0)
    if expected_n <= 0:
        raise PreflightError("fixture manifest requires expected_category_count")
    for c in REQUIRED_CATEGORIES:
        if int(counts.get(c, 0)) != expected_n:
            raise PreflightError(
                f"category count for {c} is {counts.get(c, 0)}, expected {expected_n}"
            )
    _check_features(payload, ids, committed)
    return {
        "ok": True,
        "input_mode": "fixture",
        "production_authenticated": False,
        "n_records": len(ids),
        "n_iterations": len(payload["features_by_iter"]),
        "category_counts": dict(counts),
        "manifest_bound": True,
    }


def _production_integrity(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("input_mode") == "fixture":
        raise PreflightError("production input refuses fixture input mode")
    records, ids = _check_common(payload)
    committed = payload["committed_manifest"]
    if committed.get("input_mode") == "fixture":
        raise PreflightError("production input refuses a fixture manifest")
    supplied_values = [
        value
        for value in (
            payload.get("expected_category_count"),
            committed.get("expected_category_count"),
        )
        if value is not None
    ]
    for supplied in supplied_values:
        if int(supplied) != EXPECTED_CATEGORY_COUNT:
            raise PreflightError(
                "production category count cannot be overridden: "
                f"{supplied} != {EXPECTED_CATEGORY_COUNT}"
            )

    evidence = load_committed_discovery_evidence()
    evidence_digest = hashlib.sha256(
        json.dumps(
            {rid: evidence[rid]["file_sha256"] for rid in sorted(evidence)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    claimed = committed.get("committed_evidence_sha256")
    if claimed != evidence_digest:
        raise PreflightError(
            "manifest is not authenticated against committed discovery evidence"
        )

    texts = payload["texts"]
    topics = payload["topics"]
    for i, rid in enumerate(ids):
        ref = evidence.get(rid)
        if ref is None:
            raise PreflightError(f"record {rid} is absent from committed evidence")
        if ref["partition"] != "discovery" or ref["pool"] != "primary":
            raise PreflightError(f"record {rid} is not primary discovery evidence")
        rec = records[i]
        if (
            str(rec.get("research_category") or "").lower()
            != str(ref["research_category"]).lower()
        ):
            raise PreflightError(f"category mismatch against committed evidence: {rid}")
        if str(topics[i]) != str(ref["topic"]):
            raise PreflightError(f"topic mismatch against committed evidence: {rid}")
        if _sha_text(str(texts[i])) != ref["text_sha256"]:
            raise PreflightError(
                f"text hash mismatch against committed evidence: {rid}"
            )
        manifest_text = (committed.get("text_hashes") or {}).get(rid)
        if manifest_text != ref["text_sha256"]:
            raise PreflightError(f"manifest text hash is not committed evidence: {rid}")
        session = str(rec.get("session") or "")
        if session and session not in {
            "discovery",
            "t011_r2_session_a_controlled",
            "t011_r2_session_b_controlled",
            "t010_b_r1",
        }:
            raise PreflightError(f"session {session!r} is not eligible for {rid}")

    cats = Counter(
        str(r.get("research_category") or r.get("category") or "").lower()
        for r in records
    )
    for c in REQUIRED_CATEGORIES:
        if int(cats.get(c, 0)) != EXPECTED_CATEGORY_COUNT:
            raise PreflightError(
                f"category count for {c} is {cats.get(c, 0)}, "
                f"expected {EXPECTED_CATEGORY_COUNT}"
            )

    features = payload["features_by_iter"]
    present = {int(k) for k in features}
    required_iters = set(int(x) for x in ANALYSIS_ITERATIONS)
    if present != required_iters:
        raise PreflightError(
            f"production iteration coverage {sorted(present)} != "
            f"{sorted(required_iters)}"
        )
    manifest_hashes = committed.get("activation_hashes") or {}
    for k, arr in features.items():
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim != 2 or a.shape[0] != len(ids):
            raise PreflightError(f"features_by_iter[{k}] has invalid shape {a.shape}")
        if not np.isfinite(a).all():
            raise PreflightError(f"non-finite features at iteration {k}")
        for i, rid in enumerate(ids):
            ref_iter = evidence[rid]["iterations"].get(int(k))
            if ref_iter is None or ref_iter["last_token_values"] is None:
                raise PreflightError(
                    f"committed activation missing for {rid} iteration {k}"
                )
            expected = np.asarray(ref_iter["last_token_values"], dtype=np.float64)
            if a.shape[1] != expected.shape[0] or not np.array_equal(a[i], expected):
                raise PreflightError(
                    f"activation differs from committed evidence: {rid} iteration {k}"
                )
            recorded = (manifest_hashes.get(str(k)) or {}).get(rid)
            if recorded != _sha_row(a[i]):
                raise PreflightError(
                    f"manifest activation hash mismatch: {rid} iteration {k}"
                )
    return {
        "ok": True,
        "input_mode": "production",
        "production_authenticated": True,
        "committed_evidence_sha256": evidence_digest,
        "committed_evidence_root": str(COMMITTED_EXTRACTION_ROOT),
        "manifest_sha256": _manifest_digest(committed),
        "n_records": len(ids),
        "n_iterations": len(features),
        "iterations": sorted(present),
        "category_counts": dict(cats),
        "manifest_bound": True,
    }


def verify_input_integrity(
    payload: dict[str, Any],
    *,
    fixture_inputs: bool = False,
) -> dict[str, Any]:
    if fixture_inputs:
        return _fixture_integrity(payload)
    return _production_integrity(payload)


def committed_evidence_digest() -> str:
    evidence = load_committed_discovery_evidence()
    return hashlib.sha256(
        json.dumps(
            {rid: evidence[rid]["file_sha256"] for rid in sorted(evidence)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def build_committed_manifest(
    records: list[dict[str, Any]],
    texts: list[str],
    features_by_iter: dict[str, np.ndarray] | dict[int, np.ndarray],
    *,
    expected_category_count: int | None = None,
    input_mode: str = "fixture",
) -> dict[str, Any]:
    ids = [str(r["record_id"]) for r in records]
    text_hashes = {rid: _sha_text(t) for rid, t in zip(ids, texts, strict=True)}
    activation_hashes: dict[str, dict[str, str]] = {}
    for k, arr in features_by_iter.items():
        a = np.asarray(arr, dtype=np.float64)
        activation_hashes[str(k)] = {rid: _sha_row(a[i]) for i, rid in enumerate(ids)}
    return {
        "input_mode": input_mode,
        "record_ids": ids,
        "text_hashes": text_hashes,
        "activation_hashes": activation_hashes,
        "expected_category_count": expected_category_count,
    }
