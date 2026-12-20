"""Discovery input integrity — committed manifests required (B8)."""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r4.spec import (
    EXPECTED_CATEGORY_COUNT,
    REQUIRED_CATEGORIES,
)


def _sha_text(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


def _sha_row(row: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()


def verify_input_integrity(payload: dict[str, Any]) -> dict[str, Any]:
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

    committed = payload["committed_manifest"]
    if not isinstance(committed, dict):
        raise PreflightError("committed_manifest must be a dict")
    expected_ids = [str(x) for x in committed.get("record_ids") or []]
    if not expected_ids:
        raise PreflightError("committed_manifest.record_ids required")
    if ids != expected_ids:
        raise PreflightError("record_ids do not match committed_manifest order")

    text_hashes = committed.get("text_hashes") or payload.get("text_hashes")
    if not isinstance(text_hashes, dict):
        raise PreflightError("committed text_hashes required")
    for i, rid in enumerate(ids):
        expected = text_hashes.get(rid)
        if expected is None:
            raise PreflightError(f"missing text hash for {rid}")
        if expected != _sha_text(str(texts[i])):
            raise PreflightError(f"text hash mismatch for {rid}")

    cats = [
        str(r.get("research_category") or r.get("category") or "").lower()
        for r in records
    ]
    counts = Counter(cats)
    for c in REQUIRED_CATEGORIES:
        n = int(counts.get(c, 0))
        # Production discovery expects 120/category; fixtures may set expected_count
        expected_n = int(
            payload.get("expected_category_count")
            or committed.get("expected_category_count")
            or EXPECTED_CATEGORY_COUNT
        )
        if n != expected_n:
            raise PreflightError(
                f"category count for {c} is {n}, expected {expected_n}"
            )

    features = payload["features_by_iter"]
    n = len(records)
    act_hashes_all = committed.get("activation_hashes") or payload.get(
        "activation_hashes"
    )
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

    return {
        "ok": True,
        "n_records": n,
        "n_iterations": len(features),
        "category_counts": dict(counts),
        "manifest_bound": True,
    }


def build_committed_manifest(
    records: list[dict[str, Any]],
    texts: list[str],
    features_by_iter: dict[str, np.ndarray] | dict[int, np.ndarray],
    *,
    expected_category_count: int | None = None,
) -> dict[str, Any]:
    ids = [str(r["record_id"]) for r in records]
    text_hashes = {rid: _sha_text(t) for rid, t in zip(ids, texts, strict=True)}
    activation_hashes: dict[str, dict[str, str]] = {}
    for k, arr in features_by_iter.items():
        a = np.asarray(arr, dtype=np.float64)
        activation_hashes[str(k)] = {rid: _sha_row(a[i]) for i, rid in enumerate(ids)}
    return {
        "record_ids": ids,
        "text_hashes": text_hashes,
        "activation_hashes": activation_hashes,
        "expected_category_count": expected_category_count,
    }
