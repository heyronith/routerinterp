"""Matched-pair natural routing contrasts and volume-side T012 trace audit."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_r1.spec import INTERVENABLE_ITERATIONS
from routerinterp.representations.ipr03_r2.fn2_ops import natural_contrast_matching
from routerinterp.representations.ipr03_r4.integrity import (
    load_committed_discovery_evidence,
)
from routerinterp.representations.ipr03_r4.natural_contrasts import NATURAL_PAIRS

ROUTING_MANIFEST = Path(
    "execution_records/t012/production/t012_d/prep/routing_activation_manifest.json"
)
WINDOW_LAYERS = (8, 9, 10)
N_EXPERTS = 25
VOLUME_TRACE_DIR = "t012/T012-B-routing-extraction-pilot"
NATURAL_CATEGORIES = tuple(
    sorted({category for pair in NATURAL_PAIRS for category in pair})
)


def measurement_iteration(intervention_iteration: int) -> int:
    iteration = int(intervention_iteration)
    if iteration not in {int(x) for x in INTERVENABLE_ITERATIONS}:
        raise PreflightError(
            f"intervention iteration {iteration} is outside the intervenable set "
            f"{list(INTERVENABLE_ITERATIONS)}"
        )
    return iteration + 1


def dense_last_token_weights(
    trace: dict[str, Any],
    *,
    iteration: int,
    token_position: int,
    layers: tuple[int, ...] = WINDOW_LAYERS,
    n_experts: int = N_EXPERTS,
) -> np.ndarray:
    routing = trace.get("routing") if isinstance(trace.get("routing"), dict) else trace
    sites = routing.get("sites") if isinstance(routing, dict) else None
    if not isinstance(sites, dict):
        raise PreflightError("routing trace lacks sites")
    vectors = []
    for layer in layers:
        key = f"iter{int(iteration)}_layer{int(layer)}"
        site = sites.get(key)
        if not isinstance(site, dict):
            raise PreflightError(f"routing trace missing site {key}")
        if int(site.get("iteration", iteration)) != int(iteration):
            raise PreflightError(f"routing site {key} records another iteration")
        if int(site.get("layer", layer)) != int(layer):
            raise PreflightError(f"routing site {key} records another layer")
        indices = site.get("expert_indices", site.get("indices"))
        weights = site.get("routing_weights", site.get("scores"))
        if indices is None or weights is None:
            raise PreflightError(f"routing site {key} lacks expert indices or weights")
        idx = np.asarray(indices)
        val = np.asarray(weights, dtype=np.float64)
        if idx.ndim == 3:
            idx = idx[0]
            val = val[0]
        if idx.shape != val.shape or idx.ndim != 2:
            raise PreflightError(
                f"routing site {key} has incompatible index/weight shapes"
            )
        if token_position < 0 or token_position >= idx.shape[0]:
            raise PreflightError(
                f"last story token {token_position} is outside routing site {key}"
            )
        vec = np.zeros(n_experts, dtype=np.float64)
        for expert, weight in zip(
            idx[token_position], val[token_position], strict=True
        ):
            expert_id = int(expert)
            if expert_id < 0 or expert_id >= n_experts:
                raise PreflightError(f"expert index {expert_id} outside {n_experts}")
            vec[expert_id] = float(weight)
        vectors.append(vec)
    return np.stack(vectors, axis=0)


def _token_position(trace: dict[str, Any], evidence_row: dict[str, Any] | None) -> int:
    n_tokens = int(trace.get("n_tokens") or 0)
    if evidence_row is not None and evidence_row.get("last_token_index") is not None:
        position = int(evidence_row["last_token_index"])
    else:
        position = n_tokens - 1
    if n_tokens and position != n_tokens - 1:
        raise PreflightError(
            f"last story token index {position} is not the final token of "
            f"{trace.get('record_id')}"
        )
    return position


def load_window_profiles(
    trace_dir: Path,
    *,
    manifest: dict[str, Any],
    evidence: dict[str, dict[str, Any]],
    measurement_iteration_value: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    profiles: dict[str, np.ndarray] = {}
    audit: dict[str, Any] = {}
    for rid, meta in sorted((manifest.get("records") or {}).items()):
        rel = meta.get("routing_json_volume_relpath")
        path = Path(trace_dir) / str(rel)
        if not path.is_file():
            audit[rid] = {"status": "missing_trace_file"}
            continue
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        original = meta.get("routing_sha256")
        if original is not None and digest != original:
            raise PreflightError(f"routing trace hash mismatch: {rel}")
        trace = json.loads(raw)
        if str(trace.get("record_id")) != rid:
            raise PreflightError(f"routing trace record identity mismatch: {rel}")
        if trace.get("activation_sha256") != meta.get("activation_sha256_reference"):
            raise PreflightError(f"routing trace activation reference mismatch: {rid}")
        if trace.get("text_sha256") != meta.get("text_sha256"):
            raise PreflightError(f"routing trace text hash mismatch: {rid}")
        ref = evidence.get(rid)
        if ref is not None and trace.get("text_sha256") != ref.get("text_sha256"):
            raise PreflightError(
                f"routing trace text differs from committed discovery evidence: {rid}"
            )
        position = _token_position(trace, ref)
        profiles[rid] = dense_last_token_weights(
            trace,
            iteration=measurement_iteration_value,
            token_position=position,
        )
        audit[rid] = {
            "status": "verified",
            "retrospective_routing_sha256": digest,
            "hash_provenance": "retrospective_audit_hash",
            "original_extraction_time_routing_seal": original is not None,
            "token_position": position,
        }
    return profiles, audit


def matched_pair_routing(
    records: list[dict[str, Any]],
    *,
    tokenizer_ids_by_record: dict[str, list[int]],
    profiles: dict[str, np.ndarray],
    intervention_iteration: int,
) -> dict[str, Any]:
    window_iteration = measurement_iteration(intervention_iteration)
    index = {str(record["record_id"]): i for i, record in enumerate(records)}
    category_counts = Counter(
        str(record.get("research_category") or "").lower() for record in records
    )
    trace_categories = Counter(
        str(records[index[rid]].get("research_category") or "").lower()
        for rid in profiles
        if rid in index
    )
    contrasts: dict[str, Any] = {}
    for positive, negative in NATURAL_PAIRS:
        name = f"{positive}_versus_{negative}"
        matching = natural_contrast_matching(
            records,
            positive_category=positive,
            negative_category=negative,
            tokenizer_ids_by_record=tokenizer_ids_by_record,
        )
        pairs = list(matching.get("pairs") or [])
        pair_rows = []
        differences = []
        unmatched_due_to_trace = []
        for pair in pairs:
            pos = records[int(pair["positive_index"])]
            neg = records[int(pair["negative_index"])]
            pos_id = str(pos["record_id"])
            neg_id = str(neg["record_id"])
            missing = [rid for rid in (pos_id, neg_id) if rid not in profiles]
            row = {
                "topic": pair["topic"],
                "last_token_identity": pair["last_token_identity"],
                "positive_record_id": pos_id,
                "negative_record_id": neg_id,
            }
            if missing:
                row["routing_status"] = "trace_missing"
                row["missing_trace_record_ids"] = missing
                unmatched_due_to_trace.append(row)
                pair_rows.append(row)
                continue
            diff = profiles[pos_id] - profiles[neg_id]
            differences.append(diff)
            row["routing_status"] = "paired"
            row["signed_difference"] = diff.tolist()
            pair_rows.append(row)

        matched_ids = {
            str(records[int(pair[key])]["record_id"])
            for pair in pairs
            for key in ("positive_index", "negative_index")
        }
        arm_ids = [
            str(record["record_id"])
            for record in records
            if str(record.get("research_category") or "").lower()
            in {positive, negative}
        ]
        unmatched = sorted(rid for rid in arm_ids if rid not in matched_ids)
        missing_categories = [
            category
            for category in (positive, negative)
            if int(trace_categories.get(category, 0)) == 0
        ]
        if differences:
            shift = np.mean(np.stack(differences), axis=0)
            status = "computed_from_matched_pairs"
            signed = shift.tolist()
        else:
            status = (
                "missing_category_traces"
                if missing_categories
                else "insufficient_matched_pair_traces"
            )
            signed = None
        contrasts[name] = {
            "positive_category": positive,
            "negative_category": negative,
            "status": status,
            "signed_routing_difference": signed,
            "sign": "positive_category_minus_negative_category",
            "n_topic_token_matched_pairs": len(pairs),
            "n_pairs_with_routing": len(differences),
            "pairs": pair_rows,
            "unmatched_record_ids": unmatched,
            "n_unmatched_records": len(unmatched),
            "matching_attrition": matching.get("matching_attrition"),
            "insufficient_support_cells": matching.get("insufficient_support_cells"),
            "overlap": matching.get("overlap"),
            "coverage": matching.get("coverage"),
            "pairs_missing_traces": unmatched_due_to_trace,
            "missing_trace_categories": missing_categories,
            "records_by_category": {
                positive: int(category_counts.get(positive, 0)),
                negative: int(category_counts.get(negative, 0)),
            },
            "traces_by_category": {
                positive: int(trace_categories.get(positive, 0)),
                negative: int(trace_categories.get(negative, 0)),
            },
        }
    return {
        "intervention_iteration": int(intervention_iteration),
        "measurement_iteration": window_iteration,
        "measurement_window": "next_loop_iteration",
        "layers": list(WINDOW_LAYERS),
        "token_policy": "last_story_token",
        "shape": [len(WINDOW_LAYERS), N_EXPERTS],
        "contrasts": contrasts,
        "category_trace_counts": dict(trace_categories),
        "missing_categories": [
            category
            for category in NATURAL_CATEGORIES
            if int(trace_categories.get(category, 0)) == 0
        ],
    }


def audit_routing_trace_directory(
    trace_dir: Path,
    *,
    manifest: dict[str, Any] | None = None,
    evidence: dict[str, dict[str, Any]] | None = None,
    intervention_iteration: int = 0,
) -> dict[str, Any]:
    """Audit routing traces present in a directory, including a mounted volume."""
    trace_dir = Path(trace_dir)
    if manifest is None:
        manifest_path = repo_root() / ROUTING_MANIFEST
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if evidence is None:
        evidence = load_committed_discovery_evidence()
    window_iteration = measurement_iteration(intervention_iteration)
    listed = sorted(path.name for path in trace_dir.glob("*.routing.json"))
    manifest_records = manifest.get("records") or {}
    expected_files = {
        str(meta.get("routing_json_volume_relpath"))
        for meta in manifest_records.values()
    }
    rows = []
    categories: Counter[str] = Counter()
    schema_failures = []
    integrity_failures = []
    for rid, meta in sorted(manifest_records.items()):
        rel = str(meta.get("routing_json_volume_relpath"))
        path = trace_dir / rel
        row: dict[str, Any] = {"record_id": rid, "file": rel}
        if not path.is_file():
            row["status"] = "missing"
            rows.append(row)
            integrity_failures.append(rid)
            continue
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        try:
            trace = json.loads(raw)
        except json.JSONDecodeError:
            row["status"] = "invalid_json"
            rows.append(row)
            integrity_failures.append(rid)
            continue
        problems = []
        if trace.get("record_id") != rid:
            problems.append("record_id")
        if trace.get("activation_sha256") != meta.get("activation_sha256_reference"):
            problems.append("activation_sha256")
        if trace.get("text_sha256") != meta.get("text_sha256"):
            problems.append("text_sha256")
        ref = evidence.get(rid)
        if ref is None:
            problems.append("absent_from_committed_discovery")
        elif trace.get("text_sha256") != ref.get("text_sha256"):
            problems.append("committed_text_sha256")
        sites = ((trace.get("routing") or {}).get("sites")) or {}
        expected_sites = {
            f"iter{iteration}_layer{layer}"
            for iteration in range(8)
            for layer in WINDOW_LAYERS
        }
        missing_sites = sorted(expected_sites - set(sites))
        if missing_sites:
            problems.append("missing_sites")
        try:
            dense_last_token_weights(
                trace,
                iteration=window_iteration,
                token_position=_token_position(trace, ref),
            )
        except PreflightError as exc:
            problems.append(f"window_schema: {exc}")
        category = str(trace.get("research_category") or meta.get("research_category"))
        categories[category] += 1
        row.update(
            {
                "status": "verified" if not problems else "failed",
                "problems": problems,
                "missing_sites": missing_sites,
                "research_category": category,
                "retrospective_routing_sha256": digest,
                "hash_provenance": "computed_during_retrospective_audit",
                "original_extraction_time_routing_seal": meta.get("routing_sha256")
                is not None,
                "n_sites": len(sites),
            }
        )
        if problems:
            schema_failures.append(rid)
        rows.append(row)

    activation_files = sorted(path.name for path in trace_dir.glob("*.npy"))
    discovery_categories = Counter(
        str(row.get("research_category") or "").lower() for row in evidence.values()
    )
    missing_discovery = sorted(
        rid
        for rid, row in evidence.items()
        if rid not in manifest_records
        and str(row.get("research_category") or "").lower() in NATURAL_CATEGORIES
    )
    return {
        "audit_location": str(trace_dir),
        "volume_relative_directory": VOLUME_TRACE_DIR,
        "n_manifest_records": len(manifest_records),
        "n_routing_files_present": len(listed),
        "n_activation_files_present": len(activation_files),
        "files_absent_from_manifest": sorted(set(listed) - expected_files),
        "manifest_files_missing": sorted(expected_files - set(listed)),
        "category_counts": dict(categories),
        "discovery_category_counts": dict(discovery_categories),
        "natural_contrast_categories": list(NATURAL_CATEGORIES),
        "missing_natural_categories": [
            category
            for category in NATURAL_CATEGORIES
            if int(categories.get(category, 0)) == 0
        ],
        "natural_category_records_without_trace": missing_discovery,
        "n_natural_category_records_without_trace": len(missing_discovery),
        "schema_or_integrity_failures": sorted(
            set(schema_failures + integrity_failures)
        ),
        "measurement_iteration": window_iteration,
        "layers": list(WINDOW_LAYERS),
        "records": rows,
        "hash_statement": (
            "Routing-file SHA-256 values in this audit were computed after extraction. "
            "They are retrospective audit hashes and are not original "
            "extraction-time seals. "
            "The committed manifest lists activation and text hashes and no per-trace "
            "routing hashes."
        ),
        "ok": not schema_failures
        and not integrity_failures
        and not (set(expected_files) - set(listed)),
    }
