"""Natural-contrast artifacts computed from authenticated discovery traces."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_r2.fn2_ops import natural_contrast_matching
from routerinterp.representations.ipr03_r4.integrity import (
    load_committed_discovery_evidence,
)

ROUTING_MANIFEST = Path(
    "execution_records/t012/production/t012_d/prep/routing_activation_manifest.json"
)

NATURAL_PAIRS = (
    ("desperation", "frustration"),
    ("desperation", "anxiety"),
    ("desperation", "fear"),
    ("relaxation", "calmness"),
    ("relaxation", "anxiety"),
    ("relaxation", "frustration"),
)


def _dense(trace_site: dict[str, Any], n_experts: int) -> np.ndarray:
    vec = np.zeros(n_experts, dtype=np.float64)
    indices = trace_site.get("indices")
    scores = trace_site.get("scores")
    if indices is None or scores is None:
        raise PreflightError("routing trace site lacks indices or scores")
    idx = np.asarray(indices).reshape(-1)
    val = np.asarray(scores, dtype=np.float64).reshape(-1)
    if idx.shape != val.shape:
        raise PreflightError("routing trace indices and scores differ in shape")
    for expert, score in zip(idx, val, strict=True):
        expert_id = int(expert)
        if expert_id < 0 or expert_id >= n_experts:
            raise PreflightError(f"routing expert index {expert_id} out of range")
        vec[expert_id] = float(score)
    return vec


def _load_trace(path: Path, *, expected_sha256: str | None) -> dict[str, Any]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise PreflightError(f"routing trace hash mismatch: {path.name}")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise PreflightError(f"routing trace is not an object: {path.name}")
    return {"data": data, "sha256": digest}


def compute_natural_contrasts(
    records: list[dict[str, Any]],
    texts: list[str],
    *,
    fixture_inputs: bool,
    trace_dir: str | Path | None = None,
    intervention_iteration: int | None = None,
) -> dict[str, Any]:
    """Match natural contrasts and, when traces are present, routing differences."""
    root = repo_root()
    enriched = []
    tokenizer_ids: dict[str, list[int]] = {}
    trace_hashes: dict[str, str] = {}
    routing_by_record: dict[str, np.ndarray] = {}

    if fixture_inputs:
        for rec, text in zip(records, texts, strict=True):
            enriched.append({**rec, "raw_text": text})
            ids = (rec.get("token_metadata") or {}).get("token_ids") or rec.get(
                "token_ids"
            )
            if ids:
                tokenizer_ids[str(rec["record_id"])] = [int(x) for x in ids]
        source = "fixture_records"
    else:
        evidence = load_committed_discovery_evidence()
        for rec in records:
            rid = str(rec["record_id"])
            ref = evidence.get(rid)
            if ref is None:
                raise PreflightError(
                    f"natural contrast record not authenticated: {rid}"
                )
            enriched.append(
                {
                    "record_id": rid,
                    "research_category": ref["research_category"],
                    "topic": ref["topic"],
                    "raw_text": "",
                    "partition": "discovery",
                }
            )
            ids = ref.get("token_ids") or []
            if ids:
                tokenizer_ids[rid] = [int(x) for x in ids]
        source = "committed_t010_b_r1_discovery_records"

        manifest_path = root / ROUTING_MANIFEST
        if not manifest_path.is_file():
            raise PreflightError("committed T012 routing manifest missing")
        integrated_manifest = None
        if trace_dir is not None:
            candidate = Path(trace_dir) / "integrated_routing_manifest.json"
            if candidate.is_file():
                integrated_manifest = candidate
                manifest_path = candidate
        manifest_raw = manifest_path.read_bytes()
        manifest = json.loads(manifest_raw)
        if integrated_manifest is not None:
            original_sha = hashlib.sha256(
                (root / ROUTING_MANIFEST).read_bytes()
            ).hexdigest()
            if manifest.get("original_manifest_sha256") != original_sha:
                raise PreflightError(
                    "integrated routing manifest is not bound to the committed manifest"
                )
            original = json.loads((root / ROUTING_MANIFEST).read_text(encoding="utf-8"))
            for rid, meta in (original.get("records") or {}).items():
                integrated_meta = (manifest.get("records") or {}).get(rid) or {}
                if integrated_meta.get("routing_hash_provenance") != (
                    "retrospective_audit_hash"
                ):
                    raise PreflightError(
                        f"existing trace lost its retrospective hash label: {rid}"
                    )
                for key in (
                    "activation_sha256_reference",
                    "text_sha256",
                ):
                    if integrated_meta.get(key) != meta.get(key):
                        raise PreflightError(
                            f"integrated manifest changes existing reference: {rid}"
                        )
        manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
        if trace_dir is not None:
            from routerinterp.representations.ipr03_r5.routing import (
                load_window_profiles,
                measurement_iteration,
            )

            if intervention_iteration is None:
                raise PreflightError(
                    "natural routing contrasts require the locked "
                    "intervention iteration"
                )
            directory = Path(trace_dir)
            for rid, meta in (manifest.get("records") or {}).items():
                rel = meta.get("routing_json_volume_relpath")
                if rel and not (directory / str(rel)).is_file():
                    raise PreflightError(f"authenticated routing trace missing: {rel}")
            routing_by_record, trace_audit = load_window_profiles(
                directory,
                manifest=manifest,
                evidence=evidence,
                measurement_iteration_value=measurement_iteration(
                    intervention_iteration
                ),
            )
            trace_hashes = {
                rid: row["retrospective_routing_sha256"]
                for rid, row in trace_audit.items()
                if "retrospective_routing_sha256" in row
            }
    matches = {}
    missing_ids = [
        str(r["record_id"])
        for r in enriched
        if str(r["record_id"]) not in tokenizer_ids
    ]
    if fixture_inputs and missing_ids:
        matches = {
            "status": "fixture_token_ids_unavailable",
            "n_records_without_token_ids": len(missing_ids),
        }
    else:
        if missing_ids:
            raise PreflightError(
                f"authenticated token ids missing for {len(missing_ids)} records"
            )
        for positive, negative in NATURAL_PAIRS:
            matches[f"{positive}_versus_{negative}"] = natural_contrast_matching(
                enriched,
                positive_category=positive,
                negative_category=negative,
                tokenizer_ids_by_record=tokenizer_ids,
            )
            if fixture_inputs:
                matches[f"{positive}_versus_{negative}"].pop("pairs", None)

    routing_status = (
        "computed_from_authenticated_traces"
        if routing_by_record
        else ("routing_traces_not_available_locally")
    )
    body = {
        "source": source,
        "caller_supplied_summaries_accepted": False,
        "matching": matches,
        "routing_status": routing_status,
        "routing_trace_sha256": trace_hashes,
        "n_routing_traces": len(routing_by_record),
    }
    if not fixture_inputs:
        body["routing_manifest"] = str(ROUTING_MANIFEST)
        body["routing_manifest_sha256"] = manifest_sha
    if not fixture_inputs and trace_dir is not None:
        from routerinterp.representations.ipr03_r5.routing import matched_pair_routing

        paired = matched_pair_routing(
            enriched,
            tokenizer_ids_by_record=tokenizer_ids,
            profiles=routing_by_record,
            intervention_iteration=int(intervention_iteration),
        )
        body["matched_pair_routing"] = paired
        body["routing_shifts"] = {
            name: row["signed_routing_difference"]
            for name, row in paired["contrasts"].items()
            if row["signed_routing_difference"] is not None
        }
        body["routing_trace_hash_provenance"] = (
            "retrospective_audit_hash; not an original extraction-time seal"
        )
        body["routing_status"] = (
            "computed_from_matched_pairs"
            if body["routing_shifts"]
            else "matched_pair_routing_unavailable"
        )
    body.pop("natural_contrast_sha256", None)
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    body["natural_contrast_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return body
