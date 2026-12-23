"""Targeted routing re-extraction and authenticated manifest integration."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_r4.integrity import (
    load_committed_discovery_evidence,
)
from routerinterp.representations.ipr03_r5.campaign import persist_if_volume
from routerinterp.representations.ipr03_r5.routing import (
    NATURAL_CATEGORIES,
    ROUTING_MANIFEST,
    VOLUME_TRACE_DIR,
    dense_last_token_weights,
)

ROUTING_REEXTRACTION_AUTHORIZED = False
REEXTRACTION_EXECUTE_ENV = "ROUTERINTERP_IPR03_R5_1_REEXTRACTION_EXECUTE"
EXISTING_TRACE_DIR = Path("/models") / VOLUME_TRACE_DIR
REEXTRACTION_OUTPUT = Path("/models/ipr03_r5_1/routing_reextraction")
INTEGRATED_OUTPUT = Path("/models/ipr03_r5_1/routing_integrated")
INTEGRATED_MANIFEST_NAME = "integrated_routing_manifest.json"


def reextraction_permitted() -> bool:
    from routerinterp.representations.ipr03_r2.authorization import (
        PAID_EXECUTE_ENV,
        PAID_EXECUTION_AUTHORIZED,
    )

    historical = (
        ROUTING_REEXTRACTION_AUTHORIZED
        and PAID_EXECUTION_AUTHORIZED
        and os.environ.get(PAID_EXECUTE_ENV) == "1"
        and os.environ.get(REEXTRACTION_EXECUTE_ENV) == "1"
    )
    if historical:
        return True
    from routerinterp.representations.ipr03_integration.authorization import (
        remaining_reextraction_permitted,
    )

    return remaining_reextraction_permitted()


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _jsonable(obj: Any) -> Any:
    """Convert numpy values to JSON lists/scalars. Never stringify arrays."""
    if isinstance(obj, dict):
        return {str(key): _jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if obj is None:
        return None
    return obj


def activation_reference(evidence_row: dict[str, Any]) -> str:
    array = np.stack(
        [
            np.asarray(
                evidence_row["iterations"][iteration]["last_token_values"],
                dtype=np.float64,
            )
            for iteration in range(8)
        ]
    )
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def original_manifest() -> tuple[dict[str, Any], str]:
    path = repo_root() / ROUTING_MANIFEST
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def reextraction_targets() -> dict[str, Any]:
    manifest, manifest_sha = original_manifest()
    evidence = load_committed_discovery_evidence()
    existing = set(manifest.get("records") or {})
    targets = sorted(
        rid
        for rid, row in evidence.items()
        if rid not in existing
        and str(row.get("research_category") or "").lower() in NATURAL_CATEGORIES
        and row.get("partition") == "discovery"
    )
    categories: dict[str, int] = {}
    for rid in targets:
        category = str(evidence[rid]["research_category"]).lower()
        categories[category] = categories.get(category, 0) + 1
    return {
        "target_record_ids": targets,
        "n_targets": len(targets),
        "targets_by_category": categories,
        "existing_record_ids": sorted(existing),
        "original_manifest_sha256": manifest_sha,
        "output_directory": str(REEXTRACTION_OUTPUT),
        "existing_trace_directory": str(EXISTING_TRACE_DIR),
        "preserves_existing_traces": True,
    }


def _verify_trace(
    path: Path,
    *,
    rid: str,
    text_sha256: str,
    activation_sha256: str,
) -> dict[str, Any]:
    raw = path.read_bytes()
    trace = json.loads(raw)
    if trace.get("record_id") != rid:
        raise PreflightError(f"routing trace identity mismatch: {rid}")
    if trace.get("text_sha256") != text_sha256:
        raise PreflightError(f"routing trace text hash mismatch: {rid}")
    if trace.get("activation_sha256") != activation_sha256:
        raise PreflightError(f"routing trace activation hash mismatch: {rid}")
    sites = ((trace.get("routing") or {}).get("sites")) or {}
    expected = {
        f"iter{iteration}_layer{layer}"
        for iteration in range(8)
        for layer in (8, 9, 10)
    }
    if expected - set(sites):
        raise PreflightError(f"routing trace lacks required sites: {rid}")
    dense_last_token_weights(
        trace,
        iteration=1,
        token_position=int(trace.get("n_tokens") or 0) - 1,
    )
    return {
        "trace": trace,
        "routing_sha256": hashlib.sha256(raw).hexdigest(),
    }


def run_targeted_reextraction(
    payload: dict[str, Any],
    *,
    extract_fn: Any | None = None,
) -> dict[str, Any]:
    """Extract routing for natural-contrast records absent from T012."""
    if extract_fn is None and not reextraction_permitted():
        raise PreflightError(
            "targeted routing re-extraction refused: separate authorization required"
        )
    plan = reextraction_targets()
    output_dir = Path(str(payload.get("output_dir") or REEXTRACTION_OUTPUT))
    existing_dir = Path(str(payload.get("existing_trace_dir") or EXISTING_TRACE_DIR))
    if output_dir.resolve() == existing_dir.resolve():
        raise PreflightError(
            "re-extraction output must be separate from the existing trace directory"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence = load_committed_discovery_evidence()
    from routerinterp.representations.ipr03_r4.benchmark import (
        load_authenticated_discovery,
    )

    discovery = load_authenticated_discovery()
    texts = {
        str(record["record_id"]): text
        for record, text in zip(discovery["records"], discovery["texts"], strict=True)
    }
    if extract_fn is None:
        extract_fn = _production_extractor(payload)

    requested = payload.get("record_ids")
    targets = list(plan["target_record_ids"])
    if requested is not None:
        requested = [str(x) for x in requested]
        outside = sorted(set(requested) - set(targets))
        if outside:
            raise PreflightError(
                "requested records are outside the targeted re-extraction set: "
                f"{outside[:5]}"
            )
        targets = requested
    resume = bool(payload.get("resume_authorized"))
    manifest_path = output_dir / "reextraction_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"records": {}}
    )
    extracted = []
    for rid in targets:
        ref = evidence[rid]
        activation_sha = activation_reference(ref)
        path = output_dir / f"{rid}.routing.json"
        if path.is_file():
            if not resume:
                raise PreflightError(
                    f"re-extraction checkpoint exists for {rid}; resume required"
                )
            checked = _verify_trace(
                path,
                rid=rid,
                text_sha256=str(ref["text_sha256"]),
                activation_sha256=activation_sha,
            )
            recorded = (manifest.get("records") or {}).get(rid) or {}
            if not recorded:
                # The trace was written before its manifest entry. Recover the
                # entry only after the trace itself has passed verification.
                activation_path = output_dir / f"{rid}.npy"
                if not activation_path.is_file():
                    raise PreflightError(
                        f"re-extraction activation checkpoint is missing: {rid}"
                    )
                saved_activation = np.asarray(
                    np.load(activation_path), dtype=np.float64
                )
                saved_sha = hashlib.sha256(
                    np.ascontiguousarray(saved_activation).tobytes()
                ).hexdigest()
                if saved_sha != activation_sha:
                    raise PreflightError(
                        f"re-extraction activation checkpoint differs: {rid}"
                    )
                recorded = {
                    "record_id": rid,
                    "research_category": ref["research_category"],
                    "topic": ref["topic"],
                    "text_sha256": ref["text_sha256"],
                    "activation_sha256_reference": activation_sha,
                    "routing_json_volume_relpath": path.name,
                    "activation_npy_volume_relpath": f"{rid}.npy",
                    "routing_sha256": checked["routing_sha256"],
                    "routing_hash_provenance": "recorded_at_reextraction_time",
                    "recovered_after_interrupted_checkpoint": True,
                }
                manifest.setdefault("records", {})[rid] = recorded
                manifest["n_records"] = len(manifest["records"])
                manifest_path.write_text(
                    json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            if recorded.get("routing_sha256") != checked["routing_sha256"]:
                raise PreflightError(f"re-extraction checkpoint hash mismatch: {rid}")
            continue
        result = extract_fn(
            {
                "record_id": rid,
                "research_category": ref["research_category"],
                "topic": ref["topic"],
                "topic_or_scenario_family": ref["topic"],
                "raw_text": texts[rid],
                "text": texts[rid],
                "text_sha256": ref["text_sha256"],
                "pilot_text_sha256": ref["text_sha256"],
                "partition": "discovery",
                "pool": "primary",
                "token_ids": ref.get("token_ids"),
            },
            str(payload.get("campaign_id") or "ipr03-r5-1-reextraction"),
        )
        activations = np.asarray(result["activations"], dtype=np.float64)
        observed = hashlib.sha256(
            np.ascontiguousarray(activations).tobytes()
        ).hexdigest()
        if observed != activation_sha:
            raise PreflightError(
                "re-extracted activation differs from committed discovery evidence: "
                f"{rid}"
            )
        routing_payload = {
            "record_id": rid,
            "topic": ref["topic"],
            "research_category": ref["research_category"],
            "text_sha256": result.get("text_sha256") or ref["text_sha256"],
            "n_tokens": result.get("n_tokens") or len(ref.get("token_ids") or []),
            "n_experts": result.get("n_experts", 25),
            "top_k": result.get("top_k", 2),
            "activation_sha256": observed,
            "routing": result["routing"],
        }
        activation_path = output_dir / f"{rid}.npy"
        activation_tmp = output_dir / f"{rid}.npy.tmp"
        with activation_tmp.open("wb") as handle:
            np.save(handle, activations)
        activation_tmp.replace(activation_path)
        trace_tmp = path.with_suffix(path.suffix + ".tmp")
        trace_tmp.write_text(
            json.dumps(_jsonable(routing_payload), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        trace_tmp.replace(path)
        checked = _verify_trace(
            path,
            rid=rid,
            text_sha256=str(ref["text_sha256"]),
            activation_sha256=activation_sha,
        )
        manifest.setdefault("records", {})[rid] = {
            "record_id": rid,
            "research_category": ref["research_category"],
            "topic": ref["topic"],
            "text_sha256": ref["text_sha256"],
            "activation_sha256_reference": activation_sha,
            "routing_json_volume_relpath": path.name,
            "activation_npy_volume_relpath": f"{rid}.npy",
            "routing_sha256": checked["routing_sha256"],
            "routing_hash_provenance": "recorded_at_reextraction_time",
        }
        manifest.update(
            {
                "source": "ipr03_r5_1_targeted_reextraction",
                "campaign_id": payload.get("campaign_id"),
                "original_manifest_sha256": plan["original_manifest_sha256"],
                "n_records": len(manifest["records"]),
            }
        )
        manifest_tmp = manifest_path.with_suffix(".json.tmp")
        manifest_tmp.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        manifest_tmp.replace(manifest_path)
        extracted.append(rid)
        persist_if_volume(output_dir)

    missing = [
        rid
        for rid in plan["target_record_ids"]
        if not (output_dir / f"{rid}.routing.json").is_file()
    ]
    summary = {
        "ok": True,
        "complete": not missing,
        "stage": "routing_reextraction",
        "campaign_id": payload.get("campaign_id"),
        "invocation_id": payload.get("invocation_id"),
        "run_id": payload.get("campaign_id") or payload.get("run_id"),
        "output_path": payload.get("output_path"),
        "n_targets": plan["n_targets"],
        "n_extracted_this_invocation": len(extracted),
        "n_missing": len(missing),
        "missing_record_ids": missing,
        "reextraction_manifest_sha256": _sha(manifest_path)
        if manifest_path.is_file()
        else None,
        "existing_traces_modified": False,
    }
    name = "summary.json" if summary["complete"] else "chunk_progress.json"
    if summary["complete"] and (output_dir / "chunk_progress.json").is_file():
        (output_dir / "chunk_progress.json").unlink()
    (output_dir / name).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    from routerinterp.representations.ipr03_r4.benchmark import write_artifact_seal

    write_artifact_seal(output_dir)
    persist_if_volume(output_dir)
    return summary


def _production_extractor(payload: dict[str, Any]) -> Any:
    import torch

    from routerinterp.fidelity.differential_job import load_pretrained_shared_model
    from routerinterp.fidelity.numerical_policy import apply_locked_path_c
    from routerinterp.representations.job import load_pinned_checkpoint_tokenizer
    from routerinterp.representations.runtime import (
        bind_verified_checkpoint_provenance,
        verify_pretrained_checkpoint,
    )
    from routerinterp.representations.t011_r2.t010_reuse import (
        resolve_model_artifact_dir,
    )
    from routerinterp.representations.t012.extract_co import (
        path_c_routing_extract_adapter,
    )

    artifact = resolve_model_artifact_dir(
        payload.get("model_path"), volume_mount="/models", require_exists=True
    )
    loaded, meta = load_pretrained_shared_model(
        artifact, device=torch.device("cuda"), dtype=torch.bfloat16
    )
    apply_locked_path_c(loaded)
    bound = bind_verified_checkpoint_provenance(dict(meta))
    loaded.load_meta = dict(bound)
    verify_pretrained_checkpoint(loaded, bound)
    tokenizer = load_pinned_checkpoint_tokenizer(artifact)
    return path_c_routing_extract_adapter(
        model=loaded, tokenizer=tokenizer, load_meta=bound
    )


def integrate_routing_manifests(
    *,
    existing_trace_dir: Path,
    reextraction_dir: Path,
    integrated_dir: Path,
) -> dict[str, Any]:
    """Combine authenticated existing and re-extracted traces in a new directory."""
    existing_trace_dir = Path(existing_trace_dir)
    reextraction_dir = Path(reextraction_dir)
    integrated_dir = Path(integrated_dir)
    if integrated_dir.resolve() in {
        existing_trace_dir.resolve(),
        reextraction_dir.resolve(),
    }:
        raise PreflightError("integrated traces must use a separate directory")
    manifest, manifest_sha = original_manifest()
    evidence = load_committed_discovery_evidence()
    integrated_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, Any] = {}
    existing_hashes_before = {}

    for rid, meta in sorted((manifest.get("records") or {}).items()):
        source = existing_trace_dir / str(meta["routing_json_volume_relpath"])
        if not source.is_file():
            raise PreflightError(f"existing routing trace missing: {rid}")
        digest = _sha(source)
        existing_hashes_before[rid] = digest
        checked = _verify_trace(
            source,
            rid=rid,
            text_sha256=str(meta["text_sha256"]),
            activation_sha256=str(meta["activation_sha256_reference"]),
        )
        destination = integrated_dir / source.name
        if destination.is_file() and _sha(destination) != digest:
            raise PreflightError(f"integrated copy differs from existing trace: {rid}")
        if not destination.is_file():
            shutil.copy2(source, destination)
        records[rid] = {
            **meta,
            "routing_json_volume_relpath": destination.name,
            "source": "t012_existing_trace",
            "retrospective_routing_sha256": checked["routing_sha256"],
            "routing_hash_provenance": "retrospective_audit_hash",
            "original_extraction_time_routing_seal": meta.get("routing_sha256")
            is not None,
        }

    new_manifest_path = reextraction_dir / "reextraction_manifest.json"
    if not new_manifest_path.is_file():
        raise PreflightError("re-extraction manifest is missing")
    new_manifest = json.loads(new_manifest_path.read_text(encoding="utf-8"))
    if new_manifest.get("original_manifest_sha256") != manifest_sha:
        raise PreflightError(
            "re-extraction manifest is bound to a different original manifest"
        )
    plan = set(reextraction_targets()["target_record_ids"])
    for rid, meta in sorted((new_manifest.get("records") or {}).items()):
        if rid in records:
            raise PreflightError(f"re-extraction overlaps an existing trace: {rid}")
        if rid not in plan:
            raise PreflightError(f"re-extraction record is outside target set: {rid}")
        source = reextraction_dir / str(meta["routing_json_volume_relpath"])
        if not source.is_file():
            raise PreflightError(f"re-extracted routing trace missing: {rid}")
        ref = evidence[rid]
        checked = _verify_trace(
            source,
            rid=rid,
            text_sha256=str(ref["text_sha256"]),
            activation_sha256=activation_reference(ref),
        )
        if checked["routing_sha256"] != meta.get("routing_sha256"):
            raise PreflightError(f"re-extraction-time routing hash mismatch: {rid}")
        destination = integrated_dir / source.name
        if not destination.is_file():
            shutil.copy2(source, destination)
        elif _sha(destination) != checked["routing_sha256"]:
            raise PreflightError(
                f"integrated copy differs from re-extracted trace: {rid}"
            )
        records[rid] = {
            **meta,
            "routing_json_volume_relpath": destination.name,
            "source": "ipr03_r5_1_targeted_reextraction",
            "routing_sha256": checked["routing_sha256"],
            "routing_hash_provenance": "recorded_at_reextraction_time",
            "original_extraction_time_routing_seal": True,
        }

    for rid, meta in (manifest.get("records") or {}).items():
        source = existing_trace_dir / str(meta["routing_json_volume_relpath"])
        if _sha(source) != existing_hashes_before[rid]:
            raise PreflightError(
                f"existing routing trace changed during integration: {rid}"
            )

    integrated = {
        "n_records": len(records),
        "record_ids": sorted(records),
        "records": records,
        "original_manifest": str(ROUTING_MANIFEST),
        "original_manifest_sha256": manifest_sha,
        "reextraction_manifest_sha256": _sha(new_manifest_path),
        "n_existing_records": len(manifest.get("records") or {}),
        "n_reextracted_records": len(new_manifest.get("records") or {}),
        "existing_traces_modified": False,
        "hash_statement": (
            "Existing T012 routing hashes are retrospective audit hashes. "
            "Re-extracted routing hashes were recorded at re-extraction time."
        ),
    }
    path = integrated_dir / INTEGRATED_MANIFEST_NAME
    path.write_text(json.dumps(integrated, indent=2, sort_keys=True) + "\n")
    result = {
        "ok": True,
        "integrated_manifest": str(path),
        "integrated_manifest_sha256": _sha(path),
        "n_records": len(records),
        "n_existing_records": integrated["n_existing_records"],
        "n_reextracted_records": integrated["n_reextracted_records"],
    }
    persist_if_volume(integrated_dir)
    return result
