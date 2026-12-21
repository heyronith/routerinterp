"""Authentication and disjoint partitioning of GPU engineering inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_r4.benchmark import load_authenticated_discovery
from routerinterp.representations.ipr03_r4.spec import P2F1_MIN_PROMPTS
from routerinterp.representations.ipr03_r5.routing import (
    ROUTING_MANIFEST,
    WINDOW_LAYERS,
)

TARGET_EXPERT_ID = 0
ROUTING_LABEL_RULE = (
    "target expert 0 is selected at the last story token in at least one of "
    "recurrent layers 8-10 at the intervention iteration"
)


def _sequence_digest(tokens: list[int]) -> str:
    return hashlib.sha256(
        json.dumps([int(x) for x in tokens], separators=(",", ":")).encode()
    ).hexdigest()


def routing_labels_from_traces(
    trace_dir: Path,
    *,
    intervention_iteration: int,
    target_expert: int = TARGET_EXPERT_ID,
) -> dict[str, Any]:
    root = repo_root()
    manifest_path = root / ROUTING_MANIFEST
    if not manifest_path.is_file():
        raise PreflightError("committed T012 routing manifest missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels: dict[str, bool] = {}
    hashes: dict[str, str] = {}
    for rid, meta in sorted((manifest.get("records") or {}).items()):
        path = Path(trace_dir) / str(meta.get("routing_json_volume_relpath"))
        if not path.is_file():
            raise PreflightError(f"routing trace missing for routing label: {rid}")
        raw = path.read_bytes()
        trace = json.loads(raw)
        if trace.get("record_id") != rid:
            raise PreflightError(f"routing trace identity mismatch: {rid}")
        if trace.get("activation_sha256") != meta.get("activation_sha256_reference"):
            raise PreflightError(f"routing trace activation reference mismatch: {rid}")
        if trace.get("text_sha256") != meta.get("text_sha256"):
            raise PreflightError(f"routing trace text hash mismatch: {rid}")
        sites = ((trace.get("routing") or {}).get("sites")) or {}
        position = int(trace.get("n_tokens") or 0) - 1
        selected = False
        for layer in WINDOW_LAYERS:
            key = f"iter{int(intervention_iteration)}_layer{layer}"
            site = sites.get(key)
            if not isinstance(site, dict) or "expert_indices" not in site:
                raise PreflightError(f"routing label site missing: {rid} {key}")
            indices = np.asarray(site["expert_indices"])
            if indices.ndim == 3:
                indices = indices[0]
            if position < 0 or position >= indices.shape[0]:
                raise PreflightError(f"last story token missing in {rid} {key}")
            if int(target_expert) in {int(x) for x in indices[position].reshape(-1)}:
                selected = True
        labels[rid] = selected
        hashes[rid] = hashlib.sha256(raw).hexdigest()
    if len(set(labels.values())) < 2:
        raise PreflightError(
            "authenticated routing labels do not contain both routed "
            "and unrouted states"
        )
    return {
        "labels": labels,
        "retrospective_trace_sha256": hashes,
        "hash_provenance": "retrospective audit hash; not an extraction-time seal",
        "target_expert_id": int(target_expert),
        "rule": ROUTING_LABEL_RULE,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }


def authenticate_engineering_inputs(
    payload: dict[str, Any],
    *,
    trace_dir: Path,
    intervention_iteration: int,
    root: Path | None = None,
) -> dict[str, Any]:
    discovery = load_authenticated_discovery(root)
    records = discovery["records"]
    ids = [str(record["record_id"]) for record in records]
    by_id = {rid: i for i, rid in enumerate(ids)}

    supplied_ids = payload.get("activation_record_ids")
    if supplied_ids is None:
        supplied_ids = ids
    supplied_ids = [str(x) for x in supplied_ids]
    if len(supplied_ids) != len(set(supplied_ids)):
        raise PreflightError("activation record ids contain duplicates")
    if "activations" not in payload:
        raise PreflightError("GPU engineering requires discovery activations")
    activations = np.asarray(payload["activations"], dtype=np.float64)
    if activations.ndim != 2 or activations.shape[0] != len(supplied_ids):
        raise PreflightError("activation rows do not align with activation record ids")
    iteration = int(intervention_iteration)
    reference = np.asarray(discovery["features_by_iter"][iteration], dtype=np.float64)
    for row, rid in enumerate(supplied_ids):
        if rid not in by_id:
            raise PreflightError(
                f"activation record {rid} is absent from committed discovery evidence"
            )
        expected = reference[by_id[rid]]
        if activations.shape[1] != expected.shape[0] or not np.array_equal(
            activations[row], expected
        ):
            raise PreflightError(
                f"discovery activation differs from committed evidence: {rid}"
            )

    from routerinterp.representations.ipr03_r5.expert_selection import (
        ENGINEERING_INTERVENTION_ITERATION,
        frozen_selection_record,
        select_engineering_expert,
    )

    if iteration != ENGINEERING_INTERVENTION_ITERATION:
        raise PreflightError(
            "engineering intervention iteration is fixed at "
            f"{ENGINEERING_INTERVENTION_ITERATION}, got {iteration}"
        )
    if "target_expert" in payload or "target_expert_id" in payload:
        raise PreflightError(
            "caller-supplied target expert is refused; the engineering expert "
            "is selected from discovery routing traces"
        )
    selection = select_engineering_expert(trace_dir=trace_dir, root=root)
    frozen_path = (
        repo_root() / "execution_records/ipr_03_r5_1/engineering_expert_selection.json"
    )
    if frozen_path.is_file():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        if frozen.get("selection_sha256") != selection["selection_sha256"]:
            raise PreflightError(
                "engineering expert selection differs from frozen selection evidence"
            )
    labels = {rid: bool(value) for rid, value in selection["routing_labels"].items()}
    label_evidence = {
        "target_expert_id": selection["selected_expert_id"],
        "rule": (
            "selected expert is present at the last story token in at least one "
            "of recurrent layers 8-10 at routing measurement iteration 1"
        ),
        "routing_measurement_iteration": selection["routing_measurement_iteration"],
        "manifest_sha256": selection["routing_manifest_sha256"],
        "hash_provenance": selection["trace_hash_provenance"],
    }
    estimation_ids = [rid for rid in supplied_ids if rid in labels]
    if len(estimation_ids) < 4:
        raise PreflightError(
            "too few authenticated routing labels for direction estimation"
        )
    expected_labels = np.asarray([labels[rid] for rid in estimation_ids], dtype=bool)
    if "routed_to_expert" in payload:
        supplied_labels = (
            np.asarray(payload["routed_to_expert"]).astype(bool).reshape(-1)
        )
        label_ids = payload.get("routing_label_record_ids")
        if label_ids is None:
            if supplied_labels.shape[0] != len(supplied_ids):
                raise PreflightError(
                    "routing labels do not align with activation records"
                )
            label_ids = supplied_ids
        label_ids = [str(x) for x in label_ids]
        if supplied_labels.shape[0] != len(label_ids):
            raise PreflightError(
                "routing labels do not align with routing label record ids"
            )
        for rid, value in zip(label_ids, supplied_labels, strict=True):
            if rid not in labels:
                raise PreflightError(
                    f"routing label for {rid} has no committed routing-trace evidence"
                )
            if bool(value) != bool(labels[rid]):
                raise PreflightError(
                    f"routing label differs from committed routing trace: {rid}"
                )

    estimation_set = set(estimation_ids)
    estimation_sequences = {
        _sequence_digest(discovery["token_batches"][by_id[rid]])
        for rid in estimation_ids
    }
    evaluation_candidates = [
        rid
        for rid in ids
        if rid not in estimation_set
        and _sequence_digest(discovery["token_batches"][by_id[rid]])
        not in estimation_sequences
    ]
    requested = payload.get("evaluation_record_ids")
    reserved = [str(x) for x in selection["evaluation_record_ids"]]
    if requested is None:
        evaluation_ids = reserved
    else:
        evaluation_ids = [str(x) for x in requested]
        if evaluation_ids != reserved:
            raise PreflightError(
                "evaluation prompts differ from the prompts reserved before "
                "expert selection"
            )
    del evaluation_candidates
    if len(evaluation_ids) != len(set(evaluation_ids)):
        raise PreflightError("engineering evaluation record ids contain duplicates")
    if len(evaluation_ids) < P2F1_MIN_PROMPTS:
        raise PreflightError(
            f"P2-F1 requires at least {P2F1_MIN_PROMPTS} evaluation prompts"
        )
    overlap = sorted(set(evaluation_ids) & estimation_set)
    if overlap:
        raise PreflightError(
            "target-direction estimation and engineering evaluation prompts overlap: "
            f"{overlap}"
        )
    token_batches = []
    for rid in evaluation_ids:
        if rid not in by_id:
            raise PreflightError(
                f"engineering prompt {rid} is absent from committed discovery evidence"
            )
        tokens = [int(x) for x in discovery["token_batches"][by_id[rid]]]
        if not tokens:
            raise PreflightError(f"engineering prompt {rid} has no committed token ids")
        if _sequence_digest(tokens) in estimation_sequences:
            raise PreflightError(
                f"engineering prompt {rid} repeats a direction-estimation "
                "token sequence"
            )
        token_batches.append(tokens)
    if "token_batches" in payload and payload.get("token_batches"):
        supplied_batches = [
            [int(x) for x in batch] for batch in payload["token_batches"]
        ]
        if supplied_batches != token_batches:
            raise PreflightError(
                "engineering token batches differ from authenticated evaluation prompts"
            )

    estimation_positions = [supplied_ids.index(rid) for rid in estimation_ids]
    return {
        "ok": True,
        "activations": activations[estimation_positions],
        "routed_to_expert": expected_labels,
        "estimation_record_ids": estimation_ids,
        "evaluation_record_ids": evaluation_ids,
        "token_batches": token_batches,
        "disjoint": True,
        "intervention_iteration": iteration,
        "routing_label_evidence": {
            key: value
            for key, value in label_evidence.items()
            if key not in {"labels", "retrospective_trace_sha256"}
        },
        "n_routing_labels": len(labels),
        "committed_evidence_manifest": (
            "execution_records/ipr_03_r4_2/inputs/committed_evidence_manifest.json"
        ),
        "prompt_source": "committed discovery token ids",
        "selected_expert_id": int(selection["selected_expert_id"]),
        "direction": selection["direction"],
        "direction_sha256": selection["direction_sha256"],
        "expert_selection": frozen_selection_record(selection),
        "routing_measurement_iteration": selection["routing_measurement_iteration"],
    }
