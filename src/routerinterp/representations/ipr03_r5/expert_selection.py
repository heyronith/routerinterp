"""Discovery-only selection of the engineering target expert."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root
from routerinterp.representations.ipr03_r1.engineering_gates import (
    expert_targeted_direction,
)
from routerinterp.representations.ipr03_r4.benchmark import load_authenticated_discovery
from routerinterp.representations.ipr03_r4.spec import P2F1_MIN_PROMPTS
from routerinterp.representations.ipr03_r5.routing import (
    ROUTING_MANIFEST,
    WINDOW_LAYERS,
)

ENGINEERING_INTERVENTION_ITERATION = 0
ENGINEERING_MEASUREMENT_ITERATION = 1
N_EXPERTS = 25
MIN_CLASS_RECORDS = 20
MIN_CLASS_TOPICS = 5
MIN_EVALUATION_PROMPTS = P2F1_MIN_PROMPTS


def _sha_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(array, dtype=np.float64)).tobytes()
    ).hexdigest()


def _sequence_digest(tokens: list[int]) -> str:
    return hashlib.sha256(
        json.dumps([int(x) for x in tokens], separators=(",", ":")).encode()
    ).hexdigest()


def reserve_evaluation_prompts(
    discovery: dict[str, Any],
    *,
    excluded_record_ids: set[str],
    n_prompts: int = MIN_EVALUATION_PROMPTS,
) -> list[str]:
    """Reserve evaluation prompts with distinct topics before expert selection."""
    if n_prompts < MIN_EVALUATION_PROMPTS:
        raise PreflightError(
            f"at least {MIN_EVALUATION_PROMPTS} evaluation prompts must be reserved"
        )
    excluded_sequences = set()
    ids = [str(record["record_id"]) for record in discovery["records"]]
    for index, rid in enumerate(ids):
        if rid in excluded_record_ids:
            excluded_sequences.add(_sequence_digest(discovery["token_batches"][index]))
    chosen: list[str] = []
    topics: set[str] = set()
    sequences: set[str] = set()
    rows = sorted(
        zip(discovery["records"], discovery["token_batches"], strict=True),
        key=lambda item: str(item[0]["record_id"]),
    )
    by_category: dict[str, list[tuple[dict[str, Any], list[int]]]] = {}
    for record, tokens in rows:
        category = str(record.get("research_category") or "")
        by_category.setdefault(category, []).append((record, tokens))
    categories = sorted(by_category)
    positions = {category: 0 for category in categories}
    progressed = True
    while len(chosen) < n_prompts and progressed:
        progressed = False
        for category in categories:
            bucket = by_category[category]
            while positions[category] < len(bucket):
                record, tokens = bucket[positions[category]]
                positions[category] += 1
                rid = str(record["record_id"])
                if rid in excluded_record_ids or not tokens:
                    continue
                topic = str(record.get("topic") or "")
                sequence = _sequence_digest([int(x) for x in tokens])
                if (
                    topic in topics
                    or sequence in sequences
                    or sequence in excluded_sequences
                ):
                    continue
                chosen.append(rid)
                topics.add(topic)
                sequences.add(sequence)
                progressed = True
                break
            if len(chosen) == n_prompts:
                break
    if len(chosen) < n_prompts:
        raise PreflightError(
            f"only {len(chosen)} independent evaluation prompts could be reserved"
        )
    return chosen


def _load_selection_traces(
    trace_dir: Path,
    manifest: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    traces: dict[str, dict[str, Any]] = {}
    for rid, meta in sorted((manifest.get("records") or {}).items()):
        path = Path(trace_dir) / str(meta.get("routing_json_volume_relpath"))
        if not path.is_file():
            raise PreflightError(f"routing trace missing for expert selection: {rid}")
        raw = path.read_bytes()
        trace = json.loads(raw)
        if trace.get("record_id") != rid:
            raise PreflightError(f"routing trace identity mismatch: {rid}")
        if trace.get("activation_sha256") != meta.get("activation_sha256_reference"):
            raise PreflightError(f"routing trace activation reference mismatch: {rid}")
        if trace.get("text_sha256") != meta.get("text_sha256"):
            raise PreflightError(f"routing trace text hash mismatch: {rid}")
        traces[rid] = {
            "trace": trace,
            "topic": str(meta.get("topic") or trace.get("topic") or ""),
            "retrospective_routing_sha256": hashlib.sha256(raw).hexdigest(),
        }
    return traces


def _selected_experts(trace: dict[str, Any]) -> set[int]:
    sites = ((trace.get("routing") or {}).get("sites")) or {}
    position = int(trace.get("n_tokens") or 0) - 1
    selected: set[int] = set()
    for layer in WINDOW_LAYERS:
        key = f"iter{ENGINEERING_MEASUREMENT_ITERATION}_layer{layer}"
        site = sites.get(key)
        if not isinstance(site, dict) or "expert_indices" not in site:
            raise PreflightError(f"routing selection site missing: {key}")
        indices = np.asarray(site["expert_indices"])
        if indices.ndim == 3:
            indices = indices[0]
        if position < 0 or position >= indices.shape[0]:
            raise PreflightError(f"last story token missing at {key}")
        selected.update(int(x) for x in indices[position].reshape(-1))
    return selected


def select_engineering_expert(
    *,
    trace_dir: Path,
    root: Path | None = None,
) -> dict[str, Any]:
    discovery = load_authenticated_discovery(root)
    manifest_path = (Path(root) if root is not None else repo_root()) / ROUTING_MANIFEST
    if not manifest_path.is_file():
        manifest_path = repo_root() / ROUTING_MANIFEST
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    traces = _load_selection_traces(trace_dir, manifest)

    evaluation_ids = reserve_evaluation_prompts(
        discovery,
        excluded_record_ids=set(traces),
    )
    selection_ids = [rid for rid in sorted(traces) if rid not in set(evaluation_ids)]
    if set(selection_ids) & set(evaluation_ids):
        raise PreflightError("evaluation prompts overlap expert-selection records")

    candidates = []
    labels_by_expert: dict[int, dict[str, bool]] = {}
    for expert in range(N_EXPERTS):
        routed_ids = []
        unrouted_ids = []
        routed_topics = set()
        unrouted_topics = set()
        labels = {}
        for rid in selection_ids:
            routed = expert in _selected_experts(traces[rid]["trace"])
            labels[rid] = routed
            topic = traces[rid]["topic"]
            if routed:
                routed_ids.append(rid)
                routed_topics.add(topic)
            else:
                unrouted_ids.append(rid)
                unrouted_topics.add(topic)
        eligible = (
            len(routed_ids) >= MIN_CLASS_RECORDS
            and len(unrouted_ids) >= MIN_CLASS_RECORDS
            and len(routed_topics) >= MIN_CLASS_TOPICS
            and len(unrouted_topics) >= MIN_CLASS_TOPICS
        )
        labels_by_expert[expert] = labels
        candidates.append(
            {
                "expert_id": expert,
                "n_routed": len(routed_ids),
                "n_unrouted": len(unrouted_ids),
                "n_routed_topics": len(routed_topics),
                "n_unrouted_topics": len(unrouted_topics),
                "minimum_class_support": min(len(routed_ids), len(unrouted_ids)),
                "eligible": eligible,
            }
        )
    eligible = [row for row in candidates if row["eligible"]]
    if not eligible:
        raise PreflightError(
            "no eligible engineering expert: every expert fails the requirement "
            f"of at least {MIN_CLASS_RECORDS} routed and {MIN_CLASS_RECORDS} "
            f"unrouted records spanning at least {MIN_CLASS_TOPICS} topics"
        )
    chosen = sorted(
        eligible,
        key=lambda row: (-int(row["minimum_class_support"]), int(row["expert_id"])),
    )[0]
    expert_id = int(chosen["expert_id"])
    labels = labels_by_expert[expert_id]

    ids = [str(record["record_id"]) for record in discovery["records"]]
    by_id = {rid: index for index, rid in enumerate(ids)}
    features = np.asarray(
        discovery["features_by_iter"][ENGINEERING_INTERVENTION_ITERATION],
        dtype=np.float64,
    )
    estimation_activations = np.stack([features[by_id[rid]] for rid in selection_ids])
    label_vector = np.asarray([labels[rid] for rid in selection_ids], dtype=bool)
    direction = expert_targeted_direction(estimation_activations, label_vector)

    evaluation_tokens = {
        rid: [int(x) for x in discovery["token_batches"][by_id[rid]]]
        for rid in evaluation_ids
    }
    evidence = {
        "selection_scope": "discovery_only",
        "engineering_intervention_iteration": ENGINEERING_INTERVENTION_ITERATION,
        "routing_measurement_iteration": ENGINEERING_MEASUREMENT_ITERATION,
        "layers": list(WINDOW_LAYERS),
        "token_policy": "last_story_token",
        "n_experts_evaluated": N_EXPERTS,
        "eligibility": {
            "minimum_routed_records": MIN_CLASS_RECORDS,
            "minimum_unrouted_records": MIN_CLASS_RECORDS,
            "minimum_topics_per_class": MIN_CLASS_TOPICS,
        },
        "selection_rule": (
            "maximize minimum class support; ties broken by lowest expert ID"
        ),
        "candidates": candidates,
        "selected_expert_id": expert_id,
        "selected_support": chosen,
        "selection_record_ids": selection_ids,
        "routing_labels": {rid: bool(labels[rid]) for rid in selection_ids},
        "evaluation_record_ids": evaluation_ids,
        "evaluation_reserved_before_selection": True,
        "evaluation_token_sequence_sha256": {
            rid: _sequence_digest(tokens) for rid, tokens in evaluation_tokens.items()
        },
        "direction": direction.tolist(),
        "direction_sha256": _array_sha(direction),
        "direction_activation_iteration": ENGINEERING_INTERVENTION_ITERATION,
        "routing_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "trace_hashes": {
            rid: traces[rid]["retrospective_routing_sha256"] for rid in selection_ids
        },
        "trace_hash_provenance": (
            "retrospective audit hash; not an original extraction-time seal"
        ),
        "disjoint_selection_and_evaluation": not (
            set(selection_ids) & set(evaluation_ids)
        ),
    }
    evidence["selection_sha256"] = _sha_json(evidence)
    evidence["activations"] = estimation_activations
    evidence["routed_to_expert"] = label_vector
    evidence["token_batches"] = [evaluation_tokens[rid] for rid in evaluation_ids]
    return evidence


def frozen_selection_record(selection: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in selection.items()
        if key not in {"activations", "routed_to_expert", "token_batches"}
    }
