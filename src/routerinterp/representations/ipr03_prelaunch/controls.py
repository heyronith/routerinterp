"""Discovery-only F3 control ensembles. Does not regenerate primary directions."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_prelaunch.spec import (
    COVARIANCE_SEED,
    ISOTROPIC_SEED,
    LEXICAL_ENSEMBLE_CONSTRUCTS,
    N_CONTROL_DIRECTIONS,
    SELECTED_ITERATION,
    SEMANTIC_PAIR_SEED,
)
from routerinterp.representations.ipr03_r4.integrity import (
    load_committed_discovery_evidence,
)
from routerinterp.representations.ipr03_r5.canonical_directions import (
    array_sha256,
    load_canonical_direction,
    load_canonical_json,
    verify_canonical_directions,
)


def _unit(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm == 0:
        raise PreflightError("control direction has zero norm")
    return arr / norm


def ensemble_sha256(directions: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for direction in directions:
        digest.update(np.ascontiguousarray(direction, dtype=np.float64).tobytes())
    return digest.hexdigest()


def effective_rank(matrix: np.ndarray) -> dict[str, float]:
    singular = np.linalg.svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
    total = float(np.sum(singular))
    if total == 0:
        return {"participation_ratio": 0.0, "numerical_rank": 0.0}
    weights = singular / total
    participation = float(1.0 / np.sum(weights**2))
    numerical = float(np.sum(singular > 1e-8 * singular[0]))
    return {"participation_ratio": participation, "numerical_rank": numerical}


def load_discovery_matrix(
    *,
    iteration: int = SELECTED_ITERATION,
) -> dict[str, Any]:
    evidence = load_committed_discovery_evidence()
    record_ids = sorted(evidence)
    features = []
    categories = []
    topics = []
    for rid in record_ids:
        row = evidence[rid]
        values = row["iterations"][int(iteration)]["last_token_values"]
        features.append(np.asarray(values, dtype=np.float64))
        categories.append(str(row["research_category"]).lower())
        topics.append(str(row["topic"]))
    matrix = np.stack(features, axis=0)
    return {
        "record_ids": record_ids,
        "features": matrix,
        "categories": categories,
        "topics": topics,
        "iteration": int(iteration),
        "n_records": len(record_ids),
        "dim": int(matrix.shape[1]),
    }


def isotropic_ensemble(*, dim: int, seed: int = ISOTROPIC_SEED) -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(seed))
    directions = [_unit(rng.normal(size=dim)) for _ in range(N_CONTROL_DIRECTIONS)]
    return _ensemble_record(
        name="isotropic",
        directions=directions,
        seed=seed,
        support={"construction": "seeded_unit_gaussian", "n": N_CONTROL_DIRECTIONS},
        category_balance={"applicable": False},
    )


def covariance_shaped_ensemble(
    features: np.ndarray,
    *,
    seed: int = COVARIANCE_SEED,
) -> dict[str, Any]:
    x = np.asarray(features, dtype=np.float64)
    centered = x - x.mean(axis=0, keepdims=True)
    # Centered discovery activation covariance; labels are unused.
    cov = (centered.T @ centered) / max(centered.shape[0] - 1, 1)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 0.0, None)
    sqrt_cov = (evecs * np.sqrt(evals)) @ evecs.T
    rng = np.random.Generator(np.random.PCG64(seed))
    directions = [
        _unit(sqrt_cov @ rng.normal(size=x.shape[1]))
        for _ in range(N_CONTROL_DIRECTIONS)
    ]
    cov_rank = effective_rank(np.diag(np.sqrt(evals)))
    return _ensemble_record(
        name="covariance_shaped_discovery_only",
        directions=directions,
        seed=seed,
        support={
            "n_discovery_records": int(x.shape[0]),
            "centered": True,
            "covariance": "centered_discovery_activation_covariance",
            "sampling": "seeded_gaussian_times_covariance_square_root",
            "covariance_effective_rank": cov_rank,
        },
        category_balance={"applicable": False, "labels_unused": True},
    )


def select_semantic_topic_pairs(topics: list[str]) -> list[tuple[str, str]]:
    """Select topic pairs from topic identity only, before any routing inspection."""
    unique = sorted(set(topics))
    scored: list[tuple[str, str, str]] = []
    for i, left in enumerate(unique):
        for right in unique[i + 1 :]:
            digest = hashlib.sha256(
                f"{SEMANTIC_PAIR_SEED}|{left}|{right}".encode()
            ).hexdigest()
            scored.append((digest, left, right))
    scored.sort()
    pairs = [(left, right) for _, left, right in scored[:N_CONTROL_DIRECTIONS]]
    if len(pairs) < N_CONTROL_DIRECTIONS:
        raise PreflightError("fewer than 32 discovery topic pairs")
    return pairs


def _category_balanced_topic_mean(
    features: np.ndarray,
    categories: list[str],
    topics: list[str],
    topic: str,
) -> tuple[np.ndarray, dict[str, int]]:
    by_category: dict[str, list[int]] = defaultdict(list)
    for index, (cat, top) in enumerate(zip(categories, topics, strict=True)):
        if top == topic:
            by_category[cat].append(index)
    if not by_category:
        raise PreflightError(f"topic has no discovery records: {topic}")
    means = []
    support = {}
    for category in sorted(by_category):
        idx = by_category[category]
        support[category] = len(idx)
        means.append(features[idx].mean(axis=0))
    return np.mean(np.stack(means, axis=0), axis=0), support


def semantic_ensemble(
    features: np.ndarray,
    categories: list[str],
    topics: list[str],
) -> dict[str, Any]:
    pairs = select_semantic_topic_pairs(topics)
    directions = []
    pair_rows = []
    category_totals: dict[str, int] = defaultdict(int)
    for left, right in pairs:
        mean_left, support_left = _category_balanced_topic_mean(
            features, categories, topics, left
        )
        mean_right, support_right = _category_balanced_topic_mean(
            features, categories, topics, right
        )
        directions.append(_unit(mean_left - mean_right))
        for category, count in support_left.items():
            category_totals[category] += count
        for category, count in support_right.items():
            category_totals[category] += count
        pair_rows.append(
            {
                "topic_a": left,
                "topic_b": right,
                "support_a": support_left,
                "support_b": support_right,
                "n_categories_a": len(support_left),
                "n_categories_b": len(support_right),
            }
        )
    return _ensemble_record(
        name="non_affective_semantic",
        directions=directions,
        seed=SEMANTIC_PAIR_SEED,
        support={
            "pair_selection": "deterministic_sha256_before_routing_inspection",
            "routing_inspected_during_selection": False,
            "pairs": pair_rows,
        },
        category_balance={
            "method": "equal_weight_mean_of_category_means_within_topic",
            "category_record_counts_across_selected_pairs": dict(category_totals),
        },
    )


def lexical_ensemble(construct: str) -> dict[str, Any]:
    payload = load_canonical_json(f"lexical_{construct}")
    directions = []
    for item in payload["directions"]:
        direction = _unit(np.asarray(item["direction"], dtype=np.float64))
        if array_sha256(direction) != item["sha256"] and array_sha256(
            np.asarray(item["direction"], dtype=np.float64)
        ) != item["sha256"]:
            # Canonical lexical hashes were recorded on the stored vectors.
            stored = np.asarray(item["direction"], dtype=np.float64)
            if array_sha256(stored) != item["sha256"]:
                raise PreflightError(
                    f"lexical direction hash mismatch: {construct} {item['index']}"
                )
        directions.append(_unit(np.asarray(item["direction"], dtype=np.float64)))
    if len(directions) < N_CONTROL_DIRECTIONS:
        raise PreflightError(
            f"lexical ensemble {construct} has fewer than 32 directions"
        )
    record = _ensemble_record(
        name=f"lexical_control_{construct}",
        directions=directions,
        seed=payload.get("seed"),
        support={
            "source": "canonical_frozen_lexical_ensemble",
            "construct": construct,
            "n_directions": len(directions),
            "regenerated": False,
        },
        category_balance={"within_category": payload.get("within_category")},
    )
    record["source_ensemble_sha256"] = payload.get("ensemble_sha256")
    return record


def primary_directions() -> dict[str, np.ndarray]:
    verify_canonical_directions()
    return {
        "desperation_versus_other_affect": load_canonical_direction(
            "desperation_versus_other_affect__iter_0_steering"
        ),
        "relaxation_versus_other_affect": load_canonical_direction(
            "relaxation_versus_other_affect__iter_0_steering"
        ),
    }


def alignment_with_primary(
    directions: list[np.ndarray],
    primary: dict[str, np.ndarray],
) -> dict[str, Any]:
    out = {}
    for name, vector in primary.items():
        cosines = [
            float(np.dot(_unit(direction), _unit(vector))) for direction in directions
        ]
        out[name] = {
            "median_abs_cosine": float(np.median(np.abs(cosines))),
            "max_abs_cosine": float(np.max(np.abs(cosines))),
            "cosines": cosines,
        }
    return out


def match_control_to_realized_norm(
    control_direction: np.ndarray,
    realized_treatment_norm: float,
) -> dict[str, Any]:
    direction = _unit(control_direction)
    scale = float(realized_treatment_norm)
    delta = direction * scale
    return {
        "matched_on": "realized_delta_norm",
        "realized_treatment_norm": scale,
        "control_delta_norm": float(np.linalg.norm(delta)),
        "delta": delta,
    }


def _ensemble_record(
    *,
    name: str,
    directions: list[np.ndarray],
    seed: Any,
    support: dict[str, Any],
    category_balance: dict[str, Any],
) -> dict[str, Any]:
    stacked = np.stack(directions, axis=0)
    hashes = [array_sha256(direction) for direction in directions]
    return {
        "ok": True,
        "name": name,
        "n_directions": len(directions),
        "seed": seed,
        "direction_sha256": hashes,
        "ensemble_sha256": ensemble_sha256(directions),
        "support": support,
        "effective_rank": effective_rank(stacked),
        "category_balance": category_balance,
        "directions": directions,
    }


def build_control_ensembles() -> dict[str, Any]:
    data = load_discovery_matrix()
    primary = primary_directions()
    ensembles = {
        "isotropic": isotropic_ensemble(dim=data["dim"]),
        "covariance_shaped_discovery_only": covariance_shaped_ensemble(
            data["features"]
        ),
        "non_affective_semantic": semantic_ensemble(
            data["features"], data["categories"], data["topics"]
        ),
    }
    for construct in LEXICAL_ENSEMBLE_CONSTRUCTS:
        ensembles[f"lexical_control_{construct}"] = lexical_ensemble(construct)
    archived = {}
    for name, ensemble in ensembles.items():
        archived[name] = {
            key: value
            for key, value in ensemble.items()
            if key != "directions"
        }
        archived[name]["alignment_with_primary_directions"] = alignment_with_primary(
            ensemble["directions"], primary
        )
        archived[name]["n_directions"] = ensemble["n_directions"]
    return {
        "ok": all(item["n_directions"] >= 32 for item in archived.values()),
        "iteration": data["iteration"],
        "n_discovery_records": data["n_records"],
        "primary_directions_regenerated": False,
        "routing_inspected_for_semantic_pairs": False,
        "ensembles": archived,
        "_directions": {name: item["directions"] for name, item in ensembles.items()},
    }


def write_control_artifacts(output_dir: Path, built: dict[str, Any]) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"ok": True, "ensembles": {}}
    for name, directions in built["_directions"].items():
        files = []
        for index, direction in enumerate(directions):
            filename = f"{name}__{index:02d}.npy"
            path = output_dir / filename
            np.save(path, np.asarray(direction, dtype=np.float64))
            files.append(
                {
                    "path": filename,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "array_sha256": array_sha256(direction),
                }
            )
        meta = dict(built["ensembles"][name])
        meta["files"] = files
        meta_path = output_dir / f"{name}.json"
        meta_path.write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        manifest["ensembles"][name] = {
            "ensemble_sha256": meta["ensemble_sha256"],
            "n_directions": meta["n_directions"],
            "meta_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
        }
    manifest_path = output_dir / "control_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return manifest
