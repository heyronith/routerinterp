"""Local T011-R2-A reproducibility analysis (synthetic-capable; no GPU)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from routerinterp.representations.t011_r1.linear import unit_difference_of_means
from routerinterp.representations.t011_r2.metrics import (
    evaluate_activation_gate,
    paired_cosine,
    paired_l2,
    spearman_rho,
    topic_clustered_bootstrap_median,
    topic_grouped_session_probe,
)
from routerinterp.representations.t011_r2.spec import (
    AGGREGATION_RULES,
    PAIRWISE_COMPARES,
    TARGET_CATEGORIES,
)


def _stack_by_record(
    activations: dict[str, np.ndarray],
    record_ids: list[str],
) -> np.ndarray:
    """Stack activations[record_id] -> (n, n_iter, d)."""
    return np.stack([activations[rid] for rid in record_ids], axis=0)


def compare_activation_pairs(
    left: np.ndarray,
    right: np.ndarray,
    *,
    topics: list[str],
    categories: list[str],
    original_sessions: list[str],
    pair_name: str,
    seed: int,
) -> dict[str, Any]:
    """Compare paired activations across iterations; stratify historical report."""
    if left.shape != right.shape:
        raise ValueError("activation tensors must share shape")
    n, n_iter, _dim = left.shape
    per_iter: dict[str, Any] = {}
    all_cos: list[float] = []
    all_topics: list[str] = []
    strat: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for iteration in range(n_iter):
        cosines = []
        l2s = []
        for i in range(n):
            c = paired_cosine(left[i, iteration], right[i, iteration])
            cosines.append(c)
            l2s.append(paired_l2(left[i, iteration], right[i, iteration]))
            all_cos.append(c)
            all_topics.append(topics[i])
            key = f"{original_sessions[i]}|{categories[i]}"
            strat[key]["cosine"].append(c)
        boot = topic_clustered_bootstrap_median(
            np.asarray(cosines, dtype=float),
            topics,
            seed=seed + iteration,
        )
        per_iter[str(iteration)] = {
            "median_cosine": float(np.median(cosines)),
            "median_l2": float(np.median(l2s)),
            "bootstrap": boot,
            "gate": evaluate_activation_gate(boot),
        }
    overall = topic_clustered_bootstrap_median(
        np.asarray(all_cos, dtype=float),
        all_topics,
        seed=seed + 100,
    )
    # Category medians across iterations (flatten iterations per category).
    by_cat: dict[str, list[float]] = {cat: [] for cat in TARGET_CATEGORIES}
    for iteration in range(n_iter):
        for i in range(n):
            by_cat[categories[i]].append(
                paired_cosine(left[i, iteration], right[i, iteration])
            )
    cat_medians = {
        cat: float(np.median(vals)) if vals else None for cat, vals in by_cat.items()
    }
    n_cat_pass = sum(
        1 for cat, med in cat_medians.items() if med is not None and med >= 0.95
    )
    overall_gate = evaluate_activation_gate(overall)
    decision = overall_gate["decision"]
    if decision == "pass" and n_cat_pass < 3:
        decision = "inconclusive"
    historical_strata = {
        key: {
            "n": len(vals["cosine"]),
            "median_cosine": float(np.median(vals["cosine"])),
        }
        for key, vals in sorted(strat.items())
    }
    return {
        "pair": pair_name,
        "per_iteration": per_iter,
        "overall_bootstrap": overall,
        "category_medians": cat_medians,
        "n_categories_meeting_median_0_95": n_cat_pass,
        "decision": decision,
        "historical_discrepancy_by_original_session_and_category": (
            historical_strata if pair_name.startswith("historical_") else None
        ),
        "aggregation": AGGREGATION_RULES["activation_and_projection"],
    }


def estimate_identical_sample_direction(
    features: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    return unit_difference_of_means(features, labels)


def compare_identical_sample_directions(
    directions: dict[str, dict[str, np.ndarray]],
    *,
    frozen_full_discovery: dict[str, np.ndarray] | None,
    seed: int,
) -> dict[str, Any]:
    """Compare directions fit on identical pilot samples/contrasts.

    ``directions[session][contrast]`` are unit vectors. Distinguishes these from
    optional full-discovery frozen T011-R1 EOC directions (reporting only).
    """
    sessions = sorted(directions)
    contrasts = sorted({c for sess in sessions for c in directions[sess]})
    pairwise: dict[str, Any] = {}
    for a, b in (
        ("historical", "session_a"),
        ("historical", "session_b"),
        ("session_a", "session_b"),
    ):
        if a not in directions or b not in directions:
            continue
        cos_by_contrast = {}
        values = []
        for contrast in contrasts:
            if contrast not in directions[a] or contrast not in directions[b]:
                continue
            c = paired_cosine(directions[a][contrast], directions[b][contrast])
            cos_by_contrast[contrast] = c
            values.append(c)
        pairwise[f"{a}_versus_{b}"] = {
            "by_contrast": cos_by_contrast,
            "median": float(np.median(values)) if values else None,
            "all_contrasts_ge_0_90": bool(values and all(v >= 0.90 for v in values)),
        }
    frozen_report = None
    if frozen_full_discovery is not None:
        frozen_report = {}
        for session in sessions:
            frozen_report[session] = {
                contrast: paired_cosine(
                    directions[session][contrast], frozen_full_discovery[contrast]
                )
                for contrast in contrasts
                if contrast in directions[session] and contrast in frozen_full_discovery
            }
    return {
        "estimate_on": "identical_pilot_records_and_contrast_definitions",
        "pairwise_identical_sample": pairwise,
        "cosine_to_full_discovery_frozen_t011_r1_eoc": frozen_report,
        "note": (
            "Identical-sample directions are the acceptance target. "
            "Cosines to full-discovery frozen directions are reporting-only."
        ),
        "aggregation": AGGREGATION_RULES["direction_identical_sample"],
        "seed": seed,
    }


def compare_projection_pairs(
    left: np.ndarray,
    right: np.ndarray,
    *,
    topics: list[str],
    pair_name: str,
    seed: int,
) -> dict[str, Any]:
    """left/right are projection scalars shape (n, n_iter)."""
    n, n_iter = left.shape
    rhos = []
    rho_topics: list[str] = []
    per_iter = {}
    for iteration in range(n_iter):
        rho = spearman_rho(left[:, iteration], right[:, iteration])
        per_iter[str(iteration)] = {"spearman": rho}
        if rho is not None:
            # replicate rho across topics for clustered bootstrap of median rho
            # using per-topic spearman when possible
            for topic in sorted(set(topics)):
                idx = [i for i, t in enumerate(topics) if t == topic]
                if len(idx) < 3:
                    continue
                tr = spearman_rho(left[idx, iteration], right[idx, iteration])
                if tr is not None:
                    rhos.append(tr)
                    rho_topics.append(topic)
    if not rhos:
        # fall back to repeating overall per-iter rho once per topic
        for iteration in range(n_iter):
            rho = per_iter[str(iteration)]["spearman"]
            if rho is None:
                continue
            for topic in sorted(set(topics)):
                rhos.append(rho)
                rho_topics.append(topic)
    boot = topic_clustered_bootstrap_median(
        np.asarray(rhos, dtype=float),
        rho_topics,
        seed=seed,
    )
    from routerinterp.representations.t011_r2.metrics import (
        decide_threshold_with_precision,
    )
    from routerinterp.representations.t011_r2.spec import ACCEPTANCE_CRITERIA

    decision = decide_threshold_with_precision(
        observed=boot.get("observed_median"),
        ci95_low=boot.get("ci95_low"),
        ci95_high=boot.get("ci95_high"),
        minimum=float(ACCEPTANCE_CRITERIA["projection_spearman_identical_sample_min"]),
        max_width=float(ACCEPTANCE_CRITERIA["max_ci_width_for_decisive_call"]),
        n_clusters=boot.get("n_topics"),
    )
    return {
        "pair": pair_name,
        "per_iteration": per_iter,
        "bootstrap": boot,
        "decision": decision,
        "n": n,
        "n_iter": n_iter,
    }


def run_synthetic_reproducibility_analysis(
    *,
    record_ids: list[str],
    topics: list[str],
    categories: list[str],
    original_sessions: list[str],
    activations: dict[str, dict[str, np.ndarray]],
    labels_by_contrast: dict[str, np.ndarray],
    seed: int = 20261217,
) -> dict[str, Any]:
    """Analyze historical/A/B activations already in memory (local/synthetic).

    ``activations`` maps session -> {record_id: array(n_iter, d)}.
    """
    required = ("historical", "session_a", "session_b")
    for name in required:
        if name not in activations:
            raise KeyError(name)
    hist = _stack_by_record(activations["historical"], record_ids)
    a = _stack_by_record(activations["session_a"], record_ids)
    b = _stack_by_record(activations["session_b"], record_ids)
    pair_map = {
        "historical_versus_session_a": (hist, a),
        "historical_versus_session_b": (hist, b),
        "session_a_versus_session_b": (a, b),
    }
    activation_reports = {}
    for pair_name in PAIRWISE_COMPARES:
        left, right = pair_map[pair_name]
        activation_reports[pair_name] = compare_activation_pairs(
            left,
            right,
            topics=topics,
            categories=categories,
            original_sessions=original_sessions,
            pair_name=pair_name,
            seed=seed,
        )
    # Identical-sample directions on end-of-core iteration features.
    eoc = hist.shape[1] - 1
    directions: dict[str, dict[str, np.ndarray]] = {}
    for session_name, tensor in (
        ("historical", hist),
        ("session_a", a),
        ("session_b", b),
    ):
        directions[session_name] = {}
        for contrast, labels in labels_by_contrast.items():
            directions[session_name][contrast] = estimate_identical_sample_direction(
                tensor[:, eoc, :], labels
            )
    direction_report = compare_identical_sample_directions(
        directions, frozen_full_discovery=None, seed=seed
    )
    # Projections onto historical identical-sample direction (first contrast).
    contrast0 = sorted(labels_by_contrast)[0]
    direction_hist = directions["historical"][contrast0]

    def project_all(tensor: np.ndarray) -> np.ndarray:
        out = np.zeros((tensor.shape[0], tensor.shape[1]), dtype=float)
        for it in range(tensor.shape[1]):
            out[:, it] = tensor[:, it, :] @ direction_hist
        return out

    proj_hist = project_all(hist)
    proj_a = project_all(a)
    proj_b = project_all(b)
    projection_reports = {}
    for pair_name, left, right, offset in (
        ("historical_versus_session_a", proj_hist, proj_a, 3),
        ("historical_versus_session_b", proj_hist, proj_b, 4),
        ("session_a_versus_session_b", proj_a, proj_b, 5),
    ):
        projection_reports[pair_name] = compare_projection_pairs(
            left,
            right,
            topics=topics,
            pair_name=pair_name,
            seed=seed + offset,
        )
    # Session probe: label session_a vs session_b using concatenated EOC features.
    # Build paired topic-grouped design: for each record, two rows (A/B).
    sess_features = []
    sess_labels = []
    sess_topics = []
    for i, topic in enumerate(topics):
        sess_features.append(a[i, eoc])
        sess_labels.append(0)
        sess_topics.append(topic)
        sess_features.append(b[i, eoc])
        sess_labels.append(1)
        sess_topics.append(topic)
    session_probe = topic_grouped_session_probe(
        np.asarray(sess_labels, dtype=int),
        np.stack(sess_features, axis=0),
        sess_topics,
        seed=seed + 9,
    )
    return {
        "activation_comparisons": activation_reports,
        "direction_comparisons": direction_report,
        "projection_comparisons": projection_reports,
        "session_probe": session_probe,
        "pairwise_required": list(PAIRWISE_COMPARES),
    }
