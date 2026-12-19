"""Local T011-R2-A-R1 reproducibility analysis (synthetic-capable; no GPU)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from routerinterp.representations.t011_r1.linear import unit_difference_of_means
from routerinterp.representations.t011_r2.contrasts import (
    contrast_mask_and_labels,
    primary_constructs,
)
from routerinterp.representations.t011_r2.frozen_directions import (
    frozen_projection_ranges,
)
from routerinterp.representations.t011_r2.metrics import (
    Decision,
    decide_threshold_with_precision,
    evaluate_activation_gate,
    paired_cosine,
    paired_l2,
    spearman_rho,
    topic_clustered_bootstrap_median,
    topic_clustered_bootstrap_projection_spearman,
    topic_grouped_session_probe,
    unify_decisions,
)
from routerinterp.representations.t011_r2.spec import (
    ACCEPTANCE_CRITERIA,
    AGGREGATION_RULES,
    N_BOOTSTRAP,
    N_ITERATIONS,
    PAIRWISE_COMPARES,
    PRESCRIBED_CONTRASTS,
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
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """Compare paired activations across iterations; stratify historical report."""
    if left.shape != right.shape:
        raise ValueError("activation tensors must share shape")
    n, n_iter, _dim = left.shape
    if n_iter != N_ITERATIONS:
        raise ValueError(f"expected {N_ITERATIONS} iterations, got {n_iter}")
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
            n_bootstrap=n_bootstrap,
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
        n_bootstrap=n_bootstrap,
    )
    by_cat: dict[str, list[float]] = {cat: [] for cat in TARGET_CATEGORIES}
    for iteration in range(n_iter):
        for i in range(n):
            by_cat[categories[i]].append(
                paired_cosine(left[i, iteration], right[i, iteration])
            )
    cat_medians = {
        cat: float(np.median(vals)) if vals else None for cat, vals in by_cat.items()
    }
    threshold = float(ACCEPTANCE_CRITERIA["paired_activation_median_cosine_min"])
    n_cat_pass = sum(
        1 for cat, med in cat_medians.items() if med is not None and med >= threshold
    )
    overall_gate = evaluate_activation_gate(overall)
    decision: Decision = overall_gate["decision"]
    is_historical = pair_name.startswith("historical_")
    if is_historical and ACCEPTANCE_CRITERIA[
        "require_historical_primary_constructs_individually"
    ]:
        primary_ok = all(
            cat_medians.get(cat) is not None and cat_medians[cat] >= threshold
            for cat in primary_constructs()
        )
        if decision == "pass" and not primary_ok:
            # Aggregate must not conceal construct-specific historical failure.
            if any(
                cat_medians.get(cat) is not None and cat_medians[cat] < threshold
                for cat in primary_constructs()
            ):
                decision = "fail"
            else:
                decision = "inconclusive"
        elif decision != "fail" and not primary_ok:
            if any(
                cat_medians.get(cat) is not None and cat_medians[cat] < threshold
                for cat in primary_constructs()
            ):
                decision = "fail"
            else:
                decision = "inconclusive"
    elif decision == "pass" and n_cat_pass < 3:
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
        "n_categories_meeting_median_threshold": n_cat_pass,
        "primary_construct_medians": {
            cat: cat_medians.get(cat) for cat in primary_constructs()
        },
        "decision": decision,
        "historical_discrepancy_by_original_session_and_category": (
            historical_strata if is_historical else None
        ),
        "aggregation": AGGREGATION_RULES["activation_and_projection"],
    }


def estimate_identical_sample_direction(
    features: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    return unit_difference_of_means(features, labels)


def estimate_directions_all_contrasts_iterations(
    tensor: np.ndarray,
    categories: list[str],
    *,
    contrasts: tuple[str, ...] = PRESCRIBED_CONTRASTS,
) -> dict[str, dict[int, np.ndarray]]:
    """Estimate identical-sample directions for each contrast × iteration.

    Uses contrast-specific sample masks. ``tensor`` shape (n, n_iter, d).
    """
    if tensor.shape[1] != N_ITERATIONS:
        raise ValueError(f"expected {N_ITERATIONS} iterations, got {tensor.shape[1]}")
    out: dict[str, dict[int, np.ndarray]] = {}
    for contrast in contrasts:
        mask, labels = contrast_mask_and_labels(categories, contrast)
        by_iter: dict[int, np.ndarray] = {}
        for iteration in range(N_ITERATIONS):
            feats = tensor[mask, iteration, :]
            by_iter[iteration] = estimate_identical_sample_direction(feats, labels)
        out[contrast] = by_iter
    return out


def compare_identical_sample_directions(
    directions: dict[str, dict[str, dict[int, np.ndarray]]],
    *,
    frozen_full_discovery: dict[str, dict[int, np.ndarray]] | None,
    seed: int,
) -> dict[str, Any]:
    """Compare directions fit on identical pilot samples/contrasts/iterations.

    ``directions[session][contrast][iteration]`` are unit vectors.
    """
    for session_name, by_contrast in directions.items():
        missing = [c for c in PRESCRIBED_CONTRASTS if c not in by_contrast]
        if missing:
            raise KeyError(
                f"session {session_name} missing prescribed contrasts: {missing}"
            )
    sessions = sorted(directions)
    pairwise: dict[str, Any] = {}
    for a, b in (
        ("historical", "session_a"),
        ("historical", "session_b"),
        ("session_a", "session_b"),
    ):
        if a not in directions or b not in directions:
            continue
        cos_by_contrast: dict[str, Any] = {}
        contrast_medians: list[float] = []
        for contrast in PRESCRIBED_CONTRASTS:
            if contrast not in directions[a] or contrast not in directions[b]:
                raise KeyError(f"missing contrast {contrast} for direction compare")
            per_iter = {}
            values = []
            for iteration in range(N_ITERATIONS):
                if (
                    iteration not in directions[a][contrast]
                    or iteration not in directions[b][contrast]
                ):
                    raise KeyError(
                        f"missing iteration {iteration} for contrast {contrast}"
                    )
                c = paired_cosine(
                    directions[a][contrast][iteration],
                    directions[b][contrast][iteration],
                )
                per_iter[str(iteration)] = c
                values.append(c)
            med = float(np.median(values))
            cos_by_contrast[contrast] = {
                "per_iteration": per_iter,
                "median_across_iterations": med,
            }
            contrast_medians.append(med)
        overall = float(np.median(contrast_medians)) if contrast_medians else None
        threshold = float(ACCEPTANCE_CRITERIA["direction_cosine_identical_sample_min"])
        every_ok = bool(contrast_medians) and all(
            m >= threshold for m in contrast_medians
        )
        if overall is None:
            decision: Decision = "inconclusive"
        elif overall >= threshold and every_ok:
            decision = "pass"
        elif overall < threshold or any(m < threshold for m in contrast_medians):
            decision = "fail"
        else:
            decision = "inconclusive"
        pairwise[f"{a}_versus_{b}"] = {
            "by_contrast": cos_by_contrast,
            "median_across_contrasts": overall,
            "every_contrast_median_meets_threshold": every_ok,
            "decision": decision,
        }
    frozen_report = None
    if frozen_full_discovery is not None:
        frozen_report = {}
        for session in sessions:
            frozen_report[session] = {}
            for contrast in PRESCRIBED_CONTRASTS:
                if contrast not in directions[session]:
                    continue
                frozen_report[session][contrast] = {
                    str(iteration): paired_cosine(
                        directions[session][contrast][iteration],
                        frozen_full_discovery[contrast][iteration],
                    )
                    for iteration in range(N_ITERATIONS)
                    if iteration in frozen_full_discovery.get(contrast, {})
                }
    # Aggregate decision across session pairs that exist.
    pair_decisions = {
        name: payload["decision"] for name, payload in pairwise.items()
    }
    return {
        "estimate_on": "identical_pilot_records_and_contrast_definitions",
        "sample_masks": "contrast_specific",
        "n_iterations": N_ITERATIONS,
        "contrasts": list(PRESCRIBED_CONTRASTS),
        "pairwise_identical_sample": pairwise,
        "cosine_to_full_discovery_frozen_t011_r1": frozen_report,
        "decision": (
            unify_decisions(pair_decisions) if pair_decisions else "inconclusive"
        ),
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
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """Gate the frozen paired-projection Spearman (IER-01-R1-N1).

    ``left``/``right`` are projection scalars with shape ``(n_masked, n_iter)``.
    Observed statistic: median across iterations of the global tie-aware
    Spearman over all matched contrast records. Uncertainty: topic-clustered
    bootstrap that resamples complete topics and recomputes that statistic
    (2,000 replicates by default). No within-topic Spearman pooling and no
    fabricated fallback replicates. Threshold remains 0.90.
    """
    from routerinterp.representations.t011_r2.metrics import (
        per_iteration_global_spearman_summary,
    )

    n, n_iter = left.shape
    if n_iter != N_ITERATIONS:
        raise ValueError(f"expected {N_ITERATIONS} iterations, got {n_iter}")
    if len(topics) != n:
        raise ValueError("topics length must match n_masked records")
    per_iter: dict[str, Any] = {}
    for iteration in range(n_iter):
        rho = spearman_rho(left[:, iteration], right[:, iteration])
        per_iter[str(iteration)] = {"spearman": rho}
    iter_summary = per_iteration_global_spearman_summary(left, right)
    observed = iter_summary["observed_median"]
    boot = topic_clustered_bootstrap_projection_spearman(
        left,
        right,
        topics,
        seed=seed,
        n_bootstrap=n_bootstrap,
    )
    # Defensive: observed must match the frozen median-of-iterations definition.
    if boot.get("observed_median") is None and observed is not None:
        boot = dict(boot)
        boot["observed_median"] = observed
    n_defined = int(
        boot.get("n_defined_iterations") or iter_summary["n_defined_iterations"]
    )
    n_valid = int(
        boot.get("n_valid_bootstrap_replicates")
        if boot.get("n_valid_bootstrap_replicates") is not None
        else boot.get("n_bootstrap") or 0
    )
    # R2-F4: production requires 8 defined iterations and 2,000 valid replicates.
    # Test-only smaller n_bootstrap still requires every requested replicate.
    min_valid_required = (
        int(N_BOOTSTRAP) if int(n_bootstrap) >= int(N_BOOTSTRAP) else int(n_bootstrap)
    )
    insufficient_precision = (
        n_defined < int(N_ITERATIONS) or n_valid < min_valid_required
    )
    if insufficient_precision:
        decision: Decision = "inconclusive"
    else:
        decision = decide_threshold_with_precision(
            observed=boot.get("observed_median"),
            ci95_low=boot.get("ci95_low"),
            ci95_high=boot.get("ci95_high"),
            minimum=float(
                ACCEPTANCE_CRITERIA["projection_spearman_identical_sample_min"]
            ),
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
        "n_defined_iterations": n_defined,
        "n_valid_bootstrap_replicates": n_valid,
        "min_defined_iterations_required": int(N_ITERATIONS),
        "min_valid_bootstrap_replicates_required": min_valid_required,
        "insufficient_precision": insufficient_precision,
        "spearman": "tie_aware_average_ranks",
        "estimand": (
            "median_across_iterations_of_global_tie_aware_spearman;"
            "topic_clustered_bootstrap_recomputes_statistic"
        ),
        "fallback_used": False,
        "threshold": float(
            ACCEPTANCE_CRITERIA["projection_spearman_identical_sample_min"]
        ),
    }


def _project_masked(
    tensor: np.ndarray,
    direction_by_iter: dict[int, np.ndarray],
    mask: np.ndarray,
) -> np.ndarray:
    idx = np.flatnonzero(mask)
    out = np.zeros((idx.size, N_ITERATIONS), dtype=float)
    for iteration in range(N_ITERATIONS):
        out[:, iteration] = tensor[idx, iteration, :] @ direction_by_iter[iteration]
    return out


def compare_projections_all_contrasts(
    tensors: dict[str, np.ndarray],
    directions: dict[str, dict[str, dict[int, np.ndarray]]],
    *,
    categories: list[str],
    topics: list[str],
    seed: int,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """Projection Spearman for all prescribed contrasts and pairwise sessions."""
    reports: dict[str, Any] = {}
    decisions: dict[str, Decision] = {}
    for contrast in PRESCRIBED_CONTRASTS:
        mask, _labels = contrast_mask_and_labels(categories, contrast)
        masked_topics = [topics[i] for i in np.flatnonzero(mask)]
        contrast_report: dict[str, Any] = {"mask_n": int(mask.sum()), "pairs": {}}
        for pair_name, left_name, right_name, offset in (
            ("historical_versus_session_a", "historical", "session_a", 3),
            ("historical_versus_session_b", "historical", "session_b", 4),
            ("session_a_versus_session_b", "session_a", "session_b", 5),
        ):
            # Project onto historical identical-sample directions for the contrast.
            dir_ref = directions["historical"][contrast]
            left = _project_masked(tensors[left_name], dir_ref, mask)
            right = _project_masked(tensors[right_name], dir_ref, mask)
            contrast_salt = (
                int.from_bytes(contrast.encode("utf-8")[:8], "little") % 1000
            )
            payload = compare_projection_pairs(
                left,
                right,
                topics=masked_topics,
                pair_name=pair_name,
                seed=seed + offset + contrast_salt,
                n_bootstrap=n_bootstrap,
            )
            contrast_report["pairs"][pair_name] = payload
            decisions[f"{contrast}:{pair_name}"] = payload["decision"]
        # Within-contrast median across pairs for aggregation rule.
        pair_medians = []
        for pair_payload in contrast_report["pairs"].values():
            med = pair_payload["bootstrap"].get("observed_median")
            if med is not None:
                pair_medians.append(float(med))
        contrast_report["median_across_pairs"] = (
            float(np.median(pair_medians)) if pair_medians else None
        )
        reports[contrast] = contrast_report
    contrast_medians = [
        reports[c]["median_across_pairs"]
        for c in PRESCRIBED_CONTRASTS
        if reports[c]["median_across_pairs"] is not None
    ]
    threshold = float(ACCEPTANCE_CRITERIA["projection_spearman_identical_sample_min"])
    every_ok = bool(contrast_medians) and all(m >= threshold for m in contrast_medians)
    overall = float(np.median(contrast_medians)) if contrast_medians else None
    if overall is None:
        agg_decision: Decision = "inconclusive"
    elif overall >= threshold and every_ok:
        # Still respect per-pair precision gates via unify.
        agg_decision = unify_decisions(decisions)
        if agg_decision == "pass" and not every_ok:
            agg_decision = "fail"
    elif any(m < threshold for m in contrast_medians):
        agg_decision = "fail"
    else:
        agg_decision = unify_decisions(decisions)
    return {
        "by_contrast": reports,
        "median_across_contrasts": overall,
        "every_contrast_median_meets_threshold": every_ok,
        "decision": agg_decision,
        "aggregation": AGGREGATION_RULES["projection_identical_sample"],
        "spearman": "tie_aware_average_ranks",
    }


def frozen_t011_r1_projection_diagnostics(
    tensors: dict[str, np.ndarray],
    frozen: dict[str, dict[int, np.ndarray]],
    *,
    categories: list[str],
    topics: list[str],
    seed: int,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """Restore frozen T011-R1 direction projection diagnostics (reporting-only)."""
    out: dict[str, Any] = {"role": "reporting_only", "by_contrast": {}}
    for contrast in PRESCRIBED_CONTRASTS:
        mask, _labels = contrast_mask_and_labels(categories, contrast)
        masked_topics = [topics[i] for i in np.flatnonzero(mask)]
        masked_cats = [categories[i] for i in np.flatnonzero(mask)]
        by_session_proj: dict[str, np.ndarray] = {}
        for session_name, tensor in tensors.items():
            by_session_proj[session_name] = _project_masked(
                tensor, frozen[contrast], mask
            )
        # Range diagnostics on historical projections at end-of-core.
        eoc = N_ITERATIONS - 1
        ranges = frozen_projection_ranges(
            by_session_proj["historical"][:, eoc],
            masked_cats,
        )
        pair_reports = {}
        for pair_name, left_name, right_name, offset in (
            ("historical_versus_session_a", "historical", "session_a", 11),
            ("historical_versus_session_b", "historical", "session_b", 12),
            ("session_a_versus_session_b", "session_a", "session_b", 13),
        ):
            pair_reports[pair_name] = compare_projection_pairs(
                by_session_proj[left_name],
                by_session_proj[right_name],
                topics=masked_topics,
                pair_name=pair_name,
                seed=seed + offset,
                n_bootstrap=n_bootstrap,
            )
        out["by_contrast"][contrast] = {
            "projection_ranges_historical_end_of_core": ranges,
            "pairwise_spearman_onto_frozen": pair_reports,
        }
    return out


def run_reproducibility_analysis(
    *,
    record_ids: list[str],
    topics: list[str],
    categories: list[str],
    original_sessions: list[str],
    activations: dict[str, dict[str, np.ndarray]],
    seed: int = 20261217,
    frozen_full_discovery: dict[str, dict[int, np.ndarray]] | None = None,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """Analyze historical/A/B activations already in memory (local/synthetic).

    ``activations`` maps session -> {record_id: array(n_iter, d)}.
    Directions and projections cover all prescribed contrasts and all iterations
    with contrast-specific sample masks.
    """
    required = ("historical", "session_a", "session_b")
    for name in required:
        if name not in activations:
            raise KeyError(name)
    hist = _stack_by_record(activations["historical"], record_ids)
    a = _stack_by_record(activations["session_a"], record_ids)
    b = _stack_by_record(activations["session_b"], record_ids)
    if hist.shape[1] != N_ITERATIONS:
        raise ValueError(f"expected {N_ITERATIONS} iterations, got {hist.shape[1]}")
    tensors = {"historical": hist, "session_a": a, "session_b": b}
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
            n_bootstrap=n_bootstrap,
        )
    directions = {
        session_name: estimate_directions_all_contrasts_iterations(
            tensor, categories
        )
        for session_name, tensor in tensors.items()
    }
    direction_report = compare_identical_sample_directions(
        directions,
        frozen_full_discovery=frozen_full_discovery,
        seed=seed,
    )
    projection_report = compare_projections_all_contrasts(
        tensors,
        directions,
        categories=categories,
        topics=topics,
        seed=seed,
        n_bootstrap=n_bootstrap,
    )
    frozen_diag = None
    if frozen_full_discovery is not None:
        frozen_diag = frozen_t011_r1_projection_diagnostics(
            tensors,
            frozen_full_discovery,
            categories=categories,
            topics=topics,
            seed=seed,
            n_bootstrap=n_bootstrap,
        )
    # Session probe on end-of-core features (paired A/B).
    eoc = N_ITERATIONS - 1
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
        n_bootstrap=n_bootstrap,
    )
    component_decisions: dict[str, Decision] = {
        "activation": unify_decisions(
            {k: v["decision"] for k, v in activation_reports.items()}
        ),
        "direction_identical_sample": direction_report["decision"],
        "projection_identical_sample": projection_report["decision"],
        "session_probe": session_probe["gate"]["decision"],
    }
    return {
        "activation_comparisons": activation_reports,
        "direction_comparisons": direction_report,
        "projection_comparisons": projection_report,
        "frozen_t011_r1_projection_diagnostics": frozen_diag,
        "session_probe": session_probe,
        "pairwise_required": list(PAIRWISE_COMPARES),
        "prescribed_contrasts": list(PRESCRIBED_CONTRASTS),
        "n_iterations": N_ITERATIONS,
        "n_bootstrap": int(n_bootstrap),
        "component_decisions": component_decisions,
        "unified_decision": unify_decisions(component_decisions),
        "aggregation_rules": AGGREGATION_RULES,
    }


# Backward-compatible alias used by earlier protocol packaging.
def run_synthetic_reproducibility_analysis(
    *,
    record_ids: list[str],
    topics: list[str],
    categories: list[str],
    original_sessions: list[str],
    activations: dict[str, dict[str, np.ndarray]],
    labels_by_contrast: dict[str, np.ndarray] | None = None,
    seed: int = 20261217,
    frozen_full_discovery: dict[str, dict[int, np.ndarray]] | None = None,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    del labels_by_contrast  # masks derived from categories for all contrasts
    return run_reproducibility_analysis(
        record_ids=record_ids,
        topics=topics,
        categories=categories,
        original_sessions=original_sessions,
        activations=activations,
        seed=seed,
        frozen_full_discovery=frozen_full_discovery,
        n_bootstrap=n_bootstrap,
    )
