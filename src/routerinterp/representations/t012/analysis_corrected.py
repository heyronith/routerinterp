"""T012-C corrected observational analysis (all contrasts × layers; genuine p)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.datasets.paths import repo_root
from routerinterp.representations.t011_r1.linear import projections
from routerinterp.representations.t011_r2.contrasts import contrast_definition
from routerinterp.representations.t011_r2.frozen_directions import (
    load_frozen_full_directions,
)
from routerinterp.representations.t012.analysis import (
    _record_projection,
    compute_site_baselines,
    load_activation_matrix,
    load_routing_records,
)
from routerinterp.representations.t012.confounds import (
    ensemble_association_summary,
    previous_routing_covariate,
    recurrence_depth_sign_consistency,
    residualize_vector,
    semantic_non_affect_directions,
    tfidf_pc_covariates,
)
from routerinterp.representations.t012.estimands import (
    build_control_directions,
    per_record_tvd_magnitude,
)
from routerinterp.representations.t012.inference import (
    holm_bonferroni_on_pvalues,
    topic_clustered_tie_aware_inference,
)
from routerinterp.representations.t012.magnitude_discriminant import (
    mean_expert_mass,
    summarize_contrast_routing,
)
from routerinterp.representations.t012.spec import (
    ACCEPTANCE,
    LOOP_TIMES,
    MODEL_DIM,
    VALID_T_RANGE,
)
from routerinterp.representations.t012.spec_c import (
    ALPHA,
    CLAIM_BOUNDARIES,
    CONTRASTS,
    CONTROL_DIRECTION_SEED,
    N_BOOTSTRAP,
    N_EXPERTS_HUGINN,
    N_PRIMARY_TESTS,
    N_RANDOM_ENSEMBLE,
    PRIMARY_FAMILY,
    ROUTING_WINDOW_LAYERS,
    SAMPLE_SEED,
    STATISTICAL_AMENDMENT,
    TASK_ID,
)


def _stable_key_salt(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 10_000


def _pair_arrays_for_contrast(
    *,
    records: list[dict[str, Any]],
    activations: dict[str, np.ndarray],
    directions: dict[int, np.ndarray],
    topics: dict[str, str],
    baselines: dict[str, np.ndarray],
    layer: int,
    n_experts: int,
) -> dict[str, np.ndarray | list[str]]:
    xs: list[float] = []
    ys: list[float] = []
    y_prev: list[float] = []
    same_xs: list[float] = []
    same_ys: list[float] = []
    rev_xs: list[float] = []
    rev_ys: list[float] = []
    topic_list: list[str] = []
    t_index: list[int] = []
    for rec in records:
        rid = str(rec["record_id"])
        acts = activations[rid]
        topic = topics.get(rid) or str(rec.get("topic") or "unknown")
        for t in VALID_T_RANGE:
            x = _record_projection(acts, directions[t], iteration=t)
            site = rec["routing"]["sites"][f"iter{t + 1}_layer{layer}"]
            y = per_record_tvd_magnitude(
                site["expert_indices"],
                site["routing_weights"],
                baselines[f"iter{t + 1}_layer{layer}"],
                n_experts=n_experts,
            )
            prev_site = rec["routing"]["sites"][f"iter{t}_layer{layer}"]
            yp = per_record_tvd_magnitude(
                prev_site["expert_indices"],
                prev_site["routing_weights"],
                baselines[f"iter{t}_layer{layer}"],
                n_experts=n_experts,
            )
            xs.append(x)
            ys.append(y)
            y_prev.append(yp)
            topic_list.append(topic)
            t_index.append(t)
            same_xs.append(x)
            same_ys.append(yp)
            x_fut = _record_projection(acts, directions[t + 1], iteration=t + 1)
            rev_xs.append(x_fut)
            rev_ys.append(yp)
    return {
        "x": np.asarray(xs, dtype=np.float64),
        "y": np.asarray(ys, dtype=np.float64),
        "y_prev": np.asarray(y_prev, dtype=np.float64),
        "same_x": np.asarray(same_xs, dtype=np.float64),
        "same_y": np.asarray(same_ys, dtype=np.float64),
        "rev_x": np.asarray(rev_xs, dtype=np.float64),
        "rev_y": np.asarray(rev_ys, dtype=np.float64),
        "topics": topic_list,
        "t_index": np.asarray(t_index, dtype=np.int64),
    }


def _direction_projections_series(
    *,
    records: list[dict[str, Any]],
    activations: dict[str, np.ndarray],
    direction: np.ndarray,
) -> np.ndarray:
    xs: list[float] = []
    for rec in records:
        acts = activations[str(rec["record_id"])]
        for t in VALID_T_RANGE:
            xs.append(float(projections(acts[t].reshape(1, -1), direction)[0]))
    return np.asarray(xs, dtype=np.float64)


def analyze_corrected_observational(
    *,
    records: list[dict[str, Any]],
    activations: dict[str, np.ndarray],
    directions: dict[str, dict[int, np.ndarray]],
    topics: dict[str, str],
    categories: dict[str, str],
    texts: dict[str, str] | None = None,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SAMPLE_SEED,
    allow_test_bootstrap: bool = False,
    n_ensemble: int | None = None,
) -> dict[str, Any]:
    """Full T012-C corrected analysis (CPU-intensive when n_bootstrap=2000)."""
    if n_bootstrap != N_BOOTSTRAP and not allow_test_bootstrap:
        raise ValueError(
            f"corrected production analysis requires n_bootstrap={N_BOOTSTRAP}"
        )
    n_ens = int(
        N_RANDOM_ENSEMBLE if n_ensemble is None else max(1, int(n_ensemble))
    )
    if n_ensemble is not None and not allow_test_bootstrap:
        if n_ens != N_RANDOM_ENSEMBLE:
            raise ValueError(
                f"corrected production analysis requires n_ensemble={N_RANDOM_ENSEMBLE}"
            )
    n_experts = int(records[0].get("n_experts") or N_EXPERTS_HUGINN)
    baselines = compute_site_baselines(records, n_experts=n_experts)
    record_ids = [str(r["record_id"]) for r in records]

    act_stack = np.stack(
        [
            activations[rid].reshape(LOOP_TIMES, -1).mean(axis=0)
            if activations[rid].ndim == 2
            else activations[rid].reshape(LOOP_TIMES, MODEL_DIM).mean(axis=0)
            for rid in record_ids
        ],
        axis=0,
    )
    control_dirs = build_control_directions(
        act_stack, n_random=n_ens, seed=CONTROL_DIRECTION_SEED
    )
    semantic = semantic_non_affect_directions(
        act_stack, n_directions=n_ens, seed=CONTROL_DIRECTION_SEED
    )

    # Lexical TF-IDF PCs (pair-level expanded later per contrast)
    text_list = []
    if texts:
        text_list = [texts.get(rid, "") for rid in record_ids]
    else:
        text_list = ["" for _ in record_ids]
    has_texts = any(bool(t) for t in text_list)
    tfidf_info: dict[str, Any] | None = None
    if has_texts:
        tfidf_info = tfidf_pc_covariates(text_list)

    cosine_max = float(
        ACCEPTANCE["observational_association"][
            "discriminant_pattern_distinctness_cosine_max"
        ]
    )

    primary_results: dict[str, Any] = {}
    primary_pvalues: list[float] = []
    primary_keys: list[str] = []
    discriminant_reports: dict[str, Any] = {}

    for contrast in CONTRASTS:
        if contrast not in directions:
            continue
        cdef = contrast_definition(contrast)
        positive = str(cdef["positive"])
        negatives = set(cdef.get("negatives") or ())
        contrast_layer_obs: dict[str, float | None] = {}

        for layer in ROUTING_WINDOW_LAYERS:
            key = f"{contrast}/layer{layer}"
            pairs = _pair_arrays_for_contrast(
                records=records,
                activations=activations,
                directions=directions[contrast],
                topics=topics,
                baselines=baselines,
                layer=int(layer),
                n_experts=n_experts,
            )
            key_salt = _stable_key_salt(key)
            primary = topic_clustered_tie_aware_inference(
                pairs["x"],  # type: ignore[arg-type]
                pairs["y"],  # type: ignore[arg-type]
                list(pairs["topics"]),  # type: ignore[arg-type]
                n_bootstrap=n_bootstrap,
                seed=seed + key_salt,
            )
            # Confounding adjustments
            confounded: dict[str, Any] = {}
            # previous routing
            x_prev = residualize_vector(
                pairs["x"], previous_routing_covariate(pairs["y_prev"])  # type: ignore[arg-type]
            )
            confounded["previous_routing"] = topic_clustered_tie_aware_inference(
                x_prev,
                pairs["y"],  # type: ignore[arg-type]
                list(pairs["topics"]),  # type: ignore[arg-type]
                n_bootstrap=n_bootstrap,
                seed=seed + 11_000 + key_salt,
            )
            # lexical TF-IDF: expand record-level PCs to pair rows
            if tfidf_info is not None:
                # map each pair row to its record index via sequential construction
                # pairs are records × VALID_T_RANGE in same order
                n_t = len(VALID_T_RANGE)
                pcs = tfidf_info["pcs"]
                pcs_pairs = np.repeat(pcs, n_t, axis=0)
                if pcs_pairs.shape[0] != len(pairs["x"]):
                    # fallback: skip if misaligned
                    confounded["lexical_tfidf"] = {
                        "ok": False,
                        "reason": "pair_alignment_mismatch",
                    }
                else:
                    x_lex = residualize_vector(pairs["x"], pcs_pairs)  # type: ignore[arg-type]
                    confounded["lexical_tfidf"] = topic_clustered_tie_aware_inference(
                        x_lex,
                        pairs["y"],  # type: ignore[arg-type]
                        list(pairs["topics"]),  # type: ignore[arg-type]
                        n_bootstrap=n_bootstrap,
                        seed=seed + 12_000 + key_salt,
                    )
            else:
                confounded["lexical_tfidf"] = {
                    "ok": False,
                    "reason": "texts_unavailable",
                }

            # recurrence depth: per-t associations
            per_t: dict[int, float] = {}
            t_index = pairs["t_index"]
            for t in VALID_T_RANGE:
                mask = t_index == t
                if int(np.sum(mask)) < 3:
                    continue
                topics_t = [
                    list(pairs["topics"])[i]  # type: ignore[index]
                    for i, m in enumerate(mask)
                    if m
                ]
                inf_t = topic_clustered_tie_aware_inference(
                    pairs["x"][mask],  # type: ignore[index]
                    pairs["y"][mask],  # type: ignore[index]
                    topics_t,
                    n_bootstrap=max(64, n_bootstrap // 4)
                    if allow_test_bootstrap
                    else n_bootstrap,
                    seed=seed + 13_000 + int(t) + int(layer),
                )
                per_t[int(t)] = inf_t["observed"]  # type: ignore[assignment]
            confounded["recurrence_depth"] = recurrence_depth_sign_consistency(per_t)

            # Temporal diagnostics (not negative controls)
            temporal = {
                "same_iteration_t_to_t": topic_clustered_tie_aware_inference(
                    pairs["same_x"],  # type: ignore[arg-type]
                    pairs["same_y"],  # type: ignore[arg-type]
                    list(pairs["topics"]),  # type: ignore[arg-type]
                    n_bootstrap=n_bootstrap,
                    seed=seed + 20_000 + key_salt,
                ),
                "future_to_past_t_plus_1_to_t": topic_clustered_tie_aware_inference(
                    pairs["rev_x"],  # type: ignore[arg-type]
                    pairs["rev_y"],  # type: ignore[arg-type]
                    list(pairs["topics"]),  # type: ignore[arg-type]
                    n_bootstrap=n_bootstrap,
                    seed=seed + 21_000 + key_salt,
                ),
                "expected_near_null": False,
            }

            # Negative controls: shuffle + full random ensembles
            rng = np.random.Generator(np.random.PCG64(seed + 30_000 + key_salt))
            shuffled = np.asarray(pairs["x"], dtype=np.float64).copy()
            topics_arr = np.asarray(list(pairs["topics"]))
            for topic in set(topics_arr.tolist()):
                mask = topics_arr == topic
                block = shuffled[mask]
                rng.shuffle(block)
                shuffled[mask] = block
            shuffle_nc = topic_clustered_tie_aware_inference(
                shuffled,
                pairs["y"],  # type: ignore[arg-type]
                list(pairs["topics"]),  # type: ignore[arg-type]
                n_bootstrap=n_bootstrap,
                seed=seed + 31_000 + key_salt,
            )

            cov_assocs = []
            for i, d in enumerate(control_dirs["covariance_matched_random"]):
                xs_d = _direction_projections_series(
                    records=records,
                    activations=activations,
                    direction=np.asarray(d, dtype=np.float64),
                )
                cov_assocs.append(
                    topic_clustered_tie_aware_inference(
                        xs_d,
                        pairs["y"],  # type: ignore[arg-type]
                        list(pairs["topics"]),  # type: ignore[arg-type]
                        n_bootstrap=n_bootstrap,
                        seed=seed + 40_000 + i + key_salt,
                    )
                )
            iso_assocs = []
            for i, d in enumerate(control_dirs["isotropic_random"]):
                xs_d = _direction_projections_series(
                    records=records,
                    activations=activations,
                    direction=np.asarray(d, dtype=np.float64),
                )
                iso_assocs.append(
                    topic_clustered_tie_aware_inference(
                        xs_d,
                        pairs["y"],  # type: ignore[arg-type]
                        list(pairs["topics"]),  # type: ignore[arg-type]
                        n_bootstrap=n_bootstrap,
                        seed=seed + 50_000 + i + key_salt,
                    )
                )
            sem_assocs = []
            for i, d in enumerate(semantic["directions"]):
                xs_d = _direction_projections_series(
                    records=records,
                    activations=activations,
                    direction=np.asarray(d, dtype=np.float64),
                )
                sem_assocs.append(
                    topic_clustered_tie_aware_inference(
                        xs_d,
                        pairs["y"],  # type: ignore[arg-type]
                        list(pairs["topics"]),  # type: ignore[arg-type]
                        n_bootstrap=n_bootstrap,
                        seed=seed + 60_000 + i + key_salt,
                    )
                )

            primary_results[key] = {
                "contrast": contrast,
                "layer": int(layer),
                "primary_t_to_t_plus_1": primary,
                "confounding_adjustments": confounded,
                "temporal_diagnostics": temporal,
                "negative_controls": {
                    "shuffle_projection_within_topic": shuffle_nc,
                    "covariance_matched_random_ensemble": ensemble_association_summary(
                        cov_assocs
                    ),
                    "isotropic_random_ensemble": ensemble_association_summary(
                        iso_assocs
                    ),
                    "semantic_non_affect_ensemble": ensemble_association_summary(
                        sem_assocs
                    ),
                },
            }
            primary_pvalues.append(float(primary["bootstrap_p"]))
            primary_keys.append(key)
            contrast_layer_obs[str(layer)] = primary["observed"]

        # Discriminant pattern per contrast × layer (report failures)
        for layer in ROUTING_WINDOW_LAYERS:
            arm_a: list[np.ndarray] = []
            arm_b: list[np.ndarray] = []
            for rec in records:
                rid = str(rec["record_id"])
                cat = categories.get(rid) or str(rec.get("research_category") or "")
                site = rec["routing"]["sites"][f"iter1_layer{layer}"]
                mass = mean_expert_mass(
                    site["expert_indices"],
                    site["routing_weights"],
                    n_experts=n_experts,
                )
                if cat == positive:
                    arm_a.append(mass)
                elif cat in negatives or (not negatives and cat and cat != positive):
                    arm_b.append(mass)
            if arm_a and arm_b:
                summary = summarize_contrast_routing(arm_a, arm_b)
                cosine = float(summary["discriminant_pattern_cosine"])
                dkey = f"{contrast}/layer{layer}"
                discriminant_reports[dkey] = {
                    **summary,
                    "cosine_max_threshold": cosine_max,
                    "distinctness_pass": bool(cosine < cosine_max),
                    "failure_reported": bool(cosine >= cosine_max),
                }

        # Median across layers for this contrast
        obs_vals = [
            contrast_layer_obs[str(L)]
            for L in ROUTING_WINDOW_LAYERS
            if contrast_layer_obs.get(str(L)) is not None
        ]
        primary_results[f"{contrast}/median_across_layers"] = {
            "observed_median": float(np.median(obs_vals)) if obs_vals else None,
            "per_layer_observed": contrast_layer_obs,
        }

    if not allow_test_bootstrap and len(primary_pvalues) != N_PRIMARY_TESTS:
        raise ValueError(
            f"expected {N_PRIMARY_TESTS} primary tests, got {len(primary_pvalues)}"
        )
    multiplicity = holm_bonferroni_on_pvalues(
        primary_pvalues,
        alpha=ALPHA,
        family_size=N_PRIMARY_TESTS,
    )
    multiplicity["family_keys"] = primary_keys
    multiplicity["family_definition"] = list(
        {"contrast": c, "layer": L} for c, L in PRIMARY_FAMILY
    )

    n_disc_fail = sum(
        1 for v in discriminant_reports.values() if v.get("failure_reported")
    )
    n_disc = len(discriminant_reports)

    return {
        "ok": True,
        "task": TASK_ID,
        "statistical_amendment": STATISTICAL_AMENDMENT,
        "n_records": len(records),
        "n_bootstrap": n_bootstrap,
        "n_experts": n_experts,
        "n_primary_tests": len(primary_pvalues),
        "primary_results": primary_results,
        "multiplicity": multiplicity,
        "discriminant_pattern": {
            "threshold_cosine_max": cosine_max,
            "n_evaluated": n_disc,
            "n_failures": n_disc_fail,
            "all_failed": bool(n_disc > 0 and n_disc_fail == n_disc),
            "failures_not_suppressed": True,
            "per_contrast_layer": discriminant_reports,
        },
        "control_ensembles": {
            "n_covariance_matched": n_ens,
            "n_isotropic": n_ens,
            "n_semantic_non_affect": n_ens,
            "n_ensemble_protocol": N_RANDOM_ENSEMBLE,
            "seed": CONTROL_DIRECTION_SEED,
        },
        "lexical_tfidf": {
            "applied": has_texts,
            "n_pcs": None if tfidf_info is None else tfidf_info["n_pcs"],
        },
        "technical_router_visibility": {
            "ok": all(
                len(r.get("routing", {}).get("sites", {})) == 24 for r in records
            ),
            "reused_existing_routing_traces": True,
            "gpu_reextraction": False,
        },
        "positive_scientific_association": {
            "holm_rejected_any": bool(multiplicity["n_rejected_holm"] > 0),
            "n_rejected_holm": multiplicity["n_rejected_holm"],
            "null_association_is_valid": True,
            "pseudo_p_used": False,
            "interpretation": (
                "Positive association only if Holm rejects ≥1 of the "
                f"{N_PRIMARY_TESTS} (contrast × layer) bootstrap-p tests. "
                "Discriminant-pattern failures are reported separately and "
                "do not imply magnitude association."
            ),
        },
        "claim_boundaries": CLAIM_BOUNDARIES,
        "pseudo_p_retired": True,
    }


def smoke_corrected_analysis(
    *,
    records: list[dict[str, Any]],
    activations: dict[str, np.ndarray],
    directions: dict[str, dict[int, np.ndarray]],
    topics: dict[str, str],
    categories: dict[str, str],
    texts: dict[str, str] | None = None,
    n_bootstrap: int = 32,
    n_ensemble: int = 2,
) -> dict[str, Any]:
    """Reduced-bootstrap verification of the corrected analysis path ($0)."""
    return analyze_corrected_observational(
        records=records,
        activations=activations,
        directions=directions,
        topics=topics,
        categories=categories,
        texts=texts,
        n_bootstrap=n_bootstrap,
        n_ensemble=n_ensemble,
        allow_test_bootstrap=True,
    )


def analyze_corrected_from_directories(
    *,
    routing_dir: Path,
    activations_dir: Path,
    root: Path | None = None,
    texts: dict[str, str] | None = None,
    n_bootstrap: int = N_BOOTSTRAP,
    allow_test_bootstrap: bool = False,
    n_ensemble: int | None = None,
) -> dict[str, Any]:
    """Load routing/activations/directions and run corrected analysis."""
    root_p = root or repo_root()
    records = load_routing_records(Path(routing_dir))
    record_ids = [str(r["record_id"]) for r in records]
    activations = load_activation_matrix(Path(activations_dir), record_ids)
    directions = load_frozen_full_directions(root_p)
    topics = {
        str(r["record_id"]): str(r.get("topic") or r.get("topic_or_scenario_family"))
        for r in records
    }
    categories = {
        str(r["record_id"]): str(r.get("research_category") or "")
        for r in records
    }
    return analyze_corrected_observational(
        records=records,
        activations=activations,
        directions=directions,
        topics=topics,
        categories=categories,
        texts=texts,
        n_bootstrap=n_bootstrap,
        n_ensemble=n_ensemble,
        allow_test_bootstrap=allow_test_bootstrap,
    )
