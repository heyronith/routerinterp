"""T012-D exploratory corrected analysis (masked, adjusted, wild-cluster-t)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.datasets.paths import repo_root
from routerinterp.execution.budget import PreflightError
from routerinterp.representations.t011_r2.frozen_directions import (
    load_frozen_full_directions,
)
from routerinterp.representations.t012.analysis import (
    _record_projection,
    compute_site_baselines,
    load_activation_matrix,
    load_routing_records,
)
from routerinterp.representations.t012.confounds import tfidf_pc_covariates
from routerinterp.representations.t012.controls_d import (
    build_per_iteration_random_ensembles,
    semantic_orthogonal_to_affect,
)
from routerinterp.representations.t012.estimands import per_record_tvd_magnitude
from routerinterp.representations.t012.inference_d import (
    descriptive_topic_clustered_ci,
    freedman_lane_trajectory_permutation,
    leave_one_topic_out_focus,
    null_restricted_wild_cluster_bootstrap_t,
    primary_multiplicity,
    stream_seed,
)
from routerinterp.representations.t012.magnitude_discriminant import (
    mean_expert_mass,
    summarize_contrast_routing,
)
from routerinterp.representations.t012.rank_regression import (
    fit_adjusted_rank_regression,
    fit_unadjusted_rank_regression,
)
from routerinterp.representations.t012.sample_d import assert_contrast_sample
from routerinterp.representations.t012.spec import ACCEPTANCE as T012B_ACCEPTANCE
from routerinterp.representations.t012.spec import (
    LOOP_TIMES,
    MODEL_DIM,
)
from routerinterp.representations.t012.spec_d import (
    ACCEPTANCE,
    CLAIM_BOUNDARIES,
    CONTRASTS,
    N_EXPERTS_HUGINN,
    N_NULL_RESAMPLES_MIN,
    N_PRIMARY_TESTS,
    N_RANDOM_ENSEMBLE,
    N_SOURCE_TRANSITIONS,
    PILOT_DISCOVERY_N,
    ROUTING_WINDOW_LAYERS,
    STATISTICAL_AMENDMENT,
    TASK_ID,
    TFIDF_N_PCS,
    VALID_T_RANGE,
)


def _require_texts(texts: dict[str, str], record_ids: list[str]) -> list[str]:
    out: list[str] = []
    missing: list[str] = []
    for rid in record_ids:
        t = texts.get(rid)
        if t is None or not str(t).strip():
            missing.append(rid)
        else:
            out.append(str(t))
    if missing:
        raise PreflightError(
            f"lexical texts required but missing for {len(missing)} records "
            f"(fail-closed); sample={missing[:5]}"
        )
    return out


def _pair_arrays_masked(
    *,
    records: list[dict[str, Any]],
    activations: dict[str, np.ndarray],
    directions: dict[int, np.ndarray],
    topics: list[str],
    baselines: dict[str, np.ndarray],
    layer: int,
    n_experts: int,
) -> dict[str, Any]:
    xs: list[float] = []
    ys: list[float] = []
    y_prev: list[float] = []
    same_xs: list[float] = []
    same_ys: list[float] = []
    rev_xs: list[float] = []
    rev_ys: list[float] = []
    topic_rows: list[str] = []
    record_rows: list[str] = []
    t_rows: list[int] = []
    for rec, topic in zip(records, topics, strict=True):
        rid = str(rec["record_id"])
        acts = activations[rid]
        for t in VALID_T_RANGE:
            x = _record_projection(acts, directions[t], iteration=t)
            site = rec["routing"]["sites"][f"iter{t + 1}_layer{layer}"]
            y = per_record_tvd_magnitude(
                site["expert_indices"],
                site["routing_weights"],
                baselines[f"iter{t + 1}_layer{layer}"],
                n_experts=n_experts,
            )
            prev = rec["routing"]["sites"][f"iter{t}_layer{layer}"]
            yp = per_record_tvd_magnitude(
                prev["expert_indices"],
                prev["routing_weights"],
                baselines[f"iter{t}_layer{layer}"],
                n_experts=n_experts,
            )
            xs.append(x)
            ys.append(y)
            y_prev.append(yp)
            topic_rows.append(topic)
            record_rows.append(rid)
            t_rows.append(t)
            # F10: rename — routing at t co-temporal with state at t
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
        "topics": topic_rows,
        "record_ids": record_rows,
        "t_index": np.asarray(t_rows, dtype=np.int64),
        "n_pairs": len(xs),
        "n_transitions": N_SOURCE_TRANSITIONS,
    }


def analyze_t012_d_observational(
    *,
    records: list[dict[str, Any]],
    activations: dict[str, np.ndarray],
    directions: dict[str, dict[int, np.ndarray]],
    topics: dict[str, str],
    categories: dict[str, str],
    texts: dict[str, str],
    n_null_resamples: int = N_NULL_RESAMPLES_MIN,
    allow_test_resamples: bool = False,
    n_descriptive_bootstrap: int | None = None,
) -> dict[str, Any]:
    """Run full T012-D exploratory analysis (CPU-intensive at production B)."""
    if n_null_resamples < N_NULL_RESAMPLES_MIN and not allow_test_resamples:
        raise PreflightError(
            f"production requires n_null_resamples>={N_NULL_RESAMPLES_MIN}"
        )
    enforce_n = not allow_test_resamples
    from routerinterp.representations.t012.spec_d import N_DESCRIPTIVE_BOOTSTRAP
    n_desc = (
        N_DESCRIPTIVE_BOOTSTRAP
        if n_descriptive_bootstrap is None
        else int(n_descriptive_bootstrap)
    )
    if n_descriptive_bootstrap is not None and not allow_test_resamples:
        if n_desc != N_DESCRIPTIVE_BOOTSTRAP:
            raise PreflightError("production descriptive bootstrap pin mismatch")
    if enforce_n and len(records) != PILOT_DISCOVERY_N:
        raise PreflightError(
            f"expected {PILOT_DISCOVERY_N} pilot records, got {len(records)}"
        )
    n_experts = int(records[0].get("n_experts") or N_EXPERTS_HUGINN)
    baselines = compute_site_baselines(records, n_experts=n_experts)
    record_ids_all = [str(r["record_id"]) for r in records]
    cats_all = [categories[rid] for rid in record_ids_all]
    topics_all = [topics[rid] for rid in record_ids_all]
    text_list = _require_texts(texts, record_ids_all)
    tfidf = tfidf_pc_covariates(text_list, n_pcs=TFIDF_N_PCS)
    if enforce_n and int(tfidf["n_pcs"]) != TFIDF_N_PCS:
        raise PreflightError(
            f"expected {TFIDF_N_PCS} TF-IDF PCs, got {tfidf['n_pcs']}"
        )
    if int(tfidf["n_pcs"]) < 1:
        raise PreflightError("TF-IDF PCs unavailable")
    if allow_test_resamples and tfidf["pcs"].shape[1] > 2:
        # CI smoke uses a reduced PC count; production keeps all 8.
        pcs_cut = tfidf["pcs"][:, :2]
        tfidf = {**tfidf, "pcs": pcs_cut, "n_pcs": int(pcs_cut.shape[1])}

    # Affect subspace from all frozen directions (all contrasts × iters)
    affect_dirs: list[np.ndarray] = []
    for _c, by_t in directions.items():
        for _t, vec in by_t.items():
            affect_dirs.append(np.asarray(vec, dtype=np.float64))
    act_stack = np.stack(
        [
            activations[rid].reshape(LOOP_TIMES, -1).mean(axis=0)
            for rid in record_ids_all
        ],
        axis=0,
    )
    semantic = semantic_orthogonal_to_affect(
        act_stack, affect_dirs, n_directions=N_RANDOM_ENSEMBLE
    )
    acts_by_iter = {
        t: np.stack([activations[rid][t] for rid in record_ids_all], axis=0)
        for t in VALID_T_RANGE
    }
    random_ens = build_per_iteration_random_ensembles(
        acts_by_iter, n_ensemble=N_RANDOM_ENSEMBLE
    )

    cosine_max = float(
        T012B_ACCEPTANCE["observational_association"][
            "discriminant_pattern_distinctness_cosine_max"
        ]
    )
    primary_results: dict[str, Any] = {}
    primary_p: list[float | None] = []
    primary_keys: list[str] = []
    inconclusive_flags: list[bool] = []
    discriminant: dict[str, Any] = {}

    for contrast in CONTRASTS:
        sample = assert_contrast_sample(
            contrast=contrast,
            categories=cats_all,
            topics=topics_all,
            record_ids=record_ids_all,
            enforce_expected_n=enforce_n,
        )
        mask = sample["mask"]
        recs_m = [records[i] for i, m in enumerate(mask) if m]
        topics_m = sample["topics"]
        sample["record_ids"]
        # Map record-level PCs onto masked records then expand to pairs
        pcs_rec = tfidf["pcs"][mask]
        for layer in ROUTING_WINDOW_LAYERS:
            key = f"{contrast}/layer{layer}"
            pairs = _pair_arrays_masked(
                records=recs_m,
                activations=activations,
                directions=directions[contrast],
                topics=topics_m,
                baselines=baselines,
                layer=int(layer),
                n_experts=n_experts,
            )
            # Expand lexical PCs to pair rows (repeat per t)
            pcs_pairs = np.repeat(pcs_rec, N_SOURCE_TRANSITIONS, axis=0)
            if pcs_pairs.shape[0] != pairs["n_pairs"]:
                raise PreflightError("lexical PC pair expansion misaligned")

            adjusted = fit_adjusted_rank_regression(
                y_raw=pairs["y"],
                x_raw=pairs["x"],
                t_index=pairs["t_index"],
                topics=pairs["topics"],
                lexical_pcs=pcs_pairs,
                y_prev=pairs["y_prev"],
                allow_nuisance_column_drop=allow_test_resamples,
            )
            unadjusted = fit_unadjusted_rank_regression(
                y_raw=pairs["y"],
                x_raw=pairs["x"],
                t_index=pairs["t_index"],
                topics=pairs["topics"],
            )
            keep = adjusted["keep_mask"]
            seed_primary = stream_seed(key, "wild_cluster_t")
            primary_inf = null_restricted_wild_cluster_bootstrap_t(
                y=adjusted["y_demeaned"][keep],
                x_focus=adjusted["x_focus_demeaned"][keep],
                x_nuisance=adjusted["x_nuisance_demeaned"][keep],
                clusters=np.asarray(pairs["topics"])[keep],
                n_resamples=n_null_resamples,
                seed=seed_primary,
                allow_test_resamples=allow_test_resamples,
            )
            sens = freedman_lane_trajectory_permutation(
                y=adjusted["y_demeaned"][keep],
                x_focus=adjusted["x_focus_demeaned"][keep],
                x_nuisance=adjusted["x_nuisance_demeaned"][keep],
                clusters=np.asarray(pairs["topics"])[keep],
                record_ids=np.asarray(pairs["record_ids"])[keep],
                t_index=pairs["t_index"][keep],
                n_resamples=n_null_resamples,
                seed=stream_seed(key, "freedman_lane"),
                allow_test_resamples=allow_test_resamples,
            )
            desc = descriptive_topic_clustered_ci(
                values_x=pairs["x"],
                values_y=pairs["y"],
                topics=pairs["topics"],
                n_bootstrap=n_desc,
                seed=stream_seed(key, "descriptive_ci"),
            )
            loto = leave_one_topic_out_focus(
                y=adjusted["y_demeaned"][keep],
                x_focus=adjusted["x_focus_demeaned"][keep],
                x_nuisance=adjusted["x_nuisance_demeaned"][keep],
                clusters=np.asarray(pairs["topics"])[keep],
            )
            # Temporal diagnostics (not causal)
            temporal = {
                "co_temporal_state_t_with_routing_t": descriptive_topic_clustered_ci(
                    values_x=pairs["same_x"],
                    values_y=pairs["same_y"],
                    topics=pairs["topics"],
                    n_bootstrap=n_desc,
                    seed=stream_seed(key, "temporal_same"),
                ),
                "future_projection_t_plus_1_to_routing_t": (
                    descriptive_topic_clustered_ci(
                        values_x=pairs["rev_x"],
                        values_y=pairs["rev_y"],
                        topics=pairs["topics"],
                        n_bootstrap=n_desc,
                        seed=stream_seed(key, "temporal_rev"),
                    )
                ),
                "not_causal_precedence": True,
            }
            # Matched trajectory-permutation negative control on X shuffle
            # of whole-record projection trajectories within topic
            ctrl_seed = stream_seed(key, "traj_perm_control")
            rng = np.random.Generator(np.random.PCG64(ctrl_seed))
            x_perm = pairs["x"].copy()
            rec_arr = np.asarray(pairs["record_ids"])
            top_arr = np.asarray(pairs["topics"])
            t_arr = pairs["t_index"]
            for topic in set(top_arr.tolist()):
                tmask = top_arr == topic
                recs = sorted(set(rec_arr[tmask].tolist()))
                if len(recs) < 2:
                    continue
                perm = rng.permutation(recs)
                mapping = {a: b for a, b in zip(recs, perm, strict=True)}
                x_new = x_perm.copy()
                for t in VALID_T_RANGE:
                    for rec in recs:
                        src = tmask & (rec_arr == rec) & (t_arr == t)
                        dst = tmask & (rec_arr == mapping[rec]) & (t_arr == t)
                        if np.any(src) and np.any(dst):
                            x_new[dst] = pairs["x"][src]
                x_perm = x_new
            # Control uses same adjusted pipeline on permuted X (one draw summary)
            adj_ctrl = fit_adjusted_rank_regression(
                y_raw=pairs["y"],
                x_raw=x_perm,
                t_index=pairs["t_index"],
                topics=pairs["topics"],
                lexical_pcs=pcs_pairs,
                y_prev=pairs["y_prev"],
                allow_nuisance_column_drop=allow_test_resamples,
            )

            primary_results[key] = {
                "contrast": contrast,
                "layer": int(layer),
                "n_records_masked": sample["n_records"],
                "n_topics": sample["n_topics"],
                "n_pairs": pairs["n_pairs"],
                "adjusted": {
                    "focus": adjusted["focus"],
                    "t_stat": adjusted["t_stat"],
                    "se": adjusted["se"],
                    "cluster_se": adjusted["cluster_se"],
                    "inference": primary_inf,
                    "sensitivity_freedman_lane": sens,
                    "leave_one_topic_out": loto,
                },
                "unadjusted": {
                    "focus": unadjusted["focus"],
                    "t_stat": unadjusted["t_stat"],
                    "se": unadjusted["se"],
                    "cluster_se": unadjusted["cluster_se"],
                },
                "descriptive_spearman_ci": desc,
                "temporal_diagnostics": temporal,
                "negative_controls": {
                    "trajectory_permutation_matched": {
                        "focus_after_one_perm": adj_ctrl["focus"],
                        "construction": "whole_record_projection_traj_within_topic",
                    },
                    "random_ensembles_per_iteration": {
                        "n_covariance_matched": N_RANDOM_ENSEMBLE,
                        "n_isotropic": N_RANDOM_ENSEMBLE,
                        "norms": random_ens["norms"],
                    },
                    "semantic_orthogonal_to_affect": {
                        "n": semantic["n_directions"],
                        "max_abs_cos_to_affect": semantic["max_abs_cos_to_affect"],
                        "residual_variance_mean": semantic["residual_variance_mean"],
                    },
                },
                "token_policy": {
                    "primary": "last_token_end_of_core",
                    "sequence_aggregate_distinguished": True,
                },
            }
            primary_p.append(primary_inf.get("bootstrap_p"))
            primary_keys.append(key)
            inconclusive_flags.append(bool(primary_inf.get("inconclusive")))

        # Discriminant failures preserved + exploratory baseline-centered profiles
        from routerinterp.representations.t011_r2.contrasts import contrast_definition

        cdef = contrast_definition(contrast)
        positive = str(cdef["positive"])
        negatives = set(cdef.get("negatives") or ())
        for layer in ROUTING_WINDOW_LAYERS:
            arm_a: list[np.ndarray] = []
            arm_b: list[np.ndarray] = []
            arm_a_c: list[np.ndarray] = []
            arm_b_c: list[np.ndarray] = []
            for rec in recs_m:
                rid = str(rec["record_id"])
                cat = categories[rid]
                # uncentered iter1 (historical discriminant; failures preserved)
                site = rec["routing"]["sites"][f"iter1_layer{layer}"]
                mass = mean_expert_mass(
                    site["expert_indices"],
                    site["routing_weights"],
                    n_experts=n_experts,
                )
                # exploratory: mean over t+1 window, baseline-centered
                masses = []
                for t in VALID_T_RANGE:
                    s = rec["routing"]["sites"][f"iter{t + 1}_layer{layer}"]
                    m = mean_expert_mass(
                        s["expert_indices"], s["routing_weights"], n_experts=n_experts
                    )
                    masses.append(m - baselines[f"iter{t + 1}_layer{layer}"])
                centered = np.mean(np.stack(masses, axis=0), axis=0)
                if cat == positive:
                    arm_a.append(mass)
                    arm_a_c.append(centered)
                elif cat in negatives:
                    arm_b.append(mass)
                    arm_b_c.append(centered)
            dkey = f"{contrast}/layer{layer}"
            if arm_a and arm_b:
                summary = summarize_contrast_routing(arm_a, arm_b)
                cos = float(summary["discriminant_pattern_cosine"])
                summary_c = summarize_contrast_routing(arm_a_c, arm_b_c)
                discriminant[dkey] = {
                    **summary,
                    "cosine_max_threshold": cosine_max,
                    "distinctness_pass": bool(cos < cosine_max),
                    "failure_reported": bool(cos >= cosine_max),
                    "exploratory_baseline_centered_window": summary_c,
                }

    if len(primary_p) != N_PRIMARY_TESTS and not allow_test_resamples:
        raise PreflightError(
            f"expected {N_PRIMARY_TESTS} primary tests, got {len(primary_p)}"
        )
    multiplicity = primary_multiplicity(
        primary_p, inconclusive_flags=inconclusive_flags
    )
    multiplicity["family_keys"] = primary_keys
    n_disc_fail = sum(
        1 for v in discriminant.values() if v.get("failure_reported")
    )
    any_reject = bool(multiplicity["n_rejected_holm"] > 0)
    return {
        "ok": True,
        "task": TASK_ID,
        "exploratory": True,
        "statistical_amendment": STATISTICAL_AMENDMENT["id"],
        "n_records": len(records),
        "n_null_resamples": n_null_resamples,
        "n_primary_tests": len(primary_p),
        "primary_results": primary_results,
        "multiplicity": multiplicity,
        "discriminant_pattern": {
            "n_evaluated": len(discriminant),
            "n_failures": n_disc_fail,
            "all_failed": bool(discriminant) and n_disc_fail == len(discriminant),
            "failures_not_suppressed": True,
            "per_contrast_layer": discriminant,
        },
        "positive_scientific_association": {
            "holm_rejected_any": any_reject,
            "n_rejected_holm": multiplicity["n_rejected_holm"],
            "null_association_is_valid": True,
            "exploratory": True,
            "interpretation": (
                "Exploratory only. Positive association only if Holm rejects "
                f"≥1 of {N_PRIMARY_TESTS} wild-cluster-bootstrap-t tests and "
                "inference is not inconclusive. Null remains valid."
            ),
        },
        "claim_boundaries": CLAIM_BOUNDARIES,
        "acceptance": ACCEPTANCE,
        "technical_router_visibility": {
            "reused_existing_routing_traces": True,
            "gpu_reextraction": False,
            "ok": all(
                len(r.get("routing", {}).get("sites", {})) == 24 for r in records
            ),
        },
        "control_direction_qc": {
            "semantic_max_abs_cos_to_affect": semantic["max_abs_cos_to_affect"],
            "random_ensemble_norms": random_ens["norms"],
        },
        "dim_note": MODEL_DIM,
    }


def smoke_t012_d_analysis(
    *,
    records: list[dict[str, Any]],
    activations: dict[str, np.ndarray],
    directions: dict[str, dict[int, np.ndarray]],
    topics: dict[str, str],
    categories: dict[str, str],
    texts: dict[str, str],
    n_null_resamples: int = 32,
) -> dict[str, Any]:
    return analyze_t012_d_observational(
        records=records,
        activations=activations,
        directions=directions,
        topics=topics,
        categories=categories,
        texts=texts,
        n_null_resamples=n_null_resamples,
        allow_test_resamples=True,
        n_descriptive_bootstrap=64,
    )


def analyze_t012_d_from_directories(
    *,
    routing_dir: Path,
    activations_dir: Path,
    texts: dict[str, str],
    root: Path | None = None,
    n_null_resamples: int = N_NULL_RESAMPLES_MIN,
    allow_test_resamples: bool = False,
    expected_record_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed loader + T012-D analysis."""
    root_p = root or repo_root()
    records = load_routing_records(Path(routing_dir))
    if expected_record_ids is not None:
        got = {str(r["record_id"]) for r in records}
        if got != set(expected_record_ids):
            missing = sorted(set(expected_record_ids) - got)[:5]
            extra = sorted(got - set(expected_record_ids))[:5]
            raise PreflightError(
                f"record ID set mismatch: missing={missing} extra={extra}"
            )
    for rec in records:
        for site in (rec.get("routing") or {}).get("sites", {}).values():
            for key in ("expert_indices", "routing_weights"):
                arr = np.asarray(site[key])
                if not np.isfinite(arr.astype(float)).all():
                    raise PreflightError(
                        f"non-finite {key} in {rec.get('record_id')}"
                    )
    record_ids = [str(r["record_id"]) for r in records]
    activations = load_activation_matrix(Path(activations_dir), record_ids)
    for rid, acts in activations.items():
        if not np.isfinite(acts).all():
            raise PreflightError(f"non-finite activations for {rid}")
    directions = load_frozen_full_directions(root_p)
    # Prefer catalog topics/categories when present on records
    topics = {
        str(r["record_id"]): str(r.get("topic") or r.get("topic_or_scenario_family"))
        for r in records
    }
    categories = {
        str(r["record_id"]): str(r.get("research_category") or "")
        for r in records
    }
    if any(not topics[rid] or topics[rid] == "None" for rid in record_ids):
        raise PreflightError("missing topics on routing records")
    if any(not categories[rid] for rid in record_ids):
        raise PreflightError("missing research_category on routing records")
    return analyze_t012_d_observational(
        records=records,
        activations=activations,
        directions=directions,
        topics=topics,
        categories=categories,
        texts=texts,
        n_null_resamples=n_null_resamples,
        allow_test_resamples=allow_test_resamples,
    )
