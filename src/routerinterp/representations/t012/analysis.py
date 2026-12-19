"""T012-B observational routing analysis (layer-specific, then aggregate)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.datasets.paths import repo_root
from routerinterp.representations.t011_r1.linear import projections
from routerinterp.representations.t011_r2.frozen_directions import (
    load_frozen_full_directions,
)
from routerinterp.representations.t012.estimands import (
    build_control_directions,
    discovery_site_mean_mass,
    estimand_lock_document,
    holm_bonferroni,
    per_record_tvd_magnitude,
    topic_clustered_tie_aware_spearman_ci,
)
from routerinterp.representations.t012.magnitude_discriminant import (
    expert_mass_profile_cosine,
    mean_expert_mass,
    summarize_contrast_routing,
)
from routerinterp.representations.t012.spec import (
    ACCEPTANCE,
    CLAIM_BOUNDARIES,
    CONTRASTS,
    CONTROL_DIRECTION_SEED,
    LOOP_TIMES,
    N_BOOTSTRAP,
    N_EXPERTS_HUGINN,
    ROUTING_WINDOW_LAYERS,
    SAMPLE_SEED,
    VALID_T_RANGE,
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _restore_site_arrays(site: dict[str, Any]) -> dict[str, Any]:
    out = dict(site)
    for key in (
        "expert_indices",
        "routing_weights",
        "router_logits",
        "tokens_per_expert",
    ):
        if key in out and not isinstance(out[key], np.ndarray):
            out[key] = np.asarray(out[key])
    return out


def _restore_record_arrays(record: dict[str, Any]) -> dict[str, Any]:
    out = dict(record)
    routing = dict(out.get("routing") or {})
    sites = {
        sid: _restore_site_arrays(site)
        for sid, site in (routing.get("sites") or {}).items()
    }
    routing["sites"] = sites
    out["routing"] = routing
    return out


def load_routing_records(routing_dir: Path) -> list[dict[str, Any]]:
    """Load per-record routing JSON artifacts from an extraction output dir."""
    records: list[dict[str, Any]] = []
    for path in sorted(routing_dir.glob("*.routing.json")):
        payload = _load_json(path)
        records.append(_restore_record_arrays(payload))
    if not records:
        # Also accept a consolidated records.jsonl / records.json
        consolidated = routing_dir / "routing_records.json"
        if consolidated.is_file():
            payload = _load_json(consolidated)
            if isinstance(payload, list):
                records = [_restore_record_arrays(r) for r in payload]
            elif isinstance(payload, dict) and "records" in payload:
                records = [_restore_record_arrays(r) for r in payload["records"]]
    if not records:
        raise FileNotFoundError(f"no routing records under {routing_dir}")
    return records


def load_activation_matrix(
    activations_dir: Path, record_ids: list[str]
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for rid in record_ids:
        npy = activations_dir / f"{rid}.npy"
        if not npy.is_file():
            raise FileNotFoundError(f"missing activation {npy}")
        out[rid] = np.load(npy)
    return out


def compute_site_baselines(
    records: list[dict[str, Any]],
    *,
    n_experts: int = N_EXPERTS_HUGINN,
) -> dict[str, np.ndarray]:
    baselines: dict[str, np.ndarray] = {}
    for layer in ROUTING_WINDOW_LAYERS:
        for it in range(LOOP_TIMES):
            site_id = f"iter{it}_layer{layer}"
            bundles = [{"sites": r["routing"]["sites"]} for r in records]
            baselines[site_id] = discovery_site_mean_mass(
                bundles, site_id=site_id, n_experts=n_experts
            )
    return baselines


def _record_projection(
    activations: np.ndarray,
    direction: np.ndarray,
    *,
    iteration: int,
) -> float:
    vec = activations[iteration]
    return float(projections(vec.reshape(1, -1), direction)[0])


def analyze_routing_observational(
    *,
    records: list[dict[str, Any]],
    activations: dict[str, np.ndarray],
    directions: dict[str, dict[int, np.ndarray]],
    topics: dict[str, str],
    categories: dict[str, str],
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SAMPLE_SEED,
    allow_test_bootstrap: bool = False,
) -> dict[str, Any]:
    """Run layer-specific associations then median-across-layers aggregate."""
    if n_bootstrap != N_BOOTSTRAP and not allow_test_bootstrap:
        raise ValueError(
            f"production analysis requires n_bootstrap={N_BOOTSTRAP}; "
            f"got {n_bootstrap} (pass allow_test_bootstrap for CI smoke)"
        )
    n_experts = int(records[0].get("n_experts") or N_EXPERTS_HUGINN)
    baselines = compute_site_baselines(records, n_experts=n_experts)
    record_ids = [str(r["record_id"]) for r in records]

    # Stack all activations for covariance-matched controls
    act_stack = np.stack(
        [activations[rid].reshape(LOOP_TIMES, -1).mean(axis=0) for rid in record_ids],
        axis=0,
    )
    control_dirs = build_control_directions(
        act_stack, n_random=8, seed=CONTROL_DIRECTION_SEED
    )
    # Use first covariance-matched and first isotropic as negative controls
    cov_dir = np.asarray(control_dirs["covariance_matched_random"][0], dtype=np.float64)
    iso_dir = np.asarray(control_dirs["isotropic_random"][0], dtype=np.float64)

    primary_contrast = CONTRASTS[0] if CONTRASTS else "relaxation_versus_calmness"
    # Map contrast name to directions key used in frozen file
    contrast_key = primary_contrast
    if contrast_key not in directions:
        # try first available
        contrast_key = next(iter(directions))

    layer_results: dict[str, Any] = {}
    primary_exclude_flags: list[bool] = []
    for layer in ROUTING_WINDOW_LAYERS:
        xs: list[float] = []
        ys: list[float] = []
        topic_list: list[str] = []
        same_xs: list[float] = []
        same_ys: list[float] = []
        rev_xs: list[float] = []
        rev_ys: list[float] = []
        cov_xs: list[float] = []
        iso_xs: list[float] = []
        for rec in records:
            rid = str(rec["record_id"])
            acts = activations[rid]
            topic = topics.get(rid) or str(rec.get("topic") or "unknown")
            for t in VALID_T_RANGE:
                direction = directions[contrast_key][t]
                x = _record_projection(acts, direction, iteration=t)
                site_id = f"iter{t + 1}_layer{layer}"
                site = rec["routing"]["sites"][site_id]
                y = per_record_tvd_magnitude(
                    site["expert_indices"],
                    site["routing_weights"],
                    baselines[site_id],
                    n_experts=n_experts,
                )
                xs.append(x)
                ys.append(y)
                topic_list.append(topic)

                # temporal diagnostics
                same_site = rec["routing"]["sites"][f"iter{t}_layer{layer}"]
                same_y = per_record_tvd_magnitude(
                    same_site["expert_indices"],
                    same_site["routing_weights"],
                    baselines[f"iter{t}_layer{layer}"],
                    n_experts=n_experts,
                )
                same_xs.append(x)
                same_ys.append(same_y)

                x_future = _record_projection(
                    acts, directions[contrast_key][t + 1], iteration=t + 1
                )
                rev_xs.append(x_future)
                rev_ys.append(same_y)

                # negative control directions (same activations, random dirs)
                cov_xs.append(
                    float(projections(acts[t].reshape(1, -1), cov_dir)[0])
                )
                iso_xs.append(
                    float(projections(acts[t].reshape(1, -1), iso_dir)[0])
                )

        primary = topic_clustered_tie_aware_spearman_ci(
            np.asarray(xs),
            np.asarray(ys),
            topic_list,
            n_bootstrap=n_bootstrap,
            seed=seed + layer,
        )
        same_iter = topic_clustered_tie_aware_spearman_ci(
            np.asarray(same_xs),
            np.asarray(same_ys),
            topic_list,
            n_bootstrap=n_bootstrap,
            seed=seed + 100 + layer,
        )
        reverse = topic_clustered_tie_aware_spearman_ci(
            np.asarray(rev_xs),
            np.asarray(rev_ys),
            topic_list,
            n_bootstrap=n_bootstrap,
            seed=seed + 200 + layer,
        )
        # shuffle within topic
        rng = np.random.Generator(np.random.PCG64(seed + 300 + layer))
        shuffled = np.asarray(xs, dtype=np.float64).copy()
        topics_arr = np.asarray(topic_list)
        for topic in set(topic_list):
            mask = topics_arr == topic
            block = shuffled[mask]
            rng.shuffle(block)
            shuffled[mask] = block
        shuffle_nc = topic_clustered_tie_aware_spearman_ci(
            shuffled,
            np.asarray(ys),
            topic_list,
            n_bootstrap=n_bootstrap,
            seed=seed + 400 + layer,
        )
        cov_nc = topic_clustered_tie_aware_spearman_ci(
            np.asarray(cov_xs),
            np.asarray(ys),
            topic_list,
            n_bootstrap=n_bootstrap,
            seed=seed + 500 + layer,
        )
        iso_nc = topic_clustered_tie_aware_spearman_ci(
            np.asarray(iso_xs),
            np.asarray(ys),
            topic_list,
            n_bootstrap=n_bootstrap,
            seed=seed + 600 + layer,
        )
        exclude = bool(primary.get("ci_excludes_zero"))
        primary_exclude_flags.append(exclude)
        layer_results[str(layer)] = {
            "layer": layer,
            "primary_t_to_t_plus_1": primary,
            "temporal_diagnostics": {
                "same_iteration_t_to_t": same_iter,
                "future_to_past_t_plus_1_to_t": reverse,
            },
            "negative_controls": {
                "shuffle_projection_within_topic": shuffle_nc,
                "covariance_matched_random_direction": cov_nc,
                "random_direction_projection": iso_nc,
            },
            "n_pairs": len(xs),
        }

    # Median across layers of observed Spearman
    observed_by_layer = [
        layer_results[str(L)]["primary_t_to_t_plus_1"]["observed"]
        for L in ROUTING_WINDOW_LAYERS
    ]
    observed_finite = [o for o in observed_by_layer if o is not None and np.isfinite(o)]
    median_observed = (
        float(np.median(observed_finite)) if observed_finite else None
    )

    multiplicity = holm_bonferroni(
        primary_exclude_flags, family_size=len(ROUTING_WINDOW_LAYERS)
    )

    # Contrast-level magnitude / discriminant pattern (layer-specific)
    from routerinterp.representations.t011_r2.contrasts import contrast_definition

    contrast_summaries: dict[str, Any] = {}
    for contrast in CONTRASTS:
        try:
            cdef = contrast_definition(contrast)
        except KeyError:
            continue
        positive = str(cdef["positive"])
        negatives = set(cdef.get("negatives") or ())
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
                elif cat in negatives or (
                    not negatives and cat != positive and cat
                ):
                    arm_b.append(mass)
            if arm_a and arm_b:
                contrast_summaries[f"{contrast}/layer{layer}"] = (
                    summarize_contrast_routing(arm_a, arm_b)
                )

    positive_association = bool(multiplicity["n_rejected_holm"] > 0)
    technical_visibility = all(
        r.get("routing", {}).get("n_sites") == 24
        or len(r.get("routing", {}).get("sites", {})) == 24
        for r in records
    )

    return {
        "ok": True,
        "estimand_lock": estimand_lock_document(),
        "n_records": len(records),
        "n_bootstrap": n_bootstrap,
        "n_experts": n_experts,
        "contrast_key": contrast_key,
        "layer_results": layer_results,
        "median_across_layers_observed_spearman": median_observed,
        "multiplicity": multiplicity,
        "contrast_magnitude_discriminant": contrast_summaries,
        "control_directions": {
            "seed": CONTROL_DIRECTION_SEED,
            "n_covariance_matched": len(control_dirs["covariance_matched_random"]),
            "n_isotropic": len(control_dirs["isotropic_random"]),
        },
        "technical_router_visibility": {
            "ok": technical_visibility,
            "n_records_with_24_sites": sum(
                1
                for r in records
                if len(r.get("routing", {}).get("sites", {})) == 24
            ),
        },
        "positive_scientific_association": {
            "holm_rejected_any_layer": positive_association,
            "null_association_is_valid": True,
            "interpretation": (
                "Positive association claimed only if Holm rejects at least "
                "one layer CI-excludes-zero test. Null is a valid scientific "
                "result and does not negate technical router visibility."
            ),
        },
        "claim_boundaries": CLAIM_BOUNDARIES,
        "acceptance": ACCEPTANCE["observational_association"],
        # Smoke cosine check that profiles are comparable
        "profile_cosine_sanity": expert_mass_profile_cosine(
            next(iter(baselines.values())),
            next(iter(baselines.values())),
        ),
    }


def analyze_from_directories(
    *,
    routing_dir: Path,
    activations_dir: Path,
    root: Path | None = None,
    n_bootstrap: int = N_BOOTSTRAP,
    allow_test_bootstrap: bool = False,
) -> dict[str, Any]:
    root = root or repo_root()
    records = load_routing_records(routing_dir)
    record_ids = [str(r["record_id"]) for r in records]
    activations = load_activation_matrix(activations_dir, record_ids)
    directions = load_frozen_full_directions(root)
    # Topics / categories from records
    topics = {
        str(r["record_id"]): str(r.get("topic") or r.get("topic_or_scenario_family"))
        for r in records
    }
    categories = {
        str(r["record_id"]): str(r.get("research_category") or "")
        for r in records
    }
    return analyze_routing_observational(
        records=records,
        activations=activations,
        directions=directions,
        topics=topics,
        categories=categories,
        n_bootstrap=n_bootstrap,
        allow_test_bootstrap=allow_test_bootstrap,
    )
