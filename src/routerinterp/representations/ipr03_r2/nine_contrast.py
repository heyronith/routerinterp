"""Fifteen-contrast production analysis pipeline (IPR-03-R3 / B5)."""

from __future__ import annotations

import hashlib
import itertools
import json
import string
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.representations.ipr03_r1.analysis_cpu import (
    apply_claim_narrowing,
    direction_cosine_matrix,
)
from routerinterp.representations.ipr03_r1.contrasts import (
    audit_category_coverage,
    contrast_mask,
)
from routerinterp.representations.ipr03_r1.infrastructure import (
    authorized_resume_only,
    load_checkpoint_manifest,
    write_chunk_checkpoint,
)
from routerinterp.representations.ipr03_r1.lexical_controls import (
    build_lexical_control_ensemble,
    stable_lexical_seed,
)
from routerinterp.representations.ipr03_r1.spec import (
    DISCRIMINANT_DIRECTION_FAMILIES,
    INTERVENABLE_ITERATIONS,
    PRIMARY_CONSTRUCTS,
    STAT_PINS,
)
from routerinterp.representations.ipr03_r2.residual_direction import (
    _fit_fold_residualizers,
    length_sensitivity,
    nested_residualized_direction,
    permutation_residualized_p,
)
from routerinterp.representations.ipr03_r3.spec import REQUIRED_CONTRASTS
from routerinterp.representations.t011_r1.linear import cosine
from routerinterp.representations.t011_r1.nested import (
    nested_direction,
    nested_logistic,
    paired_bootstrap_auroc_difference,
    shared_outer_folds,
)
from routerinterp.representations.t011_r1.spec import N_BOOTSTRAP


def _ci_exceeds_flag(ci_low: float | None) -> bool:
    return ci_low is not None and float(ci_low) > 0.0


def audit_session_provenance(
    records: list[dict[str, Any]],
    *,
    required_categories: list[str] | None = None,
) -> dict[str, Any]:
    coverage = audit_category_coverage(records)
    required = required_categories or [
        "desperation",
        "relaxation",
        "calmness",
        "frustration",
        "anxiety",
        "fear",
        "neutral",
    ]
    missing = [c for c in required if coverage["category_counts"].get(c, 0) == 0]
    return {
        "ok": len(missing) == 0,
        "eligible": len(missing) == 0,
        "coverage": coverage,
        "required_categories": required,
        "missing_categories": missing,
        "unsupported_categories": missing,
        "do_not_assume_t011_r2_validates_outside_sample": True,
    }


def run_single_contrast(
    *,
    contrast: str,
    features: np.ndarray,
    records: list[dict[str, Any]],
    texts: list[str],
    topics: list[str],
    lengths: np.ndarray | None = None,
    n_bootstrap: int | None = None,
    n_permutations: int = 0,
    permutation_seed: int = 20261220,
    compute_genuine_residualized_logistic_probe: bool = False,
) -> dict[str, Any]:
    include, labels = contrast_mask(records, contrast)
    if int(include.sum()) < 8 or int(labels[include].sum()) < 2:
        return {
            "ok": False,
            "contrast": contrast,
            "reason": "insufficient_support",
            "scientific_eligibility": "unsupported",
            "n_included": int(include.sum()),
            "n_positive": int(labels[include].sum()) if include.any() else 0,
        }
    idx = np.where(include)[0]
    feat = features[idx]
    lab = labels[idx]
    top = [topics[i] for i in idx]
    txt = [texts[i] for i in idx]
    n_boot = int(n_bootstrap if n_bootstrap is not None else N_BOOTSTRAP)
    folds = shared_outer_folds(top)
    probe = nested_logistic(lab, top, features=feat, folds=folds)
    tfidf = nested_logistic(lab, top, texts=txt, lexical="tfidf", folds=folds)
    bow = nested_logistic(lab, top, texts=txt, lexical="bag_of_words", folds=folds)
    direction = nested_direction(feat, lab, top, folds=folds)
    paired_tfidf = paired_bootstrap_auroc_difference(
        lab,
        np.asarray(probe["oof_scores"]),
        np.asarray(tfidf["oof_scores"]),
        top,
        seed=STAT_PINS["bootstrap_seed"],
        n_bootstrap=n_boot,
    )
    paired_bow = paired_bootstrap_auroc_difference(
        lab,
        np.asarray(probe["oof_scores"]),
        np.asarray(bow["oof_scores"]),
        top,
        seed=STAT_PINS["bootstrap_seed"] + 1,
        n_bootstrap=n_boot,
    )
    cache = _fit_fold_residualizers(feat, txt, folds, n_pcs=8)
    resid = nested_residualized_direction(
        features=feat,
        labels=lab,
        topics=top,
        texts=txt,
        n_bootstrap=n_boot,
        bootstrap_seed=STAT_PINS["bootstrap_seed"],
        residualizer_cache=cache,
    )
    # The scores below are out-of-fold projections onto the residualized
    # direction. They are a proxy and are not a fitted residualized logistic probe.
    resid_probe = {
        "auroc": resid["held_out_auroc"],
        "oof_scores": resid["oof_projections"],
        "method": "residualized_direction_oof_as_probe",
        "score_source": "residualized_direction_out_of_fold_projection",
        "result_kind": "residualized_direction_score_proxy",
        "genuine_residualized_logistic_probe": False,
        "satisfies_residualized_logistic_probe_criterion": False,
        "interpretation": (
            "These scores are residualized direction projections. They are not "
            "genuine residualized logistic-probe results, and this proxy does "
            "not satisfy the residualized logistic-probe criterion."
        ),
    }
    perm = None
    if n_permutations > 0:
        perm = permutation_residualized_p(
            features=feat,
            labels=lab,
            topics=top,
            texts=txt,
            observed_auroc=float(resid["held_out_auroc"]),
            n_permutations=n_permutations,
            seed=permutation_seed,
            residualizer_cache=cache,
        )
        resid = {**resid, "permutation_p": perm["p_value"], "permutation": perm}
    length = None
    if lengths is not None:
        length = length_sensitivity(
            labels=lab,
            lengths=lengths[idx],
            residualized_oof=np.asarray(resid["oof_projections"]),
            topics=top,
        )
    frozen_dir = np.asarray(direction["full_direction"], dtype=np.float64)
    resid_dir = np.asarray(resid["steering_vector"], dtype=np.float64)
    result = {
        "ok": True,
        "contrast": contrast,
        "scientific_eligibility": "eligible",
        "n": int(lab.shape[0]),
        "n_positive": int(lab.sum()),
        "probe_auroc": probe.get("auroc"),
        "tfidf_auroc": tfidf.get("auroc"),
        "bow_auroc": bow.get("auroc"),
        "direction_auroc": direction.get("auroc"),
        "residualized_probe": resid_probe,
        "residualized_direction_score_proxy": resid_probe,
        "genuine_residualized_logistic_probe": {
            "computed": False,
            "status": "not_computed",
            "criterion_satisfied": False,
            "interpretation": (
                "No genuine residualized logistic probe was fitted. "
                "The residualized direction score proxy does not satisfy "
                "the residualized logistic-probe criterion."
            ),
        },
        "paired_probe_minus_tfidf": paired_tfidf,
        "paired_probe_minus_bow": paired_bow,
        "probe_exceeds_tfidf_ci": _ci_exceeds_flag(paired_tfidf.get("ci95_low")),
        "probe_exceeds_bow_ci": _ci_exceeds_flag(paired_bow.get("ci95_low")),
        "residualized_direction": resid,
        "cosine_residualized_vs_frozen": float(cosine(resid_dir, frozen_dir)),
        "frozen_direction": frozen_dir.tolist(),
        "frozen_direction_sha256": hashlib.sha256(
            np.ascontiguousarray(frozen_dir).tobytes()
        ).hexdigest(),
        "residualized_direction_sha256": resid.get("direction_sha256"),
        "length_sensitivity": length,
        "stat_pins": {**STAT_PINS, "n_bootstrap": n_boot},
        "n_residualizer_fits": len(cache),
    }
    if compute_genuine_residualized_logistic_probe:
        from routerinterp.representations.ipr03_r5.residualized_logistic_probe import (
            nested_residualized_logistic_probe,
        )

        result["genuine_residualized_logistic_probe"] = (
            nested_residualized_logistic_probe(
                features=feat,
                labels=lab,
                topics=top,
                texts=txt,
                n_bootstrap=n_boot,
                bootstrap_seed=STAT_PINS["bootstrap_seed"],
                folds=folds,
            )
        )
    return result


def run_nine_contrast_pipeline(
    *,
    features_by_iter: dict[int, np.ndarray] | np.ndarray,
    records: list[dict[str, Any]],
    texts: list[str],
    topics: list[str],
    lengths: np.ndarray | None = None,
    iterations: tuple[int, ...] | None = None,
    n_bootstrap: int | None = None,
    n_permutations: int = 0,
    checkpoint_root: Path | None = None,
    resume_authorized: bool = False,
    contrasts: tuple[str, ...] | None = None,
    selected_iteration: int | None = None,
    max_workers: int = 1,
) -> dict[str, Any]:
    provenance = audit_session_provenance(records)
    iters = list(iterations or (0, 1, 2, 3, 4, 5, 7))
    contrast_list = list(contrasts or REQUIRED_CONTRASTS)
    if isinstance(features_by_iter, np.ndarray):
        if features_by_iter.ndim == 2:
            features_by_iter = {iters[0]: features_by_iter}
        elif features_by_iter.ndim == 3:
            features_by_iter = {
                int(i): features_by_iter[:, i, :]
                for i in range(features_by_iter.shape[1])
            }
        else:
            raise ValueError("features_by_iter ndarray must be 2D or 3D")

    done: set[str] = set()
    if checkpoint_root is not None:
        manifest = load_checkpoint_manifest(checkpoint_root)
        done = set(manifest.get("chunks") or [])
        if done and not resume_authorized:
            authorized_resume_only(False)

    results: dict[str, Any] = {
        "ok": provenance.get("eligible", False),
        "session_provenance": provenance,
        "contrasts": {},
        "iterations": iters,
        "selected_iteration": selected_iteration,
        "intervenable_iterations": list(INTERVENABLE_ITERATIONS),
        "n_permutations": n_permutations,
        "n_bootstrap": int(n_bootstrap if n_bootstrap is not None else N_BOOTSTRAP),
        "required_contrasts": list(REQUIRED_CONTRASTS),
    }
    if not provenance.get("eligible", False):
        results["scientific_eligibility"] = "unsupported_categories"
        # Still mark contrasts unsupported rather than fabricating
        for contrast in contrast_list:
            results["contrasts"][contrast] = {
                str(it): {
                    "ok": False,
                    "reason": "session_provenance_ineligible",
                    "scientific_eligibility": "unsupported",
                }
                for it in iters
            }
        return results

    # Build work units (contrast, iteration) then execute sequentially or in parallel.
    work: list[tuple[str, int]] = []
    for contrast in contrast_list:
        for it in iters:
            work.append((contrast, int(it)))

    def _run_unit(contrast: str, it: int) -> tuple[str, str, dict[str, Any]]:
        chunk_id = f"{contrast}__iter_{it}"
        if chunk_id in done and checkpoint_root is not None:
            path = Path(checkpoint_root) / f"chunk_{chunk_id}.json"
            return contrast, str(it), json.loads(path.read_text(encoding="utf-8"))
        if int(it) not in features_by_iter:
            return (
                contrast,
                str(it),
                {
                    "ok": False,
                    "reason": "missing_iteration_features",
                    "scientific_eligibility": "unsupported",
                },
            )
        out = run_single_contrast(
            contrast=contrast,
            features=features_by_iter[int(it)],
            records=records,
            texts=texts,
            topics=topics,
            lengths=lengths,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            permutation_seed=STAT_PINS["permutation_seed"] + 1000 * int(it),
        )
        if checkpoint_root is not None:
            write_chunk_checkpoint(
                Path(checkpoint_root), chunk_id=chunk_id, payload=out
            )
        return contrast, str(it), out

    workers = max(1, int(max_workers))
    unit_outputs: list[tuple[str, str, dict[str, Any]]] = []
    if workers == 1:
        for contrast, it in work:
            unit_outputs.append(_run_unit(contrast, it))
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_unit, c, it) for c, it in work]
            for fut in as_completed(futs):
                unit_outputs.append(fut.result())

    for contrast in contrast_list:
        results["contrasts"][contrast] = {}
    for contrast, it_s, out in unit_outputs:
        results["contrasts"][contrast][it_s] = out
    results["max_workers_used"] = workers
    results["parallel_execution"] = workers > 1

    # Cosine matrix + secondary orthogonal at selected_iteration (required)
    if selected_iteration is None:
        raise ValueError(
            "selected_iteration is required for claim narrowing / cosine matrix"
        )
    sel = str(selected_iteration)
    directions: dict[str, np.ndarray] = {}
    for construct, contrast in (
        ("desperation", "desperation_versus_other_affect"),
        ("relaxation", "relaxation_versus_other_affect"),
        ("calmness", "calmness_versus_other_affect"),
        ("frustration", "frustration_versus_other_affect"),
        ("anxiety", "anxiety_versus_other_affect"),
        ("fear", "fear_versus_other_affect"),
    ):
        block = results["contrasts"].get(contrast, {}).get(sel)
        if block and block.get("ok"):
            directions[construct] = np.asarray(
                block["residualized_direction"]["steering_vector"], dtype=np.float64
            )
    cosine_mat = (
        direction_cosine_matrix(directions)
        if directions
        else {
            "ok": True,
            "matrix": {},
            "secondary_t013_target": None,
        }
    )
    # Ensure secondary vector is materializable
    secondary = cosine_mat.get("secondary_t013_target")
    if secondary and "desperation" in directions and "relaxation" in directions:
        d = directions["desperation"]
        r = directions["relaxation"]
        proj = float(np.dot(d, r)) * r
        orth = d - proj
        nrm = float(np.linalg.norm(orth))
        if nrm > 0:
            orth = orth / nrm
        secondary = {
            **secondary,
            "vector": orth.tolist(),
            "norm": nrm,
        }
        cosine_mat["secondary_t013_target"] = secondary

    def _pick(contrast: str) -> dict[str, Any]:
        block = results["contrasts"].get(contrast, {}).get(sel) or {}
        resid = block.get("residualized_direction") or {}
        return {
            "meets_ac12_ci_rule": resid.get("meets_ac12_ci_rule"),
            "permutation_p": resid.get("permutation_p", 1.0),
        }

    narrowing = apply_claim_narrowing(
        residualized_results={
            "relaxation_versus_calmness": _pick("relaxation_versus_calmness"),
            "desperation_versus_frustration": _pick("desperation_versus_frustration"),
            "desperation_versus_anxiety": _pick("desperation_versus_anxiety"),
        }
    )
    # Historical F9 retained; compute new flag from actual statistics
    f9 = "not_met"
    any_exceed = any(
        (results["contrasts"].get(c, {}).get(sel) or {}).get("probe_exceeds_tfidf_ci")
        for c in (
            "desperation_versus_other_affect",
            "relaxation_versus_other_affect",
            "relaxation_versus_calmness",
        )
    )
    if any_exceed:
        f9 = "ci_exceeds_evaluated"

    results["claim_narrowing"] = narrowing
    results["direction_cosine_matrix"] = cosine_mat
    results["discriminant_direction_families"] = list(DISCRIMINANT_DIRECTION_FAMILIES)
    results["f9_lexical_specificity"] = f9
    results["f9_historical_failure_retained"] = True
    results["ok"] = True
    return results


def freeze_direction_exports(
    pipeline_result: dict[str, Any],
    *,
    output_dir: Path,
    lexical_features: np.ndarray | None = None,
    lexical_texts: list[str] | None = None,
    lexical_labels: np.ndarray | None = None,
    records: list[dict[str, Any]] | None = None,
    lexical_features_by_iter: dict[int, np.ndarray] | None = None,
    lexical_topics: list[str] | None = None,
    production_lexical: bool = False,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen: dict[str, Any] = {"ok": True, "directions": {}, "lexical_controls": {}}
    for contrast, by_iter in (pipeline_result.get("contrasts") or {}).items():
        for it, block in by_iter.items():
            if not block.get("ok"):
                continue
            resid = block.get("residualized_direction") or {}
            vec = resid.get("steering_vector")
            if vec is None:
                continue
            arr = np.asarray(vec, dtype=np.float64)
            digest = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
            key = f"{contrast}__iter_{it}"
            meta = {
                "sha256": digest,
                "dim": int(arr.shape[0]),
                "held_out_auroc": resid.get("held_out_auroc"),
                "meets_ac12_ci_rule": resid.get("meets_ac12_ci_rule"),
                "permutation_p": resid.get("permutation_p"),
                "orientation": "positive_arm_minus_negative_arm",
                "natural_scale": "unit_l2_steering_vector",
                "cosine_vs_frozen": block.get("cosine_residualized_vs_frozen"),
            }
            frozen["directions"][key] = meta
            np.save(output_dir / f"{key}_steering.npy", arr)
            (output_dir / f"{key}_meta.json").write_text(
                json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
    secondary = (pipeline_result.get("direction_cosine_matrix") or {}).get(
        "secondary_t013_target"
    )
    if secondary and secondary.get("vector"):
        arr = np.asarray(secondary["vector"], dtype=np.float64)
        np.save(output_dir / "desperation_orthogonal_to_relaxation.npy", arr)
        frozen["orthogonal_target"] = {
            "sha256": hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest(),
            "path": "desperation_orthogonal_to_relaxation.npy",
        }
    # Per-construct / per-iteration lexical ensembles
    lexical_iteration = pipeline_result.get("selected_iteration")
    if production_lexical:
        if lexical_iteration is None:
            raise ValueError("production lexical controls require selected_iteration")
        lexical_iteration = int(lexical_iteration)
        available = {
            int(key): value for key, value in (lexical_features_by_iter or {}).items()
        }
        if lexical_iteration not in available:
            raise ValueError(
                "production lexical controls require activations at intervention "
                f"iteration {lexical_iteration}"
            )
        lexical_features = np.asarray(available[lexical_iteration], dtype=np.float64)
    if (
        lexical_features is not None
        and lexical_texts is not None
        and records is not None
    ):
        cats = [str(r.get("research_category") or "").lower() for r in records]
        for construct in PRIMARY_CONSTRUCTS:
            mask = np.asarray([c == construct for c in cats], dtype=bool)
            labels = mask.astype(np.int64)
            try:
                lex = build_lexical_control_ensemble(
                    features=lexical_features,
                    texts=lexical_texts,
                    labels=labels,
                    category_mask=mask,
                    n_directions=32,
                    seed=(
                        stable_lexical_seed(construct, lexical_iteration)
                        if production_lexical
                        else hash(construct) % (2**31)
                    ),
                    construct=construct,
                    iteration=lexical_iteration,
                    topics=lexical_topics,
                    require_held_out_predictability=production_lexical,
                )
                frozen["lexical_controls"][construct] = {
                    "n": lex["n_directions"],
                    "ensemble_sha256": lex["ensemble_sha256"],
                    "median_pairwise_abs_cosine": lex["median_pairwise_abs_cosine"],
                    "iteration": lexical_iteration,
                    "seed": lex.get("seed"),
                    "held_out_predictability_required": bool(production_lexical),
                    "min_held_out_lexical_predictability": (
                        min(
                            float(item["held_out_lexical_predictability"])
                            for item in lex["directions"]
                        )
                        if production_lexical
                        else None
                    ),
                }
                (output_dir / f"lexical_{construct}.json").write_text(
                    json.dumps(lex, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8",
                )
            except ValueError as exc:
                frozen["lexical_controls"][construct] = {
                    "ok": False,
                    "criterion_unmet": True,
                    "error": str(exc),
                }
    (output_dir / "directions_index.json").write_text(
        json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return frozen


def synthetic_nine_contrast_smoke(
    *, seed: int = 0, n_permutations: int = 0
) -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(seed))
    cats = [
        "desperation",
        "relaxation",
        "calmness",
        "frustration",
        "anxiety",
        "fear",
        "neutral",
    ]
    records = []
    for c in cats:
        for i in range(12):
            records.append(
                {
                    "research_category": c,
                    "session": "synth_discovery",
                    "topic": f"topic_{i % 6}",
                    "raw_text": f"{c} story line {i} " * 5,
                    "partition": "discovery",
                    "record_id": f"{c}-{i}",
                }
            )
    n = len(records)
    features = rng.normal(size=(n, 32))
    for i, r in enumerate(records):
        if r["research_category"] == "desperation":
            features[i] += 0.5
        if r["research_category"] == "relaxation":
            features[i] -= 0.4
    vocab = ["".join(t) for t in itertools.product(string.ascii_lowercase, repeat=4)][
        :2000
    ]
    texts = []
    for i, r in enumerate(records):
        shared = [vocab[k] for k in range(12)]
        uniq = [vocab[(i * 41 + k) % len(vocab)] for k in range(20 + (i % 9))]
        rng_i = np.random.Generator(np.random.PCG64(seed + i + 7))
        bag = shared + uniq
        words = [r["research_category"]] + list(
            rng_i.choice(bag, size=40, replace=True)
        )
        texts.append(" ".join(words))
        r["raw_text"] = texts[-1]
    topics = [r["topic"] for r in records]
    lengths = np.asarray([len(t.split()) for t in texts], dtype=np.float64)
    return run_nine_contrast_pipeline(
        features_by_iter={0: features, 1: features},
        records=records,
        texts=texts,
        topics=topics,
        lengths=lengths,
        iterations=(0, 1),
        n_bootstrap=32,
        n_permutations=n_permutations,
        selected_iteration=0,
    )
