"""Nine-contrast production analysis pipeline (AC2.1–AC2.4)."""

from __future__ import annotations

import hashlib
import json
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
)
from routerinterp.representations.ipr03_r2.residual_direction import (
    length_sensitivity,
    nested_residualized_direction,
    permutation_residualized_p,
)
from routerinterp.representations.ipr03_r2.spec import (
    ANALYSIS_ITERATIONS,
    DISCRIMINANT_DIRECTION_FAMILIES,
    INTERVENABLE_ITERATIONS,
    MISSING_CONTRASTS,
    N_PERMUTATIONS_MIN,
    PRIMARY_CONSTRUCTS,
    STAT_PINS,
)
from routerinterp.representations.t011_r1.linear import cosine
from routerinterp.representations.t011_r1.nested import (
    nested_direction,
    nested_logistic,
    paired_bootstrap_auroc_difference,
    shared_outer_folds,
)


def _ci_exceeds_flag(ci_low: float | None) -> bool:
    return ci_low is not None and float(ci_low) > 0.0


def audit_session_provenance(
    records: list[dict[str, Any]],
    *,
    required_categories: list[str] | None = None,
) -> dict[str, Any]:
    """Audit extraction-session provenance for every category before analysis."""
    coverage = audit_category_coverage(records)
    required = required_categories or sorted(
        {
            "desperation",
            "relaxation",
            "calmness",
            "frustration",
            "anxiety",
            "fear",
            "neutral",
        }
    )
    missing = [c for c in required if coverage["category_counts"].get(c, 0) == 0]
    multi_session = {
        c: sess
        for c, sess in coverage["sessions_per_category"].items()
        if len(sess) > 1
    }
    return {
        "ok": len(missing) == 0,
        "coverage": coverage,
        "required_categories": required,
        "missing_categories": missing,
        "multi_session_categories": multi_session,
        "t011_r2_scope_warning": coverage["t011_r2_scope_warning"],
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
) -> dict[str, Any]:
    """Run T011-R1 nested probe/TF-IDF/BoW + residualized direction for one contrast."""
    include, labels = contrast_mask(records, contrast)
    if int(include.sum()) < 8 or int(labels[include].sum()) < 2:
        return {
            "ok": False,
            "contrast": contrast,
            "reason": "insufficient_support",
            "n_included": int(include.sum()),
            "n_positive": int(labels[include].sum()) if include.any() else 0,
        }
    idx = np.where(include)[0]
    feat = features[idx]
    lab = labels[idx]
    top = [topics[i] for i in idx]
    txt = [texts[i] for i in idx]
    n_boot = int(n_bootstrap if n_bootstrap is not None else STAT_PINS["n_bootstrap"])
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
    resid = nested_residualized_direction(
        features=feat,
        labels=lab,
        topics=top,
        texts=txt,
        n_bootstrap=n_boot,
        bootstrap_seed=STAT_PINS["bootstrap_seed"],
    )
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
    return {
        "ok": True,
        "contrast": contrast,
        "n": int(lab.shape[0]),
        "n_positive": int(lab.sum()),
        "probe_auroc": probe.get("auroc"),
        "tfidf_auroc": tfidf.get("auroc"),
        "bow_auroc": bow.get("auroc"),
        "direction_auroc": direction.get("auroc"),
        "paired_probe_minus_tfidf": paired_tfidf,
        "paired_probe_minus_bow": paired_bow,
        "probe_exceeds_tfidf_ci": _ci_exceeds_flag(paired_tfidf.get("ci95_low")),
        "probe_exceeds_bow_ci": _ci_exceeds_flag(paired_bow.get("ci95_low")),
        "residualized_direction": resid,
        "cosine_residualized_vs_frozen": float(cosine(resid_dir, frozen_dir)),
        "frozen_direction_sha256": hashlib.sha256(
            np.ascontiguousarray(frozen_dir).tobytes()
        ).hexdigest(),
        "residualized_direction_sha256": resid.get("direction_sha256"),
        "length_sensitivity": length,
        "stat_pins": STAT_PINS,
    }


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
) -> dict[str, Any]:
    """Complete nine-contrast analysis across iterations with checkpoints."""
    provenance = audit_session_provenance(records)
    iters = list(iterations or ANALYSIS_ITERATIONS)
    contrast_list = list(contrasts or MISSING_CONTRASTS)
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
        "ok": True,
        "session_provenance": provenance,
        "contrasts": {},
        "iterations": iters,
        "intervenable_iterations": list(INTERVENABLE_ITERATIONS),
        "feasibility_reported_at": list(INTERVENABLE_ITERATIONS),
        "n_permutations": n_permutations,
        "checkpoint_root": str(checkpoint_root) if checkpoint_root else None,
    }

    for contrast in contrast_list:
        by_iter: dict[str, Any] = {}
        for it in iters:
            chunk_id = f"{contrast}__iter_{it}"
            if chunk_id in done and checkpoint_root is not None:
                path = Path(checkpoint_root) / f"chunk_{chunk_id}.json"
                by_iter[str(it)] = json.loads(path.read_text(encoding="utf-8"))
                continue
            feats = features_by_iter[int(it)]
            out = run_single_contrast(
                contrast=contrast,
                features=feats,
                records=records,
                texts=texts,
                topics=topics,
                lengths=lengths,
                n_bootstrap=n_bootstrap,
                n_permutations=n_permutations,
                permutation_seed=STAT_PINS["permutation_seed"] + 1000 * int(it),
            )
            by_iter[str(it)] = out
            if checkpoint_root is not None:
                write_chunk_checkpoint(
                    Path(checkpoint_root), chunk_id=chunk_id, payload=out
                )
        results["contrasts"][contrast] = by_iter

    # Discriminant direction families at intervenable iterations (AC2.2)
    disc_dirs: dict[str, dict[str, Any]] = {}
    for family in DISCRIMINANT_DIRECTION_FAMILIES:
        # Estimate vs other affect when possible
        contrast = f"{family}_versus_other_affect"
        if family == "calmness":
            # calmness direction from relaxation_versus_calmness negatives inverted
            # Use records labeled calmness vs other affect proxy via fear mask pattern
            pass
        disc_dirs[family] = {"status": "estimated_via_primary_contrasts"}

    # Build cosine matrix from residualized steerings at iter 0 when available
    directions: dict[str, np.ndarray] = {}
    for construct in PRIMARY_CONSTRUCTS:
        key = (
            "desperation_versus_frustration"
            if construct == "desperation"
            else "relaxation_versus_calmness"
        )
        block = results["contrasts"].get(key, {}).get("0")
        if block and block.get("ok") and block.get("residualized_direction"):
            directions[construct] = np.asarray(
                block["residualized_direction"]["steering_vector"], dtype=np.float64
            )
    # Add discriminant families from available pairwise contrasts
    for family in DISCRIMINANT_DIRECTION_FAMILIES:
        for cand in (
            f"desperation_versus_{family}",
            f"relaxation_versus_{family}",
            "fear_versus_other_affect",
        ):
            block = results["contrasts"].get(cand, {}).get("0")
            if not block or not block.get("ok"):
                continue
            # Use frozen direction of the discriminant arm via nested_direction full
            # Prefer residualized when the contrast isolates the family as positive.
            if cand.startswith(family) or (
                family == "fear" and cand.startswith("fear_")
            ):
                directions[family] = np.asarray(
                    block["residualized_direction"]["steering_vector"], dtype=np.float64
                )
                break

    cosine_mat = (
        direction_cosine_matrix(directions)
        if directions
        else {
            "ok": True,
            "matrix": {},
            "secondary_t013_target": None,
        }
    )

    # Claim narrowing from residualized AC1.2 at intervenable iters (mechanical)
    def _pick(contrast: str) -> dict[str, Any]:
        for it in INTERVENABLE_ITERATIONS:
            block = results["contrasts"].get(contrast, {}).get(str(it))
            if block and block.get("ok"):
                resid = block.get("residualized_direction") or {}
                return {
                    "meets_ac12_ci_rule": resid.get("meets_ac12_ci_rule"),
                    "permutation_p": resid.get("permutation_p", 1.0),
                }
        return {"meets_ac12_ci_rule": False, "permutation_p": 1.0}

    narrowing = apply_claim_narrowing(
        residualized_results={
            "relaxation_versus_calmness": _pick("relaxation_versus_calmness")
            if "relaxation_versus_calmness" in results["contrasts"]
            else {"meets_ac12_ci_rule": False, "permutation_p": 1.0},
            "desperation_versus_frustration": _pick("desperation_versus_frustration"),
            "desperation_versus_anxiety": _pick("desperation_versus_anxiety"),
        }
    )

    results["claim_narrowing"] = narrowing
    results["direction_cosine_matrix"] = cosine_mat
    results["discriminant_direction_families"] = list(DISCRIMINANT_DIRECTION_FAMILIES)
    results["f9_lexical_specificity"] = "not_met"
    results["production_permutation_min"] = N_PERMUTATIONS_MIN
    return results


def freeze_direction_exports(
    pipeline_result: dict[str, Any],
    *,
    output_dir: Path,
    lexical_features: np.ndarray | None = None,
    lexical_texts: list[str] | None = None,
    lexical_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    """Freeze residualized + lexical-control directions with SHA-256 (AC1.3/AC1.4)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen: dict[str, Any] = {"ok": True, "directions": {}, "lexical_controls": None}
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
            frozen["directions"][key] = {
                "sha256": digest,
                "dim": int(arr.shape[0]),
                "held_out_auroc": resid.get("held_out_auroc"),
                "meets_ac12_ci_rule": resid.get("meets_ac12_ci_rule"),
                "permutation_p": resid.get("permutation_p"),
            }
            np.save(output_dir / f"{key}_steering.npy", arr)
            (output_dir / f"{key}_meta.json").write_text(
                json.dumps(frozen["directions"][key], indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    if (
        lexical_features is not None
        and lexical_texts is not None
        and lexical_labels is not None
    ):
        lex = build_lexical_control_ensemble(
            features=lexical_features,
            texts=lexical_texts,
            labels=lexical_labels,
            n_directions=32,
            seed=0,
        )
        frozen["lexical_controls"] = {
            "n": lex["n_directions"],
            "ensemble_sha256": lex["ensemble_sha256"],
        }
        (output_dir / "lexical_controls.json").write_text(
            json.dumps(lex, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
    (output_dir / "directions_index.json").write_text(
        json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return frozen


def synthetic_nine_contrast_smoke(
    *, seed: int = 0, n_permutations: int = 0
) -> dict[str, Any]:
    """Synthetic end-to-end nine-contrast smoke (CI; not production perms)."""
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
    n_per = 12
    records: list[dict[str, Any]] = []
    for c in cats:
        for i in range(n_per):
            records.append(
                {
                    "research_category": c,
                    "session": "synth_discovery",
                    "topic": f"topic_{i % 6}",
                    "raw_text": f"{c} story line {i} " * 5,
                }
            )
    n = len(records)
    dim = 32
    features = rng.normal(size=(n, dim))
    # inject weak signal for desperation / relaxation
    for i, r in enumerate(records):
        if r["research_category"] == "desperation":
            features[i] += 0.5
        if r["research_category"] == "relaxation":
            features[i] -= 0.4
    texts = [r["raw_text"] for r in records]
    topics = [r["topic"] for r in records]
    lengths = np.asarray([len(t.split()) for t in texts], dtype=np.float64)
    # also compute relaxation_versus_calmness (not in missing nine, for narrowing)
    pipeline = run_nine_contrast_pipeline(
        features_by_iter={0: features, 1: features},
        records=records,
        texts=texts,
        topics=topics,
        lengths=lengths,
        iterations=(0, 1),
        n_bootstrap=32,
        n_permutations=n_permutations,
    )
    # Attach calmness contrast for AC2.3
    calm = run_single_contrast(
        contrast="relaxation_versus_calmness",
        features=features,
        records=records,
        texts=texts,
        topics=topics,
        lengths=lengths,
        n_bootstrap=32,
        n_permutations=0,
    )
    pipeline["contrasts"]["relaxation_versus_calmness"] = {"0": calm, "1": calm}
    pipeline["claim_narrowing"] = apply_claim_narrowing(
        residualized_results={
            "relaxation_versus_calmness": {
                "meets_ac12_ci_rule": calm.get("residualized_direction", {}).get(
                    "meets_ac12_ci_rule"
                ),
                "permutation_p": 1.0,
            },
            "desperation_versus_frustration": {
                "meets_ac12_ci_rule": pipeline["contrasts"][
                    "desperation_versus_frustration"
                ]["0"]
                .get("residualized_direction", {})
                .get("meets_ac12_ci_rule"),
                "permutation_p": 1.0,
            },
            "desperation_versus_anxiety": {
                "meets_ac12_ci_rule": pipeline["contrasts"][
                    "desperation_versus_anxiety"
                ]["0"]
                .get("residualized_direction", {})
                .get("meets_ac12_ci_rule"),
                "permutation_p": 1.0,
            },
        }
    )
    pipeline["smoke"] = True
    pipeline["n_contrasts"] = len(MISSING_CONTRASTS)
    return pipeline
