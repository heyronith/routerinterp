"""T011-R1 targeted audit addendum from existing discovery artifacts.

Does not rerun permutations or change frozen thresholds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.datasets.vad import residualize_discovery_only
from routerinterp.representations.spec import N_RECURRENCES
from routerinterp.representations.t011.analysis import natural_ranges
from routerinterp.representations.t011.io import load_discovery_dataset
from routerinterp.representations.t011.linear import apply_ols
from routerinterp.representations.t011.spec import AFFECTIVE_CATEGORIES
from routerinterp.representations.t011_r1.checkpoints import (
    iteration_checkpoint_path,
    sha256_file,
    verify_iteration_checkpoint,
)
from routerinterp.representations.t011_r1.execute import _write
from routerinterp.representations.t011_r1.linear import auroc, projections
from routerinterp.representations.t011_r1.nested import (
    clustered_bootstrap_auroc,
    shared_outer_folds,
)
from routerinterp.representations.t011_r1.spec import (
    BOOTSTRAP_SEED,
    END_OF_CORE_ITERATION,
    EVIDENCE_DIRNAME,
    N_OUTER_FOLDS,
    OUTER_FOLD_SEED,
    PRIORITY_DISCRIMINANT,
    PRIORITY_PRIMARY,
)

CONTRASTS = (
    "desperation_versus_other_affect",
    "relaxation_versus_other_affect",
    "relaxation_versus_calmness",
)


def _subset(
    categories: np.ndarray,
    *,
    positive: str,
    negatives: tuple[str, ...],
) -> np.ndarray:
    return np.isin(categories, (positive, *negatives))


def _topic_to_fold_index(topics: list[str]) -> dict[str, int]:
    folds = shared_outer_folds(topics)
    mapping: dict[str, int] = {}
    for fold_i, (_train_idx, test_idx) in enumerate(folds):
        for j in test_idx:
            mapping[str(topics[int(j)])] = fold_i
    if len(mapping) != len(set(topics)):
        raise RuntimeError("topic-to-fold mapping incomplete")
    return mapping


def _load_iteration_checkpoint(
    root: Path, contrast: str, iteration: int
) -> dict[str, Any]:
    path = iteration_checkpoint_path(
        root / "execution_records" / EVIDENCE_DIRNAME,
        contrast,
        iteration,
    )
    verify_iteration_checkpoint(path)
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_primary_relaxation_on_rvc(
    *,
    features_by_iter: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    categories: np.ndarray,
    primary_topics: list[str],
    fold_directions: list[list[float]],
    full_direction: list[float],
    tfidf_oof: np.ndarray,
    iteration: int,
) -> dict[str, Any]:
    """Apply primary relaxation topic-held-out fold directions to RVC samples."""
    if len(fold_directions) != N_OUTER_FOLDS:
        raise RuntimeError(
            f"expected {N_OUTER_FOLDS} fold directions, got {len(fold_directions)}"
        )
    topic_fold = _topic_to_fold_index(primary_topics)
    dirs = [np.asarray(d, dtype=float) for d in fold_directions]
    full = np.asarray(full_direction, dtype=float)
    oof = np.full(labels.shape[0], np.nan, dtype=float)
    fold_assign = np.full(labels.shape[0], -1, dtype=int)
    for i, topic in enumerate(topics):
        fold_i = topic_fold[str(topic)]
        fold_assign[i] = fold_i
        oof[i] = float(projections(features_by_iter[i : i + 1], dirs[fold_i])[0])
    full_proj = projections(features_by_iter, full)
    boot = clustered_bootstrap_auroc(
        labels,
        oof,
        topics,
        seed=BOOTSTRAP_SEED + 300 + iteration,
    )
    # Nested OLS residualization of transferred OOF projections on TF-IDF OOF.
    residual = np.full(labels.shape[0], np.nan, dtype=float)
    folds = shared_outer_folds(topics)
    resid_fits: list[dict[str, Any]] = []
    for fold_i, (train_idx, test_idx) in enumerate(folds):
        train_y = oof[train_idx]
        test_y = oof[test_idx]
        train_x = tfidf_oof[train_idx][:, None]
        test_x = tfidf_oof[test_idx][:, None]
        keep_train = np.isfinite(train_y) & np.isfinite(train_x[:, 0])
        keep_test = np.isfinite(test_y) & np.isfinite(test_x[:, 0])
        record: dict[str, Any] = {"fold": fold_i, "ok": False}
        if int(keep_train.sum()) > 2 and int(keep_test.sum()) > 0:
            fit = residualize_discovery_only(
                train_y[keep_train],
                train_x[keep_train],
                ["discovery"] * int(keep_train.sum()),
            )
            residual[test_idx[keep_test]] = apply_ols(
                test_y[keep_test], test_x[keep_test], fit
            )
            record = {
                "fold": fold_i,
                "ok": True,
                "intercept": fit["intercept"],
                "coefficients": fit["coefficients"],
                "n_train": int(keep_train.sum()),
                "n_test": int(keep_test.sum()),
                "held_out_topics_used_in_fit": False,
            }
        resid_fits.append(record)
    resid_boot = clustered_bootstrap_auroc(
        labels,
        residual,
        topics,
        seed=BOOTSTRAP_SEED + 400 + iteration,
    )
    return {
        "iteration": iteration,
        "method": (
            "primary_relaxation_fold_directions_applied_to_rvc_"
            "via_shared_topic_held_out_assignment"
        ),
        "outer_fold_seed": OUTER_FOLD_SEED,
        "n": int(labels.shape[0]),
        "n_positive": int(labels.sum()),
        "auroc": auroc(labels, oof),
        "bootstrap": boot,
        "lexical_adjusted": {
            "nuisance": "tfidf_oof_score",
            "residual_auroc": auroc(labels, residual),
            "bootstrap": resid_boot,
            "fold_fits": resid_fits,
        },
        "oof_projections": oof.tolist(),
        "full_discovery_projections": full_proj.tolist(),
        "fold_assignment": fold_assign.tolist(),
        "projection_ranges": {
            "oof": natural_ranges(oof, categories),
            "full_discovery": natural_ranges(full_proj, categories),
            "note": (
                "full_discovery uses the primary relaxation full_direction on all "
                "RVC samples; oof uses topic-held-out fold directions only."
            ),
        },
    }


def export_oof_with_record_ids(
    *,
    records: list[dict[str, Any]],
    mask: np.ndarray,
    labels: np.ndarray,
    topics: list[str],
    oof_scores: dict[str, list[float]],
    contrast: str,
    iteration: int,
) -> dict[str, Any]:
    idx = np.flatnonzero(mask)
    folds = shared_outer_folds([topics[j] for j in idx])
    # Map subset-local index -> fold
    fold_of = np.full(idx.size, -1, dtype=int)
    for fold_i, (_train, test) in enumerate(folds):
        fold_of[test] = fold_i
    rows: list[dict[str, Any]] = []
    for local_i, global_i in enumerate(idx):
        rec = records[int(global_i)]
        row = {
            "record_id": rec["record_id"],
            "label": int(labels[local_i]),
            "research_category": rec["research_category"],
            "topic": rec["topic"],
            "topic_id": rec["topic"],
            "session": rec.get("session"),
            "fold": int(fold_of[local_i]),
            "contrast": contrast,
            "iteration": iteration,
        }
        for key, values in oof_scores.items():
            row[key] = values[local_i]
        rows.append(row)
    return {
        "contrast": contrast,
        "iteration": iteration,
        "n": len(rows),
        "outer_fold_seed": OUTER_FOLD_SEED,
        "rows": rows,
    }


def audit_solver_convergence(root: Path) -> dict[str, Any]:
    """Audit observed / residualization / permutation solver diagnostics."""
    evidence = root / "execution_records" / EVIDENCE_DIRNAME
    observed: list[dict[str, Any]] = []
    residualization: list[dict[str, Any]] = []
    permutation: list[dict[str, Any]] = []
    for contrast in CONTRASTS:
        for iteration in range(N_RECURRENCES):
            path = iteration_checkpoint_path(evidence, contrast, iteration)
            verify_iteration_checkpoint(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            for block_name in (
                "probe",
                "lexical_bow",
                "lexical_tfidf",
                "style_length",
            ):
                block = payload[block_name]
                solver = block.get("solver")
                fold_models = block.get("fold_models")
                status = "verified" if solver is not None else "unavailable"
                n_not = (
                    None
                    if solver is None
                    else int(solver.get("n_not_converged", 0))
                )
                observed.append(
                    {
                        "contrast": contrast,
                        "iteration": iteration,
                        "block": block_name,
                        "diagnostic_status": status,
                        "solver": solver,
                        "fold_models_present": fold_models is not None,
                        "all_converged": (
                            None
                            if solver is None
                            else n_not == 0 and int(solver.get("n_fits", 0)) > 0
                        ),
                    }
                )
            resid = payload.get("residualized") or {}
            fold_fits = resid.get("fold_fits") or []
            all_ok = True
            n_ok = 0
            n_total = 0
            for row in fold_fits:
                for role in ("probe", "direction"):
                    for _kind, fit in (row.get(role) or {}).items():
                        if not isinstance(fit, dict):
                            continue
                        n_total += 1
                        ok = bool(fit.get("ok"))
                        n_ok += int(ok)
                        all_ok = all_ok and ok
            residualization.append(
                {
                    "contrast": contrast,
                    "iteration": iteration,
                    "diagnostic_status": "verified_ols_fit_ok_flags",
                    "solver_class": "discovery_only_OLS_residualization",
                    "logistic_irls_convergence_recorded": False,
                    "n_fit_records": n_total,
                    "n_ok": n_ok,
                    "all_ok": bool(all_ok and n_total > 0),
                }
            )
            for block_name in ("probe", "direction"):
                perm = (payload.get(block_name) or {}).get("permutation")
                permutation.append(
                    {
                        "contrast": contrast,
                        "iteration": iteration,
                        "block": block_name,
                        "diagnostic_status": "unavailable",
                        "reason": (
                            "permutation checkpoints store aggregate null "
                            "summaries only; per-replicate IRLS convergence "
                            "flags were not persisted"
                        ),
                        "n_permutations": (perm or {}).get("n_permutations"),
                        "p_value": (perm or {}).get("p_value"),
                    }
                )
    n_obs_verified = sum(
        1 for row in observed if row["diagnostic_status"] == "verified"
    )
    n_obs_fail = sum(
        1 for row in observed if row.get("all_converged") is False
    )
    return {
        "observed_logistic_fits": {
            "n_blocks": len(observed),
            "n_verified": n_obs_verified,
            "n_with_nonconvergence": n_obs_fail,
            "all_verified_converged": (
                n_obs_fail == 0 and n_obs_verified == len(observed)
            ),
            "rows": observed,
        },
        "residualization_ols_fits": {
            "n_blocks": len(residualization),
            "all_ok": all(row["all_ok"] for row in residualization),
            "note": (
                "Residualization uses discovery-only OLS; IRLS logistic "
                "convergence flags do not apply. Verified via fit ok flags."
            ),
            "rows": residualization,
        },
        "permutation_fits": {
            "n_blocks": len(permutation),
            "diagnostic_status": "unavailable",
            "note": (
                "Per-permutation solver convergence was not archived; only "
                "aggregate permutation p-values and null summaries exist."
            ),
            "rows": permutation,
        },
    }


def run_addendum(root: Path) -> dict[str, Any]:
    refuse = __import__(
        "routerinterp.representations.t011.io", fromlist=["refuse_test_path_open"]
    ).refuse_test_path_open
    refuse()
    dataset = load_discovery_dataset(root=root)
    records = dataset["primary_records"]
    activations = dataset["primary_activations"]
    categories = np.asarray([row["research_category"] for row in records])
    topics_all = [row["topic"] for row in records]
    other_affect = {
        construct: tuple(cat for cat in AFFECTIVE_CATEGORIES if cat != construct)
        for construct in PRIORITY_PRIMARY
    }
    # Primary relaxation topic list for fold alignment.
    mask_relax = _subset(
        categories,
        positive="relaxation",
        negatives=other_affect["relaxation"],
    )
    primary_topics = [topics_all[i] for i in np.flatnonzero(mask_relax)]
    mask_rvc = _subset(categories, positive="relaxation", negatives=("calmness",))
    rvc_idx = np.flatnonzero(mask_rvc)
    rvc_labels = (categories[mask_rvc] == "relaxation").astype(int)
    rvc_topics = [topics_all[i] for i in rvc_idx]
    rvc_categories = categories[mask_rvc]
    rvc_records = [records[i] for i in rvc_idx]

    primary_on_rvc: dict[str, Any] = {}
    projection_ranges: dict[str, Any] = {}
    for iteration in range(N_RECURRENCES):
        ckpt = _load_iteration_checkpoint(
            root, "relaxation_versus_other_affect", iteration
        )
        rvc_ckpt = _load_iteration_checkpoint(
            root, PRIORITY_DISCRIMINANT, iteration
        )
        tfidf_oof = np.asarray(
            rvc_ckpt["lexical_tfidf"]["oof_scores"], dtype=float
        )
        features = activations[mask_rvc][:, iteration, :]
        report = evaluate_primary_relaxation_on_rvc(
            features_by_iter=features,
            labels=rvc_labels,
            topics=rvc_topics,
            categories=rvc_categories,
            primary_topics=primary_topics,
            fold_directions=ckpt["direction"]["fold_directions"],
            full_direction=ckpt["direction"]["full_direction"],
            tfidf_oof=tfidf_oof,
            iteration=iteration,
        )
        primary_on_rvc[str(iteration)] = {
            key: value
            for key, value in report.items()
            if key
            not in {
                "oof_projections",
                "full_discovery_projections",
                "fold_assignment",
            }
        }
        # Keep arrays in a dedicated export.
        primary_on_rvc[str(iteration)]["n_oof"] = len(report["oof_projections"])
        projection_ranges[str(iteration)] = report["projection_ranges"]
        # Stash arrays for export file
        primary_on_rvc[str(iteration)]["_arrays"] = {
            "oof_projections": report["oof_projections"],
            "full_discovery_projections": report["full_discovery_projections"],
            "fold_assignment": report["fold_assignment"],
            "record_ids": [rec["record_id"] for rec in rvc_records],
            "labels": rvc_labels.tolist(),
            "topics": rvc_topics,
            "categories": rvc_categories.tolist(),
        }

    # OOF prediction tables with explicit IDs for all priority contrasts.
    oof_exports: dict[str, Any] = {}
    contrast_masks = {
        "desperation_versus_other_affect": (
            _subset(
                categories,
                positive="desperation",
                negatives=other_affect["desperation"],
            ),
            "desperation",
            other_affect["desperation"],
        ),
        "relaxation_versus_other_affect": (
            mask_relax,
            "relaxation",
            other_affect["relaxation"],
        ),
        PRIORITY_DISCRIMINANT: (mask_rvc, "relaxation", ("calmness",)),
    }
    for contrast, (mask, positive, _neg) in contrast_masks.items():
        by_iter = {}
        labels = (categories[mask] == positive).astype(int)
        for iteration in range(N_RECURRENCES):
            ckpt = _load_iteration_checkpoint(root, contrast, iteration)
            scores = {
                "probe_oof_scores": ckpt["probe"]["oof_scores"],
                "probe_oof_proba": ckpt["probe"]["oof_proba"],
                "direction_oof_projections": ckpt["direction"][
                    "oof_projections"
                ],
                "lexical_tfidf_oof_scores": ckpt["lexical_tfidf"][
                    "oof_scores"
                ],
                "lexical_bow_oof_scores": ckpt["lexical_bow"]["oof_scores"],
            }
            # style_length checkpoints omit oof_scores by design (metrics only).
            if "oof_scores" in ckpt["style_length"]:
                scores["style_length_oof_scores"] = ckpt["style_length"][
                    "oof_scores"
                ]
            by_iter[str(iteration)] = export_oof_with_record_ids(
                records=records,
                mask=mask,
                labels=labels,
                topics=topics_all,
                oof_scores=scores,
                contrast=contrast,
                iteration=iteration,
            )
        oof_exports[contrast] = by_iter

    solver_audit = audit_solver_convergence(root)
    end = primary_on_rvc[str(END_OF_CORE_ITERATION)]
    summary = {
        "task": "T011-R1-addendum",
        "preserves_existing_scientific_results": True,
        "permutation_rerun": False,
        "gpu_jobs_executed": False,
        "test_narratives_accessed": False,
        "t012_started": False,
        "thresholds_modified": False,
        "primary_relaxation_direction_on_rvc_end_of_core": {
            "auroc": end["auroc"],
            "bootstrap": end["bootstrap"],
            "lexical_adjusted_residual_auroc": end["lexical_adjusted"][
                "residual_auroc"
            ],
            "lexical_adjusted_bootstrap": end["lexical_adjusted"]["bootstrap"],
        },
        "solver_audit_summary": {
            "observed_all_verified_converged": solver_audit[
                "observed_logistic_fits"
            ]["all_verified_converged"],
            "residualization_all_ok": solver_audit["residualization_ols_fits"][
                "all_ok"
            ],
            "permutation_diagnostics": solver_audit["permutation_fits"][
                "diagnostic_status"
            ],
        },
        "n_recurrences": N_RECURRENCES,
        "dataset_hashes": dataset["dataset_hashes"],
    }
    return {
        "summary": summary,
        "primary_relaxation_on_rvc": primary_on_rvc,
        "projection_ranges": projection_ranges,
        "oof_with_record_ids": oof_exports,
        "solver_convergence_audit": solver_audit,
    }


def archive_addendum(root: Path, payload: dict[str, Any]) -> dict[str, str]:
    evidence = root / "execution_records" / EVIDENCE_DIRNAME / "addendum"
    evidence.mkdir(parents=True, exist_ok=True)
    # Split heavy arrays from metrics for primary-on-RVC.
    metrics = {"summary": payload["summary"], "iterations": {}}
    arrays: dict[str, Any] = {}
    for iteration, block in payload["primary_relaxation_on_rvc"].items():
        block = dict(block)
        arr = block.pop("_arrays", {})
        metrics["iterations"][iteration] = block
        arrays[iteration] = arr
    _write(evidence / "summary.json", payload["summary"])
    _write(evidence / "primary_relaxation_direction_on_rvc.json", metrics)
    _write(
        evidence / "primary_relaxation_direction_on_rvc_arrays.json",
        arrays,
        compact=True,
    )
    _write(evidence / "projection_ranges.json", payload["projection_ranges"])
    _write(
        evidence / "oof_predictions_with_record_ids.json",
        payload["oof_with_record_ids"],
        compact=True,
    )
    _write(
        evidence / "solver_convergence_audit.json",
        payload["solver_convergence_audit"],
    )
    hashes = {
        path.name: sha256_file(path)
        for path in sorted(evidence.glob("*.json"))
        if path.is_file()
    }
    _write(evidence / "artifact_hashes.json", hashes)
    return hashes
