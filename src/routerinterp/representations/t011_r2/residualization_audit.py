"""Static audit of lexical residualization cross-fold dependencies."""

from __future__ import annotations

import inspect
from typing import Any

from routerinterp.representations.t011_r1 import addendum as addendum_mod
from routerinterp.representations.t011_r1 import residual as residual_mod


def audit_lexical_residualization_dependencies() -> dict[str, Any]:
    """Assess indirect cross-fold dependencies without rerunning science.

    T011-R1 ``nested_crossfit_residualize`` re-crossfits probe/direction/TF-IDF
    scores on each outer-train split before fitting discovery-only OLS, then
    applies the mapping to outer-held-out OOF targets/covariates. That avoids
    fitting second-stage coefficients on outer-OOF scores that were generated
    by models whose training sets included the current test topics.

    The T011-R1 addendum residualization of transferred primary-direction OOF
    scores against RVC TF-IDF OOF fits OLS directly on outer-OOF train scores.
    Those train OOF values were produced when those rows were held out in
    *other* folds, whose training sets include the current fold's test topics.
    That is an indirect cross-fold dependency for the addendum path only.
    """
    residual_src = inspect.getsource(residual_mod.nested_crossfit_residualize)
    addendum_src = inspect.getsource(addendum_mod.evaluate_primary_relaxation_on_rvc)
    t011_r1 = {
        "path": (
            "src/routerinterp/representations/t011_r1/residual.py::"
            "nested_crossfit_residualize"
        ),
        "train_side_scores": "re_crossfit_within_outer_train",
        "test_side_scores": "outer_oof_probe_and_tfidf",
        "held_out_topics_in_residualization_coefficient_fit": False,
        "indirect_cross_fold_dependency_in_coefficient_fit": False,
        "evidence_in_source": {
            "calls_crossfit_tfidf_on_train": "_crossfit_tfidf_scores"
            in residual_src,
            "calls_crossfit_probe_on_train": "_crossfit_probe_scores"
            in residual_src,
            "flag_outer_held_out_false": (
                'outer_held_out_topics_in_residualization_fit": False'
                in residual_src
            ),
        },
        "assessment": (
            "Coefficient fit uses train-only nested cross-fit scores; "
            "current outer-test topics are excluded from that fit."
        ),
    }
    addendum = {
        "path": (
            "src/routerinterp/representations/t011_r1/addendum.py::"
            "evaluate_primary_relaxation_on_rvc"
        ),
        "train_side_scores": "outer_oof_direction_and_tfidf",
        "test_side_scores": "outer_oof_direction_and_tfidf",
        "held_out_topics_in_residualization_coefficient_fit": False,
        "indirect_cross_fold_dependency_in_coefficient_fit": True,
        "evidence_in_source": {
            "fits_on_oof_train_slice": "train_y = oof[train_idx]" in addendum_src,
            "uses_tfidf_oof_train": "tfidf_oof[train_idx]" in addendum_src,
            "does_not_call_crossfit_helpers": (
                "_crossfit_tfidf_scores" not in addendum_src
            ),
        },
        "assessment": (
            "Addendum OLS coefficients are fit on outer-OOF scores whose "
            "generating models could include current test topics when those "
            "train rows were scored in other folds. Point estimates remain "
            "useful for audit, but residual AUROC from this path is not "
            "leak-free nested inference."
        ),
        "recommended_correction_if_rerun": (
            "Re-crossfit direction and TF-IDF scores within each outer-train "
            "split before fitting residualization coefficients (mirror "
            "nested_crossfit_residualize)."
        ),
    }
    return {
        "task": "T011-R2",
        "scientific_results_modified": False,
        "t011_r1_nested_residualization": t011_r1,
        "t011_r1_addendum_residualization": addendum,
        "summary": {
            "t011_r1_primary_path_indirect_dependency": False,
            "t011_r1_addendum_path_indirect_dependency": True,
            "action": (
                "Documented only under $0 planning; no scientific recomputation."
            ),
        },
    }
