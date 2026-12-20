"""Process-pool CPU units using equivalent lexical-matrix reuse."""

from __future__ import annotations

from typing import Any

from routerinterp.representations.ipr03_r5.optimization import lexical_matrix_cache


def execute_cpu_unit(args: dict[str, Any]) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r2.nine_contrast import (
        run_nine_contrast_pipeline,
    )

    with lexical_matrix_cache() as cache:
        result = run_nine_contrast_pipeline(
            features_by_iter=args["features_by_iter"],
            records=args["records"],
            texts=args["texts"],
            topics=args["topics"],
            lengths=args["lengths"],
            iterations=(int(args["iteration"]),),
            n_bootstrap=int(args["n_bootstrap"]),
            n_permutations=int(args["n_permutations"]),
            checkpoint_root=args["checkpoint_root"],
            resume_authorized=bool(args["resume_authorized"]),
            selected_iteration=int(args["selected_iteration"]),
            max_workers=1,
            contrasts=(str(args["contrast"]),),
        )
    result["parallel_backend"] = "ProcessPoolExecutor"
    result["lexical_matrix_cache"] = {"hits": cache.hits, "misses": cache.misses}
    return result
