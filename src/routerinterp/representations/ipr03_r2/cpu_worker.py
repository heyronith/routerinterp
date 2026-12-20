"""CPU analysis worker — R4 production path (integrity, parallel, mandatory F-N2)."""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r1.infrastructure import (
    load_checkpoint_manifest,
    project_runtime,
    write_chunk_checkpoint,
)
from routerinterp.representations.ipr03_r2.authorization import cpu_analysis_permitted
from routerinterp.representations.ipr03_r2.cost_model import (
    estimate_cpu_analysis_cost_for_workload,
)
from routerinterp.representations.ipr03_r2.nine_contrast import (
    freeze_direction_exports,
    run_nine_contrast_pipeline,
)
from routerinterp.representations.ipr03_r2.spec import TASK_ID
from routerinterp.representations.ipr03_r3.spec import REQUIRED_CONTRASTS
from routerinterp.representations.ipr03_r4.chunking import build_chunk_plan
from routerinterp.representations.ipr03_r4.integrity import (  # noqa: F401 — test/API re-export
    verify_input_integrity,
)
from routerinterp.representations.ipr03_r4.locks import (
    build_artifact_lock,
    enforce_methodology_lock,
    write_artifact_lock,
)
from routerinterp.representations.ipr03_r4.natural_contrasts import (
    compute_natural_contrasts,
)
from routerinterp.representations.ipr03_r4.spec import (
    DEFAULT_MAX_WORKERS,
    N_BOOTSTRAP_DEFAULT,
    N_PERMUTATIONS_DEFAULT,
)
from routerinterp.representations.t011_r1.spec import N_BOOTSTRAP


def _merge_pipeline_chunks(parts: list[dict[str, Any]]) -> dict[str, Any]:
    if not parts:
        raise PreflightError("CPU analysis produced no chunk outputs")
    merged = dict(parts[0])
    contrasts: dict[str, Any] = {}
    iterations: set[int] = set()
    for part in parts:
        for contrast, by_iter in (part.get("contrasts") or {}).items():
            contrasts.setdefault(contrast, {}).update(by_iter)
        iterations.update(int(x) for x in part.get("iterations") or [])
    merged["contrasts"] = contrasts
    merged["iterations"] = sorted(iterations)
    from routerinterp.representations.ipr03_r1.analysis_cpu import (
        apply_claim_narrowing,
        direction_cosine_matrix,
    )

    sel = str(merged.get("selected_iteration"))
    directions: dict[str, np.ndarray] = {}
    for construct, contrast in (
        ("desperation", "desperation_versus_other_affect"),
        ("relaxation", "relaxation_versus_other_affect"),
        ("calmness", "calmness_versus_other_affect"),
        ("frustration", "frustration_versus_other_affect"),
        ("anxiety", "anxiety_versus_other_affect"),
        ("fear", "fear_versus_other_affect"),
    ):
        block = contrasts.get(contrast, {}).get(sel)
        if block and block.get("ok"):
            directions[construct] = np.asarray(
                block["residualized_direction"]["steering_vector"], dtype=np.float64
            )
    cosine_mat = (
        direction_cosine_matrix(directions)
        if directions
        else {"ok": True, "matrix": {}, "secondary_t013_target": None}
    )
    secondary = cosine_mat.get("secondary_t013_target")
    if secondary and "desperation" in directions and "relaxation" in directions:
        d = directions["desperation"]
        r = directions["relaxation"]
        orth = d - float(np.dot(d, r)) * r
        nrm = float(np.linalg.norm(orth))
        if nrm > 0:
            orth = orth / nrm
        cosine_mat["secondary_t013_target"] = {
            **secondary,
            "vector": orth.tolist(),
            "norm": nrm,
        }

    def _pick(contrast: str) -> dict[str, Any]:
        block = contrasts.get(contrast, {}).get(sel) or {}
        resid = block.get("residualized_direction") or {}
        return {
            "meets_ac12_ci_rule": resid.get("meets_ac12_ci_rule"),
            "permutation_p": resid.get("permutation_p", 1.0),
        }

    merged["claim_narrowing"] = apply_claim_narrowing(
        residualized_results={
            "relaxation_versus_calmness": _pick("relaxation_versus_calmness"),
            "desperation_versus_frustration": _pick("desperation_versus_frustration"),
            "desperation_versus_anxiety": _pick("desperation_versus_anxiety"),
        }
    )
    merged["direction_cosine_matrix"] = cosine_mat
    merged["parallel_execution"] = bool(
        any(part.get("parallel_execution") for part in parts)
    )
    return merged


def cpu_analysis_worker(
    payload: dict[str, Any],
    *,
    fixture_inputs: bool = False,
) -> dict[str, Any]:
    output_dir = Path(str(payload.get("output_dir") or "/tmp/ipr03_r4_cpu"))
    output_dir.mkdir(parents=True, exist_ok=True)
    failure_dir = output_dir / "failures"
    try:
        if not cpu_analysis_permitted():
            raise PreflightError(
                "IPR-03 CPU analysis worker refused: authorization flags not set"
            )
        if payload.get("natural_contrast_summaries") is not None:
            raise PreflightError(
                "refusing caller-supplied natural_contrast_summaries; "
                "natural contrasts are computed from authenticated traces"
            )
        if (
            "require_runtime_gate" in payload
            and payload.get("require_runtime_gate") is False
        ):
            raise PreflightError("production runtime gate cannot be disabled")
        integrity = verify_input_integrity(payload, fixture_inputs=fixture_inputs)
        lock_path = payload.get("fn2_lock_path")
        if not lock_path:
            raise PreflightError("F-N2 methodology lock path is mandatory")
        lock_enforce = enforce_methodology_lock(Path(str(lock_path)))

        features_by_iter = {
            int(k): np.asarray(v, dtype=np.float64)
            for k, v in payload["features_by_iter"].items()
        }
        lengths = payload.get("lengths")
        lengths_arr = (
            np.asarray(lengths, dtype=np.float64) if lengths is not None else None
        )
        n_perm = int(payload.get("n_permutations") or N_PERMUTATIONS_DEFAULT)
        if payload.get("n_bootstrap") is None:
            n_boot = int(N_BOOTSTRAP)
        else:
            n_boot = int(payload["n_bootstrap"])
        # Default pin identity (AT5d)
        if payload.get("n_bootstrap") is None:
            assert n_boot == N_BOOTSTRAP or n_boot == N_BOOTSTRAP_DEFAULT
        if not fixture_inputs:
            if n_boot != int(N_BOOTSTRAP_DEFAULT):
                raise PreflightError(
                    f"production bootstrap count {n_boot} != {N_BOOTSTRAP_DEFAULT}"
                )
            if n_perm < int(N_PERMUTATIONS_DEFAULT):
                raise PreflightError(
                    f"production permutation count {n_perm} < {N_PERMUTATIONS_DEFAULT}"
                )

        selected_iteration = payload.get("selected_iteration")
        if selected_iteration is None:
            raise PreflightError("selected_iteration is required")
        selected_iteration = int(selected_iteration)

        checkpoint_root = output_dir / "checkpoints"
        resume = bool(payload.get("resume_authorized"))
        max_workers = int(payload.get("max_workers") or DEFAULT_MAX_WORKERS)

        measured_nested = payload.get("measured_seconds_per_nested_unit")
        measured_perm = payload.get("measured_seconds_per_perm")
        if measured_nested is None or measured_perm is None:
            raise PreflightError(
                "runtime gate requires measured_seconds_per_nested_unit and "
                "measured_seconds_per_perm from target-hardware benchmark "
                "(no fixture bypass)"
            )
        cost = estimate_cpu_analysis_cost_for_workload(
            n_contrasts=len(REQUIRED_CONTRASTS),
            n_iterations=len(features_by_iter),
            n_permutations=n_perm,
            n_bootstrap=n_boot,
            n_records=integrity["n_records"],
            measured_seconds_per_nested_unit=measured_nested,
            measured_seconds_per_perm=measured_perm,
            parallel_workers=max_workers if max_workers > 1 else 1,
        )
        timeout = float(payload.get("timeout_seconds") or 7200.0)
        proj = project_runtime(
            seconds_per_unit=1.0,
            n_units=int(max(1, round(float(cost["projected_wall_seconds"])))),
            timeout_seconds=timeout,
        )
        unit_ids = [
            f"{contrast}__iter_{it}"
            for contrast in REQUIRED_CONTRASTS
            for it in sorted(features_by_iter)
        ]
        chunk_plan = build_chunk_plan(
            unit_ids=unit_ids,
            projected_seconds=float(cost["projected_wall_seconds"]) * max_workers,
            timeout_seconds=timeout,
            requested_plan=payload.get("chunk_plan"),
        )
        # Each bounded chunk is executed through the checkpointed pipeline.
        # A chunk that would exceed the limit is rejected by build_chunk_plan.
        assigned_chunk = payload.get("assigned_chunk")
        if not proj["ok"] and assigned_chunk is None:
            raise PreflightError(
                "runtime projection exceeds 50% timeout for one invocation: "
                f"{proj}; execute bounded chunks as separate assigned invocations"
            )
        if assigned_chunk is not None:
            selected = [
                chunk
                for chunk in chunk_plan["chunks"]
                if chunk["chunk_id"] == str(assigned_chunk)
            ]
            if len(selected) != 1:
                raise PreflightError(
                    f"assigned chunk {assigned_chunk!r} is not in plan"
                )
            chunk_plan = {
                **chunk_plan,
                "chunks": selected,
                "assigned_chunk": assigned_chunk,
            }

        write_chunk_checkpoint(
            checkpoint_root,
            chunk_id="__start__",
            payload={"ok": True, "integrity": integrity, "cost": cost},
        )
        from concurrent.futures import ThreadPoolExecutor

        chunk_outputs: list[dict[str, Any]] = []
        executed = 0

        def _unit(uid: str, allow_resume: bool) -> dict[str, Any]:
            contrast, it_text = uid.rsplit("__iter_", 1)
            return run_nine_contrast_pipeline(
                features_by_iter=features_by_iter,
                records=list(payload["records"]),
                texts=list(payload["texts"]),
                topics=list(payload["topics"]),
                lengths=lengths_arr,
                iterations=(int(it_text),),
                n_bootstrap=n_boot,
                n_permutations=n_perm,
                checkpoint_root=checkpoint_root,
                resume_authorized=allow_resume,
                selected_iteration=selected_iteration,
                max_workers=1,
                contrasts=(contrast,),
            )

        for chunk in chunk_plan["chunks"]:
            allow_resume = resume or executed > 0
            workers = max(1, min(max_workers, len(chunk["unit_ids"])))
            if workers == 1:
                outputs = [_unit(uid, allow_resume) for uid in chunk["unit_ids"]]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    outputs = list(
                        pool.map(lambda uid: _unit(uid, True), chunk["unit_ids"])
                    )
                for out in outputs:
                    out["parallel_execution"] = True
            chunk_outputs.extend(outputs)
            executed += len(outputs)
            (checkpoint_root / f"execution_{chunk['chunk_id']}.json").write_text(
                json.dumps(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "unit_ids": chunk["unit_ids"],
                        "projected_seconds": chunk["projected_seconds"],
                        "completed": True,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        pipeline = _merge_pipeline_chunks(chunk_outputs)
        if not (pipeline.get("session_provenance") or {}).get("eligible", False):
            raise PreflightError("session provenance is ineligible for analysis")
        for contrast, by_iter in (pipeline.get("contrasts") or {}).items():
            for it, block in by_iter.items():
                if block.get("reason") == "session_provenance_ineligible":
                    raise PreflightError(
                        f"session provenance ineligible for {contrast} iteration {it}"
                    )
        first_iter = sorted(features_by_iter)[0]
        frozen = freeze_direction_exports(
            pipeline,
            output_dir=output_dir / "directions",
            lexical_features=features_by_iter[first_iter],
            lexical_texts=list(payload["texts"]),
            lexical_labels=None,
            records=list(payload["records"]),
        )
        natural = compute_natural_contrasts(
            list(payload["records"]),
            list(payload["texts"]),
            fixture_inputs=fixture_inputs,
            trace_dir=payload.get("routing_trace_dir"),
        )
        artifact = build_artifact_lock(
            methodology_lock_sha256=lock_enforce["lock_sha256"],
            direction_exports=frozen,
            lexical_ensembles=frozen.get("lexical_controls") or {},
            natural_contrast_summaries=natural,
        )
        write_artifact_lock(output_dir / "artifact_lock.json", artifact)

        summary = {
            "ok": True,
            "task": TASK_ID,
            "integrity": integrity,
            "runtime_projection": proj,
            "cost_estimate": cost,
            "n_contrasts": len(pipeline.get("contrasts") or {}),
            "n_bootstrap": n_boot,
            "selected_iteration": selected_iteration,
            "max_workers": max_workers,
            "chunk_plan": chunk_plan,
            "natural_contrasts": natural,
            "claim_narrowing": pipeline.get("claim_narrowing"),
            "direction_exports": frozen,
            "artifact_lock_sha256": artifact["artifact_lock_sha256"],
            "methodology_lock_sha256": lock_enforce["lock_sha256"],
            "checkpoint_manifest": load_checkpoint_manifest(checkpoint_root),
            "termination_checked": False,
            "verified_termination": False,
            "note": "verified_termination requires launcher stop_and_verify",
        }
        (output_dir / "pipeline.json").write_text(
            json.dumps(pipeline, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        return summary
    except Exception as exc:  # noqa: BLE001
        failure_dir.mkdir(parents=True, exist_ok=True)
        evidence = {
            "ok": False,
            "task": TASK_ID,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "traceback": traceback.format_exc(),
        }
        (failure_dir / "worker_failure.json").write_text(
            json.dumps(evidence, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        raise
