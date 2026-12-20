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
from routerinterp.representations.ipr03_r4.integrity import (  # noqa: F401 — test/API re-export
    verify_input_integrity,
)
from routerinterp.representations.ipr03_r4.locks import (
    build_artifact_lock,
    enforce_methodology_lock,
    write_artifact_lock,
)
from routerinterp.representations.ipr03_r4.spec import (
    DEFAULT_MAX_WORKERS,
    N_BOOTSTRAP_DEFAULT,
    N_PERMUTATIONS_DEFAULT,
)
from routerinterp.representations.t011_r1.spec import N_BOOTSTRAP


def cpu_analysis_worker(payload: dict[str, Any]) -> dict[str, Any]:
    output_dir = Path(str(payload.get("output_dir") or "/tmp/ipr03_r4_cpu"))
    output_dir.mkdir(parents=True, exist_ok=True)
    failure_dir = output_dir / "failures"
    try:
        if not cpu_analysis_permitted():
            raise PreflightError(
                "IPR-03 CPU analysis worker refused: authorization flags not set"
            )
        integrity = verify_input_integrity(payload)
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

        selected_iteration = payload.get("selected_iteration")
        if selected_iteration is None:
            raise PreflightError("selected_iteration is required")
        selected_iteration = int(selected_iteration)

        checkpoint_root = output_dir / "checkpoints"
        resume = bool(payload.get("resume_authorized"))
        max_workers = int(payload.get("max_workers") or DEFAULT_MAX_WORKERS)

        measured_nested = payload.get("measured_seconds_per_nested_unit")
        measured_perm = payload.get("measured_seconds_per_perm")
        if payload.get("require_runtime_gate", True):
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
        if payload.get("require_runtime_gate", True) and not proj["ok"]:
            raise PreflightError(f"runtime projection exceeds 50% timeout: {proj}")

        write_chunk_checkpoint(
            checkpoint_root,
            chunk_id="__start__",
            payload={"ok": True, "integrity": integrity, "cost": cost},
        )
        pipeline = run_nine_contrast_pipeline(
            features_by_iter=features_by_iter,
            records=list(payload["records"]),
            texts=list(payload["texts"]),
            topics=list(payload["topics"]),
            lengths=lengths_arr,
            iterations=tuple(sorted(features_by_iter)),
            n_bootstrap=n_boot,
            n_permutations=n_perm,
            checkpoint_root=checkpoint_root,
            resume_authorized=resume,
            selected_iteration=selected_iteration,
            max_workers=max_workers,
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
        artifact = build_artifact_lock(
            methodology_lock_sha256=lock_enforce["lock_sha256"],
            direction_exports=frozen,
            lexical_ensembles=frozen.get("lexical_controls") or {},
            natural_contrast_summaries=payload.get("natural_contrast_summaries"),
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
