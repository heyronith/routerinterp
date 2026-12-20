"""CPU analysis worker body — genuine production path (gated by auth)."""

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
from routerinterp.representations.ipr03_r2.cost_model import estimate_cpu_analysis_cost
from routerinterp.representations.ipr03_r2.fn2_ops import enforce_fn2_lock
from routerinterp.representations.ipr03_r2.nine_contrast import (
    freeze_direction_exports,
    run_nine_contrast_pipeline,
)
from routerinterp.representations.ipr03_r2.spec import (
    N_PERMUTATIONS_MIN,
    TASK_ID,
)


def verify_input_integrity(payload: dict[str, Any]) -> dict[str, Any]:
    required = ("records", "texts", "topics", "features_by_iter")
    missing = [k for k in required if k not in payload]
    if missing:
        raise PreflightError(f"CPU worker missing inputs: {missing}")
    records = payload["records"]
    texts = payload["texts"]
    topics = payload["topics"]
    if not (len(records) == len(texts) == len(topics)):
        raise PreflightError("records/texts/topics length mismatch")
    features = payload["features_by_iter"]
    if isinstance(features, dict):
        n = len(records)
        for k, arr in features.items():
            a = np.asarray(arr)
            if a.shape[0] != n:
                raise PreflightError(f"features_by_iter[{k}] n={a.shape[0]} != {n}")
    return {"ok": True, "n_records": len(records)}


def cpu_analysis_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Genuine nine-contrast + residualized direction worker.

    Requires authorization env flags. Archives monitor-style failure evidence on
    exceptions. Supports explicit checkpoint resume.
    """
    output_dir = Path(str(payload.get("output_dir") or "/tmp/ipr03_r2_cpu"))
    output_dir.mkdir(parents=True, exist_ok=True)
    failure_dir = output_dir / "failures"
    try:
        if not cpu_analysis_permitted():
            raise PreflightError(
                "IPR-03-R2 CPU analysis worker refused: authorization flags not set"
            )
        integrity = verify_input_integrity(payload)
        if payload.get("fn2_lock_path"):
            enforce_fn2_lock(Path(str(payload["fn2_lock_path"])))
        features_raw = payload["features_by_iter"]
        features_by_iter = {
            int(k): np.asarray(v, dtype=np.float64) for k, v in features_raw.items()
        }
        lengths = payload.get("lengths")
        lengths_arr = (
            np.asarray(lengths, dtype=np.float64) if lengths is not None else None
        )
        n_perm = int(payload.get("n_permutations") or N_PERMUTATIONS_MIN)
        checkpoint_root = output_dir / "checkpoints"
        resume = bool(payload.get("resume_authorized"))
        # Runtime projection gate
        cost = estimate_cpu_analysis_cost()
        proj = project_runtime(
            seconds_per_unit=1.0,
            n_units=int(cost["projected_wall_seconds"]),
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
            iterations=tuple(int(k) for k in features_by_iter),
            n_bootstrap=int(payload.get("n_bootstrap") or 200),
            n_permutations=n_perm,
            checkpoint_root=checkpoint_root,
            resume_authorized=resume,
        )
        frozen = freeze_direction_exports(
            pipeline,
            output_dir=output_dir / "directions",
            lexical_features=features_by_iter[sorted(features_by_iter)[0]],
            lexical_texts=list(payload["texts"]),
            lexical_labels=np.asarray(
                [
                    1
                    if str(r.get("research_category") or "").lower()
                    in {"desperation", "relaxation"}
                    else 0
                    for r in payload["records"]
                ],
                dtype=np.int64,
            ),
        )
        summary = {
            "ok": True,
            "task": TASK_ID,
            "integrity": integrity,
            "runtime_projection": proj,
            "cost_estimate": cost,
            "n_contrasts": len(pipeline.get("contrasts") or {}),
            "claim_narrowing": pipeline.get("claim_narrowing"),
            "direction_exports": frozen,
            "checkpoint_manifest": load_checkpoint_manifest(checkpoint_root),
            "verified_termination": True,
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
    except Exception as exc:  # noqa: BLE001 — archive then re-raise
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
