"""Engineering acceptance from verified final P2-F1/P2-F2 artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError
from routerinterp.representations.ipr03_r2.gpu_worker import (
    validate_complete_p2_workload,
)
from routerinterp.representations.ipr03_r5.lifecycle import (
    verify_retrieved_stage_artifacts,
)


def evaluate_final_engineering_gates(
    artifact_dir: Path,
    *,
    campaign_id: str,
    invocation_id: str,
    remote_volume_path: str,
) -> dict[str, Any]:
    artifact_dir = Path(artifact_dir)
    verification = verify_retrieved_stage_artifacts(
        artifact_dir,
        run_id=invocation_id,
        remote_volume_path=remote_volume_path,
        campaign_id=campaign_id,
    )
    if not verification.get("ok"):
        raise PreflightError("final engineering artifacts failed verification")
    resolved = Path(verification["resolved_directory"])
    progress = resolved / "chunk_progress.json"
    engineering = resolved / "engineering.json"
    summary_path = resolved / "summary.json"
    if progress.is_file() and not engineering.is_file():
        raise PreflightError(
            "partial engineering chunks are not final scientific gate results"
        )
    if not engineering.is_file() or not summary_path.is_file():
        raise PreflightError("final engineering artifacts are missing")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    result = json.loads(engineering.read_text(encoding="utf-8"))
    if result.get("complete") is False or summary.get("complete") is False:
        raise PreflightError(
            "partial engineering chunks are not final scientific gate results"
        )
    validation = validate_complete_p2_workload(result)
    return {
        "ok": True,
        "scientific_gates_passed": True,
        "artifact_verification": {
            "ok": True,
            "seal_verified": verification.get("seal_verified"),
            "resolved_directory": str(resolved),
        },
        "p2_validation": validation,
        "partial_chunk_accepted_as_final": False,
    }
