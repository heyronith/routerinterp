"""Derive T008 execution flags from verified runtime context."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routerinterp.instrumentation.geometry import is_cpu_fixture_model
from routerinterp.runtime.huginn import HuginnMinimal


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def verified_pretrained_t008_execution(
    summary_path: Path | None = None,
) -> dict[str, Any]:
    """Read archived T008-B evidence. Does not rewrite historical artifacts."""
    path = summary_path or (
        _repo_root() / "execution_records" / "t008_b" / "execution_summary.json"
    )
    rel = "execution_records/t008_b/execution_summary.json"
    if summary_path is not None:
        try:
            rel = str(path.resolve().relative_to(_repo_root()))
        except ValueError:
            rel = path.name
    if not path.is_file():
        return {
            "ok": False,
            "pretrained_t008_validation_executed": False,
            "reason": "t008_b_execution_summary_missing",
            "path": rel,
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    executed = bool(
        data.get("ok")
        and data.get("gpu_ok")
        and data.get("cpu_preflight_ok")
        and data.get("termination_verified")
        and data.get("task_id") == "T008-B"
    )
    return {
        "ok": executed,
        "pretrained_t008_validation_executed": executed,
        "gpu_app_id": data.get("gpu_app_id"),
        "gpu_git_commit_sha": data.get("gpu_git_commit_sha"),
        "path": rel,
        "reason": "verified_t008_b_summary" if executed else "t008_b_summary_not_ok",
    }


def execution_flags_for_model(
    model: HuginnMinimal | None,
    *,
    executed: bool,
) -> dict[str, bool]:
    """CPU-fixture vs pretrained flags for a completed control execution."""
    if model is None:
        verified = verified_pretrained_t008_execution()
        return {
            "cpu_fixture_executed": False,
            "pretrained_t008_validation_executed": bool(
                verified["pretrained_t008_validation_executed"]
            ),
        }
    fixture = is_cpu_fixture_model(model)
    return {
        "cpu_fixture_executed": bool(executed and fixture),
        "pretrained_t008_validation_executed": bool(executed and not fixture),
    }
