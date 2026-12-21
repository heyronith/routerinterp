"""Write and seal failure artifacts without masking the original exception."""

from __future__ import annotations

import json
import traceback
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any


def seal_failure_artifacts(
    output_dir: Path,
    exc: BaseException,
    *,
    stage: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record a worker failure and seal the output directory.

    Errors raised while writing or sealing are recorded when possible and do
    not replace the worker exception.
    """
    output_dir = Path(output_dir)
    payload = payload or {}
    status: dict[str, Any] = {
        "failure_written": False,
        "seal_written": False,
        "errors": [],
    }
    failure = {
        "ok": False,
        "complete": False,
        "stage": stage,
        "campaign_id": payload.get("campaign_id"),
        "invocation_id": payload.get("invocation_id"),
        "run_id": payload.get("campaign_id") or payload.get("run_id"),
        "output_path": payload.get("output_path"),
        "execution_git_sha": payload.get("execution_git_sha"),
        "error": {"type": type(exc).__name__, "message": str(exc)},
        "traceback": "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        ),
    }
    try:
        failure_dir = output_dir / "failures"
        failure_dir.mkdir(parents=True, exist_ok=True)
        (failure_dir / "worker_failure.json").write_text(
            json.dumps(failure, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        status["failure_written"] = True
    except BaseException as write_exc:  # noqa: BLE001
        status["errors"].append(
            f"failure record: {type(write_exc).__name__}: {write_exc}"
        )
    try:
        from routerinterp.representations.ipr03_r4.benchmark import write_artifact_seal

        seal = write_artifact_seal(output_dir)
        status["seal_written"] = True
        status["sealed_files"] = seal.get("n_files")
    except BaseException as seal_exc:  # noqa: BLE001
        status["errors"].append(f"artifact seal: {type(seal_exc).__name__}: {seal_exc}")
    try:
        if str(output_dir).startswith("/models/"):
            from routerinterp.representations.ipr03_r5.campaign import persist_if_volume

            status["volume_committed"] = persist_if_volume(output_dir)
    except BaseException as commit_exc:  # noqa: BLE001
        status["errors"].append(
            f"volume commit: {type(commit_exc).__name__}: {commit_exc}"
        )
    return status


def stage_output_directory(stage: str, payload: dict[str, Any]) -> Path:
    if payload.get("output_dir"):
        return Path(str(payload["output_dir"]))
    from routerinterp.representations.ipr03_r5.campaign import campaign_output_path

    campaign_id = str(
        payload.get("campaign_id")
        or payload.get("run_id")
        or payload.get("invocation_id")
        or "unknown"
    )
    try:
        remote = campaign_output_path(stage, campaign_id)
    except Exception:  # noqa: BLE001
        remote = f"ipr03_r5_1/{stage}/unknown"
    if Path("/models").is_dir():
        return Path("/models") / remote
    return Path("/tmp") / remote


def sealed_stage_worker(
    stage: str,
) -> Callable[[Callable[..., dict[str, Any]]], Callable[..., dict[str, Any]]]:
    """Seal failure artifacts if a stage worker raises, then re-raise."""

    def decorate(
        function: Callable[..., dict[str, Any]],
    ) -> Callable[..., dict[str, Any]]:
        @wraps(function)
        def wrapped(payload: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            try:
                return function(payload, *args, **kwargs)
            except BaseException as exc:
                try:
                    seal_failure_artifacts(
                        stage_output_directory(stage, payload),
                        exc,
                        stage=stage,
                        payload=payload,
                    )
                except BaseException:  # noqa: BLE001
                    pass
                raise

        return wrapped

    return decorate
