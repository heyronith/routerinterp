"""Calibration integration helpers (T005-S2-B-R2; $0 until activated).

Supports the Modal entrypoint in ``modal_jobs.calibration_runtime``:
loader tuple contract, resource-equality enforcement, source attach plan,
failure/cancellation evidence persistence, and local import verification.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import load_approvals
from routerinterp.execution.budget import (
    PreflightError,
    ResourceSpec,
    function_kwargs_from_spec,
)
from routerinterp.execution.budget_types import repo_root
from routerinterp.models.calib_estimate import (
    CALIBRATION_RUN_ID,
    CALIBRATION_TASK_ID,
    PINNED_EXISTING_IMAGE_ID,
    l40s_calibration_spec,
    proposed_authorization_row,
)

EVIDENCE_DIR = Path("execution_records/t005s2b_r2")
AUTH_STATUS = "proposed"
ATTACHED_SOURCE_MODULES = ("routerinterp",)
LOADER_RETURNS = "(HuginnMinimal, meta)"
LOADER_UNPACK = "model, meta = load_huginn_from_artifact(...)"

CRITICAL_IMPORTS = (
    "routerinterp.fidelity.calibration",
    "routerinterp.fidelity.calibration_runtime",
    "routerinterp.fidelity.throughput",
    "routerinterp.fidelity.functional_reference",
    "routerinterp.runtime.load",
    "routerinterp.runtime.references",
    "routerinterp.models.calib_estimate",
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_evidence_dir(root: Path | None = None) -> Path:
    path = (root or repo_root()) / EVIDENCE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def authorized_resource_spec() -> ResourceSpec:
    """ResourceSpec matching the proposed authorization envelope exactly."""
    return l40s_calibration_spec()


def application_resource_spec() -> ResourceSpec:
    """Resources the Modal app will actually request (must equal authorized)."""
    return l40s_calibration_spec()


def approval_envelope_spec() -> ResourceSpec:
    """Load the proposed calibration approval and return its resource envelope."""
    matches = [
        r
        for r in load_approvals()
        if r.task_id == CALIBRATION_TASK_ID and r.run_id == CALIBRATION_RUN_ID
    ]
    if len(matches) != 1:
        raise PreflightError(
            f"expected exactly one approval for {CALIBRATION_TASK_ID}/"
            f"{CALIBRATION_RUN_ID}; found {len(matches)}"
        )
    return matches[0].resource_envelope()


def assert_authorized_equals_application(
    *,
    application_kwargs: dict[str, Any] | None = None,
) -> ResourceSpec:
    """Enforce equality: approval envelope == CALIB_SPEC == application kwargs.

    Raises ``PreflightError`` on any mismatch.
    """
    authorized = authorized_resource_spec()
    application = application_resource_spec()
    envelope = approval_envelope_spec()
    if authorized != application:
        raise PreflightError(
            f"authorized resources != application resources: "
            f"{authorized!r} vs {application!r}"
        )
    if envelope != application:
        raise PreflightError(
            f"approval envelope != application resources: "
            f"{envelope!r} vs {application!r}"
        )
    expected_kwargs = function_kwargs_from_spec(application)
    if application_kwargs is not None and application_kwargs != expected_kwargs:
        raise PreflightError(
            "application function kwargs drifted from authorized ResourceSpec"
        )
    return application


def loader_contract() -> dict[str, str]:
    return {
        "function": "routerinterp.runtime.load.load_huginn_from_artifact",
        "returns": LOADER_RETURNS,
        "unpacking": LOADER_UNPACK,
    }


def remote_import_check_plan() -> dict[str, Any]:
    """Plan for verifying remote import availability (no paid call here)."""
    return {
        "image_id": PINNED_EXISTING_IMAGE_ID,
        "attach_method": "Image.from_id + add_local_python_source",
        "modules": list(ATTACHED_SOURCE_MODULES),
        "imports_to_verify": list(CRITICAL_IMPORTS),
        "rebuild_dependencies": False,
        "paid_execution": False,
        "note": (
            "Remote import verification runs inside the activated calibration "
            "job after source attach; local verify_local_imports is the $0 proxy."
        ),
    }


def verify_local_imports() -> dict[str, Any]:
    """Verify calibration-critical modules import locally (proxy before remote)."""
    results: dict[str, bool] = {}
    errors: dict[str, str] = {}
    for name in CRITICAL_IMPORTS:
        try:
            __import__(name)
            results[name] = True
        except Exception as exc:  # noqa: BLE001 — collect all import failures
            results[name] = False
            errors[name] = f"{type(exc).__name__}: {exc}"
    return {
        "ok": all(results.values()),
        "results": results,
        "errors": errors,
        "rebuild_dependencies": False,
        "attach_plan": remote_import_check_plan(),
    }


def attach_current_source_to_existing_image(image: Any) -> Any:
    """Attach current ``routerinterp`` source without rebuilding pip/CUDA layers."""
    for mod in ATTACHED_SOURCE_MODULES:
        image = image.add_local_python_source(mod, copy=True)
    return image


def persist_failure_evidence(
    *,
    reason: str,
    detail: dict[str, Any] | None = None,
    root: Path | None = None,
    app_id: str | None = None,
    cancellation_evidence: dict[str, Any] | None = None,
) -> Path:
    """Persist failure evidence under the R2 evidence directory."""
    out = ensure_evidence_dir(root)
    payload = {
        "status": "failed",
        "reason": reason,
        "detail": detail or {},
        "app_id": app_id,
        "cancellation_evidence": cancellation_evidence,
        "written_at_utc": _utc_now(),
        "task_id": CALIBRATION_TASK_ID,
        "run_id": CALIBRATION_RUN_ID,
        "authorization_status": AUTH_STATUS,
        "paid_execution": False,
    }
    path = write_json(out / "failure.json", payload)
    write_json(
        out / "job_result.json",
        {
            "status": "failed",
            "reason": reason,
            "app_id": app_id,
            "written_at_utc": _utc_now(),
            "task_id": CALIBRATION_TASK_ID,
            "run_id": CALIBRATION_RUN_ID,
        },
    )
    return path


def persist_cancellation_evidence(
    *,
    reason: str,
    detail: dict[str, Any] | None = None,
    root: Path | None = None,
    app_id: str | None = None,
    stop_result: dict[str, Any] | None = None,
) -> Path:
    """Persist cancellation evidence under the R2 evidence directory."""
    out = ensure_evidence_dir(root)
    payload = {
        "status": "cancelled",
        "reason": reason,
        "detail": detail or {},
        "app_id": app_id,
        "stop_result": stop_result,
        "written_at_utc": _utc_now(),
        "task_id": CALIBRATION_TASK_ID,
        "run_id": CALIBRATION_RUN_ID,
        "authorization_status": AUTH_STATUS,
        "paid_execution": False,
    }
    path = write_json(out / "cancellation.json", payload)
    write_json(
        out / "job_result.json",
        {
            "status": "cancelled",
            "reason": reason,
            "app_id": app_id,
            "written_at_utc": _utc_now(),
            "task_id": CALIBRATION_TASK_ID,
            "run_id": CALIBRATION_RUN_ID,
        },
    )
    return path


def execute_calibration_job_core(
    artifact: str | Path,
    *,
    device: Any,
    dtype: Any,
    model_source: str,
    loader: Any | None = None,
    sequence_lengths: tuple[int, ...] | None = None,
    repeats: int = 3,
    warmup: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Shared calibration job core: unpack loader tuple, then measure.

    ``loader`` defaults to ``load_huginn_from_artifact`` and must return
    ``(HuginnMinimal, meta)``. Integration tests inject a fixture loader.
    """
    from routerinterp.fidelity.calibration import run_calibration_body
    from routerinterp.fidelity.functional_reference import (
        numerical_reference_limitations,
    )
    from routerinterp.fidelity.throughput import SEQUENCE_LENGTHS
    from routerinterp.runtime.load import load_huginn_from_artifact

    load_fn = loader if loader is not None else load_huginn_from_artifact
    loaded = load_fn(artifact, device=device, dtype=dtype)
    if not isinstance(loaded, tuple) or len(loaded) != 2:
        raise TypeError(f"loader must return (model, meta) tuple; got {type(loaded)!r}")
    model, meta = loaded
    model.eval()
    body = run_calibration_body(
        model,
        model_source=model_source,
        load_meta={
            **(meta if isinstance(meta, dict) else {"meta": meta}),
            "tuple_unpacked": True,
            "loader": getattr(load_fn, "__name__", "loader"),
        },
        sequence_lengths=sequence_lengths or SEQUENCE_LENGTHS,
        repeats=repeats,
        warmup=warmup,
        seed=seed,
        device=device,
    )
    return {
        **body,
        "status": "ok",
        "tuple_unpacked": True,
        "loader_return_type": "tuple",
        "loader_contract": loader_contract(),
        "numerical_reference_limitations": numerical_reference_limitations(),
        "claims_pretrained_fidelity": False,
    }


def write_proposed_authorization_bundle(root: Path | None = None) -> dict[str, Path]:
    """Write proposed-authorization / equality / import evidence (no spend)."""
    from routerinterp.fidelity.functional_reference import (
        numerical_reference_limitations,
    )

    out = ensure_evidence_dir(root)
    # Import CALIB_KWARGS lazily to avoid circular imports at module load.
    from modal_jobs.calibration_runtime import CALIB_KWARGS

    spec = assert_authorized_equals_application(application_kwargs=CALIB_KWARGS)
    imports = verify_local_imports()
    auth = {**proposed_authorization_row(), "status": AUTH_STATUS, "activated": False}
    paths = {
        "authorization": write_json(
            out / "authorization.json",
            {
                **auth,
                "written_at_utc": _utc_now(),
                "baseline_note": (
                    "T005-S2-B-R2 keeps calibration authorization proposed"
                ),
                "resource_spec": spec.__dict__,
                "resource_equality_enforced": True,
                "image_id": PINNED_EXISTING_IMAGE_ID,
                "image_attach": remote_import_check_plan(),
                "local_import_check": imports,
                "loader_contract": loader_contract(),
                "paid_execution": False,
                "no_T006": True,
            },
        ),
        "resource_equality": write_json(
            out / "resource_equality.json",
            {
                "authorized": authorized_resource_spec().__dict__,
                "application": application_resource_spec().__dict__,
                "approval_envelope": approval_envelope_spec().__dict__,
                "application_kwargs": dict(CALIB_KWARGS),
                "kwargs_from_spec": function_kwargs_from_spec(spec),
                "equal": True,
                "written_at_utc": _utc_now(),
            },
        ),
        "import_check": write_json(out / "import_check.json", imports),
        "limitations": write_json(
            out / "numerical_reference_limitations.json",
            {"limitations": numerical_reference_limitations()},
        ),
        "loader_contract": write_json(out / "loader_contract.json", loader_contract()),
    }
    write_json(
        out / "job_result.json",
        {
            "status": "proposed_only",
            "activate": False,
            "authorization_status": AUTH_STATUS,
            "paid_execution": False,
            "written_at_utc": _utc_now(),
            "paths": {k: str(v) for k, v in paths.items()},
        },
    )
    return paths
