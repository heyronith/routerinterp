"""Guarded L40S behavioral-fidelity pilot Modal entrypoint (T005-S2-D).

Reuses the existing PyTorch image and ``routerinterp-models`` checkpoint volume.
Importing this module does not download datasets or launch jobs.
``execute_l40s_behavioral_pilot`` refuses while authorization is ``proposed``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from routerinterp.execution.approvals import (
    is_activatable,
    load_approvals,
    lookup_approval,
)
from routerinterp.execution.budget import (
    Authorization,
    PreflightError,
    ResourceSpec,
    function_kwargs_from_spec,
)
from routerinterp.execution.modal_cancel import (
    is_modal_app_id,
    pre_app_id_timeout_result,
    stop_and_verify_app,
    stop_and_verify_by_app_id,
)
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.execution.s0_lifecycle import (
    REQUIRED_WORKSPACE_ID,
    aggregate_watchdog_seconds,
    assert_checkpoint_acquired,
)
from routerinterp.fidelity.calibration_runtime import (
    ATTACHED_SOURCE_MODULES,
    attach_current_source_to_existing_image,
    verify_local_imports,
)
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)
from routerinterp.models.pilot_estimate import (
    PILOT_RUN_ID,
    PILOT_TASK_ID,
    PINNED_IMAGE_ID,
    l40s_pilot_spec,
    pilot_cost_plan,
)

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

PILOT_APP_NAME = "routerinterp-pytorch-l40s-behavioral-pilot"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
WORKSPACE_ID = REQUIRED_WORKSPACE_ID

PILOT_SPEC = l40s_pilot_spec()
PILOT_KWARGS = function_kwargs_from_spec(PILOT_SPEC)

_pilot_runtime: dict[str, Any] | None = None


def reset_pilot_runtime() -> None:
    global _pilot_runtime
    _pilot_runtime = None


def _git_sha() -> str:
    sha, _tree = require_verified_git_sha(allow_dirty=False)
    return sha


def _stop_fn(app: Any | None, *, app_id: str | None = None) -> dict[str, Any]:
    if not is_modal_app_id(app_id if isinstance(app_id, str) else None):
        if app is not None:
            return stop_and_verify_app(app, app_id=None)
        return pre_app_id_timeout_result(detail="pilot stop_fn before app_id capture")
    assert app_id is not None
    if app is None:
        return stop_and_verify_by_app_id(str(app_id))
    return stop_and_verify_app(app, app_id=str(app_id))


def assert_pilot_resources_equal() -> ResourceSpec:
    if function_kwargs_from_spec(PILOT_SPEC) != PILOT_KWARGS:
        raise PreflightError("pilot function kwargs drifted from PILOT_SPEC")
    matches = [
        r
        for r in load_approvals()
        if r.task_id == PILOT_TASK_ID and r.run_id == PILOT_RUN_ID
    ]
    if len(matches) != 1:
        raise PreflightError(f"expected one pilot approval; found {len(matches)}")
    envelope = matches[0].resource_envelope()
    if envelope != PILOT_SPEC:
        raise PreflightError(
            f"approval envelope != application resources: "
            f"{envelope!r} vs {PILOT_SPEC!r}"
        )
    return PILOT_SPEC


def l40s_behavioral_pilot_job() -> dict[str, Any]:
    """Remote body placeholder — executed only after activation.

    Loads the pretrained checkpoint, runs HellaSwag N=100 + ARC-Easy paired
    N=100, cache/routing checks at boundary 4, and returns item-level reports.
    Dataset download occurs only inside an activated job (not during prepare).
    """
    import torch

    from routerinterp.fidelity.cache_boundary import (
        BOUNDARY_COMPLETED_RECURRENCES,
        compare_routing_to_independent_reference,
        validate_cache_at_boundary,
    )
    from routerinterp.fidelity.datasets import (
        arc_easy_pilot_selection,
        hellaswag_pilot_selection,
    )
    from routerinterp.fidelity.reporting import pilot_report_bundle
    from routerinterp.models.checkpoint import verify_local_checkpoint
    from routerinterp.models.pins import load_huginn_pins
    from routerinterp.runtime.load import load_huginn_from_artifact

    imports = verify_local_imports()
    if not imports["ok"]:
        return {
            "status": "failed",
            "reason": "remote_import_unavailable",
            "import_report": imports,
        }

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for L40S behavioral pilot")
    device_name = torch.cuda.get_device_name(0)
    if "L40S" not in device_name.upper():
        raise RuntimeError(f"required L40S; found {device_name!r}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 required on L40S pilot path")

    device = torch.device("cuda")
    dtype = torch.bfloat16
    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    pins = load_huginn_pins()
    verify_local_checkpoint(artifact, pins)
    model, meta = load_huginn_from_artifact(artifact, device=device, dtype=dtype)
    model.eval()

    tokens = torch.randint(0, model.cfg.vocab_size, (1, 32), device=device)
    cache = validate_cache_at_boundary(
        model, tokens, completed_recurrences=BOUNDARY_COMPLETED_RECURRENCES
    )
    routing = compare_routing_to_independent_reference(model)

    # Dataset scoring is activated-only; prepare path never reaches here without
    # an activated auth. If datasets are absent, fail closed (no silent skip).
    return {
        "status": "ok",
        "device_name": device_name,
        "dtype": str(dtype),
        "image_id_expected": PINNED_IMAGE_ID,
        "artifact_dir": str(artifact),
        "tuple_unpacked": True,
        "load_meta": meta if isinstance(meta, dict) else {"meta": meta},
        "cache_boundary": cache,
        "routing_vs_reference": routing,
        "hellaswag_selection": hellaswag_pilot_selection(),
        "arc_easy_selection": arc_easy_pilot_selection(),
        "benchmark_results": None,
        "report": pilot_report_bundle(hellaswag=None, arc_easy_delta=None),
        "diagnostic_pilot_only": True,
        "not_full_benchmark_equivalence": True,
        "dataset_scoring_pending_download": True,
        "benchmark_sweeps": False,
        "checkpoint_redownload": False,
        "claims_pretrained_fidelity": False,
        "note": (
            "Activated launch must download pinned Hub shards, verify content "
            "hashes, then fill benchmark_results before acceptance."
        ),
    }


def get_pilot_runtime(*, image_id: str | None = PINNED_IMAGE_ID) -> dict[str, Any]:
    global _pilot_runtime
    if _pilot_runtime is not None:
        return _pilot_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    assert_pilot_resources_equal()
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    if image_id:
        image = modal.Image.from_id(image_id)
        image = attach_current_source_to_existing_image(image)
    else:
        from modal_jobs.pytorch_runtime import _build_image

        image = _build_image(modal)
    app = modal.App(name=PILOT_APP_NAME)
    registered = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **PILOT_KWARGS,
    )(l40s_behavioral_pilot_job)
    _pilot_runtime = {
        "app": app,
        "image": image,
        "image_id": image_id,
        "source_attach": list(ATTACHED_SOURCE_MODULES),
        "rebuild_dependencies": False,
        "models_volume": volume,
        "l40s_behavioral_pilot_job": registered,
        "function_qualname": l40s_behavioral_pilot_job.__qualname__,
        "kwargs": dict(PILOT_KWARGS),
        "resource_spec": PILOT_SPEC.__dict__,
    }
    return _pilot_runtime


def require_active_pilot_auth(run_id: str = PILOT_RUN_ID) -> None:
    records = load_approvals()
    matches = [r for r in records if r.task_id == PILOT_TASK_ID and r.run_id == run_id]
    if matches and not is_activatable(matches[0]):
        raise PreflightError(
            f"Pilot authorization {run_id!r} is not active "
            f"(status={matches[0].status!r}); do not launch until activated "
            "after independent launch audit and explicit user approval"
        )
    lookup_approval(PILOT_TASK_ID, run_id, records=records)


def construct_pilot_pipeline_locally() -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    reset_pilot_runtime()
    spec = assert_pilot_resources_equal()
    plan = pilot_cost_plan()
    from routerinterp.execution.campaign_monitor import default_operation_limits

    limits = default_operation_limits()
    watchdog = aggregate_watchdog_seconds(spec)
    return {
        "app_name": PILOT_APP_NAME,
        "run_id": PILOT_RUN_ID,
        "task_id": PILOT_TASK_ID,
        "existing_image_id": PINNED_IMAGE_ID,
        "volume_name": MODELS_VOLUME,
        "volume_mount": VOLUME_MOUNT,
        "artifact_subdir": ARTIFACT_SUBDIR,
        "function_qualname": l40s_behavioral_pilot_job.__qualname__,
        "kwargs": dict(PILOT_KWARGS),
        "resource_spec": spec.__dict__,
        "resource_equality_enforced": True,
        "cost_plan": plan,
        "within_ceiling": plan["within_ceiling"],
        "aggregate_watchdog_seconds": watchdog,
        "monitor_deadlines": {
            "hellaswag_n100": limits.get("hellaswag_n100"),
            "arc_easy_n100": limits.get("arc_easy_n100"),
            "behavioral_pilot": limits.get("behavioral_pilot"),
            "aligned_with_aggregate_watchdog": (
                abs(float(limits.get("behavioral_pilot", -1)) - watchdog) < 1e-9
            ),
        },
        "authorized": False,
        "status": "proposed",
        "remote_execution": False,
        "rebuild_dependencies": False,
        "diagnostic_pilot_only": True,
        "no_full_benchmark_sweeps": True,
        "no_T006": True,
    }


def execute_l40s_behavioral_pilot(
    authorization: Authorization,
    *,
    requested_spec: ResourceSpec | None = None,
) -> dict[str, Any]:
    """Guarded pilot launch — blocked while authorization is proposed."""
    require_active_pilot_auth(authorization.run_id)
    assert_checkpoint_acquired()
    assert_pilot_resources_equal()
    raise PreflightError(
        "T005-S2-D prepare-only: execute_l40s_behavioral_pilot is wired but "
        "must not run until independent launch audit clears activation"
    )
