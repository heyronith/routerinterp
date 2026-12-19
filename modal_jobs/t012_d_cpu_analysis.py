"""Modal CPU analysis / calibration apps for T012-D (launch gated by auth)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.budget_types import ResourceSpec
from routerinterp.representations.t011_r2.pilot_catalog import (
    load_pilot_extraction_rows,
)
from routerinterp.representations.t011_r2.t010_reuse import (
    VOLUME_MOUNT,
    poll_function_call,
)
from routerinterp.representations.t012.analysis_d import analyze_t012_d_from_directories
from routerinterp.representations.t012.authorization_d import (
    cpu_analysis_permitted,
    verify_worker_authorization,
)
from routerinterp.representations.t012.calibration_d import (
    run_calibration_suite,
    write_calibration_acceptance,
)
from routerinterp.representations.t012.readiness_d import verify_production_inputs
from routerinterp.representations.t012.spec import (
    FROZEN_DIRECTIONS_RELPATH,
    MODELS_VOLUME_NAME,
    PILOT_SAMPLE_RELPATH,
)
from routerinterp.representations.t012.spec_d import (
    ANALYSIS_CPU_APP_NAME,
    ANALYSIS_CPU_CORES,
    ANALYSIS_CPU_MAX_RUNTIME_SECONDS,
    ANALYSIS_CPU_MEMORY_GIB,
    CALIBRATION_AUTHORIZED,
    CALIBRATION_CPU_APP_NAME,
    CALIBRATION_EXECUTE_ENV,
    CALIBRATION_RUN_ID,
    CPU_ANALYSIS_AUTHORIZED,
    CPU_ANALYSIS_EXECUTE_ENV,
    N_NULL_RESAMPLES_TARGET,
    PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
    PROJECTED_CALIBRATION_CPU_ENVELOPE_USD,
    ROUTING_ANALYSIS_RUN_ID,
    TASK_ID,
)

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = ANALYSIS_CPU_APP_NAME

CPU_SPEC = ResourceSpec(
    cpu_cores=ANALYSIS_CPU_CORES,
    memory_gib=ANALYSIS_CPU_MEMORY_GIB,
    gpu=None,
    max_runtime_seconds=ANALYSIS_CPU_MAX_RUNTIME_SECONDS,
    startup_overhead_seconds=300.0,
    scaledown_window_seconds=10.0,
    startup_timeout_seconds=300.0,
    max_containers=1,
    min_containers=0,
    retries=0,
    network_egress_gib=1.0,
    storage_gib_months=2.0,
    single_use_containers=True,
)
CPU_KWARGS = function_kwargs_from_spec(CPU_SPEC)

_detached_app_id: str | None = None
_app_run_cm: Any | None = None
_app_run_active = False
_cpu_runtime: dict[str, Any] | None = None
_cal_runtime: dict[str, Any] | None = None


def close_detached_app_context() -> None:
    global _app_run_cm, _app_run_active
    cm = _app_run_cm
    _app_run_cm = None
    _app_run_active = False
    if cm is not None:
        cm.__exit__(None, None, None)


def open_detached_app_context(app: Any) -> str:
    global _app_run_cm, _app_run_active, _detached_app_id
    from routerinterp.execution.modal_cancel import is_modal_app_id

    if _app_run_active:
        raise PreflightError("detached app.run context is already active")
    cm = app.run(detach=True)
    cm.__enter__()
    _app_run_cm = cm
    _app_run_active = True
    app_id = str(getattr(app, "app_id", "") or "")
    if not is_modal_app_id(app_id):
        close_detached_app_context()
        raise RuntimeError(f"missing Modal app_id after detach: {app_id!r}")
    _detached_app_id = app_id
    return app_id


def build_image() -> Any:
    if modal is None:
        raise RuntimeError("modal is not installed")
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("numpy==2.5.5")
        .pip_install(
            "torch==2.6.0",
            index_url="https://download.pytorch.org/whl/cpu",
        )
        .env(
            {
                "PYTHONPATH": "/root/src",
                "ROUTERINTERP_ROOT": "/root",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
        )
        .add_local_dir("src", remote_path="/root/src")
        .add_local_dir("configs", remote_path="/root/configs")
        .add_local_file("pyproject.toml", remote_path="/root/pyproject.toml")
        .add_local_file(
            FROZEN_DIRECTIONS_RELPATH,
            remote_path=f"/root/{FROZEN_DIRECTIONS_RELPATH}",
        )
        .add_local_file(
            PILOT_SAMPLE_RELPATH,
            remote_path=f"/root/{PILOT_SAMPLE_RELPATH}",
        )
        .add_local_file(
            "tests/fixtures/t011_r2_pilot_discovery_rows.json",
            remote_path="/root/tests/fixtures/t011_r2_pilot_discovery_rows.json",
        )
    )


def t012_d_cpu_analysis_worker(payload: dict[str, Any]) -> dict[str, Any]:
    os.environ[CPU_ANALYSIS_EXECUTE_ENV] = "1"
    auth = verify_worker_authorization(payload)
    acceptance = payload.get("calibration_acceptance")
    if not cpu_analysis_permitted(
        acceptance_override=acceptance if isinstance(acceptance, dict) else None
    ):
        raise PreflightError("CPU analysis gate refused after auth verify")
    n_resamples = int(payload.get("n_null_resamples") or N_NULL_RESAMPLES_TARGET)
    if n_resamples < N_NULL_RESAMPLES_TARGET:
        raise PreflightError(
            f"incomplete n_null_resamples={n_resamples}; "
            f"require ≥ {N_NULL_RESAMPLES_TARGET}"
        )
    routing_dir = Path(str(payload["routing_dir"]))
    activations_dir = Path(str(payload.get("activations_dir") or routing_dir))
    output_dir = Path(str(payload["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ.get("ROUTERINTERP_ROOT") or "/root")
    manifest = payload.get("committed_manifest")
    if not isinstance(manifest, dict) or not manifest.get("records"):
        raise PreflightError("committed_manifest required in production payload")
    integrity = verify_production_inputs(
        routing_dir=routing_dir,
        activations_dir=activations_dir,
        root=root,
        manifest={**manifest, "ok": True},
        n_null_resamples=n_resamples,
    )
    texts = payload.get("texts")
    if not isinstance(texts, dict) or not texts:
        rows = load_pilot_extraction_rows(root)
        texts = {str(r["record_id"]): str(r.get("raw_text") or "") for r in rows}
    expected_ids = set(str(k) for k in manifest["record_ids"])
    if set(texts) != expected_ids:
        raise PreflightError("texts keys must match committed manifest record_ids")
    analysis = analyze_t012_d_from_directories(
        routing_dir=routing_dir,
        activations_dir=activations_dir,
        texts={str(k): str(v) for k, v in texts.items()},
        root=root,
        n_null_resamples=n_resamples,
        allow_test_resamples=False,
        expected_record_ids=expected_ids,
    )
    out_path = output_dir / "analyze.json"
    out_path.write_text(
        json.dumps(analysis, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    summary = {
        "ok": True,
        "task": TASK_ID,
        "run_id": ROUTING_ANALYSIS_RUN_ID,
        "authorization": auth,
        "exploratory": True,
        "n_null_resamples": n_resamples,
        "n_null_resamples_complete": n_resamples >= N_NULL_RESAMPLES_TARGET,
        "input_integrity": integrity,
        "n_records": analysis.get("n_records"),
        "multiplicity": analysis.get("multiplicity"),
        "positive_scientific_association": analysis.get(
            "positive_scientific_association"
        ),
        "projected_envelope_usd": PROJECTED_ANALYSIS_CPU_ENVELOPE_USD,
        "output_path": str(out_path),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return summary


def t012_d_calibration_worker(payload: dict[str, Any]) -> dict[str, Any]:
    os.environ[CALIBRATION_EXECUTE_ENV] = "1"
    auth = verify_worker_authorization({**payload, "calibration": True})
    output_dir = Path(str(payload.get("output_dir") or "/tmp/t012_d_calibration"))
    output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ.get("ROUTERINTERP_ROOT") or "/root")
    suite = run_calibration_suite(mode="modal_full")
    cal_path = output_dir / "calibration.json"
    cal_path.write_text(
        json.dumps(suite, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    from routerinterp.representations.t012.readiness_d import (
        seal_calibration_artifacts,
        verify_routing_input_provenance,
    )

    sha = str(payload.get("git_commit_sha") or "")
    seal = seal_calibration_artifacts(
        retrieved_dir=output_dir, git_commit_sha=sha, billing=None
    )
    committed = payload.get("committed_manifest")
    provenance = verify_routing_input_provenance(
        root=root,
        manifest=committed if isinstance(committed, dict) else None,
    )
    acceptance = write_calibration_acceptance(
        output_dir / "acceptance.json",
        suite_result=suite,
        git_commit_sha=sha,
        artifact_seal=seal,
        routing_provenance=provenance,
    )
    # Re-seal including acceptance digest.
    seal = seal_calibration_artifacts(
        retrieved_dir=output_dir, git_commit_sha=sha, billing=None
    )
    summary = {
        "ok": True,
        "task": TASK_ID,
        "run_id": CALIBRATION_RUN_ID,
        "authorization": auth,
        "declares_calibration_success": acceptance.get("accepted"),
        "scientific_checks_passed": suite.get("scientific_checks_passed"),
        "acceptance": acceptance,
        "artifact_seal": seal,
        "routing_provenance": provenance,
        "projected_envelope_usd": PROJECTED_CALIBRATION_CPU_ENVELOPE_USD,
        "output_path": str(cal_path),
        "gates_genuine_analysis": bool(acceptance.get("accepted")),
        "no_methodology_redesign": True,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return summary


def get_cpu_runtime() -> dict[str, Any]:
    global _cpu_runtime
    if _cpu_runtime is not None:
        return _cpu_runtime
    if modal is None:
        raise RuntimeError("modal is not installed")
    if not CPU_ANALYSIS_AUTHORIZED:
        raise PreflightError("CPU analysis launch refused: not authorized")
    image = build_image()
    volume = modal.Volume.from_name(MODELS_VOLUME_NAME, create_if_missing=False)
    app = modal.App(name=APP_NAME)
    registered = app.function(
        image=image,
        cpu=CPU_SPEC.cpu_cores,
        memory=int(CPU_SPEC.memory_gib * 1024),
        timeout=int(CPU_SPEC.max_runtime_seconds),
        retries=0,
        volumes={VOLUME_MOUNT: volume},
        env={
            CPU_ANALYSIS_EXECUTE_ENV: "1",
            "ROUTERINTERP_ROOT": "/root",
        },
    )(t012_d_cpu_analysis_worker)
    _cpu_runtime = {"app": app, "orchestrator": registered, "volume": volume}
    return _cpu_runtime


def launch_detached_cpu_analysis(payload: dict[str, Any]) -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal is not installed")
    if not CPU_ANALYSIS_AUTHORIZED:
        raise PreflightError("CPU analysis launch refused: not authorized")
    global _cpu_runtime
    close_detached_app_context()
    _cpu_runtime = None
    runtime = get_cpu_runtime()
    app = runtime["app"]
    volume = runtime["volume"]
    volume.hydrate()
    volume.info()
    app_id = open_detached_app_context(app)
    try:
        call = runtime["orchestrator"].spawn(payload)
        function_call_id = str(
            getattr(call, "object_id", None) or getattr(call, "call_id", "") or call
        )
        if not function_call_id:
            raise RuntimeError("Modal spawn returned no function_call_id")
    except BaseException:
        close_detached_app_context()
        raise
    return {
        "ok": True,
        "app_id": app_id,
        "function_call_id": function_call_id,
        "app_name": APP_NAME,
        "run_id": ROUTING_ANALYSIS_RUN_ID,
        "detached": True,
        "poll_helper": poll_function_call.__module__,
    }


def get_calibration_runtime() -> dict[str, Any]:
    global _cal_runtime
    if _cal_runtime is not None:
        return _cal_runtime
    if modal is None:
        raise RuntimeError("modal is not installed")
    if not CALIBRATION_AUTHORIZED:
        raise PreflightError("Calibration launch refused: not authorized")
    image = build_image()
    volume = modal.Volume.from_name(MODELS_VOLUME_NAME, create_if_missing=False)
    app = modal.App(name=CALIBRATION_CPU_APP_NAME)
    registered = app.function(
        image=image,
        cpu=CPU_SPEC.cpu_cores,
        memory=int(CPU_SPEC.memory_gib * 1024),
        timeout=int(CPU_SPEC.max_runtime_seconds),
        retries=0,
        volumes={VOLUME_MOUNT: volume},
        env={
            CALIBRATION_EXECUTE_ENV: "1",
            "ROUTERINTERP_ROOT": "/root",
        },
    )(t012_d_calibration_worker)
    _cal_runtime = {"app": app, "orchestrator": registered, "volume": volume}
    return _cal_runtime


def launch_detached_calibration(payload: dict[str, Any]) -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal is not installed")
    if not CALIBRATION_AUTHORIZED:
        raise PreflightError("Calibration launch refused: not authorized")
    global _cal_runtime
    close_detached_app_context()
    _cal_runtime = None
    runtime = get_calibration_runtime()
    app = runtime["app"]
    volume = runtime["volume"]
    volume.hydrate()
    volume.info()
    app_id = open_detached_app_context(app)
    try:
        call = runtime["orchestrator"].spawn(payload)
        function_call_id = str(
            getattr(call, "object_id", None) or getattr(call, "call_id", "") or call
        )
        if not function_call_id:
            raise RuntimeError("Modal spawn returned no function_call_id")
    except BaseException:
        close_detached_app_context()
        raise
    return {
        "ok": True,
        "app_id": app_id,
        "function_call_id": function_call_id,
        "app_name": CALIBRATION_CPU_APP_NAME,
        "run_id": CALIBRATION_RUN_ID,
        "detached": True,
        "poll_helper": poll_function_call.__module__,
    }
