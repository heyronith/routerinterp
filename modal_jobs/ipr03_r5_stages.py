"""Executable IPR-03-R5 stages. Paid execution is refused until authorization."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from routerinterp.execution.budget import PreflightError  # noqa: E402
from routerinterp.representations.ipr03_r2.authorization import (  # noqa: E402
    CPU_ANALYSIS_EXECUTE_ENV,
    GPU_ENGINEERING_EXECUTE_ENV,
    PAID_EXECUTE_ENV,
    require_gpu_authorized,
)
from routerinterp.representations.ipr03_r4.benchmark import (  # noqa: E402
    DISCOVERY_EVIDENCE,
    DISCOVERY_TEXT_FILE,
    EVIDENCE_MANIFEST,
    ROUTING_MANIFEST,
    write_artifact_seal,
)
from routerinterp.representations.ipr03_r5.planning import stage_plan  # noqa: E402

STAGES = (
    "cpu_statistical_analysis",
    "gpu_engineering_validation",
    "routing_trace_audit",
    "cpu_production_statistics_calibration",
    "routing_reextraction",
)

PACKAGED_INPUTS = (
    ("src", "/root/src", "directory"),
    ("modal_jobs", "/root/modal_jobs", "directory"),
    ("configs", "/root/configs", "directory"),
    ("pyproject.toml", "/root/pyproject.toml", "file"),
    (str(DISCOVERY_EVIDENCE), f"/root/{DISCOVERY_EVIDENCE}", "directory"),
    (str(ROUTING_MANIFEST), f"/root/{ROUTING_MANIFEST}", "file"),
    (str(DISCOVERY_TEXT_FILE), f"/root/{DISCOVERY_TEXT_FILE}", "file"),
    (
        "execution_records/ipr_03_r5_1/engineering_expert_selection.json",
        "/root/execution_records/ipr_03_r5_1/engineering_expert_selection.json",
        "file",
    ),
    (
        "execution_records/ipr_03_r5/routing_trace_local_audit.json",
        "/root/execution_records/ipr_03_r5/routing_trace_local_audit.json",
        "file",
    ),
    (
        "execution_records/ipr_03_r4_2/lifecycle/cpu/"
        "IPR-03-R4.2-cpu-benchmark/retrieved/"
        "IPR-03-R4_2-cpu-benchmark-80b31767ed7a/benchmark.json",
        "/root/execution_records/ipr_03_r4_2/lifecycle/cpu/"
        "IPR-03-R4.2-cpu-benchmark/retrieved/"
        "IPR-03-R4_2-cpu-benchmark-80b31767ed7a/benchmark.json",
        "file",
    ),
    (
        "execution_records/ipr_03_r4_2_d/gpu_verification.json",
        "/root/execution_records/ipr_03_r4_2_d/gpu_verification.json",
        "file",
    ),
    (str(EVIDENCE_MANIFEST), f"/root/{EVIDENCE_MANIFEST}", "file"),
    (
        "execution_records/ipr_03_canonical_directions",
        "/root/execution_records/ipr_03_canonical_directions",
        "directory",
    ),
    (
        "execution_records/ipr_03_r4_1/methodology_lock.json",
        "/root/execution_records/ipr_03_r4_1/methodology_lock.json",
        "file",
    ),
    (
        "execution_records/ipr_03_r4_1/methodology_lock_expected_sha256.txt",
        "/root/execution_records/ipr_03_r4_1/methodology_lock_expected_sha256.txt",
        "file",
    ),
)


def image_contents() -> list[dict[str, str]]:
    return [
        {"local": local, "remote": remote, "kind": kind}
        for local, remote, kind in PACKAGED_INPUTS
    ]


def require_stage_authorized(stage: str) -> None:
    if stage not in STAGES:
        raise PreflightError(f"unknown IPR-03-R5 stage: {stage}")
    if stage == "gpu_engineering_validation":
        require_gpu_authorized()
    elif stage == "cpu_production_statistics_calibration":
        from routerinterp.representations.ipr03_r5.runtime_measurement import (
            refuse_standalone_calibration,
        )

        refuse_standalone_calibration()
    elif stage == "routing_reextraction":
        from routerinterp.representations.ipr03_r5.reextraction import (
            reextraction_permitted,
        )

        if not reextraction_permitted():
            raise PreflightError(
                "targeted routing re-extraction refused: "
                "separate authorization required"
            )
    elif stage == "routing_trace_audit":
        from routerinterp.representations.ipr03_r5.audit_authorization import (
            require_routing_audit_authorized,
        )

        require_routing_audit_authorized(require_invocation=False)
    else:
        from routerinterp.representations.ipr03_r5.production_authorization import (
            FIRST_PRODUCTION_CHUNK_AUTHORIZED,
            FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED,
        )

        if not (
            FIRST_PRODUCTION_CHUNK_AUTHORIZED
            and FIRST_PRODUCTION_CHUNK_PAID_EXECUTION_AUTHORIZED
        ):
            raise PreflightError(
                "IPR-03-R5.4 production analysis refused: not authorized; "
                "authorization is disabled"
            )


def _bind_stage_identity(payload: dict[str, Any], stage: str, output_dir: Path) -> None:
    campaign_id = payload.get("campaign_id")
    if campaign_id is None:
        return
    from routerinterp.representations.ipr03_r5.campaign import (
        bind_campaign_checkpoints,
        volume_reload,
    )

    if str(output_dir).startswith("/models/"):
        volume_reload()
    binding = None
    if stage == "routing_trace_audit" and payload.get("execution_git_sha"):
        binding = {"execution_git_sha": str(payload["execution_git_sha"])}
    bind_campaign_checkpoints(
        output_dir,
        stage=stage,
        campaign_id=str(campaign_id),
        invocation_id=str(payload.get("invocation_id") or campaign_id),
        resume=bool(payload.get("resume_authorized")),
        scientific_binding=binding,
    )


from routerinterp.representations.ipr03_r5.failure_artifacts import (  # noqa: E402
    sealed_stage_worker,
)


@sealed_stage_worker("routing_trace_audit")
def routing_trace_audit_worker(payload: dict[str, Any]) -> dict[str, Any]:
    require_stage_authorized("routing_trace_audit")
    from routerinterp.representations.ipr03_r5.audit_authorization import (
        require_routing_audit_authorized,
    )

    invocation_id = str(payload.get("invocation_id") or "")
    require_routing_audit_authorized(invocation_id)
    execution_git_sha = str(payload.get("execution_git_sha") or "")
    if len(execution_git_sha) != 40:
        raise PreflightError("routing audit requires the execution git SHA")
    trace_dir_for_hash = Path(
        str(payload.get("trace_dir") or "/models/t012/T012-B-routing-extraction-pilot")
    )
    import hashlib

    def _trace_hashes() -> dict[str, str]:
        if not trace_dir_for_hash.is_dir():
            return {}
        return {
            str(path.relative_to(trace_dir_for_hash)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sorted(trace_dir_for_hash.rglob("*"))
            if path.is_file()
        }

    hashes_before = _trace_hashes()
    from routerinterp.representations.ipr03_r5.routing import (
        audit_routing_trace_directory,
    )

    trace_dir = Path(
        str(payload.get("trace_dir") or "/models/t012/T012-B-routing-extraction-pilot")
    )
    output_dir = Path(
        str(payload.get("output_dir") or "/models/ipr03_r5/routing_audit")
    )
    if output_dir.resolve() == trace_dir.resolve() or (
        trace_dir.resolve() in output_dir.resolve().parents
    ):
        raise PreflightError("routing audit output must be outside the trace directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    if int(payload.get("selected_iteration", 0)) != 0:
        raise PreflightError("routing audit intervention iteration is fixed at 0")
    _bind_stage_identity(payload, "routing_trace_audit", output_dir)
    audit = audit_routing_trace_directory(
        trace_dir,
        intervention_iteration=0,
    )
    from routerinterp.representations.ipr03_r5.expert_selection import (
        frozen_selection_record,
        select_engineering_expert,
    )

    selection = frozen_selection_record(select_engineering_expert(trace_dir=trace_dir))
    audit["engineering_expert_selection"] = {
        "selected_expert_id": selection["selected_expert_id"],
        "selection_sha256": selection["selection_sha256"],
        "direction_sha256": selection["direction_sha256"],
        "routing_measurement_iteration": selection["routing_measurement_iteration"],
    }
    (output_dir / "engineering_expert_selection.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    audit["run_id"] = payload.get("campaign_id") or payload.get("run_id")
    audit["campaign_id"] = payload.get("campaign_id")
    audit["invocation_id"] = payload.get("invocation_id")
    audit["output_path"] = payload.get("output_path")
    audit["complete"] = True
    audit["execution_git_sha"] = execution_git_sha
    audit["task"] = "IPR-03-R5.2"
    hashes_after = _trace_hashes()
    audit["existing_trace_integrity"] = {
        "n_files_before": len(hashes_before),
        "n_files_after": len(hashes_after),
        "unchanged": hashes_before == hashes_after,
        "sha256_before": hashes_before,
        "sha256_after": hashes_after,
    }
    if output_dir.resolve() == trace_dir_for_hash.resolve() or (
        trace_dir_for_hash.resolve() in output_dir.resolve().parents
    ):
        raise PreflightError("routing audit output must be outside the trace directory")
    if hashes_before != hashes_after:
        raise PreflightError("existing routing traces changed during the audit")
    selection["execution_git_sha"] = execution_git_sha
    (output_dir / "engineering_expert_selection.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "routing_trace_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    write_artifact_seal(output_dir)
    from routerinterp.representations.ipr03_r5.campaign import persist_if_volume

    persist_if_volume(output_dir)
    return {
        "ok": bool(audit["ok"]),
        "output_dir": str(output_dir),
        "n_routing_files_present": audit["n_routing_files_present"],
        "missing_natural_categories": audit["missing_natural_categories"],
    }


def describe() -> dict[str, Any]:
    plan = stage_plan(600)
    return {
        "task": "IPR-03-R5.1",
        "paid_execution_authorized": False,
        "authorization_environment": {
            "paid": PAID_EXECUTE_ENV,
            "cpu": CPU_ANALYSIS_EXECUTE_ENV,
            "gpu": GPU_ENGINEERING_EXECUTE_ENV,
        },
        "image_contents": image_contents(),
        "lifecycle": "R4.2-D launch, monitoring, termination and nested retrieval",
        "billing": "initial billing is provisional; settlement recheck required",
        "plan": plan,
    }


def remote_output_path(stage: str, campaign_id: str) -> str:
    from routerinterp.representations.ipr03_r5.campaign import campaign_output_path

    return campaign_output_path(stage, campaign_id)


def _campaign(payload: dict[str, Any]) -> str:
    return str(payload.get("campaign_id") or payload["run_id"])


@sealed_stage_worker("cpu_statistical_analysis")
def cpu_stage_worker(payload: dict[str, Any]) -> dict[str, Any]:
    require_stage_authorized("cpu_statistical_analysis")
    from routerinterp.representations.ipr03_r5.production_authorization import (
        require_first_production_chunk_authorized,
    )

    require_first_production_chunk_authorized(payload)
    execution_git_sha = str(payload.get("execution_git_sha") or "")
    if len(execution_git_sha) != 40:
        raise PreflightError("production analysis requires the execution git SHA")
    from routerinterp.representations.ipr03_r2.cpu_worker import cpu_analysis_worker

    run_id = _campaign(payload)
    remote = remote_output_path("cpu_statistical_analysis", run_id)
    cleaned = {
        key: value
        for key, value in payload.items()
        if key not in {"measured_seconds_per_nested_unit", "measured_seconds_per_perm"}
    }
    return cpu_analysis_worker(
        {
            **cleaned,
            "campaign_id": run_id,
            "run_id": run_id,
            "output_path": remote,
            "output_dir": f"/models/{remote}",
            "fn2_lock_path": payload.get("fn2_lock_path")
            or "/root/execution_records/ipr_03_r4_1/methodology_lock.json",
            "routing_trace_dir": "/models/t012/T012-B-routing-extraction-pilot",
        }
    )


@sealed_stage_worker("gpu_engineering_validation")
def gpu_stage_worker(payload: dict[str, Any]) -> dict[str, Any]:
    require_stage_authorized("gpu_engineering_validation")
    from routerinterp.representations.ipr03_r2.gpu_worker import gpu_engineering_worker
    from routerinterp.representations.t011_r2.t010_reuse import (
        resolve_model_artifact_dir,
    )

    run_id = _campaign(payload)
    remote = remote_output_path("gpu_engineering_validation", run_id)
    artifact = resolve_model_artifact_dir(
        payload.get("model_path"), volume_mount="/models", require_exists=True
    )
    return gpu_engineering_worker(
        {
            **payload,
            "campaign_id": run_id,
            "run_id": run_id,
            "output_path": remote,
            "output_dir": f"/models/{remote}",
            "use_pretrained": True,
            "model_path": str(artifact),
            "routing_trace_dir": "/models/t012/T012-B-routing-extraction-pilot",
        }
    )


@sealed_stage_worker("cpu_production_statistics_calibration")
def calibration_stage_worker(payload: dict[str, Any]) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r5.runtime_measurement import (
        refuse_standalone_calibration,
    )

    refuse_standalone_calibration()
    require_stage_authorized("cpu_production_statistics_calibration")
    from routerinterp.representations.ipr03_r5.calibration import run_calibration

    campaign_id = _campaign(payload)
    remote = remote_output_path("cpu_production_statistics_calibration", campaign_id)
    output_dir = Path(f"/models/{remote}")
    _bind_stage_identity(
        {**payload, "campaign_id": campaign_id},
        "cpu_production_statistics_calibration",
        output_dir,
    )
    return run_calibration(
        {
            **payload,
            "campaign_id": campaign_id,
            "output_path": remote,
            "output_dir": str(output_dir),
        }
    )


@sealed_stage_worker("routing_reextraction")
def reextraction_stage_worker(payload: dict[str, Any]) -> dict[str, Any]:
    require_stage_authorized("routing_reextraction")
    from routerinterp.representations.ipr03_r5.reextraction import (
        INTEGRATED_OUTPUT,
        integrate_routing_manifests,
        run_targeted_reextraction,
    )

    campaign_id = _campaign(payload)
    remote = remote_output_path("routing_reextraction", campaign_id)
    output_dir = Path(f"/models/{remote}")
    _bind_stage_identity(
        {**payload, "campaign_id": campaign_id}, "routing_reextraction", output_dir
    )
    result = run_targeted_reextraction(
        {
            **payload,
            "campaign_id": campaign_id,
            "output_path": remote,
            "output_dir": str(output_dir),
        }
    )
    if result.get("complete"):
        result["manifest_integration"] = integrate_routing_manifests(
            existing_trace_dir=Path("/models/t012/T012-B-routing-extraction-pilot"),
            reextraction_dir=output_dir,
            integrated_dir=INTEGRATED_OUTPUT / campaign_id,
        )
        (output_dir / "summary.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, default=str) + "\n"
        )
        write_artifact_seal(output_dir)
        from routerinterp.representations.ipr03_r5.campaign import persist_if_volume

        persist_if_volume(output_dir)
    return result


@sealed_stage_worker("routing_trace_audit")
def audit_stage_worker(payload: dict[str, Any]) -> dict[str, Any]:
    run_id = _campaign(payload)
    remote = remote_output_path("routing_trace_audit", run_id)
    return routing_trace_audit_worker(
        {
            **payload,
            "campaign_id": run_id,
            "run_id": run_id,
            "output_path": remote,
            "output_dir": f"/models/{remote}",
        }
    )


def _build_stage_image(stage: str) -> Any:
    import modal

    if stage in {"gpu_engineering_validation", "routing_reextraction"}:
        from routerinterp.fidelity.calibration_runtime import (
            attach_current_source_to_existing_image,
        )
        from routerinterp.representations.ipr03_r4.spec import PINNED_PATH_C_IMAGE_ID

        image = attach_current_source_to_existing_image(
            modal.Image.from_id(PINNED_PATH_C_IMAGE_ID)
        )
    else:
        image = (
            modal.Image.debian_slim(python_version="3.12")
            .pip_install("numpy==2.5.5", "scikit-learn==1.6.1")
            .pip_install(
                "torch==2.6.0", index_url="https://download.pytorch.org/whl/cpu"
            )
        )
    image = image.env({"PYTHONPATH": "/root/src:/root", "ROUTERINTERP_ROOT": "/root"})
    if stage == "routing_reextraction":
        from routerinterp.representations.remote_fs import (
            attach_extraction_runtime_files,
        )

        image = attach_extraction_runtime_files(image)
    for item in image_contents():
        local = ROOT / item["local"]
        if not local.exists():
            raise PreflightError(f"stage image input missing locally: {local}")
        if item["kind"] == "directory":
            image = image.add_local_dir(str(local), remote_path=item["remote"])
        else:
            image = image.add_local_file(str(local), remote_path=item["remote"])
    return image


def _has_lifecycle_evidence(directory: Path) -> bool:
    directory = Path(directory)
    return directory.is_dir() and any(directory.iterdir())


def _integrated_remote_path(campaign_id: str) -> str:
    return f"ipr03_r5_1/routing_integrated/{campaign_id}"


def _settle_and_retrieve_integrated(
    *,
    stage: str,
    campaign_id: str,
    invocation_id: str,
    lifecycle_dir: Path,
    backend: Any,
    app_id: str,
    ledger_dir: Path | None,
    project_ledger: Path | None,
    retrieve_dest: Path,
) -> dict[str, Any]:
    from routerinterp.representations.ipr03_integration.settlement import (
        settle_lifecycle_billing,
    )

    settlement = settle_lifecycle_billing(
        stage=stage,
        campaign_id=campaign_id,
        invocation_id=invocation_id,
        lifecycle_dir=lifecycle_dir,
        backend=backend,
        app_id=app_id,
        ledger_dir=ledger_dir,
        project_ledger=project_ledger,
    )
    integrated = None
    if stage == "routing_reextraction":
        integrated_dest = Path(lifecycle_dir) / "retrieved_integrated"
        backend.volume_get(_integrated_remote_path(campaign_id), integrated_dest)
        integrated = str(integrated_dest)
    return {
        "settlement": settlement,
        "settled_usd": settlement["measured_usd"],
        "retrieve_dest": str(retrieve_dest),
        "integrated_retrieve_dest": integrated,
        "lifecycle_dir": str(lifecycle_dir),
    }


def _recover_production_invocation(
    *,
    stage: str,
    campaign_id: str,
    invocation_id: str,
    lifecycle_dir: Path,
    backend: Any,
    ledger_dir: Path | None,
    project_ledger: Path | None,
    limits: dict[str, Any],
) -> dict[str, Any]:
    from routerinterp.representations.ipr03_r5.stage_recovery import recover_stage

    recovered = recover_stage(
        lifecycle_dir,
        backend=backend,
        remote_volume_path=remote_output_path(stage, campaign_id),
        invocation_id=invocation_id,
        campaign_id=campaign_id,
        poll_timeout_seconds=float(limits["timeout_seconds"]) + 300.0,
    )
    if recovered.get("spawn_called") or recovered.get("duplicate_worker_launched"):
        raise PreflightError("recovery launched a duplicate worker")
    if not recovered.get("identity", {}).get("app_id"):
        raise PreflightError(
            "interrupted invocation has no persisted app identity; "
            "recovery refuses to launch a duplicate worker"
        )
    if not recovered.get("artifact_verification", {}).get("ok"):
        raise PreflightError("recovered artifacts failed verification")
    recovery_dir = Path(str(recovered["recovery_directory"]))
    settled = _settle_and_retrieve_integrated(
        stage=stage,
        campaign_id=campaign_id,
        invocation_id=invocation_id,
        lifecycle_dir=recovery_dir,
        backend=backend,
        app_id=str(recovered["identity"]["app_id"]),
        ledger_dir=ledger_dir,
        project_ledger=project_ledger,
        retrieve_dest=recovery_dir / "retrieved",
    )
    return {
        "ok": True,
        "recovered": True,
        "duplicate_worker_launched": False,
        "campaign_id": campaign_id,
        "invocation_id": invocation_id,
        "app_id": recovered["identity"]["app_id"],
        "function_call_id": recovered["identity"].get("function_call_id"),
        "recovery": recovered,
        "stage_artifact_verification": recovered.get("artifact_verification"),
        **settled,
    }


def launch_stage(
    stage: str,
    *,
    run_id: str,
    payload: dict[str, Any] | None = None,
    reservation_usd: float,
    campaign_id: str | None = None,
    backend: Any | None = None,
    lifecycle_root: Path | None = None,
    ledger_dir: Path | None = None,
    project_ledger: Path | None = None,
) -> dict[str, Any]:
    """Launch one invocation of a campaign through the R4.2-D lifecycle."""
    require_stage_authorized(stage)
    import dataclasses

    from routerinterp.representations.ipr03_r5.campaign import (
        invocation_reservation,
        reserve_invocation,
        stage_limits,
    )

    campaign_id = campaign_id or run_id
    invocation_id = run_id
    limits = stage_limits()[stage]
    from routerinterp.representations.ipr03_integration import CAMPAIGN_ID

    if campaign_id == CAMPAIGN_ID and stage in {
        "routing_reextraction",
        "gpu_engineering_validation",
    }:
        from routerinterp.representations.ipr03_integration.budget import (
            integration_stage_limits,
        )

        limits = integration_stage_limits()[stage]
    reservation = invocation_reservation(stage, reservation_usd, limits=limits)
    if lifecycle_root is None:
        lifecycle_root = ROOT / "execution_records/ipr_03_r5_1/lifecycle"
    else:
        lifecycle_root = Path(lifecycle_root)
    previous = Path(lifecycle_root) / stage / campaign_id / invocation_id
    if _has_lifecycle_evidence(previous):
        from routerinterp.representations.ipr03_r4.lifecycle import (
            ProductionModalBackend,
        )

        recover_backend = backend or ProductionModalBackend()
        return _recover_production_invocation(
            stage=stage,
            campaign_id=campaign_id,
            invocation_id=invocation_id,
            lifecycle_dir=previous,
            backend=recover_backend,
            ledger_dir=ledger_dir,
            project_ledger=project_ledger,
            limits=limits,
        )

    from modal_jobs.ipr03_r4_cpu_analysis import CPU_SPEC
    from modal_jobs.ipr03_r4_gpu_engineering import (
        GPU_SPEC,
        close_detached_app_context,
        open_detached_app_context,
    )
    from routerinterp.execution.budget import function_kwargs_from_spec
    from routerinterp.representations.ipr03_r4.lifecycle import ProductionModalBackend
    from routerinterp.representations.ipr03_r4.spec import (
        MODAL_VOLUME_MOUNT,
        MODAL_VOLUME_NAME,
    )
    from routerinterp.representations.ipr03_r5.lifecycle import execute_r5_lifecycle

    workers = {
        "cpu_statistical_analysis": cpu_stage_worker,
        "gpu_engineering_validation": gpu_stage_worker,
        "routing_trace_audit": audit_stage_worker,
        "cpu_production_statistics_calibration": calibration_stage_worker,
        "routing_reextraction": reextraction_stage_worker,
    }
    base = GPU_SPEC if limits["resource"] == "gpu" else CPU_SPEC
    resource = dataclasses.replace(
        base, max_runtime_seconds=float(limits["timeout_seconds"])
    )
    kind = {
        "cpu_statistical_analysis": "cpu",
        "gpu_engineering_validation": "gpu",
        "routing_trace_audit": "routing_audit",
        "cpu_production_statistics_calibration": "calibration",
        "routing_reextraction": "routing_reextraction",
    }[stage]
    execute_env = {
        "gpu_engineering_validation": GPU_ENGINEERING_EXECUTE_ENV,
        "routing_reextraction": "ROUTERINTERP_IPR03_R5_1_REEXTRACTION_EXECUTE",
        "cpu_production_statistics_calibration": (
            "ROUTERINTERP_IPR03_R5_1_CALIBRATION_EXECUTE"
        ),
        "routing_trace_audit": "IPR03_R5_2_ROUTING_AUDIT_EXECUTE",
    }.get(stage, CPU_ANALYSIS_EXECUTE_ENV)
    remote = remote_output_path(stage, campaign_id)
    execution_git_sha = ""
    if lifecycle_root is None:
        lifecycle_root = ROOT / "execution_records/ipr_03_r5_1/lifecycle"
    if stage == "routing_trace_audit":
        from routerinterp.representations.ipr03_r4.benchmark import (
            local_execution_git_sha,
        )
        from routerinterp.representations.ipr03_r5.audit_authorization import (
            AUTHORIZED_CAMPAIGN_ID,
            AUTHORIZED_CEILING_USD,
            require_routing_audit_authorized,
        )

        require_routing_audit_authorized(invocation_id)
        if campaign_id != AUTHORIZED_CAMPAIGN_ID:
            raise PreflightError(
                "routing audit campaign differs from the authorized campaign"
            )
        if reservation > AUTHORIZED_CEILING_USD:
            raise PreflightError("routing audit reservation exceeds $0.63")
        execution_git_sha = str(local_execution_git_sha() or "")
        if len(execution_git_sha) != 40:
            raise PreflightError("execution git SHA is unavailable")
        import subprocess

        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            text=True,
        ).strip()
        if dirty:
            raise PreflightError(
                "routing audit requires a clean checkout at the execution SHA"
            )
        from routerinterp.representations.ipr03_r5.campaign import _ledger_path

        stage_ledger = _ledger_path(stage, None)
        if stage_ledger.is_file():
            recorded = json.loads(stage_ledger.read_text(encoding="utf-8"))
            for campaign in recorded.get("campaigns", {}).values():
                if invocation_id in campaign.get("invocations", {}):
                    raise PreflightError(
                        "routing audit invocation is already recorded in the "
                        "stage ledger; recover without launching a duplicate worker"
                    )
        lifecycle_root = ROOT / "execution_records/ipr_03_r5_2/lifecycle"
        previous = lifecycle_root / stage / campaign_id / invocation_id
        if _has_lifecycle_evidence(previous):
            return _recover_production_invocation(
                stage=stage,
                campaign_id=campaign_id,
                invocation_id=invocation_id,
                lifecycle_dir=previous,
                backend=backend or ProductionModalBackend(),
                ledger_dir=ledger_dir,
                project_ledger=project_ledger,
                limits=limits,
            )
    if stage == "cpu_statistical_analysis":
        from routerinterp.representations.ipr03_r4.benchmark import (
            local_execution_git_sha,
        )
        from routerinterp.representations.ipr03_r5.production_authorization import (
            AUTHORIZED_CAMPAIGN_ID,
            AUTHORIZED_RESERVATION_USD,
            require_first_production_chunk_authorized,
        )

        require_first_production_chunk_authorized(
            {
                **(payload or {}),
                "campaign_id": campaign_id,
                "invocation_id": invocation_id,
            }
        )
        if campaign_id != AUTHORIZED_CAMPAIGN_ID:
            raise PreflightError(
                "production campaign differs from the authorized campaign"
            )
        if abs(float(reservation) - AUTHORIZED_RESERVATION_USD) > 1e-9:
            raise PreflightError(
                "production reservation must equal the owner-authorized $1.266048"
            )
        execution_git_sha = str(local_execution_git_sha() or "")
        if len(execution_git_sha) != 40:
            raise PreflightError("execution git SHA is unavailable")
        import subprocess

        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            text=True,
        ).strip()
        if dirty:
            raise PreflightError(
                "production analysis requires a clean checkout at the execution SHA"
            )
        from routerinterp.representations.ipr03_r5.campaign import _ledger_path

        stage_ledger = _ledger_path(stage, None)
        if stage_ledger.is_file():
            recorded = json.loads(stage_ledger.read_text(encoding="utf-8"))
            for campaign in recorded.get("campaigns", {}).values():
                if invocation_id in campaign.get("invocations", {}):
                    raise PreflightError(
                        "production invocation is already recorded in the stage "
                        "ledger; recover without launching a duplicate worker"
                    )
        lifecycle_root = ROOT / "execution_records/ipr_03_r5_4/lifecycle"
        previous = lifecycle_root / stage / campaign_id / invocation_id
        if _has_lifecycle_evidence(previous):
            return _recover_production_invocation(
                stage=stage,
                campaign_id=campaign_id,
                invocation_id=invocation_id,
                lifecycle_dir=previous,
                backend=backend or ProductionModalBackend(),
                ledger_dir=ledger_dir,
                project_ledger=project_ledger,
                limits=limits,
            )
    if stage in {"gpu_engineering_validation", "routing_reextraction"}:
        from routerinterp.representations.ipr03_r4.benchmark import (
            local_execution_git_sha,
        )

        execution_git_sha = str(local_execution_git_sha() or "")
        if len(execution_git_sha) != 40:
            raise PreflightError("execution git SHA is unavailable")
        import subprocess

        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            text=True,
        ).strip()
        if dirty and backend is None:
            raise PreflightError(
                f"{stage} requires a clean tracked checkout at the execution SHA"
            )
        from routerinterp.representations.ipr03_r5.campaign import _ledger_path

        stage_ledger = _ledger_path(stage, ledger_dir)
        if stage_ledger.is_file():
            recorded = json.loads(stage_ledger.read_text(encoding="utf-8"))
            for campaign in recorded.get("campaigns", {}).values():
                if invocation_id in campaign.get("invocations", {}):
                    raise PreflightError(
                        f"{stage} invocation is already recorded in the stage "
                        "ledger; recover without launching a duplicate worker"
                    )
        previous = lifecycle_root / stage / campaign_id / invocation_id
        if _has_lifecycle_evidence(previous):
            return _recover_production_invocation(
                stage=stage,
                campaign_id=campaign_id,
                invocation_id=invocation_id,
                lifecycle_dir=previous,
                backend=backend or ProductionModalBackend(),
                ledger_dir=ledger_dir,
                project_ledger=project_ledger,
                limits=limits,
            )
        from routerinterp.execution.approvals import Ledger, ledger_path

        project_path = (
            Path(project_ledger) if project_ledger is not None else ledger_path()
        )
        if not project_path.is_file():
            raise PreflightError(
                "project budget ledger is missing; restore the recorded ledger "
                "before reserving expenditure"
            )
        Ledger.load(project_path)
    budget = reserve_invocation(
        stage,
        campaign_id=campaign_id,
        invocation_id=invocation_id,
        reservation_usd=reservation,
        ledger_dir=ledger_dir,
        ceiling_usd=float(limits["ceiling_usd"]),
        limits=limits,
    )
    if backend is None:
        import modal

        volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)
        app = modal.App(name=f"routerinterp-ipr03-r5-{stage.replace('_', '-')}")
    kwargs = function_kwargs_from_spec(resource)
    kwargs.pop("max_inputs", None)
    kwargs["single_use_containers"] = True
    if stage in {"gpu_engineering_validation", "routing_reextraction"}:
        kwargs["retries"] = 0
        kwargs["max_containers"] = 1
    if stage == "routing_trace_audit":
        kwargs["retries"] = 0
        kwargs["max_containers"] = 1
        kwargs["timeout"] = 1800
        kwargs["cpu"] = 8.0
        kwargs["memory"] = 32 * 1024
    if stage == "cpu_statistical_analysis":
        kwargs["retries"] = 0
        kwargs["max_containers"] = 1
        kwargs["timeout"] = 7200
        kwargs["cpu"] = 8.0
        kwargs["memory"] = 32 * 1024
    function_env = {
        "ROUTERINTERP_ROOT": "/root",
        PAID_EXECUTE_ENV: "1",
        execute_env: "1",
    }
    if stage == "routing_trace_audit":
        function_env["IPR03_R5_2_ROUTING_AUDIT_INVOCATION"] = invocation_id
    if stage == "cpu_statistical_analysis":
        from routerinterp.representations.ipr03_r5.production_authorization import (
            PRODUCTION_EXECUTE_ENV,
            PRODUCTION_INVOCATION_ENV,
        )

        function_env[PRODUCTION_EXECUTE_ENV] = "1"
        function_env[PRODUCTION_INVOCATION_ENV] = invocation_id
    registered = None
    if backend is None:
        registered = app.function(
            image=_build_stage_image(stage),
            **kwargs,
            volumes={MODAL_VOLUME_MOUNT: volume},
            env=function_env,
        )(workers[stage])

    lifecycle_dir = lifecycle_root / stage / campaign_id / invocation_id
    live_backend = backend
    if backend is None:
        live_backend = ProductionModalBackend(spawn_fn=None)

    def persist(name: str, record: dict[str, Any]) -> None:
        lifecycle_dir.mkdir(parents=True, exist_ok=True)
        path = lifecycle_dir / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(record, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    def spawn(call_payload: dict[str, Any]) -> dict[str, Any]:
        close_detached_app_context()
        persist(
            "launch_intent.json",
            {
                "stage": stage,
                "campaign_id": campaign_id,
                "invocation_id": invocation_id,
                "execution_git_sha": execution_git_sha,
                "detached": True,
                "status": "opening_detached_app",
            },
        )
        watcher_stop = {"stop": False}

        def _persist_observed_app_id() -> None:
            from routerinterp.execution.modal_cancel import is_modal_app_id

            while not watcher_stop["stop"]:
                observed = str(getattr(app, "app_id", "") or "")
                if is_modal_app_id(observed):
                    identity = {
                        "app_id": observed,
                        "function_call_id": None,
                        "invocation_id": invocation_id,
                        "campaign_id": campaign_id,
                        "execution_git_sha": execution_git_sha,
                        "detached": True,
                        "status": "app_id_observed_during_startup",
                    }
                    persist(
                        "launch_intent.json",
                        {
                            "stage": stage,
                            **identity,
                        },
                    )
                    persist("app_identity.json", identity)
                    return
                time.sleep(0.05)

        import threading
        import time

        watcher = threading.Thread(
            target=_persist_observed_app_id,
            name="ipr03-app-id-watcher",
            daemon=True,
        )
        watcher.start()
        try:
            app_id = open_detached_app_context(app)
        except BaseException as exc:
            observed = str(getattr(app, "app_id", "") or "")
            stop: dict[str, Any] = {"attempted": False}
            if observed:
                from routerinterp.representations.t011_r2.t010_reuse import (
                    stop_and_verify_app,
                )

                try:
                    stop = {**stop_and_verify_app(observed), "attempted": True}
                except Exception as stop_exc:  # noqa: BLE001
                    stop = {
                        "attempted": True,
                        "verified": False,
                        "error": f"{type(stop_exc).__name__}: {stop_exc}",
                    }
            persist(
                "app_creation_failure.json",
                {
                    "app_id": observed or None,
                    "error": f"{type(exc).__name__}: {exc}",
                    "stop": stop,
                    "invocation_id": invocation_id,
                },
            )
            raise
        finally:
            watcher_stop["stop"] = True
        live_backend.last_app_id = app_id
        try:
            persist_app_identity = {
                "app_id": app_id,
                "function_call_id": None,
                "invocation_id": invocation_id,
                "campaign_id": campaign_id,
                "execution_git_sha": execution_git_sha,
                "detached": True,
                "status": "app_created_before_spawn",
            }
            persist("app_identity.json", persist_app_identity)
        except BaseException:
            from routerinterp.representations.t011_r2.t010_reuse import (
                stop_and_verify_app,
            )

            stop_and_verify_app(app_id)
            close_detached_app_context()
            raise
        try:
            call = registered.spawn(call_payload)
        except BaseException as exc:
            from routerinterp.representations.t011_r2.t010_reuse import (
                stop_and_verify_app,
            )

            try:
                stop = stop_and_verify_app(app_id)
            except Exception as stop_exc:  # noqa: BLE001
                stop = {
                    "verified": False,
                    "app_id": app_id,
                    "error": f"{type(stop_exc).__name__}: {stop_exc}",
                }
            persist(
                "spawn_failure.json",
                {
                    "app_id": app_id,
                    "error": f"{type(exc).__name__}: {exc}",
                    "stop": stop,
                    "invocation_id": invocation_id,
                },
            )
            close_detached_app_context()
            raise
        function_call_id = str(getattr(call, "object_id", "") or "")
        persist(
            "launch_identity.json",
            {
                "app_id": app_id,
                "function_call_id": function_call_id,
                "invocation_id": invocation_id,
                "campaign_id": campaign_id,
                "execution_git_sha": execution_git_sha,
                "detached": True,
                "persisted_immediately_after_spawn": True,
            },
        )
        return {
            "app_id": app_id,
            "function_call_id": function_call_id,
        }

    previous_ledger_env = None
    if project_ledger is not None:
        import os

        previous_ledger_env = os.environ.get("ROUTERINTERP_LEDGER")
        os.environ["ROUTERINTERP_LEDGER"] = str(project_ledger)
    if backend is None:
        live_backend.spawn_fn = spawn
    else:
        original_spawn = backend.spawn

        def injected_spawn(call_payload: dict[str, Any]) -> dict[str, Any]:
            persist(
                "launch_intent.json",
                {
                    "stage": stage,
                    "campaign_id": campaign_id,
                    "invocation_id": invocation_id,
                    "execution_git_sha": execution_git_sha,
                    "detached": True,
                    "status": "opening_detached_app",
                },
            )
            result = original_spawn(call_payload)
            live_backend.last_app_id = str(result.get("app_id") or "")
            persist(
                "launch_identity.json",
                {
                    "app_id": result.get("app_id"),
                    "function_call_id": result.get("function_call_id"),
                    "invocation_id": invocation_id,
                    "campaign_id": campaign_id,
                    "execution_git_sha": execution_git_sha,
                    "detached": True,
                    "persisted_immediately_after_spawn": True,
                },
            )
            return result

        live_backend.spawn = injected_spawn
    try:
        result = execute_r5_lifecycle(
            kind=kind,
            payload={
                **(payload or {}),
                "run_id": invocation_id,
                "invocation_id": invocation_id,
                "campaign_id": campaign_id,
                "output_path": remote,
                "timeout_seconds": limits["timeout_seconds"],
                **(
                    {"execution_git_sha": execution_git_sha}
                    if execution_git_sha
                    else {}
                ),
            },
            backend=live_backend,
            output_dir=lifecycle_dir,
            remote_volume_path=remote,
            reservation_usd=reservation,
            run_id=invocation_id,
            poll_timeout_seconds=float(resource.max_runtime_seconds) + 300.0,
            hourly_usd=float(limits["hourly_usd"]),
        )
        settled = _settle_and_retrieve_integrated(
            stage=stage,
            campaign_id=campaign_id,
            invocation_id=invocation_id,
            lifecycle_dir=lifecycle_dir,
            backend=live_backend,
            app_id=str(result.get("app_id") or ""),
            ledger_dir=ledger_dir,
            project_ledger=project_ledger,
            retrieve_dest=lifecycle_dir / "retrieved",
        )
        return {
            **result,
            "campaign_id": campaign_id,
            "invocation_id": invocation_id,
            "stage_budget": budget,
            "worker_timeout_seconds": limits["timeout_seconds"],
            **settled,
        }
    finally:
        if project_ledger is not None:
            import os

            if previous_ledger_env is None:
                os.environ.pop("ROUTERINTERP_LEDGER", None)
            else:
                os.environ["ROUTERINTERP_LEDGER"] = previous_ledger_env
        if backend is None:
            close_detached_app_context()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--run-id", help="invocation identity")
    parser.add_argument("--invocation-id")
    parser.add_argument("--campaign-id")
    parser.add_argument("--reservation-usd", type=float)
    parser.add_argument("--selected-iteration", type=int)
    parser.add_argument("--assigned-chunk")
    parser.add_argument("--assigned-component")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--settle", action="store_true")
    parser.add_argument(
        "--recover",
        action="store_true",
        help="reconnect to the persisted routing-audit app without launching",
    )
    args = parser.parse_args(argv)
    if args.recover:
        from routerinterp.representations.ipr03_r4.lifecycle import (
            ProductionModalBackend,
        )

        if args.stage == "routing_trace_audit":
            from routerinterp.representations.ipr03_r5.audit_authorization import (
                AUTHORIZED_CAMPAIGN_ID,
            )
            from routerinterp.representations.ipr03_r5.audit_recovery import (
                lifecycle_directory,
                recover_audit,
            )

            recovered = recover_audit(
                lifecycle_directory(ROOT),
                backend=ProductionModalBackend(),
                remote_volume_path=remote_output_path(
                    "routing_trace_audit", AUTHORIZED_CAMPAIGN_ID
                ),
            )
        else:
            from routerinterp.representations.ipr03_r5.campaign import safe_identity
            from routerinterp.representations.ipr03_r5.stage_recovery import (
                recover_stage,
            )

            if args.stage not in STAGES:
                raise PreflightError("recovery requires a known stage")
            recovery_invocation = args.invocation_id or args.run_id
            if not recovery_invocation:
                raise PreflightError("recovery requires an invocation identity")
            recovery_invocation = safe_identity(recovery_invocation)
            recovery_campaign = safe_identity(args.campaign_id or recovery_invocation)
            recovery_root = (
                "execution_records/ipr_03_r5_4/lifecycle"
                if args.stage == "cpu_statistical_analysis"
                else "execution_records/ipr_03_r5_1/lifecycle"
            )
            recovered = recover_stage(
                ROOT
                / recovery_root
                / args.stage
                / recovery_campaign
                / recovery_invocation,
                backend=ProductionModalBackend(),
                remote_volume_path=remote_output_path(args.stage, recovery_campaign),
                invocation_id=recovery_invocation,
                campaign_id=recovery_campaign,
            )
        print(json.dumps(recovered, indent=2, sort_keys=True, default=str))
        return 0
    if args.describe or args.stage is None:
        print(json.dumps(describe(), indent=2, sort_keys=True))
        return 0
    invocation_id = args.invocation_id or args.run_id
    campaign_id = args.campaign_id or invocation_id
    if args.settle:
        from routerinterp.representations.ipr03_r5.campaign import settle_invocation

        if not invocation_id:
            raise PreflightError("settlement requires an invocation identity")
        lifecycle_name = {
            "routing_trace_audit": "ipr_03_r5_2",
            "cpu_statistical_analysis": "ipr_03_r5_4",
        }.get(args.stage, "ipr_03_r5_1")
        settlement_path = (
            ROOT
            / "execution_records"
            / lifecycle_name
            / "lifecycle"
            / args.stage
            / campaign_id
            / invocation_id
            / "billing_settlement.json"
        )
        if not settlement_path.is_file():
            raise PreflightError("settled billing record is missing")
        settlement = json.loads(settlement_path.read_text(encoding="utf-8"))
        if not settlement.get("final_reconciliation_allowed"):
            raise PreflightError("billing settlement is not stable")
        from routerinterp.representations.ipr03_integration.settlement import (
            measured_billing_usd,
        )
        from routerinterp.representations.t011_r2.closeout import (
            append_measured_cost_to_ledger,
        )

        settled_usd = measured_billing_usd(
            {"measured_usd": settlement.get("settled_measured_usd")}
        )
        result = settle_invocation(
            args.stage,
            campaign_id=campaign_id,
            invocation_id=invocation_id,
            settled_usd=settled_usd,
        )
        result["project_ledger"] = append_measured_cost_to_ledger(
            run_id=invocation_id,
            amount_usd=settled_usd,
        )
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return 0
    require_stage_authorized(args.stage)
    if not invocation_id or args.reservation_usd is None:
        raise PreflightError(
            "stage launch requires an invocation identity and --reservation-usd"
        )
    payload: dict[str, Any] = {"resume_authorized": bool(args.resume)}
    if args.selected_iteration is not None:
        payload["selected_iteration"] = args.selected_iteration
    if args.assigned_chunk is not None:
        payload["assigned_chunk"] = args.assigned_chunk
    if args.assigned_component is not None:
        payload["assigned_component"] = args.assigned_component
    result = launch_stage(
        args.stage,
        run_id=invocation_id,
        campaign_id=campaign_id,
        payload=payload,
        reservation_usd=args.reservation_usd,
    )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PreflightError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc
