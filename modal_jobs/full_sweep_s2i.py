"""T005-S2-I unattended full-behavioral Modal execution.

Detached Modal app + cloud orchestrator so both sequential benchmarks continue
without local Mac power/network. Progress, item checkpoints, and completion
records persist on the models volume. Importing this module does not launch.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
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
from routerinterp.execution.budget_types import repo_root
from routerinterp.execution.modal_cancel import (
    is_modal_app_id,
    stop_and_verify_by_app_id,
)
from routerinterp.execution.provenance import require_verified_git_sha
from routerinterp.execution.s0_lifecycle import (
    REQUIRED_WORKSPACE_ID,
    assert_checkpoint_acquired,
)
from routerinterp.execution.s0_records import (
    promote_execution_record,
    write_runtime_record,
)
from routerinterp.fidelity.behavioral_acceptance import (
    evaluate_arc_easy_behavioral,
    evaluate_hellaswag_behavioral,
)
from routerinterp.fidelity.calibration_runtime import (
    ATTACHED_SOURCE_MODULES,
    attach_current_source_to_existing_image,
    verify_local_imports,
    write_json,
)
from routerinterp.fidelity.dataset_hash_verify import (
    archived_acquisition_hashes,
    verify_datasets_against_archive,
)
from routerinterp.fidelity.full_sweep_data import (
    CHECKPOINT_VOLUME_SUBDIR,
    FULL_SWEEP_DATA_REMOTE_DIR,
    attach_full_sweep_data_to_image,
    default_staging_dir,
    load_attached_full_sweep_paths,
    stage_full_sweep_datasets,
    volume_checkpoint_root,
)
from routerinterp.fidelity.full_sweep_job import (
    accept_arc_easy_full_result,
    accept_hellaswag_full_result,
    load_items_from_normalized_jsonl,
    make_arc_easy_store,
    make_hellaswag_store,
    run_arc_easy_paired_checkpointed,
    run_hellaswag_checkpointed,
)
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)
from routerinterp.models.full_sweep_estimate import (
    ARC_RUN_ID,
    ARC_TASK_ID,
    HS_RUN_ID,
    HS_TASK_ID,
    ORCHESTRATOR_MAX_RUNTIME_SECONDS,
    PINNED_IMAGE_ID,
    arc_easy_full_cost_plan,
    hellaswag_full_cost_plan,
    l40s_arc_easy_full_spec,
    l40s_hellaswag_full_spec,
)

S2I_EVIDENCE_DIR = Path("execution_records/t005s2i")
S2I_APP_NAME = "routerinterp-pytorch-l40s-full-behavioral-s2i"
STATUS_VOLUME_SUBDIR = f"{CHECKPOINT_VOLUME_SUBDIR}/s2i_status"
MODELS_VOLUME = DEFAULT_MODELS_VOLUME
ARTIFACT_SUBDIR = DEFAULT_ARTIFACT_SUBDIR
VOLUME_MOUNT = "/models"
WORKSPACE_ID = REQUIRED_WORKSPACE_ID

HS_SPEC = l40s_hellaswag_full_spec()
HS_KWARGS = function_kwargs_from_spec(HS_SPEC)
ARC_SPEC = l40s_arc_easy_full_spec()
ARC_KWARGS = function_kwargs_from_spec(ARC_SPEC)

# Orchestrator uses L40S and covers both sequential benchmarks in one container.
ORCH_KWARGS = {
    "cpu": HS_KWARGS["cpu"],
    "memory": HS_KWARGS["memory"],
    "gpu": HS_KWARGS["gpu"],
    "timeout": int(ORCHESTRATOR_MAX_RUNTIME_SECONDS),
    "startup_timeout": int(HS_KWARGS["startup_timeout"]),
    "retries": 0,
    "max_containers": 1,
    "min_containers": 0,
    "scaledown_window": int(HS_KWARGS["scaledown_window"]),
}

PROBE_KWARGS = {
    "cpu": 1.0,
    "memory": 1024,
    "timeout": 180,
    "startup_timeout": 120,
    "retries": 0,
    "max_containers": 1,
    "min_containers": 0,
    "scaledown_window": 5,
}

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

_s2i_runtime: dict[str, Any] | None = None


def reset_s2i_runtime() -> None:
    global _s2i_runtime
    _s2i_runtime = None


def _git_sha() -> str:
    sha, _tree = require_verified_git_sha(allow_dirty=False)
    return sha


def _evidence_dir(root: Path | None = None) -> Path:
    path = (root or repo_root()) / S2I_EVIDENCE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _status_root(volume_mount: str | Path = VOLUME_MOUNT) -> Path:
    path = Path(volume_mount) / STATUS_VOLUME_SUBDIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_status(
    name: str,
    payload: dict[str, Any],
    *,
    volume_mount: str = VOLUME_MOUNT,
) -> Path:
    path = _status_root(volume_mount) / name
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def _remote_volume_flush(*, raise_on_error: bool = True) -> dict[str, Any]:
    """Commit models volume; failures are observable (not silent)."""
    if modal is None:
        detail = {"ok": False, "error": "modal_sdk_missing"}
        if raise_on_error:
            raise RuntimeError("volume commit failed: modal SDK missing")
        return detail
    started = time.time()
    try:
        modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False).commit()
        return {
            "ok": True,
            "elapsed_seconds": time.time() - started,
            "volume": MODELS_VOLUME,
        }
    except Exception as exc:  # noqa: BLE001
        detail = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "elapsed_seconds": time.time() - started,
            "volume": MODELS_VOLUME,
        }
        if raise_on_error:
            raise RuntimeError(f"volume commit failed: {detail}") from exc
        return detail


def _validate_remote_git_sha(expected_git_sha: str) -> str:
    expected = str(expected_git_sha).strip()
    if len(expected) < 40:
        raise RuntimeError(f"expected_git_sha must be full SHA; got {expected!r}")
    env_sha = os.environ.get("ROUTERINTERP_GIT_SHA", "").strip()
    if env_sha and env_sha != expected:
        raise RuntimeError(
            f"ROUTERINTERP_GIT_SHA {env_sha!r} != expected {expected!r}"
        )
    os.environ["ROUTERINTERP_GIT_SHA"] = expected
    return expected


def _require_l40s_bf16_placement() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable before scoring")
    device_name = torch.cuda.get_device_name(0)
    dtype = torch.bfloat16
    placement = {
        "device_name": device_name,
        "dtype": str(dtype),
        "l40s": "L40S" in device_name.upper(),
        "bf16": True,
        "cuda_available": True,
        "validated_before_scoring": True,
    }
    if not placement["l40s"]:
        raise RuntimeError(f"L40S required before scoring; got {device_name!r}")
    return placement


def _verify_dataset_digest(kind: str, digest: str, archived: dict[str, Any]) -> None:
    if kind == "hellaswag":
        expected = archived["hellaswag_normalized_sha256"]
    else:
        expected = archived["arc_easy_normalized_sha256"]
    if digest != expected:
        raise RuntimeError(
            f"{kind} dataset digest {digest} != archived {expected}"
        )


def l40s_hellaswag_full_job(expected_git_sha: str) -> dict[str, Any]:
    """Remote HS body: SHA gate, placement gate, durable checkpoints, soft B1."""
    import torch

    from routerinterp.models.checkpoint import verify_local_checkpoint
    from routerinterp.models.pins import load_huginn_pins
    from routerinterp.runtime.load import load_huginn_from_artifact
    from routerinterp.runtime.tokenizer import load_checkpoint_tokenizer

    sha = _validate_remote_git_sha(expected_git_sha)
    _write_status(
        "hellaswag_inflight.json",
        {
            "status": "inflight",
            "benchmark": "hellaswag_full",
            "git_commit_sha": sha,
            "updated_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    _remote_volume_flush()

    imports = verify_local_imports()
    if not imports["ok"]:
        payload = {
            "status": "failed",
            "reason": "remote_import_unavailable",
            "import_report": imports,
            "raw_result": None,
            "preserve_raw_on_failure": True,
        }
        _write_status("hellaswag_failure.json", payload)
        _remote_volume_flush()
        return payload

    placement = _require_l40s_bf16_placement()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    pins = load_huginn_pins()
    verify_local_checkpoint(artifact, pins)
    model, meta = load_huginn_from_artifact(artifact, device=device, dtype=dtype)
    tokenizer = load_checkpoint_tokenizer(artifact)
    attached = load_attached_full_sweep_paths(FULL_SWEEP_DATA_REMOTE_DIR)
    archived = archived_acquisition_hashes()
    # Prefer attached archive pin when present; fall back to local archive file
    # baked into source for digest constants.
    items, digest = load_items_from_normalized_jsonl(
        attached["hellaswag_jsonl"], kind="hellaswag"
    )
    _verify_dataset_digest("hellaswag", digest, archived)
    if digest != attached["manifest"]["hellaswag"]["normalized_sha256"]:
        raise RuntimeError("attached HellaSwag manifest digest mismatch")

    commits: list[dict[str, Any]] = []

    def _flush() -> None:
        commits.append(_remote_volume_flush(raise_on_error=True))

    ckpt_root = volume_checkpoint_root(VOLUME_MOUNT, benchmark="hellaswag_full")
    store = make_hellaswag_store(
        ckpt_root,
        dataset_sha256=digest,
        git_commit_sha=sha,
        run_id=HS_RUN_ID,
        on_durable_flush=_flush,
        flush_every=8,
    )
    scored = run_hellaswag_checkpointed(
        model,
        tokenizer=tokenizer,
        items=items,
        store=store,
        device=device,
    )
    # Structural gates (coverage/finite); do not drop raw on B1 miss.
    accept_hellaswag_full_result(scored)
    behavioral = evaluate_hellaswag_behavioral(float(scored["acc"]))
    payload = {
        "status": "ok",
        "benchmark": "hellaswag_full",
        "git_commit_sha": sha,
        "git_sha_validated_remotely": True,
        "result": scored,
        "behavioral_acceptance": behavioral,
        "behavioral_thresholds_passed": bool(behavioral["ok"]),
        "placement": placement,
        "load_meta": meta if isinstance(meta, dict) else {"meta": meta},
        "dataset_sha256": digest,
        "dataset_hash_verified_against_archive": True,
        "checkpoint_root": str(ckpt_root),
        "volume_commits": {
            "n": len(commits),
            "all_ok": all(c.get("ok") for c in commits),
            "last": commits[-1] if commits else None,
        },
        "preserve_raw_on_failure": True,
        "no_checkpoint_redownload": True,
        "no_remote_parquet_download": True,
        "image_id_expected": PINNED_IMAGE_ID,
        "retries": 0,
    }
    _write_status("hellaswag_complete.json", payload)
    # Also persist a slim summary without full details for reconnect polling.
    slim = dict(payload)
    slim["result"] = {
        k: v for k, v in scored.items() if k != "details"
    }
    slim["result"]["n_details"] = len(scored.get("details") or [])
    _write_status("hellaswag_complete_slim.json", slim)
    _remote_volume_flush()
    return payload


def l40s_arc_easy_paired_full_job(expected_git_sha: str) -> dict[str, Any]:
    """Remote ARC body: SHA gate, placement gate, durable checkpoints, soft B2."""
    import torch

    from routerinterp.models.checkpoint import verify_local_checkpoint
    from routerinterp.models.pins import load_huginn_pins
    from routerinterp.runtime.load import load_huginn_from_artifact
    from routerinterp.runtime.tokenizer import load_checkpoint_tokenizer

    sha = _validate_remote_git_sha(expected_git_sha)
    _write_status(
        "arc_easy_inflight.json",
        {
            "status": "inflight",
            "benchmark": "arc_easy_paired_full",
            "git_commit_sha": sha,
            "updated_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    _remote_volume_flush()

    imports = verify_local_imports()
    if not imports["ok"]:
        payload = {
            "status": "failed",
            "reason": "remote_import_unavailable",
            "import_report": imports,
            "raw_result": None,
            "preserve_raw_on_failure": True,
        }
        _write_status("arc_easy_failure.json", payload)
        _remote_volume_flush()
        return payload

    placement = _require_l40s_bf16_placement()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    artifact = Path(VOLUME_MOUNT) / ARTIFACT_SUBDIR
    pins = load_huginn_pins()
    verify_local_checkpoint(artifact, pins)
    model, meta = load_huginn_from_artifact(artifact, device=device, dtype=dtype)
    tokenizer = load_checkpoint_tokenizer(artifact)
    attached = load_attached_full_sweep_paths(FULL_SWEEP_DATA_REMOTE_DIR)
    archived = archived_acquisition_hashes()
    items, digest = load_items_from_normalized_jsonl(
        attached["arc_easy_jsonl"], kind="arc_easy"
    )
    _verify_dataset_digest("arc_easy", digest, archived)
    if digest != attached["manifest"]["arc_easy"]["normalized_sha256"]:
        raise RuntimeError("attached ARC manifest digest mismatch")

    commits: list[dict[str, Any]] = []

    def _flush() -> None:
        commits.append(_remote_volume_flush(raise_on_error=True))

    ckpt_root = volume_checkpoint_root(
        VOLUME_MOUNT, benchmark="arc_easy_paired_full"
    )
    store = make_arc_easy_store(
        ckpt_root,
        dataset_sha256=digest,
        git_commit_sha=sha,
        run_id=ARC_RUN_ID,
        on_durable_flush=_flush,
        flush_every=8,
    )
    scored = run_arc_easy_paired_checkpointed(
        model,
        tokenizer=tokenizer,
        items=items,
        store=store,
        device=device,
    )
    accept_arc_easy_full_result(scored)
    behavioral = evaluate_arc_easy_behavioral(float(scored["delta_pp"]))
    payload = {
        "status": "ok",
        "benchmark": "arc_easy_paired_full",
        "git_commit_sha": sha,
        "git_sha_validated_remotely": True,
        "result": scored,
        "behavioral_acceptance": behavioral,
        "behavioral_thresholds_passed": bool(behavioral["ok"]),
        "placement": placement,
        "load_meta": meta if isinstance(meta, dict) else {"meta": meta},
        "dataset_sha256": digest,
        "dataset_hash_verified_against_archive": True,
        "checkpoint_root": str(ckpt_root),
        "volume_commits": {
            "n": len(commits),
            "all_ok": all(c.get("ok") for c in commits),
            "last": commits[-1] if commits else None,
        },
        "preserve_raw_on_failure": True,
        "appendix_c_paired": True,
        "no_checkpoint_redownload": True,
        "no_remote_parquet_download": True,
        "image_id_expected": PINNED_IMAGE_ID,
        "retries": 0,
    }
    _write_status("arc_easy_complete.json", payload)
    slim = dict(payload)
    slim_result = {
        k: v
        for k, v in scored.items()
        if k not in {"baseline", "frozen"}
    }
    slim_result["baseline"] = {
        k: v for k, v in (scored.get("baseline") or {}).items() if k != "details"
    }
    slim_result["frozen"] = {
        k: v for k, v in (scored.get("frozen") or {}).items() if k != "details"
    }
    slim["result"] = slim_result
    _write_status("arc_easy_complete_slim.json", slim)
    _remote_volume_flush()
    return payload


def disconnect_resilience_probe(expected_git_sha: str) -> dict[str, Any]:
    """Cloud probe: write volume status, sleep, commit — survives local detach."""
    sha = _validate_remote_git_sha(expected_git_sha)
    marker = {
        "status": "probe_running",
        "git_commit_sha": sha,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "pid": os.getpid(),
    }
    _write_status("disconnect_probe.json", marker)
    commit1 = _remote_volume_flush(raise_on_error=True)
    time.sleep(15.0)
    marker["status"] = "probe_ok"
    marker["finished_at_utc"] = datetime.now(UTC).isoformat()
    marker["commit_before_sleep"] = commit1
    _write_status("disconnect_probe.json", marker)
    commit2 = _remote_volume_flush(raise_on_error=True)
    marker["commit_after_sleep"] = commit2
    _write_status("disconnect_probe.json", marker)
    _remote_volume_flush(raise_on_error=True)
    return {
        "ok": True,
        "git_commit_sha": sha,
        "volume_commits_ok": True,
        "marker": marker,
        "unattended_capable": True,
    }


def sequential_full_behavioral_orchestrator(expected_git_sha: str) -> dict[str, Any]:
    """Single L40S container: HS then ARC in-process (unattended sequential).

    Runs both benchmarks in one detached GPU task so sequencing does not depend
    on local Mac connectivity or cross-function ``from_name`` lookup. Cloud
    timeout = ORCHESTRATOR_MAX_RUNTIME_SECONDS. Progress is checkpointed to the
    models volume after each item and after each benchmark.
    """
    sha = _validate_remote_git_sha(expected_git_sha)
    started = datetime.now(UTC).isoformat()
    _write_status(
        "orchestrator_inflight.json",
        {
            "status": "inflight",
            "phase": "hellaswag_full",
            "git_commit_sha": sha,
            "started_at_utc": started,
            "execution_mode": "single_l40s_sequential_inprocess",
        },
    )
    _remote_volume_flush()

    hs_result = l40s_hellaswag_full_job(sha)
    _write_status(
        "orchestrator_inflight.json",
        {
            "status": "inflight",
            "phase": "arc_easy_paired_full",
            "git_commit_sha": sha,
            "hellaswag_status": hs_result.get("status"),
            "hellaswag_behavioral_ok": hs_result.get("behavioral_thresholds_passed"),
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "execution_mode": "single_l40s_sequential_inprocess",
        },
    )
    _remote_volume_flush()

    arc_result = l40s_arc_easy_paired_full_job(sha)
    finished = datetime.now(UTC).isoformat()
    summary = {
        "status": "ok",
        "task_id": "T005-S2-I",
        "git_commit_sha": sha,
        "git_sha_validated_remotely": True,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "hellaswag": hs_result,
        "arc_easy": arc_result,
        "sequential": True,
        "unattended": True,
        "execution_mode": "single_l40s_sequential_inprocess",
        "retries": 0,
        "no_T006": True,
        "behavioral": {
            "hellaswag_ok": bool(hs_result.get("behavioral_thresholds_passed")),
            "arc_easy_ok": bool(arc_result.get("behavioral_thresholds_passed")),
            "thresholds_relaxed": False,
        },
        "preserve_raw_on_failure": True,
    }
    # Full payloads (item details) stay on the volume; return slim to the caller.
    _write_status("orchestrator_complete.json", summary)
    slim = {
        **{k: v for k, v in summary.items() if k not in {"hellaswag", "arc_easy"}},
        "hellaswag": {k: v for k, v in hs_result.items() if k != "result"},
        "arc_easy": {k: v for k, v in arc_result.items() if k != "result"},
        "volume_full_results": (
            f"{MODELS_VOLUME}:/{STATUS_VOLUME_SUBDIR}/"
            "orchestrator_complete.json"
        ),
    }
    if isinstance(hs_result.get("result"), dict):
        slim["hellaswag"]["acc"] = hs_result["result"].get("acc")
        slim["hellaswag"]["n"] = hs_result["result"].get("n")
        slim["hellaswag"]["coverage"] = hs_result["result"].get("coverage")
        slim["hellaswag"]["checkpoint_root"] = hs_result.get("checkpoint_root")
    if isinstance(arc_result.get("result"), dict):
        slim["arc_easy"]["delta_pp"] = arc_result["result"].get("delta_pp")
        slim["arc_easy"]["coverage"] = arc_result["result"].get("coverage")
        slim["arc_easy"]["paired_item_alignment_ok"] = arc_result["result"].get(
            "paired_item_alignment_ok"
        )
        slim["arc_easy"]["checkpoint_root"] = arc_result.get("checkpoint_root")
        b = arc_result["result"].get("baseline") or {}
        f = arc_result["result"].get("frozen") or {}
        slim["arc_easy"]["baseline_acc"] = b.get("acc")
        slim["arc_easy"]["frozen_acc"] = f.get("acc")
    _write_status("orchestrator_complete_slim.json", slim)
    _remote_volume_flush()
    return slim


def assert_s2i_resources_equal() -> tuple[ResourceSpec, ResourceSpec]:
    if function_kwargs_from_spec(HS_SPEC) != HS_KWARGS:
        raise PreflightError("HS kwargs drifted from HS_SPEC")
    if function_kwargs_from_spec(ARC_SPEC) != ARC_KWARGS:
        raise PreflightError("ARC kwargs drifted from ARC_SPEC")
    hs_matches = [
        r for r in load_approvals() if r.task_id == HS_TASK_ID and r.run_id == HS_RUN_ID
    ]
    arc_matches = [
        r
        for r in load_approvals()
        if r.task_id == ARC_TASK_ID and r.run_id == ARC_RUN_ID
    ]
    if len(hs_matches) != 1 or len(arc_matches) != 1:
        raise PreflightError("expected one HS and one ARC approval row")
    if hs_matches[0].resource_envelope() != HS_SPEC:
        raise PreflightError("HS approval envelope != application resources")
    if arc_matches[0].resource_envelope() != ARC_SPEC:
        raise PreflightError("ARC approval envelope != application resources")
    if not is_activatable(hs_matches[0]) or not is_activatable(arc_matches[0]):
        raise PreflightError("S2-I authorizations must be active")
    return HS_SPEC, ARC_SPEC


def get_s2i_runtime(
    *,
    image_id: str | None = PINNED_IMAGE_ID,
    staging_dir: Path | str | None = None,
) -> dict[str, Any]:
    global _s2i_runtime
    if _s2i_runtime is not None:
        return _s2i_runtime
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    assert_s2i_resources_equal()
    staged = stage_full_sweep_datasets(
        dest=Path(staging_dir) if staging_dir else default_staging_dir()
    )
    volume = modal.Volume.from_name(MODELS_VOLUME, create_if_missing=False)
    if image_id:
        image = modal.Image.from_id(image_id)
        image = attach_current_source_to_existing_image(image)
    else:
        from modal_jobs.pytorch_runtime import _build_image

        image = _build_image(modal)
    image = attach_full_sweep_data_to_image(image, staged["staging_dir"])
    app = modal.App(name=S2I_APP_NAME)
    hs_job = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **HS_KWARGS,
    )(l40s_hellaswag_full_job)
    arc_job = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **ARC_KWARGS,
    )(l40s_arc_easy_paired_full_job)
    orch = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **ORCH_KWARGS,
    )(sequential_full_behavioral_orchestrator)
    probe = app.function(
        image=image,
        volumes={VOLUME_MOUNT: volume},
        **PROBE_KWARGS,
    )(disconnect_resilience_probe)
    _s2i_runtime = {
        "app": app,
        "image": image,
        "image_id": image_id,
        "source_attach": list(ATTACHED_SOURCE_MODULES),
        "full_sweep_data": staged,
        "models_volume": volume,
        "hellaswag_job": hs_job,
        "arc_job": arc_job,
        "orchestrator": orch,
        "probe": probe,
        "app_name": S2I_APP_NAME,
    }
    return _s2i_runtime


def consume_s2i_authorizations() -> dict[str, Any]:
    from routerinterp.execution.approvals import Ledger, exclusive_ledger, ledger_path
    from routerinterp.execution.budget import validate_preflight
    from routerinterp.execution.s0_lifecycle import assert_live_workspace

    assert_checkpoint_acquired()
    assert_s2i_resources_equal()
    _ = assert_live_workspace()
    path = ledger_path()
    consumed: dict[str, float] = {}
    with exclusive_ledger(path):
        ledger = Ledger.load(path)
        for task_id, run_id, spec, plan_fn in (
            (HS_TASK_ID, HS_RUN_ID, HS_SPEC, hellaswag_full_cost_plan),
            (ARC_TASK_ID, ARC_RUN_ID, ARC_SPEC, arc_easy_full_cost_plan),
        ):
            auth = Authorization(task_id=task_id, run_id=run_id)
            estimate = validate_preflight(
                auth,
                spec,
                application_spec=spec,
                ledger=ledger,
            )
            record = lookup_approval(task_id, run_id)
            amount = float(estimate.total_usd)
            if amount > float(record.max_budget_usd) + 1e-9:
                raise PreflightError(
                    f"{run_id}: estimated ${amount:.6f} exceeds ceiling "
                    f"${record.max_budget_usd:.6f}"
                )
            ledger.consume(record, amount)
            consumed[run_id] = amount
            _ = plan_fn
    return {
        "consumed_usd": consumed,
        "total_usd": sum(consumed.values()),
        "hellaswag_run_id": HS_RUN_ID,
        "arc_easy_run_id": ARC_RUN_ID,
    }


def reconnect_commands(app_id: str, function_call_id: str) -> dict[str, str]:
    return {
        "function_call_get": (
            "python -c \"from modal.functions import FunctionCall; "
            f"r=FunctionCall.from_id({function_call_id!r}).get(timeout=0); "
            "print(r if r is not None else 'pending')\""
        ),
        "function_call_wait": (
            "python -c \"from modal.functions import FunctionCall; "
            f"print(FunctionCall.from_id({function_call_id!r}).get())\""
        ),
        "modal_app_list": "modal app list",
        "modal_app_logs": f"modal app logs {app_id}",
        "volume_status_hint": (
            f"Status JSON under volume {MODELS_VOLUME}:/{STATUS_VOLUME_SUBDIR}/"
        ),
    }


def verify_disconnect_resilience(
    *, expected_git_sha: str | None = None
) -> dict[str, Any]:
    """Spawn probe under detach=True, exit local context, reconnect by call id."""
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    from modal.functions import FunctionCall

    sha = expected_git_sha or _git_sha()
    runtime = get_s2i_runtime()
    app = runtime["app"]
    volume = runtime["models_volume"]
    volume.hydrate()
    volume.info()
    with app.run(detach=True):
        app_id = str(getattr(app, "app_id", "") or "")
        call = runtime["probe"].spawn(sha)
        call_id = str(call.object_id)
        launch = {
            "app_id": app_id,
            "function_call_id": call_id,
            "detached": True,
            "git_commit_sha": sha,
            "launched_at_utc": datetime.now(UTC).isoformat(),
            "reconnect": reconnect_commands(app_id, call_id),
        }
        write_json(_evidence_dir() / "disconnect_probe_launch.json", launch)
    # Local context closed; app remains DETACHED. Reconnect.
    time.sleep(2.0)
    result = FunctionCall.from_id(call_id).get(timeout=180)
    out = {
        "ok": bool(result and result.get("ok")),
        "launch": launch,
        "result": result,
        "reconnect_verified": True,
        "unattended_capable": True,
    }
    write_json(_evidence_dir() / "disconnect_probe_result.json", out)
    if not out["ok"]:
        raise RuntimeError(f"disconnect resilience probe failed: {out!r}")
    # Stop the detached probe app to avoid orphan spend.
    if is_modal_app_id(app_id):
        stop = stop_and_verify_by_app_id(app_id)
        out["probe_app_stop"] = stop
        write_json(_evidence_dir() / "disconnect_probe_result.json", out)
    return out


def launch_detached_sequential(
    *,
    expected_git_sha: str | None = None,
    consume: bool = True,
) -> dict[str, Any]:
    """Consume auths (optional), spawn cloud orchestrator under detach=True."""
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    sha = expected_git_sha or _git_sha()
    datasets = verify_datasets_against_archive()
    if not datasets.get("ok"):
        raise PreflightError(f"dataset hash verification failed: {datasets!r}")

    consumed = consume_s2i_authorizations() if consume else {"skipped": True}
    runtime = get_s2i_runtime()
    app = runtime["app"]
    volume = runtime["models_volume"]
    volume.hydrate()
    volume.info()

    with app.run(detach=True):
        app_id = str(getattr(app, "app_id", "") or "")
        if not is_modal_app_id(app_id):
            raise RuntimeError(f"missing Modal app_id after detach run: {app_id!r}")
        call = runtime["orchestrator"].spawn(sha)
        call_id = str(call.object_id)
        launch = {
            "status": "detached_running",
            "task_id": "T005-S2-I",
            "app_id": app_id,
            "app_name": S2I_APP_NAME,
            "function_call_id": call_id,
            "orchestrator_qualname": (
                sequential_full_behavioral_orchestrator.__qualname__
            ),
            "git_commit_sha": sha,
            "git_sha_transmitted": True,
            "detached": True,
            "unattended": True,
            "sequential": True,
            "consumed": consumed,
            "dataset_hash_verification": datasets,
            "launched_at_utc": datetime.now(UTC).isoformat(),
            "reconnect": reconnect_commands(app_id, call_id),
            "volume_status_dir": f"{MODELS_VOLUME}:/{STATUS_VOLUME_SUBDIR}",
            "no_automatic_retries": True,
            "no_T006": True,
        }
        write_runtime_record("t005s2i_detached_launch.json", launch)
        promote_execution_record("t005s2i_detached_launch.json", launch)
        write_json(_evidence_dir() / "detached_launch.json", launch)
        write_json(_evidence_dir() / "reconnect_commands.json", launch["reconnect"])
    return launch


def poll_function_call(
    function_call_id: str,
    *,
    timeout_seconds: float | None = None,
) -> Any:
    from modal.functions import FunctionCall

    return FunctionCall.from_id(function_call_id).get(timeout=timeout_seconds)


def construct_s2i_pipeline_locally() -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("modal SDK is not installed")
    reset_s2i_runtime()
    hs_spec, arc_spec = assert_s2i_resources_equal()
    return {
        "app_name": S2I_APP_NAME,
        "status": "active",
        "authorized": True,
        "detached_unattended": True,
        "requires_remote_git_sha_validation": True,
        "requires_volume_commit_observability": True,
        "requires_placement_before_scoring": True,
        "requires_dataset_archive_hash_match": True,
        "preserve_raw_on_behavioral_fail": True,
        "orchestrator_timeout_seconds": ORCHESTRATOR_MAX_RUNTIME_SECONDS,
        "hellaswag": {
            "run_id": HS_RUN_ID,
            "resource_spec": hs_spec.__dict__,
            "cost_plan": hellaswag_full_cost_plan(),
        },
        "arc_easy": {
            "run_id": ARC_RUN_ID,
            "resource_spec": arc_spec.__dict__,
            "cost_plan": arc_easy_full_cost_plan(),
        },
        "no_T006": True,
        "no_automatic_retries": True,
    }
