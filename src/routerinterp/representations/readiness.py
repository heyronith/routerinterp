"""T010 execution-readiness checks used by the T010-B full launch path."""

from __future__ import annotations

import hashlib
import inspect
import json
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from routerinterp.datasets.paths import repo_root
from routerinterp.datasets.vad import (
    EXPECTED_LEXICON_SHA256,
    extracted_root,
    verify_local_lexicon,
)
from routerinterp.execution.approvals import Ledger
from routerinterp.execution.budget import PreflightError, function_kwargs_from_spec
from routerinterp.execution.modal_cancel import verify_modal_sdk_cancel_interfaces
from routerinterp.execution.s0_lifecycle import assert_checkpoint_acquired
from routerinterp.fidelity.numerical_policy import POLICY_ID
from routerinterp.models.checkpoint import (
    DEFAULT_ARTIFACT_SUBDIR,
    DEFAULT_MODELS_VOLUME,
)
from routerinterp.models.pins import load_huginn_pins
from routerinterp.representations.authorization import budget_status
from routerinterp.representations.identity import TOKENIZER_JSON_SHA256
from routerinterp.representations.spec import (
    AUTHORIZED_EXPENDITURE_USD,
    BASELINE,
    CUMULATIVE_CEILING_USD,
    FULL_RUN_DISABLED,
    LEXICON_REMOTE_PATH,
    PINNED_IMAGE_ID,
    PINNED_TORCH_CUDA,
    R2_SMOKE_RUN_ID,
    R4_SMOKE_RUN_ID,
    R6_SMOKE_RUN_ID,
    R8_SMOKE_RUN_ID,
    SMOKE_RUN_ID,
    T010_B_R1_PAID_EXECUTION_AUTHORIZED,
    locked_extraction_policy,
)

CHECKPOINT_REMOTE_FILES = (
    "moe_huginn/500b/artifact_manifest.json",
    "moe_huginn/500b/config.json",
    "moe_huginn/500b/model.safetensors.index.json",
    "moe_huginn/500b/model-00001-of-00004.safetensors",
    "moe_huginn/500b/model-00002-of-00004.safetensors",
    "moe_huginn/500b/model-00003-of-00004.safetensors",
    "moe_huginn/500b/model-00004-of-00004.safetensors",
    "moe_huginn/500b/tokenizer/tokenizer.json",
    "moe_huginn/500b/tokenizer/tokenizer_config.json",
    "moe_huginn/500b/tokenizer/special_tokens_map.json",
)


def new_attempt_id() -> str:
    return uuid.uuid4().hex


def monitor_root_for_attempt(attempt_id: str) -> Path:
    if not attempt_id or "/" in attempt_id or ".." in attempt_id:
        raise PreflightError(f"invalid execution-attempt ID: {attempt_id!r}")
    return Path(tempfile.gettempdir()) / "routerinterp_t010_monitor" / attempt_id


def volume_output_subdir_for_attempt(attempt_id: str) -> str:
    if not attempt_id or "/" in attempt_id or ".." in attempt_id:
        raise PreflightError(f"invalid execution-attempt ID: {attempt_id!r}")
    return f"t010/attempts/{attempt_id}/extraction"


def volume_retrieval_subdir_for_attempt(attempt_id: str) -> str:
    if not attempt_id or "/" in attempt_id or ".." in attempt_id:
        raise PreflightError(f"invalid execution-attempt ID: {attempt_id!r}")
    return f"t010/attempts/{attempt_id}/retrieval_fixture"


def evidence_dir_for_attempt(attempt_id: str, *, root: Path | None = None) -> Path:
    if not attempt_id or "/" in attempt_id or ".." in attempt_id:
        raise PreflightError(f"invalid execution-attempt ID: {attempt_id!r}")
    base = root if root is not None else Path.cwd()
    return base / "execution_records" / "t010_b_r1" / attempt_id


def volume_file_sha256(volume: Any, remote_path: str) -> str:
    digest = hashlib.sha256()
    try:
        chunks = volume.read_file(remote_path)
    except FileNotFoundError as exc:
        raise PreflightError(f"remote file missing: {remote_path}") from exc
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def _cached_listdir(volume: Any, path: str) -> list[Any]:
    cache = getattr(volume, "_routerinterp_listdir_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        try:
            volume._routerinterp_listdir_cache = cache
        except Exception:  # noqa: BLE001
            cache = None
    if cache is not None and path in cache:
        return cache[path]
    entries = list(volume.listdir(path))
    if cache is not None:
        cache[path] = entries
    return entries


def _remote_file_exists(volume: Any, remote_path: str) -> bool:
    parent = str(Path(remote_path).parent).replace("\\", "/")
    name = Path(remote_path).name
    try:
        entries = _cached_listdir(volume, parent)
    except (FileNotFoundError, Exception) as exc:  # noqa: BLE001
        message = str(exc).lower()
        if "not found" in message or "no such file" in message:
            return False
        if isinstance(exc, FileNotFoundError):
            return False
        raise
    for entry in entries:
        path = str(getattr(entry, "path", entry))
        if path.rstrip("/").endswith(name) or path.rstrip("/") == remote_path:
            return True
    return False


def stage_verified_lexicon(volume: Any) -> dict[str, Any]:
    """Reuse a matching remote lexicon; reject mismatches; upload only if absent."""
    report = verify_local_lexicon(download=False)
    if not report.get("ok"):
        raise PreflightError("NRC VAD lexicon verification failed before launch")
    local = extracted_root() / "NRC-VAD-Lexicon-v2.1.txt"
    digest = hashlib.sha256(local.read_bytes()).hexdigest()
    if digest != EXPECTED_LEXICON_SHA256:
        raise PreflightError("NRC VAD lexicon SHA-256 mismatch before launch")
    remote = LEXICON_REMOTE_PATH
    if _remote_file_exists(volume, remote):
        remote_sha = volume_file_sha256(volume, remote)
        if remote_sha != EXPECTED_LEXICON_SHA256:
            raise PreflightError(
                "remote NRC lexicon checksum mismatch; refusing reuse and overwrite"
            )
        return {
            "ok": True,
            "action": "reused",
            "local_path": str(local),
            "remote_path": remote,
            "sha256": digest,
            "remote_sha256": remote_sha,
        }
    with volume.batch_upload() as batch:
        batch.put_file(str(local), remote)
    remote_sha = volume_file_sha256(volume, remote)
    if remote_sha != EXPECTED_LEXICON_SHA256:
        raise PreflightError("uploaded NRC lexicon checksum mismatch")
    return {
        "ok": True,
        "action": "uploaded",
        "local_path": str(local),
        "remote_path": remote,
        "sha256": digest,
        "remote_sha256": remote_sha,
    }


def inspect_remote_lexicon(volume: Any) -> dict[str, Any]:
    report = verify_local_lexicon(download=False)
    local = extracted_root() / "NRC-VAD-Lexicon-v2.1.txt"
    local_sha = (
        hashlib.sha256(local.read_bytes()).hexdigest() if local.is_file() else None
    )
    exists = _remote_file_exists(volume, LEXICON_REMOTE_PATH)
    remote_sha = (
        volume_file_sha256(volume, LEXICON_REMOTE_PATH) if exists else None
    )
    match = bool(exists and remote_sha == EXPECTED_LEXICON_SHA256)
    if exists and not match:
        raise PreflightError(
            "remote NRC lexicon checksum mismatch; refusing reuse and overwrite"
        )
    return {
        "ok": bool(report.get("ok") and local_sha == EXPECTED_LEXICON_SHA256),
        "local_ok": bool(report.get("ok")),
        "local_sha256": local_sha,
        "remote_exists": exists,
        "remote_sha256": remote_sha,
        "reuse_if_present": match or not exists,
        "expected_sha256": EXPECTED_LEXICON_SHA256,
    }


def inspect_volume_checkpoint(volume: Any) -> dict[str, Any]:
    missing: list[str] = []
    present: list[str] = []
    for remote in CHECKPOINT_REMOTE_FILES:
        if _remote_file_exists(volume, remote):
            present.append(remote)
        else:
            missing.append(remote)
    tokenizer_sha = None
    tokenizer_ok = False
    if "moe_huginn/500b/tokenizer/tokenizer.json" in present:
        tokenizer_sha = volume_file_sha256(
            volume, "moe_huginn/500b/tokenizer/tokenizer.json"
        )
        tokenizer_ok = tokenizer_sha == TOKENIZER_JSON_SHA256
    pins = load_huginn_pins()
    ok = not missing and tokenizer_ok
    if missing:
        raise PreflightError(f"checkpoint volume files missing: {missing}")
    if not tokenizer_ok:
        raise PreflightError("volume tokenizer.json SHA-256 mismatch")
    return {
        "ok": ok,
        "present": present,
        "missing": missing,
        "tokenizer_json_sha256": tokenizer_sha,
        "expected_tokenizer_json_sha256": TOKENIZER_JSON_SHA256,
        "hub_revision": pins.hub_revision,
        "manifest_sha256": pins.manifest_sha256,
        "artifact_subdir": DEFAULT_ARTIFACT_SUBDIR,
        "volume_name": DEFAULT_MODELS_VOLUME,
    }


def _modal_bin() -> str:
    candidate = Path(sys.executable).with_name("modal")
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("modal")
    if not found:
        raise PreflightError("modal CLI is not available")
    return found


def _run(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def inspect_launch_sdk_surface(*, modal_module: Any | None = None) -> dict[str, Any]:
    """Inspect Modal 1.7.0 launch APIs used by the production path."""
    import inspect

    if modal_module is None:
        try:
            import modal as modal_module
        except ImportError as exc:  # pragma: no cover
            raise PreflightError("modal SDK is not installed") from exc
    version = getattr(modal_module, "__version__", None)
    volume_cls = getattr(modal_module, "Volume", None)
    image_cls = getattr(modal_module, "Image", None)
    app_cls = getattr(modal_module, "App", None)
    if volume_cls is None or image_cls is None or app_cls is None:
        raise PreflightError("Modal launch classes are missing from the SDK")
    signatures = {
        "Volume.from_name": str(inspect.signature(volume_cls.from_name)),
        "Volume.hydrate": str(inspect.signature(volume_cls.hydrate)),
        "Volume.info": str(inspect.signature(volume_cls.info)),
        "Volume.listdir": str(inspect.signature(volume_cls.listdir)),
        "Volume.read_file": str(inspect.signature(volume_cls.read_file)),
        "Volume.batch_upload": str(inspect.signature(volume_cls.batch_upload)),
        "Image.from_id": str(inspect.signature(image_cls.from_id)),
        "App.run": str(inspect.signature(app_cls.run)),
    }
    required_tokens = {
        "Volume.from_name": "create_if_missing",
        "Volume.listdir": "path",
        "Volume.read_file": "path",
        "Volume.batch_upload": "force",
        "Image.from_id": "image_id",
        "App.run": "detach",
    }
    missing = [
        name
        for name, token in required_tokens.items()
        if token not in signatures[name]
    ]
    ok = version == "1.7.0" and not missing
    if not ok:
        raise PreflightError(
            f"Modal launch SDK surface incompatible: version={version!r} "
            f"missing={missing}"
        )
    return {
        "ok": True,
        "sdk_version": version,
        "signatures": signatures,
        "required_tokens": required_tokens,
        "batch_upload_force_default": "False" in signatures["Volume.batch_upload"]
        or "force: bool = False" in signatures["Volume.batch_upload"],
    }


def inspect_production_launch_path() -> dict[str, Any]:
    """Document the production launch order without contacting Modal."""
    from modal_jobs import t010_runtime

    from routerinterp.representations.job import execute_extraction_lifecycle

    lifecycle = inspect.getsource(execute_extraction_lifecycle)
    create_app = inspect.getsource(t010_runtime.create_detached_app)
    upload = inspect.getsource(t010_runtime._upload_verified_lexicon)
    spawn = inspect.getsource(t010_runtime.spawn_detached_extraction)
    refuse_at = lifecycle.index("T010_B_R1_PAID_EXECUTION_AUTHORIZED")
    preflight_at = lifecycle.index("production_noncompute_preflight")
    consume_at = lifecycle.index("_consume_gate_authorization")
    create_at = lifecycle.index("create_app")
    staging_ok = (
        "_upload_verified_lexicon" in create_app
        and "stage_verified_lexicon" in upload
    )
    return {
        "ok": bool(
            refuse_at < preflight_at < consume_at < create_at
            and staging_ok
            and "open_detached_app_context" in create_app
            and "attempt_id" in spawn
            and "execution_records" in spawn
            and "t010_b_r1" in spawn
        ),
        "order": [
            "refuse_if_additional_paid_execution_unauthorized",
            "production_noncompute_preflight",
            "consume_authorization",
            "create_detached_app",
            "stage_verified_lexicon",
            "open_detached_app_context",
            "monitor_register_and_ack",
            "spawn_detached_extraction",
        ],
        "lexicon_staging_idempotent": staging_ok,
        "attempt_isolated_evidence": (
            "t010_b_r1" in spawn and "attempt_id" in spawn
        ),
        "additional_paid_execution_authorized": (
            T010_B_R1_PAID_EXECUTION_AUTHORIZED
        ),
    }


def inspect_modal_environment(*, volume: Any | None = None) -> dict[str, Any]:
    """Non-compute inspection of the live Modal environment."""
    sdk = verify_modal_sdk_cancel_interfaces()
    launch_sdk = inspect_launch_sdk_surface()
    modal_bin = _modal_bin()
    profile = _run([modal_bin, "profile", "current"])
    volumes = _run([modal_bin, "volume", "list"])
    apps = _run([modal_bin, "app", "list", "--json"])
    billing = _run(
        [
            modal_bin,
            "billing",
            "report",
            "--for",
            "today",
            "--resolution",
            "h",
            "--show-resources",
            "--json",
        ]
    )
    image_lookup: dict[str, Any]
    selected = volume
    try:
        import modal
    except ImportError as exc:  # pragma: no cover
        raise PreflightError("modal SDK is not installed") from exc
    if selected is None:
        selected = modal.Volume.from_name(
            DEFAULT_MODELS_VOLUME, create_if_missing=False
        )
        selected.hydrate()
        volume_info = selected.info()
    else:
        volume_info = selected.info() if hasattr(selected, "info") else None
    try:
        image = modal.Image.from_id(PINNED_IMAGE_ID)
        image_lookup = {
            "ok": True,
            "image_id": PINNED_IMAGE_ID,
            "object_id": str(getattr(image, "object_id", PINNED_IMAGE_ID)),
        }
    except Exception as exc:  # noqa: BLE001
        image_lookup = {
            "ok": False,
            "image_id": PINNED_IMAGE_ID,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    workspace = (profile.get("stdout") or "").strip()
    volume_names_ok = DEFAULT_MODELS_VOLUME in (volumes.get("stdout") or "")
    checkpoint = inspect_volume_checkpoint(selected)
    lexicon = inspect_remote_lexicon(selected)
    extraction_listing = _run(
        [modal_bin, "volume", "ls", DEFAULT_MODELS_VOLUME, "t010"]
    )
    leftover_monitor = Path(tempfile.gettempdir()) / "routerinterp_t010_monitor"
    return {
        "ok": bool(
            sdk.get("ok")
            and launch_sdk.get("ok")
            and workspace == "ronithworks"
            and volume_names_ok
            and checkpoint.get("ok")
            and lexicon.get("ok")
            and image_lookup.get("ok")
        ),
        "workspace": workspace,
        "sdk": sdk,
        "launch_sdk": launch_sdk,
        "pinned_image_id": PINNED_IMAGE_ID,
        "pinned_torch_cuda": PINNED_TORCH_CUDA,
        "image_lookup": image_lookup,
        "volume_info": str(volume_info),
        "volume_list": volumes,
        "models_volume_present": volume_names_ok,
        "checkpoint": checkpoint,
        "lexicon": lexicon,
        "t010_listing": extraction_listing,
        "legacy_shared_monitor_dir": str(leftover_monitor),
        "legacy_shared_monitor_exists": leftover_monitor.is_dir(),
        "apps": apps,
        "billing": {
            "returncode": billing["returncode"],
            "stderr": billing["stderr"],
            "stdout": billing.get("stdout") or "",
            "raw_available": bool((billing.get("stdout") or "").strip()),
        },
        "gpu_jobs_executed": False,
        "paid_execution": False,
    }


def production_noncompute_preflight(
    *,
    contact_modal: bool,
    attempt_id: str | None = None,
    volume: Any | None = None,
) -> dict[str, Any]:
    """All feasible non-compute checks. Does not consume authorization."""
    attempt = attempt_id or new_attempt_id()
    ledger_before = {
        "consumed": dict(Ledger.load().consumed),
        "reserved": dict(Ledger.load().reserved),
    }
    checkpoint_record = None
    lexicon_local = None
    if contact_modal:
        checkpoint_record = assert_checkpoint_acquired()
        lexicon_local = verify_local_lexicon(download=False)
        if not lexicon_local.get("ok"):
            raise PreflightError("NRC VAD lexicon verification failed")
    sdk = verify_modal_sdk_cancel_interfaces()
    launch_sdk = inspect_launch_sdk_surface()
    launch_path = inspect_production_launch_path()
    if not launch_path.get("ok"):
        raise PreflightError(f"production launch path preflight failed: {launch_path}")
    from routerinterp.representations.job import (
        full_resource_envelope,
        full_resource_spec,
    )

    envelope = full_resource_envelope()
    kwargs = function_kwargs_from_spec(full_resource_spec())
    destinations = {
        "attempt_id": attempt,
        "monitor_root": str(monitor_root_for_attempt(attempt)),
        "volume_output_subdir": volume_output_subdir_for_attempt(attempt),
        "evidence_dir": str(evidence_dir_for_attempt(attempt, root=repo_root())),
        "legacy_shared_monitor_forbidden": True,
        "legacy_shared_output_forbidden": True,
    }
    modal_env = None
    if contact_modal:
        modal_env = inspect_modal_environment(volume=volume)
        if not modal_env.get("ok"):
            raise PreflightError(f"Modal environment preflight failed: {modal_env}")
    ledger_after = {
        "consumed": dict(Ledger.load().consumed),
        "reserved": dict(Ledger.load().reserved),
    }
    if ledger_after != ledger_before:
        raise PreflightError("non-compute preflight mutated the authorization ledger")
    return {
        "ok": True,
        "baseline": BASELINE,
        "attempt_id": attempt,
        "contact_modal": contact_modal,
        "gpu_jobs_executed": False,
        "paid_execution": False,
        "additional_paid_execution_authorized": (
            T010_B_R1_PAID_EXECUTION_AUTHORIZED
        ),
        "authorization_consumed": False,
        "ledger_before": ledger_before,
        "ledger_after": ledger_after,
        "ledger_preserved": True,
        "checkpoint_record": checkpoint_record,
        "lexicon_local_ok": None if lexicon_local is None else True,
        "sdk": sdk,
        "launch_sdk": launch_sdk,
        "launch_path": launch_path,
        "envelope_total_usd": envelope["total_usd"],
        "retries": int(kwargs["retries"]),
        "timeout_seconds": int(kwargs["timeout"]),
        "gpu": kwargs.get("gpu"),
        "policy_id": POLICY_ID,
        "locked_policy": locked_extraction_policy(),
        "budget": budget_status(),
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "cumulative_ceiling_usd": CUMULATIVE_CEILING_USD,
        "full_run_disabled": FULL_RUN_DISABLED,
        "original_smoke_run_id": SMOKE_RUN_ID,
        "r2_smoke_run_id": R2_SMOKE_RUN_ID,
        "r4_smoke_run_id": R4_SMOKE_RUN_ID,
        "r6_smoke_run_id": R6_SMOKE_RUN_ID,
        "r8_smoke_run_id": R8_SMOKE_RUN_ID,
        "destinations": destinations,
        "modal_environment": modal_env,
        "scientific_acceptance_criteria_preserved": True,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def write_readiness_evidence(payload: dict[str, Any], dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "readiness.json"
    _write_json(path, payload)
    env = payload.get("modal_environment") or {}
    _write_json(dest / "ledger_before.json", payload.get("ledger_before"))
    _write_json(dest / "ledger_after.json", payload.get("ledger_after"))
    if env:
        _write_json(
            dest / "modal_environment.json",
            {
                "workspace": env.get("workspace"),
                "sdk": env.get("sdk"),
                "launch_sdk": env.get("launch_sdk"),
                "image_lookup": env.get("image_lookup"),
                "checkpoint": env.get("checkpoint"),
                "lexicon": env.get("lexicon"),
                "t010_listing": env.get("t010_listing"),
                "volume_info": env.get("volume_info"),
                "models_volume_present": env.get("models_volume_present"),
                "gpu_jobs_executed": False,
                "paid_execution": False,
            },
        )
        _write_json(dest / "app_list.json", env.get("apps"))
        _write_json(dest / "billing.json", env.get("billing"))
        _write_json(dest / "volume_list.json", env.get("volume_list"))
    return path


def main() -> None:
    report = production_noncompute_preflight(contact_modal=True)
    dest = repo_root() / "execution_records" / "t010_b_r1" / "readiness"
    write_readiness_evidence(report, dest)
    print(
        json.dumps(
            {"ok": report["ok"], "attempt_id": report["attempt_id"]},
            indent=2,
        )
    )
    if not report.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
