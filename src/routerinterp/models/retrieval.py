"""Revision-pinned Hugging Face checkpoint retrieval (Xet-based).

Does not download weights unless explicitly invoked by an authorized job.
Call signatures are unit-tested with mocks.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from routerinterp.models.checkpoint import (
    DEFAULT_HF_TOKEN_ENV,
    CheckpointFetchPlan,
    build_fetch_plan,
)
from routerinterp.models.manifest import (
    ARTIFACT_MANIFEST,
    ManifestError,
    read_manifest,
    verify_artifact_directory,
    verify_manifest_identity,
)
from routerinterp.models.pins import HuginnPins, load_huginn_pins

# huggingface_hub >=1.0: Xet is the transfer path; hf_transfer is obsolete.
PINNED_HUGGINGFACE_HUB = "2.7.0"
HF_XET_HIGH_PERFORMANCE_ENV = "HF_XET_HIGH_PERFORMANCE"


def configure_xet_environment(*, high_performance: bool = True) -> dict[str, str]:
    """Set supported Xet env vars. Never logs token values."""
    applied: dict[str, str] = {}
    # Remove obsolete hf_transfer flag if present so it cannot be mistaken for policy.
    os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
    if high_performance:
        os.environ[HF_XET_HIGH_PERFORMANCE_ENV] = "1"
        applied[HF_XET_HIGH_PERFORMANCE_ENV] = "1"
    return applied


def token_from_env(env_name: str = DEFAULT_HF_TOKEN_ENV) -> str | None:
    """Return HF token from the environment without logging it."""
    value = os.environ.get(env_name)
    if value is None or not str(value).strip():
        return None
    return str(value)


def snapshot_download_kwargs(
    plan: CheckpointFetchPlan,
    *,
    local_dir: str | Path,
    allow_patterns: list[str],
    token: str | bool | None = None,
) -> dict[str, Any]:
    """Build kwargs compatible with huggingface_hub >=1.0 snapshot_download.

    Intentionally omits removed parameters such as ``local_dir_use_symlinks``,
    ``resume_download``, and ``force_filename``.
    """
    kwargs: dict[str, Any] = {
        "repo_id": plan.hub_id,
        "revision": plan.hub_revision,
        "local_dir": str(local_dir),
        "allow_patterns": list(allow_patterns),
        "force_download": False,  # resume / reuse Hub cache when possible
    }
    if token is not None:
        kwargs["token"] = token
    return kwargs


def hf_hub_download_kwargs(
    plan: CheckpointFetchPlan,
    *,
    filename: str,
    local_dir: str | Path,
    token: str | bool | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "repo_id": plan.hub_id,
        "revision": plan.hub_revision,
        "filename": filename,
        "local_dir": str(local_dir),
        "force_download": False,
    }
    if token is not None:
        kwargs["token"] = token
    return kwargs


def allow_patterns_from_manifest(manifest: dict[str, Any]) -> list[str]:
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ManifestError("manifest files list is empty")
    patterns: list[str] = [ARTIFACT_MANIFEST]
    for entry in files:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ManifestError("invalid manifest file entry")
        patterns.append(entry["path"])
    # Stable unique order.
    return list(dict.fromkeys(patterns))


def already_verified(
    artifact_dir: str | Path,
    pins: HuginnPins,
) -> dict[str, Any] | None:
    root = Path(artifact_dir)
    if not root.is_dir():
        return None
    try:
        manifest = verify_artifact_directory(
            root,
            expected_manifest_sha256=pins.manifest_sha256,
            expected_checkpoint_id=pins.checkpoint_id,
            require_license=True,
        )
    except ManifestError:
        return None
    return {
        "status": "cached_verified",
        "artifact_dir": str(root),
        "manifest_sha256": manifest["manifest_sha256"],
        "checkpoint_id": manifest["source"]["checkpoint_id"],
        "files_verified": len(manifest.get("files", [])),
        "redownloaded": False,
    }


def download_and_verify_checkpoint(
    artifact_dir: str | Path,
    *,
    pins: HuginnPins | None = None,
    plan: CheckpointFetchPlan | None = None,
    token_env: str = DEFAULT_HF_TOKEN_ENV,
    hf_hub_download: Callable[..., Any] | None = None,
    snapshot_download: Callable[..., Any] | None = None,
    high_performance: bool = True,
    staging_suffix: str = ".partial",
) -> dict[str, Any]:
    """Fetch manifest first, restrict files, verify, and prefer a verified cache.

    Inject callables for unit tests. Production jobs pass real huggingface_hub
    functions. Never prints or returns the token value.
    """
    resolved_pins = pins or load_huginn_pins()
    resolved_plan = plan or build_fetch_plan(resolved_pins)
    target = Path(artifact_dir)
    xet_env = configure_xet_environment(high_performance=high_performance)

    cached = already_verified(target, resolved_pins)
    if cached is not None:
        cached["xet_env"] = xet_env
        cached["hub_revision"] = resolved_plan.hub_revision
        return cached

    if hf_hub_download is None or snapshot_download is None:
        from huggingface_hub import hf_hub_download as _hf_dl
        from huggingface_hub import snapshot_download as _snap

        hf_hub_download = hf_hub_download or _hf_dl
        snapshot_download = snapshot_download or _snap

    token = token_from_env(token_env)
    staging = Path(str(target) + staging_suffix)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    # 1) Manifest-only fetch + identity check before weight shards.
    manifest_kwargs = hf_hub_download_kwargs(
        resolved_plan,
        filename=ARTIFACT_MANIFEST,
        local_dir=staging,
        token=token,
    )
    hf_hub_download(**manifest_kwargs)
    manifest = read_manifest(staging / ARTIFACT_MANIFEST)
    verify_manifest_identity(
        manifest,
        expected_manifest_sha256=resolved_pins.manifest_sha256,
        expected_checkpoint_id=resolved_pins.checkpoint_id,
    )
    patterns = allow_patterns_from_manifest(manifest)

    # 2) Restricted snapshot (resumeable; force_download=False).
    snap_kwargs = snapshot_download_kwargs(
        resolved_plan,
        local_dir=staging,
        allow_patterns=patterns,
        token=token,
    )
    snapshot_download(**snap_kwargs)

    # 3) Full directory verification before promoting to the durable path.
    verified = verify_artifact_directory(
        staging,
        expected_manifest_sha256=resolved_pins.manifest_sha256,
        expected_checkpoint_id=resolved_pins.checkpoint_id,
        require_license=True,
    )

    if target.exists():
        shutil.rmtree(target)
    staging.rename(target)

    return {
        "status": "downloaded_verified",
        "artifact_dir": str(target),
        "hub_id": resolved_plan.hub_id,
        "hub_revision": resolved_plan.hub_revision,
        "checkpoint_id": verified["source"]["checkpoint_id"],
        "manifest_sha256": verified["manifest_sha256"],
        "files_verified": len(verified.get("files", [])),
        "allow_patterns": patterns,
        "redownloaded": True,
        "xet_env": xet_env,
        "huggingface_hub_pin": PINNED_HUGGINGFACE_HUB,
        "token_present": token is not None,
        # Never include token material.
    }
