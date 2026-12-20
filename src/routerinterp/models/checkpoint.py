"""Revision-pinned checkpoint retrieval plan and local path helpers.

T005-A implements the procedure and local fixtures only. It does **not**
download weights. T005-B performs authorized Modal volume download + verify.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from routerinterp.models.manifest import (
    ARTIFACT_MANIFEST,
    ManifestError,
    verify_artifact_directory,
)
from routerinterp.models.pins import HuginnPins, load_huginn_pins

# Persistent Modal volume name from compute.toml / T003 intent.
DEFAULT_MODELS_VOLUME = "routerinterp-models"
DEFAULT_ARTIFACT_SUBDIR = "moe_huginn/500b"
DEFAULT_HF_SECRET_NAME = "huggingface"
DEFAULT_HF_TOKEN_ENV = "HF_TOKEN"


@dataclass(frozen=True)
class CheckpointFetchPlan:
    """Auditable download + verify plan for T005-B (not executed in T005-A)."""

    hub_id: str
    hub_revision: str
    checkpoint_id: str
    manifest_sha256: str
    volume_name: str
    artifact_subdir: str
    hf_secret_name: str
    hf_token_env: str
    prefer_hf_hub_snapshot: bool
    download_on_cpu_first: bool
    create_volume_requires_authorization: bool

    @property
    def volume_artifact_path(self) -> str:
        return f"/models/{self.artifact_subdir}"


def build_fetch_plan(
    pins: HuginnPins | None = None,
    *,
    volume_name: str = DEFAULT_MODELS_VOLUME,
    artifact_subdir: str = DEFAULT_ARTIFACT_SUBDIR,
    hf_secret_name: str = DEFAULT_HF_SECRET_NAME,
) -> CheckpointFetchPlan:
    resolved = pins or load_huginn_pins()
    return CheckpointFetchPlan(
        hub_id=resolved.hub_id,
        hub_revision=resolved.hub_revision,
        checkpoint_id=resolved.checkpoint_id,
        manifest_sha256=resolved.manifest_sha256,
        volume_name=volume_name,
        artifact_subdir=artifact_subdir,
        hf_secret_name=hf_secret_name,
        hf_token_env=DEFAULT_HF_TOKEN_ENV,
        prefer_hf_hub_snapshot=True,
        download_on_cpu_first=True,
        create_volume_requires_authorization=True,
    )


def plan_as_dict(plan: CheckpointFetchPlan) -> dict[str, Any]:
    return {
        "hub_id": plan.hub_id,
        "hub_revision": plan.hub_revision,
        "checkpoint_id": plan.checkpoint_id,
        "manifest_sha256": plan.manifest_sha256,
        "volume_name": plan.volume_name,
        "artifact_subdir": plan.artifact_subdir,
        "volume_artifact_path": plan.volume_artifact_path,
        "hf_secret_name": plan.hf_secret_name,
        "hf_token_env": plan.hf_token_env,
        "prefer_hf_hub_snapshot": plan.prefer_hf_hub_snapshot,
        "download_on_cpu_first": plan.download_on_cpu_first,
        "create_volume_requires_authorization": (
            plan.create_volume_requires_authorization
        ),
        "note": (
            "Reuse Modal Secret via HF_TOKEN; never log the token. "
            "Download with huggingface_hub snapshot_download (Xet / "
            "HF_XET_HIGH_PERFORMANCE) into the volume. Restrict to "
            "manifest-listed files. Verify all sizes/hashes before GPU load. "
            "No silent revision/checkpoint fallback."
        ),
    }


def verify_local_checkpoint(
    artifact_dir: str | Path,
    pins: HuginnPins | None = None,
) -> dict[str, Any]:
    """Verify a local artifact directory against approved pins."""
    resolved = pins or load_huginn_pins()
    return verify_artifact_directory(
        artifact_dir,
        expected_manifest_sha256=resolved.manifest_sha256,
        expected_checkpoint_id=resolved.checkpoint_id,
        require_license=True,
    )


def download_kwargs(plan: CheckpointFetchPlan) -> dict[str, Any]:
    """Keyword arguments for ``huggingface_hub.snapshot_download`` (T005-B).

    Uses Xet-era Hub APIs only. Removed parameters such as
    ``local_dir_use_symlinks`` are intentionally absent. Prefer
    ``routerinterp.models.retrieval.snapshot_download_kwargs`` for allow_patterns.
    """
    from routerinterp.models.retrieval import snapshot_download_kwargs

    return snapshot_download_kwargs(
        plan,
        local_dir=plan.volume_artifact_path,
        allow_patterns=["artifact_manifest.json"],
    )


def assert_no_revision_fallback(
    requested_revision: str,
    resolved_revision: str,
) -> None:
    if requested_revision != resolved_revision:
        raise ManifestError(
            "resolved Hub revision differs from the approved pin; "
            "refusing silent fallback"
        )


def manifest_path(artifact_dir: str | Path) -> Path:
    return Path(artifact_dir) / ARTIFACT_MANIFEST


def load_verified_path_c_model(model_path: str):
    """Production Path-C loader — delegates to IPR-03-R4 engineering adapter.

    Verifies the artifact directory, loads via T010/T011
    ``load_pretrained_shared_model``, and applies the locked Path-C numerical
    policy. Does not accept stub placeholders.
    """
    from routerinterp.representations.ipr03_r4.engineering_model import (
        load_verified_path_c_engineering_model,
    )

    return load_verified_path_c_engineering_model(model_path)
