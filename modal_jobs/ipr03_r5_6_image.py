"""Local image construction for the IPR-03-R5.6 parallel production recovery.

This module reads local repository files and is imported only by the local
launcher. Remote containers import ``ipr03_r5_6_campaign`` and never import
this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

R54_EVIDENCE = (
    "execution_records/ipr_03_r5_4/lifecycle/cpu_statistical_analysis/"
    "IPR-03-R5_3-production/IPR-03-R5_3-production-1/retrieved/"
    "IPR-03-R5_3-production"
)


def base_image() -> Any:
    import modal

    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("numpy==2.5.5", "scikit-learn==1.6.1")
        .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cpu")
        .env({"PYTHONPATH": "/root/src:/root", "ROUTERINTERP_ROOT": "/root"})
    )


def packaged_inputs() -> list[dict[str, str]]:
    from modal_jobs.ipr03_r5_stages import image_contents

    items = list(image_contents())
    for name in (
        "campaign_identity.json",
        "checkpoints/chunk_fear_versus_other_affect__iter_0.json",
    ):
        items.append(
            {
                "local": f"{R54_EVIDENCE}/{name}",
                "remote": f"/root/{R54_EVIDENCE}/{name}",
                "kind": "file",
            }
        )
    return items


def build_local_image() -> Any:
    from routerinterp.execution.budget import PreflightError

    image = base_image()
    for item in packaged_inputs():
        local = ROOT / item["local"]
        if not local.exists():
            raise PreflightError(f"campaign image input missing locally: {local}")
        if item["kind"] == "directory":
            image = image.add_local_dir(str(local), remote_path=item["remote"])
        else:
            image = image.add_local_file(str(local), remote_path=item["remote"])
    return image


def remote_layout(destination: Path) -> Path:
    """Copy the packaged runtime into the filesystem layout used by Modal."""
    import shutil

    destination = Path(destination)
    root = destination / "root"
    root.mkdir(parents=True, exist_ok=True)
    for item in packaged_inputs():
        local = ROOT / item["local"]
        target = destination / item["remote"].lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        if item["kind"] == "directory":
            shutil.copytree(
                local,
                target,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        else:
            shutil.copy2(local, target)
    shutil.copy2(
        ROOT / "modal_jobs" / "ipr03_r5_6_campaign.py",
        root / "ipr03_r5_6_campaign.py",
    )
    return root
