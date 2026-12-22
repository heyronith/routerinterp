"""Local image construction for the IPR-03-R5.9 aggregation-only recovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PRESERVED_MANIFEST = (
    "execution_records/ipr_03_r5_9/prelaunch/preserved_r5_8_manifest.json"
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
    from modal_jobs.ipr03_r5_8_image import packaged_inputs as r58_inputs

    items = [dict(item) for item in r58_inputs()]
    known = {item["remote"] for item in items}
    for source in (
        PRESERVED_MANIFEST,
        "execution_records/ipr_03_r5_8/artifact_hashes.json",
    ):
        remote = f"/root/{source}"
        if remote not in known:
            items.append({"local": source, "remote": remote, "kind": "file"})
    return items


def build_local_image() -> Any:
    from routerinterp.execution.budget import PreflightError

    image = base_image()
    for item in packaged_inputs():
        local = ROOT / item["local"]
        if not local.exists():
            raise PreflightError(f"aggregation image input missing locally: {local}")
        if item["kind"] == "directory":
            image = image.add_local_dir(str(local), remote_path=item["remote"])
        else:
            image = image.add_local_file(str(local), remote_path=item["remote"])
    return image
