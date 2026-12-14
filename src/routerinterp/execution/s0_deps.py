"""Local dependency resolution checks for the T005-S0 PyTorch image.

Verifies Python 3.11 targeting and that the pinned CUDA-enabled torch wheel
resolves from the official PyTorch cu124 index — without building a Modal
image or spending GPU budget.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any

from routerinterp.models.retrieval import PINNED_HUGGINGFACE_HUB

PINNED_PYTHON = "3.11"
PINNED_TORCH_BASE = "2.6.0"
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu124"
TORCH_SIMPLE_INDEX = f"{TORCH_CUDA_INDEX}/torch/"


def _parse_torch_wheel_versions(html: str) -> list[str]:
    """Extract version strings from a simple index HTML page."""
    # Filenames like torch-2.6.0%2Bcu124-cp311-cp311-linux_x86_64.whl
    decoded = html.replace("%2B", "+").replace("%2b", "+")
    found = re.findall(
        r"torch-(\d+\.\d+\.\d+(?:\+cu\d+)?)-cp311",
        decoded,
        flags=re.IGNORECASE,
    )
    return sorted(set(found))


def resolve_torch_cuda_wheel_from_index(
    *,
    torch_base: str = PINNED_TORCH_BASE,
    index_url: str = TORCH_SIMPLE_INDEX,
    opener: Any | None = None,
) -> dict[str, Any]:
    """Fetch PyTorch simple index HTML and confirm a cp311+cu wheel exists."""
    open_url = opener or urllib.request.urlopen
    try:
        with open_url(index_url, timeout=30) as handle:  # noqa: S310 — fixed vendor URL
            raw = handle.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {
            "ok": False,
            "method": "pytorch_simple_index",
            "error": str(exc),
            "python": PINNED_PYTHON,
            "torch_base": torch_base,
            "index_url": index_url,
        }
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    versions = _parse_torch_wheel_versions(text)
    expected_local = f"{torch_base}+cu124"
    has_base = any(v == torch_base or v.startswith(f"{torch_base}+") for v in versions)
    has_cu = expected_local in versions or any(
        v.startswith(f"{torch_base}+cu") for v in versions
    )
    return {
        "ok": bool(has_base and has_cu),
        "method": "pytorch_simple_index",
        "python": PINNED_PYTHON,
        "abi": "cp311",
        "torch_base": torch_base,
        "expected_local_label": expected_local,
        "matching_versions": [
            v for v in versions if v == torch_base or v.startswith(f"{torch_base}+")
        ],
        "index_url": index_url,
        "cuda_enabled_wheel_present": has_cu,
    }


def pip_dry_run_torch_resolution(
    *,
    torch_base: str = PINNED_TORCH_BASE,
    python_version: str = PINNED_PYTHON,
) -> dict[str, Any]:
    """Optional pip resolver dry-run (no install). Best-effort; may be mocked."""
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--dry-run",
        "--report",
        "-",
        "--python-version",
        python_version,
        "--only-binary=:all:",
        f"torch=={torch_base}",
        "--index-url",
        TORCH_CUDA_INDEX,
    ]
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "ok": False,
            "method": "pip_dry_run",
            "error": str(exc),
            "command": cmd,
        }
    report: dict[str, Any] | None = None
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            report = json.loads(proc.stdout)
        except json.JSONDecodeError:
            report = None
    return {
        "ok": proc.returncode == 0,
        "method": "pip_dry_run",
        "returncode": proc.returncode,
        "command": cmd,
        "stderr_tail": (proc.stderr or "")[-500:],
        "report_present": report is not None,
        "python_version": python_version,
        "torch_base": torch_base,
        "index_url": TORCH_CUDA_INDEX,
    }


def verify_s0_dependency_resolution(
    *,
    allow_network: bool = True,
    index_opener: Any | None = None,
    skip_pip_dry_run: bool = True,
) -> dict[str, Any]:
    """Verify pinned runtime dependency resolution for the S0 image.

    Default path uses the PyTorch simple index metadata (no Modal spend).
    Pip dry-run is optional and skipped by default in unit tests.
    """
    index = (
        resolve_torch_cuda_wheel_from_index(opener=index_opener)
        if allow_network
        else {
            "ok": False,
            "method": "pytorch_simple_index",
            "skipped": True,
            "reason": "allow_network=false",
        }
    )
    pip_report = (
        {"ok": None, "method": "pip_dry_run", "skipped": True}
        if skip_pip_dry_run
        else pip_dry_run_torch_resolution()
    )
    return {
        "python_target": PINNED_PYTHON,
        "pinned": {
            "torch_base": PINNED_TORCH_BASE,
            "huggingface_hub": PINNED_HUGGINGFACE_HUB,
            "cuda_index": TORCH_CUDA_INDEX,
        },
        "pytorch_index": index,
        "pip_dry_run": pip_report,
        "ok": bool(index.get("ok")),
        "note": (
            "Resolves CUDA-enabled torch wheels for CPython 3.11 from the "
            "official cu124 index; does not build Modal images or spend GPU."
        ),
    }
