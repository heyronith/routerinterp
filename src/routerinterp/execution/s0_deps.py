"""Local dependency resolution checks for the T005-S0 PyTorch image.

Verifies Python 3.11 targeting and that the complete pinned image package set
— including the exact CUDA-enabled torch wheel ``2.6.0+cu124`` — resolves
without building a Modal image or spending GPU budget.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from routerinterp.models.retrieval import PINNED_HUGGINGFACE_HUB

PINNED_PYTHON = "3.11"
PINNED_TORCH_BASE = "2.6.0"
PINNED_TORCH = "2.6.0+cu124"
PINNED_SAFETENSORS = "0.8.0"
PINNED_TOKENIZERS = "0.23.3"
PINNED_NUMPY = "2.4.5"
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu124"
TORCH_SIMPLE_INDEX = f"{TORCH_CUDA_INDEX}/torch/"
PYPI_SIMPLE = "https://pypi.org/simple"


def pinned_image_requirements() -> list[str]:
    """Complete package set installed into the S0 Modal image."""
    return [
        f"torch=={PINNED_TORCH}",
        f"huggingface_hub=={PINNED_HUGGINGFACE_HUB}",
        "hf_xet",
        f"safetensors=={PINNED_SAFETENSORS}",
        f"tokenizers=={PINNED_TOKENIZERS}",
        f"numpy=={PINNED_NUMPY}",
    ]


def pinned_dependency_manifest() -> dict[str, str]:
    return {
        "python": PINNED_PYTHON,
        "torch": PINNED_TORCH,
        "torch_base": PINNED_TORCH_BASE,
        "huggingface_hub": PINNED_HUGGINGFACE_HUB,
        "safetensors": PINNED_SAFETENSORS,
        "tokenizers": PINNED_TOKENIZERS,
        "numpy": PINNED_NUMPY,
        "cuda_index": TORCH_CUDA_INDEX,
    }


def _parse_torch_wheel_versions(html: str) -> list[str]:
    """Extract version strings from a simple index HTML page."""
    decoded = html.replace("%2B", "+").replace("%2b", "+")
    found = re.findall(
        r"torch-(\d+\.\d+\.\d+(?:\+cu\d+)?)-cp311",
        decoded,
        flags=re.IGNORECASE,
    )
    return sorted(set(found))


def resolve_torch_cuda_wheel_from_index(
    *,
    torch_exact: str = PINNED_TORCH,
    index_url: str = TORCH_SIMPLE_INDEX,
    opener: Any | None = None,
) -> dict[str, Any]:
    """Fetch PyTorch simple index HTML and confirm the exact cp311+cu124 wheel."""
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
            "torch_exact": torch_exact,
            "index_url": index_url,
        }
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    versions = _parse_torch_wheel_versions(text)
    has_exact = torch_exact in versions
    return {
        "ok": has_exact,
        "method": "pytorch_simple_index",
        "python": PINNED_PYTHON,
        "abi": "cp311",
        "torch_exact": torch_exact,
        "matching_versions": [v for v in versions if v == torch_exact],
        "index_url": index_url,
        "cuda_enabled_wheel_present": has_exact,
    }


def pip_dry_run_complete_image_resolution(
    *,
    python_version: str = PINNED_PYTHON,
) -> dict[str, Any]:
    """Genuine pip resolver dry-run for the complete image package set.

    Targets the Modal image environment (CPython 3.11 manylinux x86_64) so
    host OS (e.g. macOS) does not silently substitute incompatible wheels.
    """
    requirements = pinned_image_requirements()
    # Write the JSON report to a temp file: ``--report -`` interleaves progress
    # text with JSON on stdout and is not reliably parseable.
    with tempfile.TemporaryDirectory(prefix="routerinterp_s0_pip_") as tmp:
        report_path = Path(tmp) / "pip_report.json"
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--dry-run",
            "--report",
            str(report_path),
            "--python-version",
            python_version,
            "--implementation",
            "cp",
            "--abi",
            f"cp{python_version.replace('.', '')}",
            # Official cu124 torch wheels publish as linux_x86_64; other deps use
            # manylinux tags — pass both so the complete image set can resolve.
            "--platform",
            "linux_x86_64",
            "--platform",
            "manylinux_2_28_x86_64",
            "--platform",
            "manylinux2014_x86_64",
            "--platform",
            "manylinux_2_17_x86_64",
            "--only-binary=:all:",
            "--ignore-installed",
            *requirements,
            "--index-url",
            TORCH_CUDA_INDEX,
            "--extra-index-url",
            PYPI_SIMPLE,
        ]
        try:
            proc = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=180,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {
                "ok": False,
                "method": "pip_dry_run_complete_image",
                "error": str(exc),
                "command": cmd,
                "requirements": requirements,
            }
        report: dict[str, Any] | None = None
        if report_path.is_file():
            try:
                loaded = json.loads(report_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    report = loaded
            except json.JSONDecodeError:
                report = None
        installed: dict[str, str] = {}
        if isinstance(report, dict):
            for item in report.get("install", []) or []:
                meta = item.get("metadata") if isinstance(item, dict) else None
                if isinstance(meta, dict) and meta.get("name"):
                    key = str(meta["name"]).lower().replace("-", "_")
                    installed[key] = str(meta.get("version") or "")
        required_names = {
            "torch",
            "huggingface_hub",
            "safetensors",
            "tokenizers",
            "numpy",
            "hf_xet",
        }
        present = set(installed)
        missing = sorted(name for name in required_names if name not in present)
        torch_resolved = installed.get("torch")
        numpy_resolved = installed.get("numpy")
        versions_ok = (
            torch_resolved == PINNED_TORCH and numpy_resolved == PINNED_NUMPY
        )
        return {
            "ok": proc.returncode == 0 and not missing and versions_ok,
            "method": "pip_dry_run_complete_image",
            "returncode": proc.returncode,
            "command": cmd,
            "requirements": requirements,
            "stderr_tail": (proc.stderr or "")[-800:],
            "stdout_tail": (proc.stdout or "")[-400:],
            "report_present": report is not None,
            "resolved_names": sorted(present),
            "resolved_versions": {
                "torch": torch_resolved,
                "numpy": numpy_resolved,
            },
            "missing_required_names": missing,
            "python_version": python_version,
            "torch_exact": PINNED_TORCH,
            "numpy_exact": PINNED_NUMPY,
            "mocked": False,
        }


def verify_s0_dependency_resolution(
    *,
    allow_network: bool = True,
    index_opener: Any | None = None,
    skip_pip_dry_run: bool = False,
) -> dict[str, Any]:
    """Verify the complete pinned image set resolves for CPython 3.11.

    Readiness must call this with ``allow_network=True``, ``index_opener=None``,
    and ``skip_pip_dry_run=False`` — no mocked metadata substitution.
    """
    if not allow_network:
        return {
            "ok": False,
            "python_target": PINNED_PYTHON,
            "pinned": pinned_dependency_manifest(),
            "mocked": False,
            "error": "allow_network=false; genuine resolution requires network",
        }
    index = resolve_torch_cuda_wheel_from_index(opener=index_opener)
    pip_report: dict[str, Any]
    if skip_pip_dry_run:
        pip_report = {
            "ok": None,
            "method": "pip_dry_run_complete_image",
            "skipped": True,
            "mocked": False,
        }
    else:
        pip_report = pip_dry_run_complete_image_resolution()
    ok = bool(index.get("ok")) and (
        skip_pip_dry_run or bool(pip_report.get("ok"))
    )
    return {
        "python_target": PINNED_PYTHON,
        "pinned": pinned_dependency_manifest(),
        "requirements": pinned_image_requirements(),
        "pytorch_index": index,
        "pip_dry_run": pip_report,
        "ok": ok,
        "mocked": index_opener is not None,
        "note": (
            "Genuine resolution of the complete S0 image package set for "
            "CPython 3.11, including exact torch==2.6.0+cu124 from the "
            "official cu124 index; does not build Modal images or spend GPU."
        ),
    }
