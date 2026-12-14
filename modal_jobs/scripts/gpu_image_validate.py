#!/usr/bin/env python3
"""Functional GPU image validation helpers (preflight + post-install).

Used by the staged Modal shell scripts and by local fixture tests. Does not
contact Modal and does not compile FA3/xLLM.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version

# Approved exact identities (local labels required when specified).
EXPECTED_TORCH = "2.11.0+cu128"
EXPECTED_TORCH_CUDA = "12.8"
EXPECTED_NVCC_RELEASE = "12.8"
EXPECTED_FA3 = "3.0.0"
EXPECTED_HF_HUB = "2.7.0"
EXPECTED_CC_NAME = "gcc-13"
EXPECTED_CXX_NAME = "g++-13"

# Back-compat aliases used by older tests / callers.
EXPECTED_TORCH_PREFIX = "2.11.0"
EXPECTED_TORCH_CUDA_PREFIX = EXPECTED_TORCH_CUDA
EXPECTED_NVCC_RELEASE_PREFIX = EXPECTED_NVCC_RELEASE
EXPECTED_HF_HUB_PREFIX = EXPECTED_HF_HUB
DEFAULT_CC = "/usr/bin/gcc-13"
DEFAULT_CXX = "/usr/bin/g++-13"
DEFAULT_CUDA_HOME = "/usr/local/cuda"
DEFAULT_NVCC = "/usr/local/cuda/bin/nvcc"

# Representative nvcc --version bodies for regression tests / fixtures.
NVCC_OUTPUT_CUDA_12_8 = """\
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2025 NVIDIA Corporation
Built on Fri_Jan_24_02:30:00_PST_2025
Cuda compilation tools, release 12.8, V12.8.93
Build cuda_12.8.r12.8/compiler.35583870_0
"""

NVCC_OUTPUT_CUDA_12_4 = """\
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2024 NVIDIA Corporation
Built on Thu_Mar_28_02:18:24_PDT_2024
Cuda compilation tools, release 12.4, V12.4.131
Build cuda_12.4.r12.4/compiler.34097967_0
"""

NVCC_OUTPUT_CUDA_13_0 = """\
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2025 NVIDIA Corporation
Cuda compilation tools, release 13.0, V13.0.48
Build cuda_13.0.r13.0/compiler.00000000_0
"""

NVCC_OUTPUT_MALFORMED_NO_RELEASE = """\
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2025 NVIDIA Corporation
Built on Fri_Jan_24_02:30:00_PST_2025
"""

NVCC_OUTPUT_MALFORMED_BAD_RELEASE = """\
nvcc: NVIDIA (R) Cuda compiler driver
Cuda compilation tools, release , Vfoo
Build cuda_bad/compiler.0
"""

_NVCC_RELEASE_RE = re.compile(
    r"release\s+(\d+\.\d+)(?:\.\d+)?",
    re.IGNORECASE,
)


class ValidationError(SystemExit):
    """Fail-closed validation error (exit code 1)."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


def parse_nvcc_release(nvcc_version_text: str) -> str:
    """Extract CUDA major.minor from ``nvcc --version`` text.

    Uses a release-pattern match so the trailing ``V12.8.93`` build tag is not
    mistaken for the toolkit release (positional awk ``$6`` failure mode).
    """
    match = _NVCC_RELEASE_RE.search(nvcc_version_text)
    if match is None:
        raise ValidationError(
            "could not parse nvcc CUDA release from version text "
            "(expected a 'release MAJOR.MINOR' field)"
        )
    return match.group(1)


def version_matches_approved(actual: str, expected: str) -> bool:
    """Require approved PEP 440 identity, including local labels when set.

    ``2.11.0+cu128`` matches only that full identity (not bare ``2.11.0`` or
    another CUDA local tag). Plain versions like ``3.0.0`` / ``2.7.0`` /
    ``12.8`` require equal base versions with no unexpected local label.
    Unapproved pre-release / post-release / dev variants are rejected when the
    expected identity does not itself declare those segments.
    """
    try:
        from routerinterp.models.versions import (
            version_matches_approved as _exact_match,
        )

        return _exact_match(actual, expected)
    except ImportError:
        # Builder image may invoke this script before routerinterp is on path;
        # fall back to an equivalent local check.
        try:
            actual_v = Version(actual)
            expected_v = Version(expected)
        except InvalidVersion:
            return False
        if actual_v.base_version != expected_v.base_version:
            return False
        if (actual_v.local or "") != (expected_v.local or ""):
            return False
        if expected_v.pre is None and actual_v.pre is not None:
            return False
        if expected_v.post is None and actual_v.post is not None:
            return False
        if expected_v.dev is None and actual_v.dev is not None:
            return False
        return True


def require_nvcc_release(
    nvcc_version_text: str,
    *,
    expected: str = EXPECTED_NVCC_RELEASE,
) -> str:
    """Parse and accept only the approved CUDA toolkit release (exact)."""
    release = parse_nvcc_release(nvcc_version_text)
    print(f"nvcc_release={release}")
    if not version_matches_approved(release, expected):
        raise ValidationError(
            f"incompatible nvcc release: {release} (expected exact {expected})"
        )
    print(f"nvcc_release_ok expected={expected}")
    return release


def require_torch_cuda_build(
    torch_mod: Any,
    *,
    torch_expected: str = EXPECTED_TORCH,
    cuda_expected: str = EXPECTED_TORCH_CUDA,
) -> dict[str, str]:
    """Verify approved PyTorch ``2.11.0+cu128`` and CUDA ``12.8`` identities."""
    version = str(torch_mod.__version__)
    cuda_tag = torch_mod.version.cuda
    print(f"torch={version}")
    print(f"torch.version.cuda={cuda_tag}")
    if not version_matches_approved(version, torch_expected):
        raise ValidationError(
            f"unexpected torch version {version!r} "
            f"(expected exact {torch_expected!r})"
        )
    if cuda_tag is None:
        raise ValidationError("torch was not built with CUDA")
    cuda_tag_s = str(cuda_tag)
    if not version_matches_approved(cuda_tag_s, cuda_expected):
        raise ValidationError(
            f"unexpected torch CUDA build {cuda_tag_s!r} "
            f"(expected exact {cuda_expected!r})"
        )
    print(f"torch_cuda_build_ok {cuda_tag_s}")
    return {"torch": version, "torch_cuda": cuda_tag_s}


def require_compiler_abi_compatibility(
    cpp_extension_mod: Any,
    compiler: str,
) -> dict[str, Any]:
    """Run PyTorch's ABI gate via ``get_compiler_abi_compatibility_and_version``."""
    fn = getattr(
        cpp_extension_mod, "get_compiler_abi_compatibility_and_version", None
    )
    if fn is None:
        raise ValidationError(
            "torch.utils.cpp_extension.get_compiler_abi_compatibility_and_version "
            "is unavailable"
        )
    compatible, version = fn(compiler)
    # PyTorch returns True when the compiler is (likely) ABI-compatible.
    print(f"compiler_abi_compatible={bool(compatible)}")
    print(f"compiler_abi_version={version}")
    if not compatible:
        raise ValidationError(
            f"compiler ABI incompatible with PyTorch: compiler={compiler!r} "
            f"version={version!r}"
        )
    print("compiler_abi_ok")
    return {"compatible": bool(compatible), "version": str(version)}


def require_distribution_versions(
    requirements: Mapping[str, str | None],
    *,
    metadata: Any = importlib.metadata,
) -> dict[str, str]:
    """Validate installed distributions via exact approved version identities."""
    found: dict[str, str] = {}
    for name, expected in requirements.items():
        try:
            ver = str(metadata.version(name))
        except importlib.metadata.PackageNotFoundError as exc:
            raise ValidationError(
                f"required distribution not installed: {name}"
            ) from exc
        print(f"distribution {name}=={ver}")
        if expected is not None and not version_matches_approved(ver, expected):
            raise ValidationError(
                f"distribution {name} version {ver!r} "
                f"does not match approved {expected!r}"
            )
        found[name] = ver
        print(f"distribution_ok {name}")
    return found


def require_modules_importable(module_names: tuple[str, ...]) -> None:
    for mod in module_names:
        if importlib.util.find_spec(mod) is None:
            raise ValidationError(f"module not importable: {mod}")
        print(f"import_spec_ok {mod}")


def require_named_compiler(path: str, expected_name: str) -> Path:
    compiler = Path(path)
    if compiler.name != expected_name:
        raise ValidationError(
            f"compiler path {path!r} does not end with {expected_name!r}"
        )
    if not compiler.exists():
        raise ValidationError(f"compiler not found: {path}")
    return compiler


def run_preflight_python(
    *,
    torch_mod: Any | None = None,
    cpp_extension_mod: Any | None = None,
) -> dict[str, Any]:
    """Python half of compiler preflight (env, torch CUDA, ABI, build deps)."""
    required_env = {
        "CC": os.environ.get("CC", DEFAULT_CC),
        "CXX": os.environ.get("CXX", DEFAULT_CXX),
        "CUDA_HOME": os.environ.get("CUDA_HOME", DEFAULT_CUDA_HOME),
        "TORCH_CUDA_ARCH_LIST": os.environ.get("TORCH_CUDA_ARCH_LIST", "9.0"),
        "FLASH_ATTENTION_FORCE_BUILD": os.environ.get(
            "FLASH_ATTENTION_FORCE_BUILD", "TRUE"
        ),
    }
    for key, actual in required_env.items():
        print(f"env {key}={actual!r}")
        if key == "CC":
            require_named_compiler(actual, EXPECTED_CC_NAME)
        elif key == "CXX":
            require_named_compiler(actual, EXPECTED_CXX_NAME)
        elif key == "CUDA_HOME":
            if not actual:
                raise ValidationError("CUDA_HOME must be set")
        elif key == "TORCH_CUDA_ARCH_LIST":
            if actual != "9.0":
                raise ValidationError(
                    f"incompatible env TORCH_CUDA_ARCH_LIST: {actual!r}"
                )
        elif key == "FLASH_ATTENTION_FORCE_BUILD":
            if actual != "TRUE":
                raise ValidationError(
                    f"incompatible env FLASH_ATTENTION_FORCE_BUILD: {actual!r}"
                )

    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]
    if cpp_extension_mod is None:
        from torch.utils import cpp_extension as cpp_extension_mod  # type: ignore[no-redef]

    print(f"python={sys.version.split()[0]}")
    torch_info = require_torch_cuda_build(torch_mod)
    cxx = required_env["CXX"]
    resolved = cpp_extension_mod.get_cxx_compiler()
    print(f"torch_cpp_extension_cxx={resolved!r}")
    if "g++" not in Path(str(resolved)).name and "g++" not in str(resolved):
        raise ValidationError(f"PyTorch cxx compiler is not g++: {resolved!r}")

    abi = require_compiler_abi_compatibility(cpp_extension_mod, cxx)

    for mod in ("wheel", "setuptools", "packaging", "ninja"):
        importlib.import_module(mod)
        print(f"python_dep_ok {mod}")

    print("compiler_preflight_ok")
    return {"torch": torch_info, "abi": abi, "env": required_env}


def run_post_install_validate(
    *,
    torch_mod: Any | None = None,
    metadata: Any = importlib.metadata,
) -> dict[str, Any]:
    """Final dependency validation after FA3 + xLLM installs."""
    installed_path = Path(
        os.environ.get(
            "ROUTERINTERP_INSTALLED_DEPS_PATH",
            "/opt/routerinterp-installed.txt",
        )
    )
    if not installed_path.is_file():
        raise ValidationError(f"installed freeze file missing: {installed_path}")
    text = installed_path.read_text(encoding="utf-8")
    print(f"installed_freeze_path={installed_path}")
    print(f"installed_freeze_lines={len(text.splitlines())}")

    versions = require_distribution_versions(
        {
            "torch": EXPECTED_TORCH,
            "flash_attn_3": EXPECTED_FA3,
            "huggingface_hub": EXPECTED_HF_HUB,
        },
        metadata=metadata,
    )
    require_modules_importable(("torch", "flash_attn_3", "xllm"))

    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]
    torch_info = require_torch_cuda_build(torch_mod)

    print("post_install_validate_ok")
    return {
        "distributions": versions,
        "torch": torch_info,
        "freeze_path": str(installed_path),
    }


def _cmd_check_nvcc(args: argparse.Namespace) -> int:
    if args.text is not None:
        text = args.text
    elif args.file is not None:
        text = Path(args.file).read_text(encoding="utf-8")
    else:
        nvcc = args.nvcc or os.environ.get("ROUTERINTERP_GPU_NVCC", DEFAULT_NVCC)
        text = subprocess.check_output(
            [nvcc, "--version"],
            text=True,
        )
    require_nvcc_release(text, expected=args.expected)
    return 0


def _cmd_preflight(_args: argparse.Namespace) -> int:
    run_preflight_python()
    return 0


def _cmd_post_install(_args: argparse.Namespace) -> int:
    run_post_install_validate()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_nvcc = sub.add_parser(
        "check-nvcc",
        help="Parse and validate nvcc --version release (major.minor)",
    )
    p_nvcc.add_argument(
        "--text",
        help="Raw nvcc --version text (fixture / regression harness)",
    )
    p_nvcc.add_argument(
        "--file",
        help="Path to a file containing nvcc --version text",
    )
    p_nvcc.add_argument(
        "--nvcc",
        help="nvcc binary to execute when --text/--file are omitted",
    )
    p_nvcc.add_argument(
        "--expected",
        default=EXPECTED_NVCC_RELEASE,
        help="Approved CUDA release (exact major.minor)",
    )
    p_nvcc.set_defaults(func=_cmd_check_nvcc)

    p_pre = sub.add_parser("preflight", help="Run Python compiler preflight checks")
    p_pre.set_defaults(func=_cmd_preflight)

    p_post = sub.add_parser(
        "post-install",
        help="Run post-install distribution/import validation",
    )
    p_post.set_defaults(func=_cmd_post_install)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
