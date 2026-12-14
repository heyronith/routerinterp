"""T005-B-R3 functional preflight/post-install validation (local fixtures, $0)."""

from __future__ import annotations

import importlib.util
import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SCRIPTS = Path("modal_jobs/scripts")
VALIDATE_PY = SCRIPTS / "gpu_image_validate.py"
PREFLIGHT_SH = SCRIPTS / "gpu_compiler_preflight.sh"
POST_SH = SCRIPTS / "gpu_post_install_validate.sh"


def _load_validate_mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "gpu_image_validate",
        VALIDATE_PY,
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def validate_mod() -> ModuleType:
    return _load_validate_mod()


def _write_exec(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _fake_compiler_bin(bin_dir: Path, name: str, version_line: str) -> Path:
    return _write_exec(
        bin_dir / name,
        textwrap.dedent(
            f"""\
            #!/usr/bin/env bash
            set -euo pipefail
            if [[ "${{1:-}}" == "--version" ]]; then
              echo "{version_line}"
              exit 0
            fi
            if [[ "${{1:-}}" == "-dumpfullversion" \
                  || "${{1:-}}" == "-dumpversion" ]]; then
              echo "13.3.0"
              exit 0
            fi
            echo "unexpected args: $*" >&2
            exit 1
            """
        ),
    )


def _fake_nvcc(bin_dir: Path, version_text: str) -> Path:
    # Embed version text via a sidecar file to avoid shell-quoting issues.
    payload = bin_dir / "nvcc_version.txt"
    payload.write_text(version_text, encoding="utf-8")
    return _write_exec(
        bin_dir / "nvcc",
        textwrap.dedent(
            f"""\
            #!/usr/bin/env bash
            set -euo pipefail
            if [[ "${{1:-}}" == "--version" ]]; then
              cat "{payload}"
              exit 0
            fi
            echo "unexpected args: $*" >&2
            exit 1
            """
        ),
    )


def test_parse_nvcc_release_accepts_12_8_not_v_tag(validate_mod: ModuleType) -> None:
    sample = validate_mod.NVCC_OUTPUT_CUDA_12_8
    release = validate_mod.parse_nvcc_release(sample)
    assert release == "12.8"
    assert validate_mod.require_nvcc_release(sample) == "12.8"


@pytest.mark.parametrize(
    "sample",
    [
        "NVCC_OUTPUT_CUDA_12_4",
        "NVCC_OUTPUT_CUDA_13_0",
    ],
)
def test_parse_nvcc_release_rejects_incompatible(
    validate_mod: ModuleType, sample: str
) -> None:
    text = getattr(validate_mod, sample)
    release = validate_mod.parse_nvcc_release(text)
    assert not release.startswith("12.8")
    with pytest.raises(validate_mod.ValidationError, match="incompatible nvcc release"):
        validate_mod.require_nvcc_release(text)


@pytest.mark.parametrize(
    "sample",
    [
        "NVCC_OUTPUT_MALFORMED_NO_RELEASE",
        "NVCC_OUTPUT_MALFORMED_BAD_RELEASE",
    ],
)
def test_parse_nvcc_release_rejects_malformed(
    validate_mod: ModuleType, sample: str
) -> None:
    text = getattr(validate_mod, sample)
    with pytest.raises(validate_mod.ValidationError, match="could not parse"):
        validate_mod.parse_nvcc_release(text)


def test_check_nvcc_cli_with_representative_outputs(validate_mod: ModuleType) -> None:
    ok = subprocess.run(
        [
            sys.executable,
            str(VALIDATE_PY),
            "check-nvcc",
            "--text",
            validate_mod.NVCC_OUTPUT_CUDA_12_8,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0, ok.stderr
    assert "nvcc_release=12.8" in ok.stdout

    bad = subprocess.run(
        [
            sys.executable,
            str(VALIDATE_PY),
            "check-nvcc",
            "--text",
            validate_mod.NVCC_OUTPUT_CUDA_12_4,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert "incompatible nvcc release" in (bad.stderr + bad.stdout)


def test_compiler_abi_compatibility_gate(validate_mod: ModuleType) -> None:
    class FakeCpp:
        @staticmethod
        def get_compiler_abi_compatibility_and_version(compiler: str):
            assert compiler.endswith("g++-13")
            return True, "13.3.0"

        @staticmethod
        def get_cxx_compiler() -> str:
            return "/usr/bin/g++-13"

    result = validate_mod.require_compiler_abi_compatibility(
        FakeCpp(), "/tmp/fixture/g++-13"
    )
    assert result["compatible"] is True
    assert result["version"] == "13.3.0"

    class BadCpp:
        @staticmethod
        def get_compiler_abi_compatibility_and_version(compiler: str):
            return False, "4.8.5"

    with pytest.raises(validate_mod.ValidationError, match="ABI incompatible"):
        validate_mod.require_compiler_abi_compatibility(BadCpp(), "/tmp/fixture/g++-13")


def test_require_torch_cuda_build(validate_mod: ModuleType) -> None:
    good = SimpleNamespace(
        __version__="2.11.0+cu128",
        version=SimpleNamespace(cuda="12.8"),
    )
    info = validate_mod.require_torch_cuda_build(good)
    assert info["torch"] == "2.11.0+cu128"
    assert info["torch_cuda"] == "12.8"

    with pytest.raises(validate_mod.ValidationError, match="unexpected torch version"):
        validate_mod.require_torch_cuda_build(
            SimpleNamespace(
                __version__="2.11.0",
                version=SimpleNamespace(cuda="12.8"),
            )
        )
    with pytest.raises(validate_mod.ValidationError, match="unexpected torch CUDA"):
        validate_mod.require_torch_cuda_build(
            SimpleNamespace(
                __version__="2.11.0+cu128",
                version=SimpleNamespace(cuda="12.6"),
            )
        )


def test_distribution_versions_via_metadata(validate_mod: ModuleType) -> None:
    class FakeMeta:
        @staticmethod
        def version(name: str) -> str:
            return {
                "torch": "2.11.0+cu128",
                "flash_attn_3": "3.0.0",
                "huggingface_hub": "2.7.0",
            }[name]

    found = validate_mod.require_distribution_versions(
        {
            "torch": validate_mod.EXPECTED_TORCH,
            "flash_attn_3": validate_mod.EXPECTED_FA3,
            "huggingface_hub": validate_mod.EXPECTED_HF_HUB,
        },
        metadata=FakeMeta,
    )
    assert found["torch"] == "2.11.0+cu128"
    assert found["flash_attn_3"] == "3.0.0"
    assert found["huggingface_hub"] == "2.7.0"

    class WrongTorch:
        @staticmethod
        def version(name: str) -> str:
            return "2.11.0" if name == "torch" else "0"

    with pytest.raises(validate_mod.ValidationError, match="does not match approved"):
        validate_mod.require_distribution_versions(
            {"torch": validate_mod.EXPECTED_TORCH},
            metadata=WrongTorch,
        )

    class Missing:
        @staticmethod
        def version(name: str) -> str:
            raise validate_mod.importlib.metadata.PackageNotFoundError(name)

    with pytest.raises(validate_mod.ValidationError, match="not installed"):
        validate_mod.require_distribution_versions(
            {"torch": validate_mod.EXPECTED_TORCH},
            metadata=Missing,
        )


def test_preflight_python_uses_abi_helper(
    validate_mod: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cc = _fake_compiler_bin(tmp_path, "gcc-13", "gcc (Ubuntu 13.3.0) 13.3.0")
    cxx = _fake_compiler_bin(tmp_path, "g++-13", "g++ (Ubuntu 13.3.0) 13.3.0")
    monkeypatch.setenv("CC", str(cc))
    monkeypatch.setenv("CXX", str(cxx))
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda"))
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "9.0")
    monkeypatch.setenv("FLASH_ATTENTION_FORCE_BUILD", "TRUE")
    (tmp_path / "cuda").mkdir()

    torch_mod = SimpleNamespace(
        __version__="2.11.0+cu128",
        version=SimpleNamespace(cuda="12.8"),
    )

    class FakeCpp:
        @staticmethod
        def get_cxx_compiler() -> str:
            return str(cxx)

        @staticmethod
        def get_compiler_abi_compatibility_and_version(compiler: str):
            assert Path(compiler).name == "g++-13"
            return True, "13.3.0"

    import importlib as _importlib

    real_import = _importlib.import_module

    def fake_import(name: str, *args: object, **kwargs: object):
        if name in ("wheel", "setuptools", "packaging", "ninja"):
            return ModuleType(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(_importlib, "import_module", fake_import)

    result = validate_mod.run_preflight_python(
        torch_mod=torch_mod,
        cpp_extension_mod=FakeCpp(),
    )
    assert result["abi"]["compatible"] is True
    assert result["torch"]["torch_cuda"] == "12.8"


def test_post_install_uses_metadata_not_freeze_substrings(
    validate_mod: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freeze = tmp_path / "installed.txt"
    # Intentionally omit fragile substrings that the old checker required.
    freeze.write_text("unrelated-package==1.0.0\n", encoding="utf-8")
    monkeypatch.setenv("ROUTERINTERP_INSTALLED_DEPS_PATH", str(freeze))

    class FakeMeta:
        @staticmethod
        def version(name: str) -> str:
            return {
                "torch": "2.11.0+cu128",
                "flash_attn_3": "3.0.0",
                "huggingface_hub": "2.7.0",
            }[name]

    torch_mod = ModuleType("torch")
    torch_mod.__version__ = "2.11.0+cu128"  # type: ignore[attr-defined]
    torch_mod.version = SimpleNamespace(cuda="12.8")  # type: ignore[attr-defined]

    def fake_find_spec(name: str, package: str | None = None):  # noqa: ARG001
        if name in {"torch", "flash_attn_3", "xllm"}:
            return SimpleNamespace(name=name)
        return None

    monkeypatch.setattr(validate_mod.importlib.util, "find_spec", fake_find_spec)

    result = validate_mod.run_post_install_validate(
        torch_mod=torch_mod,
        metadata=FakeMeta,
    )
    assert result["distributions"]["huggingface_hub"] == "2.7.0"
    assert result["torch"]["torch_cuda"] == "12.8"


def test_preflight_shell_script_functional_fixture(
    validate_mod: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drive the real shell script with fake compilers + stubbed Python checks."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _fake_compiler_bin(bin_dir, "gcc-13", "gcc (Ubuntu 13.3.0) 13.3.0")
    _fake_compiler_bin(bin_dir, "g++-13", "g++ (Ubuntu 13.3.0) 13.3.0")
    _fake_nvcc(bin_dir, validate_mod.NVCC_OUTPUT_CUDA_12_8)

    # Stub validate library commands so the shell path is exercised without torch.
    stub_py = tmp_path / "gpu_image_validate.py"
    stub_py.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env python3
            import sys
            cmd = sys.argv[1] if len(sys.argv) > 1 else ""
            if cmd == "check-nvcc":
                # Re-use the real parser from the repo copy next to us when available.
                import importlib.util
                from pathlib import Path
                real = Path(os.environ["ROUTERINTERP_REAL_VALIDATE_PY"])
                spec = importlib.util.spec_from_file_location("real_validate", real)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                text = None
                if "--text" in sys.argv:
                    text = sys.argv[sys.argv.index("--text") + 1]
                mod.require_nvcc_release(text)
                raise SystemExit(0)
            if cmd == "preflight":
                print("compiler_preflight_ok")
                raise SystemExit(0)
            raise SystemExit(f"unexpected {sys.argv!r}")
            """
        ).replace("import sys", "import os\nimport sys"),
        encoding="utf-8",
    )

    script_dir = tmp_path / "scripts"
    script_dir.mkdir()
    # Copy shell script and place stub validate lib beside it.
    sh = script_dir / "gpu_compiler_preflight.sh"
    sh.write_text(PREFLIGHT_SH.read_text(encoding="utf-8"), encoding="utf-8")
    sh.chmod(sh.stat().st_mode | stat.S_IXUSR)
    (script_dir / "gpu_image_validate.py").write_text(
        stub_py.read_text(encoding="utf-8"), encoding="utf-8"
    )

    env = os.environ.copy()
    env.update(
        {
            "ROUTERINTERP_GPU_CC": str(bin_dir / "gcc-13"),
            "ROUTERINTERP_GPU_CXX": str(bin_dir / "g++-13"),
            "ROUTERINTERP_GPU_NVCC": str(bin_dir / "nvcc"),
            "ROUTERINTERP_PYTHON": sys.executable,
            "CUDA_HOME": str(tmp_path / "cuda"),
            "TORCH_CUDA_ARCH_LIST": "9.0",
            "FLASH_ATTENTION_FORCE_BUILD": "TRUE",
            "ROUTERINTERP_REAL_VALIDATE_PY": str(VALIDATE_PY.resolve()),
            "PATH": f"{bin_dir}:{env.get('PATH', '')}",
        }
    )
    (tmp_path / "cuda" / "bin").mkdir(parents=True)

    proc = subprocess.run(
        ["bash", str(sh)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "nvcc_release=12.8" in proc.stdout
    assert "compiler_preflight_ok" in proc.stdout


def test_preflight_shell_rejects_incompatible_nvcc_fixture(
    validate_mod: ModuleType, tmp_path: Path
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _fake_compiler_bin(bin_dir, "gcc-13", "gcc (Ubuntu 13.3.0) 13.3.0")
    _fake_compiler_bin(bin_dir, "g++-13", "g++ (Ubuntu 13.3.0) 13.3.0")
    _fake_nvcc(bin_dir, validate_mod.NVCC_OUTPUT_CUDA_12_4)

    script_dir = tmp_path / "scripts"
    script_dir.mkdir()
    sh = script_dir / "gpu_compiler_preflight.sh"
    sh.write_text(PREFLIGHT_SH.read_text(encoding="utf-8"), encoding="utf-8")
    # Real validate lib so check-nvcc rejects 12.4.
    (script_dir / "gpu_image_validate.py").write_text(
        VALIDATE_PY.read_text(encoding="utf-8"), encoding="utf-8"
    )

    env = os.environ.copy()
    env.update(
        {
            "ROUTERINTERP_GPU_CC": str(bin_dir / "gcc-13"),
            "ROUTERINTERP_GPU_CXX": str(bin_dir / "g++-13"),
            "ROUTERINTERP_GPU_NVCC": str(bin_dir / "nvcc"),
            "ROUTERINTERP_PYTHON": sys.executable,
            "CUDA_HOME": str(tmp_path / "cuda"),
            "PATH": f"{bin_dir}:{env.get('PATH', '')}",
        }
    )
    (tmp_path / "cuda" / "bin").mkdir(parents=True)

    proc = subprocess.run(
        ["bash", str(sh)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode != 0
    assert "incompatible nvcc release" in (proc.stderr + proc.stdout)


def test_post_install_shell_script_functional_fixture(tmp_path: Path) -> None:
    script_dir = tmp_path / "scripts"
    script_dir.mkdir()
    sh = script_dir / "gpu_post_install_validate.sh"
    sh.write_text(POST_SH.read_text(encoding="utf-8"), encoding="utf-8")
    sh.chmod(sh.stat().st_mode | stat.S_IXUSR)

    stub = script_dir / "gpu_image_validate.py"
    stub.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env python3
            import sys
            assert sys.argv[1] == "post-install"
            print("post_install_validate_ok")
            """
        ),
        encoding="utf-8",
    )
    freeze = tmp_path / "installed.txt"
    freeze.write_text("torch==2.11.0+cu128\n", encoding="utf-8")

    env = os.environ.copy()
    env["ROUTERINTERP_INSTALLED_DEPS_PATH"] = str(freeze)
    env["ROUTERINTERP_PYTHON"] = sys.executable
    env["CUDA_HOME"] = str(tmp_path / "cuda")
    (tmp_path / "cuda" / "bin").mkdir(parents=True)

    proc = subprocess.run(
        ["bash", str(sh)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "post_install_validate_ok" in proc.stdout
