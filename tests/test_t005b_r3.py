"""T005-B-R3: local GPU image pipeline correction (no remote build)."""

from __future__ import annotations

from pathlib import Path


def test_preflight_and_post_validate_scripts_exist() -> None:
    import modal_jobs.huginn_integration as huginn_job

    root = Path(".")
    preflight = root / huginn_job.GPU_PREFLIGHT_SCRIPT
    post = root / huginn_job.GPU_POST_VALIDATE_SCRIPT
    validate_lib = root / huginn_job.GPU_VALIDATE_LIB
    assert preflight.is_file()
    assert post.is_file()
    assert validate_lib.is_file()
    text = preflight.read_text(encoding="utf-8")
    lib = validate_lib.read_text(encoding="utf-8")
    assert "gcc-13" in text and "g++-13" in text
    assert "gpu_image_validate.py" in text
    assert "check-nvcc" in text
    assert "get_compiler_abi_compatibility_and_version" in lib
    assert "FLASH_ATTENTION_FORCE_BUILD" in lib
    for mod in ("wheel", "setuptools", "packaging", "ninja"):
        assert mod in lib
    assert "importlib.metadata" in lib
    assert "awk '/release/'" not in text
    assert "print $6" not in text


def test_recipe_embeds_script_identity_and_stages() -> None:
    import modal_jobs.huginn_integration as huginn_job

    recipe = huginn_job.image_recipe()
    compiler = recipe["compiler"]
    preflight = compiler["preflight_script"]
    post = compiler["post_validate_script"]
    assert preflight["path"] == huginn_job.GPU_PREFLIGHT_SCRIPT
    assert post["path"] == huginn_job.GPU_POST_VALIDATE_SCRIPT
    validate_lib = compiler["validate_lib"]
    assert validate_lib["path"] == huginn_job.GPU_VALIDATE_LIB
    assert len(preflight["sha256"]) == 64
    assert len(post["sha256"]) == 64
    assert len(validate_lib["sha256"]) == 64
    assert "set -euo pipefail" in preflight["content"]
    assert "get_compiler_abi_compatibility_and_version" in validate_lib["content"]
    assert "importlib.metadata" in validate_lib["content"]
    assert "post_install_validate_ok" in validate_lib["content"]
    assert "get_compiler_abi_compatibility_and_version" in compiler["abi_check"]
    assert compiler["post_install_version_source"] == "importlib.metadata"
    assert recipe["build_stages"] == [
        "base_cuda_pytorch",
        "compiler_preflight",
        "fa3_compile",
        "xllm_compile",
        "post_install_validate",
    ]
    assert recipe["flash_attention"]["commit"] == huginn_job.FA3_COMMIT
    assert recipe["xllm_loop"]["commit"] == huginn_job.XLLM_COMMIT
    assert huginn_job.FA3_COMMIT in recipe["flash_attention"]["install"]
    assert len(huginn_job.image_recipe_hash()) == 64


def test_build_commands_are_single_line_and_pass_bash_n() -> None:
    import modal_jobs.huginn_integration as huginn_job

    commands = huginn_job.gpu_image_build_commands()
    stages = [entry["stage"] for entry in commands]
    assert stages == [
        "compiler_preflight",
        "fa3_compile",
        "xllm_compile",
        "post_install_validate",
    ]
    for entry in commands:
        assert "\n" not in entry["command"]
        assert "\r" not in entry["command"]
    assert commands[0]["command"] == f"bash {huginn_job.GPU_PREFLIGHT_REMOTE}"
    assert huginn_job.FA3_COMMIT in commands[1]["command"]
    assert commands[1].get("execution") == "Image.run_function"
    assert huginn_job.XLLM_COMMIT in commands[2]["command"]
    assert commands[2].get("execution") == "Image.run_function"
    assert huginn_job.GPU_POST_VALIDATE_REMOTE in commands[3]["command"]

    syntax = huginn_job.validate_gpu_build_command_syntax()
    assert syntax["ok"] is True
    assert syntax["remote_build_executed"] is False
    assert all(item["ok"] for item in syntax["script_checks"])
    assert all(item["ok"] for item in syntax["command_checks"])


def test_no_multiline_run_commands_or_heredoc_in_build_gpu_image() -> None:
    source = Path("modal_jobs/huginn_integration.py").read_text(encoding="utf-8")
    build_fn = source.split("def build_gpu_image")[1].split("def resolve_gpu_image")[0]
    assert "_gpu_compiler_preflight_command" not in source
    assert "bash -lc" not in build_fn
    assert "<<'PY'" not in build_fn
    assert "add_local_file" in build_fn
    assert "GPU_PREFLIGHT_REMOTE" in build_fn
    assert "GPU_POST_VALIDATE_REMOTE" in build_fn
    # Preflight + post-validate remain run_commands; FA3/xLLM use run_function.
    assert build_fn.count(".run_commands(") == 2
    assert build_fn.count(".run_function(") == 2


def test_local_modal_sdk_image_definition_validation() -> None:
    import modal
    import modal_jobs.huginn_integration as huginn_job

    assert modal.__version__ == huginn_job.PINNED_MODAL_SDK
    result = huginn_job.validate_gpu_image_definition_local(modal)
    assert result["ok"] is True
    assert result["local_definition_validated"] is True
    assert result["remote_build_executed"] is False
    assert result["fa3_compiled"] is False
    assert result["xllm_compiled"] is False
    assert result["multiline_run_commands"] == []
    assert result["run_command_count"] > 0


def test_r3_image_build_run_id_is_bound() -> None:
    from routerinterp.execution.budget import Authorization
    from routerinterp.execution.lifecycle import allowed_run_ids, assert_run_id_bound
    from routerinterp.execution.t005b_ops import _resolve_run_id

    assert "T005-B-image-build-R3" in allowed_run_ids("image_build")
    assert_run_id_bound(
        "image_build",
        Authorization(task_id="T005-B", run_id="T005-B-image-build-R3"),
    )
    assert (
        _resolve_run_id("image_build", "T005-B-image-build-R3")
        == "T005-B-image-build-R3"
    )
