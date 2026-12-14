"""T005-B-R2: gcc-13/g++-13 compiler config and image recipe binding."""

from __future__ import annotations

from pathlib import Path

import pytest

from routerinterp.execution.budget import Authorization, PreflightError
from routerinterp.execution.lifecycle import allowed_run_ids, assert_run_id_bound
from routerinterp.execution.t005b_ops import _resolve_run_id, cmd_plan


def test_r2_run_id_bound_and_resolves() -> None:
    assert "T005-B-image-build-R2" in allowed_run_ids("image_build")
    assert_run_id_bound(
        "image_build",
        Authorization(task_id="T005-B", run_id="T005-B-image-build-R2"),
    )
    assert (
        _resolve_run_id("image_build", "T005-B-image-build-R2")
        == "T005-B-image-build-R2"
    )
    assert (
        _resolve_run_id("image_build", "T005-B-image-build-R3")
        == "T005-B-image-build-R3"
    )
    with pytest.raises(PreflightError, match="not allowed"):
        _resolve_run_id("image_build", "T005-B-image-build-R99")


def test_recipe_includes_compiler_config() -> None:
    import modal_jobs.huginn_integration as huginn_job

    recipe = huginn_job.image_recipe()
    compiler = recipe["compiler"]
    assert compiler["CC"] == "/usr/bin/gcc-13"
    assert compiler["CXX"] == "/usr/bin/g++-13"
    assert compiler["CUDA_HOME"] == "/usr/local/cuda"
    assert compiler["TORCH_CUDA_ARCH_LIST"] == "9.0"
    assert compiler["FLASH_ATTENTION_FORCE_BUILD"] == "TRUE"
    assert "gcc-13" in compiler["apt_packages"]
    assert "g++-13" in compiler["apt_packages"]
    assert recipe["flash_attention"]["force_build"] is True
    assert recipe["env"]["CC"] == "/usr/bin/gcc-13"
    assert recipe["env"]["CXX"] == "/usr/bin/g++-13"
    source = Path("modal_jobs/huginn_integration.py").read_text(encoding="utf-8")
    assert "gcc-13" in source and "g++-13" in source
    assert "FLASH_ATTENTION_FORCE_BUILD" in source
    assert "GPU_PREFLIGHT_REMOTE" in source
    assert "gpu_compiler_preflight.sh" in source
    assert len(huginn_job.image_recipe_hash()) == 64


def test_image_from_id_reattach_path_uses_pinned_sdk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import modal
    import modal_jobs.huginn_integration as huginn_job

    from routerinterp.execution.lifecycle import save_image_record

    assert modal.__version__ == huginn_job.PINNED_MODAL_SDK
    store = tmp_path / "image_ids.json"
    monkeypatch.setattr(
        "routerinterp.execution.lifecycle.image_id_store_path",
        lambda: store,
    )
    huginn_job.reset_runtimes()
    # Local construction of from_id handle (no hydrate / remote).
    img = modal.Image.from_id("im-test-r2-placeholder")
    reattached = huginn_job.attach_approved_configs(img, copy=True)
    assert reattached is not None
    # Matching hash-bound record uses from_id + reattach (no rebuild).
    save_image_record(
        "gpu",
        {
            "image_id": "im-test-r2-reuse",
            "recipe_hash": huginn_job.image_recipe_hash(),
            "config_hashes": huginn_job.approved_config_hashes(),
        },
    )
    reused, meta = huginn_job.resolve_gpu_image(modal, allow_rebuild=False)
    assert meta["mode"] == "reuse"
    assert meta["reattached_configs"] is True
    assert reused is not None
    # Without a matching record, refuse silent rebuild.
    store.write_text("{}\n", encoding="utf-8")
    with pytest.raises(PreflightError, match="refusing silent heavyweight rebuild"):
        huginn_job.resolve_gpu_image(modal, allow_rebuild=False)


def test_plan_lists_r2_invocation() -> None:
    plan = cmd_plan()
    assert "image-build-R2" in plan["invocations"]
    assert "T005-B-image-build-R2" in plan["operation_retry_run_ids"]["image_build"]
