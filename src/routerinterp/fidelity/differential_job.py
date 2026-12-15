"""Complete executable differential study body (ITR-01-R1-B).

Integrates checkpoint loading, paths A–D, floor protocol, behavioral scoring
hooks, durable item checkpoints, and result persistence. Invoked by the Modal
entrypoint after authorization; also runnable on CPU fixtures for orchestration
tests. No automatic retries. Does not launch paid jobs by itself.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from routerinterp.fidelity.differential_harness import (
    apply_floor_acceptance_to_comparison,
    benign_floor_from_batch_pair,
    compare_path_outputs,
)
from routerinterp.fidelity.differential_study import PATHS, path_runtime_config
from routerinterp.fidelity.independent_forward import weight_pack_from_module_state
from routerinterp.fidelity.item_checkpoint import (
    CheckpointManifest,
    ItemCheckpointStore,
)
from routerinterp.fidelity.numerical_compare import capture_primary_post_blocks
from routerinterp.fidelity.path_d import path_d_eager_cpu_forward, path_d_forward
from routerinterp.fidelity.stock_xllm_modal_feasibility import (
    path_c_d_shared_numerical_dependencies,
)
from routerinterp.runtime.config import HuginnRuntimeConfig
from routerinterp.runtime.fixtures import build_tiny_huginn, expected_logical_layers
from routerinterp.runtime.flash_backend import flash_attention_available
from routerinterp.runtime.huginn import HuginnMinimal
from routerinterp.runtime.load import load_huginn_from_artifact


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Tensor):
        return None
    if isinstance(obj, (float, int, str, bool)) or obj is None:
        return obj
    return str(obj)


def build_path_model(
    base: HuginnMinimal,
    path_id: str,
) -> HuginnMinimal:
    """Clone config for path A/B/C onto a freshly built module sharing no state.

    For pretrained runs the caller should load weights after configuring.
    """
    from dataclasses import asdict

    path = next(p for p in PATHS if p.path_id == path_id)
    path_cfg = path_runtime_config(path)
    fields = asdict(base.cfg)
    fields["rmsnorm_affine_gain_mode"] = path_cfg.rmsnorm_affine_gain_mode
    fields["attention_backend"] = path_cfg.attention_backend
    fields["path_label"] = path_cfg.path_label
    cfg = HuginnRuntimeConfig(**fields)
    model = HuginnMinimal(cfg)
    model.load_state_dict(base.state_dict())
    model.eval()
    return model


@torch.inference_mode()
def forward_path(
    model: HuginnMinimal,
    tokens: Tensor,
    *,
    path_id: str,
    identical_batch_init: bool = False,
    capture_activations: bool = True,
    force_path_d_eager: bool = False,
) -> dict[str, Any]:
    """Run one computational path and attach post-block activations when possible."""
    if path_id == "D":
        pack = weight_pack_from_module_state(model.state_dict(), model.cfg)
        if force_path_d_eager or not flash_attention_available():
            out = path_d_eager_cpu_forward(
                tokens,
                pack,
                identical_batch_init=identical_batch_init,
            )
        else:
            out = path_d_forward(
                tokens,
                pack,
                identical_batch_init=identical_batch_init,
                force_fallback=True,
            )
        out["path_id"] = "D"
        return out

    if capture_activations:
        with capture_primary_post_blocks(model) as post:
            out = model(
                tokens,
                return_intermediates=True,
                identical_batch_init=identical_batch_init,
            )
        assert isinstance(out, dict)
        out["post_block"] = dict(post)
    else:
        out = model(
            tokens,
            return_intermediates=True,
            identical_batch_init=identical_batch_init,
        )
        assert isinstance(out, dict)
    out["path_id"] = path_id
    out["identical_batch_init"] = identical_batch_init
    return out


def compare_locked_vs_reference(
    *,
    locked: dict[str, Any],
    reference: dict[str, Any],
    n_experts: int,
    expected_sites: int,
    floor_report: dict[str, Any],
) -> dict[str, Any]:
    comparison = compare_path_outputs(
        locked,
        reference,
        n_experts=n_experts,
        expected_sites=expected_sites,
    )
    acceptance = apply_floor_acceptance_to_comparison(comparison, floor_report)
    return {
        "comparison": _jsonable(comparison),
        "floor_acceptance": acceptance,
        "ok": bool(comparison.get("ok")) and bool(acceptance.get("ok")),
    }


def run_prompt_cell(
    *,
    models: dict[str, HuginnMinimal],
    tokens: Tensor,
    expected_sites: int,
    floor_path_id: str = "B",
    force_path_d_eager: bool = False,
) -> dict[str, Any]:
    """Execute paths A–D + benign floor for one prompt tensor."""
    n_experts = models["B"].cfg.num_experts
    outs: dict[str, dict[str, Any]] = {}
    for path_id in ("A", "B", "C", "D"):
        # Path C requires FLASH; on CPU fixtures skip FLASH and record.
        if path_id == "C" and not flash_attention_available():
            outs[path_id] = {
                "path_id": "C",
                "skipped": True,
                "reason": "FLASH_ATTENTION_unavailable_fail_closed",
            }
            continue
        model = models["B"] if path_id == "D" else models[path_id]
        outs[path_id] = forward_path(
            model,
            tokens,
            path_id=path_id,
            identical_batch_init=False,
            force_path_d_eager=force_path_d_eager,
        )

    # Benign floor on floor_path with identical_batch_init.
    floor_model = models[floor_path_id]
    row = tokens[:1]
    tokens_b2 = row.repeat(2, 1)
    out_b1 = forward_path(
        floor_model,
        row,
        path_id=floor_path_id,
        identical_batch_init=True,
        force_path_d_eager=force_path_d_eager,
    )
    out_b2 = forward_path(
        floor_model,
        tokens_b2,
        path_id=floor_path_id,
        identical_batch_init=True,
        force_path_d_eager=force_path_d_eager,
    )
    floor_report = benign_floor_from_batch_pair(
        out_b1,
        out_b2,
        n_experts=n_experts,
        expected_sites=expected_sites,
    )

    results: dict[str, Any] = {
        "floor": _jsonable(floor_report),
        "shared_kernel_dependencies": path_c_d_shared_numerical_dependencies(),
        "paths_present": sorted(outs.keys()),
    }
    if "D" in outs and not outs["D"].get("skipped") and floor_path_id in outs:
        locked = outs[floor_path_id]
        if not locked.get("skipped"):
            results["locked_vs_D"] = compare_locked_vs_reference(
                locked=locked,
                reference=outs["D"],
                n_experts=n_experts,
                expected_sites=expected_sites,
                floor_report=floor_report,
            )
    results["path_c_status"] = outs.get("C", {})
    results["ok"] = bool(floor_report.get("ok"))
    return results


def load_pretrained_path_models(
    artifact_dir: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[str, HuginnMinimal], dict[str, Any]]:
    """Load checkpoint once; build path A/B/C modules with copied weights."""
    base, meta = load_huginn_from_artifact(artifact_dir, device=device, dtype=dtype)
    out: dict[str, HuginnMinimal] = {}
    for path_id in ("A", "B", "C"):
        out[path_id] = build_path_model(base, path_id)
        out[path_id].to(device=device, dtype=dtype)
        out[path_id].eval()
    return out, meta


def differential_checkpoint_manifest(
    *,
    n_expected: int,
    dataset_sha256: str,
    git_commit_sha: str | None,
    run_id: str,
) -> CheckpointManifest:
    return CheckpointManifest(
        benchmark="itr01_differential",
        split="prompts",
        n_expected=n_expected,
        dataset_sha256=dataset_sha256,
        protocol_id="ITR-01-F2-differential-v1",
        item_id_field="prompt_key",
        deterministic_order="sorted_prompt_key",
        freeze_expert_identities=None,
        seed=20261214,
        scoring_protocol="paths_A_B_C_D_plus_floor",
        git_commit_sha=git_commit_sha,
        run_id=run_id,
    )


def run_differential_study_checkpointed(
    *,
    models: dict[str, HuginnMinimal],
    prompts: list[dict[str, Any]],
    store: ItemCheckpointStore,
    expected_sites: int,
    token_builder: Callable[[dict[str, Any]], Tensor],
    force_path_d_eager: bool = False,
    fail_on_prompt_key: str | None = None,
) -> dict[str, Any]:
    """Drive the prompt loop with durable resume-by-key checkpoints."""
    keyed = []
    for p in prompts:
        key = f"{p['source']}:{p['index']}:{p['seq_bin']}"
        row = dict(p)
        row["prompt_key"] = key
        keyed.append(row)
    pending = store.pending_items(keyed)
    completed = 0
    errors: list[dict[str, Any]] = []
    for prompt in pending:
        key = str(prompt["prompt_key"])
        if fail_on_prompt_key is not None and key == fail_on_prompt_key:
            raise RuntimeError(f"simulated_failure:{key}")
        tokens = token_builder(prompt)
        cell = run_prompt_cell(
            models=models,
            tokens=tokens,
            expected_sites=expected_sites,
            force_path_d_eager=force_path_d_eager,
        )
        store.append_result(
            {
                "prompt_key": key,
                "seq_bin": prompt.get("seq_bin"),
                "n_tokens": prompt.get("n_tokens"),
                "result": cell,
                "ts": time.time(),
            }
        )
        completed += 1
    store.flush_durable()
    expected_ids = [str(p["prompt_key"]) for p in keyed]
    coverage = store.coverage_report(expected_ids)
    return {
        "completed_this_invocation": completed,
        "coverage": coverage,
        "errors": errors,
        "ok": bool(coverage.get("complete_dataset_coverage")),
    }


def run_l40s_differential_remote_body(
    *,
    artifact_dir: str | Path,
    prompts: list[dict[str, Any]],
    checkpoint_root: str | Path,
    run_id: str,
    git_commit_sha: str | None,
) -> dict[str, Any]:
    """Modal remote body: load checkpoint, run study, persist results."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    models, load_meta = load_pretrained_path_models(
        artifact_dir, device=device, dtype=dtype
    )
    expected_sites = expected_logical_layers(models["B"].cfg)
    if expected_sites != 112:
        raise RuntimeError(f"pretrained expected 112 sites, got {expected_sites}")

    manifest = differential_checkpoint_manifest(
        n_expected=len(prompts),
        dataset_sha256=str(hash(tuple(p.get("selection_sha256", "") for p in prompts))),
        git_commit_sha=git_commit_sha,
        run_id=run_id,
    )
    store = ItemCheckpointStore(Path(checkpoint_root), manifest=manifest)

    def _tokens(prompt: dict[str, Any]) -> Tensor:
        ids = prompt.get("token_ids")
        if not ids:
            raise RuntimeError("prompt missing token_ids")
        return torch.tensor([ids], device=device, dtype=torch.long)

    summary = run_differential_study_checkpointed(
        models=models,
        prompts=prompts,
        store=store,
        expected_sites=expected_sites,
        token_builder=_tokens,
        force_path_d_eager=device.type != "cuda",
    )
    return {
        "status": "ok" if summary.get("ok") else "incomplete",
        "device": str(device),
        "dtype": str(dtype),
        "expected_sites": expected_sites,
        "load_meta": load_meta,
        "shared_kernel_dependencies": path_c_d_shared_numerical_dependencies(),
        "summary": summary,
        "placement": {
            "l40s": (
                device.type == "cuda"
                and "L40S" in torch.cuda.get_device_name(0).upper()
            )
            if device.type == "cuda"
            else False,
            "bf16": dtype == torch.bfloat16,
        },
        "no_automatic_retries": True,
        "paid_execution": True,
    }


def build_cpu_fixture_models() -> dict[str, HuginnMinimal]:
    base = build_tiny_huginn(seed=0)
    models = {pid: build_path_model(base, pid) for pid in ("A", "B", "C")}
    return models
