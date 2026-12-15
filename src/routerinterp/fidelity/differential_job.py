"""Complete executable differential study body (ITR-01-R2).

Single pretrained weight allocation; paths A–C via in-place mutation; path D
via share_storage pack. Production FLASH fail-closed. Pinned prompts + SHA-256
provenance. Checkpoints on the models volume with durable flush hooks.
Scientific acceptance is independent of dataset coverage.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from routerinterp.execution.budget_types import repo_root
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
from routerinterp.fidelity.path_switching import (
    apply_computational_path,
    peak_memory_feasibility_report,
    shared_weight_pack,
    verify_path_d_shares_storage,
)
from routerinterp.fidelity.stock_xllm_modal_feasibility import (
    path_c_d_shared_numerical_dependencies,
)
from routerinterp.runtime.config import HuginnRuntimeConfig
from routerinterp.runtime.fixtures import build_tiny_huginn, expected_logical_layers
from routerinterp.runtime.flash_backend import (
    FlashAttentionUnavailableError,
    flash_attention_available,
    require_flash_attention_backend,
)
from routerinterp.runtime.huginn import HuginnMinimal
from routerinterp.runtime.load import load_huginn_from_artifact

PINNED_PROMPTS_REL = Path("execution_records/itr01_r1a/differential_prompts.json")
CHECKPOINT_VOLUME_SUBDIR = "eval_checkpoints/itr01_differential"
PINNED_SELECTION_SHA256 = (
    "a825d266ea1f50b4ce50bc139d64833b746c45674bc1c7e1c6483e6a3e498ff4"
)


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


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def pinned_prompts_path(root: Path | None = None) -> Path:
    return (root or repo_root()) / PINNED_PROMPTS_REL


def load_pinned_differential_prompts(
    path: Path | None = None,
    *,
    expected_selection_sha256: str | None = PINNED_SELECTION_SHA256,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load R1-A pinned prompts. Never regenerates remotely."""
    p = path or pinned_prompts_path()
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "prompts" not in raw:
        raise ValueError(f"invalid pinned prompts file: {p}")
    selection_sha = str(raw.get("selection_sha256") or "")
    if (
        expected_selection_sha256 is not None
        and selection_sha != expected_selection_sha256
    ):
        raise ValueError(
            f"pinned selection_sha256 mismatch: got {selection_sha}, "
            f"expected {expected_selection_sha256}"
        )
    prompts = [dict(row) for row in raw["prompts"]]
    meta = {
        "path": str(p),
        "file_sha256": _sha256_file(p),
        "selection_sha256": selection_sha,
        "n_prompts": len(prompts),
        "seed": raw.get("seed"),
        "regenerated_remotely": False,
        "python_hash_forbidden": True,
    }
    return prompts, meta


def build_path_model(
    base: HuginnMinimal,
    path_id: str,
) -> HuginnMinimal:
    """CPU-fixture helper: clone config onto a fresh module (tiny models only).

    Production must use ``apply_computational_path`` on a shared allocation.
    """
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
    production: bool = False,
) -> dict[str, Any]:
    """Run one computational path and attach post-block activations when possible."""
    if path_id == "D":
        pack = weight_pack_from_module_state(
            model.state_dict(), model.cfg, share_storage=True
        )
        if force_path_d_eager:
            out = path_d_eager_cpu_forward(
                tokens,
                pack,
                identical_batch_init=identical_batch_init,
            )
        else:
            if not flash_attention_available():
                raise FlashAttentionUnavailableError(
                    "path_D: FLASH_ATTENTION unavailable; production "
                    "fails closed (no silent eager fallback)"
                )
            out = path_d_forward(
                tokens,
                pack,
                identical_batch_init=identical_batch_init,
                force_fallback=True,
            )
        out["path_id"] = "D"
        out["share_storage_verified"] = verify_path_d_shares_storage(model, pack)
        return out

    if path_id == "C" and production:
        require_flash_attention_backend(context="path_C_production")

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
        "ok_scientific": bool(acceptance.get("aggregate", {}).get("ok_scientific")),
        "ok_coverage": bool(acceptance.get("aggregate", {}).get("ok_coverage")),
        "ok": bool(comparison.get("ok")) and bool(acceptance.get("ok")),
    }


def run_prompt_cell(
    *,
    model: HuginnMinimal | None = None,
    tokens: Tensor,
    expected_sites: int,
    floor_path_id: str = "B",
    force_path_d_eager: bool = False,
    production: bool = False,
    models: dict[str, HuginnMinimal] | None = None,
) -> dict[str, Any]:
    """Execute paths A–D + benign floor for one prompt tensor (shared weights)."""
    if model is None:
        if models is None:
            raise ValueError("model or models required")
        model = models["B"]
    n_experts = model.cfg.num_experts
    outs: dict[str, dict[str, Any]] = {}

    for path_id in ("A", "B", "C"):
        if path_id == "C" and not production and not flash_attention_available():
            outs[path_id] = {
                "path_id": "C",
                "skipped": True,
                "reason": "FLASH_ATTENTION_unavailable_fail_closed",
            }
            continue
        apply_computational_path(model, path_id)
        if path_id == "C" and production:
            require_flash_attention_backend(context="path_C_prompt_cell")
        outs[path_id] = forward_path(
            model,
            tokens,
            path_id=path_id,
            identical_batch_init=False,
            force_path_d_eager=force_path_d_eager,
            production=production,
        )

    outs["D"] = forward_path(
        model,
        tokens,
        path_id="D",
        identical_batch_init=False,
        force_path_d_eager=force_path_d_eager,
        production=production,
    )

    apply_computational_path(model, floor_path_id)
    row = tokens[:1]
    tokens_b2 = row.repeat(2, 1)
    out_b1 = forward_path(
        model,
        row,
        path_id=floor_path_id,
        identical_batch_init=True,
        force_path_d_eager=force_path_d_eager,
        production=production,
    )
    out_b2 = forward_path(
        model,
        tokens_b2,
        path_id=floor_path_id,
        identical_batch_init=True,
        force_path_d_eager=force_path_d_eager,
        production=production,
    )
    floor_reports: dict[str, Any] = {
        floor_path_id: benign_floor_from_batch_pair(
            out_b1,
            out_b2,
            n_experts=n_experts,
            expected_sites=expected_sites,
        )
    }
    if production or flash_attention_available():
        apply_computational_path(model, "C")
        if production:
            require_flash_attention_backend(context="path_C_floor")
        out_c1 = forward_path(
            model,
            row,
            path_id="C",
            identical_batch_init=True,
            production=production,
        )
        out_c2 = forward_path(
            model,
            tokens_b2,
            path_id="C",
            identical_batch_init=True,
            production=production,
        )
        floor_reports["C"] = benign_floor_from_batch_pair(
            out_c1,
            out_c2,
            n_experts=n_experts,
            expected_sites=expected_sites,
        )

    floor_report = floor_reports[floor_path_id]
    results: dict[str, Any] = {
        "floor": _jsonable(floor_report),
        "floors_by_path": {k: _jsonable(v) for k, v in floor_reports.items()},
        "shared_kernel_dependencies": path_c_d_shared_numerical_dependencies(),
        "paths_present": sorted(outs.keys()),
        "weights_copied": False,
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
    if (
        "C" in outs
        and not outs["C"].get("skipped")
        and "D" in outs
        and not outs["D"].get("skipped")
        and "C" in floor_reports
    ):
        results["C_vs_D"] = compare_locked_vs_reference(
            locked=outs["C"],
            reference=outs["D"],
            n_experts=n_experts,
            expected_sites=expected_sites,
            floor_report=floor_reports["C"],
        )
    results["path_c_status"] = {
        k: outs[k].get("skipped") or outs[k].get("path_id")
        for k in ("A", "B", "C", "D")
        if k in outs
    }
    results["ok_scientific"] = bool(
        (results.get("locked_vs_D") or {}).get("ok_scientific", floor_report.get("ok"))
    )
    results["ok_coverage"] = bool(
        (results.get("locked_vs_D") or {}).get(
            "ok_coverage", floor_report.get("routing_key_coverage_complete")
        )
    )
    results["ok"] = bool(floor_report.get("ok"))
    return results


def load_pretrained_shared_model(
    artifact_dir: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[HuginnMinimal, dict[str, Any]]:
    """Load checkpoint once — single allocation for all computational paths."""
    base, meta = load_huginn_from_artifact(artifact_dir, device=device, dtype=dtype)
    base.eval()
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    mem = peak_memory_feasibility_report(device=dev)
    pack = shared_weight_pack(base)
    share_ok = verify_path_d_shares_storage(base, pack)
    if not share_ok:
        raise RuntimeError("path D pack does not share storage with pretrained weights")
    meta = dict(meta)
    meta["single_allocation"] = True
    meta["weights_copied"] = False
    meta["path_d_share_storage_verified"] = share_ok
    meta["memory_feasibility"] = mem
    return base, meta


def load_pretrained_path_models(
    artifact_dir: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[str, HuginnMinimal], dict[str, Any]]:
    """Compatibility wrapper: returns a single shared model under keys A/B/C."""
    model, meta = load_pretrained_shared_model(
        artifact_dir, device=device, dtype=dtype
    )
    return {"A": model, "B": model, "C": model}, meta


def validate_l40s_bf16_placement(
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    if device.type != "cuda":
        raise RuntimeError(f"placement requires CUDA, got {device}")
    if dtype != torch.bfloat16:
        raise RuntimeError(f"placement requires bfloat16, got {dtype}")
    name = torch.cuda.get_device_name(device)
    if "L40S" not in name.upper() and "L40" not in name.upper():
        raise RuntimeError(f"expected L40S-class GPU, got {name}")
    return {
        "ok": True,
        "device": str(device),
        "dtype": str(dtype),
        "gpu_name": name,
        "total_memory_gib": torch.cuda.get_device_properties(device).total_memory
        / (1024**3),
    }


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
        protocol_id="ITR-01-F2-differential-v2",
        item_id_field="prompt_key",
        deterministic_order="sorted_prompt_key",
        freeze_expert_identities=None,
        seed=20261214,
        scoring_protocol="paths_A_B_C_D_plus_floor",
        git_commit_sha=git_commit_sha,
        run_id=run_id,
    )


def aggregate_floors_by_site_and_bin(
    prompt_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate numerical floor / disagreement across prompts by site and bin."""
    by_site: dict[str, list[float]] = {}
    by_bin: dict[str, list[float]] = {}
    by_site_bin: dict[str, list[float]] = {}
    scientific_flags: list[bool] = []
    coverage_flags: list[bool] = []

    for row in prompt_results:
        seq_bin = str(row.get("seq_bin"))
        locked = row.get("result", {}).get("locked_vs_D") or {}
        scientific_flags.append(bool(locked.get("ok_scientific", False)))
        coverage_flags.append(bool(locked.get("ok_coverage", False)))
        site_results = (locked.get("floor_acceptance") or {}).get("site_results") or {}
        for site_label, site in site_results.items():
            rate = site.get("disagreement_rate")
            if rate is None:
                continue
            r = float(rate)
            by_site.setdefault(site_label, []).append(r)
            by_bin.setdefault(seq_bin, []).append(r)
            by_site_bin.setdefault(f"{site_label}|{seq_bin}", []).append(r)

    def _agg(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {
                "n": 0,
                "mean_disagreement_rate": None,
                "max_disagreement_rate": None,
            }
        return {
            "n": len(vals),
            "mean_disagreement_rate": sum(vals) / len(vals),
            "max_disagreement_rate": max(vals),
            "min_disagreement_rate": min(vals),
            "exact_zero_count": sum(1 for v in vals if v == 0.0),
        }

    return {
        "by_routing_site": {k: _agg(v) for k, v in sorted(by_site.items())},
        "by_length_bin": {k: _agg(v) for k, v in sorted(by_bin.items())},
        "by_site_and_bin": {k: _agg(v) for k, v in sorted(by_site_bin.items())},
        "n_prompts": len(prompt_results),
        "ok_scientific_all_prompts": (
            all(scientific_flags) if scientific_flags else False
        ),
        "ok_coverage_all_prompts": all(coverage_flags) if coverage_flags else False,
        "ok_scientific": all(scientific_flags) if scientific_flags else False,
        "ok_coverage": all(coverage_flags) if coverage_flags else False,
    }


def run_differential_study_checkpointed(
    *,
    model: HuginnMinimal | None = None,
    models: dict[str, HuginnMinimal] | None = None,
    prompts: list[dict[str, Any]],
    store: ItemCheckpointStore,
    expected_sites: int,
    token_builder: Callable[[dict[str, Any]], Tensor],
    force_path_d_eager: bool = False,
    production: bool = False,
    fail_on_prompt_key: str | None = None,
) -> dict[str, Any]:
    """Drive the prompt loop with durable resume-by-key checkpoints."""
    if model is None:
        if models is None:
            raise ValueError("model or models required")
        model = models["B"]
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
            model=model,
            tokens=tokens,
            expected_sites=expected_sites,
            force_path_d_eager=force_path_d_eager,
            production=production,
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
    loaded = list(store.load_completed().values())
    aggregates = aggregate_floors_by_site_and_bin(loaded)
    return {
        "completed_this_invocation": completed,
        "coverage": coverage,
        "errors": errors,
        "aggregates": aggregates,
        "ok_scientific": bool(aggregates.get("ok_scientific")),
        "ok_coverage": bool(coverage.get("complete_dataset_coverage"))
        and bool(aggregates.get("ok_coverage")),
        "ok": bool(coverage.get("complete_dataset_coverage"))
        and bool(aggregates.get("ok_scientific"))
        and bool(aggregates.get("ok_coverage")),
    }


def run_l40s_differential_remote_body(
    *,
    artifact_dir: str | Path,
    prompts: list[dict[str, Any]],
    checkpoint_root: str | Path,
    run_id: str,
    git_commit_sha: str,
    selection_sha256: str,
    prompts_file_sha256: str | None = None,
    on_durable_flush: Callable[[], None] | None = None,
    behavioral_runner: Callable[[HuginnMinimal, torch.device], dict[str, Any]]
    | None = None,
) -> dict[str, Any]:
    """Modal remote body: single allocation, pinned prompts, volume checkpoints."""
    if not git_commit_sha or git_commit_sha in {"None", "unknown"}:
        raise RuntimeError("execution_git_sha must be passed explicitly")
    if not selection_sha256 or len(selection_sha256) != 64:
        raise RuntimeError("selection_sha256 must be an explicit 64-hex SHA-256 digest")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type != "cuda":
        raise RuntimeError("L40S differential remote body requires CUDA")
    placement = validate_l40s_bf16_placement(device=device, dtype=dtype)

    model, load_meta = load_pretrained_shared_model(
        artifact_dir, device=device, dtype=dtype
    )
    expected_sites = expected_logical_layers(model.cfg)
    if expected_sites != 112:
        raise RuntimeError(f"pretrained expected 112 sites, got {expected_sites}")

    dataset_sha256 = _sha256_text(
        json.dumps(
            {
                "selection_sha256": selection_sha256,
                "prompts_file_sha256": prompts_file_sha256,
                "n_prompts": len(prompts),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )

    manifest = differential_checkpoint_manifest(
        n_expected=len(prompts),
        dataset_sha256=dataset_sha256,
        git_commit_sha=git_commit_sha,
        run_id=run_id,
    )
    store = ItemCheckpointStore(
        Path(checkpoint_root),
        manifest=manifest,
        on_durable_flush=on_durable_flush,
    )

    def _tokens(prompt: dict[str, Any]) -> Tensor:
        ids = prompt.get("token_ids")
        if not ids:
            raise RuntimeError("prompt missing token_ids")
        return torch.tensor([ids], device=device, dtype=torch.long)

    summary = run_differential_study_checkpointed(
        model=model,
        prompts=prompts,
        store=store,
        expected_sites=expected_sites,
        token_builder=_tokens,
        force_path_d_eager=False,
        production=True,
    )
    store.flush_durable()

    behavioral: dict[str, Any] | None = None
    if behavioral_runner is not None:
        apply_computational_path(model, "B")
        behavioral = behavioral_runner(model, device)
        store.flush_durable()

    return {
        "status": "ok" if summary.get("ok") else "incomplete",
        "device": str(device),
        "dtype": str(dtype),
        "placement": placement,
        "expected_sites": expected_sites,
        "load_meta": load_meta,
        "execution_git_sha": git_commit_sha,
        "selection_sha256": selection_sha256,
        "prompts_file_sha256": prompts_file_sha256,
        "dataset_sha256": dataset_sha256,
        "shared_kernel_dependencies": path_c_d_shared_numerical_dependencies(),
        "summary": summary,
        "aggregates": summary.get("aggregates"),
        "behavioral": behavioral,
        "ok_scientific": bool(summary.get("ok_scientific")),
        "ok_coverage": bool(summary.get("ok_coverage")),
        "checkpoint_root": str(checkpoint_root),
        "checkpoint_volume_subdir": CHECKPOINT_VOLUME_SUBDIR,
        "single_allocation": True,
        "weights_copied": False,
        "no_automatic_retries": True,
        "paid_execution": True,
        "python_hash_forbidden": True,
        "regenerated_prompts_remotely": False,
    }


def build_cpu_fixture_models() -> dict[str, HuginnMinimal]:
    """Tiny CPU fixtures: shared allocation to exercise in-place switching."""
    base = build_tiny_huginn(seed=0)
    return {"A": base, "B": base, "C": base}
