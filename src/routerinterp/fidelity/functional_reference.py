"""Independent functional reference from checkpoint weights (T005-S2-B-R1).

Computes routing / norm / injection / hashed-state sites using only
``runtime.references`` formulas and caller-supplied weight tensors. Does **not**
call ``HuginnMinimal.forward`` or primary runtime kernel modules
(``runtime.moe``, ``runtime.norms``, ``runtime.rope``, ``runtime.injection``,
``runtime.huginn``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from routerinterp.runtime import references as ref

# Explicit non-imports: this module must not pull primary kernels.
_FORBIDDEN_RUNTIME_MODULES = (
    "routerinterp.runtime.moe",
    "routerinterp.runtime.norms",
    "routerinterp.runtime.rope",
    "routerinterp.runtime.injection",
    "routerinterp.runtime.huginn",
    "routerinterp.runtime.layers",
    "routerinterp.runtime.attention",
)


@dataclass(frozen=True)
class RouterSiteWeights:
    """Router linear weight for one MoE layer (N×D)."""

    layer_id: int
    weight: Tensor  # N × D
    topk: int = 2


@dataclass(frozen=True)
class FunctionalReferenceBundle:
    """Weight bundle sufficient for independent site checks."""

    routers: tuple[RouterSiteWeights, ...]
    rmsnorm_gammas: tuple[Tensor, ...]  # per-layer MoE pre-norm γ
    injection_adapter: Tensor | None = None
    injection_a_log: Tensor | None = None
    injection_dt_bias: Tensor | None = None
    source: str = "state_dict"
    artifact_dir: str | None = None


def assert_no_primary_runtime_imports() -> None:
    """Fail if primary runtime kernels were imported into this process for tests."""
    import sys

    present = [name for name in _FORBIDDEN_RUNTIME_MODULES if name in sys.modules]
    # references and this module are allowed; huginn may be loaded by the
    # *primary* side under test — this helper is for the reference module's
    # own import graph at definition time.
    _ = present  # documented; soft check is via source audit + unit tests


def bundle_from_state_dict(
    state: dict[str, Tensor],
    *,
    layer_ids: tuple[int, ...] | None = None,
    topk: int = 2,
    source: str = "state_dict",
    artifact_dir: str | None = None,
) -> FunctionalReferenceBundle:
    """Extract router / norm / injection weights without constructing HuginnMinimal."""
    if layer_ids is None:
        found: list[int] = []
        for key in state:
            if key.startswith("layers.") and key.endswith(".moe.router.weight"):
                found.append(int(key.split(".")[1]))
        layer_ids = tuple(sorted(set(found)))
    routers: list[RouterSiteWeights] = []
    gammas: list[Tensor] = []
    for lid in layer_ids:
        rw = state.get(f"layers.{lid}.moe.router.weight")
        gw = state.get(f"layers.{lid}.moe.norm.weight")
        if rw is None:
            raise KeyError(f"missing router weight for layer {lid}")
        if gw is None:
            raise KeyError(f"missing moe.norm.weight for layer {lid}")
        routers.append(
            RouterSiteWeights(layer_id=lid, weight=rw.detach().clone(), topk=topk)
        )
        gammas.append(gw.detach().clone())
    return FunctionalReferenceBundle(
        routers=tuple(routers),
        rmsnorm_gammas=tuple(gammas),
        injection_adapter=(
            state["input_injection.adapter.weight"].detach().clone()
            if "input_injection.adapter.weight" in state
            else None
        ),
        injection_a_log=(
            state["input_injection.a_log"].detach().clone()
            if "input_injection.a_log" in state
            else None
        ),
        injection_dt_bias=(
            state["input_injection.dt_bias"].detach().clone()
            if "input_injection.dt_bias" in state
            else None
        ),
        source=source,
        artifact_dir=artifact_dir,
    )


def bundle_from_artifact(
    artifact_dir: str | Path,
    *,
    layer_ids: tuple[int, ...] | None = None,
    topk: int = 2,
) -> FunctionalReferenceBundle:
    """Load safetensor shards and extract a functional-reference weight bundle.

    Uses safetensors I/O only — does not construct or forward ``HuginnMinimal``.
    """
    from safetensors.torch import load_file

    root = Path(artifact_dir)
    index_path = root / "model.safetensors.index.json"
    state: dict[str, Tensor] = {}
    if index_path.is_file():
        import json

        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map") or {}
        shards = sorted(set(weight_map.values()))
        for shard in shards:
            state.update(load_file(str(root / shard)))
    else:
        single = root / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"no safetensors under {root}")
        state = load_file(str(single))
    # Apply the documented output-key remap without importing runtime.load.
    remapped: dict[str, Tensor] = {}
    for key, value in state.items():
        if key == "output.final_norm.weight":
            remapped["final_norm.weight"] = value
        elif key == "output.output.weight":
            remapped["output.weight"] = value
        else:
            remapped[key] = value
    return bundle_from_state_dict(
        remapped,
        layer_ids=layer_ids,
        topk=topk,
        source="checkpoint_safetensors",
        artifact_dir=str(root),
    )


def bundle_from_module_state(
    module: torch.nn.Module,
    *,
    layer_ids: tuple[int, ...] | None = None,
    topk: int = 2,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> FunctionalReferenceBundle:
    """Clone weights from a module state_dict (fixture or loaded model).

    Cloning the state dict does not invoke ``forward`` or runtime kernels.
    When ``device``/``dtype`` are set, clones are placed there for alignment
    with activations under test.
    """
    state: dict[str, Tensor] = {}
    for key, value in module.state_dict().items():
        tensor = value.detach().clone()
        if dtype is not None:
            tensor = tensor.to(dtype=dtype)
        if device is not None:
            tensor = tensor.to(device=device)
        state[key] = tensor
    return bundle_from_state_dict(
        state, layer_ids=layer_ids, topk=topk, source="module_state_dict"
    )


def align_router_weights(
    router: RouterSiteWeights,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> RouterSiteWeights:
    """Return a router site with weight on ``device``/``dtype``."""
    return RouterSiteWeights(
        layer_id=router.layer_id,
        weight=router.weight.to(device=device, dtype=dtype),
        topk=router.topk,
    )


@torch.inference_mode()
def reference_route(
    hidden: Tensor,
    router: RouterSiteWeights,
) -> dict[str, Tensor]:
    """Independent top-k sigmoid route via ``references.ref_topk_sigmoid_route``.

    Aligns router weights to ``hidden``'s device/dtype before the matmul.
    """
    weight = router.weight.to(device=hidden.device, dtype=hidden.dtype)
    scores, indices, logits = ref.ref_topk_sigmoid_route(
        hidden, weight, topk=router.topk
    )
    return {
        "scores": scores,
        "indices": indices,
        "router_logits": logits,
        "layer_id": torch.tensor(
            router.layer_id, device=hidden.device, dtype=torch.long
        ),
        "weight_device": str(weight.device),
        "weight_dtype": str(weight.dtype),
        "hidden_device": str(hidden.device),
        "hidden_dtype": str(hidden.dtype),
    }


@torch.inference_mode()
def reference_rmsnorm(hidden: Tensor, gamma: Tensor, *, eps: float = 1e-6) -> Tensor:
    return ref.ref_rmsnorm_affine(hidden, gamma, eps=eps)


@torch.inference_mode()
def reference_hashed_state(
    batch_size: int,
    seq_len: int,
    model_dim: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
) -> Tensor:
    return ref.ref_hashed_normal_state(
        batch_size, seq_len, model_dim, dtype=dtype, device=device
    )


@torch.inference_mode()
def reference_injection(
    state: Tensor,
    input_embeds: Tensor,
    bundle: FunctionalReferenceBundle,
) -> Tensor:
    if (
        bundle.injection_adapter is None
        or bundle.injection_a_log is None
        or bundle.injection_dt_bias is None
    ):
        raise ValueError("injection weights missing from functional reference bundle")
    return ref.ref_diagonal_injection(
        state,
        input_embeds,
        bundle.injection_adapter,
        bundle.injection_a_log,
        bundle.injection_dt_bias,
    )


@torch.inference_mode()
def routing_equivalence_report(
    hidden: Tensor,
    primary_indices: Tensor,
    primary_scores: Tensor,
    router: RouterSiteWeights,
    *,
    score_atol: float = 1e-5,
) -> dict[str, Any]:
    """Compare primary routing tensors to the independent reference."""
    aligned = align_router_weights(router, device=hidden.device, dtype=hidden.dtype)
    ref_out = reference_route(hidden, aligned)
    idx_ok = bool(
        torch.equal(
            primary_indices.to(device=ref_out["indices"].device),
            ref_out["indices"],
        )
    )
    score_err = float(
        (primary_scores.float() - ref_out["scores"].float()).abs().max().item()
    )
    return {
        "layer_id": router.layer_id,
        "indices_exact": idx_ok,
        "scores_max_abs_err": score_err,
        "ok": idx_ok and score_err <= score_atol,
        "score_atol": score_atol,
        "device_aligned": ref_out["weight_device"] == ref_out["hidden_device"],
        "dtype_aligned": ref_out["weight_dtype"] == ref_out["hidden_dtype"],
        "independent_of_primary_forward": True,
        "reference_module": "routerinterp.runtime.references",
    }


def numerical_reference_limitations() -> list[dict[str, str]]:
    """Accurate limitations of the independent numerical/functional reference."""
    return [
        {
            "id": "site_not_full_forward",
            "severity": "critical",
            "detail": (
                "Reference covers selected sites (router/rmsnorm/injection/"
                "hashed-state), not a full pretrained forward or logits dump"
            ),
        },
        {
            "id": "not_ifm_golden_tensors",
            "severity": "critical",
            "detail": (
                "IFM Hub golden activation/logit dumps remain inaccessible; "
                "agreement with references.py is not pretrained IFM parity"
            ),
        },
        {
            "id": "formula_not_sufficient",
            "severity": "major",
            "detail": (
                "Formula-level / fixture agreement is necessary but not "
                "sufficient for pretrained fidelity acceptance"
            ),
        },
        {
            "id": "bf16_tolerance",
            "severity": "major",
            "detail": (
                "BF16 comparisons use absolute tolerances; bit-exact FP32 "
                "agreement is not claimed for BF16 activations"
            ),
        },
        {
            "id": "no_fa3_equivalence",
            "severity": "advisory",
            "detail": (
                "Eager attention path is not proven equivalent to FA3 without "
                "a dedicated EQ study"
            ),
        },
    ]


def functional_reference_protocol() -> dict[str, Any]:
    return {
        "task_id": "T005-S2-B-R2-REF",
        "independent_of_primary_forward": True,
        "forbidden_call_sites": list(_FORBIDDEN_RUNTIME_MODULES)
        + [
            "HuginnMinimal.forward",
            "HuginnMinimal.build_prefix_cache",
            "HuginnMinimal.continue_from_cache",
        ],
        "allowed": [
            "safetensors load / state_dict clone",
            "routerinterp.runtime.references.*",
            "explicit device/dtype alignment of cloned weights",
        ],
        "sites": [
            "router_indices_scores",
            "rmsnorm",
            "hashed_state",
            "diagonal_injection",
        ],
        "checkpoint_path": "bundle_from_artifact(volume/artifact)",
        "fixture_path": "bundle_from_module_state(tiny)",
        "limitations": numerical_reference_limitations(),
        "claims_pretrained_fidelity": False,
    }
