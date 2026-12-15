"""ITR-01-F2/F3 differential GPU study preparation ($0; no paid execution).

Four computational paths, natural-text inputs, metrics, benign floor protocol,
and pre-registered 2× floor acceptance — locked before any GPU launch.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from routerinterp.fidelity.datasets import acquire_arc_easy, acquire_hellaswag
from routerinterp.fidelity.eval_plans import MEASURED_FULL_FORWARD_SECONDS
from routerinterp.fidelity.frozen_expert import (
    arc_easy_choices,
    arc_easy_context,
    parse_arc_easy_row,
)
from routerinterp.fidelity.hellaswag import parse_hellaswag_row
from routerinterp.models.calib_estimate import PINNED_EXISTING_IMAGE_ID
from routerinterp.models.compute_cost import load_pricing
from routerinterp.runtime.config import HuginnRuntimeConfig

XLLM_PIN = "755c7b3a91081fe0f83500eabd53bd2490b8b745"
STUDY_SEED = 20261214
N_PROMPTS_TARGET = 64
SEQ_BINS = (16, 32, 64, 128, 256)


@dataclass(frozen=True)
class ComputationalPath:
    path_id: str
    label: str
    description: str
    rmsnorm_affine_gain_mode: str
    attention_backend: str
    is_independent_comparator: bool
    notes: tuple[str, ...]


PATHS: tuple[ComputationalPath, ...] = (
    ComputationalPath(
        path_id="A",
        label="original_runtime",
        description="Pre-ITR-01-R1 eager runtime with legacy fp32 RMSNorm gain.",
        rmsnorm_affine_gain_mode="legacy_fp32_gain",
        attention_backend="eager",
        is_independent_comparator=False,
        notes=("Comparison / ablation path only; not the locked scientific runtime.",),
    ),
    ComputationalPath(
        path_id="B",
        label="rmsnorm_corrected_eager",
        description="Kernel-semantics RMSNorm gain + eager attention.",
        rmsnorm_affine_gain_mode="kernel_param_dtype",
        attention_backend="eager",
        is_independent_comparator=False,
        notes=("Default corrected eager candidate.",),
    ),
    ComputationalPath(
        path_id="C",
        label="rmsnorm_corrected_sdpa_flash",
        description=(
            "Kernel-semantics RMSNorm + PyTorch SDPA flash (FA2-class). "
            "No FA3 compilation."
        ),
        rmsnorm_affine_gain_mode="kernel_param_dtype",
        attention_backend="sdpa_flash",
        is_independent_comparator=False,
        notes=(
            "Must NOT be used as its own independent comparator for F2 acceptance.",
            "Compared against path D (or documented fallback).",
        ),
    ),
    ComputationalPath(
        path_id="D",
        label="upstream_source_semantics_reference",
        description=(
            "Independently derived upstream source-semantics reference. "
            "Preferred: stock xLLM load_native_model + xllm_extension + FA2."
        ),
        rmsnorm_affine_gain_mode="kernel_param_dtype",
        attention_backend="sdpa_flash",
        is_independent_comparator=True,
        notes=(
            "Preferred gold path: stock xLLM with FA2 wheels (not FA3).",
            "Fallback if stock infeasible: kernel-semantics RMSNorm + SDPA-flash "
            "implemented independently of path C wiring (references.py + "
            "explicit SDPA call site), with limitations documented.",
            "Path C must not serve as path D.",
        ),
    ),
)


def path_runtime_config(path: ComputationalPath) -> HuginnRuntimeConfig:
    return HuginnRuntimeConfig(
        rmsnorm_affine_gain_mode=path.rmsnorm_affine_gain_mode,  # type: ignore[arg-type]
        attention_backend=path.attention_backend,  # type: ignore[arg-type]
        path_label=path.path_id,  # type: ignore[arg-type]
    )


def stock_xllm_reference_plan() -> dict[str, Any]:
    return {
        "preferred": {
            "engine": "stock_xllm_load_native_model",
            "xllm_commit": XLLM_PIN,
            "attention": "FA2 via causal_attn_backend=flash",
            "extension": "xllm_extension CUDA ops for GroupRMSNorm/mgmm",
            "fa3_restart_forbidden": True,
            "build_cap_usd": 5.0,
        },
        "feasibility_status": "unverified_at_prepare",
        "fallback_if_infeasible": {
            "engine": "independent_kernel_semantics_reference",
            "components": {
                "rmsnorm": "references.ref_rmsnorm_affine (kernel param-dtype gain)",
                "attention": "F.scaled_dot_product_attention is_causal (FA2-class)",
                "routing_experts": "references.py formulas",
            },
            "limitations": (
                "Not bit-identical to stock CUDA GroupRMSNorm/mgmm kernels.",
                "SDPA flash backend may differ from xLLM flash.py wrappers.",
                "Cannot close F2 alone if stock xLLM remains inaccessible; "
                "acceptance then requires explicit limitation disclosure and "
                "research-lead disposition.",
            ),
            "must_not_reuse_path_C_as_comparator": True,
        },
    }


def preregistered_floor_criterion() -> dict[str, Any]:
    """Pre-register 2× benign-floor rule before any GPU study (no post-hoc)."""
    return {
        "criterion_id": "ITR-01-F2-2x-benign-floor",
        "locked_before_execution": True,
        "post_hoc_threshold_adjustment_forbidden": True,
        "benign_floor_definition": {
            "protocol": (
                "Identical inputs and identical recurrent initialization; "
                "compare the same computational path at B=1 vs B=2 "
                "(row 0 of B=2 vs the B=1 run)."
            ),
            "metric": "unordered_top2_expert_identity_disagreement_rate",
            "aggregation": "per (stage, iteration, physical_layer); also report "
            "length-binned and global means",
            "zero_floor_handling": {
                "if_floor_equals_zero": (
                    "Require absolute disagreement rate == 0 against the "
                    "source-semantics comparator at that site. "
                    "Do not invent an epsilon floor."
                ),
                "if_floor_undefined_insufficient_samples": (
                    "Mark site as inconclusive; do not pass the site."
                ),
            },
            "site_specific": True,
        },
        "acceptance": {
            "routing_identity_disagreement_vs_source": (
                "disagreement_rate(locked_runtime, path_D) "
                "<= 2 * benign_floor_rate(same_site)"
            ),
            "when_floor_zero": "disagreement_rate must be exactly 0",
            "item_level_prediction_agreement_min": 0.99,
            "max_sequence_length_tokens": 256,
            "report_separately_by": (
                "stage",
                "iteration",
                "physical_layer",
                "sequence_length_bin",
            ),
        },
        "metrics_required": (
            "unordered_top2_expert_identity_disagreement",
            "gate_mass_tvd_25_experts",
            "router_logit_differences",
            "activation_and_final_logit_differences",
            "output_distribution_kl",
            "per_choice_nll_differences",
            "router_decision_margins",
        ),
    }


def _estimate_prompt_tokens(text: str) -> int:
    # Whitespace heuristic for selection only; tokenizer lengths used at execution.
    return max(1, len(text.split()))


def select_differential_prompts(
    *,
    n_target: int = N_PROMPTS_TARGET,
    seed: int = STUDY_SEED,
) -> dict[str, Any]:
    """Deterministic ~64 natural-text prompts from public HS/ARC (not sealed test)."""
    hs_meta = acquire_hellaswag()
    arc_meta = acquire_arc_easy()
    hs_rows = [
        json.loads(line)
        for line in Path(hs_meta["normalized_jsonl"]).read_text().splitlines()
        if line.strip()
    ]
    arc_rows = [
        json.loads(line)
        for line in Path(arc_meta["normalized_jsonl"]).read_text().splitlines()
        if line.strip()
    ]

    candidates: list[dict[str, Any]] = []
    for i, row in enumerate(hs_rows):
        ex = parse_hellaswag_row(row, index=i)
        # Use context+first ending as a natural prompt proxy for routing study.
        text = f"{ex.ctx_a} {ex.ctx_b} {ex.endings[0]}".strip()
        n_tok = _estimate_prompt_tokens(text)
        if 16 <= n_tok <= 256:
            candidates.append(
                {
                    "source": "hellaswag_validation",
                    "index": i,
                    "item_id": ex.item_id,
                    "text": text,
                    "approx_tokens": n_tok,
                    "sealed_test_partition": False,
                }
            )
    for i, row in enumerate(arc_rows):
        ex = parse_arc_easy_row(row, index=i)
        ctx = arc_easy_context(ex)
        choice0 = arc_easy_choices(ex)[0]
        text = f"{ctx} {choice0}".strip()
        n_tok = _estimate_prompt_tokens(text)
        if 16 <= n_tok <= 256:
            candidates.append(
                {
                    "source": "arc_easy_test",
                    "index": i,
                    "item_id": ex.item_id,
                    "text": text,
                    "approx_tokens": n_tok,
                    "sealed_test_partition": False,
                }
            )

    # Deterministic stratified sample across length bins.
    by_bin: dict[int, list[dict[str, Any]]] = {b: [] for b in SEQ_BINS}
    for c in candidates:
        bin_id = min(SEQ_BINS, key=lambda b: abs(b - int(c["approx_tokens"])))
        by_bin[bin_id].append(c)

    selected: list[dict[str, Any]] = []
    per_bin = max(1, n_target // len(SEQ_BINS))
    for bin_id in SEQ_BINS:
        pool = sorted(
            by_bin[bin_id],
            key=lambda r: hashlib.sha256(
                f"{seed}:{r['source']}:{r['index']}".encode()
            ).hexdigest(),
        )
        take = pool[:per_bin]
        for r in take:
            r = dict(r)
            r["seq_bin"] = bin_id
            selected.append(r)

    # Top up deterministically if short.
    if len(selected) < n_target:
        remaining = [
            c
            for c in sorted(
                candidates,
                key=lambda r: hashlib.sha256(
                    f"{seed}:fill:{r['source']}:{r['index']}".encode()
                ).hexdigest(),
            )
            if (c["source"], c["index"])
            not in {(s["source"], s["index"]) for s in selected}
        ]
        for c in remaining:
            if len(selected) >= n_target:
                break
            c = dict(c)
            c["seq_bin"] = min(SEQ_BINS, key=lambda b: abs(b - int(c["approx_tokens"])))
            selected.append(c)

    selected = selected[:n_target]
    digest = hashlib.sha256(
        json.dumps(
            [{"s": s["source"], "i": s["index"]} for s in selected],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return {
        "n": len(selected),
        "n_target": n_target,
        "seed": seed,
        "seq_bins": list(SEQ_BINS),
        "selection_sha256": digest,
        "sealed_test_partition_accessed": False,
        "sources": {
            "hellaswag": hs_meta["normalized_sha256"],
            "arc_easy": arc_meta["normalized_sha256"],
        },
        "prompts": selected,
        "ok": len(selected) >= min(48, n_target),
    }


def unordered_top2_disagreement(a: list[int], b: list[int]) -> bool:
    return set(a) != set(b)


def gate_mass_tvd(p: list[float], q: list[float]) -> float:
    if len(p) != len(q):
        raise ValueError("gate mass length mismatch")
    return 0.5 * sum(abs(float(x) - float(y)) for x, y in zip(p, q, strict=True))


def cost_envelope_differential_study(
    *,
    n_prompts: int = N_PROMPTS_TARGET,
    n_paths: int = 4,
    floor_batch_sizes: tuple[int, ...] = (1, 2),
    behavioral_subset: int = 500,
) -> dict[str, Any]:
    """Measured-throughput cost estimate; prepare-only (not authorized to spend)."""
    pricing = load_pricing()
    # ~1 forward per prompt per path + floor doubles + subset scoring overhead.
    n_forwards = (
        n_prompts * n_paths
        + n_prompts * len(floor_batch_sizes)
        + behavioral_subset * 4  # HS/ARC choice scoring ballpark
    )
    marginal_s = n_forwards * MEASURED_FULL_FORWARD_SECONDS
    startup_s = 300.0
    billable_s = marginal_s + startup_s
    gpu_rate = float(pricing["gpu_usd_per_sec"]["L40S"])
    cpu_rate = float(pricing["cpu_usd_per_core_per_sec"])
    mem_rate = float(pricing["memory_usd_per_gib_per_sec"])
    gpu_usd = billable_s * gpu_rate
    cpu_usd = billable_s * 8.0 * cpu_rate
    mem_usd = billable_s * 48.0 * mem_rate
    total = gpu_usd + cpu_usd + mem_usd
    return {
        "status": "proposed_prepare_only",
        "authorized_to_spend": False,
        "n_full_forwards_estimate": n_forwards,
        "sec_per_full_forward_measured": MEASURED_FULL_FORWARD_SECONDS,
        "billable_seconds": billable_s,
        "breakdown_usd": {
            "gpu": gpu_usd,
            "cpu": cpu_usd,
            "memory": mem_usd,
            "total": total,
        },
        "ceiling_guidance_usd": 5.0,
        "optional_stock_xllm_build_cap_usd": 5.0,
        "existing_image_id": PINNED_EXISTING_IMAGE_ID,
        "detached_execution": True,
        "durable_checkpoints": True,
        "verified_termination_required": True,
        "within_five_dollars_without_build": total <= 5.0,
        "ok": total <= 5.0 + 1e-9,
    }


def backend_lock_specification() -> dict[str, Any]:
    return {
        "spec_id": "ITR-01-F3-backend-lock",
        "status": "prepared_pending_study",
        "candidates": {
            "eager": "xLLM backend=None path (bf16 scores)",
            "sdpa_flash": "torch SDPA flash / FA2-class",
            "stock_xllm_flash": "xLLM flash.py FA2 (preferred if stock feasible)",
        },
        "lock_rule": (
            "After the differential study, lock exactly one attention backend "
            "for all T006–T010 data. Record measured routing disagreement "
            "vs the source-semantics path under the pre-registered 2× floor "
            "criterion."
        ),
        "fa3_compilation_forbidden": True,
        "path_C_not_independent_comparator": True,
    }


def build_differential_study_prepare_report() -> dict[str, Any]:
    prompts = select_differential_prompts()
    floor = preregistered_floor_criterion()
    cost = cost_envelope_differential_study(n_prompts=int(prompts["n"]))
    stock = stock_xllm_reference_plan()
    return {
        "task_id": "ITR-01-R1-F2-F3",
        "paid_execution": False,
        "paths": [asdict(p) for p in PATHS],
        "path_configs": {
            p.path_id: {
                "rmsnorm_affine_gain_mode": p.rmsnorm_affine_gain_mode,
                "attention_backend": p.attention_backend,
                "is_independent_comparator": p.is_independent_comparator,
            }
            for p in PATHS
        },
        "prompts": prompts,
        "floor_criterion": floor,
        "stock_xllm_reference": stock,
        "backend_lock": backend_lock_specification(),
        "cost_envelope": cost,
        "reporting_axes": (
            "stage",
            "iteration",
            "physical_layer",
            "sequence_length_bin",
        ),
        "ok": bool(prompts.get("ok")) and bool(cost.get("ok")),
    }
