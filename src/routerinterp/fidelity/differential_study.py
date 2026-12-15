"""ITR-01-F2/F3 differential GPU study preparation ($0; no paid execution).

Four computational paths, natural-text inputs, metrics, benign floor protocol,
and pre-registered 2× floor acceptance — locked before any GPU launch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from routerinterp.fidelity.eval_plans import MEASURED_FULL_FORWARD_SECONDS
from routerinterp.fidelity.path_d import investigate_stock_xllm_fa2_feasibility
from routerinterp.fidelity.tokenizer_prompts import (
    N_PROMPTS_TARGET,
    STUDY_SEED,
    select_tokenizer_length_prompts,
)
from routerinterp.models.calib_estimate import PINNED_EXISTING_IMAGE_ID
from routerinterp.models.compute_cost import load_pricing
from routerinterp.models.schedule import HUGINN_500B_LOGICAL_LAYER_APPLICATIONS
from routerinterp.runtime.config import HuginnRuntimeConfig
from routerinterp.runtime.flash_backend import flash_attention_probe

XLLM_PIN = "755c7b3a91081fe0f83500eabd53bd2490b8b745"
EXPECTED_ROUTING_SITES = HUGINN_500B_LOGICAL_LAYER_APPLICATIONS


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
    feasibility = investigate_stock_xllm_fa2_feasibility()
    return {
        "preferred": {
            "engine": "stock_xllm_load_native_model",
            "xllm_commit": XLLM_PIN,
            "attention": "FA2 via causal_attn_backend=flash",
            "extension": "xllm_extension CUDA ops for GroupRMSNorm/mgmm",
            "fa3_restart_forbidden": True,
            "build_cap_usd": 5.0,
        },
        "feasibility_status": (
            "feasible_on_host"
            if feasibility["stock_xllm_fa2_feasible_on_this_host"]
            else "infeasible_on_host_use_independent_fallback"
        ),
        "feasibility_probe": feasibility,
        "executable_path_d": {
            "module": "routerinterp.fidelity.path_d",
            "attention_fn": (
                "routerinterp.runtime.references.ref_causal_attention_sdpa_flash"
            ),
            "not_path_c": "routerinterp.runtime.attention.CausalAttention",
            "configuration_label_alone_insufficient": True,
        },
        "fallback_if_infeasible": {
            "engine": "independent_kernel_semantics_reference",
            "components": {
                "rmsnorm": "references.ref_rmsnorm_affine (kernel param-dtype gain)",
                "attention": (
                    "references.ref_causal_attention_sdpa_flash "
                    "(SDPBackend.FLASH_ATTENTION fail-closed)"
                ),
                "routing_experts": "references.py formulas",
                "forward": "independent_forward / path_d_forward",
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


def select_differential_prompts(
    *,
    n_target: int = N_PROMPTS_TARGET,
    seed: int = STUDY_SEED,
) -> dict[str, Any]:
    """Deterministic ~64 natural-text prompts with pinned-tokenizer lengths."""
    return select_tokenizer_length_prompts(n_target=n_target, seed=seed)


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
    floor_paths: int = 2,
    floor_batch_sizes: tuple[int, ...] = (1, 2),
    behavioral_subset: int = 500,
    n_hs_subset: int = 350,
    n_arc_subset: int = 150,
    hs_choices: int = 4,
    arc_mean_choices: float = 4.0,
    instrumentation_overhead_factor: float = 1.15,
    startup_s: float = 300.0,
) -> dict[str, Any]:
    """Recalculated measured-throughput cost from actual forward counts.

    Includes both scoring protocols, path-D reference execution, instrumentation
    overhead, and startup. Prepare-only — not authorized to spend.
    """
    pricing = load_pricing()

    # Differential: one full forward per prompt per path (A–D), path D = reference.
    diff_forwards = n_prompts * n_paths
    # Benign floor: B=1 and B=2 on floor_paths (typically B and C), identical init.
    # B=2 counts as one batched forward call (not 2× B=1 linearization).
    floor_forwards = n_prompts * floor_paths * len(floor_batch_sizes)
    # Behavioral carryover: two scoring protocols × (HS + ARC natural + ARC frozen).
    # Upstream batched: 1 forward per item; B=1 protocol: 1 forward per choice.
    hs_upstream = n_hs_subset  # B = n_choices batched item forward
    hs_b1 = n_hs_subset * hs_choices
    arc_natural_upstream = n_arc_subset
    arc_natural_b1 = int(round(n_arc_subset * arc_mean_choices))
    arc_frozen_upstream = n_arc_subset
    arc_frozen_b1 = int(round(n_arc_subset * arc_mean_choices))
    behavioral_forwards = (
        hs_upstream
        + hs_b1
        + arc_natural_upstream
        + arc_natural_b1
        + arc_frozen_upstream
        + arc_frozen_b1
    )

    base_forwards = diff_forwards + floor_forwards + behavioral_forwards
    instrumented_forwards = base_forwards * instrumentation_overhead_factor
    marginal_s = instrumented_forwards * MEASURED_FULL_FORWARD_SECONDS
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
        "forward_counts": {
            "differential_paths_a_to_d": diff_forwards,
            "benign_floor_b1_b2": floor_forwards,
            "behavioral_carryover": {
                "hellaswag_upstream_batched": hs_upstream,
                "hellaswag_b1_per_choice": hs_b1,
                "arc_natural_upstream_batched": arc_natural_upstream,
                "arc_natural_b1_per_choice": arc_natural_b1,
                "arc_frozen_upstream_batched": arc_frozen_upstream,
                "arc_frozen_b1_per_choice": arc_frozen_b1,
                "total": behavioral_forwards,
            },
            "base_total": base_forwards,
            "instrumentation_overhead_factor": instrumentation_overhead_factor,
            "instrumented_total": instrumented_forwards,
            "includes_path_d_reference": True,
            "includes_both_scoring_protocols": True,
            "routing_sites_per_forward": EXPECTED_ROUTING_SITES,
        },
        "n_full_forwards_estimate": instrumented_forwards,
        "sec_per_full_forward_measured": MEASURED_FULL_FORWARD_SECONDS,
        "startup_seconds": startup_s,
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
    probe = flash_attention_probe()
    return {
        "spec_id": "ITR-01-F3-backend-lock",
        "status": "prepared_pending_study",
        "candidates": {
            "eager": "xLLM backend=None path (bf16 scores)",
            "sdpa_flash": "torch SDPA FLASH_ATTENTION only (path C; fail-closed)",
            "stock_xllm_flash": "xLLM flash.py FA2 (preferred if stock feasible)",
        },
        "path_c_enforcement": {
            "backend": "SDPBackend.FLASH_ATTENTION",
            "fail_closed": True,
            "fa3_forbidden": True,
            "host_probe": probe,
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
    n_hs = int(round(500 * 0.7))
    n_arc = 500 - n_hs
    cost = cost_envelope_differential_study(
        n_prompts=int(prompts["n"]),
        n_hs_subset=n_hs,
        n_arc_subset=n_arc,
    )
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
        "expected_routing_sites": EXPECTED_ROUTING_SITES,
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
