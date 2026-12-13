"""T005-B smoke-test specification and local dry helpers.

The remote acceptance criteria are defined here but not executed in T005-A.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from routerinterp.models.pins import HuginnPins, load_huginn_pins

# Minimal synthetic engineering prompts only — not the research dataset.
SMOKE_PROMPTS: tuple[str, ...] = (
    "Hello",
    "The capital of France is",
)


@dataclass(frozen=True)
class SmokeAcceptanceCriteria:
    """Planned remote checks for authorized T005-B execution."""

    verify_manifest_and_file_hashes: bool = True
    native_loader_initialization: bool = True
    tokenizer_operation: bool = True
    architecture_and_recurrence: bool = True
    actual_h100_hardware: bool = True
    fa3_backend: bool = True
    bf16_weights: bool = True
    evaluation_mode: bool = True
    frozen_parameters: bool = True
    finite_next_token_logits: bool = True
    short_native_inference: bool = True
    identical_input_repeat_comparison: bool = True
    peak_gpu_memory: bool = True
    model_loading_duration: bool = True
    forward_pass_timing: bool = True
    complete_execution_provenance: bool = True
    prompts: tuple[str, ...] = SMOKE_PROMPTS
    notes: tuple[str, ...] = (
        "No research-dataset prompts.",
        "No quantization / state-init patches / alternate attention backends.",
        "No scientific activation interventions or router hooks in T005.",
        "Mocks are not evidence of successful real-model loading.",
    )


@dataclass
class SmokeResult:
    passed: bool
    checks: dict[str, Any] = field(default_factory=dict)
    timings_s: dict[str, float] = field(default_factory=dict)
    peak_gpu_memory_bytes: int | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def acceptance_criteria_dict(
    pins: HuginnPins | None = None,
) -> dict[str, Any]:
    resolved = pins or load_huginn_pins()
    criteria = SmokeAcceptanceCriteria()
    return {
        "task": "T005-B",
        "status": "planned_not_executed",
        "criteria": {
            "verify_manifest_and_file_hashes": criteria.verify_manifest_and_file_hashes,
            "native_loader_initialization": criteria.native_loader_initialization,
            "tokenizer_operation": criteria.tokenizer_operation,
            "architecture_and_recurrence": criteria.architecture_and_recurrence,
            "actual_h100_hardware": criteria.actual_h100_hardware,
            "fa3_backend": criteria.fa3_backend,
            "bf16_weights": criteria.bf16_weights,
            "evaluation_mode": criteria.evaluation_mode,
            "frozen_parameters": criteria.frozen_parameters,
            "finite_next_token_logits": criteria.finite_next_token_logits,
            "short_native_inference": criteria.short_native_inference,
            "identical_input_repeat_comparison": (
                criteria.identical_input_repeat_comparison
            ),
            "peak_gpu_memory": criteria.peak_gpu_memory,
            "model_loading_duration": criteria.model_loading_duration,
            "forward_pass_timing": criteria.forward_pass_timing,
            "complete_execution_provenance": criteria.complete_execution_provenance,
        },
        "prompts": list(criteria.prompts),
        "expected_architecture": {
            "arch": resolved.arch,
            "num_layers": resolved.num_layers,
            "huginn_prelude_layers": resolved.huginn_prelude_layers,
            "huginn_recurrent_layers": resolved.huginn_recurrent_layers,
            "huginn_coda_layers": resolved.huginn_coda_layers,
            "loop_times": resolved.loop_times,
            "model_dim": resolved.model_dim,
            "num_experts": resolved.num_experts,
            "num_activated_experts": resolved.num_activated_experts,
            "vocab_size": resolved.vocab_size,
        },
        "notes": list(criteria.notes),
    }


def compare_logits_close(
    a: Any,
    b: Any,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
    torch_module: Any | None = None,
) -> bool:
    torch = torch_module
    if torch is None:
        import torch as torch_mod

        torch = torch_mod
    return bool(torch.allclose(a, b, atol=atol, rtol=rtol))


def timed(callable_obj: Any) -> tuple[Any, float]:
    start = time.perf_counter()
    value = callable_obj()
    return value, time.perf_counter() - start


def build_provenance(
    *,
    git_commit: str | None,
    pins: HuginnPins,
    hardware: dict[str, Any],
    timings_s: dict[str, float],
    peak_gpu_memory_bytes: int | None,
    config_paths: list[str],
) -> dict[str, Any]:
    return {
        "git_commit": git_commit,
        "hub_id": pins.hub_id,
        "hub_revision": pins.hub_revision,
        "checkpoint_id": pins.checkpoint_id,
        "manifest_sha256": pins.manifest_sha256,
        "xllm_commit": pins.xllm_commit,
        "native_loader": pins.native_loader,
        "hardware": hardware,
        "timings_s": timings_s,
        "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
        "config_paths": config_paths,
    }
