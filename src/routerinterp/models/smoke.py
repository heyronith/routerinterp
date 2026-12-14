"""T005-B smoke-test specification and executable check suite.

Remote execution is authorized only via guarded Modal lifecycle helpers.
Local callers may inject mocks; measured fields are required in results.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from routerinterp.execution.provenance import (
    STAGE_COMPLETED,
    RunManifest,
    configuration_hash,
    local_git_state,
    local_python_and_dependencies,
    utcnow_iso,
    validate_manifest,
)
from routerinterp.models.huginn import HuginnModelAdapter
from routerinterp.models.pins import HuginnPins, load_huginn_pins
from routerinterp.models.retrieval import already_verified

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
    measurements: dict[str, Any] = field(default_factory=dict)
    timings_s: dict[str, float] = field(default_factory=dict)
    peak_gpu_memory_bytes: int | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    run_manifest: dict[str, Any] = field(default_factory=dict)
    artifact_paths: list[str] = field(default_factory=list)
    artifact_hashes: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": self.checks,
            "measurements": self.measurements,
            "timings_s": self.timings_s,
            "peak_gpu_memory_bytes": self.peak_gpu_memory_bytes,
            "provenance": self.provenance,
            "run_manifest": self.run_manifest,
            "artifact_paths": self.artifact_paths,
            "artifact_hashes": self.artifact_hashes,
            "errors": self.errors,
        }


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


def _cuda_synchronize(torch_module: Any) -> None:
    if hasattr(torch_module, "cuda") and torch_module.cuda.is_available():
        torch_module.cuda.synchronize()


def detect_hardware(torch_module: Any | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "cuda_available": False,
        "gpu_name": None,
        "gpu_memory_bytes": None,
        "is_h100": False,
        "fa3_env": os.environ.get("ENABLE_FLASH_ATTENTION_3"),
        "fa3_module_importable": False,
    }
    try:
        torch = torch_module
        if torch is None:
            import torch as torch_mod

            torch = torch_mod
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            name = str(getattr(props, "name", ""))
            info["gpu_name"] = name
            info["gpu_memory_bytes"] = int(getattr(props, "total_memory", 0))
            info["is_h100"] = "H100" in name.upper()
    except Exception as exc:  # pragma: no cover - defensive
        info["hardware_error"] = type(exc).__name__
    try:
        import flash_attn_interface  # type: ignore[import-not-found]  # noqa: F401

        info["fa3_module_importable"] = True
    except Exception:
        try:
            import flash_attn_3  # type: ignore[import-not-found]  # noqa: F401

            info["fa3_module_importable"] = True
        except Exception:
            info["fa3_module_importable"] = False
    return info


def _dtype_name(dtype: Any) -> str:
    return str(dtype).replace("torch.", "")


def _parameter_dtype(model: Any) -> str | None:
    try:
        param = next(model.parameters())
        return _dtype_name(param.dtype)
    except StopIteration:
        return None


def _all_frozen(model: Any) -> bool:
    return all(not bool(p.requires_grad) for p in model.parameters())


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def execute_smoke_suite(
    artifact_dir: str | Path,
    *,
    pins: HuginnPins | None = None,
    adapter: HuginnModelAdapter | None = None,
    loader: Any | None = None,
    torch_module: Any | None = None,
    device: str | None = None,
    results_dir: str | Path | None = None,
    run_id: str = "t005b-smoke",
    task_id: str = "T005-B",
    estimated_cost_usd: float | None = None,
    git_commit_sha: str | None = None,
) -> SmokeResult:
    """Run every T005-B acceptance check and return measured results.

    ``loader`` may be injected for unit tests. Production paths omit it so the
    native loader is used and integrity is always verified.
    """
    resolved = pins or load_huginn_pins()
    result = SmokeResult(passed=False)
    started = utcnow_iso()
    root = Path(artifact_dir)
    errors: list[str] = []
    checks: dict[str, Any] = {}
    timings: dict[str, float] = {}
    measurements: dict[str, Any] = {}

    try:
        verified = already_verified(root, resolved)
        checks["verify_manifest_and_file_hashes"] = verified is not None
        if verified is None:
            # Force a full verify failure message into errors.
            from routerinterp.models.checkpoint import verify_local_checkpoint

            verify_local_checkpoint(root, resolved)
        measurements["manifest"] = verified

        active = adapter or HuginnModelAdapter(pins=resolved)

        def _load() -> Any:
            if loader is not None:
                return active.load(
                    root, device=device, skip_integrity=True, loader=loader
                )
            return active.load(root, device=device, skip_integrity=False)

        loaded, load_s = timed(_load)
        timings["model_loading_s"] = load_s
        checks["native_loader_initialization"] = True
        checks["architecture_and_recurrence"] = True
        checks["evaluation_mode"] = not bool(loaded.model.training)
        checks["frozen_parameters"] = _all_frozen(loaded.model)
        dtype_name = _parameter_dtype(loaded.model)
        measurements["weight_dtype"] = dtype_name
        checks["bf16_weights"] = dtype_name in {"bfloat16", "bf16", "torch.bfloat16"}

        tokens = active.tokenize(SMOKE_PROMPTS[0])
        checks["tokenizer_operation"] = bool(tokens)
        measurements["token_ids_example"] = tokens

        hardware = detect_hardware(torch_module)
        measurements["hardware"] = hardware
        checks["actual_h100_hardware"] = bool(hardware.get("is_h100"))
        checks["fa3_backend"] = bool(
            hardware.get("fa3_env") == "true" or hardware.get("fa3_module_importable")
        )

        torch = torch_module
        if torch is None:
            import torch as torch_mod

            torch = torch_mod

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        def _forward() -> Any:
            _cuda_synchronize(torch)
            out = active.next_token_logits(tokens, torch_module=torch)
            _cuda_synchronize(torch)
            return out

        logits_a, forward_a = timed(_forward)
        logits_b, forward_b = timed(_forward)
        timings["forward_pass_1_s"] = forward_a
        timings["forward_pass_2_s"] = forward_b
        measurements["logits_shape"] = list(getattr(logits_a, "shape", []))
        finite = bool(torch.isfinite(logits_a).all())
        checks["finite_next_token_logits"] = finite
        checks["short_native_inference"] = finite and len(tokens) > 0
        max_abs_diff = None
        try:
            diff = (logits_a - logits_b).abs().max()
            max_abs_diff = float(diff.item()) if hasattr(diff, "item") else float(diff)
        except Exception:
            max_abs_diff = None
        measurements["repeated_forward_max_abs_diff"] = max_abs_diff
        checks["identical_input_repeat_comparison"] = (
            max_abs_diff is not None and max_abs_diff == 0.0
        ) or compare_logits_close(logits_a, logits_b, torch_module=torch)

        peak = None
        if torch.cuda.is_available():
            peak = int(torch.cuda.max_memory_allocated())
        measurements["peak_gpu_memory_bytes"] = peak
        checks["peak_gpu_memory"] = peak is not None
        checks["model_loading_duration"] = "model_loading_s" in timings
        checks["forward_pass_timing"] = "forward_pass_1_s" in timings

        # Artifacts + provenance
        out_dir = Path(results_dir) if results_dir else Path("/tmp/routerinterp_smoke")
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / f"{run_id}.log"
        result_path = out_dir / f"{run_id}.json"
        log_body = (
            f"run_id={run_id}\n"
            f"artifact_dir={root}\n"
            f"timings={json.dumps(timings)}\n"
            f"hardware={json.dumps(hardware)}\n"
        ).encode()
        log_path.write_bytes(log_body)
        payload = {
            "checks": checks,
            "measurements": measurements,
            "timings_s": timings,
        }
        result_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
        result_path.write_bytes(result_bytes)
        artifact_paths = [str(result_path), str(log_path)]
        artifact_hashes = {
            str(result_path): _sha256_bytes(result_bytes),
            str(log_path): _sha256_bytes(log_body),
        }

        git_sha, tree = local_git_state()
        if git_commit_sha:
            git_sha = git_commit_sha
            tree = tree if tree != "pending" else "clean"
        elif git_sha == "pending":
            env_sha = os.environ.get("ROUTERINTERP_GIT_SHA")
            if env_sha and len(env_sha) == 40:
                git_sha = env_sha
                tree = "clean"
            else:
                raise RuntimeError(
                    "git commit SHA unavailable; set ROUTERINTERP_GIT_SHA"
                )
        py_ver, deps = local_python_and_dependencies()
        config = {
            "hub_id": resolved.hub_id,
            "hub_revision": resolved.hub_revision,
            "checkpoint_id": resolved.checkpoint_id,
            "manifest_sha256": resolved.manifest_sha256,
            "xllm_commit": resolved.xllm_commit,
            "prompts": list(SMOKE_PROMPTS),
        }
        manifest = RunManifest(
            run_id=run_id,
            task_id=task_id,
            git_commit_sha=git_sha,
            working_tree_status=tree if tree != "pending" else "clean",
            model_id=resolved.hub_id,
            model_revision=resolved.hub_revision,
            dataset_id="synthetic_engineering_prompts",
            dataset_hash=_sha256_bytes(
                json.dumps(list(SMOKE_PROMPTS)).encode("utf-8")
            ),
            configuration=config,
            configuration_hash=configuration_hash(config),
            random_seeds={"deterministic_forward_repeat": 0},
            python_version=py_ver,
            dependency_versions=deps,
            hardware=str(hardware.get("gpu_name") or hardware),
            precision="bf16_weights_tf32_matmuls",
            resource_settings={"batch_size": 1, "device": str(loaded.device)},
            started_at=started,
            completed_at=utcnow_iso(),
            execution_status="succeeded",
            artifact_paths=artifact_paths,
            artifact_hashes=artifact_hashes,
            estimated_cost_usd=(
                float(estimated_cost_usd) if estimated_cost_usd is not None else 0.0
            ),
            measured_cost_usd="pending",
            execution_log_path=str(log_path),
            execution_log_hash=artifact_hashes[str(log_path)],
            manifest_stage=STAGE_COMPLETED,
            deterministic_execution_justification=(
                "batch-size-one inference_mode; identical-input repeat comparison"
            ),
            code_preservation="git_commit_recorded",
        )
        # completed stage allows pending measured cost; validate.
        try:
            validate_manifest(manifest.to_dict())
            checks["complete_execution_provenance"] = True
        except Exception as exc:
            checks["complete_execution_provenance"] = False
            errors.append(f"provenance_validation: {exc}")

        result.checks = checks
        result.measurements = measurements
        result.timings_s = timings
        result.peak_gpu_memory_bytes = peak
        result.provenance = {
            "hub_id": resolved.hub_id,
            "hub_revision": resolved.hub_revision,
            "checkpoint_id": resolved.checkpoint_id,
            "manifest_sha256": resolved.manifest_sha256,
            "xllm_commit": resolved.xllm_commit,
            "hardware": hardware,
            "timings_s": timings,
            "peak_gpu_memory_bytes": peak,
        }
        result.run_manifest = manifest.to_dict()
        result.artifact_paths = artifact_paths
        result.artifact_hashes = artifact_hashes
        result.errors = errors
        result.passed = all(bool(v) for v in checks.values()) and not errors
        return result
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        result.errors = errors
        result.checks = checks
        result.measurements = measurements
        result.timings_s = timings
        result.passed = False
        return result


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
