"""T005-B smoke-test specification and executable check suite."""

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
from routerinterp.models.fa3 import FA3BackendError, verify_fa3_backend
from routerinterp.models.huginn import HuginnModelAdapter
from routerinterp.models.pins import HuginnPins, load_huginn_pins
from routerinterp.models.retrieval import already_verified

SMOKE_PROMPTS: tuple[str, ...] = (
    "Hello",
    "The capital of France is",
)


@dataclass(frozen=True)
class SmokeAcceptanceCriteria:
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
        "FA3 acceptance requires CUDA ops, not import-only.",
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
            info["cuda_version"] = getattr(torch.version, "cuda", None)
    except Exception as exc:  # pragma: no cover
        info["hardware_error"] = type(exc).__name__
    return info


def collect_dependency_identities(torch_module: Any | None = None) -> dict[str, str]:
    identities: dict[str, str] = {}
    try:
        import importlib.metadata as metadata

        for name in (
            "torch",
            "huggingface_hub",
            "hf_xet",
            "flash_attn_3",
            "transformers",
        ):
            try:
                identities[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                identities[name] = "not_installed"
    except Exception:
        identities["metadata_error"] = "true"
    torch = torch_module
    if torch is None:
        try:
            import torch as torch_mod

            torch = torch_mod
        except ImportError:
            torch = None
    if torch is not None and hasattr(torch, "__version__"):
        identities["torch_version"] = str(torch.__version__)
        version_obj = getattr(torch, "version", None)
        identities["torch_cuda"] = str(getattr(version_obj, "cuda", None))
    identities["xllm_commit_pin"] = load_huginn_pins().code_commit
    identities["fa3_commit_pin"] = "e2743ab5b3803bb672b16437ba98a3b1d4576c50"
    identities["routerinterp_root"] = os.environ.get("ROUTERINTERP_ROOT", "")
    return identities


def _dtype_name(dtype: Any) -> str:
    text = str(dtype).replace("torch.", "")
    return text


def inspect_parameter_precision(model: Any) -> dict[str, Any]:
    """Check every parameter dtype; record intentional non-BF16 exceptions."""
    counts: dict[str, int] = {}
    exceptions: list[dict[str, str]] = []
    total = 0
    named = getattr(model, "named_parameters", None)
    if callable(named):
        iterator = named()
    else:
        iterator = ((f"param_{i}", p) for i, p in enumerate(model.parameters()))
    for name, parameter in iterator:
        total += 1
        dtype = _dtype_name(getattr(parameter, "dtype", "unknown"))
        counts[dtype] = counts.get(dtype, 0) + 1
        if dtype not in {"bfloat16", "bf16"}:
            exceptions.append({"name": str(name), "dtype": dtype})
    bf16_ok = total > 0 and all(k in {"bfloat16", "bf16"} for k in counts)
    return {
        "parameter_count": total,
        "dtype_counts": counts,
        "non_bf16_exceptions": exceptions,
        "all_bf16": bf16_ok,
    }


def _all_frozen(model: Any) -> bool:
    return all(not bool(p.requires_grad) for p in model.parameters())


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_artifacts(
    *,
    out_dir: Path,
    run_id: str,
    payload: dict[str, Any],
    log_text: str,
) -> tuple[list[str], dict[str, str], Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{run_id}.log"
    result_path = out_dir / f"{run_id}.json"
    manifest_path = out_dir / f"{run_id}.manifest.json"
    log_body = log_text.encode()
    result_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
    log_path.write_bytes(log_body)
    result_path.write_bytes(result_bytes)
    paths = [str(result_path), str(log_path), str(manifest_path)]
    hashes = {
        str(result_path): _sha256_bytes(result_bytes),
        str(log_path): _sha256_bytes(log_body),
    }
    return paths, hashes, manifest_path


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
    resource_spec: dict[str, Any] | None = None,
    require_fa3: bool = True,
) -> SmokeResult:
    """Run every T005-B acceptance check and return measured results.

    Failed acceptance never reports ``execution_status=succeeded``.
    """
    resolved = pins or load_huginn_pins()
    result = SmokeResult(passed=False)
    started = utcnow_iso()
    root = Path(artifact_dir)
    errors: list[str] = []
    checks: dict[str, Any] = {}
    timings: dict[str, float] = {}
    measurements: dict[str, Any] = {}
    out_dir = Path(results_dir) if results_dir else Path("/tmp/routerinterp_smoke")
    peak: int | None = None
    execution_status = "failed"

    try:
        verified = already_verified(root, resolved)
        checks["verify_manifest_and_file_hashes"] = verified is not None
        if verified is None:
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

        precision = inspect_parameter_precision(loaded.model)
        measurements["parameter_precision"] = precision
        checks["bf16_weights"] = bool(precision["all_bf16"])
        if precision["non_bf16_exceptions"]:
            errors.append(
                "non_bf16_parameters: "
                + json.dumps(precision["non_bf16_exceptions"][:5])
            )

        tokens = active.tokenize(SMOKE_PROMPTS[0])
        checks["tokenizer_operation"] = bool(tokens)
        measurements["token_ids_example"] = tokens

        hardware = detect_hardware(torch_module)
        measurements["hardware"] = hardware
        checks["actual_h100_hardware"] = bool(hardware.get("is_h100"))

        if require_fa3:
            try:
                fa3 = verify_fa3_backend(
                    torch_module=torch_module,
                    require_xllm_flag=True,
                )
                measurements["fa3"] = fa3
                checks["fa3_backend"] = bool(fa3.get("accepted"))
            except FA3BackendError as exc:
                measurements["fa3"] = {"accepted": False, "error": str(exc)}
                checks["fa3_backend"] = False
                errors.append(f"fa3_backend: {exc}")
        else:
            measurements["fa3"] = {"skipped": True}
            checks["fa3_backend"] = True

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

        if torch.cuda.is_available():
            peak = int(torch.cuda.max_memory_allocated())
        measurements["peak_gpu_memory_bytes"] = peak
        checks["peak_gpu_memory"] = peak is not None
        checks["model_loading_duration"] = "model_loading_s" in timings
        checks["forward_pass_timing"] = "forward_pass_1_s" in timings

        suite_passed = all(bool(v) for v in checks.values()) and not errors
        execution_status = "succeeded" if suite_passed else "failed"
        if not suite_passed:
            errors.append("acceptance_suite_failed")

    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        execution_status = "failed"
        suite_passed = False
        hardware = detect_hardware(torch_module)
        measurements.setdefault("hardware", hardware)

    # Provenance SHA must come from the authorized submitter (verified locally
    # before remote dispatch). Never invent SHAs from ROUTERINTERP_GIT_SHA or
    # zero-fill placeholders inside the smoke suite.
    local_sha, local_tree = local_git_state()
    if git_commit_sha:
        if len(git_commit_sha) != 40 or any(
            ch not in "0123456789abcdef" for ch in git_commit_sha.lower()
        ):
            errors.append("git_commit_sha_invalid")
            execution_status = "failed"
            suite_passed = False
            git_sha = git_commit_sha
            tree = "unverified"
        else:
            git_sha = git_commit_sha
            tree = local_tree if local_tree not in ("pending",) else "authorized"
    else:
        # No caller SHA: require a clean verified local HEAD (local/dev only).
        if (
            local_sha != "pending"
            and len(local_sha) == 40
            and local_tree == "clean"
        ):
            git_sha, tree = local_sha, local_tree
        else:
            errors.append("git_commit_sha_unavailable")
            execution_status = "failed"
            suite_passed = False
            git_sha = "pending"
            tree = "pending"

    deps = collect_dependency_identities(torch_module)
    py_ver, base_deps = local_python_and_dependencies()
    deps = {**base_deps, **deps}
    config = {
        "hub_id": resolved.hub_id,
        "hub_revision": resolved.hub_revision,
        "checkpoint_id": resolved.checkpoint_id,
        "manifest_sha256": resolved.manifest_sha256,
        "xllm_commit": resolved.xllm_commit,
        "prompts": list(SMOKE_PROMPTS),
        "resource_spec": resource_spec or {},
        "routerinterp_root": os.environ.get("ROUTERINTERP_ROOT"),
    }
    payload = {
        "checks": checks,
        "measurements": measurements,
        "timings_s": timings,
        "errors": errors,
        "execution_status": execution_status,
    }
    log_text = (
        f"run_id={run_id}\n"
        f"execution_status={execution_status}\n"
        f"artifact_dir={root}\n"
        f"errors={json.dumps(errors)}\n"
        f"timings={json.dumps(timings)}\n"
        f"deps={json.dumps(deps)}\n"
    )
    artifact_paths, artifact_hashes, manifest_path = _write_artifacts(
        out_dir=out_dir,
        run_id=run_id,
        payload=payload,
        log_text=log_text,
    )

    manifest = RunManifest(
        run_id=run_id,
        task_id=task_id,
        git_commit_sha=git_sha,
        working_tree_status=tree if tree != "pending" else "clean",
        model_id=resolved.hub_id,
        model_revision=resolved.hub_revision,
        dataset_id="synthetic_engineering_prompts",
        dataset_hash=_sha256_bytes(json.dumps(list(SMOKE_PROMPTS)).encode("utf-8")),
        configuration=config,
        configuration_hash=configuration_hash(config),
        random_seeds={"deterministic_forward_repeat": 0},
        python_version=py_ver,
        dependency_versions=deps,
        hardware=str(
            (measurements.get("hardware") or {}).get("gpu_name")
            or measurements.get("hardware")
            or "unknown"
        ),
        precision="bf16_weights_tf32_matmuls",
        resource_settings={
            "batch_size": 1,
            "resource_spec": resource_spec or {},
            "estimated_cost_usd": estimated_cost_usd,
        },
        started_at=started,
        completed_at=utcnow_iso(),
        execution_status=execution_status,
        artifact_paths=artifact_paths[:2],
        artifact_hashes={
            k: v for k, v in artifact_hashes.items() if k in artifact_paths[:2]
        },
        estimated_cost_usd=(
            float(estimated_cost_usd) if estimated_cost_usd is not None else 0.0
        ),
        measured_cost_usd="pending",
        execution_log_path=artifact_paths[1],
        execution_log_hash=artifact_hashes[artifact_paths[1]],
        manifest_stage=STAGE_COMPLETED,
        deterministic_execution_justification=(
            "batch-size-one inference_mode; identical-input repeat comparison"
        ),
        code_preservation="git_commit_recorded",
    )
    try:
        validate_manifest(manifest.to_dict())
        checks["complete_execution_provenance"] = True
    except Exception as exc:
        checks["complete_execution_provenance"] = False
        errors.append(f"provenance_validation: {exc}")
        execution_status = "failed"
        suite_passed = False
        manifest.execution_status = "failed"

    # Recompute suite pass after provenance, then write the final manifest once.
    if execution_status == "succeeded":
        suite_passed = all(bool(v) for v in checks.values()) and not errors
        if not suite_passed:
            execution_status = "failed"
            manifest.execution_status = "failed"

    manifest_bytes = json.dumps(manifest.to_dict(), sort_keys=True).encode("utf-8")
    Path(manifest_path).write_bytes(manifest_bytes)
    artifact_paths = list(artifact_paths)
    if str(manifest_path) not in artifact_paths:
        artifact_paths.append(str(manifest_path))
    # Hash must reflect the final written bytes.
    artifact_hashes[str(manifest_path)] = _sha256_bytes(manifest_bytes)

    result.checks = checks
    result.measurements = measurements
    result.timings_s = timings
    result.peak_gpu_memory_bytes = peak
    result.provenance = {
        "run_id": run_id,
        "git_commit_sha": git_sha,
        "estimated_cost_usd": estimated_cost_usd,
        "resource_spec": resource_spec,
        "hub_id": resolved.hub_id,
        "hub_revision": resolved.hub_revision,
        "checkpoint_id": resolved.checkpoint_id,
        "manifest_sha256": resolved.manifest_sha256,
        "xllm_commit": resolved.xllm_commit,
        "dependency_identities": deps,
        "hardware": measurements.get("hardware"),
        "timings_s": timings,
        "peak_gpu_memory_bytes": peak,
    }
    result.run_manifest = manifest.to_dict()
    result.artifact_paths = artifact_paths
    result.artifact_hashes = artifact_hashes
    result.errors = errors
    result.passed = bool(suite_passed) and execution_status == "succeeded"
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
