"""L40S minimal-PyTorch smoke checks (T005-S0).

Executable suite for the source-faithful runtime. Designed to run on GPU when
authorized; local unit tests exercise the same logic on tiny fixtures.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from routerinterp.models.schedule import HUGINN_500B_LOGICAL_LAYER_APPLICATIONS
from routerinterp.runtime.huginn import HuginnMinimal
from routerinterp.runtime.load import assert_loaded_placement

SMOKE_PROMPT_TOKENS_B1 = (1, 2, 3, 4, 5, 6, 7, 8)


@dataclass
class PytorchSmokeResult:
    passed: bool
    checks: dict[str, Any] = field(default_factory=dict)
    measurements: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _finite_logits(logits: torch.Tensor) -> bool:
    return bool(torch.isfinite(logits).all().item())


def _peak_gpu_memory_bytes() -> int | None:
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_allocated())


def run_pytorch_smoke(
    model: HuginnMinimal,
    *,
    device: torch.device,
    dtype: torch.dtype,
    tokens: torch.Tensor | None = None,
    expect_logical_layers: int | None = None,
) -> PytorchSmokeResult:
    """Run B=1 smoke: placement, finite logits, schedule, routing, cache EQ."""
    result = PytorchSmokeResult(passed=True)
    expected_layers = (
        expect_logical_layers
        if expect_logical_layers is not None
        else model.logical_layer_count()
    )
    try:
        placement = assert_loaded_placement(model, device=device, dtype=dtype)
        result.measurements["parameter_count"] = placement["parameter_count"]
        result.measurements["actual_device_type"] = placement["actual_device_type"]
        result.measurements["actual_dtype"] = placement["actual_dtype"]
        result.checks["placement"] = True

        if tokens is None:
            tokens = torch.tensor(
                [list(SMOKE_PROMPT_TOKENS_B1)],
                device=device,
                dtype=torch.long,
            )
        else:
            tokens = tokens.to(device=device)

        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.no_grad():
            out1 = model(tokens, return_intermediates=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        assert isinstance(out1, dict)
        logits1 = out1["logits"]
        result.checks["finite_logits"] = _finite_logits(logits1)
        result.checks["logical_layer_executions"] = (
            out1["layer_calls"] == expected_layers
        )
        result.measurements["logical_layer_executions"] = out1["layer_calls"]
        result.measurements["expected_logical_layers"] = expected_layers
        result.measurements["forward_seconds"] = t1 - t0
        result.measurements["tokens"] = int(tokens.numel())
        result.measurements["throughput_tokens_per_s"] = (
            float(tokens.numel()) / (t1 - t0) if t1 > t0 else None
        )
        # Routing traces present and indexed (no overwrite).
        routing = out1["routing"]
        result.checks["routing_traces_present"] = len(routing) == out1["layer_calls"]
        result.measurements["routing_trace_count"] = len(routing)
        sample_key = next(iter(routing))
        sample = routing[sample_key]
        result.measurements["routing_sample"] = {
            "key": list(sample_key),
            "indices_shape": list(sample.indices.shape),
            "scores_sum_mean": float(sample.scores.sum(-1).mean().item()),
        }

        # B=1 repeatability
        with torch.no_grad():
            out2 = model(tokens)
        assert isinstance(out2, torch.Tensor)
        result.checks["b1_repeatability"] = bool(
            torch.equal(logits1, out2)
            or torch.allclose(logits1, out2, atol=0, rtol=0)
        )
        result.measurements["logits_sha256"] = hashlib.sha256(
            logits1.detach().float().cpu().numpy().tobytes()
        ).hexdigest()

        # Cached continuation equivalence (H2 full tail from midpoint).
        completed = max(0, model.cfg.loop_times // 2)
        with torch.no_grad():
            cache = model.build_prefix_cache(
                tokens, kind="h2_full_tail", completed_recurrences=completed
            )
            cont = model.continue_from_cache(cache)
        result.checks["cached_continuation_equivalence"] = bool(
            torch.allclose(cont, logits1, atol=1e-4, rtol=1e-4)
        )

        peak = _peak_gpu_memory_bytes()
        result.measurements["peak_gpu_memory_bytes"] = peak
        result.checks["peak_gpu_memory_recorded"] = (
            peak is not None or device.type != "cuda"
        )

        # Full Huginn pin: 112
        if model.cfg.num_layers == 28 and model.cfg.loop_times == 8:
            result.checks["huginn_112"] = (
                expected_layers == HUGINN_500B_LOGICAL_LAYER_APPLICATIONS
            )

        precision_ok = all(p.dtype == dtype for _, p in model.named_parameters())
        result.checks["precision"] = precision_ok
        result.measurements["precision"] = str(dtype)

    except Exception as exc:  # noqa: BLE001
        result.passed = False
        result.errors.append(str(exc))
        return result

    result.passed = all(bool(v) for v in result.checks.values()) and not result.errors
    return result
